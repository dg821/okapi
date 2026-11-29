import json

import astropy.units as u
import pytest
from astropy.time import Time

from okapi.camera.fake import BrightnessCamera
from okapi.clock import SimClock
from okapi.frames import write_in_folder
from okapi.session.calframes import (
    BIAS_EXPOSURE,
    SHUTTER_SPEEDS,
    CalFramesSpec,
    SensorLevels,
    find_flat_exposure,
    format_calframes,
    run_calframes,
    snap_shutter,
)
from okapi.sim_night import decode_npy


def camera(**kw) -> BrightnessCamera:
    return BrightnessCamera(SimClock(Time("2026-06-21T04:30:00", scale="utc")), **kw)


def sidecars(folder):
    return [json.loads(p.read_text()) for p in sorted(folder.glob("*.json"))]


# -- shutter speeds ------------------------------------------------------------------------
def test_shutter_list_spans_the_cameras_range_in_order():
    assert SHUTTER_SPEEDS[0] == pytest.approx(1 / 4000) and SHUTTER_SPEEDS[-1] == 30
    assert list(SHUTTER_SPEEDS) == sorted(SHUTTER_SPEEDS)
    assert BIAS_EXPOSURE.to_value(u.s) == pytest.approx(1 / 4000)


@pytest.mark.parametrize("want, got", [(1.1, 1.0), (0.012, 1 / 80), (500, 30), (1e-6, 1 / 4000)])
def test_snap_shutter_picks_the_nearest_listed_speed(want, got):
    assert snap_shutter(want) == pytest.approx(got)


def test_every_snapped_speed_is_one_the_gphoto_driver_will_accept():
    from okapi.camera.gphoto import nearest_shutter

    choices = [(f"{s:g}", s) for s in SHUTTER_SPEEDS]
    for want in (0.003, 0.07, 0.9, 7.0, 20.0):
        nearest_shutter(choices, snap_shutter(want))  # raises if not listed


# -- spec ----------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "kw",
    [
        dict(darks=-1),
        dict(flat_target=0.95),
        dict(flat_target=0.05),
        dict(iso=0),
        dict(dark_exposure=0 * u.s),
    ],
)
def test_bad_specs_are_rejected(kw):
    with pytest.raises(ValueError):
        CalFramesSpec(**{"iso": 1600, **kw})


# -- flat exposure search ------------------------------------------------------------------
def test_flat_search_lands_near_the_target_and_uses_a_listed_shutter_speed():
    cam = camera(rate_per_s=20000)
    exposure, frac, note = find_flat_exposure(
        cam, decode_npy, iso=1600, target=0.4, levels=SensorLevels(8192, 61200)
    )
    assert note == "" and abs(frac - 0.4) <= 0.1
    assert exposure.to_value(u.s) in SHUTTER_SPEEDS


def test_flat_search_copes_with_a_very_dim_panel():
    cam = camera(rate_per_s=500)  # needs tens of seconds
    exposure, _frac, note = find_flat_exposure(
        cam, decode_npy, iso=1600, target=0.4, levels=SensorLevels(8192, 61200)
    )
    assert exposure.to_value(u.s) > 20 and (note == "" or "too dim" in note)


def test_flat_search_reports_a_light_that_is_too_bright_for_the_shortest_shutter():
    cam = camera(rate_per_s=5e8)
    exposure, _frac, note = find_flat_exposure(
        cam, decode_npy, iso=1600, target=0.4, levels=SensorLevels(8192, 61200)
    )
    assert exposure.to_value(u.s) == pytest.approx(1 / 4000)
    assert "too bright" in note


def test_flat_search_reports_no_light_at_all():
    cam = camera(lit=False)
    _, _, note = find_flat_exposure(
        cam, decode_npy, iso=1600, target=0.4, levels=SensorLevels(8192, 61200)
    )
    assert "too dim" in note


# -- whole sets ----------------------------------------------------------------------------
def test_darks_bias_and_flats_go_into_one_folder_each_with_sidecars(tmp_path):
    cam = camera()
    asked: list[str] = []

    def prompt(kind, message):
        asked.append(kind)
        cam.lit = kind == "flat"

    spec = CalFramesSpec(iso=800, darks=3, dark_exposure=20 * u.s, bias=2, flats=4)
    rep = run_calframes(spec, camera=cam, out_dir=tmp_path, decode=decode_npy, prompt=prompt)
    assert asked == ["dark", "bias", "flat"]  # one prompt before each set, in order
    assert rep.counts == {"dark": 3, "bias": 2, "flat": 4}
    for folder, n in (("darks", 3), ("biases", 2), ("flats", 4)):
        assert len(list((tmp_path / folder).glob("*.npy"))) == n
        assert len(list((tmp_path / folder).glob("*.json"))) == n
    dark = sidecars(tmp_path / "darks")[0]
    assert dark["kind"] == "dark" and dark["exposure_s"] == 20 and dark["iso"] == 800
    assert dark["median_fraction"] == pytest.approx(0.0, abs=0.01)
    assert sidecars(tmp_path / "biases")[0]["exposure_s"] == pytest.approx(1 / 4000)
    flat = sidecars(tmp_path / "flats")[0]
    assert flat["median_fraction"] == pytest.approx(0.4, abs=0.12)
    assert rep.flat_exposure is not None and rep.flat_fraction == pytest.approx(0.4, abs=0.12)
    assert not rep.warnings
    text = format_calframes(rep)
    assert "biases" in text and "flat exposure" in text


def test_a_second_run_continues_the_numbering(tmp_path):
    spec = CalFramesSpec(iso=1600, darks=2)
    run_calframes(spec, camera=camera(lit=False), out_dir=tmp_path)
    run_calframes(spec, camera=camera(lit=False), out_dir=tmp_path)
    names = sorted(p.stem for p in (tmp_path / "darks").glob("*.npy"))
    assert names == ["dark_0001", "dark_0002", "dark_0003", "dark_0004"]


def test_flats_are_optional(tmp_path):
    rep = run_calframes(
        CalFramesSpec(iso=1600, darks=1), camera=camera(lit=False), out_dir=tmp_path
    )
    assert not (tmp_path / "flats").exists() and rep.flat_exposure is None


def test_a_fixed_flat_exposure_skips_the_search_and_warns_if_the_frame_is_off(tmp_path):
    cam = camera(rate_per_s=20000)
    spec = CalFramesSpec(iso=1600, flats=2, flat_exposure=3 * u.s)  # far too bright
    rep = run_calframes(spec, camera=cam, out_dir=tmp_path, decode=decode_npy)
    assert len(cam.captures) == 2 and rep.flat_exposure == 3 * u.s
    assert any("30-50%" in w for w in rep.warnings)


def test_auto_flat_exposure_without_a_decoder_is_an_error(tmp_path):
    with pytest.raises(ValueError, match="decoder"):
        run_calframes(CalFramesSpec(iso=1600, flats=2), camera=camera(), out_dir=tmp_path)


def test_a_frame_that_cannot_be_decoded_is_still_saved_with_one_warning(tmp_path):
    def broken(image):
        raise RuntimeError("bad raw")

    rep = run_calframes(
        CalFramesSpec(iso=1600, darks=3), camera=camera(lit=False), out_dir=tmp_path, decode=broken
    )
    assert len(list((tmp_path / "darks").glob("*.npy"))) == 3
    assert len([w for w in rep.warnings if "could not decode" in w]) == 1


# -- the flat-folder writer ----------------------------------------------------------------
def test_write_in_folder_writes_image_then_sidecar_and_leaves_no_partials(tmp_path):
    cam = camera()
    image = cam.capture(
        __import__("okapi.camera.base", fromlist=["x"]).ExposureSettings(1 * u.s, 100)
    )
    path = write_in_folder(tmp_path / "x", "a_0001", image, "{}")
    assert path.name == "a_0001.npy" and path.read_bytes() == image.data
    assert path.with_suffix(".json").read_text() == "{}"
    assert not list((tmp_path / "x").glob("*.part"))
