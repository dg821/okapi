import math

import astropy.units as u
import pytest
from astropy.time import Time

from okapi.astrometry.bodies import BODIES, BodyError, measure_bodies, measure_body, predict_body
from okapi.astrometry.simulate import SimStar, SimStreak, render_frame, tangent_wcs
from okapi.coords import site_from_geodetic

SITE = site_from_geodetic(40.0666, -75.1032, 20.0)
START = Time("2026-12-21T03:00:00", scale="utc")
EXPOSURE = 2 * u.s
SHAPE = (400, 600)
SCALE = 1.48  # arcsec per (binned) pixel


def frame_around(body="jupiter", d_px=(0.0, 0.0), stars=(), peak=4000.0, **kw):
    """A solved frame whose centre is 20 arcsec from the body, with the body drawn at its
    predicted pixel plus ``d_px`` (x, y), plus the given extra stars."""
    mid = START + EXPOSURE / 2
    pred = predict_body(body, mid, SITE)
    wcs = tangent_wcs(
        pred.ra.deg + 20 / 3600 / math.cos(math.radians(pred.dec.deg)), pred.dec.deg, SHAPE, SCALE
    )
    px, py = (float(v) for v in wcs.world_to_pixel_values(pred.ra.deg, pred.dec.deg))
    drawn = [SimStar(px + d_px[0], py + d_px[1], peak), *stars]
    return render_frame(SHAPE, stars=drawn, seed=3, **kw), wcs, (px, py)


def measure(image, wcs, body="jupiter", **kw):
    return measure_body(image, wcs, body, start=START, exposure=EXPOSURE, site=SITE, **kw)


def test_a_planet_at_the_predicted_place_is_measured_there():
    image, wcs, (px, py) = frame_around()
    m = measure(image, wcs)
    assert m.status == "measured" and m.competing == 0
    assert m.pixel == pytest.approx((px, py), abs=0.2)
    assert m.offset is not None
    east, north = (v.to_value(u.arcsec) for v in m.offset)
    assert abs(east) < 0.5 and abs(north) < 0.5  # drawn exactly where it was predicted
    assert m.time == START + EXPOSURE / 2 and m.flux > 0 and m.elongation < 1.3


def test_a_planet_off_its_prediction_gives_the_offset_with_the_right_signs():
    # x grows to the west and y to the north: 4 px right is 4 * 1.48 arcsec west, 3 px up north
    image, wcs, _ = frame_around(d_px=(4.0, 3.0))
    m = measure(image, wcs)
    assert m.offset is not None
    east, north = (v.to_value(u.arcsec) for v in m.offset)
    assert east == pytest.approx(-4 * SCALE, abs=0.5)
    assert north == pytest.approx(3 * SCALE, abs=0.5)


def test_the_measured_position_comes_from_the_wcs_at_the_centroid():
    image, wcs, _ = frame_around(d_px=(2.5, -1.5))
    m = measure(image, wcs)
    assert m.pixel is not None and m.measured is not None
    expect = wcs.pixel_to_world_values(*m.pixel)
    assert m.measured.ra.deg == pytest.approx(float(expect[0]), abs=1e-9)
    assert m.measured.dec.deg == pytest.approx(float(expect[1]), abs=1e-9)


def test_a_body_outside_the_frame_is_reported_as_not_in_frame():
    image, wcs, _ = frame_around()
    assert measure(image, wcs, "saturn").status == "not in frame"
    assert measure(image, wcs, "moon").status == "not in frame"


def test_an_empty_patch_of_sky_is_not_found():
    image, wcs, _ = frame_around(peak=0.0)
    m = measure(image, wcs)
    assert m.status == "not found" and m.measured is None and m.offset is None


def test_a_faint_planet_below_the_threshold_is_not_found_and_a_bright_one_is():
    faint, wcs, _ = frame_around(peak=15.0)
    assert measure(faint, wcs).status == "not found"
    bright, wcs, _ = frame_around(peak=400.0)
    assert measure(bright, wcs).status == "measured"


def test_a_second_bright_source_in_the_window_makes_the_result_confused():
    _, _, (px, py) = frame_around()
    image, wcs, _ = frame_around(stars=[SimStar(px + 12, py - 9, 3800.0)])
    m = measure(image, wcs)
    assert m.status == "confused" and m.competing == 1 and "check it is the body" in m.note


def test_a_saturated_core_is_flagged():
    image, wcs, _ = frame_around(peak=70000.0)
    m = measure(image, wcs, saturation=60000.0)
    assert m.saturated and "saturated" in m.note
    assert not measure(image, wcs).saturated  # no level given: not claimed


def test_a_trailed_source_is_flagged_as_elongated():
    mid = START + EXPOSURE / 2
    pred = predict_body("jupiter", mid, SITE)
    wcs = tangent_wcs(pred.ra.deg, pred.dec.deg, SHAPE, SCALE)
    px, py = (float(v) for v in wcs.world_to_pixel_values(pred.ra.deg, pred.dec.deg))
    image = render_frame(SHAPE, streaks=[SimStreak(px - 9, py, px + 9, py, 1500.0)], seed=1)
    m = measure(image, wcs)
    assert m.status in ("measured", "confused") and m.elongation > 1.8
    assert "elongated" in m.note


def test_the_search_radius_limits_how_far_from_the_prediction_it_looks():
    image, wcs, _ = frame_around(d_px=(20.0, 0.0))  # 30 arcsec from the prediction
    assert measure(image, wcs, search=60 * u.arcsec).status == "measured"
    assert measure(image, wcs, search=10 * u.arcsec).status == "not found"


def test_the_prediction_is_seen_from_the_site_so_the_moon_has_parallax():
    t = START
    here = predict_body("moon", t, SITE)
    antipode = predict_body("moon", t, site_from_geodetic(-40.0666, 104.8968, 20.0))
    assert here.separation(antipode).to_value(u.deg) > 0.5  # about two Earth radii of parallax


def test_the_sun_and_unknown_bodies_are_refused():
    assert "sun" not in BODIES
    for name in ("sun", "pluto2", ""):
        with pytest.raises(BodyError):
            predict_body(name, START, SITE)


def test_every_requested_body_gets_an_answer_including_those_out_of_frame():
    image, wcs, _ = frame_around()
    results = measure_bodies(
        image, wcs, start=START, exposure=EXPOSURE, site=SITE, bodies=("jupiter", "venus", "moon")
    )
    assert [r.body for r in results] == ["jupiter", "venus", "moon"]
    assert results[0].status == "measured" and results[2].status == "not in frame"


# -- the command ------------------------------------------------------------------------------
class _FakeSolver:
    """Stands in for ASTAP: reports the WCS and pixels of a prepared frame."""

    def __init__(self, image, wcs):
        self._image, self._wcs = image, wcs

    @property
    def decoder(self):
        return lambda captured: self._image

    def solve(self, captured):
        from astropy.coordinates import SkyCoord

        from okapi.solve.base import SolveResult

        c = self._wcs.pixel_to_world_values(SHAPE[1] / 2, SHAPE[0] / 2)
        return SolveResult(SkyCoord(c[0] * u.deg, c[1] * u.deg), wcs=self._wcs)


def _run_cli(monkeypatch, tmp_path, args, **frame):
    import json

    from typer.testing import CliRunner

    from okapi.cli import app

    image, wcs, _ = frame_around(**frame)
    monkeypatch.setattr("okapi.cli._make_solver", lambda *a, **k: _FakeSolver(image, wcs))
    raw = tmp_path / "frame.cr2"
    raw.write_bytes(b"not really a raw file")
    raw.with_suffix(".json").write_text(
        json.dumps(
            {
                "start_time_utc": START.utc.isot,
                "exposure_s": 2.0,
                "iso": 1600,
                "site_lat_deg": 40.0666,
                "site_lon_deg": -75.1032,
                "site_height_m": 20.0,
            }
        )
    )
    return CliRunner().invoke(app, ["bodies", str(raw), *args])


def test_the_command_reads_the_sidecar_and_reports_each_body(monkeypatch, tmp_path):
    r = _run_cli(monkeypatch, tmp_path, ["--body", "jupiter", "--body", "venus"], d_px=(2.0, 0.0))
    assert r.exit_code == 0, r.output
    assert "jupiter  measured" in r.stdout and "venus    not in frame" in r.stdout
    assert "E " in r.stdout and "arcsec" in r.stdout


def test_the_command_appends_json_records(monkeypatch, tmp_path):
    import json

    out = tmp_path / "bodies.jsonl"
    args = ["--body", "jupiter", "--json", str(out)]
    r = _run_cli(monkeypatch, tmp_path, args)
    assert r.exit_code == 0, r.output
    rec = json.loads(out.read_text().splitlines()[0])
    assert rec["body"] == "jupiter" and rec["status"] == "measured"
    assert abs(rec["offset_east_arcsec"]) < 1 and rec["ephemeris"] == "builtin"
    assert rec["time_utc"] == (START + EXPOSURE / 2).utc.isot


def test_the_command_refuses_an_unknown_body_and_the_sun(monkeypatch, tmp_path):
    for name in ("sun", "ceres"):
        r = _run_cli(monkeypatch, tmp_path, ["--body", name])
        assert r.exit_code == 2 and "unknown body" in r.output


def test_the_command_needs_the_time_and_site_when_there_is_no_sidecar(monkeypatch, tmp_path):
    from typer.testing import CliRunner

    from okapi.cli import app

    raw = tmp_path / "bare.cr2"
    raw.write_bytes(b"x")
    r = CliRunner().invoke(app, ["bodies", str(raw)])
    assert r.exit_code == 2 and "--time" in r.output and "--lat" in r.output
