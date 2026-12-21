import json

import astropy.units as u
import pytest
from astropy.time import Time
from typer.testing import CliRunner

from okapi.camera.fake import BrightnessCamera
from okapi.cli import app
from okapi.clock import SimClock
from okapi.session.lights import run_lights
from okapi.sim_night import decode_npy


def camera(**kw):
    return BrightnessCamera(SimClock(Time("2026-06-21T04:30:00", scale="utc")), **kw)


def test_frames_land_in_the_lights_folder_numbered_with_sidecars(tmp_path):
    cam = camera()
    report = run_lights(cam, tmp_path, frames=3, exposure=5 * u.s, iso=1600, target="M42")
    names = sorted(p.name for p in (tmp_path / "lights").iterdir())
    assert names == [f"light_000{i}.{e}" for i in (1, 2, 3) for e in ("json", "npy")]
    side = json.loads((tmp_path / "lights" / "light_0002.json").read_text())
    assert side["kind"] == "light" and side["exposure_s"] == 5.0 and side["iso"] == 1600
    assert side["target"] == "M42"
    assert report.taken == 3 and all(c.settings.iso == 1600 for c in cam.captures)


def test_a_second_run_adds_to_the_folder_without_overwriting(tmp_path):
    run_lights(camera(), tmp_path, frames=2, exposure=1 * u.s, iso=800)
    run_lights(camera(), tmp_path, frames=2, exposure=1 * u.s, iso=800)
    assert len(list((tmp_path / "lights").glob("light_*.json"))) == 4
    assert (tmp_path / "lights" / "light_0004.json").exists()


def test_the_median_of_each_frame_is_reported_and_a_washed_out_one_warned_about(tmp_path):
    lines = []
    report = run_lights(
        camera(),
        tmp_path,
        frames=2,
        exposure=2 * u.s,
        iso=1600,
        decode=decode_npy,
        say=lines.append,
    )
    assert len(lines) == 2 and "of the range" in lines[0] and "2 s, ISO 1600" in lines[0]
    assert len(report.fractions) == 2
    assert any("bright" in w for w in report.warnings)  # 2 s of this camera's rate is 75 %
    dark = run_lights(
        camera(), tmp_path / "d", frames=1, exposure=0.1 * u.s, iso=1600, decode=decode_npy
    )
    assert not dark.warnings


def test_an_undecodable_frame_is_still_saved_with_one_warning(tmp_path):
    def broken(image):
        raise RuntimeError("no decoder")

    report = run_lights(camera(), tmp_path, frames=2, exposure=1 * u.s, iso=400, decode=broken)
    assert report.taken == 2 and len(list((tmp_path / "lights").glob("*.json"))) == 2
    assert sum("could not decode" in w for w in report.warnings) == 1


def test_a_long_exposure_warns_that_bulb_is_untested(tmp_path):
    report = run_lights(camera(), tmp_path, frames=1, exposure=60 * u.s, iso=1600)
    assert any("bulb" in w for w in report.warnings)


@pytest.mark.parametrize(("frames", "exposure"), [(0, 5 * u.s), (3, 0 * u.s)])
def test_nonsense_counts_and_lengths_are_refused(tmp_path, frames, exposure):
    with pytest.raises(ValueError):
        run_lights(camera(), tmp_path, frames=frames, exposure=exposure, iso=1600)


def test_the_cli_dry_run_takes_the_frames_and_prints_where(tmp_path):
    r = CliRunner().invoke(
        app, ["lights", "--frames", "3", "--exposure", "1", "--dry-run", "--out", str(tmp_path)]
    )
    assert r.exit_code == 0, r.output
    assert "frame 3/3" in r.stdout and f"3 frame(s) in {tmp_path / 'lights'}" in r.stdout
    assert len(list((tmp_path / "lights").glob("light_*.json"))) == 3


def test_the_cli_needs_a_count_and_a_length():
    r = CliRunner().invoke(app, ["lights", "--dry-run"])
    assert r.exit_code == 2


def test_the_cli_refuses_zero_frames(tmp_path):
    r = CliRunner().invoke(
        app, ["lights", "--frames", "0", "--exposure", "1", "--dry-run", "--out", str(tmp_path)]
    )
    assert r.exit_code == 2 and "at least 1" in r.output
