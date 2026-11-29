import astropy.units as u
import numpy as np
import pytest
from astropy.time import Time
from tests.test_astap import CENTER, FakeAstap, fake_decoder
from typer.testing import CliRunner

import okapi.cli as cli
from okapi.bench import frame_stats, snap, solve_file
from okapi.camera.base import CameraError, ExposureSettings
from okapi.camera.fake import FakeCamera
from okapi.cli import app
from okapi.clock import SimClock
from okapi.solve.astap import AstapSolver

SETTINGS = ExposureSettings(2 * u.s, 1600)


def clock():
    return SimClock(Time("2026-11-28T05:00:00", scale="utc"))


def test_snap_stores_the_raw_bytes_and_reports_statistics(tmp_path):
    cam = FakeCamera(clock(), image_for=lambda s: b"RAWDATA" * 100)
    res = snap(cam, SETTINGS, tmp_path / "out", decode=fake_decoder)
    assert res.path.name == "snap_20261128T050000.cr2"
    assert res.path.read_bytes() == b"RAWDATA" * 100 and res.size_bytes == 700
    assert res.stats is not None and res.stats.shape == (80, 120)
    assert 90 < res.stats.median < 110
    assert not list(tmp_path.rglob("*.part"))


def test_snap_keeps_the_frame_when_decoding_fails(tmp_path):
    def broken(_img):
        raise RuntimeError("bad raw")

    res = snap(FakeCamera(clock()), SETTINGS, tmp_path, decode=broken)
    assert res.path.exists() and res.stats is None and "bad raw" in res.stats_error


def test_snap_propagates_camera_errors_and_writes_nothing(tmp_path):
    with pytest.raises(CameraError):
        snap(FakeCamera(clock(), fail_after=0), SETTINGS, tmp_path)
    assert not list(tmp_path.glob("*"))


def test_frame_stats_counts_saturated_pixels():
    d = np.full((10, 10), 5.0)
    d[:3, :3] = 1000.0
    st = frame_stats(d)
    assert st.maximum == 1000.0 and st.pixels_at_maximum == 9 and st.median == 5.0


def test_solve_file_returns_center_and_pixel_scale(tmp_path):
    f = tmp_path / "x.cr2"
    f.write_bytes(b"RAW")
    rep = solve_file(f, AstapSolver(run=FakeAstap(), decode=fake_decoder), SETTINGS)
    assert rep.center.separation(CENTER).to_value(u.arcsec) < 0.01
    assert rep.pixel_scale.to_value(u.arcsec) == pytest.approx(1.48, rel=0.01)


# -- command line --------------------------------------------------------------------------
def test_snap_command_reports_the_file(tmp_path, monkeypatch):
    monkeypatch.setattr(
        cli, "_make_camera", lambda: FakeCamera(clock(), image_for=lambda s: b"X" * 5)
    )
    r = CliRunner().invoke(app, ["snap", "--out", str(tmp_path), "--exposure", "1"])
    assert r.exit_code == 0, r.output
    assert "saved" in r.stdout and "snap_20261128T050000.cr2" in r.stdout
    assert "could not decode" in r.output  # not a real RAW: reported, not fatal


def test_snap_command_reports_camera_failure_cleanly(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "_make_camera", lambda: FakeCamera(clock(), fail_after=0))
    r = CliRunner().invoke(app, ["snap", "--out", str(tmp_path)])
    assert r.exit_code == 1 and "camera error" in r.output


def test_solve_command_prints_position_and_scale(tmp_path, monkeypatch):
    f = tmp_path / "x.cr2"
    f.write_bytes(b"RAW")
    seen = {}

    def make(astap_path, focal_length, hint, radius):
        seen.update(path=astap_path, focal=focal_length, hint=hint, radius=radius)
        return AstapSolver(run=FakeAstap(), decode=fake_decoder)

    monkeypatch.setattr(cli, "_make_solver", make)
    r = CliRunner().invoke(
        app, ["solve", str(f), "--focal-length", "50", "--ra", "210", "--dec", "-3"]
    )
    assert r.exit_code == 0, r.output
    assert "solved: RA" in r.stdout and "1.48 arcsec/px" in r.stdout
    assert seen["focal"] == 50.0 and seen["hint"] is not None and seen["path"] == "astap_cli"


def test_solve_command_failure_and_bad_arguments(tmp_path, monkeypatch):
    f = tmp_path / "x.cr2"
    f.write_bytes(b"RAW")
    monkeypatch.setattr(
        cli,
        "_make_solver",
        lambda *a: AstapSolver(run=FakeAstap(1), decode=fake_decoder, blind_fallback=False),
    )
    r = CliRunner().invoke(app, ["solve", str(f)])
    assert r.exit_code == 1 and "solve failed" in r.output
    r = CliRunner().invoke(app, ["solve", str(f), "--ra", "10"])
    assert r.exit_code == 2 and "both --ra and --dec" in r.output
    r = CliRunner().invoke(app, ["solve", str(tmp_path / "missing.cr2")])
    assert r.exit_code == 1 and "solve failed" in r.output
