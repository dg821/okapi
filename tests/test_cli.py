import pytest
from astropy.time import Time
from typer.testing import CliRunner

from okapi import __version__
from okapi.cli import app


def test_version_command():
    result = CliRunner().invoke(app, ["version"])
    assert result.exit_code == 0
    assert result.stdout.strip() == __version__


def test_calibrate_dry_run_reports_stars_and_accuracy():
    result = CliRunner().invoke(app, ["calibrate", "--dry-run"])
    assert result.exit_code == 0, result.output
    assert "aligned on:" in result.stdout
    assert "pointing model rms" in result.stdout
    assert "verification on" in result.stdout


def test_calibrate_without_ports_or_dry_run_refuses():
    result = CliRunner().invoke(app, ["calibrate"])
    assert result.exit_code == 2
    assert "--mount-port" in result.output


def test_mount_info_dry_run_prints_the_handset_report():
    result = CliRunner().invoke(app, ["mount-info", "--dry-run"])
    assert result.exit_code == 0, result.output
    for expected in (
        "firmware: 3.38.00",
        "DOB GOTO series",
        "aligned: no",
        "az/alt:",
        "UTC",
        "handset ra/dec:",
    ):
        assert expected in result.stdout
    # a fresh simulated handset has never had its clock set: reported, not a crash
    assert "not set" in result.stdout


def test_mount_info_on_an_older_handset_reports_what_it_answered_and_what_it_did_not(monkeypatch):
    from okapi.mount.synscan_protocol import Version
    from okapi.sim import make_synscan_rig

    monkeypatch.setattr(
        "okapi.cli.make_synscan_rig",
        lambda: make_synscan_rig(firmware=Version(2, 2, 0), model=1, ignores="wht"),
    )
    result = CliRunner().invoke(app, ["mount-info", "--dry-run"])
    assert result.exit_code == 0, result.output
    out = result.stdout
    assert "firmware: 2.2 (older handset" in out
    assert out.count("no answer") == 3  # tracking mode, location and time
    assert "az/alt:" in out and "handset ra/dec:" in out
    assert "warning: older handset firmware" in out


def test_mount_info_needs_a_port_or_dry_run():
    result = CliRunner().invoke(app, ["mount-info"])
    assert result.exit_code == 2
    assert "serial port" in result.output


def test_mount_info_reports_an_unopenable_port_cleanly():
    result = CliRunner().invoke(app, ["mount-info", "/dev/does-not-exist"])
    assert result.exit_code == 1
    assert "could not talk to the hand control" in result.output


def test_mount_info_sends_only_queries():
    from okapi.mount.synscan_sim import FakeHandset  # noqa: F401  (documents what is simulated)
    from okapi.sim import make_synscan_rig

    rig = make_synscan_rig()
    rig.mount.read_report()
    allowed = {b"K", b"V", b"m", b"J", b"z", b"t", b"w", b"h", b"e"}
    assert {c[:1] for c in rig.handset.commands} <= allowed


# -- the solve hint, as RA/Dec or as Az/Alt ------------------------------------------------------
def _solve_hint(*args):
    """The hint `solve` would hand the solver, captured instead of running ASTAP."""
    from unittest import mock

    seen = {}

    def fake(path, settings, astap, focal, hint, radius):
        seen["hint"], seen["radius"] = hint, radius

    with mock.patch("okapi.cli._run_solve", fake), mock.patch("pathlib.Path.stat") as st:
        st.return_value.st_mtime = Time("2026-11-30T03:27:30").unix
        r = CliRunner().invoke(app, ["solve", "x.cr2", *args])
    return r, seen.get("hint")


def test_solve_takes_an_ra_dec_hint_in_degrees_or_sexagesimal():
    _, a = _solve_hint("--ra", "83.8208", "--dec", "-5.3911")
    _, b = _solve_hint("--ra", "5h35m17s", "--dec", "-5d23m28s")
    assert a is not None and b is not None and a.separation(b).arcsec < 5


def test_solve_takes_an_az_alt_hint_and_turns_it_into_sky_for_the_site_and_time():
    r, hint = _solve_hint(
        "--az", "90", "--alt", "45", "--lat", "40", "--lon", "-105", "--time", "2026-11-30T03:27:30"
    )
    assert r.exit_code == 0, r.output
    assert hint is not None and hint.dec.deg == pytest.approx(26.98, abs=0.05)
    assert "az 90.00 alt 45.00" in r.output


def test_an_az_alt_hint_without_a_time_uses_the_file_time_and_says_so():
    r, hint = _solve_hint("--az", "90", "--alt", "45", "--lat", "40", "--lon", "-105")
    assert r.exit_code == 0 and hint is not None
    assert "modification date" in r.output


@pytest.mark.parametrize(
    "args, text",
    [
        (["--az", "90", "--alt", "45"], "--lat and --lon"),
        (["--az", "90"], "both --az and --alt"),
        (["--ra", "10"], "both --ra and --dec"),
        (["--ra", "10", "--dec", "1", "--az", "1", "--alt", "2"], "not both"),
        (["--ra", "junk", "--dec", "1"], "right ascension"),
        (["--az", "1", "--alt", "99", "--lat", "40", "--lon", "1"], "altitude"),
    ],
)
def test_bad_solve_hints_are_usage_errors(args, text):
    r, _ = _solve_hint(*args)
    assert r.exit_code == 2 and text in r.output


# -- okapi focus -------------------------------------------------------------------------------
def test_focus_dry_run_walks_through_the_best_focus_and_reports_it():
    r = CliRunner().invoke(app, ["focus", "--dry-run"])
    assert r.exit_code == 0, r.output
    lines = [ln for ln in r.stdout.splitlines() if ln[:3].strip().isdigit()]
    assert len(lines) == 11
    assert "better" in lines[2] and "WORSE" in lines[8]
    assert "smallest size" in r.stdout and "frame 6 of 11" in r.stdout


def test_focus_dry_run_honours_a_frame_count():
    r = CliRunner().invoke(app, ["focus", "--dry-run", "--frames", "3"])
    assert r.exit_code == 0, r.output
    assert len([ln for ln in r.stdout.splitlines() if ln[:3].strip().isdigit()]) == 3


def test_focus_reports_a_camera_that_fails(monkeypatch):
    from okapi.camera.fake import FakeCamera
    from okapi.clock import SimClock

    cam = FakeCamera(SimClock(Time("2026-06-21T04:30:00", scale="utc")), fail_after=0)
    monkeypatch.setattr("okapi.cli._make_camera", lambda: cam)
    r = CliRunner().invoke(app, ["focus", "--frames", "2"])
    assert r.exit_code == 1 and "camera error" in r.output


def test_focus_reports_a_frame_it_cannot_decode(monkeypatch):
    from okapi.camera.fake import FakeCamera
    from okapi.clock import SimClock

    cam = FakeCamera(SimClock(Time("2026-06-21T04:30:00", scale="utc")))  # not a real RAW
    monkeypatch.setattr("okapi.cli._make_camera", lambda: cam)
    r = CliRunner().invoke(app, ["focus", "--frames", "1"])
    assert r.exit_code == 1 and "could not read the frame" in r.output


def test_mount_info_checks_the_handsets_site_and_time_against_the_gps(monkeypatch):
    import astropy.units as u

    from okapi.coords import AltAzPosition
    from okapi.sim import make_synscan_rig

    rig = make_synscan_rig(frame_rotation=(0 * u.deg,) * 3)
    rig.mount.set_site(rig.site)
    rig.mount.set_time(rig.clock.now())
    rig.mount.slew_altaz(AltAzPosition(100 * u.deg, 40 * u.deg))
    rig.mount.wait_until_settled(120 * u.s)
    monkeypatch.setattr("okapi.cli.SerialTransport", lambda port: rig.handset)
    monkeypatch.setattr("okapi.cli.SystemClock", lambda: rig.clock)
    args = ["mount-info", "x", "--fallback-lat", "40.0", "--fallback-lon", "-105.0"]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    assert "check: the handset's site and clock agree" in result.stdout
    wrong = CliRunner().invoke(app, [*args[:3], "41.65", *args[4:]])
    assert "check: the handset's RA/Dec differs" in wrong.stdout


def test_mount_info_without_a_site_does_not_check():
    result = CliRunner().invoke(app, ["mount-info", "--dry-run"])
    assert result.exit_code == 0 and "check:" not in result.stdout


def test_scan_accepts_the_aimed_mode_and_leaves_solving_off():
    r = CliRunner().invoke(
        app,
        [
            "scan", "--ra-min", "80", "--ra-max", "81", "--dec-min", "-2", "--dec-max", "-1",
            "--exposure", "5", "--mode", "aimed", "--dry-run", "--focal-length", "1200",
        ],
    )  # fmt: skip
    assert r.exit_code == 0, r.output
    assert "plate-solved: 0" in r.stdout


def test_scan_refuses_an_unknown_mode():
    r = CliRunner().invoke(
        app, ["scan", "--az-min", "1", "--az-max", "2", "--alt-min", "30", "--alt-max", "31",
              "--focal-length", "1200", "--exposure", "5", "--mode", "nonsense", "--dry-run"],
    )  # fmt: skip
    assert r.exit_code == 2 and "--mode must be one of" in r.output


def test_calibrate_accepts_trace_in_a_dry_run():
    r = CliRunner().invoke(app, ["calibrate", "--dry-run", "--trace"])
    assert r.exit_code == 0, r.output


def test_calibration_commands_accept_the_focal_length_with_a_barlow():
    for args in (
        ["calibrate", "--dry-run", "--focal-length", "2400"],
        ["goto", "--dry-run", "--align", "--az", "100", "--alt", "40", "--focal-length", "2400"],
    ):
        r = CliRunner().invoke(app, args)
        assert r.exit_code == 0, (args, r.output)


def test_alignment_frames_default_to_a_short_sensitive_exposure():
    import inspect

    from okapi.hardware import ALIGN_EXPOSURE_S, ALIGN_ISO, make_hardware_rig

    # untracked stars trail ~15 arcsec/s at 2400 mm; the plate solver needs them nearly round
    assert ALIGN_EXPOSURE_S <= 1.0 and ALIGN_ISO >= 3200
    defaults = inspect.signature(make_hardware_rig).parameters
    assert defaults["exposure"].default.to_value("s") == ALIGN_EXPOSURE_S
    assert defaults["iso"].default == ALIGN_ISO
    help_text = CliRunner().invoke(app, ["calibrate", "--help"]).output
    assert "0.5" in help_text and "6400" in help_text
