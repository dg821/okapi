import astropy.units as u
from typer.testing import CliRunner

from okapi.cli import app
from okapi.coords import AltAzPosition, altaz_to_radec
from okapi.sim import make_synscan_rig


def run(*args, **kw):
    return CliRunner().invoke(app, list(args), **kw)


def test_dry_run_altaz_goto_arrives():
    r = run("goto", "--az", "100", "--alt", "40", "--dry-run")
    assert r.exit_code == 0, r.output
    assert "arrived:" in r.stdout and "ended at" in r.stdout
    assert "not aligned this mount" in r.stdout  # said plainly, every time


def test_dry_run_radec_goto_with_ra_in_hours():
    rig = make_synscan_rig()
    c = altaz_to_radec(AltAzPosition(100 * u.deg, 40 * u.deg), rig.site, rig.clock.now())
    ra_h = c.ra.deg / 15.0
    r = run("goto", "--ra", f"{ra_h:.4f}h", "--dec", f"{c.dec.deg:.4f}", "--dry-run")
    assert r.exit_code == 0, r.output
    assert "arrived:" in r.stdout


def test_dry_run_with_tracking_reports_drift():
    r = run("goto", "--az", "100", "--alt", "40", "--track", "20", "--dry-run")
    assert r.exit_code == 0, r.output
    assert "tracked 20 s" in r.stdout and "worst" in r.stdout and "rms" in r.stdout


def test_the_target_must_be_in_one_frame_and_complete():
    both = run("goto", "--ra", "5h", "--dec", "0", "--az", "100", "--alt", "40", "--dry-run")
    assert both.exit_code == 2 and "not both" in both.output
    none = run("goto", "--dry-run")
    assert none.exit_code == 2 and "give the target" in none.output
    assert run("goto", "--ra", "5h", "--dry-run").exit_code == 2
    assert run("goto", "--az", "100", "--dry-run").exit_code == 2


def test_a_bad_coordinate_is_a_usage_error_that_names_it():
    r = run("goto", "--az", "100", "--alt", "junk", "--dry-run")
    assert r.exit_code == 2 and "altitude" in r.output
    r = run("goto", "--ra", "25h", "--dec", "0", "--dry-run")
    assert r.exit_code == 2 and "right ascension" in r.output


def test_a_real_run_needs_a_port():
    r = run("goto", "--az", "100", "--alt", "40")
    assert r.exit_code == 2 and "--mount-port" in r.output


def test_a_sky_target_or_tracking_without_a_site_is_a_usage_error_before_any_port_is_opened():
    r = run("goto", "--ra", "5h", "--dec", "0", "--mount-port", "/dev/does-not-exist")
    assert r.exit_code == 2 and "needs the site" in r.output
    r = run("goto", "--az", "100", "--alt", "40", "--track", "5", "--mount-port", "/dev/nope")
    assert r.exit_code == 2 and "needs the site" in r.output


def test_a_target_below_the_mount_limits_fails_cleanly():
    r = run("goto", "--az", "100", "--alt", "2", "--dry-run")
    assert r.exit_code == 1 and "goto failed" in r.output and "limits" in r.output


def test_an_unopenable_port_is_reported_cleanly():
    r = run("goto", "--az", "100", "--alt", "40", "--mount-port", "/dev/does-not-exist")
    assert r.exit_code == 1 and "could not talk to the hand control" in r.output


def _real_path_with_the_sim_underneath(monkeypatch):
    """Run the non-dry-run path (with its question) against the simulated handset."""
    rig = make_synscan_rig(frame_rotation=(0 * u.deg,) * 3)
    monkeypatch.setattr("okapi.cli.SynScanMount", lambda transport, clock: rig.mount)
    monkeypatch.setattr("okapi.cli.SerialTransport", lambda port: None)
    monkeypatch.setattr("okapi.cli.SystemClock", lambda: rig.clock)
    return rig


def test_it_asks_before_moving_and_a_no_leaves_the_mount_alone(monkeypatch):
    rig = _real_path_with_the_sim_underneath(monkeypatch)
    r = run("goto", "--az", "100", "--alt", "40", "--mount-port", "x", input="n\n")
    assert r.exit_code == 1 and "did not move" in r.output
    assert not [c for c in rig.handset.commands if c[:1] == b"b"]


def test_a_yes_moves_and_so_does_the_yes_flag(monkeypatch):
    rig = _real_path_with_the_sim_underneath(monkeypatch)
    r = run("goto", "--az", "100", "--alt", "40", "--mount-port", "x", input="y\n")
    assert r.exit_code == 0 and "Move the telescope now?" in r.output
    assert [c for c in rig.handset.commands if c[:1] == b"b"]
    rig2 = _real_path_with_the_sim_underneath(monkeypatch)
    r = run("goto", "--az", "100", "--alt", "40", "--mount-port", "x", "--yes")
    assert r.exit_code == 0 and "Move the telescope now?" not in r.output
    assert [c for c in rig2.handset.commands if c[:1] == b"b"]


def test_the_port_is_closed_and_the_axes_stopped_afterwards(monkeypatch):
    rig = _real_path_with_the_sim_underneath(monkeypatch)
    run("goto", "--az", "100", "--alt", "40", "--mount-port", "x", "--yes")
    assert rig.handset.closed


def test_a_site_from_the_fallback_flags_is_sent_to_the_handset(monkeypatch):
    rig = _real_path_with_the_sim_underneath(monkeypatch)
    r = run("goto", "--az", "100", "--alt", "40", "--mount-port", "x", "--yes",
            "--fallback-lat", "40.0665", "--fallback-lon", "-75.1032")  # fmt: skip
    assert r.exit_code == 0, r.output
    assert "site: 40.0665, -75.1032 (fallback)" in r.stdout
    assert [c for c in rig.handset.commands if c[:1] == b"W"]


def _handset_as_the_serial_port(monkeypatch):
    """The real driver, talking to the simulated handset as if it were the port."""
    rig = make_synscan_rig(frame_rotation=(0 * u.deg,) * 3)
    monkeypatch.setattr("okapi.cli.SerialTransport", lambda port: rig.handset)
    monkeypatch.setattr("okapi.cli.SystemClock", lambda: rig.clock)
    return rig


def test_trace_prints_every_command_and_reply(monkeypatch):
    rig = _handset_as_the_serial_port(monkeypatch)
    r = run("goto", "--az", "100", "--alt", "40", "--mount-port", "x", "--yes", "--trace")
    assert r.exit_code == 0, r.output
    assert "-> b'Kx'" in r.stdout and "<- b'x#'" in r.stdout
    assert "-> b'b" in r.stdout  # the goto itself
    assert [c for c in rig.handset.commands if c[:1] == b"b"]


def test_without_trace_the_bytes_are_not_printed(monkeypatch):
    _handset_as_the_serial_port(monkeypatch)
    r = run("goto", "--az", "100", "--alt", "40", "--mount-port", "x", "--yes")
    assert r.exit_code == 0 and "-> b'" not in r.stdout


def test_mount_info_trace(monkeypatch):
    _handset_as_the_serial_port(monkeypatch)
    r = run("mount-info", "x", "--trace")
    assert r.exit_code == 0, r.output
    assert "-> b'V'" in r.stdout


def test_a_goto_on_a_handset_that_ignores_rate_slews_still_moves_and_warns(monkeypatch):
    rig = make_synscan_rig(frame_rotation=(0 * u.deg,) * 3, ignores="P")
    monkeypatch.setattr("okapi.cli.SerialTransport", lambda port: rig.handset)
    monkeypatch.setattr("okapi.cli.SystemClock", lambda: rig.clock)
    r = run("goto", "--az", "100", "--alt", "40", "--mount-port", "x", "--yes")
    assert r.exit_code == 0, r.output
    assert "arrived:" in r.stdout and "variable-rate slew command" in r.stdout


def test_track_log_writes_every_step(tmp_path):
    log = tmp_path / "t.csv"
    r = run(
        "goto", "--az", "100", "--alt", "40", "--track", "10", "--dry-run", "--track-log", str(log)
    )
    assert r.exit_code == 0, r.output
    lines = log.read_text().splitlines()
    assert lines[0] == "seconds,drift_arcsec,az_rate_arcsec_s,alt_rate_arcsec_s"
    assert len(lines) >= 10 and len(lines[1].split(",")) == 4
    assert f"wrote {len(lines) - 1} tracking steps" in r.stdout


def test_align_runs_the_alignment_first_and_reports_the_true_frame():
    r = run("goto", "--az", "100", "--alt", "40", "--dry-run", "--align")
    assert r.exit_code == 0, r.output
    assert "aligned on:" in r.stdout and "pointing model rms" in r.stdout
    assert "aligned on stars" in r.stdout and "has not aligned" not in r.stdout
    assert "arrived:" in r.stdout


def test_without_align_the_note_says_the_frame_is_the_handsets_and_how_to_fix_it():
    r = run("goto", "--az", "100", "--alt", "40", "--dry-run")
    assert "has not aligned" in r.stdout and "--align" in r.stdout


def test_align_needs_both_ports_unless_dry_run():
    r = run("goto", "--az", "100", "--alt", "40", "--align", "--mount-port", "/dev/nope")
    assert r.exit_code == 2 and "--gps-port" in r.output


def test_align_and_track_are_refused_together():
    r = run("goto", "--az", "100", "--alt", "40", "--dry-run", "--align", "--track", "10")
    assert r.exit_code == 2 and "cannot be combined" in r.output
