import astropy.units as u
import pytest
from typer.testing import CliRunner

from okapi.cli import app
from okapi.coords import AltAzPosition
from okapi.mount.base import MountError
from okapi.session.ratetest import RateTestError, run_ratetest
from okapi.sim import make_synscan_rig


def rig(**kw):
    r = make_synscan_rig(frame_rotation=(0 * u.deg,) * 3, **kw)
    r.mount.slew_altaz(AltAzPosition(100 * u.deg, 40 * u.deg))
    r.mount.wait_until_settled(120 * u.s)
    return r


def test_a_faithful_handset_turns_each_axis_at_the_commanded_rate_both_ways():
    r = rig()
    results = run_ratetest(r.mount, r.clock, rate=30.0, seconds=6.0)
    assert [x.axis for x in results] == ["az", "az", "alt", "alt"]
    assert [x.commanded for x in results] == [30.0, -30.0, 30.0, -30.0]
    for x in results:
        assert x.ratio == pytest.approx(1.0, abs=0.03)
        assert x.lag == pytest.approx(0.0, abs=0.6)


def test_a_handset_that_turns_slower_than_told_shows_the_factor():
    r = rig(rate_scale=0.6)
    results = run_ratetest(r.mount, r.clock, rate=30.0, seconds=6.0)
    for x in results:
        assert x.ratio == pytest.approx(0.6, abs=0.03)


def test_the_axes_are_stopped_afterwards():
    r = rig()
    run_ratetest(r.mount, r.clock, rate=30.0, seconds=4.0)
    here = r.mount.get_altaz()
    r.clock.sleep(20)
    assert r.mount.get_altaz().separation(here) < 1 * u.arcsec


def test_the_axes_are_stopped_even_when_a_measurement_fails():
    from okapi.session.ratetest import measure_axis

    r = rig()
    real = r.mount.get_altaz
    calls = {"n": 0}

    class BoomError(RuntimeError):
        pass

    def breaks_on_the_second_read():
        calls["n"] += 1
        if calls["n"] >= 2:
            raise BoomError
        return real()

    r.mount.get_altaz = breaks_on_the_second_read  # type: ignore[method-assign]
    with pytest.raises(BoomError):
        measure_axis(r.mount, r.clock, "az", 30.0, 6.0)
    sent = [c for c in r.handset.commands if c[:1] == b"P"]
    assert sent[-1][4:6] == b"\x00\x00" and sent[-2][4:6] == b"\x00\x00"  # both axes stopped
    assert any(c[4:6] != b"\x00\x00" for c in sent)  # after it had really started one


def test_a_tube_near_the_altitude_limits_is_refused_before_anything_turns():
    r = make_synscan_rig(frame_rotation=(0 * u.deg,) * 3)
    r.mount.slew_altaz(AltAzPosition(0 * u.deg, 6 * u.deg))
    r.mount.wait_until_settled(120 * u.s)
    with pytest.raises(RateTestError, match="altitude"):
        run_ratetest(r.mount, r.clock)


@pytest.mark.parametrize(("rate", "seconds"), [(0.0, 6.0), (500.0, 6.0), (30.0, 1.0), (30.0, 99.0)])
def test_silly_rates_and_durations_are_refused(rate, seconds):
    r = rig()
    with pytest.raises(RateTestError):
        run_ratetest(r.mount, r.clock, rate=rate, seconds=seconds)


def test_setting_rates_by_hand_is_refused_while_tracking():
    r = rig()
    r.mount.set_site(r.site)
    r.mount.start_tracking()
    with pytest.raises(MountError, match="stop tracking"):
        r.mount.set_axis_rates(10 * u.arcsec / u.s, 0 * u.arcsec / u.s)


def test_the_cli_dry_run_prints_a_line_per_axis_and_direction():
    result = CliRunner().invoke(app, ["ratetest", "--dry-run"])
    assert result.exit_code == 0, result.output
    assert result.stdout.count("arcsec/s commanded") == 4
    assert "az: applies 100 %" in result.stdout and "alt: applies 100 %" in result.stdout


def test_the_cli_asks_first_and_a_no_leaves_the_mount_alone(monkeypatch):
    sim = rig()
    monkeypatch.setattr("okapi.cli.SerialTransport", lambda port: sim.handset)
    monkeypatch.setattr("okapi.cli.SystemClock", lambda: sim.clock)
    before = len(sim.handset.commands)
    result = CliRunner().invoke(app, ["ratetest", "--mount-port", "x"], input="n\n")
    assert result.exit_code == 1 and "did not move" in result.output
    assert not [c for c in sim.handset.commands[before:] if c[:1] == b"P" and c[4:6] != b"\x00\x00"]


def test_the_cli_runs_against_the_handset_with_yes(monkeypatch):
    sim = rig(rate_scale=0.5)
    monkeypatch.setattr("okapi.cli.SerialTransport", lambda port: sim.handset)
    monkeypatch.setattr("okapi.cli.SystemClock", lambda: sim.clock)
    result = CliRunner().invoke(app, ["ratetest", "--mount-port", "x", "--yes"])
    assert result.exit_code == 0, result.output
    assert "applies 50 %" in result.stdout


def test_resending_the_rate_sends_it_again_and_still_measures_it():
    r = rig()
    before = len([c for c in r.handset.commands if c[:1] == b"P"])
    results = run_ratetest(r.mount, r.clock, rate=15.0, seconds=8.0, resend=1.5)
    sent = len([c for c in r.handset.commands if c[:1] == b"P"]) - before
    plain = rig()
    base = len([c for c in plain.handset.commands if c[:1] == b"P"])
    run_ratetest(plain.mount, plain.clock, rate=15.0, seconds=8.0)
    assert sent > len([c for c in plain.handset.commands if c[:1] == b"P"]) - base
    assert all(x.ratio == pytest.approx(1.0, abs=0.05) for x in results)


def test_a_negative_resend_is_refused():
    r = rig()
    with pytest.raises(RateTestError, match="resend"):
        run_ratetest(r.mount, r.clock, resend=-1.0)
