import astropy.units as u
import pytest

from okapi.coords import AltAzPosition, altaz_to_radec
from okapi.mount.synscan_protocol import Version
from okapi.session.goto import GotoDeclinedError, GotoError, run_goto
from okapi.sim import make_synscan_rig


@pytest.fixture
def rig():
    return make_synscan_rig(frame_rotation=(0 * u.deg,) * 3)


def target(rig, az=100.0, alt=40.0) -> AltAzPosition:
    return AltAzPosition(az * u.deg, alt * u.deg)


def sent(rig, letter: bytes) -> list[bytes]:
    return [c for c in rig.handset.commands if c[:1] == letter]


def test_an_altaz_goto_arrives_and_reports_the_error(rig):
    lines: list[str] = []
    result = run_goto(rig.mount, rig.clock, altaz=target(rig), say=lines.append)
    assert result.arrived.separation(target(rig)).to_value(u.arcsec) < 5
    assert result.error.to_value(u.arcsec) < 5
    assert result.seconds > 0
    assert result.track is None
    assert lines[0].startswith("now:") and lines[1].startswith("target:")
    assert any(line.startswith("arrived:") for line in lines)


def test_an_radec_goto_needs_the_site_and_lands_on_the_sky_position(rig):
    sky = altaz_to_radec(target(rig), rig.site, rig.clock.now())
    result = run_goto(rig.mount, rig.clock, radec=sky, site=rig.site)
    # The arrival time is a guess from an assumed slew rate (2 deg/s here, 3 in the simulator),
    # and the sky moves 15 arcsec per second: a few seconds' mistake is a minute or two of arc.
    assert result.error.to_value(u.arcsec) < 120
    assert sent(rig, b"W") and sent(rig, b"H")  # the site and time reached the handset


def test_the_site_and_time_are_sent_before_any_motion(rig):
    run_goto(rig.mount, rig.clock, altaz=target(rig), site=rig.site)
    letters = [c[:1] for c in rig.handset.commands]
    assert letters.index(b"W") < letters.index(b"b") and letters.index(b"H") < letters.index(b"b")


def test_a_sky_target_without_a_site_is_refused_before_moving(rig):
    sky = altaz_to_radec(target(rig), rig.site, rig.clock.now())
    with pytest.raises(GotoError, match="site"):
        run_goto(rig.mount, rig.clock, radec=sky)
    assert not sent(rig, b"b")


def test_tracking_without_a_site_is_refused_before_moving(rig):
    with pytest.raises(GotoError, match="site"):
        run_goto(rig.mount, rig.clock, altaz=target(rig), track=10 * u.s)
    assert not sent(rig, b"b")


def test_exactly_one_target_must_be_given(rig):
    sky = altaz_to_radec(target(rig), rig.site, rig.clock.now())
    with pytest.raises(ValueError, match="exactly one"):
        run_goto(rig.mount, rig.clock)
    with pytest.raises(ValueError, match="exactly one"):
        run_goto(rig.mount, rig.clock, altaz=target(rig), radec=sky, site=rig.site)


@pytest.mark.parametrize("alt", [2.0, 89.5, -10.0])
def test_a_target_outside_the_altitude_limits_is_refused_before_moving(rig, alt):
    with pytest.raises(GotoError, match="limits"):
        run_goto(rig.mount, rig.clock, altaz=target(rig, alt=alt))
    assert not sent(rig, b"b")


def test_a_declined_confirmation_leaves_the_mount_alone(rig):
    with pytest.raises(GotoDeclinedError, match="did not move"):
        run_goto(rig.mount, rig.clock, altaz=target(rig), confirm=lambda: False)
    assert not sent(rig, b"b")


def test_the_confirmation_is_asked_once_after_the_plan_is_shown(rig):
    asked: list[int] = []
    lines: list[str] = []
    run_goto(
        rig.mount,
        rig.clock,
        altaz=target(rig),
        confirm=lambda: bool(asked.append(len(lines)) or True),
        say=lines.append,
    )
    assert len(asked) == 1 and asked[0] >= 3  # now / target / distance were already said


def test_a_slew_that_never_finishes_is_cancelled(rig):
    with pytest.raises(GotoError, match="cancelled"):
        run_goto(rig.mount, rig.clock, altaz=target(rig, az=170.0), timeout=2 * u.s)
    assert sent(rig, b"M")  # the handset was told to stop


def test_progress_is_reported_while_slewing(rig):
    lines: list[str] = []
    run_goto(rig.mount, rig.clock, altaz=target(rig, az=170.0), say=lines.append)
    assert sum(line.strip().startswith("slewing") for line in lines) >= 3


def test_tracking_after_arriving_holds_the_sky_position_and_then_stops(rig):
    sky = altaz_to_radec(target(rig), rig.site, rig.clock.now())
    result = run_goto(rig.mount, rig.clock, radec=sky, site=rig.site, track=30 * u.s)
    assert result.track is not None
    assert result.track.steps >= 29
    assert result.track.drift.to_value(u.arcsec) < 5
    assert not rig.mount.is_tracking  # switched off again
    here = rig.physical.true_altaz()
    rig.clock.sleep(20)
    assert rig.physical.true_altaz().separation(here).to_value(u.arcsec) < 1e-3  # axes stopped


def test_without_tracking_the_sky_drifts_off_so_the_tracking_test_means_something(rig):
    run_goto(rig.mount, rig.clock, altaz=target(rig))
    rig.mount.set_site(rig.site)  # RA/Dec needs the site
    first = rig.mount.get_radec()
    rig.clock.sleep(60)
    assert rig.mount.get_radec().separation(first).to_value(u.arcsec) > 300


# -- an older handset that ignores location and time ---------------------------------------------
def test_a_goto_on_an_older_handset_warns_and_still_moves():
    r = make_synscan_rig(
        frame_rotation=(0 * u.deg,) * 3, firmware=Version(2, 2, 0), model=1, ignores="WHwht"
    )
    result = run_goto(r.mount, r.clock, altaz=target(r), site=r.site)
    assert result.error.to_value(u.arcsec) < 5
    assert any("location" in w for w in r.mount.warnings)


def test_a_handset_that_does_not_answer_the_goto_is_an_error_not_a_hang():
    r = make_synscan_rig(frame_rotation=(0 * u.deg,) * 3, ignores="L")
    with pytest.raises(Exception, match="did not answer"):
        run_goto(r.mount, r.clock, altaz=target(r))


def test_tracking_on_a_handset_that_ignores_rate_slews_fails_after_the_goto_worked():
    from okapi.mount.base import MountError

    r = make_synscan_rig(frame_rotation=(0 * u.deg,) * 3, ignores="P")
    sky = altaz_to_radec(target(r), r.site, r.clock.now())
    with pytest.raises(MountError, match="variable-rate"):
        run_goto(r.mount, r.clock, radec=sky, site=r.site, track=10 * u.s)
    assert [c for c in r.handset.commands if c[:1] == b"b"]  # it did go there


# -- a handset whose L never says the goto has ended ---------------------------------------------
def test_a_goto_returns_on_a_handset_whose_l_stays_busy():
    r = make_synscan_rig(frame_rotation=(0 * u.deg,) * 3, l_stuck=True)
    result = run_goto(r.mount, r.clock, altaz=target(r), timeout=120 * u.s)
    assert result.error.to_value(u.arcsec) < 5
    assert any("kept answering" in w for w in r.mount.warnings)


def test_a_goto_with_tracking_returns_on_a_handset_whose_l_stays_busy():
    r = make_synscan_rig(frame_rotation=(0 * u.deg,) * 3, l_stuck=True)
    sky = altaz_to_radec(target(r), r.site, r.clock.now())
    result = run_goto(r.mount, r.clock, radec=sky, site=r.site, track=20 * u.s)
    assert result.track is not None and result.track.drift.to_value(u.arcsec) < 5


def test_a_goto_in_the_negative_direction_still_lands_on_an_older_handset():
    r = make_synscan_rig(
        frame_rotation=(0 * u.deg,) * 3,
        l_stuck=True,
        overshoot=3.0,
        firmware=Version(2, 2, 0),
        model=1,
    )
    run_goto(r.mount, r.clock, altaz=AltAzPosition(90 * u.deg, 50 * u.deg))
    result = run_goto(r.mount, r.clock, altaz=AltAzPosition(30 * u.deg, 30 * u.deg))
    assert result.error.to_value(u.arcsec) < 5  # not the 3 deg the handset leaves on its own


def test_the_tracking_report_has_the_worst_and_rms_drift_and_every_sample(rig):
    sky = altaz_to_radec(target(rig), rig.site, rig.clock.now())
    result = run_goto(rig.mount, rig.clock, radec=sky, site=rig.site, track=20 * u.s)
    t = result.track
    assert t is not None and len(t.samples) == t.steps >= 19
    assert t.worst >= t.drift and t.worst >= t.rms
    assert t.worst.to_value(u.arcsec) == pytest.approx(max(d for _, d in t.samples))


def test_tracking_stays_close_when_each_step_takes_longer_than_the_period(rig):
    """The older handset's exchanges make a step about 1.5 s, not the 1 s the loop sleeps."""
    sky = altaz_to_radec(target(rig), rig.site, rig.clock.now())
    real_step = rig.mount.track_step

    def slow_step() -> None:
        real_step()
        rig.clock.sleep(0.5)  # the reads and rate commands that take the time on the real mount

    rig.mount.track_step = slow_step  # type: ignore[method-assign]
    t = run_goto(rig.mount, rig.clock, radec=sky, site=rig.site, track=60 * u.s).track
    assert t is not None
    assert t.worst.to_value(u.arcsec) < 15
    assert len(t.rates) == len(t.samples)
    assert all(abs(a) < 30 and abs(b) < 30 for a, b in t.rates)  # near the sky rate, no swinging


def test_the_commanded_rate_follows_the_target_not_a_multiple_of_it(rig):
    sky = altaz_to_radec(target(rig, 270.0, 40.0), rig.site, rig.clock.now())
    t = run_goto(rig.mount, rig.clock, radec=sky, site=rig.site, track=30 * u.s).track
    assert t is not None
    az = [a for a, _ in t.rates[5:]]
    assert 5 < sum(az) / len(az) < 15  # about 9.7 arcsec/s at this place in the sky


def legacy_rig(**kw):
    from okapi.mount.synscan_protocol import Version

    return make_synscan_rig(
        frame_rotation=(0 * u.deg,) * 3, firmware=Version(2, 2, 0), model=1, **kw
    )


def test_a_handset_that_loses_motion_on_every_rate_command_still_tracks_closely():
    """Measured on the real one: sending a rate every 1.4 s gave 58-68 % of the speed."""
    r = legacy_rig(restart_loss_s=0.5)
    sky = altaz_to_radec(target(r, 270.0, 40.0), r.site, r.clock.now())
    t = run_goto(r.mount, r.clock, radec=sky, site=r.site, track=120 * u.s).track
    assert t is not None
    assert t.worst.to_value(u.arcsec) < 25, t.worst
    assert t.drift.to_value(u.arcsec) < 15
    az, alt = t.rates[-1]
    assert 9.7 < az < 14 and -17 < alt < -11.5  # a little above the sky rate: the loss made up


def test_the_older_handset_is_sent_a_rate_every_five_seconds_not_every_second():
    r = legacy_rig(restart_loss_s=0.5)
    sky = altaz_to_radec(target(r, 270.0, 40.0), r.site, r.clock.now())
    before = len(sent(r, b"P"))
    run_goto(r.mount, r.clock, radec=sky, site=r.site, track=60 * u.s)
    rate_commands = len(sent(r, b"P")) - before
    assert rate_commands <= 2 * (60 / 5 + 3)  # two per re-aim, plus the stop at the end


def test_a_current_handset_is_still_re_aimed_every_step():
    r = make_synscan_rig(frame_rotation=(0 * u.deg,) * 3)
    sky = altaz_to_radec(target(r, 270.0, 40.0), r.site, r.clock.now())
    before = len(sent(r, b"P"))
    run_goto(r.mount, r.clock, radec=sky, site=r.site, track=30 * u.s)
    assert len(sent(r, b"P")) - before >= 2 * 25


# -- --align: goto in the true frame instead of the handset's -----------------------------
def _rotated_rig():
    from okapi.session.calibrate import calibrate
    from okapi.sim_night import make_night_rig

    rig = make_night_rig(frame_rotation=(0 * u.deg, 0 * u.deg, 30 * u.deg))
    return rig, calibrate(
        mount=rig.mount,
        camera=rig.camera,
        solver=rig.solver,
        gps=rig.gps,
        clock=rig.clock,
        settings=rig.settings,
    )


def test_a_plain_goto_lands_in_the_handsets_frame_not_the_true_one():
    rig = make_night_rig_only()
    run_goto(rig.mount, rig.clock, altaz=AltAzPosition(100 * u.deg, 40 * u.deg), site=rig.site)
    true = rig.physical.true_altaz()
    assert true.separation(AltAzPosition(100 * u.deg, 40 * u.deg)).to_value(u.deg) > 5


def make_night_rig_only():
    from okapi.sim_night import make_night_rig

    return make_night_rig(frame_rotation=(0 * u.deg, 0 * u.deg, 30 * u.deg))


def test_an_aligned_goto_lands_on_the_true_position():
    rig, cal = _rotated_rig()
    goal = AltAzPosition(100 * u.deg, 40 * u.deg)
    result = run_goto(cal.mount, rig.clock, altaz=goal, site=cal.site)
    assert rig.physical.true_altaz().separation(goal).to_value(u.deg) < 0.1
    assert result.error.to_value(u.arcsec) < 60


def test_an_aligned_goto_to_a_sky_position_points_at_that_sky_position():
    rig, cal = _rotated_rig()
    sky = altaz_to_radec(AltAzPosition(100 * u.deg, 40 * u.deg), cal.site, rig.clock.now())
    run_goto(cal.mount, rig.clock, radec=sky, site=cal.site)
    assert rig.physical.true_radec().separation(sky).to_value(u.deg) < 0.15
