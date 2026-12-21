import astropy.units as u
import pytest
from astropy.coordinates import SkyCoord

from okapi.coords import AltAzPosition, altaz_to_radec, radec_to_altaz
from okapi.mount.base import MountError, MountLimitError
from okapi.mount.fake import FakeMount
from okapi.mount.synscan import NoReplyError, SynScanMount
from okapi.mount.synscan_protocol import ProtocolError, Version, decode_angle
from okapi.mount.synscan_sim import FakeHandset
from okapi.sim import make_synscan_rig


@pytest.fixture
def rig():
    r = make_synscan_rig(frame_rotation=(0 * u.deg,) * 3)
    r.mount.set_site(r.site)
    r.mount.set_time(r.clock.now())
    return r


def sky_target(rig, az=130.0, alt=50.0) -> SkyCoord:
    return altaz_to_radec(AltAzPosition(az * u.deg, alt * u.deg), rig.site, rig.clock.now())


def go_to_and_track(rig, target: SkyCoord) -> None:
    for _ in range(2):
        rig.mount.slew_radec(target)
        rig.mount.wait_until_settled(180 * u.s)
    rig.mount.start_tracking()


def drift_arcsec(rig, target: SkyCoord) -> float:
    return rig.physical.true_radec().separation(target).to_value(u.arcsec)


# -- handshake -----------------------------------------------------------------------------------
def test_handshake_reads_version_model_and_alignment():
    r = make_synscan_rig(firmware=Version(4, 37, 7), model=130, aligned=True)
    assert r.mount.info.version == Version(4, 37, 7)
    assert r.mount.info.model == 130
    assert r.mount.info.aligned
    assert "AZ GOTO" in r.mount.info.model_name


def test_old_firmware_and_wrong_model_produce_warnings():
    r = make_synscan_rig(firmware=Version(3, 20, 0), model=10)
    assert any("older" in w for w in r.mount.warnings)
    assert any("not an alt-az" in w for w in r.mount.warnings)


def test_a_silent_handset_is_an_error_not_a_hang():
    clock_rig = make_synscan_rig()
    deaf = FakeHandset(clock_rig.physical, clock_rig.clock, silent=True)
    with pytest.raises(MountError, match="did not answer"):
        SynScanMount(deaf, clock_rig.clock)


def test_garbage_echo_is_rejected():
    class WrongEcho(FakeHandset):
        def _handle(self, cmd: bytes) -> bytes:
            return b"y#" if cmd[:1] == b"K" else super()._handle(cmd)

    r = make_synscan_rig()
    with pytest.raises(ProtocolError, match="echo"):
        SynScanMount(WrongEcho(r.physical, r.clock), r.clock)


# -- setup ---------------------------------------------------------------------------------------
def test_site_and_time_reach_the_handset_and_read_back(rig):
    sent = [c for c in rig.handset.commands if c[:1] in (b"W", b"H")]
    assert [c[:1] for c in sent] == [b"W", b"H"]
    assert rig.physical.mount_time is not None


def test_location_with_a_35_degree_latitude_survives_the_hash_byte(rig):
    # 35 is the ASCII code of '#'; the binary reply must be read by length, not up to '#'.
    from okapi.coords import site_from_geodetic

    rig.mount.set_site(site_from_geodetic(35.0, -35.0, 100.0))
    assert rig.handset._location[0] == 35
    assert rig.handset._location[4] == 35


def test_location_mismatch_is_detected(rig):
    class BadLocation(FakeHandset):
        def _handle(self, cmd: bytes) -> bytes:
            return (
                bytes([1, 0, 0, 0, 2, 0, 0, 0]) + b"#" if cmd[:1] == b"w" else super()._handle(cmd)
            )

    r = make_synscan_rig()
    m = SynScanMount(BadLocation(r.physical, r.clock), r.clock)
    with pytest.raises(MountError, match="read-back"):
        m.set_site(r.site)


def test_time_mismatch_is_detected():
    class WrongClock(FakeHandset):
        def _get_time(self) -> bytes:
            return bytes([1, 2, 3, 4, 5, 6, 0, 0]) + b"#"  # nowhere near the time we set

    r = make_synscan_rig()
    m = SynScanMount(WrongClock(r.physical, r.clock), r.clock)
    with pytest.raises(MountError, match="time read-back mismatch"):
        m.set_time(r.clock.now())


# -- position and motion -------------------------------------------------------------------------
def test_position_round_trip_is_accurate(rig):
    rig.mount.slew_altaz(AltAzPosition(213.456 * u.deg, 61.789 * u.deg))
    rig.mount.wait_until_settled(60 * u.s)
    pos = rig.mount.get_altaz()
    assert pos.separation(AltAzPosition(213.456 * u.deg, 61.789 * u.deg)).to_value(u.arcsec) < 0.5


def test_negative_altitude_is_read_back_as_negative():
    r = make_synscan_rig(frame_rotation=(0 * u.deg,) * 3)
    r.physical._true = AltAzPosition(10 * u.deg, -3 * u.deg)
    assert r.mount.get_altaz().alt.to_value(u.deg) == pytest.approx(-3.0, abs=1e-3)


def test_altitude_limits_are_enforced_before_anything_is_sent(rig):
    before = len(rig.handset.commands)
    with pytest.raises(MountLimitError):
        rig.mount.slew_altaz(AltAzPosition(0 * u.deg, 2 * u.deg))
    assert len(rig.handset.commands) == before


def test_wait_until_settled_times_out(rig):
    rig.mount.slew_altaz(AltAzPosition(200 * u.deg, 80 * u.deg))
    with pytest.raises(MountError, match="timed out"):
        rig.mount.wait_until_settled(1 * u.s)


def test_abort_cancels_the_goto(rig):
    rig.mount.slew_altaz(AltAzPosition(200 * u.deg, 80 * u.deg))
    rig.clock.sleep(2)
    rig.mount.abort()
    assert not rig.mount.is_slewing()
    here = rig.mount.get_altaz()
    rig.clock.sleep(30)
    assert rig.mount.get_altaz().separation(here).to_value(u.arcsec) < 1e-3


def test_nudge_moves_by_the_requested_amount(rig):
    rig.mount.slew_altaz(AltAzPosition(100 * u.deg, 40 * u.deg))
    rig.mount.wait_until_settled(60 * u.s)
    rig.mount.nudge(0.1 * u.deg, -0.05 * u.deg)
    rig.mount.wait_until_settled(60 * u.s)
    pos = rig.mount.get_altaz()
    assert pos.az.to_value(u.deg) == pytest.approx(100.1, abs=1e-4)
    assert pos.alt.to_value(u.deg) == pytest.approx(39.95, abs=1e-4)


def test_radec_is_computed_from_altaz(rig):
    target = sky_target(rig)
    for _ in range(2):
        rig.mount.slew_radec(target)
        rig.mount.wait_until_settled(180 * u.s)
    assert rig.mount.get_radec().separation(target).to_value(u.arcsec) < 30


def test_radec_needs_a_site():
    r = make_synscan_rig()
    with pytest.raises(MountError, match="site"):
        r.mount.get_radec()


def test_sync_is_refused_with_an_explanation(rig):
    with pytest.raises(MountError, match="pointing model"):
        rig.mount.sync_radec(sky_target(rig))


# -- tracking ------------------------------------------------------------------------------------
def test_without_tracking_the_target_drifts_away(rig):
    target = sky_target(rig)
    go_to_and_track(rig, target)
    rig.mount.stop_tracking()
    rig.clock.sleep(60)
    assert drift_arcsec(rig, target) > 500  # sky moves 15 arcsec/s


def test_pi_driven_tracking_holds_a_star_with_one_second_updates(rig):
    go_to_and_track(rig, sky_target(rig))
    start = rig.physical.true_radec()  # measure from where tracking began, not from the target
    worst = 0.0
    for _ in range(120):
        rig.clock.sleep(1)
        rig.mount.track_step()
        worst = max(worst, rig.physical.true_radec().separation(start).to_value(u.arcsec))
    assert worst < 3.0  # two minutes of tracking


def test_open_loop_tracking_is_good_enough_for_one_exposure(rig):
    """In simulation the camera sleeps through a whole exposure with no track_step calls, so
    the rates set at the start carry it. Measured 0.5-1.9 arcsec over 20 s, mostly the 0.25
    arcsec/s rate resolution."""
    go_to_and_track(rig, sky_target(rig))
    start = rig.physical.true_radec()
    rig.clock.sleep(20)
    assert rig.physical.true_radec().separation(start).to_value(u.arcsec) < 3.0


def test_tracking_resumes_after_a_goto(rig):
    target = sky_target(rig)
    go_to_and_track(rig, target)
    rig.mount.nudge(0.2 * u.deg, 0.1 * u.deg)
    rig.mount.wait_until_settled(60 * u.s)  # resumes tracking at the new position
    new = rig.physical.true_radec()
    rig.clock.sleep(20)
    assert rig.physical.true_radec().separation(new).to_value(u.arcsec) < 5.0


def test_stop_tracking_zeroes_the_axis_rates(rig):
    go_to_and_track(rig, sky_target(rig))
    rig.mount.stop_tracking()
    assert not rig.mount.is_tracking
    here = rig.physical.true_altaz()
    rig.clock.sleep(30)
    assert rig.physical.true_altaz().separation(here).to_value(u.arcsec) < 1e-3
    assert rig.handset.commands[-1][:2] == b"P\x03"  # the last thing we sent zeroed an axis


def test_a_backwards_axis_is_caught_and_the_motors_stopped():
    r = make_synscan_rig(frame_rotation=(0 * u.deg,) * 3)
    r.mount._signs[16] = -1
    r.mount.set_site(r.site)
    target = sky_target(r)
    for _ in range(2):
        r.mount.slew_radec(target)
        r.mount.wait_until_settled(180 * u.s)
    r.mount.start_tracking()
    with pytest.raises(MountError, match="tracking lost"):
        for _ in range(300):
            r.clock.sleep(1)
            r.mount.track_step()
    assert not r.mount.is_tracking
    here = r.physical.true_altaz()
    r.clock.sleep(30)
    assert r.physical.true_altaz().separation(here).to_value(u.arcsec) < 1e-3  # stopped


def test_tracking_needs_firmware_that_can_do_rate_slews():
    r = make_synscan_rig(firmware=Version(3, 2, 0))
    r.mount.set_site(r.site)
    with pytest.raises(MountError, match="variable-rate"):
        r.mount.start_tracking()


def test_tracking_needs_a_site():
    r = make_synscan_rig()
    with pytest.raises(MountError, match="site"):
        r.mount.start_tracking()


def test_handset_tracking_is_switched_off_so_we_do_not_fight_it(rig):
    go_to_and_track(rig, sky_target(rig))
    assert b"T\x00" in rig.handset.commands
    assert rig.handset.tracking_mode == 0


def test_close_stops_tracking_and_closes_the_port(rig):
    go_to_and_track(rig, sky_target(rig))
    rig.mount.close()
    assert rig.handset.closed
    assert not rig.mount.is_tracking


def test_context_manager_closes():
    r = make_synscan_rig()
    with r.mount:
        pass
    assert r.handset.closed


def test_background_thread_keeps_tracking_in_real_time():
    """Real clock, real thread: the loop re-aims on its own and stops cleanly."""
    from okapi.clock import SystemClock

    clock = SystemClock()
    physical = FakeMount(clock, slew_rate=200 * u.deg / u.s)  # fast, so the test is not slow
    handset = FakeHandset(physical, clock)
    mount = SynScanMount(handset, clock, track_period=0.05 * u.s, background_tracking=True)
    from okapi.coords import site_from_geodetic

    mount.set_site(site_from_geodetic(40.0, -105.0, 1600.0))
    mount.slew_altaz(AltAzPosition(150 * u.deg, 50 * u.deg))
    mount.wait_until_settled(30 * u.s)
    mount.start_tracking()
    n_before = sum(1 for c in handset.commands if c[:2] == b"P\x03")
    import time

    time.sleep(0.4)
    mount.stop_tracking()
    assert sum(1 for c in handset.commands if c[:2] == b"P\x03") > n_before + 4
    assert mount.tracking_error is None
    assert not mount.is_tracking


def test_tracking_through_the_pointing_model_follows_a_tilted_mount():
    """A 1.3 degree tilt makes the star path in the mount's own frame differ from the true one.
    Measured over 120 s with 1 Hz updates: 0.1 arcsec with the model, tens of arcsec without."""
    from okapi.pointing import PointingModel, rotation_from_vector

    rot = (0.5 * u.deg, -0.8 * u.deg, 0.9 * u.deg)
    model = PointingModel(rotation_from_vector(rot))
    drift = {}
    for use_model in (True, False):
        r = make_synscan_rig(frame_rotation=rot)
        r.mount.set_site(r.site)
        if use_model:
            r.mount.set_pointing_model(model)
        target = sky_target(r, az=250.0, alt=35.0)
        # put the star exactly under the telescope using the true model, either way
        r.mount.slew_altaz(model.to_reported(radec_to_altaz(target, r.site, r.clock.now())))
        r.mount.wait_until_settled(120 * u.s)
        r.mount.start_tracking()
        start = r.physical.true_radec()
        for _ in range(120):
            r.clock.sleep(1)
            r.mount.track_step()
        drift[use_model] = r.physical.true_radec().separation(start).to_value(u.arcsec)
    assert drift[True] < 1.0
    assert drift[False] > 10.0


def test_setting_the_model_while_tracking_re_aims_the_track():
    from okapi.pointing import PointingModel, rotation_from_vector

    rot = (0.5 * u.deg, -0.8 * u.deg, 0.9 * u.deg)
    r = make_synscan_rig(frame_rotation=rot)
    r.mount.set_site(r.site)
    model = PointingModel(rotation_from_vector(rot))
    target = sky_target(r, az=250.0, alt=35.0)
    r.mount.slew_altaz(model.to_reported(radec_to_altaz(target, r.site, r.clock.now())))
    r.mount.wait_until_settled(120 * u.s)
    r.mount.start_tracking()  # no model yet: aimed along the wrong path
    r.mount.set_pointing_model(model)  # calibration finishes while tracking is running
    start = r.physical.true_radec()
    for _ in range(120):
        r.clock.sleep(1)
        r.mount.track_step()
    assert r.physical.true_radec().separation(start).to_value(u.arcsec) < 1.0


def test_report_of_a_handset_with_an_unset_clock_says_so_instead_of_failing():
    r = make_synscan_rig()
    report = r.mount.read_report()
    assert report.time_utc is None


def test_report_shows_the_time_once_it_has_been_set(rig):
    report = rig.mount.read_report()
    assert report.time_utc is not None
    assert abs((report.time_utc - rig.clock.now()).to_value(u.s)) < 2
    assert report.location is not None
    assert report.location[0] == pytest.approx(40.0, abs=1 / 3600)


# -- an older handset (2.x): two-byte version, and no location / time / tracking-mode queries -----
def old_handset(**kw):
    return make_synscan_rig(firmware=Version(2, 2, 0), model=1, **kw)


def test_an_older_handset_is_accepted_with_a_warning_not_refused():
    r = old_handset()
    assert r.mount.info.version == Version(2, 2, 0) and r.mount.info.version.is_legacy
    assert any("older handset" in w for w in r.mount.warnings)
    # its model byte is not in the v3.3 table, so it is not called the wrong handset
    assert not any("not an alt-az" in w for w in r.mount.warnings)
    assert "older handset" in r.mount.info.model_name


def test_setting_site_and_time_on_a_handset_that_ignores_them_warns_and_goes_on():
    r = old_handset(ignores="WHwht")
    r.mount.set_site(r.site)
    r.mount.set_time(r.clock.now())
    assert any("location" in w for w in r.mount.warnings)
    assert any("time" in w or "clock" in w for w in r.mount.warnings)
    # okapi keeps the site itself, so RA/Dec still works
    assert r.mount.get_radec() is not None


def test_a_handset_that_takes_the_site_but_cannot_read_it_back_is_not_verified():
    r = old_handset(ignores="wh")
    r.mount.set_site(r.site)
    r.mount.set_time(r.clock.now())
    assert any("not verified" in w for w in r.mount.warnings)
    assert [c[:1] for c in r.handset.commands if c[:1] in (b"W", b"H")] == [b"W", b"H"]


def test_the_same_warning_is_not_repeated_by_setting_the_site_twice():
    r = old_handset(ignores="Ww")
    r.mount.set_site(r.site)
    r.mount.set_site(r.site)
    assert sum("did not answer the location command" in w for w in r.mount.warnings) == 1


def test_a_wrong_reply_is_still_an_error_only_silence_is_tolerated():
    class Garbled(FakeHandset):
        def _handle(self, cmd: bytes) -> bytes:
            return b"12345678x" if cmd[:1] == b"w" else super()._handle(cmd)

    r = make_synscan_rig()
    mount = SynScanMount(Garbled(r.physical, r.clock), r.clock)
    with pytest.raises(ProtocolError, match="location"):
        mount.read_report()


def test_report_lists_what_the_handset_did_not_answer():
    r = old_handset(ignores="wht")
    report = r.mount.read_report()
    assert report.unanswered == ("tracking mode", "location", "time")
    assert report.tracking_mode is None and report.location is None and report.time_utc is None
    assert report.altaz is not None  # position still reads


def test_report_includes_the_handsets_own_ra_dec_for_diagnosis(rig):
    report = rig.mount.read_report()
    assert report.handset_radec is not None
    ra, dec = report.handset_radec
    truth = rig.physical.get_radec()
    assert ra == pytest.approx(truth.ra.deg, abs=1e-3) and dec == pytest.approx(
        truth.dec.deg, abs=1e-3
    )
    assert "RA/Dec" not in report.unanswered


def test_report_copes_with_a_handset_that_ignores_ra_dec(rig):
    r = make_synscan_rig(ignores="e")
    report = r.mount.read_report()
    assert report.handset_radec is None and "RA/Dec" in report.unanswered


def test_a_negative_declination_comes_back_negative():
    r = make_synscan_rig(frame_rotation=(0 * u.deg,) * 3)
    r.mount.set_site(r.site)
    r.physical.slew_altaz(AltAzPosition(0 * u.deg, 5 * u.deg))  # north, low: dec near 90 - lat
    r.mount.slew_altaz(AltAzPosition(180 * u.deg, 5 * u.deg))  # south, low: dec about lat - 90
    r.mount.wait_until_settled(180 * u.s)
    report = r.mount.read_report()
    assert report.handset_radec is not None and report.handset_radec[1] < 0


# -- a handset that does not answer variable-rate slews (P): goto must still work ----------------
def p_commands(r) -> list[bytes]:
    return [c for c in r.handset.commands if c[:1] == b"P"]


def test_a_goto_works_on_a_handset_that_ignores_rate_slews_and_says_so_once():
    r = make_synscan_rig(frame_rotation=(0 * u.deg,) * 3, ignores="P")
    r.mount.slew_altaz(AltAzPosition(90 * u.deg, 40 * u.deg))
    r.mount.wait_until_settled(180 * u.s)
    assert r.mount.get_altaz().separation(AltAzPosition(90 * u.deg, 40 * u.deg)) < 1 * u.arcsec
    assert any("variable-rate" in w for w in r.mount.warnings)
    assert len(p_commands(r)) == 1  # one try, not one per axis per goto
    r.mount.slew_altaz(AltAzPosition(120 * u.deg, 40 * u.deg))
    r.mount.abort()
    assert len(p_commands(r)) == 1  # and never again
    assert sum("variable-rate" in w for w in r.mount.warnings) == 1


def test_closing_a_mount_whose_handset_ignores_rate_slews_does_not_wait_or_fail():
    r = make_synscan_rig(ignores="P")
    r.mount.slew_altaz(AltAzPosition(90 * u.deg, 40 * u.deg))
    sent_before = len(r.handset.commands)
    r.mount.close()
    assert [c[:1] for c in r.handset.commands[sent_before:]] == []  # nothing more to say to it
    assert r.handset.closed


def test_tracking_is_refused_clearly_when_the_handset_ignores_rate_slews():
    r = make_synscan_rig(ignores="P")
    r.mount.set_site(r.site)
    r.mount.slew_altaz(AltAzPosition(90 * u.deg, 40 * u.deg))  # finds out it ignores P
    with pytest.raises(MountError, match="variable-rate"):
        r.mount.start_tracking()
    assert b"T\x00" not in r.handset.commands  # and did not touch its tracking setting


def test_tracking_straight_away_on_such_a_handset_fails_with_the_same_message():
    r = make_synscan_rig(ignores="P")
    r.mount.set_site(r.site)
    with pytest.raises(MountError, match="variable-rate"):
        r.mount.start_tracking()


def test_a_handset_that_stops_answering_rate_slews_midway_is_still_an_error(rig):
    go_to_and_track(rig, sky_target(rig))
    rig.handset.ignores = "P"  # it answered before, so silence now is a failure, not a feature
    with pytest.raises(MountError, match="did not answer"):
        rig.mount.stop_tracking()


# -- a handset whose L ("goto in progress") never goes back to 0 (seen on the real 2.x handset) ---
def stuck_rig():
    r = make_synscan_rig(frame_rotation=(0 * u.deg,) * 3, l_stuck=True)
    r.mount.set_site(r.site)
    r.mount.set_time(r.clock.now())
    return r


def count(r, letter: bytes) -> int:
    return len([c for c in r.handset.commands if c[:1] == letter])


def test_a_goto_is_judged_finished_by_the_position_when_l_never_says_so():
    r = stuck_rig()
    goal = AltAzPosition(90 * u.deg, 40 * u.deg)
    r.mount.slew_altaz(goal)
    r.mount.wait_until_settled(180 * u.s)  # would time out if it went by L alone
    assert r.mount.get_altaz().separation(goal) < 1 * u.arcsec  # and not cut short on the way
    assert sum("kept answering" in w for w in r.mount.warnings) == 1
    assert count(r, b"M") == 1  # one try at clearing the flag


def test_once_l_is_known_to_be_stuck_it_is_not_asked_again():
    r = stuck_rig()
    r.mount.slew_altaz(AltAzPosition(60 * u.deg, 40 * u.deg))
    r.mount.wait_until_settled(180 * u.s)
    asked = count(r, b"L")
    r.mount.slew_altaz(AltAzPosition(30 * u.deg, 50 * u.deg))
    r.mount.wait_until_settled(180 * u.s)
    assert count(r, b"L") == asked
    assert r.mount.get_altaz().separation(AltAzPosition(30 * u.deg, 50 * u.deg)) < 1 * u.arcsec
    assert sum("kept answering" in w for w in r.mount.warnings) == 1


def test_a_handset_whose_l_works_is_never_second_guessed(rig):
    rig.mount.slew_altaz(AltAzPosition(90 * u.deg, 40 * u.deg))
    rig.mount.wait_until_settled(180 * u.s)
    assert not any("kept answering" in w for w in rig.mount.warnings)
    assert count(rig, b"M") == 0


def test_a_goto_that_never_moves_ends_after_the_tube_has_been_still_not_never():
    class Stalled(FakeHandset):
        def _goto(self, cmd: bytes) -> bytes:
            return b"#"  # acknowledges and does nothing

    r = make_synscan_rig(frame_rotation=(0 * u.deg,) * 3)
    handset = Stalled(r.physical, r.clock, l_stuck=True)
    mount = SynScanMount(handset, r.clock)
    mount.slew_altaz(AltAzPosition(90 * u.deg, 40 * u.deg))
    mount.wait_until_settled(60 * u.s)  # returns; the caller sees the large error
    assert mount.get_altaz().separation(AltAzPosition(90 * u.deg, 40 * u.deg)) > 10 * u.deg


def test_tracking_works_after_a_goto_on_a_handset_with_a_stuck_l():
    r = stuck_rig()
    go_to_and_track(r, sky_target(r))
    start = r.physical.true_radec()
    worst = 0.0
    for _ in range(60):
        r.clock.sleep(1)
        r.mount.track_step()
        worst = max(worst, r.physical.true_radec().separation(start).to_value(u.arcsec))
    assert worst < 3.0


def test_abort_forgets_the_goto():
    r = stuck_rig()
    r.mount.slew_altaz(AltAzPosition(170 * u.deg, 40 * u.deg))
    r.clock.sleep(2)
    r.mount.abort()
    here = r.mount.get_altaz()
    r.clock.sleep(10)
    assert r.mount.get_altaz().separation(here) < 1 * u.arcsec


# -- a handset that overshoots when an axis moves the negative way (the real 2.x one) -------------
def overshooting_rig(*, pause_s: float | None = None, l_stuck: bool = True, legacy: bool = False):
    kw = {"firmware": Version(2, 2, 0), "model": 1} if legacy else {}
    r = make_synscan_rig(
        frame_rotation=(0 * u.deg,) * 3,
        l_stuck=l_stuck,
        overshoot=3.0,
        return_pause_s=pause_s,
        **kw,
    )
    r.mount.set_site(r.site)
    return r


def goto_and_wait(r, az: float, alt: float):
    goal = AltAzPosition(az * u.deg, alt * u.deg)
    r.mount.slew_altaz(goal)
    r.mount.wait_until_settled(180 * u.s)
    return goal


def test_a_pause_before_the_handsets_own_return_is_waited_out_not_taken_for_arrival():
    r = overshooting_rig(pause_s=6.0)  # a handset that is not recognised as the older kind
    goto_and_wait(r, 90.0, 40.0)
    goal = goto_and_wait(r, 0.0, 40.0)  # the negative move: it overshoots, waits 6 s, comes back
    assert r.mount.get_altaz().separation(goal) < 1 * u.arcsec


def test_a_tube_that_stays_away_from_the_target_is_given_up_on_with_a_warning():
    r = overshooting_rig(pause_s=60.0)  # never comes back within the time we are willing to wait
    goto_and_wait(r, 90.0, 40.0)
    goal = goto_and_wait(r, 0.0, 40.0)
    assert r.mount.get_altaz().separation(goal) > 2 * u.deg
    assert any("gave up waiting" in w for w in r.mount.warnings)


@pytest.mark.parametrize("l_stuck", [True, False])
@pytest.mark.parametrize(
    ("start", "end"),
    [
        ((90.0, 40.0), (30.0, 40.0)),  # azimuth backwards
        ((0.0, 50.0), (0.0, 20.0)),  # altitude down
        ((90.0, 50.0), (30.0, 20.0)),  # both
        ((340.0, 40.0), (10.0, 40.0)),  # forwards across the 0/360 seam: nothing to correct
    ],
)
def test_an_older_handset_is_finished_with_a_positive_move_so_it_lands_on_target(
    l_stuck, start, end
):
    r = overshooting_rig(l_stuck=l_stuck, legacy=True)
    goto_and_wait(r, *start)
    goal = goto_and_wait(r, *end)
    assert r.mount.get_altaz().separation(goal) < 1 * u.arcsec


def test_only_a_goto_that_turns_an_axis_backwards_gets_a_second_move():
    r = overshooting_rig(legacy=True)
    goto_and_wait(r, 90.0, 40.0)
    assert count(r, b"b") == 1  # clockwise and up: exact, so nothing more
    goto_and_wait(r, 30.0, 40.0)
    assert count(r, b"b") == 3  # counterclockwise: it overshot, then the finishing move


def test_a_handset_that_does_not_overshoot_is_never_sent_a_second_goto():
    r = make_synscan_rig(
        frame_rotation=(0 * u.deg,) * 3, firmware=Version(2, 2, 0), model=1, overshoot=0.0
    )
    goto_and_wait(r, 90.0, 40.0)
    goto_and_wait(r, 30.0, 20.0)
    assert count(r, b"b") == 2


def test_the_finishing_move_never_steps_an_axis_backwards():
    r = overshooting_rig(legacy=True)
    goto_and_wait(r, 90.0, 50.0)
    goto_and_wait(r, 30.0, 50.0)  # az backwards; alt unchanged
    last = [c for c in r.handset.commands if c[:1] == b"b"][-1]
    alt_text = last[1:].decode().split(",")[1]
    assert decode_angle(alt_text) >= 50.0 - 1e-3  # altitude was not asked to move down


def test_moving_down_to_just_above_the_altitude_limit_is_refused_on_an_older_handset():
    r = overshooting_rig(legacy=True)
    goto_and_wait(r, 0.0, 40.0)
    with pytest.raises(MountLimitError, match="overshoots"):
        r.mount.slew_altaz(AltAzPosition(0 * u.deg, 7 * u.deg))
    goal = goto_and_wait(r, 0.0, 9.0)  # 9 deg is far enough above the limit to overshoot safely
    assert r.mount.get_altaz().separation(goal) < 1 * u.arcsec


def test_abort_cancels_the_finishing_move():
    r = overshooting_rig(legacy=True)
    goto_and_wait(r, 90.0, 40.0)
    r.mount.slew_altaz(AltAzPosition(30 * u.deg, 40 * u.deg))
    r.clock.sleep(2)
    r.mount.abort()
    sent = count(r, b"b")
    r.clock.sleep(30)
    for _ in range(10):
        r.mount.is_slewing()
        r.clock.sleep(1)
    assert count(r, b"b") == sent


# -- a handset that answers the location and time commands with an ACK byte (the real one) --------
class AckByteHandset(FakeHandset):
    def _handle(self, cmd: bytes) -> bytes:
        reply = super()._handle(cmd)
        return b"\x06" + reply if cmd[:1] in (b"W", b"H") else reply


def test_an_odd_acknowledgement_of_the_site_and_time_is_a_warning_not_a_failure():
    r = make_synscan_rig(frame_rotation=(0 * u.deg,) * 3, firmware=Version(2, 2, 0), model=1)
    mount = SynScanMount(AckByteHandset(r.physical, r.clock), r.clock)
    mount.set_site(r.site)
    mount.set_time(r.clock.now())
    assert sum("something other than '#'" in w for w in mount.warnings) == 2  # location and time
    assert any("location" in w for w in mount.warnings) and any("time" in w for w in mount.warnings)
    assert mount.get_radec() is not None  # the Pi has the site, whatever the handset did with it


def test_a_goto_with_a_site_works_on_a_handset_that_acks_oddly():
    from okapi.session.goto import run_goto

    r = make_synscan_rig(frame_rotation=(0 * u.deg,) * 3, firmware=Version(2, 2, 0), model=1)
    mount = SynScanMount(AckByteHandset(r.physical, r.clock), r.clock)
    goal = AltAzPosition(100 * u.deg, 40 * u.deg)
    result = run_goto(mount, r.clock, altaz=goal, site=r.site)
    assert result.error.to_value(u.arcsec) < 5


# -- a reply that arrives one command late (seen on the real older handset) ----------------------
def _late_rig(**kw):
    r = make_synscan_rig(frame_rotation=(0 * u.deg,) * 3, firmware=Version(2, 2, 0), model=1)
    handset = FakeHandset(r.physical, r.clock, firmware=Version(2, 2, 0), model=1, **kw)
    return r, SynScanMount(handset, r.clock)


def test_a_stale_acknowledgement_ahead_of_a_position_reply_is_discarded():
    r, mount = _late_rig(late="H")
    mount.set_site(r.site)
    mount.set_time(r.clock.now())  # H is answered late, after the driver has given up
    pos = mount.get_altaz()  # its '#' arrives first; the position is behind it
    assert pos.separation(r.physical.true_altaz()) < 0.01 * u.deg
    assert mount.resyncs == 1
    assert any("slipped out of step" in w for w in mount.warnings)
    assert mount.get_altaz() is not None and mount.resyncs == 1  # and it stays in step


def test_a_stale_position_reply_ahead_of_an_acknowledgement_is_discarded():
    _, mount = _late_rig(late="z")
    with pytest.raises(NoReplyError):
        mount._exchange(b"z")  # the position arrives late: no answer, and no retry here
    mount.stop_axes()  # P gets the stale position first, and its own '#' behind it
    assert mount.resyncs == 1
    assert not any("expected '#'" in w for w in mount.warnings)


def test_replies_in_step_cause_no_resync_and_no_warning():
    _, mount = _late_rig()
    mount.get_altaz()
    mount.stop_axes()
    assert mount.resyncs == 0 and not any("slipped" in w for w in mount.warnings)


def test_a_lone_hash_with_nothing_behind_it_is_still_reported_as_malformed():
    r = make_synscan_rig(frame_rotation=(0 * u.deg,) * 3, firmware=Version(2, 2, 0), model=1)

    class HashOnly(FakeHandset):
        def _handle(self, cmd: bytes) -> bytes:
            return b"#" if cmd[:1] == b"z" else super()._handle(cmd)

    mount = SynScanMount(HashOnly(r.physical, r.clock, firmware=Version(2, 2, 0), model=1), r.clock)
    with pytest.raises(MountError, match="malformed"):
        mount.get_altaz()


def test_the_driver_waits_for_a_late_reply_once_per_command_it_never_got_an_answer_to():
    class Counting(FakeHandset):
        drains = 0

        def drain(self, wait: float = 1.0) -> None:
            Counting.drains += 1

    r = make_synscan_rig(frame_rotation=(0 * u.deg,) * 3)
    mount = SynScanMount(Counting(r.physical, r.clock, ignores="wh"), r.clock)
    for _ in range(3):
        with pytest.raises(NoReplyError):
            mount._exchange(b"w")
    with pytest.raises(NoReplyError):
        mount._exchange(b"h")
    assert Counting.drains == 2  # one for w, one for h


def test_closing_reports_that_the_axes_could_not_be_stopped_instead_of_raising():
    class Garbage(FakeHandset):
        def _handle(self, cmd: bytes) -> bytes:
            return b"7254FC00,22B6CD00#" if cmd[:1] == b"P" else super()._handle(cmd)

    r = make_synscan_rig(frame_rotation=(0 * u.deg,) * 3)
    handset = Garbage(r.physical, r.clock)
    mount = SynScanMount(handset, r.clock)
    mount.close()  # must not raise
    assert handset.closed
    assert any("could not zero the axis rates" in w for w in mount.warnings)
