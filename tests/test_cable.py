"""Azimuth cable wrap: the planner, and the driver against a handset that counts the winding."""

import itertools

import astropy.units as u
import pytest

from okapi.coords import AltAzPosition
from okapi.mount.cable import CableError, plan_azimuth_hops, unwrap_step
from okapi.mount.synscan import SynScanMount
from okapi.mount.synscan_protocol import Version
from okapi.sim import make_synscan_rig


# -- the planner -------------------------------------------------------------------------------
def test_unwrapping_follows_the_nearest_representative():
    assert unwrap_step(0.0, 350.0) == pytest.approx(-10.0)
    assert unwrap_step(-10.0, 5.0) == pytest.approx(5.0)
    assert unwrap_step(170.0, 190.0) == pytest.approx(190.0)  # past 180 it keeps counting
    assert unwrap_step(190.0, 175.0) == pytest.approx(175.0)
    assert unwrap_step(720.0, 10.0) == pytest.approx(730.0)


def test_a_short_move_is_one_direct_goto():
    assert plan_azimuth_hops(10.0, 100.0) == [pytest.approx(100.0)]
    assert plan_azimuth_hops(0.0, 350.0) == [pytest.approx(-10.0)]  # across north, not the seam


def test_a_move_to_the_far_side_goes_the_way_that_stays_inside_the_limit():
    # from 0 to 200: 200 is outside +-180, so it is -160, the counterclockwise way
    stops = plan_azimuth_hops(0.0, 200.0)
    assert stops[-1] == pytest.approx(-160.0) and all(-180 <= s <= 180 for s in stops)
    assert len(stops) == 2 and abs(stops[0]) <= 90.0


def test_a_move_that_would_cross_the_seam_takes_the_long_way_in_hops():
    stops = plan_azimuth_hops(170.0, 190.0)  # 20 degrees across the seam, or 340 the other way
    assert stops[-1] == pytest.approx(-170.0)
    path = [170.0, *stops]
    assert all(abs(b - a) <= 90.0 + 1e-9 for a, b in itertools.pairwise(path))
    assert all(-180 <= s <= 180 for s in stops)
    assert len(stops) == 4


def test_hops_are_never_longer_than_the_limit_and_always_end_on_the_target():
    for current in (-170.0, -90.0, 0.0, 45.0, 170.0):
        for target in range(0, 360, 15):
            stops = plan_azimuth_hops(current, float(target))
            path = [current, *stops]
            assert all(abs(b - a) <= 150.0 + 1e-9 for a, b in itertools.pairwise(path))
            assert all(-180 - 1e-9 <= s <= 180 + 1e-9 for s in stops)
            assert (stops[-1] - target) % 360.0 == pytest.approx(0.0, abs=1e-6) or (
                (stops[-1] - target) % 360.0
            ) == pytest.approx(360.0, abs=1e-6)


def test_a_wider_limit_allows_more_winding_and_a_narrower_one_is_refused():
    assert plan_azimuth_hops(100.0, 200.0, limit=270.0) == [pytest.approx(200.0)]
    with pytest.raises(CableError):
        plan_azimuth_hops(0.0, 100.0, limit=90.0)


# -- the driver against a handset that goes the shortest way and counts the winding --------------
def rig(**kw):
    return make_synscan_rig(frame_rotation=(0 * u.deg,) * 3, **kw)


def go(mount, az: float, alt: float = 30.0) -> None:
    mount.slew_altaz(AltAzPosition(az * u.deg, alt * u.deg))
    mount.wait_until_settled(600 * u.s)


def test_a_route_that_would_wind_the_cables_past_the_limit_is_kept_inside_it():
    naive_rig = rig()
    naive = SynScanMount(naive_rig.handset, naive_rig.clock, cable_limit=None)
    for az in (100, 200, 300, 40, 140, 240):
        go(naive, az)
    assert naive_rig.handset.max_az_wind > 190  # the shortest way every time winds it past 180

    r = rig()
    for az in (100, 200, 300, 40, 140, 240):
        go(r.mount, az)
        assert r.mount.get_altaz().separation(AltAzPosition(az * u.deg, 30 * u.deg)) < 0.05 * u.deg
    assert r.handset.max_az_wind <= 180.5


def test_a_move_across_the_seam_is_made_the_long_way_round_in_hops():
    r = rig()
    go(r.mount, 100)
    go(r.mount, 170)
    sent_before = len([c for c in r.handset.commands if c[:1] == b"b"])
    go(r.mount, 190)  # 20 degrees away across the seam: 340 the other way
    hops = len([c for c in r.handset.commands if c[:1] == b"b"]) - sent_before
    assert hops >= 4
    assert r.handset.max_az_wind <= 180.5
    assert r.mount.get_altaz().separation(AltAzPosition(190 * u.deg, 30 * u.deg)) < 0.05 * u.deg
    assert r.mount.az_unwrapped == pytest.approx(-170.0, abs=0.5)


def test_the_unwrapped_azimuth_follows_the_telescope():
    r = rig()
    assert r.mount.az_unwrapped is None or r.mount.az_unwrapped == pytest.approx(0.0, abs=0.1)
    go(r.mount, 100)
    assert r.mount.az_unwrapped == pytest.approx(100.0, abs=0.5)
    go(r.mount, 200)
    assert r.mount.az_unwrapped == pytest.approx(-160.0, abs=0.5)


def test_the_older_handset_overshooting_on_negative_moves_still_ends_on_the_target():
    r = make_synscan_rig(
        frame_rotation=(0 * u.deg,) * 3, firmware=Version(2, 2, 0), model=1, overshoot=3.0
    )
    for az in (100, 200, 300, 40):
        go(r.mount, az, 40.0)
        err = r.mount.get_altaz().separation(AltAzPosition(az * u.deg, 40 * u.deg))
        assert err < 0.1 * u.deg, (az, err)
    assert r.handset.max_az_wind <= 183.0  # the overshoot may add a few degrees at a hop


def test_abort_in_the_middle_of_a_long_way_round_sends_no_more_hops():
    r = rig()
    go(r.mount, 100)
    go(r.mount, 170)
    r.mount.slew_altaz(AltAzPosition(190 * u.deg, 30 * u.deg))
    assert r.mount.is_slewing()
    r.mount.abort()
    sent = len([c for c in r.handset.commands if c[:1] == b"b"])
    for _ in range(40):
        r.mount.is_slewing()
        r.clock.sleep(0.5)
    assert len([c for c in r.handset.commands if c[:1] == b"b"]) == sent


def test_a_new_goto_replaces_the_hops_of_an_unfinished_one():
    r = rig()
    go(r.mount, 100)
    go(r.mount, 170)
    r.mount.slew_altaz(AltAzPosition(190 * u.deg, 30 * u.deg))  # long way round, in hops
    r.mount.slew_altaz(AltAzPosition(150 * u.deg, 30 * u.deg))  # changed my mind
    r.mount.wait_until_settled(600 * u.s)
    assert r.mount.get_altaz().separation(AltAzPosition(150 * u.deg, 30 * u.deg)) < 0.05 * u.deg


def test_without_a_cable_limit_the_driver_sends_one_goto_the_shortest_way():
    r = rig()
    mount = SynScanMount(r.handset, r.clock, cable_limit=None)
    go(mount, 100)
    go(mount, 200)
    assert len([c for c in r.handset.commands if c[:1] == b"b"]) == 2


def test_winding_past_the_limit_by_other_means_is_warned_about():
    r = rig()
    go(r.mount, 100)
    r.mount._note_azimuth(190.0)  # as if tracking had carried it on past the seam
    assert any("wound" in w and "unwind" in w for w in r.mount.warnings)


def test_the_cable_limit_can_be_widened():
    r = rig()
    mount = SynScanMount(r.handset, r.clock, cable_limit=270 * u.deg)
    go(mount, 100)
    go(mount, 200)
    assert mount.az_unwrapped == pytest.approx(200.0, abs=0.5)  # allowed to wind on to 200
