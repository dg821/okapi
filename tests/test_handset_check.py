import astropy.units as u
import pytest

from okapi.coords import AltAzPosition, site_from_geodetic
from okapi.mount.handset_check import check_handset_site
from okapi.sim import make_synscan_rig


@pytest.fixture
def rig():
    r = make_synscan_rig(frame_rotation=(0 * u.deg,) * 3)
    r.mount.set_site(r.site)
    r.mount.set_time(r.clock.now())
    r.mount.slew_altaz(AltAzPosition(100 * u.deg, 40 * u.deg))
    r.mount.wait_until_settled(120 * u.s)
    return r


def test_a_handset_with_the_right_site_and_clock_agrees(rig):
    report = rig.mount.read_report()
    assert report.handset_radec is not None
    check = check_handset_site(report.altaz, report.handset_radec, rig.site, rig.clock.now())
    assert check.agrees and check.separation < 0.01 * u.deg
    assert check.frame == "J2000"
    assert "agree" in check.describe()


def test_a_handset_with_the_wrong_latitude_shows_it_in_dec(rig):
    rig.physical.set_site(site_from_geodetic(41.65, -105.0, 1600.0))  # the handset's old default
    report = rig.mount.read_report()
    assert report.handset_radec is not None
    check = check_handset_site(report.altaz, report.handset_radec, rig.site, rig.clock.now())
    assert not check.agrees
    assert abs(check.d_dec.to_value(u.deg)) > 0.3
    assert "differs" in check.describe() and "latitude" in check.describe()


def test_a_handset_with_the_wrong_clock_shows_it_in_ra(rig):
    report = rig.mount.read_report()
    assert report.handset_radec is not None
    four_minutes_later = rig.clock.now() + 240 * u.s  # the Pi thinks it is later than the handset
    check = check_handset_site(report.altaz, report.handset_radec, rig.site, four_minutes_later)
    assert not check.agrees
    assert check.d_ra.to_value(u.deg) == pytest.approx(-1.0, abs=0.05)  # 4 min is 1 deg of RA
    assert "clock" in check.describe()


def test_the_dates_own_equinox_is_recognised():
    from astropy.coordinates import FK5
    from astropy.time import Time

    from okapi.coords import altaz_to_radec

    r = make_synscan_rig()
    now = Time("2026-12-20T03:00:00", scale="utc")
    pos = AltAzPosition(100 * u.deg, 40 * u.deg)
    j2000 = altaz_to_radec(pos, r.site, now)
    of_date = j2000.transform_to(FK5(equinox=now))
    check = check_handset_site(pos, (float(of_date.ra.deg), float(of_date.dec.deg)), r.site, now)
    assert check.agrees and check.frame == "of date"
