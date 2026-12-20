"""Does the handset think it is where, and when, the GPS says?

An older handset will not read back the location or time it holds, but it will give its own
RA/Dec for the position it is at (``e``). That RA/Dec is computed from the handset's stored site
and clock, so comparing it with the RA/Dec computed here from the same Az/Alt, the GPS site and
the Pi's clock shows whether the handset has the right site and time, without it ever saying so.

The comparison assumes the handset's Az/Alt are the real horizon frame, which holds only if it
was powered on with the tube level and pointing north. Otherwise the difference is the pose.
"""

from dataclasses import dataclass

import astropy.units as u
from astropy.coordinates import FK5, EarthLocation, SkyCoord
from astropy.time import Time

from okapi.coords import AltAzPosition, altaz_to_radec, wrap180

AGREE = 0.1 * u.deg  # about 25 s of clock error on RA; about 6 arcmin of latitude


@dataclass(frozen=True)
class HandsetSiteCheck:
    expected: SkyCoord  # ICRS, from the Az/Alt, the site and the clock
    frame: str  # "J2000" or "of date": whichever the handset's RA/Dec is closer to
    d_ra: u.Quantity  # handset minus expected, wrapped to +-180 deg
    d_dec: u.Quantity
    separation: u.Quantity

    @property
    def agrees(self) -> bool:
        return bool(self.separation < AGREE)

    def describe(self) -> str:
        ra, dec = self.d_ra.to_value(u.deg), self.d_dec.to_value(u.deg)
        if self.agrees:
            return (
                f"the handset's site and clock agree with the GPS site and the Pi's clock "
                f"(within {self.separation.to_value(u.deg):.3f} deg, {self.frame})"
            )
        return (
            f"the handset's RA/Dec differs from the one computed here by {ra:+.3f} deg in RA and "
            f"{dec:+.3f} deg in Dec ({self.frame}). An RA difference is about {ra * 4:+.1f} min of "
            "clock error, or that many degrees of longitude; a Dec difference points to latitude. "
            "If the tube was not level and pointing north at power-up, the difference is the pose"
        )


def check_handset_site(
    altaz: AltAzPosition,
    handset_radec: tuple[float, float],
    site: EarthLocation,
    now: Time,
) -> HandsetSiteCheck:
    expected = altaz_to_radec(altaz, site, now)
    in_date = expected.transform_to(FK5(equinox=now))
    handset = SkyCoord(handset_radec[0] * u.deg, handset_radec[1] * u.deg, frame="icrs")
    candidates = [
        ("J2000", expected, handset.separation(expected)),
        ("of date", in_date, handset.separation(SkyCoord(in_date.ra, in_date.dec, frame="icrs"))),
    ]
    frame, ref, sep = min(candidates, key=lambda c: float(c[2].to_value(u.deg)))
    return HandsetSiteCheck(
        expected=expected,
        frame=frame,
        d_ra=wrap180(handset.ra - ref.ra),
        d_dec=handset.dec - ref.dec,
        separation=sep,
    )
