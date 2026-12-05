"""Reading pointing coordinates a person types, in either sky or horizon form.

Anywhere okapi takes a pointing it takes one of two kinds:

* sky: right ascension and declination (ICRS, which for this purpose is J2000);
* horizon: azimuth (north through east, 0-360 deg) and altitude (0-90 deg).

A horizon position turns into a sky position only for a given site and time, which okapi has
from the GPS and the clock; that conversion is ``okapi.coords.altaz_to_radec``.

Plain numbers are always degrees, for every coordinate (so ``--ra 83.8`` is degrees, as it has
been). Right ascension can also be written in hours, and either coordinate in sexagesimal::

    83.8        83.8 deg                 5h35m17s    5 h 35 min 17 s
    5.5h        5.5 hours                05:35:17    hours:minutes:seconds (RA only)
    -5d23m28s   -5 deg 23' 28"           -05:23:28   deg:arcmin:arcsec (Dec, Az, Alt)
"""

import astropy.units as u
from astropy.coordinates import Angle

Number = int | float | str


class DirectionError(ValueError):
    """A coordinate could not be read, or is outside its range."""


def _angle(value: Number, *, bare_unit: u.UnitBase, name: str) -> u.Quantity:
    """``value`` as degrees. A plain number is degrees; ``bare_unit`` is the unit of an
    unlabelled sexagesimal string ("05:35:17"), which differs between RA and the rest."""
    if isinstance(value, bool):
        raise DirectionError(f"{name}: {value!r} is not a coordinate")
    if isinstance(value, int | float):
        return float(value) * u.deg
    text = str(value).strip()
    try:
        return float(text) * u.deg
    except ValueError:
        pass
    try:
        return Angle(text, unit=bare_unit).to(u.deg)
    except (ValueError, u.UnitsError) as e:
        raise DirectionError(
            f"{name}: cannot read {text!r}; use degrees (83.8) or sexagesimal "
            "(5h35m17s, 05:35:17, -5d23m28s)"
        ) from e


def parse_ra(value: Number) -> u.Quantity:
    """Right ascension in degrees, 0 <= ra < 360. A bare ``05:35:17`` is hours."""
    ra = _angle(value, bare_unit=u.hourangle, name="right ascension")
    if not 0 <= ra.to_value(u.deg) < 360:
        raise DirectionError(f"right ascension {value!r} is outside 0-360 deg (0-24 h)")
    return ra


def parse_dec(value: Number) -> u.Quantity:
    dec = _angle(value, bare_unit=u.deg, name="declination")
    if not -90 <= dec.to_value(u.deg) <= 90:
        raise DirectionError(f"declination {value!r} is outside -90 to 90 deg")
    return dec


def parse_az(value: Number) -> u.Quantity:
    """Azimuth in degrees, north through east. Any value is wrapped into 0-360."""
    az = _angle(value, bare_unit=u.deg, name="azimuth")
    return u.Quantity(az.to_value(u.deg) % 360.0, u.deg)


def parse_alt(value: Number) -> u.Quantity:
    alt = _angle(value, bare_unit=u.deg, name="altitude")
    if not -90 <= alt.to_value(u.deg) <= 90:
        raise DirectionError(f"altitude {value!r} is outside -90 to 90 deg")
    return alt
