"""Reading typed coordinates: plain numbers are degrees, sexagesimal is read by unit."""

import astropy.units as u
import pytest

from okapi.direction import DirectionError, parse_alt, parse_az, parse_dec, parse_ra


@pytest.mark.parametrize(
    "text, degrees",
    [
        (83.8, 83.8),
        ("83.8", 83.8),
        ("5h35m17s", 83.8208),  # explicit hours
        ("5.5h", 82.5),
        ("05:35:17", 83.8208),  # a bare sexagesimal RA is hours
        ("05 35 17", 83.8208),
        ("0", 0.0),
    ],
)
def test_right_ascension_forms(text, degrees):
    assert parse_ra(text).to_value(u.deg) == pytest.approx(degrees, abs=1e-3)


@pytest.mark.parametrize(
    "text, degrees",
    [
        (-5.4, -5.4),
        ("-5.4", -5.4),
        ("-5d23m28s", -5.3911),
        ("-05:23:28", -5.3911),  # a bare sexagesimal Dec is degrees
        ("30°", 30.0),
    ],
)
def test_declination_forms(text, degrees):
    assert parse_dec(text).to_value(u.deg) == pytest.approx(degrees, abs=1e-3)


def test_azimuth_wraps_and_altitude_is_limited():
    assert parse_az(370).to_value(u.deg) == pytest.approx(10)
    assert parse_az(-10).to_value(u.deg) == pytest.approx(350)
    assert parse_az("181d30m").to_value(u.deg) == pytest.approx(181.5)
    assert parse_alt("45d30m").to_value(u.deg) == pytest.approx(45.5)


@pytest.mark.parametrize(
    "fn, bad",
    [
        (parse_ra, 360),
        (parse_ra, -1),
        (parse_ra, "25h"),
        (parse_dec, 91),
        (parse_dec, "-95d"),
        (parse_alt, 91),
        (parse_ra, "nonsense"),
        (parse_az, ""),
        (parse_dec, True),
    ],
)
def test_bad_coordinates_are_named_in_the_error(fn, bad):
    with pytest.raises(DirectionError):
        fn(bad)


def test_the_error_says_which_coordinate_failed():
    with pytest.raises(DirectionError, match="right ascension"):
        parse_ra("nonsense")
    with pytest.raises(DirectionError, match="declination"):
        parse_dec(120)
