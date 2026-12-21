"""Positions of solar-system bodies (planets, the Moon) measured in a plate-solved frame.

A planet is a bright point among the stars, so it is not found by looking for something that is
not a star: that would need a star catalog deeper than the one okapi carries. Instead the
ephemeris says where the body should be, the solved WCS turns that into a pixel, and the brightest
compact source near it is centroided. The result is the measured RA/Dec at mid-exposure and the
offset from the prediction (observed minus computed), which is the astrometric measurement.

Conventions and limits:

* The predicted position is the *astrometric* one: light-time corrected, seen from the site, with
  no aberration or deflection. A plate solution fits catalog positions (which have no aberration)
  to the frame, so aberration is absorbed in the solution and must not be added again.
* The built-in astropy ephemeris is used unless another is named. Its accuracy has NOT been checked
  here against a JPL ephemeris; read the offset as "measured minus built-in ephemeris", and expect
  the ephemeris to account for some of it. ``ephemeris="de440"`` uses JPL's (a one-off download).
* The Sun is not offered: nothing here should ever point a telescope at it.
* A frame is a sidereal stare (stars are points). In a trailed frame the plate solve fails first.
"""

from dataclasses import dataclass
from typing import Literal, cast

import astropy.units as u
import numpy as np
from astropy.coordinates import EarthLocation, SkyCoord, get_body, solar_system_ephemeris
from astropy.time import Time, TimeDelta
from astropy.wcs import WCS
from scipy import ndimage

from okapi.astrometry.streaks import background

BODIES = ("moon", "mercury", "venus", "mars", "jupiter", "saturn", "uranus", "neptune")
Status = Literal["measured", "not in frame", "not found", "confused"]

DETECTION_SIGMA = 5.0  # the smoothed peak must stand this far above the noise
ELONGATED = 1.8  # axis ratio above which the source is reported as trailed


class BodyError(ValueError):
    pass


@dataclass(frozen=True)
class BodyMeasurement:
    body: str
    status: Status
    time: Time  # mid-exposure
    predicted: SkyCoord  # ICRS, astrometric, seen from the site
    measured: SkyCoord | None = None  # ICRS, from the WCS, at mid-exposure
    pixel: tuple[float, float] | None = None  # (x, y), 0-based
    offset: tuple[u.Quantity, u.Quantity] | None = None  # (east, north), measured - predicted
    flux: float = 0.0  # background-subtracted counts in the aperture
    peak: float = 0.0
    saturated: bool = False
    elongation: float = 1.0  # major/minor axis of the source; about 1 for a round one
    competing: int = 0  # other sources in the search window at least half as bright
    note: str = ""


def predict_body(
    name: str, time: Time, site: EarthLocation, ephemeris: str = "builtin"
) -> SkyCoord:
    """Astrometric position of ``name`` as seen from ``site`` at ``time`` (ICRS axes)."""
    key = name.lower()
    if key not in BODIES:
        raise BodyError(f"unknown body {name!r}; choose from {', '.join(BODIES)}")
    with solar_system_ephemeris.set(ephemeris):
        topo = get_body(key, time, location=site)
    # The topocentric GCRS direction is the direction in ICRS-aligned axes from the observer;
    # transforming it to ICRS would move the observer to the barycentre and lose the parallax.
    return SkyCoord(topo.ra, topo.dec, frame="icrs")


def _moments(patch: np.ndarray, cx: float, cy: float) -> tuple[float, float]:
    """Centroid (x, y) of the positive pixels of ``patch`` weighted by their value, around
    (cx, cy), both in the patch's own pixel coordinates."""
    yy, xx = np.mgrid[0 : patch.shape[0], 0 : patch.shape[1]]
    for _ in range(4):
        r2 = (xx - cx) ** 2 + (yy - cy) ** 2
        w = np.where(r2 <= 4.0**2, np.clip(patch, 0.0, None), 0.0)
        total = w.sum()
        if total <= 0:
            break
        cx, cy = float((w * xx).sum() / total), float((w * yy).sum() / total)
    return cx, cy


def _elongation(patch: np.ndarray, cx: float, cy: float, peak: float) -> float:
    yy, xx = np.mgrid[0 : patch.shape[0], 0 : patch.shape[1]]
    mask = patch >= 0.3 * peak
    mask &= (xx - cx) ** 2 + (yy - cy) ** 2 <= 8.0**2
    if mask.sum() < 4:
        return 1.0
    w = patch[mask]
    x, y = xx[mask] - cx, yy[mask] - cy
    cov = (
        np.array(
            [
                [(w * x * x).sum(), (w * x * y).sum()],
                [(w * x * y).sum(), (w * y * y).sum()],
            ]
        )
        / w.sum()
    )
    vals = np.linalg.eigvalsh(cov)
    return float(np.sqrt(max(vals[1], 1e-9) / max(vals[0], 1e-9)))


def measure_body(
    image: np.ndarray,
    wcs: WCS,
    body: str,
    *,
    start: Time,
    exposure: u.Quantity,
    site: EarthLocation,
    search: u.Quantity = 40 * u.arcsec,
    saturation: float | None = None,
    ephemeris: str = "builtin",
) -> BodyMeasurement:
    """Find ``body`` near its predicted place in a solved frame and measure it.

    ``search`` is the radius around the prediction to look in: it must cover the pointing error of
    the solution and the ephemeris. ``saturation`` is the decoded level at which pixels clip."""
    mid = start + TimeDelta(exposure / 2)
    predicted = predict_body(body, mid, site, ephemeris)
    h, w = image.shape
    px, py = (float(v) for v in wcs.world_to_pixel_values(predicted.ra.deg, predicted.dec.deg))
    scale = float(np.mean(np.abs(wcs.pixel_scale_matrix.diagonal()))) * 3600 or 1.0
    radius = max(round(float(search.to_value(u.arcsec)) / scale), 3)

    def result(status: Status, **kw) -> BodyMeasurement:
        return BodyMeasurement(body, status, mid, predicted, **kw)

    if not (np.isfinite(px) and np.isfinite(py)) or not (0 <= px < w and 0 <= py < h):
        return result("not in frame")
    x0, x1 = max(int(px) - radius, 0), min(int(px) + radius + 1, w)
    y0, y1 = max(int(py) - radius, 0), min(int(py) + radius + 1, h)
    level, noise = background(image)
    patch = image[y0:y1, x0:x1].astype(float) - level
    smooth = ndimage.gaussian_filter(patch, 1.5)
    smooth_noise = max(noise / (2 * np.sqrt(np.pi) * 1.5), 1e-9)  # white noise through the filter
    iy, ix = np.unravel_index(int(np.argmax(smooth)), smooth.shape)
    if smooth[iy, ix] < DETECTION_SIGMA * smooth_noise:
        return result("not found", note="nothing above the noise near the predicted position")

    # other sources in the window at least half as bright as the strongest
    bright = smooth > max(0.5 * smooth[iy, ix], DETECTION_SIGMA * smooth_noise)
    _, n = cast(tuple[np.ndarray, int], ndimage.label(bright))
    competing = max(n - 1, 0)
    cx, cy = _moments(patch, float(ix), float(iy))
    yy, xx = np.mgrid[0 : patch.shape[0], 0 : patch.shape[1]]
    flux_mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= 6.0**2
    flux = float(patch[flux_mask].sum())
    peak = float(patch[iy, ix])
    raw_peak = float(image[y0:y1, x0:x1].max())
    x, y = cx + x0, cy + y0
    measured = SkyCoord(*(v * u.deg for v in wcs.pixel_to_world_values(x, y)), frame="icrs")
    d_east, d_north = predicted.spherical_offsets_to(measured)
    elong = _elongation(patch, cx, cy, peak)
    notes = []
    if elong > ELONGATED:
        notes.append(f"elongated ({elong:.1f}): trailed, or a close pair")
    saturated = saturation is not None and raw_peak >= saturation
    if saturated:
        notes.append("core saturated: the centroid is good only if the source is symmetric")
    if competing:
        notes.append(f"{competing} other source(s) in the search window: check it is the body")
    return result(
        "confused" if competing else "measured",
        measured=measured,
        pixel=(x, y),
        offset=(d_east.to(u.arcsec), d_north.to(u.arcsec)),
        flux=flux,
        peak=peak,
        saturated=saturated,
        elongation=elong,
        competing=competing,
        note="; ".join(notes),
    )


def measure_bodies(
    image: np.ndarray,
    wcs: WCS,
    *,
    start: Time,
    exposure: u.Quantity,
    site: EarthLocation,
    bodies: tuple[str, ...] = BODIES,
    **kw,
) -> list[BodyMeasurement]:
    """Every requested body, including those not in the frame (so the caller can say so)."""
    return [
        measure_body(image, wcs, b, start=start, exposure=exposure, site=site, **kw) for b in bodies
    ]
