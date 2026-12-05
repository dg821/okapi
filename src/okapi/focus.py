"""Focusing by numbers: measure how tight the stars are in a short frame, over and over, while
the focuser is turned by hand.

At prime focus the T3i has no lens to autofocus with and the Dobsonian's focuser has no motor, so
this is an aid for turning the knob, not an autofocus. It reports the *half-flux radius* (HFR) of
the stars: the flux-weighted mean distance of a star's light from its centre. It falls to a
minimum at best focus, it does not need a model of the star's shape, and a saturated or merged
star is easy to leave out. Watch the number fall, pass the minimum, and come back to it.

Only stars that can be trusted are counted: not touching the frame edge, not crowded, not
saturated, not a single hot pixel, with a flux-weighted size that does not run off the cutout.
If the stars are trailed (an untracked exposure that is too long) the HFR measures the trail, so
the elongation is reported and a note says so.
"""

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import cast

import astropy.units as u
import numpy as np
from scipy import ndimage as ndi

from okapi.astrometry.streaks import background
from okapi.camera.base import CameraProtocol, CapturedImage, ExposureSettings

Decoder = Callable[[CapturedImage], np.ndarray]

PIXEL_SIZE = 4.3 * u.um  # the T3i's unbinned pixel pitch
BINNING = 2  # the solver's decode bins 2x2, and so does focusing

# The T3i clips at about 15300 per pixel (seen in real frames); the 2x2 sum clips at four times it.
SATURATION = 15300.0 * BINNING**2 * 0.97
MIN_STARS = 3
TRAILED_ELONGATION = 1.6


def pixel_scale(focal_length: u.Quantity, binning: int = BINNING) -> u.Quantity:
    """Sky angle of one (binned) pixel."""
    ratio = float((PIXEL_SIZE * binning / focal_length).to_value(u.dimensionless_unscaled))
    return u.Quantity(np.degrees(ratio) * 3600.0, u.arcsec)


@dataclass(frozen=True)
class FocusReading:
    """What one frame says about focus. ``hfr`` is None when no star could be measured."""

    n_stars: int  # stars measured
    n_saturated: int  # bright stars left out because they clipped
    hfr_px: float | None  # median half-flux radius, in (binned) pixels
    hfr_arcsec: float | None
    peak: float | None  # median star peak above the background: it climbs as focus improves
    elongation: float | None  # median major/minor axis ratio; near 1 for round stars
    background: float
    note: str = ""

    @property
    def usable(self) -> bool:
        return self.hfr_px is not None


def _detect(data: np.ndarray, sigma: float = 5.0) -> tuple[np.ndarray, float, float]:
    """Peak positions (row, col) of candidate stars, the background and its noise."""
    level, noise = background(data)
    smooth = ndi.gaussian_filter(data - level, 1.0)
    _, smooth_noise = background(smooth)
    labels, n = cast(tuple[np.ndarray, int], ndi.label(smooth > sigma * smooth_noise))
    if n == 0:
        return np.empty((0, 2), dtype=int), level, noise
    peaks = np.array(ndi.maximum_position(smooth, labels, range(1, n + 1)), dtype=int)
    areas = ndi.sum_labels(np.ones_like(smooth), labels, range(1, n + 1))
    return peaks[areas >= 3], level, noise


def _measure_star(
    data: np.ndarray, level: float, noise: float, row: int, col: int, radius: int
) -> tuple[float, float, float] | None:
    """(half-flux radius, peak above background, elongation) of the star at a peak, or None if
    the star does not reach the quality needed for focusing."""
    h, w = data.shape
    r0, r1, c0, c1 = row - radius, row + radius + 1, col - radius, col + radius + 1
    if r0 < 0 or c0 < 0 or r1 > h or c1 > w:
        return None  # touches the edge
    cut = data[r0:r1, c0:c1] - level
    peak = float(cut[radius, radius])
    if peak <= 0:
        return None
    # A hot pixel has nothing around it; even a perfectly focused star has a bright halo.
    around = (cut[radius - 1, radius] + cut[radius + 1, radius]) / 2
    around += (cut[radius, radius - 1] + cut[radius, radius + 1]) / 2
    if around / 2 < 0.12 * peak:
        return None
    flux = np.where(cut > 1.5 * noise, cut, 0.0)
    total = flux.sum()
    if total <= 0:
        return None
    yy, xx = np.mgrid[-radius : radius + 1, -radius : radius + 1]
    cy, cx = (flux * yy).sum() / total, (flux * xx).sum() / total
    r = np.hypot(yy - cy, xx - cx)
    inside = r <= radius
    if flux[~inside].sum() > 0.05 * total:  # light running off the cutout: crowded or too big
        return None
    hfr = float((flux * r)[inside].sum() / flux[inside].sum())
    dx, dy = xx - cx, yy - cy
    cov = np.array(
        [
            [(flux * dx * dx).sum(), (flux * dx * dy).sum()],
            [(flux * dx * dy).sum(), (flux * dy * dy).sum()],
        ]
    )
    cov /= total
    evals = np.linalg.eigvalsh(cov)
    elong = float(np.sqrt(max(evals[1], 1e-12) / max(evals[0], 1e-12)))
    return hfr, peak, elong


def measure_focus(
    data: np.ndarray,
    *,
    scale: u.Quantity | None = None,
    saturation: float = SATURATION,
    max_radius: int = 24,
) -> FocusReading:
    """Measure the stars in a decoded (binned, mono) frame."""
    peaks, level, noise = _detect(data)
    if len(peaks) == 0:
        return FocusReading(0, 0, None, None, None, None, level, "no stars found")
    # a star is measured in a cutout that grows with it, so defocused stars are not clipped
    n_sat, results = 0, []
    for k, (row, col) in enumerate(peaks):
        others = np.delete(peaks, k, axis=0)
        near = np.min(np.hypot(others[:, 0] - row, others[:, 1] - col)) if len(others) else np.inf
        if near < 6:  # crowded
            continue
        if data[row, col] >= saturation:
            n_sat += 1
            continue
        radius = int(min(max_radius, max(8, near / 2 - 1))) if np.isfinite(near) else max_radius
        got = _measure_star(data, level, noise, int(row), int(col), radius)
        if got is not None:
            results.append(got)
    if len(results) < MIN_STARS:
        why = f"only {len(results)} usable star(s)"
        if n_sat:
            why += f" ({n_sat} saturated: shorten the exposure or lower the ISO)"
        return FocusReading(len(results), n_sat, None, None, None, None, level, why)
    hfr = float(np.median([r[0] for r in results]))
    peak = float(np.median([r[1] for r in results]))
    elong = float(np.median([r[2] for r in results]))
    notes = []
    if elong > TRAILED_ELONGATION:
        notes.append(
            f"stars are trailed (elongation {elong:.1f}): the size now measures the trail; "
            "shorten the exposure or track"
        )
    if n_sat:
        notes.append(f"{n_sat} saturated star(s) left out")
    return FocusReading(
        len(results),
        n_sat,
        hfr,
        float((hfr * scale).to_value(u.arcsec)) if scale is not None else None,
        peak,
        elong,
        level,
        "; ".join(notes),
    )


@dataclass(frozen=True)
class FocusStep:
    index: int  # 1-based frame number
    reading: FocusReading
    trend: str  # "better", "worse", "same" against the previous usable frame, or ""
    is_best: bool  # the smallest size seen so far
    best_hfr_px: float | None


def watch_focus(
    camera: CameraProtocol,
    decode: Decoder,
    settings: ExposureSettings,
    *,
    scale: u.Quantity | None = None,
    frames: int | None = None,
    same_within: float = 0.03,
) -> Iterator[FocusStep]:
    """Take frames one after another and yield a measurement of each. Runs ``frames`` frames, or
    until the caller stops iterating. Camera and decode errors are raised to the caller."""
    best: float | None = None
    previous: float | None = None
    index = 0
    while frames is None or index < frames:
        index += 1
        reading = measure_focus(decode(camera.capture(settings)), scale=scale)
        trend, is_best = "", False
        if reading.hfr_px is not None:
            if previous is not None:
                change = (reading.hfr_px - previous) / previous
                trend = (
                    "same" if abs(change) <= same_within else "better" if change < 0 else "worse"
                )
            previous = reading.hfr_px
            if best is None or reading.hfr_px < best:
                best, is_best = reading.hfr_px, True
        yield FocusStep(index, reading, trend, is_best, best)
