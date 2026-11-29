"""Bench tools that need only the camera (no telescope): take one frame and look at it, or solve
an existing image file. Used to check camera control and the plate solver before a night."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.time import Time
from astropy.wcs.utils import proj_plane_pixel_scales

from okapi.camera.base import CameraProtocol, CapturedImage, ExposureSettings
from okapi.clock import SystemClock
from okapi.solve.base import SolverProtocol

Decoder = Callable[[CapturedImage], np.ndarray]


@dataclass(frozen=True)
class FrameStats:
    shape: tuple[int, int]
    median: float
    maximum: float
    pixels_at_maximum: int  # many pixels at the maximum means the sensor saturated


@dataclass(frozen=True)
class Snap:
    path: Path
    size_bytes: int
    start_time: Time
    stats: FrameStats | None
    stats_error: str = ""


def frame_stats(data: np.ndarray) -> FrameStats:
    return FrameStats(
        shape=(int(data.shape[0]), int(data.shape[1])),
        median=float(np.median(data)),
        maximum=float(data.max()),
        pixels_at_maximum=int(np.count_nonzero(data >= data.max())),
    )


def snap(
    camera: CameraProtocol,
    settings: ExposureSettings,
    out_dir: Path,
    decode: Decoder | None = None,
) -> Snap:
    """Take one frame, store the RAW file, and (if a decoder is given) report pixel statistics.
    A decoding problem is reported, not raised: the frame itself is already safely on disk."""
    image = camera.capture(settings)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = image.start_time.utc.strftime("%Y%m%dT%H%M%S")
    path = out_dir / f"snap_{stamp}{image.extension}"
    tmp = path.with_name(path.name + ".part")
    tmp.write_bytes(image.data)
    tmp.replace(path)
    stats, error = None, ""
    if decode is not None:
        try:
            stats = frame_stats(decode(image))
        except Exception as e:
            error = str(e)
    return Snap(path, len(image.data), image.start_time, stats, error)


@dataclass(frozen=True)
class SolveReport:
    center: SkyCoord
    pixel_scale: u.Quantity  # per solved (binned) pixel


def solve_file(path: Path, solver: SolverProtocol, settings: ExposureSettings) -> SolveReport:
    """Plate-solve a RAW file on disk. ``settings`` only fills the FITS header (exposure)."""
    image = CapturedImage(path.read_bytes(), path.suffix.lower(), SystemClock().now(), settings)
    result = solver.solve(image)
    scale = (
        float(np.mean(proj_plane_pixel_scales(result.wcs))) * 3600 * u.arcsec
        if result.wcs is not None
        else float("nan") * u.arcsec
    )
    return SolveReport(result.center, scale)
