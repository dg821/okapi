"""Light frames of one target with the camera alone: N frames of a given length.

The mount is not touched, so this is for an object the hand control is tracking (or any field the
telescope already holds). Frames go into ``lights/`` under the output directory, numbered after
what is already there, next to the ``darks/``, ``biases/`` and ``flats/`` that ``calframes``
writes, so a stacking program finds them together.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import astropy.units as u
import numpy as np

from okapi.camera.base import CameraProtocol, ExposureSettings
from okapi.frames import write_in_folder
from okapi.session.calframes import (
    Decoder,
    SensorLevels,
    frame_sidecar,
    last_frame_number,
)

FOLDER = "lights"
MAX_TIMED_S = 30.0  # longer than the camera's own longest shutter speed needs bulb
BRIGHT_FRACTION = 0.5  # a sky background this far up the range is washing the frame out


@dataclass
class LightsReport:
    out_dir: Path
    taken: int = 0
    requested: int = 0
    fractions: list[float] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def folder(self) -> Path:
        return self.out_dir / FOLDER


def run_lights(
    camera: CameraProtocol,
    out_dir: Path,
    *,
    frames: int,
    exposure: u.Quantity,
    iso: int,
    target: str = "",
    decode: Decoder | None = None,
    levels: SensorLevels | None = None,
    say: Callable[[str], None] = lambda line: None,
) -> LightsReport:
    """Take ``frames`` frames. Each is on disk (image, then sidecar) before the next starts, so an
    interruption loses at most the frame being taken; running again adds to the folder."""
    if frames < 1:
        raise ValueError("frames must be at least 1")
    if exposure <= 0 * u.s:
        raise ValueError("exposure must be positive")
    levels = levels or SensorLevels()
    report = LightsReport(out_dir, requested=frames)
    if exposure.to_value(u.s) > MAX_TIMED_S:
        report.warnings.append(
            f"exposures over {MAX_TIMED_S:.0f} s use the camera's bulb mode, which is untested"
        )
    settings = ExposureSettings(exposure, iso)
    first = last_frame_number(report.folder, "light") + 1
    for i in range(frames):
        image = camera.capture(settings)
        extra: dict[str, object] = {"target": target} if target else {}
        note = ""
        if decode is not None:
            try:
                pixels = decode(image)
                fraction = levels.fraction(float(np.median(pixels)))
                extra["median_fraction"] = fraction
                report.fractions.append(fraction)
                note = f", median {fraction:.0%} of the range"
                if fraction > BRIGHT_FRACTION and not any("bright" in w for w in report.warnings):
                    report.warnings.append(
                        f"the background is {fraction:.0%} up the range: the sky is bright or the "
                        "exposure and ISO are too high"
                    )
            except Exception as e:  # the frame is on disk either way
                if not any("could not decode" in w for w in report.warnings):
                    report.warnings.append(f"could not decode the frames to check them: {e}")
        write_in_folder(
            report.folder,
            f"light_{first + i:04d}",
            image,
            frame_sidecar("light", first + i, image, **extra),
        )
        report.taken += 1
        say(f"  frame {i + 1}/{frames}: {exposure.to_value(u.s):g} s, ISO {iso}{note}")
    return report
