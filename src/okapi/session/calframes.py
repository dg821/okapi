"""Calibration frames for stacking: darks, bias and (optionally) flats.

Frames go into one flat folder per kind under the output directory (``darks/``, ``biases/``,
``flats/``), next to the ``lights/`` that ``okapi scan`` writes, because that is how stacking
programs (Siril, DeepSkyStacker, PixInsight) want them.

* Darks need the same exposure, ISO and about the same sensor temperature as the lights, with
  no light reaching the sensor (cap on the telescope).
* Bias frames use the shortest exposure the camera has, at the lights' ISO.
* Flats need the same ISO, focus and optical train as the lights, and an evenly lit aperture
  (a light panel, a tablet showing white, or the twilight sky behind a diffuser). The exposure is
  found automatically so the frame lands about 40% of the way up the sensor's range.

Everything but the light source is automatic; ``prompt`` is called before each set so the person
can cover the telescope or place the panel.
"""

import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import astropy.units as u
import numpy as np

from okapi import __version__
from okapi.camera.base import CameraProtocol, CapturedImage, ExposureSettings
from okapi.frames import write_in_folder

Decoder = Callable[[CapturedImage], np.ndarray]
Prompt = Callable[[str, str], None]  # (kind, what to do) -> returns when the person is ready

# The T3i's shutter speeds in seconds, from the camera's own 1/3-stop labels. Flat exposures are
# snapped to these because the gphoto2 driver rejects a value the camera does not list.
_LABELS = [
    "1/4000",
    "1/3200",
    "1/2500",
    "1/2000",
    "1/1600",
    "1/1250",
    "1/1000",
    "1/800",
    "1/640",
    "1/500",
    "1/400",
    "1/320",
    "1/250",
    "1/200",
    "1/160",
    "1/125",
    "1/100",
    "1/80",
    "1/60",
    "1/50",
    "1/40",
    "1/30",
    "1/25",
    "1/20",
    "1/15",
    "1/13",
    "1/10",
    "1/8",
    "1/6",
    "1/5",
    "1/4",
    "0.3",
    "0.4",
    "0.5",
    "0.6",
    "0.8",
    "1",
    "1.3",
    "1.6",
    "2",
    "2.5",
    "3.2",
    "4",
    "5",
    "6",
    "8",
    "10",
    "13",
    "15",
    "20",
    "25",
    "30",
]


def _seconds(label: str) -> float:
    if "/" in label:
        num, den = label.split("/")
        return float(num) / float(den)
    return float(label)


FOLDERS = {"dark": "darks", "bias": "biases", "flat": "flats"}
SHUTTER_SPEEDS = tuple(_seconds(label) for label in _LABELS)
BIAS_EXPOSURE = SHUTTER_SPEEDS[0] * u.s


@dataclass(frozen=True)
class SensorLevels:
    """Black and white level of the decoded image, in the units ``decode`` returns.

    Defaults are the T3i's 14-bit raw values (black about 2048, clipping at about 15300 per pixel,
    the latter seen in real frames) times four for the 2x2 binned sum. The black level is assumed,
    not measured: it only shifts where "40%" lands, so a slightly different flat level is harmless.
    """

    black: float = 2048.0 * 4
    full: float = 15300.0 * 4

    def fraction(self, median: float) -> float:
        return (median - self.black) / (self.full - self.black)


@dataclass(frozen=True)
class CalFramesSpec:
    iso: int
    darks: int = 0
    dark_exposure: u.Quantity = 20 * u.s
    bias: int = 0
    flats: int = 0
    flat_exposure: u.Quantity | None = None  # None: find it automatically
    flat_target: float = 0.4  # fraction of the sensor range the flat should reach
    levels: SensorLevels = SensorLevels()

    def __post_init__(self) -> None:
        if min(self.darks, self.bias, self.flats) < 0:
            raise ValueError("frame counts cannot be negative")
        if not 0.1 <= self.flat_target <= 0.8:
            raise ValueError("flat_target must be between 0.1 and 0.8")
        if self.iso <= 0:
            raise ValueError("iso must be positive")
        if self.dark_exposure.to_value(u.s) <= 0:
            raise ValueError("dark exposure must be positive")


@dataclass
class CalFramesReport:
    out_dir: Path
    counts: dict[str, int] = field(default_factory=dict)
    flat_exposure: u.Quantity | None = None
    flat_fraction: float | None = None  # where the flats landed, 0 = black, 1 = full
    warnings: list[str] = field(default_factory=list)


def snap_shutter(seconds: float) -> float:
    """The camera's shutter speed nearest to ``seconds`` (on a log scale)."""
    return min(SHUTTER_SPEEDS, key=lambda s: abs(np.log(s / seconds)))


def find_flat_exposure(
    camera: CameraProtocol,
    decode: Decoder,
    *,
    iso: int,
    target: float,
    levels: SensorLevels,
    start: u.Quantity = 0.05 * u.s,
    tolerance: float = 0.1,
    max_tries: int = 8,
) -> tuple[u.Quantity, float, str]:
    """Search for the exposure that puts the flat near ``target``. Returns (exposure, fraction
    reached, note); the note is empty when the target was met. Test frames are not kept."""
    exposure = snap_shutter(float(start.to_value(u.s)))
    frac = float("nan")
    for _ in range(max_tries):
        image = camera.capture(ExposureSettings(exposure * u.s, iso))
        frac = levels.fraction(float(np.median(decode(image))))
        if abs(frac - target) <= tolerance:
            return exposure * u.s, frac, ""
        # brightness is linear in exposure above the black level; a dark scene gets a big step
        wanted = exposure * (target / frac if frac > 0.005 else 10.0)
        nxt = snap_shutter(wanted)
        if nxt == exposure:  # at the shutter's limit, or between two speeds
            break
        exposure = nxt
    side = "too bright even at the shortest shutter" if frac > target else "too dim even at 30 s"
    if abs(frac - target) <= 2 * tolerance:
        return exposure * u.s, frac, ""
    return exposure * u.s, frac, f"flat light is {side}: reached {frac:.0%} of the range"


def frame_sidecar(kind: str, index: int, image: CapturedImage, **extra: object) -> str:
    return json.dumps(
        {
            "kind": kind,
            "index": index,
            "start_time_utc": image.start_time.utc.isot,
            "exposure_s": image.settings.exposure_s,
            "iso": image.settings.iso,
            "okapi_version": __version__,
            **extra,
        },
        indent=2,
        sort_keys=True,
    )


def _take_set(
    camera: CameraProtocol,
    kind: str,
    folder: Path,
    count: int,
    settings: ExposureSettings,
    levels: SensorLevels,
    decode: Decoder | None,
    warnings: list[str],
) -> float | None:
    """Take ``count`` frames, number them after what is already in the folder, and return the
    median level (as a fraction of the sensor range) of the last frame when it can be decoded."""
    taken = last_frame_number(folder, kind)
    last: float | None = None
    for i in range(count):
        image = camera.capture(settings)
        extra: dict[str, float] = {}
        if decode is not None:
            try:
                last = levels.fraction(float(np.median(decode(image))))
                extra["median_fraction"] = last
            except Exception as e:  # the frame is on disk either way
                if not any("could not decode" in w for w in warnings):
                    warnings.append(f"could not decode {kind} frames to check them: {e}")
        write_in_folder(
            folder,
            f"{kind}_{taken + i + 1:04d}",
            image,
            frame_sidecar(kind, taken + i + 1, image, **extra),
        )
    return last


def last_frame_number(folder: Path, kind: str) -> int:
    """Highest frame number already in ``folder`` (0 if none)."""
    nums = [
        int(m.group(1))
        for p in folder.glob(f"{kind}_*.json")
        if (m := re.fullmatch(rf"{kind}_(\d+)", p.stem))
    ]
    return max(nums, default=0)


def run_calframes(
    spec: CalFramesSpec,
    *,
    camera: CameraProtocol,
    out_dir: Path,
    decode: Decoder | None = None,
    prompt: Prompt | None = None,
) -> CalFramesReport:
    """Take the requested darks, bias and flats into ``out_dir``. Existing frames are kept and
    new ones are numbered after them."""
    report = CalFramesReport(out_dir)
    ask: Prompt = prompt or (lambda kind, message: None)
    levels = spec.levels
    iso = spec.iso

    if spec.darks:
        folder = out_dir / FOLDERS["dark"]
        ask("dark", "Cover the telescope so no light reaches the camera.")
        settings = ExposureSettings(spec.dark_exposure, iso)
        _take_set_numbered(camera, "dark", folder, spec.darks, settings, levels, decode, report)
    if spec.bias:
        folder = out_dir / FOLDERS["bias"]
        ask("bias", "Keep the telescope covered: bias frames also need darkness.")
        settings = ExposureSettings(BIAS_EXPOSURE, iso)
        _take_set_numbered(camera, "bias", folder, spec.bias, settings, levels, decode, report)
    if spec.flats:
        ask("flat", "Light the aperture evenly (light panel, white tablet or twilight sky).")
        if spec.flat_exposure is not None:
            exposure = spec.flat_exposure
        elif decode is None:
            raise ValueError("finding a flat exposure needs a decoder; give flat_exposure instead")
        else:
            exposure, frac, note = find_flat_exposure(
                camera, decode, iso=iso, target=spec.flat_target, levels=levels
            )
            report.flat_fraction = frac
            if note:
                report.warnings.append(note)
        report.flat_exposure = exposure
        folder = out_dir / FOLDERS["flat"]
        settings = ExposureSettings(exposure, iso)
        last = _take_set_numbered(
            camera, "flat", folder, spec.flats, settings, levels, decode, report
        )
        if last is not None:
            report.flat_fraction = last
            if not 0.2 <= last <= 0.7:
                report.warnings.append(
                    f"flats landed at {last:.0%} of the sensor range; "
                    "aim for 30-50% (change the light or give --flat-exposure)"
                )
    return report


def _take_set_numbered(
    camera: CameraProtocol,
    kind: str,
    folder: Path,
    count: int,
    settings: ExposureSettings,
    levels: SensorLevels,
    decode: Decoder | None,
    report: CalFramesReport,
) -> float | None:
    last = _take_set(camera, kind, folder, count, settings, levels, decode, report.warnings)
    report.counts[kind] = report.counts.get(kind, 0) + count
    return last


def format_calframes(report: CalFramesReport) -> str:
    lines = [
        f"{kind}: {n} frame(s) in {report.out_dir / FOLDERS[kind]}"
        for kind, n in sorted(report.counts.items())
    ]
    if report.flat_exposure is not None:
        where = ""
        if report.flat_fraction is not None:
            where = f", median at {report.flat_fraction:.0%} of the range"
        lines.append(f"flat exposure: {report.flat_exposure.to_value(u.s):g} s{where}")
    lines.extend(f"warning: {w}" for w in report.warnings)
    return "\n".join(lines)
