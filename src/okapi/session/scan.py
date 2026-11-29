"""Scan mode: cover an Az/Alt range with camera-sized tiles, taking frames at each.

``plan_tiles`` lays a grid of tile centres over the range. The camera is fixed to the alt-az
mount, so its frame edges follow the altitude and azimuth directions and rectangular tiles fit
without gaps. Azimuth steps grow by 1/cos(altitude) to keep the same sky overlap at every
altitude.

Two ways of following the sky while a tile is exposed (``mode``):

``sidereal``  The tile centres are fixed in the sky at the moment the scan starts (the range as
              it was at ``t_ref``) and the mount tracks each one. The result is a coherent patch
              of sky, with stars as points. Tiles that set below the altitude limit before their
              turn are skipped and reported.
``rate``      The mount holds each Az/Alt tile without tracking. Geostationary satellites do not
              move in the Az/Alt frame of a site on the ground, so at this "GEO rate" they stay
              fixed on the sensor while the stars trail. The scan covers the same Az/Alt patch
              all night.

Every frame gets a line in ``manifest.jsonl`` carrying what a stacking or mosaicking program
needs: file, tile, times, exposure, ISO, commanded and reported pointing, and, when the plate
solve worked, the solved centre, pixel scale, rotation and full WCS header. Progress is saved
after every frame so an interrupted scan resumes where it stopped.
"""

import contextlib
import json
import math
import os
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import astropy.units as u
import numpy as np
from astropy.coordinates import EarthLocation, SkyCoord
from astropy.time import Time
from astropy.wcs import WCS

from okapi import __version__
from okapi.camera.base import CameraError, CameraProtocol, CapturedImage, ExposureSettings
from okapi.clock import Clock
from okapi.coords import AltAzPosition, altaz_to_radec, radec_to_altaz
from okapi.frames import make_frame_id, metadata_for, write_in_folder
from okapi.mount.base import MAX_ALTITUDE, MIN_ALTITUDE, MountError, MountLimitError, MountProtocol
from okapi.solve.base import SolveError, SolverProtocol

MODES = ("sidereal", "rate")
T3I_SENSOR = (22.3 * u.mm, 14.9 * u.mm)  # APS-C, width x height


def field_of_view(
    focal_length: u.Quantity, sensor: tuple[u.Quantity, u.Quantity] = T3I_SENSOR
) -> tuple[u.Quantity, u.Quantity]:
    """Sky (width, height) covered by the sensor, with the width along azimuth."""
    f = focal_length.to_value(u.mm)
    return tuple(  # type: ignore[return-value]
        (2 * math.atan(dim.to_value(u.mm) / (2 * f)) * u.rad).to(u.deg) for dim in sensor
    )


MAX_EXPOSURE = 30 * u.s  # beyond this the T3i needs bulb mode (assumption A3, unverified)


@dataclass(frozen=True)
class ScanSpec:
    """What to scan. Azimuth is north through east; ``az_max`` below ``az_min`` means the range
    crosses north (350 to 10 is a 20 degree range). ``fov`` is the sensor's (width, height) on the
    sky, width along azimuth."""

    az_min: u.Quantity
    az_max: u.Quantity
    alt_min: u.Quantity
    alt_max: u.Quantity
    fov: tuple[u.Quantity, u.Quantity]
    exposure: u.Quantity
    iso: int = 1600
    frames_per_tile: int = 1
    overlap: float = 0.15
    mode: str = "sidereal"
    dither: u.Quantity = 0 * u.arcsec  # random offset of each frame from the tile centre, +-
    min_altitude: u.Quantity = 10 * u.deg  # sidereal tiles lower than this are skipped

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, not {self.mode!r}")
        if not 0 <= self.overlap < 0.9:
            raise ValueError("overlap must be in [0, 0.9)")
        if self.frames_per_tile < 1:
            raise ValueError("frames_per_tile must be at least 1")
        if self.iso <= 0:
            raise ValueError("iso must be positive")
        if not 0 < self.exposure.to_value(u.s) <= MAX_EXPOSURE.to_value(u.s):
            raise ValueError(f"exposure must be in (0, {MAX_EXPOSURE.to_value(u.s):g}] s")
        if not self.alt_min < self.alt_max:
            raise ValueError("alt_min must be below alt_max")
        floor = max(MIN_ALTITUDE, self.min_altitude)
        if self.alt_min < floor or self.alt_max > MAX_ALTITUDE:
            raise ValueError(
                f"altitude range must lie within [{floor.to_value(u.deg):g}, "
                f"{MAX_ALTITUDE.to_value(u.deg):g}] deg"
            )
        if self.span_az <= 0 * u.deg:
            raise ValueError("az_min and az_max must differ")
        if min(self.fov[0].to_value(u.deg), self.fov[1].to_value(u.deg)) <= 0:
            raise ValueError("fov must be positive")
        if self.dither < 0 * u.arcsec:
            raise ValueError("dither cannot be negative")
        room = self.overlap * min(self.fov[0], self.fov[1]) / 2
        if self.dither > room:
            raise ValueError(
                f"dither {self.dither.to_value(u.arcsec):g} arcsec is more than half the overlap "
                f"({room.to_value(u.arcsec):.0f} arcsec); it would open gaps between tiles"
            )

    @property
    def span_az(self) -> u.Quantity:
        return ((self.az_max - self.az_min) % (360 * u.deg)).to(u.deg)

    def to_json(self) -> dict[str, Any]:
        return {
            "az_min_deg": self.az_min.to_value(u.deg),
            "az_max_deg": self.az_max.to_value(u.deg),
            "alt_min_deg": self.alt_min.to_value(u.deg),
            "alt_max_deg": self.alt_max.to_value(u.deg),
            "fov_deg": [self.fov[0].to_value(u.deg), self.fov[1].to_value(u.deg)],
            "exposure_s": self.exposure.to_value(u.s),
            "iso": self.iso,
            "frames_per_tile": self.frames_per_tile,
            "overlap": self.overlap,
            "mode": self.mode,
            "dither_arcsec": self.dither.to_value(u.arcsec),
            "min_altitude_deg": self.min_altitude.to_value(u.deg),
        }


@dataclass(frozen=True)
class Tile:
    index: int  # position in scan order
    row: int  # 0 is the lowest altitude
    col: int  # 0 is the first azimuth of the range
    az: u.Quantity
    alt: u.Quantity


def _count(extent: float, size: float, step: float) -> int:
    """Tiles of ``size`` stepping by ``step`` needed to cover ``extent``."""
    if extent <= size:
        return 1
    return math.ceil((extent - size) / step - 1e-9) + 1


def plan_tiles(spec: ScanSpec) -> list[Tile]:
    """Tile centres in scan order: rows from low to high altitude, each row swept in alternating
    directions so the mount never makes a long return slew."""
    w, h = spec.fov[0].to_value(u.deg), spec.fov[1].to_value(u.deg)
    alt_lo, alt_hi = spec.alt_min.to_value(u.deg), spec.alt_max.to_value(u.deg)
    az0, span = spec.az_min.to_value(u.deg), spec.span_az.to_value(u.deg)
    step_h, step_w = h * (1 - spec.overlap), w * (1 - spec.overlap)

    n_rows = _count(alt_hi - alt_lo, h, step_h)
    if n_rows == 1:
        row_alts = [(alt_lo + alt_hi) / 2]
    else:
        row_alts = list(np.linspace(alt_lo + h / 2, alt_hi - h / 2, n_rows))

    tiles: list[Tile] = []
    for row, alt in enumerate(row_alts):
        # The lowest edge of the row has the widest azimuth footprint per degree on the sky, so
        # sizing the columns there keeps the overlap at least ``overlap`` everywhere in the row.
        edge = math.cos(math.radians(max(alt - h / 2, 0.0)))
        n_cols = _count(span * edge, w, step_w)
        if n_cols == 1:
            azs = [az0 + span / 2]
        else:
            half = (w / 2) / edge
            azs = list(np.linspace(az0 + half, az0 + span - half, n_cols))
        order = list(enumerate(azs))
        if row % 2 == 1:
            order.reverse()
        for col, az in order:
            tiles.append(Tile(len(tiles), row, col, (az % 360) * u.deg, alt * u.deg))
    return tiles


def estimate_duration(spec: ScanSpec, n_tiles: int, *, per_frame_overhead_s: float = 6.0) -> float:
    """Rough seconds for the scan: exposure plus about 6 s to read out and download each frame,
    and about 15 s per tile to slew and settle. Both overheads are guesses, not measurements."""
    per_tile = 15.0 + spec.frames_per_tile * (spec.exposure.to_value(u.s) + per_frame_overhead_s)
    return float(n_tiles * per_tile)


@dataclass(frozen=True)
class ScanConfig:
    settle_timeout: u.Quantity = 180 * u.s
    camera_attempts: int = 2
    max_consecutive_camera_failures: int = 3
    solve: bool = True
    solve_give_up_after: int = 5  # consecutive failures before solving is switched off
    seed: int = 0  # dither offsets are reproducible, so a resumed scan repeats them


@dataclass
class ScanReport:
    out_dir: Path
    n_tiles: int = 0
    frames: int = 0
    solved: int = 0
    skipped_tiles: dict[int, str] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    aborted: str | None = None


class _AbortError(RuntimeError):
    pass


def _atomic_write(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def wcs_summary(wcs: WCS) -> dict[str, Any]:
    """Pixel scale, rotation and the header of a solved frame's WCS."""
    cd = np.asarray(wcs.pixel_scale_matrix, dtype=float)
    scale = float(np.sqrt(abs(np.linalg.det(cd)))) * 3600.0
    # Direction of the image's +y axis, measured from north through east.
    angle = math.degrees(math.atan2(cd[0, 1], cd[1, 1]))
    return {
        "pixel_scale_arcsec": scale,
        "position_angle_deg": angle,
        "mirrored": bool(np.linalg.det(cd) > 0),
        "wcs_header": wcs.to_header_string(relax=True),
    }


def run_scan(
    spec: ScanSpec,
    *,
    mount: MountProtocol,
    camera: CameraProtocol,
    solver: SolverProtocol | None,
    clock: Clock,
    site: EarthLocation,
    out_dir: Path,
    config: ScanConfig = ScanConfig(),
    on_progress: Callable[[str], None] | None = None,
) -> ScanReport:
    out_dir.mkdir(parents=True, exist_ok=True)
    tiles = plan_tiles(spec)
    report = ScanReport(out_dir, n_tiles=len(tiles))
    say = on_progress or (lambda message: None)
    state_path, manifest_path = out_dir / "scan_state.json", out_dir / "manifest.jsonl"

    state: dict[str, Any] = {"seq": 0, "done": {}, "skipped": {}}
    if state_path.exists():
        try:
            state = json.loads(state_path.read_text())
            if state["spec"] != spec.to_json():
                report.aborted = (
                    f"{out_dir} holds a different scan; use another --out or remove "
                    f"{state_path.name} to start afresh"
                )
                return report
        except (OSError, ValueError, KeyError) as e:
            report.aborted = f"{state_path} is unreadable ({e}); move it aside to start afresh"
            return report
    else:
        state["spec"] = spec.to_json()
        state["t_ref"] = clock.now().utc.isot
    t_ref = Time(state["t_ref"], format="isot", scale="utc")
    state["site"] = {
        "lat_deg": float(site.lat.to_value(u.deg)),
        "lon_deg": float(site.lon.to_value(u.deg)),
        "height_m": float(site.height.to_value(u.m)),
    }
    state["tiles"] = [
        {"index": t.index, "row": t.row, "col": t.col, "az_deg": t.az.value, "alt_deg": t.alt.value}
        for t in tiles
    ]
    state["okapi_version"] = __version__

    def save() -> None:
        _atomic_write(state_path, json.dumps(state, indent=2, sort_keys=True))

    save()
    solving = config.solve and solver is not None
    solve_failures = 0
    camera_failures = 0

    def tile_sky(tile: Tile) -> SkyCoord:
        """Where the tile centre is in the sky, fixed at ``t_ref`` (sidereal mode)."""
        return altaz_to_radec(AltAzPosition(tile.az, tile.alt), site, t_ref)

    def capture(settings: ExposureSettings) -> CapturedImage | None:
        nonlocal camera_failures
        for _ in range(config.camera_attempts):
            try:
                image = camera.capture(settings)
                camera_failures = 0
                return image
            except CameraError:
                continue
        camera_failures += 1
        if camera_failures >= config.max_consecutive_camera_failures:
            raise _AbortError(
                f"{camera_failures} frames in a row failed: the camera would not expose"
            )
        return None

    def do_tile(tile: Tile) -> None:
        nonlocal solving, solve_failures
        key = str(tile.index)
        done = int(state["done"].get(key, 0))
        if done >= spec.frames_per_tile or key in state["skipped"]:
            return
        pos = AltAzPosition(tile.az, tile.alt)
        sky = tile_sky(tile) if spec.mode == "sidereal" else None
        try:
            if sky is not None:
                alt_now = radec_to_altaz(sky, site, clock.now()).alt
                if alt_now < spec.min_altitude:
                    why = f"altitude {alt_now.to_value(u.deg):.1f} deg is below the limit"
                    state["skipped"][key] = why
                    report.skipped_tiles[tile.index] = why
                    save()
                    return
                mount.slew_radec(sky)
                mount.wait_until_settled(config.settle_timeout)
                mount.start_tracking()
            else:
                mount.stop_tracking()
                mount.slew_altaz(pos)
                mount.wait_until_settled(config.settle_timeout)
        except MountLimitError as e:
            state["skipped"][key] = str(e)
            report.skipped_tiles[tile.index] = str(e)
            save()
            return
        except MountError as e:
            raise _AbortError(f"mount error on tile {tile.index}: {e}") from e

        # Dither offsets from the tile centre, arcsec: (east, north) on the sky in sidereal mode,
        # (azimuth, altitude) in rate mode. Each is an absolute re-slew, not a nudge: a relative
        # move while tracking would lose the sky's drift during the move.
        offset = np.zeros(2)
        for k in range(done, spec.frames_per_tile):
            if spec.dither > 0 * u.arcsec and k > 0:
                rng = np.random.default_rng((config.seed, tile.index, k))
                offset = rng.uniform(-1.0, 1.0, 2) * spec.dither.to_value(u.arcsec)
                try:
                    if sky is not None:
                        mount.slew_radec(
                            sky.spherical_offsets_by(offset[0] * u.arcsec, offset[1] * u.arcsec)
                        )
                        mount.wait_until_settled(config.settle_timeout)
                        mount.start_tracking()
                    else:
                        cos_alt = math.cos(math.radians(tile.alt.to_value(u.deg)))
                        mount.slew_altaz(
                            AltAzPosition(
                                tile.az + (offset[0] / cos_alt) * u.arcsec,
                                tile.alt + offset[1] * u.arcsec,
                            )
                        )
                        mount.wait_until_settled(config.settle_timeout)
                except MountError as e:
                    raise _AbortError(f"mount error while dithering tile {tile.index}: {e}") from e
            settings = ExposureSettings(spec.exposure, spec.iso)
            image = capture(settings)
            if image is None:
                report.warnings.append(f"tile {tile.index} frame {k + 1}: camera failed, skipped")
                continue
            frame_id = make_frame_id(image.start_time, state["seq"])
            state["seq"] += 1
            meta = metadata_for(image, frame_id=frame_id, mount=mount, site=site)
            path = write_in_folder(out_dir / "lights", frame_id, image, meta.to_json())
            mid = image.start_time + image.settings.exposure / 2
            nominal = sky if sky is not None else altaz_to_radec(pos, site, mid)
            record: dict[str, Any] = {
                "file": str(path.relative_to(out_dir)),
                "kind": "light",
                "frame_id": frame_id,
                "tile": tile.index,
                "row": tile.row,
                "col": tile.col,
                "frame_in_tile": k + 1,
                "mode": spec.mode,
                "start_time_utc": image.start_time.utc.isot,
                "exposure_s": image.settings.exposure_s,
                "iso": image.settings.iso,
                "tile_az_deg": tile.az.value,
                "tile_alt_deg": tile.alt.value,
                "nominal_ra_deg": float(nominal.ra.deg),  # type: ignore[attr-defined]
                "nominal_dec_deg": float(nominal.dec.deg),  # type: ignore[attr-defined]
                "dither_arcsec": [float(offset[0]), float(offset[1])],
                "dither_frame": "radec" if sky is not None else "altaz",
                "mount_az_deg": meta.mount_az_deg,
                "mount_alt_deg": meta.mount_alt_deg,
                "mount_ra_deg": meta.mount_ra_deg,
                "mount_dec_deg": meta.mount_dec_deg,
                "tracking": meta.tracking,
                "solved": False,
            }
            if solving and solver is not None:
                try:
                    result = solver.solve(image)
                except SolveError as e:
                    solve_failures += 1
                    record["solve_error"] = str(e)
                    if solve_failures >= config.solve_give_up_after:
                        solving = False
                        report.warnings.append(
                            f"plate solving failed {solve_failures} times in a row; "
                            "not solving the remaining frames (positions come from the mount)"
                        )
                else:
                    solve_failures = 0
                    report.solved += 1
                    record.update(
                        solved=True,
                        solved_ra_deg=float(result.center.ra.deg),  # type: ignore[attr-defined]
                        solved_dec_deg=float(result.center.dec.deg),  # type: ignore[attr-defined]
                    )
                    if result.wcs is not None:
                        record.update(wcs_summary(result.wcs))
            with open(manifest_path, "a") as f:
                f.write(json.dumps(record, sort_keys=True) + "\n")
            state["done"][key] = k + 1
            report.frames += 1
            save()
            say(f"tile {tile.index + 1}/{len(tiles)} frame {k + 1}/{spec.frames_per_tile}")

    try:
        for tile in tiles:
            do_tile(tile)
    except _AbortError as e:
        report.aborted = str(e)
    finally:
        with contextlib.suppress(MountError):
            mount.stop_tracking()
    for key, why in state["skipped"].items():
        report.skipped_tiles.setdefault(int(key), why)
    return report


def format_scan(report: ScanReport) -> str:
    lines = [
        f"tiles: {report.n_tiles}  frames taken: {report.frames}  plate-solved: {report.solved}"
    ]
    for index, why in sorted(report.skipped_tiles.items()):
        lines.append(f"skipped tile {index}: {why}")
    lines.extend(f"warning: {w}" for w in report.warnings)
    if report.aborted:
        lines.append(f"ABORTED: {report.aborted}")
    return "\n".join(lines)
