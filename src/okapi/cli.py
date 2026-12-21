"""Command-line entry point."""

import contextlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import astropy.units as u
import numpy as np
import typer
from astropy.coordinates import Angle, SkyCoord
from astropy.time import Time

from okapi import __version__, bench
from okapi import doctor as doc
from okapi.astrometry.observation import Observation, read_observations
from okapi.astrometry.timing import TimingError, estimate_time_offset
from okapi.camera.base import CameraError, CapturedImage, ExposureSettings
from okapi.camera.fake import BrightnessCamera, DefocusCamera
from okapi.camera.gphoto import GPhotoCamera, run_gphoto2
from okapi.clock import SimClock, SystemClock
from okapi.coords import AltAzPosition, altaz_to_radec, site_from_geodetic
from okapi.direction import DirectionError, parse_alt, parse_az, parse_dec, parse_ra
from okapi.focus import FocusStep, pixel_scale, watch_focus
from okapi.hardware import ALIGN_EXPOSURE_S, ALIGN_ISO, make_hardware_rig
from okapi.mount.base import MountError
from okapi.mount.handset_check import check_handset_site
from okapi.mount.synscan import SynScanMount
from okapi.mount.transport import SerialTransport, TracingTransport, Transport
from okapi.orbits.fit import OrbitFitError, determine_orbit
from okapi.orbits.simulate import geo_state
from okapi.sensors.base import GpsError
from okapi.sensors.nmea import NmeaGps
from okapi.session.calframes import CalFramesSpec, format_calframes, run_calframes
from okapi.session.calibrate import CalibrationError
from okapi.session.calibrate import calibrate as run_calibration
from okapi.session.goto import GotoDeclinedError, GotoError, describe, run_goto
from okapi.session.night import format_report, run_night
from okapi.session.plan import NightPlan, PlanError, load_plan
from okapi.session.ratetest import RateTestError, run_ratetest
from okapi.session.scan import (
    MODES,
    ScanConfig,
    ScanSpec,
    SkyScanSpec,
    SkyTile,
    estimate_duration,
    field_of_view,
    format_scan,
    plan_sky_tiles,
    plan_tiles,
    run_scan,
)
from okapi.sim import make_sim_rig, make_synscan_rig
from okapi.sim_night import decode_npy, make_night_rig
from okapi.solve.astap import TELESCOPE_FOCAL_LENGTH_MM, AstapSolver, Optics
from okapi.solve.base import SolveError, SolverProtocol
from okapi.targets import GeoSlotTarget, StateTarget, Target, TleTarget, parse_tles

app = typer.Typer(
    help="Control the Orion XT10g telescope and Canon T3i camera.", no_args_is_help=True
)


@app.callback()
def main() -> None:
    """okapi command group (subcommands below)."""


@app.command()
def version() -> None:
    """Print the okapi version."""
    typer.echo(__version__)


@app.command()
def calibrate(
    dry_run: bool = typer.Option(
        False, "--dry-run", help="Run against a simulated telescope, camera, solver and GPS."
    ),
    mount_port: str = typer.Option("", help="Hand control serial device, e.g. /dev/ttyUSB0"),
    gps_port: str = typer.Option("", help="GPS NMEA serial device, e.g. /dev/ttyACM0"),
    exposure: float = typer.Option(
        ALIGN_EXPOSURE_S, help="Alignment exposure, seconds (short: the mount is not tracking)"
    ),
    iso: int = typer.Option(ALIGN_ISO, help="Alignment ISO"),
    astap_path: str = typer.Option("astap_cli", help="ASTAP command-line executable"),
    focal_length: float = typer.Option(
        TELESCOPE_FOCAL_LENGTH_MM, help="Focal length in mm, with the 2x Barlow"
    ),
    fallback_lat: float | None = typer.Option(None, help="Site latitude if GPS has no fix, deg"),
    fallback_lon: float | None = typer.Option(None, help="Site longitude (east +), deg"),
    fallback_height: float = typer.Option(0.0, help="Site height, metres"),
    trace: bool = typer.Option(False, "--trace", help="Print every command and reply."),
) -> None:
    """Run the start-of-night calibration: GPS site/time, two-star alignment, verification."""
    if not dry_run and not (mount_port and gps_port):
        typer.echo("give --mount-port and --gps-port, or use --dry-run", err=True)
        raise typer.Exit(code=2)
    if (fallback_lat is None) != (fallback_lon is None):
        typer.echo("give both --fallback-lat and --fallback-lon", err=True)
        raise typer.Exit(code=2)
    fallback = (
        site_from_geodetic(fallback_lat, fallback_lon, fallback_height)
        if fallback_lat is not None and fallback_lon is not None
        else None
    )
    if not dry_run:
        _calibrate_hardware(
            mount_port, gps_port, exposure * u.s, iso, astap_path, fallback, trace, focal_length
        )
        return
    rig = make_sim_rig()
    try:
        rep = run_calibration(
            mount=rig.mount,
            camera=rig.camera,
            solver=rig.solver,
            gps=rig.gps,
            clock=rig.clock,
            settings=rig.settings,
        )
    except CalibrationError as e:
        typer.echo(f"calibration failed: {e}", err=True)
        raise typer.Exit(code=1) from e
    _report(rep)


def _open_transport(port: str, trace: bool) -> Transport:
    """The serial port to the hand control, with every byte printed if ``trace``."""
    serial_port = SerialTransport(port)
    return TracingTransport(serial_port, typer.echo) if trace else serial_port


@app.command("mount-info")
def mount_info(
    port: str = typer.Argument("", help="Serial device of the hand control, e.g. /dev/ttyUSB0"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Talk to a simulated hand control."),
    trace: bool = typer.Option(False, "--trace", help="Print every command and reply."),
    gps_port: str = typer.Option("", help="GPS device: also check the handset's site and time"),
    fallback_lat: float | None = typer.Option(None, help="Site latitude, to check the handset"),
    fallback_lon: float | None = typer.Option(None, help="Site longitude (east +)"),
    fallback_height: float = typer.Option(0.0, help="Site height, metres"),
) -> None:
    """Read-only first contact with the hand control: version, model, position, location, time.

    Sends only queries (never a goto, rate or setting), so it is safe to run on the real mount.
    With a site (--gps-port, or --fallback-lat and --fallback-lon) it also checks whether the
    handset's own RA/Dec agrees with the one computed from that site and the Pi's clock: that
    shows whether the handset has the right site and time even though it will not say."""
    if not dry_run and not port:
        typer.echo("give the serial port (e.g. /dev/ttyUSB0), or use --dry-run", err=True)
        raise typer.Exit(code=2)
    fallback = _fallback_site(fallback_lat, fallback_lon, fallback_height)
    wants_check = bool(gps_port) or fallback is not None
    check_site, _ = _goto_site(gps_port, fallback) if wants_check else (None, "")
    mount: SynScanMount | None = None
    clock: Any = SystemClock()
    try:
        if dry_run:
            rig = make_synscan_rig()
            mount, clock = rig.mount, rig.clock
        else:
            mount = SynScanMount(_open_transport(port, trace), clock)
        report = mount.read_report()
    except (MountError, OSError) as e:  # OSError covers a missing or busy serial port
        typer.echo(f"could not talk to the hand control: {e}", err=True)
        raise typer.Exit(code=1) from e
    finally:
        if mount is not None:
            mount._t.close()
    info = report.info
    legacy = " (older handset: two-byte version reply)" if info.version.is_legacy else ""
    typer.echo(f"firmware: {info.version}{legacy}")
    typer.echo(f"model: {info.model} ({info.model_name})")
    typer.echo(f"aligned: {'yes' if info.aligned else 'no'}")
    typer.echo(
        f"az/alt: {report.altaz.az.to_value(u.deg):.4f}, {report.altaz.alt.to_value(u.deg):.4f} deg"
    )
    none = "no answer (this handset does not support it; okapi does not need it)"
    if report.tracking_mode is None:
        typer.echo(f"handset tracking mode: {none}")
    else:
        typer.echo(f"handset tracking mode: {report.tracking_mode} (0 = off)")
    if report.location is None:
        typer.echo(f"handset location: {none}")
    else:
        typer.echo(f"handset location: {report.location[0]:.4f}, {report.location[1]:.4f} deg")
    if "time" in report.unanswered:
        typer.echo(f"handset time (UTC): {none}")
    elif report.time_utc is None:
        typer.echo("handset time (UTC): not set (the handset clock holds an invalid date)")
    else:
        typer.echo(f"handset time (UTC): {report.time_utc.isot}")
    if report.handset_radec is not None:
        ra, dec = report.handset_radec
        typer.echo(
            f"handset ra/dec: {ra:.4f}, {dec:+.4f} deg (by the handset's own stored site; "
            "unreliable until aligned, and not used by okapi)"
        )
        if check_site is not None:
            check = check_handset_site(report.altaz, report.handset_radec, check_site, clock.now())
            typer.echo(f"check: {check.describe()}")
    elif check_site is not None:
        typer.echo("check: the handset gave no RA/Dec, so its site and time cannot be compared")
    for w in mount.warnings:
        typer.echo(f"warning: {w}")


def _goto_target(
    ra: str | None, dec: str | None, az: str | None, alt: str | None
) -> tuple[SkyCoord | None, AltAzPosition | None]:
    """Exactly one complete pointing, in sky or horizon form, else a usage error."""
    sky, horizon = [v is not None for v in (ra, dec)], [v is not None for v in (az, alt)]
    if any(sky) and any(horizon):
        typer.echo("give the target as --ra/--dec or as --az/--alt, not both", err=True)
        raise typer.Exit(code=2)
    if not any(sky) and not any(horizon):
        typer.echo("give the target: --ra and --dec, or --az and --alt", err=True)
        raise typer.Exit(code=2)
    if any(sky) and not all(sky):
        typer.echo("a sky target needs both --ra and --dec", err=True)
        raise typer.Exit(code=2)
    if any(horizon) and not all(horizon):
        typer.echo("a horizon target needs both --az and --alt", err=True)
        raise typer.Exit(code=2)
    try:
        if ra is not None and dec is not None:
            return SkyCoord(parse_ra(ra), parse_dec(dec), frame="icrs"), None
        assert az is not None and alt is not None
        return None, AltAzPosition(parse_az(az), parse_alt(alt))
    except DirectionError as e:
        typer.echo(f"goto error: {e}", err=True)
        raise typer.Exit(code=2) from e


def _goto_site(gps_port: str, fallback: Any) -> tuple[Any, str]:
    """The site from the GPS if there is a port and a fix, else the fallback (or None)."""
    if not gps_port:
        return fallback, "fallback" if fallback is not None else ""
    import serial

    try:
        port = serial.serial_for_url(gps_port, baudrate=9600, timeout=2.0)
    except (OSError, serial.SerialException) as e:
        typer.echo(f"could not open the GPS: {e}", err=True)
        raise typer.Exit(code=1) from e
    try:
        fix = NmeaGps(lambda: port.readline().decode("ascii", errors="ignore")).read_fix()
        return fix.site, "GPS"
    except GpsError as e:
        if fallback is None:
            typer.echo(f"no GPS fix ({e}) and no --fallback-lat/--fallback-lon", err=True)
            return None, ""
        typer.echo(f"no GPS fix ({e}); using the fallback site")
        return fallback, "fallback"
    finally:
        port.close()


@app.command()
def goto(
    ra: str | None = typer.Option(None, help="Target RA: degrees, 5.5h, 5h35m17s or 05:35:17"),
    dec: str | None = typer.Option(None, help="Target Dec: degrees or -5d23m28s"),
    az: str | None = typer.Option(None, help="Target azimuth, north through east, deg"),
    alt: str | None = typer.Option(None, help="Target altitude, deg"),
    mount_port: str = typer.Option("", help="Hand control serial device, e.g. /dev/ttyUSB0"),
    gps_port: str = typer.Option("", help="GPS NMEA device (for the site), e.g. /dev/ttyACM0"),
    fallback_lat: float | None = typer.Option(None, help="Site latitude if GPS has no fix"),
    fallback_lon: float | None = typer.Option(None, help="Site longitude (east +)"),
    fallback_height: float = typer.Option(0.0, help="Site height, metres"),
    track: float = typer.Option(0.0, help="After arriving, track this long (s) and report drift"),
    timeout: float = typer.Option(180.0, help="Give up and cancel the slew after this many s"),
    yes: bool = typer.Option(False, "--yes", help="Do not ask before moving."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Use a simulated mount."),
    trace: bool = typer.Option(False, "--trace", help="Print every command and reply."),
    track_log: str = typer.Option(
        "", help="With --track: write each step (time, drift, rates) here"
    ),
    align: bool = typer.Option(
        False,
        "--align",
        help="First align on two stars with the camera (as scan does), so Az/Alt and RA/Dec are "
        "true: needs the camera, ASTAP, a clear sky and --gps-port",
    ),
    astap_path: str = typer.Option("astap_cli", help="With --align: ASTAP command-line executable"),
    focal_length: float = typer.Option(
        TELESCOPE_FOCAL_LENGTH_MM, help="Focal length in mm, with the 2x Barlow"
    ),
) -> None:
    """Slew the mount to one position and read back where it ended up.

    The target is RA/Dec or Az/Alt. An RA/Dec target, and --track, need the site (a GPS port or
    --fallback-lat/--fallback-lon). Until the mount is aligned against stars, positions are in
    the handset's own frame (zero where it was powered on), so this tests how well the mount
    reaches a position, not whether a star is in the eyepiece. With --align it first runs the same
    two-star alignment that scan and night use, and the position is then the true sky position."""
    sky, horizon = _goto_target(ra, dec, az, alt)
    if align and track > 0:
        typer.echo("--track and --align cannot be combined yet", err=True)
        raise typer.Exit(code=2)
    if align and not dry_run and not (mount_port and gps_port):
        typer.echo("--align needs --mount-port and --gps-port (or --dry-run)", err=True)
        raise typer.Exit(code=2)
    if not dry_run and not mount_port:
        typer.echo("give --mount-port (e.g. /dev/ttyUSB0), or use --dry-run", err=True)
        raise typer.Exit(code=2)
    fallback = _fallback_site(fallback_lat, fallback_lon, fallback_height)
    opened: Any = None
    setup: _NightSetup | None = None
    if align:
        setup, cal = _open_calibrated(
            dry_run=dry_run,
            mount_port=mount_port,
            gps_port=gps_port,
            astap_path=astap_path,
            fallback=fallback,
            satellites=[],
            trace=trace,
            focal_length=focal_length,
        )
        opened, clock, site, source = cal.mount, setup.clock, cal.site, "aligned"
    elif dry_run:
        rig = make_synscan_rig()
        opened, clock, site, source = rig.mount, rig.clock, rig.site, "simulated"
    else:
        site, source = _goto_site(gps_port, fallback)
        clock = SystemClock()
    if (sky is not None or track > 0) and site is None:
        typer.echo(
            "that needs the site: give --gps-port, or --fallback-lat and --fallback-lon", err=True
        )
        raise typer.Exit(code=2)
    if opened is None:
        try:
            opened = SynScanMount(_open_transport(mount_port, trace), clock)
        except (MountError, OSError) as e:
            typer.echo(f"could not talk to the hand control: {e}", err=True)
            raise typer.Exit(code=1) from e
    mount = opened
    if site is not None:
        typer.echo(f"site: {site.lat.deg:.4f}, {site.lon.deg:.4f} ({source})")
    if align:
        typer.echo("aligned on stars: Az/Alt and RA/Dec below are true sky positions")
    else:
        typer.echo(
            "note: okapi has not aligned this mount against stars, so positions are in the "
            "handset's own frame (zero where it was powered on); the mount reaching its target "
            "is what is tested (--align makes them true)"
        )
    try:
        result = run_goto(
            mount,
            clock,
            altaz=horizon,
            radec=sky,
            site=site,
            timeout=timeout * u.s,
            track=track * u.s,
            confirm=None if yes or dry_run else lambda: typer.confirm("Move the telescope now?"),
            say=typer.echo,
        )
    except GotoDeclinedError as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(code=1) from e
    except (GotoError, MountError, OSError) as e:
        typer.echo(f"goto failed: {e}", err=True)
        raise typer.Exit(code=1) from e
    except KeyboardInterrupt:
        with contextlib.suppress(MountError, OSError):
            mount.abort()
        typer.echo("interrupted: the slew was cancelled", err=True)
        raise typer.Exit(code=130) from None
    finally:
        if setup is not None:
            setup.close()
        else:
            mount.close()  # zeroes the axis rates and closes the port
        for w in mount.warnings:
            typer.echo(f"warning: {w}")
    if result.track is not None:
        t = result.track
        if track_log:
            lines = ["seconds,drift_arcsec,az_rate_arcsec_s,alt_rate_arcsec_s"]
            for (sec, d), (ra_, dr_) in zip(t.samples, t.rates, strict=False):
                lines.append(f"{sec:.2f},{d:.1f},{ra_:.2f},{dr_:.2f}")
            Path(track_log).write_text("\n".join(lines) + "\n")
            typer.echo(f"wrote {len(t.samples)} tracking steps to {track_log}")
        typer.echo(
            f"tracked {t.seconds:.0f} s: the mount's RA/Dec ended {t.drift.to_value(u.arcsec):.1f} "
            f"arcsec from where it began (worst {t.worst.to_value(u.arcsec):.1f}, rms "
            f"{t.rms.to_value(u.arcsec):.1f}); encoders, not the sky: check a star by eye"
        )
    typer.echo(f"ended at {describe(result.arrived)}")


@app.command()
def ratetest(
    mount_port: str = typer.Option("", help="Hand control serial device, e.g. /dev/ttyUSB0"),
    rate: float = typer.Option(30.0, help="Commanded rate, arcsec per second (sidereal is 15)"),
    seconds: float = typer.Option(6.0, help="How long to turn each axis, seconds"),
    resend: float = typer.Option(
        0.0, help="Send the same rate again this often, seconds (tracking does, every 1.4 s)"
    ),
    yes: bool = typer.Option(False, "--yes", help="Do not ask before moving."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Use a simulated mount."),
    trace: bool = typer.Option(False, "--trace", help="Print every command and reply."),
) -> None:
    """Measure how fast each axis really turns at a commanded rate, in both directions.

    Tracking drives the axes with rate commands and corrects from the measured position. This
    turns each axis at a known rate for a few seconds with no feedback and reports the speed it
    got, so a handset that turns slower, later or differently one way shows up as a number. The
    tube moves only a few arcminutes in all."""
    if not dry_run and not mount_port:
        typer.echo("give --mount-port (e.g. /dev/ttyUSB0), or use --dry-run", err=True)
        raise typer.Exit(code=2)
    if dry_run:
        rig = make_synscan_rig()
        mount, clock = rig.mount, rig.clock
    else:
        clock = SystemClock()
        try:
            mount = SynScanMount(_open_transport(mount_port, trace), clock)
        except (MountError, OSError) as e:
            typer.echo(f"could not talk to the hand control: {e}", err=True)
            raise typer.Exit(code=1) from e
    try:
        pos = mount.get_altaz()
        typer.echo(
            f"now: {describe(pos)}; each axis will turn both ways at {rate:g} arcsec/s for "
            f"{seconds:g} s ({rate * seconds / 60:.1f} arcmin each)"
        )
        if not (yes or dry_run) and not typer.confirm("Turn the axes now?"):
            typer.echo("not confirmed: the mount did not move", err=True)
            raise typer.Exit(code=1)
        results = run_ratetest(
            mount, clock, rate=rate, seconds=seconds, say=typer.echo, resend=resend
        )
    except (RateTestError, MountError, OSError) as e:
        typer.echo(f"rate test failed: {e}", err=True)
        raise typer.Exit(code=1) from e
    except KeyboardInterrupt:
        with contextlib.suppress(MountError, OSError):
            mount.stop_axes()
        typer.echo("interrupted: the axes were stopped", err=True)
        raise typer.Exit(code=130) from None
    finally:
        mount.close()
        for w in mount.warnings:
            typer.echo(f"warning: {w}")
    for name, pair in (("az", results[0:2]), ("alt", results[2:4])):
        plus, minus = pair[0].ratio, pair[1].ratio
        typer.echo(
            f"{name}: applies {plus * 100:.0f} % of the commanded rate going + and "
            f"{minus * 100:.0f} % going -"
        )


def _report(rep: Any) -> None:
    typer.echo(f"site: {rep.site.lat:.4f}, {rep.site.lon:.4f}")
    typer.echo(f"aligned on: {' + '.join(rep.stars)}")
    typer.echo(f"pointing model rms: {rep.model_rms.to_value(u.arcsec):.1f} arcsec")
    if rep.verification_error is not None:
        typer.echo(
            f"verification on {rep.verification_star}: "
            f"{rep.verification_error.to_value(u.arcsec):.0f} arcsec"
        )
    for w in rep.warnings:
        typer.echo(f"warning: {w}")


def _calibrate_hardware(
    mount_port: str,
    gps_port: str,
    exposure: Any,
    iso: int,
    astap_path: str,
    fallback: Any,
    trace: bool = False,
    focal_length: float = TELESCOPE_FOCAL_LENGTH_MM,
) -> None:
    try:
        rig = make_hardware_rig(
            mount_port=mount_port,
            gps_port=gps_port,
            exposure=exposure,
            iso=iso,
            astap_path=astap_path,
            trace=typer.echo if trace else None,
            focal_length=focal_length * u.mm,
        )
    except (MountError, OSError) as e:
        typer.echo(f"could not open the hardware: {e}", err=True)
        raise typer.Exit(code=1) from e
    try:
        rep = run_calibration(
            mount=rig.mount,
            camera=rig.camera,
            solver=rig.solver,
            gps=rig.gps,
            clock=rig.clock,
            settings=rig.settings,
            fallback_site=fallback,
        )
        _report(rep)
    except CalibrationError as e:
        typer.echo(f"calibration failed: {e}", err=True)
        raise typer.Exit(code=1) from e
    finally:
        rig.close()  # stops the axes and closes both serial ports


def _read_plan(plan_path: Path) -> NightPlan:
    try:
        return load_plan(plan_path)
    except PlanError as e:
        typer.echo(f"plan error: {e}", err=True)
        raise typer.Exit(code=2) from e


def _sim_truth(plan: NightPlan) -> list[Target]:
    """Satellites for a dry run: each geo item gets a real object 0.02 deg of longitude from its
    nominal slot (so aiming and the pointing trim have something to do); a TLE item is its own
    truth."""
    truth: list[Target] = []
    for it in plan.items:
        if isinstance(it.target, GeoSlotTarget):
            lon = float(it.target.longitude.to_value(u.deg)) + 0.02
            when = Time("2026-06-21T04:30:00", scale="utc")
            r, v = geo_state(lon, when)
            truth.append(StateTarget(f"sim-{it.name}", r, v, when))
        elif isinstance(it.target, TleTarget):
            truth.append(it.target)
    return truth


@dataclass
class _NightSetup:
    camera: Any
    solver: Any
    decode: Callable[[Any], np.ndarray]
    clock: Any
    calibrate: Callable[[], Any]
    close: Callable[[], None]


def _simulated_setup(satellites: list[Target]) -> _NightSetup:
    rig = make_night_rig(satellites)
    return _NightSetup(
        rig.camera,
        rig.solver,
        decode_npy,
        rig.clock,
        lambda: run_calibration(
            mount=rig.mount,
            camera=rig.camera,
            solver=rig.solver,
            gps=rig.gps,
            clock=rig.clock,
            settings=rig.settings,
        ),
        lambda: None,
    )


def _hardware_setup(
    mount_port: str,
    gps_port: str,
    astap_path: str,
    fallback: Any,
    trace: bool = False,
    focal_length: float = TELESCOPE_FOCAL_LENGTH_MM,
) -> _NightSetup:
    hw = make_hardware_rig(
        mount_port=mount_port,
        gps_port=gps_port,
        astap_path=astap_path,
        trace=typer.echo if trace else None,
        focal_length=focal_length * u.mm,
    )

    def calibrate_and_follow() -> Any:
        report = run_calibration(
            mount=hw.mount,
            camera=hw.camera,
            solver=hw.solver,
            gps=hw.gps,
            clock=hw.clock,
            settings=hw.settings,
            fallback_site=fallback,
        )
        # From here on slews go through the pointing model, so hint the solver with where the
        # aligned mount says it is pointing, not with the last star we centered.
        hw.mount.follow = report.mount.get_radec
        return report

    return _NightSetup(
        hw.camera, hw.solver, hw.solver.decoder, hw.clock, calibrate_and_follow, hw.close
    )


def _fallback_site(lat: float | None, lon: float | None, height: float) -> Any:
    if (lat is None) != (lon is None):
        typer.echo("give both --fallback-lat and --fallback-lon", err=True)
        raise typer.Exit(code=2)
    if lat is None or lon is None:
        return None
    return site_from_geodetic(lat, lon, height)


def _open_calibrated(
    *,
    dry_run: bool,
    mount_port: str,
    gps_port: str,
    astap_path: str,
    fallback: Any,
    satellites: list[Target],
    trace: bool = False,
    focal_length: float = TELESCOPE_FOCAL_LENGTH_MM,
) -> tuple[_NightSetup, Any]:
    """Open the rig (real or simulated) and run the nightly calibration. Returns the setup, which
    the caller must close, and the calibration report (its ``mount`` is the aligned mount)."""
    if not dry_run and not (mount_port and gps_port):
        typer.echo("give --mount-port and --gps-port, or use --dry-run", err=True)
        raise typer.Exit(code=2)
    try:
        setup = (
            _simulated_setup(satellites)
            if dry_run
            else _hardware_setup(mount_port, gps_port, astap_path, fallback, trace, focal_length)
        )
    except (MountError, OSError) as e:
        typer.echo(f"could not open the hardware: {e}", err=True)
        raise typer.Exit(code=1) from e
    try:
        cal = setup.calibrate()
    except CalibrationError as e:
        setup.close()
        typer.echo(f"calibration failed: {e}", err=True)
        raise typer.Exit(code=1) from e
    except BaseException:
        setup.close()
        raise
    _report(cal)
    return setup, cal


@app.command()
def night(
    plan_file: Path = typer.Argument(..., help="Night plan (JSON)"),
    out: Path = typer.Option("data/night", help="Output directory (resumes if it exists)"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Run the whole night in simulation."),
    mount_port: str = typer.Option("", help="Hand control serial device"),
    gps_port: str = typer.Option("", help="GPS NMEA serial device"),
    astap_path: str = typer.Option("astap_cli", help="ASTAP command-line executable"),
    focal_length: float = typer.Option(
        TELESCOPE_FOCAL_LENGTH_MM, help="Focal length in mm, with the 2x Barlow"
    ),
    fallback_lat: float | None = typer.Option(None, help="Site latitude if GPS has no fix"),
    fallback_lon: float | None = typer.Option(None, help="Site longitude (east +)"),
    fallback_height: float = typer.Option(0.0, help="Site height, metres"),
) -> None:
    """Run a night: calibrate, then stare at each target in the plan and fit orbits."""
    plan = _read_plan(plan_file)
    setup, cal = _open_calibrated(
        dry_run=dry_run,
        mount_port=mount_port,
        gps_port=gps_port,
        astap_path=astap_path,
        fallback=_fallback_site(fallback_lat, fallback_lon, fallback_height),
        satellites=_sim_truth(plan) if dry_run else [],
        focal_length=focal_length,
    )
    try:
        report = run_night(
            plan=plan,
            mount=cal.mount,
            camera=setup.camera,
            solver=setup.solver,
            decode=setup.decode,
            clock=setup.clock,
            site=cal.site,
            out_dir=out,
            recalibrate=lambda: setup.calibrate().mount,
        )
    finally:
        setup.close()
    typer.echo(format_report(report))
    if report.aborted:
        raise typer.Exit(code=1)


@app.command()
def orbit(
    files: list[Path] = typer.Argument(..., help="Observation files (*.obs.json)"),
    lat: float = typer.Option(..., help="Observer latitude, deg"),
    lon: float = typer.Option(..., help="Observer longitude, deg (east +)"),
    height: float = typer.Option(0.0, help="Observer height, metres"),
) -> None:
    """Fit a two-body orbit to observation files from `okapi night` (assumes one object)."""
    observations: list[Observation] = []
    for f in files:
        try:
            observations += read_observations(f)
        except (OSError, ValueError, KeyError) as e:
            typer.echo(f"cannot read {f}: {e}", err=True)
            raise typer.Exit(code=2) from e
    try:
        sol = determine_orbit(observations, site_from_geodetic(lat, lon, height))
    except OrbitFitError as e:
        typer.echo(f"no orbit: {e}", err=True)
        raise typer.Exit(code=1) from e
    el = sol.elements
    typer.echo(f"observations: {len(observations)}  epoch: {sol.epoch.utc.isot}")
    typer.echo(f"a = {el.a:.1f} km   e = {el.e:.5f}   i = {np.degrees(el.i):.3f} deg")
    typer.echo(
        f"raan = {np.degrees(el.raan):.3f}   argp = {np.degrees(el.argp):.3f}   "
        f"nu = {np.degrees(el.nu):.3f} deg"
    )
    typer.echo(f"position sigma (km): {', '.join(f'{x:.1f}' for x in sol.r_sigma)}")
    typer.echo(f"chi2 reduced: {sol.chi2_reduced:.2f}")
    for w in sol.warnings:
        typer.echo(f"warning: {w}")


@app.command()
def doctor(
    mount_port: str = typer.Option("", help="Handset serial port (skipped if empty)"),
    gps_port: str = typer.Option("", help="GPS serial port (skipped if empty)"),
    astap_path: str = typer.Option("astap_cli", help="ASTAP command-line executable"),
    data_dir: Path = typer.Option(Path("data"), help="Where frames will be stored"),
    skip_camera: bool = typer.Option(False, help="Do not look for the camera"),
) -> None:
    """Preflight: check each part of the rig and say what to fix. Moves nothing, takes no frames."""
    import serial

    checks = [doc.check_architecture()]
    if not skip_camera:
        checks.append(doc.check_camera(run_gphoto2))
    if gps_port:
        try:
            port = serial.serial_for_url(gps_port, baudrate=9600, timeout=2.0)
        except (OSError, serial.SerialException) as e:
            checks.append(doc.Check("gps", doc.FAIL, str(e), "check the port name and permissions"))
        else:
            gps = NmeaGps(lambda: port.readline().decode("ascii", errors="ignore"))
            checks += doc.check_gps(gps, SystemClock())
            port.close()
    if mount_port:

        def read() -> Any:
            m = SynScanMount(SerialTransport(mount_port), SystemClock())
            try:
                return m.read_report()
            finally:
                m._t.close()

        checks.append(doc.check_mount(read))
    checks.append(doc.check_astap(astap_path))
    checks.append(doc.check_earth_orientation())
    data_dir.mkdir(parents=True, exist_ok=True)
    checks.append(doc.check_disk(data_dir))
    typer.echo(doc.format_checks(checks))
    if any(c.status == doc.FAIL for c in checks):
        raise typer.Exit(code=1)


@app.command()
def timing(
    files: list[Path] = typer.Argument(..., help="*.obs.json files of one known satellite"),
    tle: Path = typer.Option(..., help="TLE file (fresh: LEO TLEs go stale in days)"),
    name: str = typer.Option("", help="Satellite name in the TLE file (default: the only one)"),
    lat: float = typer.Option(..., help="Observer latitude, deg"),
    lon: float = typer.Option(..., help="Observer longitude, deg (east +)"),
    height: float = typer.Option(0.0, help="Observer height, metres"),
) -> None:
    """Estimate the shutter delay from streaks of a satellite with a known orbit (e.g. the ISS)."""
    try:
        targets = parse_tles(tle.read_text())
        observations: list[Observation] = []
        for f in files:
            observations += read_observations(f)
    except (OSError, ValueError, KeyError) as e:
        typer.echo(f"cannot read input: {e}", err=True)
        raise typer.Exit(code=2) from e
    chosen = [t for t in targets if not name or name.lower() in t.name.lower()]
    if len(chosen) != 1:
        typer.echo(f"need exactly one satellite in the TLE file, matched {len(chosen)}", err=True)
        raise typer.Exit(code=2)
    try:
        res = estimate_time_offset(observations, chosen[0], site_from_geodetic(lat, lon, height))
    except TimingError as e:
        typer.echo(f"no estimate: {e}", err=True)
        raise typer.Exit(code=1) from e
    typer.echo(f"frames used: {res.n}")
    typer.echo(
        f"shutter offset: {res.offset.to_value(u.s):+.3f} s "
        f"(scatter {res.scatter.to_value(u.s):.3f} s)"
    )
    typer.echo("positive = the shutter opened later than the recorded start time")


def _make_camera() -> Any:
    return GPhotoCamera(SystemClock())


def _make_solver(
    astap_path: str, focal_length: float, hint: SkyCoord | None, radius: float
) -> SolverProtocol:
    return AstapSolver(
        astap_path=astap_path,
        optics=Optics(focal_length=focal_length * u.mm),
        hint=(lambda: hint) if hint is not None else None,
        search_radius=radius * u.deg,
    )


def _focus_line(step: FocusStep) -> str:
    r = step.reading
    if r.hfr_px is None or r.hfr_arcsec is None or r.peak is None:
        return f"{step.index:3d}  no measurement: {r.note}"
    trend = {"better": "better", "worse": "WORSE", "same": "same", "": ""}[step.trend]
    best = "  <- best so far" if step.is_best else ""
    return (
        f"{step.index:3d}  stars {r.n_stars:3d}  size {r.hfr_px:5.2f} px "
        f'({r.hfr_arcsec:4.1f}")  peak {r.peak:6.0f}  {trend:6s}{best}'
    )


@app.command()
def focus(
    exposure: float = typer.Option(1.0, help="Exposure per frame, seconds (short: stars trail)"),
    iso: int = typer.Option(3200, help="ISO"),
    frames: int = typer.Option(
        0, help="Frames to take; 0 keeps going until Ctrl-C (a dry run takes 11)"
    ),
    focal_length: float = typer.Option(
        TELESCOPE_FOCAL_LENGTH_MM, help="Focal length in mm, for the size in arcsec"
    ),
    dry_run: bool = typer.Option(
        False, "--dry-run", help="Watch a simulated camera being focused through the best point."
    ),
) -> None:
    """Help turn the focuser: take short frames over and over and print how tight the stars are.

    There is no autofocus at prime focus, so this is a meter, not a motor. Point at a bright
    star field, run it, and turn the focuser slowly: the size should fall, pass a minimum and
    rise again. Go back to the minimum. Stop with Ctrl-C."""
    settings = ExposureSettings(exposure * u.s, iso)
    scale = pixel_scale(focal_length * u.mm)
    if dry_run:
        clock = SimClock(Time("2026-06-21T04:30:00", scale="utc"))

        def width(i: int) -> float:  # through focus at frame 6, then out the far side
            return float(np.sqrt(1.3**2 + (0.7 * (i - 5)) ** 2))

        camera: Any = DefocusCamera(clock, width)
        decode = decode_npy
        frames = frames or 11
    else:
        from okapi.solve.astap import rawpy_decoder

        camera, decode = _make_camera(), rawpy_decoder(2)
    typer.echo(
        f"size is the half-flux radius of the stars; smaller is sharper "
        f"({scale.to_value(u.arcsec):.2f} arcsec per pixel). Ctrl-C to stop."
    )
    best: FocusStep | None = None
    last: FocusStep | None = None
    try:
        for step in watch_focus(camera, decode, settings, scale=scale, frames=frames or None):
            typer.echo(_focus_line(step))
            if step.reading.note and step.reading.hfr_px is not None:
                typer.echo(f"     note: {step.reading.note}")
            last = step
            if step.is_best:
                best = step
    except KeyboardInterrupt:
        typer.echo("")
    except CameraError as e:
        typer.echo(f"camera error: {e}", err=True)
        raise typer.Exit(code=1) from e
    except SolveError as e:  # the frame decoder reports its failures this way
        typer.echo(f"could not read the frame: {e}", err=True)
        raise typer.Exit(code=1) from e
    if best is None or best.reading.hfr_px is None or last is None:
        typer.echo("no frame had enough usable stars to measure.")
        return
    typer.echo(
        f"smallest size {best.reading.hfr_px:.2f} px, at frame {best.index} of {last.index}. "
        "Turn back to where it was smallest; if the latest is well above it, you went past."
    )


@app.command()
def snap(
    exposure: float = typer.Option(2.0, help="Exposure, seconds"),
    iso: int = typer.Option(1600, help="ISO"),
    out: Path = typer.Option(Path("data/snaps"), help="Where to store the RAW file"),
    solve: bool = typer.Option(False, "--solve", help="Also plate-solve the frame (blind)"),
    focal_length: float = typer.Option(
        TELESCOPE_FOCAL_LENGTH_MM, help="Focal length in mm, for --solve"
    ),
    astap_path: str = typer.Option("astap_cli", help="ASTAP command-line executable"),
) -> None:
    """Take one frame with the camera (no telescope needed) and check what came out."""
    settings = ExposureSettings(exposure * u.s, iso)
    try:
        from okapi.solve.astap import rawpy_decoder

        result = bench.snap(_make_camera(), settings, out, rawpy_decoder(2))
    except CameraError as e:
        typer.echo(f"camera error: {e}", err=True)
        raise typer.Exit(code=1) from e
    typer.echo(f"saved {result.path} ({result.size_bytes / 1e6:.1f} MB)")
    if result.stats is not None:
        st = result.stats
        typer.echo(
            f"decoded (binned 2x2): {st.shape[1]} x {st.shape[0]}, median {st.median:.0f}, "
            f"max {st.maximum:.0f}, pixels at max {st.pixels_at_maximum}"
        )
        if st.pixels_at_maximum > 50:
            typer.echo("warning: many saturated pixels; shorten the exposure or lower the ISO")
    else:
        typer.echo(f"could not decode the frame: {result.stats_error}", err=True)
    if solve:
        _run_solve(result.path, settings, astap_path, focal_length, None, 180.0)


def _run_solve(
    path: Path,
    settings: ExposureSettings,
    astap_path: str,
    focal_length: float,
    hint: SkyCoord | None,
    radius: float,
) -> None:
    try:
        rep = bench.solve_file(path, _make_solver(astap_path, focal_length, hint, radius), settings)
    except (SolveError, OSError) as e:
        typer.echo(f"solve failed: {e}", err=True)
        raise typer.Exit(code=1) from e
    c = rep.center
    typer.echo(
        f"solved: RA {c.ra.to_string(u.hour, precision=1)}  "
        f"Dec {c.dec.to_string(u.deg, precision=0)}  ({c.ra.deg:.4f}, {c.dec.deg:.4f} deg)"
    )
    typer.echo(f"pixel scale: {rep.pixel_scale.to_value(u.arcsec):.2f} arcsec/px (binned 2x2)")


def _hint_from_options(
    file: Path,
    ra: str | None,
    dec: str | None,
    az: str | None,
    alt: str | None,
    lat: float | None,
    lon: float | None,
    height: float,
    time: str | None,
) -> SkyCoord | None:
    """The solve hint, given as RA/Dec or as Az/Alt. Az/Alt is turned into RA/Dec for the site
    and the time the frame was taken, which is why it needs --lat and --lon."""
    if (ra is None) != (dec is None):
        typer.echo("give both --ra and --dec, or neither", err=True)
        raise typer.Exit(code=2)
    if (az is None) != (alt is None):
        typer.echo("give both --az and --alt, or neither", err=True)
        raise typer.Exit(code=2)
    if ra is not None and az is not None:
        typer.echo("give the hint as --ra/--dec or as --az/--alt, not both", err=True)
        raise typer.Exit(code=2)
    try:
        if ra is not None and dec is not None:
            return SkyCoord(parse_ra(ra), parse_dec(dec), frame="icrs")
        if az is None or alt is None:
            return None
        if lat is None or lon is None:
            typer.echo("an --az/--alt hint needs the site: give --lat and --lon", err=True)
            raise typer.Exit(code=2)
        pos = AltAzPosition(parse_az(az), parse_alt(alt))
        when = (
            Time(time, scale="utc")
            if time
            else Time(file.stat().st_mtime, format="unix", scale="utc")
        )
        sky = altaz_to_radec(pos, site_from_geodetic(lat, lon, height), when)
    except (DirectionError, ValueError, OSError) as e:
        typer.echo(f"cannot use the hint: {e}", err=True)
        raise typer.Exit(code=2) from e
    typer.echo(
        f"hint: az {pos.az.to_value(u.deg):.2f} alt {pos.alt.to_value(u.deg):.2f} at "
        f"{when.utc.isot} -> RA {sky.ra.deg:.3f} Dec {sky.dec.deg:.3f} deg"  # type: ignore[attr-defined]
        + ("" if time else " (time from the file's modification date; give --time if it is off)")
    )
    return sky


@app.command("solve")
def solve_command(
    file: Path = typer.Argument(..., help="A RAW image (.cr2) to plate-solve"),
    focal_length: float = typer.Option(TELESCOPE_FOCAL_LENGTH_MM, help="Focal length in mm"),
    ra: str | None = typer.Option(
        None, help="Hint: right ascension, degrees or hours (83.8, 5h35m17s, 05:35:17)"
    ),
    dec: str | None = typer.Option(None, help="Hint: declination (-5.4, -5d23m28s)"),
    az: str | None = typer.Option(
        None, help="Hint as Az/Alt instead: azimuth, north through east (needs --lat, --lon)"
    ),
    alt: str | None = typer.Option(None, help="Hint as Az/Alt instead: altitude, degrees"),
    lat: float | None = typer.Option(None, help="Site latitude for an Az/Alt hint, deg"),
    lon: float | None = typer.Option(None, help="Site longitude (east +) for an Az/Alt hint"),
    height: float = typer.Option(0.0, help="Site height, metres"),
    time: str | None = typer.Option(
        None,
        help="UTC time the frame was taken, for an Az/Alt hint (2026-11-30T03:27:30); "
        "default: the file's modification time",
    ),
    radius: float = typer.Option(10.0, help="Search radius around the hint, degrees"),
    exposure: float = typer.Option(2.0, help="Exposure recorded for the FITS header"),
    astap_path: str = typer.Option("astap_cli", help="ASTAP command-line executable"),
) -> None:
    """Plate-solve an existing RAW image (blind unless a hint is given as RA/Dec or Az/Alt)."""
    hint = _hint_from_options(file, ra, dec, az, alt, lat, lon, height, time)
    _run_solve(file, ExposureSettings(exposure * u.s, 1600), astap_path, focal_length, hint, radius)


@app.command()
def bodies(
    file: Path = typer.Argument(..., help="A RAW frame (.cr2) of a sidereal stare (round stars)"),
    body: list[str] = typer.Option(
        [], "--body", help="Planet or moon to look for (repeat); default: all of them"
    ),
    lat: float | None = typer.Option(
        None, help="Site latitude, deg (default: the frame's sidecar)"
    ),
    lon: float | None = typer.Option(None, help="Site longitude, east + (default: the sidecar)"),
    height: float = typer.Option(0.0, help="Site height, metres"),
    time: str | None = typer.Option(
        None, help="UTC time the exposure started (default: the sidecar's start_time_utc)"
    ),
    exposure: float | None = typer.Option(None, help="Exposure, seconds (default: the sidecar)"),
    focal_length: float = typer.Option(TELESCOPE_FOCAL_LENGTH_MM, help="Focal length in mm"),
    ra: str | None = typer.Option(None, help="Solve hint: right ascension"),
    dec: str | None = typer.Option(None, help="Solve hint: declination"),
    radius: float = typer.Option(10.0, help="Solve search radius around the hint, degrees"),
    search: float = typer.Option(40.0, help="Look this far (arcsec) around each prediction"),
    ephemeris: str = typer.Option(
        "builtin", help="astropy ephemeris: builtin, or de440 (download)"
    ),
    json_out: Path | None = typer.Option(None, "--json", help="Append the results here, as JSON"),
    astap_path: str = typer.Option("astap_cli", help="ASTAP command-line executable"),
) -> None:
    """Measure the positions of planets or the Moon in a frame, against the ephemeris.

    The frame is plate-solved, each body is predicted from the ephemeris and the site, and the
    brightest compact source near the predicted pixel is centroided. The offset is measured minus
    predicted, in arcseconds east and north. A body that is not in the frame is reported as such."""
    from okapi.astrometry.bodies import BODIES, BodyError, measure_bodies

    sidecar: dict[str, Any] = {}
    side_path = file.with_suffix(".json")
    if side_path.exists():
        with contextlib.suppress(OSError, ValueError):
            sidecar = json.loads(side_path.read_text())
    try:
        start = Time(time or sidecar["start_time_utc"], scale="utc")
        exp_s = float(exposure if exposure is not None else sidecar["exposure_s"])
        site_lat = float(lat if lat is not None else sidecar["site_lat_deg"])
        site_lon = float(lon if lon is not None else sidecar["site_lon_deg"])
    except (KeyError, ValueError) as e:
        typer.echo(
            f"need the frame's start time, exposure and site: give --time, --exposure, --lat and "
            f"--lon (missing or unreadable: {e})",
            err=True,
        )
        raise typer.Exit(code=2) from e
    wanted = tuple(b.lower() for b in body) or BODIES
    bad = [b for b in wanted if b not in BODIES]
    if bad:
        typer.echo(f"unknown body {bad[0]!r}; choose from {', '.join(BODIES)}", err=True)
        raise typer.Exit(code=2)
    hint = _hint_from_options(file, ra, dec, None, None, None, None, 0.0, None)
    site_h = float(sidecar.get("site_height_m", height)) if height == 0.0 else height
    site = site_from_geodetic(site_lat, site_lon, site_h)
    settings = ExposureSettings(exp_s * u.s, int(sidecar.get("iso", 1600)))
    try:
        solver = _make_solver(astap_path, focal_length, hint, radius)
        image = CapturedImage(file.read_bytes(), file.suffix.lower(), start, settings)
        solved = solver.solve(image)
        decode = getattr(solver, "decoder", None)
        pixels = decode(image) if decode is not None else None
        if solved.wcs is None or pixels is None:
            raise SolveError("the solver gave no pixel-to-sky mapping to measure in")
        results = measure_bodies(
            pixels,
            solved.wcs,
            start=start,
            exposure=exp_s * u.s,
            site=site,
            bodies=wanted,
            search=search * u.arcsec,
            saturation=0.98 * 4 * 15300.0,
            ephemeris=ephemeris,
        )
    except (SolveError, BodyError, OSError) as e:
        typer.echo(f"measurement failed: {e}", err=True)
        raise typer.Exit(code=1) from e
    c = solved.center
    typer.echo(
        f"solved: centre {c.ra.deg:.4f}, {c.dec.deg:.4f} deg; mid-exposure {results[0].time.isot}"
    )
    records = []
    for m in results:
        if m.measured is None or m.offset is None:
            typer.echo(f"{m.body:8s} {m.status}" + (f": {m.note}" if m.note else ""))
        else:
            typer.echo(
                f"{m.body:8s} {m.status}: RA {m.measured.ra.deg:.5f} Dec {m.measured.dec.deg:+.5f} "
                f"deg; measured - predicted {m.offset[0].value:+.1f} E {m.offset[1].value:+.1f} N "
                f"arcsec; flux {m.flux:.0f}" + (f"; {m.note}" if m.note else "")
            )
        records.append(
            {
                "body": m.body,
                "status": m.status,
                "time_utc": m.time.utc.isot,
                "predicted_ra_deg": float(m.predicted.ra.deg),
                "predicted_dec_deg": float(m.predicted.dec.deg),
                "measured_ra_deg": None if m.measured is None else float(m.measured.ra.deg),
                "measured_dec_deg": None if m.measured is None else float(m.measured.dec.deg),
                "offset_east_arcsec": None if m.offset is None else float(m.offset[0].value),
                "offset_north_arcsec": None if m.offset is None else float(m.offset[1].value),
                "flux": m.flux,
                "saturated": m.saturated,
                "elongation": m.elongation,
                "note": m.note,
                "ephemeris": ephemeris,
                "file": str(file),
            }
        )
    if json_out is not None:
        with open(json_out, "a") as f:
            for r in records:
                f.write(json.dumps(r, sort_keys=True) + "\n")


@app.command()
def scan(
    az_min: float | None = typer.Option(
        None, help="Az/Alt range: start azimuth, deg (north through east)"
    ),
    az_max: float | None = typer.Option(
        None, help="Az/Alt range: end azimuth; below --az-min crosses north"
    ),
    alt_min: float | None = typer.Option(None, help="Az/Alt range: lowest altitude, deg"),
    alt_max: float | None = typer.Option(None, help="Az/Alt range: highest altitude, deg"),
    ra_min: str | None = typer.Option(
        None, help="RA/Dec range: start right ascension (degrees, or 5h35m, 05:35)"
    ),
    ra_max: str | None = typer.Option(
        None, help="RA/Dec range: end right ascension; below --ra-min crosses 0 h"
    ),
    dec_min: str | None = typer.Option(None, help="RA/Dec range: lowest declination (-10, -10d)"),
    dec_max: str | None = typer.Option(None, help="RA/Dec range: highest declination"),
    exposure: float = typer.Option(..., help="Frame time at each tile, seconds (30 or less)"),
    mode: str = typer.Option(
        "sidereal",
        help="sidereal: track the sky, stars are points. "
        "rate: hold Az/Alt (GEO rate), geostationary objects stay put and stars trail. "
        "aimed: sky-fixed tiles with no tracking: each frame is aimed ahead to where its tile "
        "will be at mid-exposure and the mount holds still (stars trail)",
    ),
    iso: int = typer.Option(1600, help="ISO"),
    frames: int = typer.Option(1, help="Frames at each tile"),
    overlap: float = typer.Option(0.15, help="Fraction of overlap between neighbouring tiles"),
    dither: float = typer.Option(0.0, help="Random offset of each extra frame, arcsec (0 = off)"),
    focal_length: float = typer.Option(
        TELESCOPE_FOCAL_LENGTH_MM, help="Focal length in mm (sets the tile size)"
    ),
    solve: bool | None = typer.Option(
        None,
        "--solve/--no-solve",
        help="Plate-solve each frame (default: on for sidereal, off for rate and aimed; "
        "trailed stars rarely solve)",
    ),
    out: Path = typer.Option(Path("data/scan"), help="Output directory (resumes if it exists)"),
    preview: bool = typer.Option(
        False, "--preview", help="Print the tiles and a time estimate; touch no hardware."
    ),
    dry_run: bool = typer.Option(False, "--dry-run", help="Run the scan in simulation."),
    mount_port: str = typer.Option("", help="Hand control serial device"),
    gps_port: str = typer.Option("", help="GPS NMEA serial device"),
    astap_path: str = typer.Option("astap_cli", help="ASTAP command-line executable"),
    fallback_lat: float | None = typer.Option(None, help="Site latitude if GPS has no fix"),
    fallback_lon: float | None = typer.Option(None, help="Site longitude (east +)"),
    fallback_height: float = typer.Option(0.0, help="Site height, metres"),
) -> None:
    """Scan a region: tile it with camera-sized fields and take frames at each tile.

    Give the region as an Az/Alt range (--az-min --az-max --alt-min --alt-max) or as an RA/Dec
    range (--ra-min --ra-max --dec-min --dec-max), all four of one kind."""
    if mode not in MODES:
        typer.echo(f"--mode must be one of: {', '.join(MODES)}", err=True)
        raise typer.Exit(code=2)
    horizon = (az_min, az_max, alt_min, alt_max)
    sky = (ra_min, ra_max, dec_min, dec_max)
    if any(v is not None for v in horizon) and any(v is not None for v in sky):
        typer.echo("give the region as an Az/Alt range or an RA/Dec range, not both", err=True)
        raise typer.Exit(code=2)
    if all(v is None for v in horizon + sky):
        typer.echo(
            "give the region: --az-min --az-max --alt-min --alt-max, "
            "or --ra-min --ra-max --dec-min --dec-max",
            err=True,
        )
        raise typer.Exit(code=2)
    if any(v is None for v in horizon) and any(v is not None for v in horizon):
        typer.echo("an Az/Alt range needs all of --az-min --az-max --alt-min --alt-max", err=True)
        raise typer.Exit(code=2)
    if any(v is None for v in sky) and any(v is not None for v in sky):
        typer.echo("an RA/Dec range needs all of --ra-min --ra-max --dec-min --dec-max", err=True)
        raise typer.Exit(code=2)
    common: dict[str, Any] = {
        "fov": field_of_view(focal_length * u.mm),
        "exposure": exposure * u.s,
        "iso": iso,
        "frames_per_tile": frames,
        "overlap": overlap,
        "mode": mode,
        "dither": dither * u.arcsec,
    }
    spec: ScanSpec | SkyScanSpec
    try:
        if (
            az_min is not None
            and az_max is not None
            and alt_min is not None
            and alt_max is not None
        ):
            spec = ScanSpec(
                az_min * u.deg, az_max * u.deg, alt_min * u.deg, alt_max * u.deg, **common
            )
        else:
            assert ra_min is not None and ra_max is not None
            assert dec_min is not None and dec_max is not None
            spec = SkyScanSpec(
                parse_ra(ra_min), parse_ra(ra_max), parse_dec(dec_min), parse_dec(dec_max), **common
            )
    except ValueError as e:  # DirectionError is a ValueError
        typer.echo(f"scan error: {e}", err=True)
        raise typer.Exit(code=2) from e
    tiles = plan_tiles(spec) if isinstance(spec, ScanSpec) else plan_sky_tiles(spec)
    rows = max(t.row for t in tiles) + 1
    seconds = estimate_duration(spec, len(tiles))
    fov_w, fov_h = spec.fov
    typer.echo(
        f"field of view {fov_w.to_value(u.deg):.2f} x {fov_h.to_value(u.deg):.2f} deg; "
        f"{len(tiles)} tiles in {rows} rows x {len(tiles) // rows} columns "
        f"(about {seconds / 60:.0f} min, a rough estimate)"
    )
    if preview:
        for t in tiles:
            if isinstance(t, SkyTile):
                hms = Angle(t.ra).to_string(unit=u.hourangle, sep=":", precision=0, pad=True)
                where = f"ra {t.ra.to_value(u.deg):7.2f} ({hms})  dec {t.dec.to_value(u.deg):6.2f}"
            else:
                where = f"az {t.az.to_value(u.deg):7.2f}  alt {t.alt.to_value(u.deg):6.2f}"
            typer.echo(f"tile {t.index:3d}  row {t.row} col {t.col}  {where}")
        return
    fallback = _fallback_site(fallback_lat, fallback_lon, fallback_height)
    setup, cal = _open_calibrated(
        dry_run=dry_run,
        mount_port=mount_port,
        gps_port=gps_port,
        astap_path=astap_path,
        fallback=fallback,
        satellites=[],
        focal_length=focal_length,
    )
    try:
        report = run_scan(
            spec,
            mount=cal.mount,
            camera=setup.camera,
            solver=setup.solver,
            clock=setup.clock,
            site=cal.site,
            out_dir=out,
            config=ScanConfig(solve=(mode == "sidereal") if solve is None else solve),
            on_progress=typer.echo,
        )
    finally:
        setup.close()
    typer.echo(format_scan(report))
    if report.aborted:
        raise typer.Exit(code=1)


@app.command()
def lights(
    frames: int = typer.Option(..., help="Number of frames to take"),
    exposure: float = typer.Option(..., help="Length of each frame, seconds (30 or less)"),
    iso: int = typer.Option(1600, help="ISO: use the same for the darks, bias and flats"),
    target: str = typer.Option("", help="Name of the object, stored with each frame"),
    out: Path = typer.Option(Path("data/scan"), help="Output directory (frames go in lights/)"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Use a simulated camera."),
) -> None:
    """Take N frames of one target with the camera only (the mount is not touched).

    For an object the hand control is tracking. Frames are saved one at a time, so Ctrl-C keeps
    what has been taken, and running it again adds more."""
    from okapi.session.lights import run_lights
    from okapi.solve.astap import rawpy_decoder

    if dry_run:
        camera: Any = BrightnessCamera(SimClock(Time("2026-06-21T04:30:00", scale="utc")))
        decode = decode_npy
    else:
        camera, decode = _make_camera(), rawpy_decoder(2)
    try:
        report = run_lights(
            camera,
            out,
            frames=frames,
            exposure=exposure * u.s,
            iso=iso,
            target=target,
            decode=decode,
            say=typer.echo,
        )
    except ValueError as e:
        typer.echo(f"error: {e}", err=True)
        raise typer.Exit(code=2) from e
    except CameraError as e:
        typer.echo(f"camera error: {e}", err=True)
        raise typer.Exit(code=1) from e
    except KeyboardInterrupt:
        typer.echo("interrupted: the frames already taken are saved", err=True)
        raise typer.Exit(code=130) from None
    typer.echo(f"{report.taken} frame(s) in {report.folder}")
    for w in report.warnings:
        typer.echo(f"warning: {w}")


@app.command()
def calframes(
    iso: int = typer.Option(1600, help="ISO: use the same as the light frames"),
    darks: int = typer.Option(0, help="Number of dark frames (needs the telescope covered)"),
    dark_exposure: float = typer.Option(20.0, help="Dark exposure: same as the lights, seconds"),
    bias: int = typer.Option(0, help="Number of bias frames (shortest exposure, covered)"),
    flats: int = typer.Option(0, help="Number of flat frames (needs an evenly lit aperture)"),
    flat_exposure: float | None = typer.Option(
        None, help="Flat exposure, seconds (default: found automatically)"
    ),
    out: Path = typer.Option(Path("data/scan"), help="Output directory (use the scan's)"),
    yes: bool = typer.Option(False, "--yes", help="Do not stop to ask before each set."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Use a simulated camera."),
) -> None:
    """Take dark, bias and (optionally) flat frames for stacking. Needs only the camera."""
    if not (darks or bias or flats):
        typer.echo("ask for something: --darks N, --bias N and/or --flats N", err=True)
        raise typer.Exit(code=2)
    sim = BrightnessCamera(SimClock(Time("2026-06-21T04:30:00", scale="utc")))

    def prompt(kind: str, message: str) -> None:
        if dry_run:
            sim.lit = kind == "flat"
        if not yes and not dry_run:
            typer.prompt(f"{message} Press Enter when ready", default="", show_default=False)

    from okapi.solve.astap import rawpy_decoder

    try:
        spec = CalFramesSpec(
            iso=iso,
            darks=darks,
            dark_exposure=dark_exposure * u.s,
            bias=bias,
            flats=flats,
            flat_exposure=None if flat_exposure is None else flat_exposure * u.s,
        )
        report = run_calframes(
            spec,
            camera=sim if dry_run else _make_camera(),
            out_dir=out,
            decode=decode_npy if dry_run else rawpy_decoder(2),
            prompt=prompt,
        )
    except ValueError as e:
        typer.echo(f"error: {e}", err=True)
        raise typer.Exit(code=2) from e
    except CameraError as e:
        typer.echo(f"camera error: {e}", err=True)
        raise typer.Exit(code=1) from e
    typer.echo(format_calframes(report))
