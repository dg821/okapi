"""One goto, with the position read back: the first thing to try on a real mount.

``run_goto`` sends the site and time, shows where the mount is and where it will go, asks for a
yes, slews, waits, and reports how far from the target the mount says it ended up. Optionally it
then tracks for a while and reports how far the sky position drifted over it.

What it can and cannot tell you. The positions are what the handset *reports* from its encoders.
Until okapi has aligned the mount against stars (which needs the camera) the handset's zero is
wherever it was powered on, so "az 100, alt 40" is a place in the handset's frame, not
necessarily in the sky. The error reported here is therefore how well the mount reached the
position it was told to reach, not how well that position matches the sky. Whether a star is
really in the eyepiece, you check by eye.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import astropy.units as u
import numpy as np
from astropy.coordinates import EarthLocation, SkyCoord
from astropy.time import Time

from okapi.clock import Clock
from okapi.coords import AltAzPosition, radec_to_altaz
from okapi.mount.base import MAX_ALTITUDE, MIN_ALTITUDE

POLL_S = 0.5  # how often to ask whether the goto has finished
PROGRESS_EVERY_S = 2.0
TRACK_STEP_S = 1.0  # the driver's own re-aim period
TRACK_REPORT_EVERY_S = 10.0


class GotoError(RuntimeError):
    """The goto could not be done (a target out of range, a timeout)."""


class GotoDeclinedError(GotoError):
    """The person said no, so the mount was not moved."""


class GotoMount(Protocol):
    """What ``run_goto`` needs: the SynScan driver itself, or an ``AlignedMount`` around it."""

    def set_site(self, site: EarthLocation) -> None: ...
    def set_time(self, t: Time) -> None: ...
    def get_altaz(self) -> AltAzPosition: ...
    def get_radec(self) -> SkyCoord: ...
    def slew_altaz(self, target: AltAzPosition) -> None: ...
    def slew_radec(self, target: SkyCoord) -> None: ...
    def is_slewing(self) -> bool: ...
    def abort(self) -> None: ...
    def start_tracking(self) -> None: ...
    def stop_tracking(self) -> None: ...
    def track_step(self) -> None: ...


@dataclass(frozen=True)
class TrackReport:
    seconds: float
    steps: int
    drift: u.Quantity  # change of the mount's own RA/Dec over the run: near 0 if tracking works
    worst: u.Quantity  # the largest drift seen at any step
    rms: u.Quantity
    samples: tuple[tuple[float, float], ...] = ()  # (seconds into the run, drift in arcsec)
    rates: tuple[tuple[float, float], ...] = ()  # the az, alt rate set at each step, arcsec/s


@dataclass(frozen=True)
class GotoResult:
    start: AltAzPosition
    aimed: AltAzPosition  # where the target was when the slew was sent
    arrived: AltAzPosition  # what the mount reported afterwards
    error: u.Quantity  # arrived vs where the target is at the end (it moves, for an RA/Dec one)
    seconds: float
    track: TrackReport | None


def describe(p: AltAzPosition) -> str:
    return f"az {p.az.to_value(u.deg):8.3f}  alt {p.alt.to_value(u.deg):+7.3f} deg"


def run_goto(
    mount: GotoMount,
    clock: Clock,
    *,
    altaz: AltAzPosition | None = None,
    radec: SkyCoord | None = None,
    site: EarthLocation | None = None,
    timeout: u.Quantity = 180 * u.s,
    track: u.Quantity = 0 * u.s,
    confirm: Callable[[], bool] | None = None,
    say: Callable[[str], None] = lambda line: None,
) -> GotoResult:
    """Slew to exactly one of ``altaz`` or ``radec``. An RA/Dec target, and tracking, need the
    ``site``. ``confirm`` is asked once, after the plan is shown and before anything moves."""
    if (altaz is None) == (radec is None):
        raise ValueError("give exactly one of altaz and radec")
    wants_track = track.to_value(u.s) > 0
    if (radec is not None or wants_track) and site is None:
        raise GotoError("an RA/Dec target, and tracking, need the site")
    if site is not None:
        mount.set_site(site)
        mount.set_time(clock.now())

    def target_now() -> AltAzPosition:
        if altaz is not None:
            return altaz
        assert radec is not None and site is not None
        return radec_to_altaz(radec, site, clock.now())

    start = mount.get_altaz()
    aimed = target_now()
    if not MIN_ALTITUDE <= aimed.alt <= MAX_ALTITUDE:
        raise GotoError(
            f"the target is at altitude {aimed.alt.to_value(u.deg):+.1f} deg, outside the "
            f"mount's limits ({MIN_ALTITUDE.to_value(u.deg):.0f} to "
            f"{MAX_ALTITUDE.to_value(u.deg):.0f} deg)"
        )
    say(f"now:      {describe(start)}")
    say(f"target:   {describe(aimed)}")
    say(f"distance: {start.separation(aimed).to_value(u.deg):.1f} deg to travel")
    if confirm is not None and not confirm():
        raise GotoDeclinedError("not confirmed: the mount did not move")

    began = clock.monotonic()
    if radec is not None:
        mount.slew_radec(radec)
    else:
        mount.slew_altaz(aimed)
    last_report = began
    while mount.is_slewing():
        elapsed = clock.monotonic() - began
        if elapsed > timeout.to_value(u.s):
            mount.abort()
            raise GotoError(f"still slewing after {elapsed:.0f} s: cancelled")
        if clock.monotonic() - last_report >= PROGRESS_EVERY_S:
            last_report = clock.monotonic()
            say(f"  slewing   {describe(mount.get_altaz())}")
        clock.sleep(POLL_S)
    seconds = clock.monotonic() - began
    arrived = mount.get_altaz()
    error = arrived.separation(target_now())
    say(f"arrived:  {describe(arrived)}  after {seconds:.0f} s")
    say(f"mount says it is {error.to_value(u.arcsec):.0f} arcsec from the target")
    if radec is not None:
        say("  (the sky moves 15 arcsec a second while the mount slews, so the arrival-time guess")
        say("   shows up here; running the same goto again starts close and closes most of it)")
    held = _hold(mount, clock, track, say) if wants_track else None
    return GotoResult(start, aimed, arrived, error, seconds, held)


def _hold(
    mount: GotoMount, clock: Clock, duration: u.Quantity, say: Callable[[str], None]
) -> TrackReport:
    """Track where the mount is pointing for ``duration``; the tracking is switched off after."""
    total = duration.to_value(u.s)
    mount.start_tracking()
    try:
        first = mount.get_radec()
        began = last_report = clock.monotonic()
        samples: list[tuple[float, float]] = []
        rates: list[tuple[float, float]] = []
        while clock.monotonic() - began < total:
            clock.sleep(TRACK_STEP_S)
            mount.track_step()
            drift = float(mount.get_radec().separation(first).to_value(u.arcsec))
            samples.append((clock.monotonic() - began, drift))
            rates.append(mount.last_rates or (0.0, 0.0))
            if clock.monotonic() - last_report >= TRACK_REPORT_EVERY_S:
                last_report = clock.monotonic()
                say(f"  tracking {samples[-1][0]:5.0f} s: drifted {drift:.1f} arcsec")
        drifts = np.array([d for _, d in samples]) if samples else np.zeros(1)
        return TrackReport(
            clock.monotonic() - began,
            len(samples),
            drifts[-1] * u.arcsec,
            float(drifts.max()) * u.arcsec,
            float(np.sqrt(np.mean(drifts**2))) * u.arcsec,
            tuple(samples),
            tuple(rates),
        )
    finally:
        mount.stop_tracking()
