"""How fast does an axis really turn when it is told to?

Tracking commands each axis at a rate and corrects from the measured position. If the handset
turns an axis at less (or more) than it is told, or only after a delay, or differently in one
direction, the loop has to fight that. This turns each axis both ways at a known rate for a few
seconds with no feedback and fits the position against time, so the factor is a number and not a
guess. The motion is a few arcminutes at most.
"""

from collections.abc import Callable
from dataclasses import dataclass

import astropy.units as u
import numpy as np

from okapi.clock import Clock
from okapi.coords import wrap180
from okapi.mount.synscan import SynScanMount

SAMPLE_S = 0.5
SETTLE_S = 1.0  # samples before this are left out of the fit: the axis may still be speeding up
MAX_RATE = 120.0  # arcsec/s: a few times the sidereal rate, still a gentle crawl
MAX_SECONDS = 20.0
SAFE_ALT = (10.0, 80.0)  # deg: the tube must start well inside the altitude limits


class RateTestError(RuntimeError):
    pass


@dataclass(frozen=True)
class AxisRateResult:
    axis: str  # "az" or "alt"
    commanded: float  # signed arcsec/s
    measured: float  # signed arcsec/s: slope of the position over time
    lag: float  # s: when the fitted line crosses zero (about how late the axis starts)
    moved: float  # arcsec: total travel during the test

    @property
    def ratio(self) -> float:
        return self.measured / self.commanded


def measure_axis(
    mount: SynScanMount,
    clock: Clock,
    axis: str,
    rate: float,
    seconds: float,
    say: Callable[[str], None] = lambda line: None,
    resend: float = 0.0,
) -> AxisRateResult:
    """Turn one axis at ``rate`` arcsec/s (signed) for ``seconds`` and measure it. The axes are
    stopped again whatever happens. With ``resend`` the same rate is sent again that often, as
    tracking does: if the handset loses motion each time it is told, the result drops."""
    start = mount.get_altaz()
    times: list[float] = []
    offsets: list[float] = []
    began = clock.monotonic()
    zero, rate_q = 0.0 * u.arcsec / u.s, rate * u.arcsec / u.s
    try:

        def send() -> None:
            if axis == "az":
                mount.set_axis_rates(rate_q, zero)
            else:
                mount.set_axis_rates(zero, rate_q)

        send()
        last_sent = clock.monotonic()
        while clock.monotonic() - began < seconds:
            clock.sleep(SAMPLE_S)
            if resend > 0 and clock.monotonic() - last_sent >= resend:
                send()
                last_sent = clock.monotonic()
            now = mount.get_altaz()
            if axis == "az":
                off = wrap180(now.az - start.az).to_value(u.arcsec)
            else:
                off = (now.alt - start.alt).to_value(u.arcsec)
            times.append(clock.monotonic() - began)
            offsets.append(float(off))
    finally:
        mount.stop_axes()
    t, y = np.array(times), np.array(offsets)
    keep = t >= SETTLE_S
    if keep.sum() < 3:
        raise RateTestError("too few samples to fit a rate: run it for longer")
    slope, intercept = np.polyfit(t[keep], y[keep], 1)
    lag = float(-intercept / slope) if abs(slope) > 1e-9 else float("nan")
    lag = 0.0 if abs(lag) < 0.05 else lag  # not "-0.0"
    again = f", re-sent every {resend:g} s" if resend > 0 else ""
    say(
        f"  {axis:3s} {rate:+6.1f} arcsec/s commanded -> {slope:+6.1f} measured "
        f"({slope / rate * 100:4.0f} %), starts {lag:+.1f} s late, moved {y[-1]:+.0f} arcsec{again}"
    )
    return AxisRateResult(axis, rate, float(slope), lag, float(y[-1]))


def run_ratetest(
    mount: SynScanMount,
    clock: Clock,
    *,
    rate: float = 30.0,
    seconds: float = 6.0,
    say: Callable[[str], None] = lambda line: None,
    resend: float = 0.0,
) -> list[AxisRateResult]:
    """Each axis, both ways. Returns the four results in the order az+, az-, alt+, alt-."""
    if not 0 < rate <= MAX_RATE:
        raise RateTestError(f"rate must be between 0 and {MAX_RATE:.0f} arcsec/s")
    if resend < 0:
        raise RateTestError("resend must be 0 (never) or the seconds between re-sends")
    if not 2 * SETTLE_S <= seconds <= MAX_SECONDS:
        raise RateTestError(f"seconds must be between {2 * SETTLE_S:.0f} and {MAX_SECONDS:.0f}")
    alt = mount.get_altaz().alt.to_value(u.deg)
    if not SAFE_ALT[0] <= alt <= SAFE_ALT[1]:
        raise RateTestError(
            f"the tube is at altitude {alt:.1f} deg; start between {SAFE_ALT[0]:.0f} and "
            f"{SAFE_ALT[1]:.0f} deg so a rate test cannot reach the altitude limits"
        )
    results = []
    for axis in ("az", "alt"):
        for sign in (1.0, -1.0):
            results.append(measure_axis(mount, clock, axis, sign * rate, seconds, say, resend))
            clock.sleep(1.0)  # let it come to rest between runs
    return results
