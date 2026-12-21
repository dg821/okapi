"""Keeping the azimuth cables from winding up.

The handset reports azimuth modulo 360 and takes the shortest way round to a target, so it does
not know (and cannot say) how many turns the cables have taken. A telescope that goes the same way
round on every move, as a scan or an alignment can, winds them tight. This keeps the *unwrapped*
azimuth, counted from where the telescope was powered up (taken as the cables' rest position), and
plans each move so that it stays within a limit either side of that, 180 degrees by default.

The handset takes the shortest way, so a move whose shortest way would cross the limit is made in
hops of at most ``max_hop`` degrees the long way round. Verified on the real 2.x handset only for
one move (0 to 200 degrees went counterclockwise, the 160-degree way).
"""

import math

DIRECT_MAX = 150.0  # a move this short or shorter, in the unwrapped direction, is its shortest way
MAX_HOP = 90.0


class CableError(ValueError):
    pass


def unwrap_step(previous: float, reading: float) -> float:
    """The unwrapped azimuth after a reading (0-360) when it was ``previous`` (any real number):
    the reading's representative nearest the previous value."""
    return previous + ((reading - previous + 180.0) % 360.0 - 180.0)


def plan_azimuth_hops(
    current: float,
    target: float,
    *,
    limit: float = 180.0,
    max_hop: float = MAX_HOP,
    direct_max: float = DIRECT_MAX,
) -> list[float]:
    """Unwrapped azimuths to go to, in order, to reach ``target`` (degrees, any wrap) from the
    unwrapped ``current`` without leaving ``[-limit, limit]``. The last one is the target itself.
    A single entry means one direct goto is safe."""
    if limit < 180.0:
        raise CableError("a limit under 180 degrees cannot reach every azimuth")
    candidates = [t for k in range(-3, 4) if -limit <= (t := (target % 360.0) + 360.0 * k) <= limit]
    if not candidates:
        raise CableError(f"azimuth {target:.1f} cannot be reached within +-{limit:.0f} degrees")
    goal = min(candidates, key=lambda t: abs(t - current))
    distance = goal - current
    if abs(distance) <= direct_max:
        return [goal]
    n = math.ceil(abs(distance) / max_hop)
    stops = [current + distance * i / n for i in range(1, n + 1)]
    stops[-1] = goal
    return stops
