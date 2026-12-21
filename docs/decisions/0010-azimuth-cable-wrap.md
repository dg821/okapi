# 0010: Keep the azimuth cables from winding up

Status: accepted. Verified on hardware only for one move.

## Context
The handset reports azimuth modulo 360 and (as far as seen) takes the shortest way to a target.
A calibration or scan that visits stars in one rotational direction therefore winds the cables the
same way each time, and the handset cannot say how many turns they have taken. On the real
telescope the tube kept turning clockwise during `calibrate`. A test goto from az 0 to az 200 went
counterclockwise, the 160 degree way, so shortest-path is what this handset does for that move.

## Decision
`SynScanMount` keeps an unwrapped azimuth, counted from where the telescope was powered up (taken
as the cables' rest position). `cable_limit` (default 180 degrees, `None` to disable) bounds it
either side. `slew_altaz` plans the move (`mount/cable.py`): one direct goto when the shortest way
stays within the limit, otherwise hops of at most 90 degrees the long way round, each started by
`is_slewing` when the previous one has stopped. A hop has no finishing move; the last one does.
`abort` and a new goto cancel pending hops. Winding past the limit by other means (tracking) is
warned about once.

## Consequences
* Power up with the cables unwound; the limit is measured from there.
* A move across the far seam costs more time (up to about 340 degrees in hops).
* The unwrapped azimuth is only as good as the readings: it is updated on every position read, so
  a goto longer than 180 degrees between reads would be misjudged. Hops are 90 degrees or less.
* Tracking drift past the limit is warned about, not prevented.
* Unverified: shortest-path behaviour for other moves, and the hop sequencing on the real handset.
