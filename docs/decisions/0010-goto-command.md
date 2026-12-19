# 0010: `okapi goto`, a first test of the mount that needs no camera

Status: accepted (December 2026)

## Context

With the camera out of action, `calibrate` and `night` cannot run (they plate-solve frames), yet
the mount is the least verified part of the system (goto, rate slews, tracking, `W`/`H`/`T` on a
2.x handset: ADR 0009). Nothing in the CLI could move the mount on its own.

## Decision

* `okapi goto` slews to one position, given as RA/Dec or Az/Alt (ADR 0007), and reads back
  where the mount ended up. The slewing logic is `session/goto.py::run_goto`, tested against the
  simulated handset; the CLI is a thin layer.
* It **asks before moving** (`--yes` to skip; a dry run never asks), after printing where the
  mount is, where it will go and how far. A target outside the altitude limits is refused before
  anything is sent. A slew that does not finish in `--timeout` is cancelled with `M`. Ctrl-C
  cancels the slew, and the port is always closed with the axes stopped.
* The site and time are sent to the handset first when known (GPS or `--fallback-*`). An RA/Dec
  target and `--track` need the site; they are usage errors before any port is opened.
* `--track N` starts the driver's Pi-side tracking and calls `track_step` itself once a second
  (no background thread, so the same code runs in simulation), then reports how far the mount's
  own RA/Dec moved. That is encoder-derived: it shows whether the commanded rates cancel the
  sky's rotation, not whether a star stayed in the eyepiece.
* What is measured is stated in the output every time: until the mount is aligned against stars
  the handset's zero is where it was powered on, so the reported error is the mount reaching
  its target, not the target matching the sky. For RA/Dec the arrival time is a guess from an
  assumed slew rate, so a few seconds' mistake shows as tens of arcseconds (15 arcsec per
  second); running the same goto again closes most of it. No second slew is done automatically.

## Consequences

* Goto, `L`, `M`, `W`, `H`, and with `--track` also `T` and `P`, can be tried on the real mount
  one step at a time, camera or no camera.
* `calibrate` and the rest are unchanged, and still need a working camera for the alignment.
