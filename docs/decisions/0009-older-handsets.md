# 0009: Accept an older handset, and treat location, time and tracking-mode queries as optional

Status: accepted (December 2026)

## Context

The driver was written against the SynScan protocol v3.3 document, which says `V` answers six
hex digits and that `w`, `h` and `t` read the stored location, time and tracking mode. On the
real handset (docs/design/synscan-protocol-notes.md, "What our handset actually answered")
`V` answered two raw bytes (`02 02`, read as 2.2), `m` answered 1, and `w`, `h` and `t` were
never answered. `K`, `z`, `e` and `L` worked and the encoders followed the tube. So the link and
the position queries are fine; the handset is simply an older dialect. The handshake failed on
the version, and `mount-info` and `set_site` would have failed on the missing queries.

## Decision

* `parse_version` accepts the two-byte form and returns a legacy version (major below 3).
  A legacy handset gets a warning that its location, time and tracking-mode commands may be
  ignored and that goto and rate slews are untested, and it is not called "the wrong handset"
  because of its model byte (those codes are the v3 table's).
* Silence is tolerated only for queries okapi can do without (`w`, `h`, `t`, and the handset's
  own RA/Dec `e`). A reply that is wrong is still a `ProtocolError`. The driver tells the two
  apart with `NoReplyError`.
* `set_site` and `set_time` send the command, read it back if the handset answers, and otherwise
  warn and carry on. okapi works in Az/Alt and keeps the site and clock itself (ADR 0004), so
  the handset's copies only matter to someone using its keypad. A read-back that disagrees is
  still an error.
* `mount-info` lists what the handset did not answer and prints the handset's own RA/Dec. That
  RA/Dec is diagnosis only: it showed the handset was using a default site (41.65 deg north).
* Tracking and goto are **not** changed. `T`, `b` and `P` may not behave on this firmware; if
  they do not, they fail loudly (`hand control did not answer`), and a firmware update or a
  different driver is a separate decision to make after trying them on the mount.

## Consequences

* `mount-info` works on the real handset. Nothing about goto accuracy or tracking is verified.
* The simulator gained `ignores="..."` (command letters the handset never answers), a two-byte
  `V` for firmware below 3, and `e`; its framing no longer treats `e` as an 18-byte command.
* If a handset ever answers `w`/`h`/`t` differently from the document, the existing read-back
  checks catch it.

## Addendum: rate slews are also optional (found on the first real goto)

`slew_altaz` zeroed both axis rates (`P`) before every goto, and so did `abort`, `stop_tracking`
and `close`. A handset that does not answer `P` made the first goto wait 5.5 s per command and
then fail before `b` was ever sent. Now the first unanswered `P` while *stopping* marks the
handset as not taking rate slews, warns once, and later stops are no-ops (nothing of ours can be
moving). Starting tracking on such a handset is refused with a clear message, before `T` is sent.
A handset that answered `P` earlier and then goes silent is still an error. `--trace` on `goto`
and `mount-info` prints every command, reply and delay (`TracingTransport`) so a stuck or ignored
command is visible instead of silent.

## Addendum: `L` stays "busy" after the goto has ended (found on the second real goto)

On the real handset `L` answered `1#` for as long as it was asked, long after the position had
stopped changing (`00000000,0E37E000` in every reading, 22 arcsec short of the target). The
goto command waited on `L` and never returned. Now, if `L` says "busy" while the tube has not
moved for 3 s (`STILL_TIME_S`, `STILL_ANGLE` 0.003 deg), the driver warns once, sends `M` once in
case that clears the flag, and from then on never asks `L`: a goto is over when the tube has been
still for 3 s. A handset whose `L` does go back to 0 is never second-guessed. The price on this
handset is about 3 s after every goto; a goto that stalls far from its target also ends after 3 s
and the caller sees the large error. The same trace showed the handset acknowledging the
rate-zero `P` commands and `M`.

### Refinement: negative moves overshoot by 3 deg (found on the third and fourth real gotos)

The handset lands within about 30 arcsec when an axis moves the positive way (clockwise, up) but
stops about 3 deg (2.996) past the target when it moves the other way, and stays there: az 90 to 0
ended at 357.003, 270 target ended at 267.004 (still there minutes later), and a downward goto to
alt 20 ended at 17.009. It does not come back by itself (checked over 20 s and over minutes), so
"still" is not "arrived".

* A goto ends on the position only when the tube is still for `STILL_TIME_S` *and* within
  `NEAR_TARGET` (0.05 deg) of the target, or has been still for `STALL_TIME_S` (20 s) anywhere,
  in which case a warning says how far short it stopped.
* On a legacy handset, a goto that moves an axis backwards (more than `NEAR_TARGET`) is followed by
  a second goto, started by `is_slewing` itself, from where the tube ended up. Every caller
  already waits on `is_slewing`, so none of them changes. The second move aims each axis only where
  it must go forward, so a small backwards correction cannot overshoot again. A miss larger than
  `MAX_APPROACH` (10 deg) is treated as a stall and not corrected.
* A downward goto to an altitude within `OVERSHOOT_GUARD` (3.5 deg) of the 5 deg limit is refused
  on a legacy handset, because the overshoot would carry the tube below the limit.
* The simulator reproduces it: `overshoot` (deg, backwards axes only) and `return_pause_s`
  (None: stays there).

Assumed, not measured: that the overshoot applies to every backwards move and not only long ones,
and that a short positive move lands as accurately as the long ones did. The next real goto with
`--trace` checks both.

### Refinement: an odd acknowledgement of the site is a warning (found on the first `--gps-port` run)

Sending the GPS site made the handset answer `06 23`, not `23`, and `goto` stopped with `expected
'#' after b'W'` before moving anything. okapi does not need the handset's copy of the site or time,
so an acknowledgement that is not `#` is now a warning (`it may or may not have stored it`), like
silence is, and the goto goes ahead. A read-back that disagrees is still an error. Because the
handset will not read the site back, `okapi mount-info --gps-port ...` compares its own RA/Dec with
the one computed from the GPS site and the Pi's clock (`mount/handset_check.py`): a difference in
RA is clock or longitude, in Dec latitude, and the handset is checked in either J2000 or of-date
coordinates, whichever it turns out to use.

### Refinement: the older handset loses motion on every rate command (measured)

`okapi ratetest` at 12 arcsec/s: sent once, each axis turns at 95-101 % of the commanded rate in
both directions (also at 8, 15 and 30 arcsec/s); sent again every 1.4 s, the same rate gives only
58-68 %. Each rate command costs the axis about half a second of motion, even when the rate is
unchanged (the "starts 0.2-0.5 s late" in every run is the same effect). Re-aiming every step, as
Pi-driven tracking did, therefore lost about a third of the motion, and the proportional loop made
it up with a steady position error (10 arcsec) and rates 1.5 times the sky's.

So on firmware 2.x `track_step` re-aims only every 5 s (`LEGACY_RESEND_S`) and raises the rate by
the known loss (`LEGACY_RESTART_LOSS_S` = 0.5 s over the 5 s cycle, about 11 %). Newer handsets are
still re-aimed every step. The 0.5 s is one measurement on one handset: `ratetest --resend 5`
should now read about 90 %. Unexplained: the mount also lurched about 140 arcsec in one cycle on
one axis every 30 s or so, then was pulled back; the cause (stick-slip?) is not known.

### Refinement: a reply that arrives one command late (found in `okapi calibrate`)

`calibrate` failed with `malformed position reply b'#'` on a `z`, and then, while closing, `expected
'#' after b'P', got b'7254FC00,22B6CD00#'`: every reply was one command behind. A reply that comes
after the driver has stopped waiting (the older handset leaves `H`, `w`, `h` and `t` unanswered, and
may answer some of them late) is read as the answer to the next command, and the stream stays
shifted. Which command it was in this case is not known: the run had no `--trace`.

The driver now (1) waits a second after giving up on a command, once per command letter, then drops
what arrived (`SerialTransport.drain`); (2) treats a lone `#` as the answer to a query (`z`, `e`,
`L`...), or data as the answer to a command that only acknowledges (`P`, `b`, `T`...), as the late
reply of an earlier command, reads once more and uses that, counting it in `resyncs` and warning;
(3) does not let a failure to zero the axes while closing replace the original error: it warns
loudly instead. `okapi calibrate --trace` and `goto --align --trace` print every byte.
