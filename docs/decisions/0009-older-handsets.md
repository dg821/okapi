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

### Refinement: still is not the same as arrived (found on the third real goto)

A goto from az 90 to az 0 ended at az 357.003: the tube ran 3 deg past the target (the goto
towards increasing azimuth, 0 to 90, landed within 31 arcsec). Minutes later `mount-info` still
read 357.0031, so the handset was not pausing before a final approach: it stopped there, and why
is open (a seam at 0/360, a decreasing-azimuth effect, or a limit; step A2b of the README's bring-up
checklist has the moves that tell them apart). The guess that it would come back was wrong.

What the change does regardless: being still ends a goto only when the tube is also within
`NEAR_TARGET` (0.05 deg) of the target. A tube that is still elsewhere gets `STALL_TIME_S` (20 s)
to move again and is then given up on with a warning that says how far short it stopped, so a
stall is reported as a stall and not as an arrival. The simulated handset can overshoot, pause
and return (`overshoot`, `return_pause_s`) to test that waiting; the real one has not been seen
doing it.
