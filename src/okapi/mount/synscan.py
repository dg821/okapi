"""SynScan hand-control driver (Orion SynScan AZ and other Sky-Watcher SynScan handsets).

Design (docs/design/synscan-protocol-notes.md, ADR 0004):

* **Az/Alt only.** The handset's RA/Dec is meaningless until it has been aligned, and it cannot be
  aligned over serial. RA/Dec is computed here, from Az/Alt, the site and the clock.
* **The Pi drives tracking.** Handset tracking is switched off; the Pi sends variable-rate slews
  on both axes, re-aimed every ``track_period`` from the measured position (closed loop), aimed
  through the pointing model. If the measured position strays from the aim by more than
  ``MAX_TRACK_ERROR`` the motors are stopped and ``MountError`` is raised: a backwards axis sign
  or a stuck motor cannot run away.
* **Nothing is sent blindly.** Every command waits for its reply (up to 5.5 s, the document's
  worst case). Read-only queries are retried; commands that move or configure the mount are not.

Known risk: the handset has no dead-man timer, so axis rates keep running if the Pi dies
mid-track. Use the mount as a context manager, or call ``close()``, so the rates are zeroed.
"""

import contextlib
import re
import threading
from dataclasses import dataclass

import astropy.units as u
from astropy.coordinates import EarthLocation, SkyCoord
from astropy.time import Time

from okapi.clock import Clock
from okapi.coords import (
    AltAzPosition,
    altaz_to_radec,
    radec_to_altaz,
    wrap180,
)
from okapi.mount.base import MAX_ALTITUDE, MIN_ALTITUDE, MountError, MountLimitError
from okapi.mount.cable import plan_azimuth_hops, unwrap_step
from okapi.mount.radec import slew_radec_via_altaz
from okapi.mount.synscan_protocol import (
    ALT_AXIS,
    AZ_AXIS,
    ProtocolError,
    Version,
    decode_location,
    decode_time,
    encode_location,
    encode_position_command,
    encode_rate_slew,
    encode_time,
    parse_position,
    parse_version,
    signed,
)
from okapi.mount.transport import Transport, TransportTimeoutError
from okapi.pointing import PointingModel

RESYNC_TIMEOUT_S = 1.5  # how long to wait for the real reply behind a stale one
# Commands whose reply is data, never a bare "#"; and commands whose reply is "#" (or ESC, "#").
# A bare "#" for the first kind, or data for the second, is the late reply of an earlier command.
_DATA_COMMANDS = frozenset(b"zeVmJLwht")
_ACK_COMMANDS = frozenset(b"PbBTWHMRrSs")
_DATA_REPLY = re.compile(rb"^(?:[0-9A-F]{8},[0-9A-F]{8}|[0-9A-F]{6},[0-9A-F]{6}|[01])#$")
REPLY_TIMEOUT_S = 5.5  # the document: be prepared to wait up to 5 s
MAX_TRACK_ERROR = 0.25 * u.deg  # farther than this from the aim and tracking is declared lost
MAX_TRACK_RATE = 1.0 * u.deg / u.s
MIN_RATE_FIRMWARE = {3: Version(3, 3, 0), 4: Version(4, 1, 1)}  # variable-rate slew
RECOMMENDED_FIRMWARE = {3: Version(3, 38, 0), 4: Version(4, 38, 6)}  # protocol v3.3 baseline
SETTLE_POLL_S = 0.25
# Some handsets keep answering "goto in progress" (L=1) after the tube has stopped. A goto is
# then judged finished when the tube has not moved for STILL_TIME_S and is at its target. A tube
# that is still but not at its target may be pausing (the real handset overshoots, then comes
# back), so it gets STALL_TIME_S to move again before the goto is given up on.
# The older handset (firmware 2.x) loses about half a second of motion every time it is sent a
# rate, even the same one: measured 58-68 % of the commanded speed with a re-send every 1.4 s,
# 100 % when sent once. So it is re-aimed rarely, and the rate is raised to make up the loss.
LEGACY_RESEND_S = 5.0
LEGACY_RESTART_LOSS_S = 0.5
TRACK_GAIN = 0.6  # the share of the position error taken out per step (1 would close it at once)
STILL_ANGLE = 0.003 * u.deg
STILL_TIME_S = 3.0
NEAR_TARGET = 0.05 * u.deg
STALL_TIME_S = 20.0
# The real 2.x handset lands within a few arcseconds when an axis moves in the positive direction
# (clockwise, up) but stops about 3 deg past the target when it moves the other way, and stays
# there. So every goto is finished with a positive move: see ``_start_final_approach``.
MAX_APPROACH = 10.0 * u.deg  # a miss bigger than this is a stall, not an overshoot to correct
OVERSHOOT_GUARD = 3.5 * u.deg  # downward targets this close to the altitude limit are refused


_NO_RATE_SLEWS = (
    "the handset did not answer the variable-rate slew command (P): goto works, but okapi "
    "cannot drive tracking with this handset"
)


class NoReplyError(MountError):
    """The handset did not answer a command at all (as opposed to answering something wrong)."""


@dataclass(frozen=True)
class HandsetInfo:
    version: Version
    model: int
    aligned: bool

    @property
    def model_name(self) -> str:
        if self.version.is_legacy:
            return "older handset: its model codes are not the v3.3 table"
        if 128 <= self.model <= 143:
            return "AZ GOTO series"
        if 144 <= self.model <= 159:
            return "DOB GOTO series"
        return f"model {self.model} (not an alt-az series: is this the right handset?)"


@dataclass(frozen=True)
class HandsetReport:
    """Everything we can read from the handset without changing anything."""

    info: HandsetInfo
    altaz: AltAzPosition
    tracking_mode: int | None  # None: the handset did not answer
    location: tuple[float, float] | None  # (lat, lon) degrees; None: no answer
    time_utc: Time | None  # None if the handset clock was never set (or it did not answer, see
    # ``unanswered``); else per our reading of the document's offset/DST convention
    handset_radec: tuple[float, float] | None = None  # (ra, dec) deg by the handset's own site
    unanswered: tuple[str, ...] = ()  # queries this handset ignored: "tracking mode", ...


class SynScanMount:
    def __init__(
        self,
        transport: Transport,
        clock: Clock,
        *,
        assumed_slew_rate: u.Quantity = 2 * u.deg / u.s,
        track_period: u.Quantity = 1 * u.s,
        background_tracking: bool = False,
        az_rate_sign: int = 1,
        alt_rate_sign: int = 1,
        cable_limit: u.Quantity | None = 180 * u.deg,
    ) -> None:
        """``background_tracking`` starts a thread that re-aims every ``track_period``; leave it
        off in simulation and call ``track_step`` yourself. ``az_rate_sign`` / ``alt_rate_sign``
        flip an axis whose positive rate turns out to move the wrong way (see the hardware test).
        ``cable_limit`` is how far either way the azimuth may wind from where the telescope was
        powered up (None: no limit); a goto that would cross it is made in hops the long way."""
        self._t = transport
        self._clock = clock
        self._rate = assumed_slew_rate
        self._period = track_period
        self._never_answered: set[bytes] = set()
        self._cable_limit = None if cable_limit is None else float(cable_limit.to_value(u.deg))
        self._az_unwrapped: float | None = None  # azimuth wound from the power-up position, deg
        self._waypoints: list[AltAzPosition] = []  # hops still to go on a long way round
        self._hop_intermediate = False  # the goto running now is a hop, not the last move
        self.resyncs = 0  # replies that arrived one command late and were discarded
        self._last_step: float | None = None
        self.last_rates: tuple[float, float] | None = None  # arcsec/s az, alt: the last step
        self._background = background_tracking
        self._signs = {AZ_AXIS: az_rate_sign, ALT_AXIS: alt_rate_sign}
        self._lock = threading.RLock()
        self._site: EarthLocation | None = None
        self._model = PointingModel.identity()
        self._tracking = False
        self._resume = False  # a goto is running; start tracking when it ends
        # Does the handset answer variable-rate slews (``P``)? None until we have tried. Some
        # older handsets do not, and then goto still works but the Pi cannot drive tracking.
        self._rate_slews: bool | None = None
        # Does ``L`` ever say a goto has ended? Once it has kept saying "busy" over a tube that
        # was still, we stop asking it and go by the position alone.
        self._l_unreliable = False
        self._goto_target: AltAzPosition | None = None
        self._pending_final: AltAzPosition | None = None  # finish with a positive move to this
        self._still_pos: AltAzPosition | None = None
        self._still_since = 0.0
        self._target: SkyCoord | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self.tracking_error: MountError | None = None  # set if the background thread gave up
        self.warnings: list[str] = []
        self.info = self._handshake()

    # -- low level ---------------------------------------------------------------------------
    def _exchange(self, cmd: bytes, *, length: int | None = None, retries: int = 0) -> bytes:
        with self._lock:
            for _ in range(retries + 1):
                self._t.write(cmd)
                try:
                    reply = self._t.read_reply(REPLY_TIMEOUT_S, length)
                except TransportTimeoutError:
                    continue
                return self._resync(cmd, reply, length)
            self._drain(cmd)
        raise NoReplyError(f"hand control did not answer {cmd[:1]!r}")

    def _drain(self, cmd: bytes) -> None:
        """After giving up on a command, let a reply that is merely late arrive and discard it, so
        it is not read as the answer to the next command. Done once per command letter: a handset
        that never answers it (the older ones, for w, h and t) would otherwise cost a wait each."""
        if cmd[:1] in self._never_answered:
            return
        self._never_answered.add(cmd[:1])
        drain = getattr(self._t, "drain", None)
        if drain is not None:
            drain()

    def _resync(self, cmd: bytes, reply: bytes, length: int | None) -> bytes:
        """A reply that does not fit its command is the late reply of an earlier one, and the
        real reply is behind it: one lone "#" for a query, or data for a command that only
        acknowledges. Read once more and use that."""
        letter = cmd[0] if cmd else 0
        stale = (letter in _DATA_COMMANDS and reply == b"#" and length is None) or (
            letter in _ACK_COMMANDS and _DATA_REPLY.match(reply) is not None
        )
        if not stale:
            return reply
        try:
            real = self._t.read_reply(RESYNC_TIMEOUT_S, length)
        except TransportTimeoutError:
            return reply  # nothing behind it: let the caller report what it got
        self.resyncs += 1
        self._warn_once(
            "the handset's replies had slipped out of step by one (a late reply was read as the "
            "answer to the next command); the driver discarded it and carried on"
        )
        return real

    def _optional(self, cmd: bytes, *, length: int | None = None) -> bytes | None:
        """Ask once; ``None`` if this handset does not answer at all. For queries that only older
        or simpler handsets leave out and that okapi can do without."""
        try:
            return self._exchange(cmd, length=length)
        except NoReplyError:
            return None

    def _warn_once(self, text: str) -> None:
        if text not in self.warnings:
            self.warnings.append(text)

    def _ack(self, cmd: bytes) -> None:
        reply = self._exchange(cmd)
        if reply != b"#":
            raise ProtocolError(f"expected '#' after {cmd[:1]!r}, got {reply!r}")

    def _handshake(self) -> HandsetInfo:
        echo = self._exchange(b"Kx", length=2, retries=2)
        if echo != b"x#":
            raise ProtocolError(f"echo test failed: {echo!r}")
        version = parse_version(self._exchange(b"V", retries=2))
        model = self._exchange(b"m", length=2, retries=2)[0]
        aligned = self._exchange(b"J", length=2, retries=2)[0] == 1
        info = HandsetInfo(version, model, aligned)
        baseline = RECOMMENDED_FIRMWARE.get(version.major)
        if baseline is not None and version < baseline:
            self.warnings.append(
                f"firmware {version} is older than {baseline}, which protocol v3.3 describes; "
                "some commands may differ"
            )
        if version.is_legacy:
            self.warnings.append(
                f"older handset firmware ({version}): it answers the version query in the old "
                "two-byte form and may ignore location, time and tracking-mode commands; "
                "goto and variable-rate slews are untested on it"
            )
        elif not 128 <= model <= 159:
            self.warnings.append(info.model_name)
        return info

    def _require_site(self) -> EarthLocation:
        if self._site is None:
            raise MountError("site not set; call set_site first")
        return self._site

    def read_report(self) -> HandsetReport:
        """Read-only snapshot for bring-up (``okapi mount-info``): sends no motion or settings.
        A query this handset does not answer is reported as missing, not as a failure."""
        unanswered: list[str] = []
        mode_reply = self._optional(b"t", length=2)
        if mode_reply is None:
            unanswered.append("tracking mode")
        location_reply = self._optional(b"w", length=9)
        location = None
        if location_reply is None:
            unanswered.append("location")
        else:
            location = decode_location(location_reply)
        time_utc = None  # never set is a finding to report, not a failure
        time_reply = self._optional(b"h", length=9)
        if time_reply is None:
            unanswered.append("time")
        else:
            with contextlib.suppress(ProtocolError):
                time_utc = decode_time(time_reply).to_utc()
        return HandsetReport(
            self.info,
            self.get_altaz(),
            mode_reply[0] if mode_reply else None,
            location,
            time_utc,
            self._handset_radec(unanswered),
            tuple(unanswered),
        )

    def _handset_radec(self, unanswered: list[str]) -> tuple[float, float] | None:
        """The handset's own RA/Dec: for diagnosis only (it is wrong until aligned, and also by
        any difference between its stored site and the real one). okapi never uses it."""
        reply = self._optional(b"e")
        if reply is None:
            unanswered.append("RA/Dec")
            return None
        try:
            ra, dec = parse_position(reply)
        except ProtocolError:
            unanswered.append("RA/Dec")
            return None
        return ra, signed(dec)

    # -- setup -------------------------------------------------------------------------------
    def set_pointing_model(self, model: PointingModel) -> None:
        with self._lock:
            self._model = model
            if self._tracking and self._target is not None and not self._slew_in_progress():
                self._lock_target()  # re-aim the running track through the new model

    def _send_setting(self, cmd: bytes, what: str, unchanged: str) -> bool:
        """Send a site or time command. True if the handset answered ``#``. False, with a
        warning, if it was silent or answered something else: okapi keeps its own copy of the
        site and clock and does not need the handset's, so that is not worth stopping for."""
        try:
            self._ack(cmd)
        except NoReplyError:
            self._warn_once(
                f"the handset did not answer the {what} command; its {unchanged} is unchanged"
            )
            return False
        except ProtocolError as e:
            self._warn_once(
                f"the handset answered the {what} command with something other than '#' ({e}); "
                f"it may or may not have stored the {unchanged}: compare it with the GPS using "
                "`okapi mount-info --gps-port ...`"
            )
            return False
        return True

    def set_site(self, site: EarthLocation) -> None:
        """Tell the handset where it is, and read it back when it can. A handset that does not
        take ``W`` cleanly, or answer ``w``, is left as it is, with a warning: okapi works in
        Az/Alt and keeps the site itself, so the handset's copy matters only to someone using
        its keypad."""
        lat, lon = float(site.lat.to_value(u.deg)), float(site.lon.to_value(u.deg))
        if self._send_setting(encode_location(lat, lon), "location", "site"):
            back = self._optional(b"w", length=9)
            if back is None:
                self._warn_once("the handset does not answer location queries; site not verified")
            else:
                got_lat, got_lon = decode_location(back)
                if (
                    abs(got_lat - lat) > 2 / 3600
                    or abs(wrap180((got_lon - lon) * u.deg).value) > 2 / 3600
                ):
                    raise MountError(
                        f"location read-back mismatch: sent {lat:.5f},{lon:.5f}, "
                        f"got {got_lat:.5f},{got_lon:.5f}"
                    )
        self._site = site

    def set_time(self, t: Time) -> None:
        """As ``set_site``: a handset that does not take ``H`` cleanly keeps its own clock."""
        if not self._send_setting(encode_time(t), "time", "clock"):
            return
        back = self._optional(b"h", length=9)
        if back is None:
            self._warn_once("the handset does not answer time queries; clock not verified")
            return
        back_utc = decode_time(back).to_utc()
        if abs(float((back_utc - t).to_value(u.s))) > 3.0:
            raise MountError(f"time read-back mismatch: sent {t.utc.isot}, got {back_utc.isot}")

    # -- position ----------------------------------------------------------------------------
    def get_altaz(self) -> AltAzPosition:
        az, alt = parse_position(self._exchange(b"z", retries=2))
        self._note_azimuth(az)
        return AltAzPosition(az * u.deg, signed(alt) * u.deg)

    @property
    def az_unwrapped(self) -> float | None:
        """Degrees the azimuth has turned from the power-up position (cables at rest there),
        positive clockwise, as last seen; None before the first reading."""
        return self._az_unwrapped

    def _note_azimuth(self, reading: float) -> None:
        if self._az_unwrapped is None:
            self._az_unwrapped = unwrap_step(0.0, reading)  # the cables start at rest
        else:
            self._az_unwrapped = unwrap_step(self._az_unwrapped, reading)
        if self._cable_limit is not None and abs(self._az_unwrapped) > self._cable_limit + 5.0:
            self._warn_once(
                f"the azimuth has wound {self._az_unwrapped:+.0f} degrees from where the telescope "
                f"was powered up (limit {self._cable_limit:.0f}): check the cables and unwind"
            )

    def get_radec(self) -> SkyCoord:
        """Computed from Az/Alt, assuming the handset's frame is the true horizon frame."""
        return altaz_to_radec(self.get_altaz(), self._require_site(), self._clock.now())

    # -- motion ------------------------------------------------------------------------------
    @staticmethod
    def _check_limits(pos: AltAzPosition) -> None:
        if not MIN_ALTITUDE <= pos.alt <= MAX_ALTITUDE:
            raise MountLimitError(
                f"altitude {pos.alt:.1f} outside [{MIN_ALTITUDE}, {MAX_ALTITUDE}]"
            )

    def _moves_backwards(self, start: AltAzPosition, target: AltAzPosition) -> bool:
        """Does this goto turn an axis the negative way (counterclockwise, down) noticeably?"""
        return bool(
            wrap180(target.az - start.az) < -NEAR_TARGET or target.alt - start.alt < -NEAR_TARGET
        )

    def slew_altaz(self, target: AltAzPosition) -> None:
        """Start a goto and return. On an older handset a goto that turns an axis the negative way
        ends about 3 deg past the target, so it is followed by a short positive one that
        ``is_slewing`` starts by itself: callers just wait for ``is_slewing`` to go False. A move
        whose shortest way would wind the azimuth cables past the limit is made in hops the other
        way round, each started by ``is_slewing`` when the one before has finished."""
        self._check_limits(target)
        with self._lock:
            self._stop_rates()
            stops = self._plan_stops(target)
            self._waypoints = stops[1:]
            self._start_goto(stops[0], final=not self._waypoints)

    def _plan_stops(self, target: AltAzPosition) -> list[AltAzPosition]:
        """The gotos that reach ``target``: just it, or hops round the long way (same altitude)."""
        if self._cable_limit is None:
            return [target]
        if self._az_unwrapped is None:
            self.get_altaz()
        assert self._az_unwrapped is not None
        unwrapped = plan_azimuth_hops(
            self._az_unwrapped, float(target.az.to_value(u.deg)), limit=self._cable_limit
        )
        if len(unwrapped) == 1:
            return [target]
        return [AltAzPosition((az % 360.0) * u.deg, target.alt) for az in unwrapped[:-1]] + [target]

    def _start_goto(self, target: AltAzPosition, *, final: bool) -> None:
        """Send one goto. ``final`` is False for a hop: no finishing move after it."""
        backwards = False
        if self.info.version.is_legacy:
            start = self.get_altaz()
            backwards = self._moves_backwards(start, target)
            if (
                final
                and backwards
                and target.alt < start.alt
                and target.alt < MIN_ALTITUDE + OVERSHOOT_GUARD
            ):
                raise MountLimitError(
                    f"altitude {target.alt:.1f} is too close to the {MIN_ALTITUDE} limit to "
                    "move down to: this handset overshoots about 3 deg when moving down. "
                    "Go to a lower altitude from below, or pick a higher target"
                )
        self._ack(
            encode_position_command("b", target.az.to_value(u.deg), target.alt.to_value(u.deg))
        )
        self._goto_target = target
        self._hop_intermediate = not final
        self._pending_final = target if (backwards and final) else None
        self._still_pos = None
        self._resume = self._tracking

    def _start_next_hop(self) -> bool:
        """When a hop has finished, start the next one. False if there is none."""
        if not self._waypoints:
            self._hop_intermediate = False
            return False
        hop = self._waypoints.pop(0)
        self._start_goto(hop, final=not self._waypoints)
        return True

    def slew_radec(self, target: SkyCoord) -> None:
        slew_radec_via_altaz(self, target, self._require_site(), self._clock, self._rate)

    def nudge(self, d_az: u.Quantity, d_alt: u.Quantity) -> None:
        cur = self.get_altaz()
        self.slew_altaz(AltAzPosition(cur.az + d_az, cur.alt + d_alt))

    def _goto_flag(self) -> bool:
        reply = self._exchange(b"L", retries=2)
        if reply not in (b"0#", b"1#"):
            raise ProtocolError(f"bad goto-in-progress reply {reply!r}")
        return reply == b"1#"

    def _still_seconds(self) -> tuple[AltAzPosition, float]:
        """The position, and how long the tube has not moved (0 if it moved since the last look;
        every goto starts the count again)."""
        pos = self.get_altaz()
        now = self._clock.monotonic()
        if self._still_pos is None or pos.separation(self._still_pos) > STILL_ANGLE:
            self._still_pos, self._still_since = pos, now
            return pos, 0.0
        return pos, now - self._still_since

    def _goto_over(self) -> bool:
        """Judge from the position alone: still for ``STILL_TIME_S`` at the target, or still for
        ``STALL_TIME_S`` anywhere (it has stalled, and the caller will see how far it is)."""
        pos, still = self._still_seconds()
        if still < STILL_TIME_S:
            return False
        if self._pending_final is not None or self._hop_intermediate:
            return True  # ends short of its target (backwards goto) or is only a hop on the way
        target = self._goto_target
        if target is None or pos.separation(target) <= NEAR_TARGET:
            return True
        if still < STALL_TIME_S:
            return False  # not there yet: it may be pausing before a final approach
        self._warn_once(
            f"the tube stopped {pos.separation(target).to_value(u.deg):.1f} deg from its goto "
            f"target and did not move for {STALL_TIME_S:.0f} s: gave up waiting for it"
        )
        return True

    def _slew_in_progress(self) -> bool:
        """Is a goto running, including the positive finishing move after a backwards one?"""
        if self._goto_running():
            return True
        if self._start_next_hop():
            return True
        return self._start_final_approach()

    def _start_final_approach(self) -> bool:
        """After a goto that turned an axis the negative way, the tube is about 3 deg past the
        target. Go there again, aiming only where an axis must move forward: a small backwards
        correction would overshoot by the same 3 deg again."""
        goal, self._pending_final = self._pending_final, None
        if goal is None:
            return False
        here = self.get_altaz()
        if not NEAR_TARGET < here.separation(goal) < MAX_APPROACH:
            return False  # already there, or too far off to be this overshoot
        az = goal.az if wrap180(goal.az - here.az) > 0 * u.deg else here.az
        alt = goal.alt if goal.alt > here.alt else here.alt
        self._ack(encode_position_command("b", az.to_value(u.deg), alt.to_value(u.deg)))
        self._goto_target = goal
        self._still_pos = None
        return True

    def _goto_running(self) -> bool:
        """Is a goto running? The handset's ``L`` says so, unless it has shown that it keeps
        saying "yes" after the tube has stopped (seen on the real 2.x handset); from then on the
        answer comes from the position (``_goto_over``)."""
        if not self._l_unreliable:
            if not self._goto_flag():
                self._still_pos = None
                return False
            if not self._goto_over():
                return True
            self._l_unreliable = True
            self._warn_once(
                "the handset kept answering 'goto in progress' after the tube stopped, so a goto "
                f"is judged finished when the tube has been still for {STILL_TIME_S:.0f} s "
                "at its target"
            )
            with contextlib.suppress(MountError):
                self._ack(b"M")  # in case that clears its flag; harmless on a stopped tube
            self._goto_target = None
            return False
        if self._goto_target is None:
            return False
        if self._goto_over():
            self._goto_target = None
            return False
        return True

    def is_slewing(self) -> bool:
        with self._lock:
            if self._slew_in_progress():
                return True
            if self._resume:
                self._resume = False
                self._lock_target()
            return False

    def wait_until_settled(self, timeout: u.Quantity) -> None:
        limit = self._clock.monotonic() + float(timeout.to_value(u.s))
        while self.is_slewing():
            if self._clock.monotonic() >= limit:
                raise MountError("timed out waiting for the slew to finish")
            self._clock.sleep(SETTLE_POLL_S)

    def abort(self) -> None:
        with self._lock:
            self._ack(b"M")
            self._goto_target = None
            self._pending_final = None
            self._waypoints = []
            self._hop_intermediate = False
            self._stop_rates()
            if self._tracking:
                self._lock_target()

    def sync_radec(self, target: SkyCoord) -> None:
        raise MountError(
            "sync is not used: the handset cannot be aligned over serial and the Pi's pointing "
            "model corrects pointing instead (ADR 0002)"
        )

    # -- tracking (Pi-driven) ----------------------------------------------------------------
    @property
    def is_tracking(self) -> bool:
        return self._tracking

    def _require_rate_firmware(self) -> None:
        minimum = MIN_RATE_FIRMWARE.get(self.info.version.major)
        if minimum is not None and self.info.version < minimum:
            raise MountError(
                f"firmware {self.info.version} cannot do variable-rate slews (needs {minimum}); "
                "update the hand control firmware"
            )

    def start_tracking(self) -> None:
        with self._lock:
            self._require_site()
            self._require_rate_firmware()
            if self._rate_slews is False:
                raise MountError(_NO_RATE_SLEWS)
            self._ack(b"T\x00")  # handset tracking off: we drive the axes ourselves
            self._tracking = True
            self._last_step = None
            self.tracking_error = None
            if self._slew_in_progress():
                self._resume = True
            else:
                self._lock_target()
            if self._background and (self._thread is None or not self._thread.is_alive()):
                self._stop.clear()
                self._thread = threading.Thread(target=self._track_loop, daemon=True)
                self._thread.start()

    def stop_tracking(self) -> None:
        self._stop.set()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=float(self._period.to_value(u.s)) * 3 + 1)
        with self._lock:
            self._tracking = False
            self._resume = False
            self._target = None
            self._stop_rates()

    def _lock_target(self) -> None:
        """Track whatever sky position the telescope is pointing at now."""
        reported = self.get_altaz()
        true = self._model.to_true(reported)
        self._target = altaz_to_radec(true, self._require_site(), self._clock.now())
        self.track_step()

    def track_step(self) -> None:
        """Re-aim both axes so the telescope reaches where the target will be one period from now.

        Closed loop on the measured position, so rate quantization (0.25 arcsec/s) and model
        errors do not accumulate. Called every ``track_period`` by the background thread, or by
        hand in simulation."""
        with self._lock:
            if not self._tracking or self._target is None:
                return
            seen = self._clock.monotonic()
            legacy = self.info.version.is_legacy
            half = 0.5 * float(self._period.to_value(u.s))
            if (
                legacy
                and self._last_step is not None
                and seen - self._last_step < LEGACY_RESEND_S - half
            ):
                return  # too soon: every rate sent costs this handset some motion
            site, now = self._require_site(), self._clock.now()
            measured = self.get_altaz()
            aim_now = self._model.to_reported(radec_to_altaz(self._target, site, now))
            if aim_now.separation(measured) > MAX_TRACK_ERROR:
                self._tracking = False
                self._stop_rates()
                raise MountError(
                    f"tracking lost: {measured.separation(aim_now):.2f} from where the target "
                    "should be (axis sign backwards? motor stuck?). Motors stopped."
                )
            # The rate set now lasts until the next step, which is a whole cycle away: the sleep
            # plus the time these exchanges take (about 1.5 s on the older handset). Aim for the
            # target's place then, and take only part of the gap per step so a slow cycle cannot
            # make it overshoot and swing.
            if self._last_step is not None:
                cycle = (seen - self._last_step) * u.s
            else:  # the first step: the next one is a whole re-send interval away on the old kind
                cycle = LEGACY_RESEND_S * u.s if legacy else self._period
            self._last_step = seen
            period = min(max(cycle, self._period), max(3 * self._period, 2 * LEGACY_RESEND_S * u.s))
            aim = self._model.to_reported(radec_to_altaz(self._target, site, now + period))
            sky_az = wrap180(aim.az - aim_now.az) / period  # the target's own motion
            sky_alt = (aim.alt - aim_now.alt) / period
            az_rate = sky_az + TRACK_GAIN * wrap180(aim_now.az - measured.az) / period
            alt_rate = sky_alt + TRACK_GAIN * (aim_now.alt - measured.alt) / period
            if max(abs(az_rate), abs(alt_rate)) > MAX_TRACK_RATE:
                self._tracking = False
                self._stop_rates()
                raise MountError(
                    "tracking rate too high (target near the zenith?). Motors stopped."
                )
            if legacy:
                kept = max(0.2, 1.0 - LEGACY_RESTART_LOSS_S / float(period.to_value(u.s)))
                az_rate, alt_rate = az_rate / kept, alt_rate / kept  # make up the lost motion
            self.last_rates = (
                float(az_rate.to_value(u.arcsec / u.s)),
                float(alt_rate.to_value(u.arcsec / u.s)),
            )
            self._set_rates(*self.last_rates)

    def set_axis_rates(self, az: u.Quantity, alt: u.Quantity) -> None:
        """Turn the axes at constant signed rates until changed (``stop_axes`` ends it). For
        measuring how the handset answers rate commands: not while tracking."""
        with self._lock:
            if self._tracking:
                raise MountError("stop tracking before setting the axis rates by hand")
            self._set_rates(float(az.to_value(u.arcsec / u.s)), float(alt.to_value(u.arcsec / u.s)))

    def stop_axes(self) -> None:
        with self._lock:
            self._set_rates(0.0, 0.0)

    def _set_rates(self, az_arcsec_s: float, alt_arcsec_s: float) -> None:
        stopping = az_arcsec_s == 0.0 and alt_arcsec_s == 0.0
        if self._rate_slews is False:
            if stopping:
                return  # nothing of ours is moving: this handset never took a rate command
            raise MountError(_NO_RATE_SLEWS)
        try:
            self._ack(encode_rate_slew(AZ_AXIS, self._signs[AZ_AXIS] * az_arcsec_s))
            self._ack(encode_rate_slew(ALT_AXIS, self._signs[ALT_AXIS] * alt_arcsec_s))
        except NoReplyError:
            if self._rate_slews:
                raise  # it answered before: a real failure, not a missing feature
            self._rate_slews = False
            self._warn_once(_NO_RATE_SLEWS)
            if not stopping:
                raise MountError(_NO_RATE_SLEWS) from None
        else:
            self._rate_slews = True

    def _stop_rates(self) -> None:
        self._set_rates(0.0, 0.0)

    def _track_loop(self) -> None:
        while not self._stop.is_set():
            self._clock.sleep(float(self._period.to_value(u.s)))
            if self._stop.is_set():
                return
            try:
                with self._lock:
                    if self._tracking and not self._slew_in_progress():
                        self.track_step()
            except MountError as e:
                self.tracking_error = e
                self._tracking = False
                with contextlib.suppress(MountError):  # link down: nothing more we can do
                    self._stop_rates()
                return

    # -- lifecycle ---------------------------------------------------------------------------
    def close(self) -> None:
        """Zero the axis rates (they would otherwise keep running) and close the port."""
        try:
            self.stop_tracking()
        except MountError as e:  # ProtocolError and NoReplyError are MountErrors
            # Do not let this hide what went wrong before: say it loudly and close the port.
            self._warn_once(
                f"could not zero the axis rates on closing ({e}): if the telescope is still "
                "turning, switch the hand control off"
            )
        finally:
            self._t.close()

    def __enter__(self) -> "SynScanMount":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
