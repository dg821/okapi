"""Byte transport to the hand control: a real serial port, or a simulator in tests.

Replies end with ``#``, but some replies carry binary payloads (location, time, model) in which
a byte of value 35 *is* ``#``: a latitude of 35 degrees would end the read early. So binary
replies are read by exact length, and only ASCII replies by "up to ``#``".
"""

import time
from collections.abc import Callable
from typing import Protocol

from okapi.mount.base import MountError


class TransportTimeoutError(MountError):
    """The handset did not answer in time."""


class Transport(Protocol):
    def write(self, data: bytes) -> None:
        """Send one command. Anything left unread from before is discarded first."""
        ...

    def read_reply(self, timeout: float, length: int | None = None) -> bytes:
        """The reply: exactly ``length`` bytes if given, else everything up to and including ``#``.
        Raises ``TransportTimeoutError``."""
        ...

    def close(self) -> None: ...


class SerialTransport:
    """9600 8N1, as the protocol document specifies. ``port`` may be a device path or a
    pyserial URL such as ``loop://`` (used in tests)."""

    def __init__(self, port: str, *, baudrate: int = 9600) -> None:
        import serial

        self._serial = serial.serial_for_url(
            port, baudrate=baudrate, bytesize=8, parity="N", stopbits=1, timeout=1.0
        )

    def write(self, data: bytes) -> None:
        self._serial.reset_input_buffer()
        self._serial.write(data)
        self._serial.flush()

    def read_reply(self, timeout: float, length: int | None = None) -> bytes:
        self._serial.timeout = timeout
        data = self._serial.read(length) if length else self._serial.read_until(b"#")
        if (length and len(data) < length) or (not length and not data.endswith(b"#")):
            raise TransportTimeoutError(f"no complete reply within {timeout:.1f} s (got {data!r})")
        return bytes(data)

    def drain(self, wait: float = 1.0) -> None:
        """Wait a moment for a late reply to a command we gave up on, then throw it away."""
        time.sleep(wait)
        self._serial.reset_input_buffer()

    def close(self) -> None:
        self._serial.close()


class TracingTransport:
    """Wraps a transport and reports every command and reply, with how long the reply took.
    For bring-up on a real handset: it shows what was sent, what came back, and what never did."""

    def __init__(self, inner: Transport, log: Callable[[str], None]) -> None:
        self._inner = inner
        self._log = log
        self._sent_at = time.monotonic()

    def write(self, data: bytes) -> None:
        self._sent_at = time.monotonic()
        self._log(f"  -> {data!r}")
        self._inner.write(data)

    def read_reply(self, timeout: float, length: int | None = None) -> bytes:
        try:
            reply = self._inner.read_reply(timeout, length)
        except TransportTimeoutError as e:
            self._log(f"  <- no reply after {time.monotonic() - self._sent_at:.1f} s ({e})")
            raise
        self._log(f"  <- {reply!r}  ({time.monotonic() - self._sent_at:.2f} s)")
        return reply

    def drain(self, wait: float = 1.0) -> None:
        drain = getattr(self._inner, "drain", None)
        if drain is not None:
            self._log(f"  .. waiting {wait:g} s for a late reply, then discarding it")
            drain(wait)

    def close(self) -> None:
        self._inner.close()
