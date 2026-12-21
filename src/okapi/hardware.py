"""Wire the real drivers (SynScan serial, gphoto2, ASTAP, NMEA GPS) into one rig."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import astropy.units as u
import serial  # type: ignore[import-untyped]
from astropy.coordinates import SkyCoord

from okapi.camera.base import ExposureSettings
from okapi.camera.gphoto import GPhotoCamera
from okapi.clock import SystemClock
from okapi.mount.base import MountError
from okapi.mount.synscan import SynScanMount
from okapi.mount.transport import SerialTransport, TracingTransport, Transport
from okapi.sensors.nmea import NmeaGps
from okapi.solve.astap import TELESCOPE_FOCAL_LENGTH_MM, AstapSolver, Optics

# The mount is not tracking while the alignment frames are taken, so stars trail about 15 arcsec per
# second of exposure at 2400 mm (about 20 binned pixels): the solver needs them nearly round, hence
# short and sensitive. Dim stars are lost, which is why the alignment stars are bright ones.
ALIGN_EXPOSURE_S = 0.5
ALIGN_ISO = 6400


class TargetRecorder:
    """Proxy for a mount that tells the plate solver where the telescope should be pointing (the
    unaligned handset's own RA/Dec is meaningless). Until calibration finishes that is the last
    RA/Dec it was sent to; afterwards set ``follow`` to the aligned mount's ``get_radec``, because
    slews through the pointing model arrive as Az/Alt and are never seen here. Everything else
    passes straight through."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.last_target: SkyCoord | None = None
        self.follow: Callable[[], SkyCoord] | None = None

    def hint(self) -> SkyCoord | None:
        if self.follow is not None:
            try:
                return self.follow()
            except MountError:
                pass  # fall back to the last commanded position
        return self.last_target

    def slew_radec(self, target: SkyCoord) -> None:
        self.last_target = target
        self._inner.slew_radec(target)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


@dataclass
class HardwareRig:
    clock: SystemClock
    mount: Any  # TargetRecorder around SynScanMount; satisfies MountProtocol
    driver: SynScanMount
    camera: GPhotoCamera
    solver: AstapSolver
    gps: NmeaGps
    settings: ExposureSettings
    _gps_serial: Any

    def close(self) -> None:
        self.driver.close()
        self._gps_serial.close()


def make_hardware_rig(
    *,
    mount_port: str,
    gps_port: str,
    exposure: u.Quantity = ALIGN_EXPOSURE_S * u.s,
    iso: int = ALIGN_ISO,
    astap_path: str = "astap_cli",
    gps_baud: int = 9600,
    trace: Callable[[str], None] | None = None,
    focal_length: u.Quantity = TELESCOPE_FOCAL_LENGTH_MM * u.mm,
) -> HardwareRig:
    """``trace``, when given, is called with every command and reply on the hand control."""
    clock = SystemClock()
    port: Transport = SerialTransport(mount_port)
    driver = SynScanMount(TracingTransport(port, trace) if trace else port, clock)
    mount = TargetRecorder(driver)
    gps_serial = serial.serial_for_url(gps_port, baudrate=gps_baud, timeout=2.0)

    def next_line() -> str:
        return gps_serial.readline().decode("ascii", errors="ignore")

    return HardwareRig(
        clock=clock,
        mount=mount,
        driver=driver,
        camera=GPhotoCamera(clock),
        solver=AstapSolver(
            hint=mount.hint, astap_path=astap_path, optics=Optics(focal_length=focal_length)
        ),
        gps=NmeaGps(next_line),
        settings=ExposureSettings(exposure, iso),
        _gps_serial=gps_serial,
    )
