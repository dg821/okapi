"""Simulated cameras for tests and dry runs."""

import io
from collections.abc import Callable

import numpy as np

from okapi.camera.base import CameraError, CapturedImage, ExposureSettings
from okapi.clock import Clock


class FakeCamera:
    def __init__(
        self,
        clock: Clock,
        *,
        image_for: Callable[[ExposureSettings], bytes] | None = None,
        fail_after: int | None = None,
    ) -> None:
        self._clock = clock
        self._image_for = image_for or (lambda s: b"FAKE-CR2")
        self._fail_after = fail_after
        self.captures: list[CapturedImage] = []

    def capture(self, settings: ExposureSettings) -> CapturedImage:
        if self._fail_after is not None and len(self.captures) >= self._fail_after:
            raise CameraError("simulated camera failure")
        start = self._clock.now()
        self._clock.sleep(settings.exposure_s)
        image = CapturedImage(self._image_for(settings), ".cr2", start, settings)
        self.captures.append(image)
        return image


class BrightnessCamera:
    """A camera looking at a uniform surface (decode with ``sim_night.decode_npy``).

    The decoded level is ``black + rate * exposure`` counts, clipped at ``full``, with a little
    noise: enough to test dark, bias and flat handling, including the search for a flat exposure.
    ``lit`` False means the lens is covered, so only the black level remains.
    """

    def __init__(
        self,
        clock: Clock,
        *,
        rate_per_s: float = 20000.0,
        black: float = 8192.0,
        full: float = 61200.0,
        shape: tuple[int, int] = (40, 60),
        lit: bool = True,
        seed: int = 0,
    ) -> None:
        self._clock = clock
        self.rate_per_s = rate_per_s
        self.black, self.full, self.shape = black, full, shape
        self.lit = lit
        self._rng = np.random.default_rng(seed)
        self.captures: list[CapturedImage] = []

    def capture(self, settings: ExposureSettings) -> CapturedImage:
        start = self._clock.now()
        self._clock.sleep(settings.exposure_s)
        level = self.black + (self.rate_per_s * settings.exposure_s if self.lit else 0.0)
        data = np.clip(self._rng.normal(level, 5.0, self.shape), 0.0, self.full)
        buf = io.BytesIO()
        np.save(buf, data.astype(np.float32))
        image = CapturedImage(buf.getvalue(), ".npy", start, settings)
        self.captures.append(image)
        return image
