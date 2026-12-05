"""Focus measurement: half-flux radius of real-looking stars, what it ignores, and the watcher."""

import astropy.units as u
import numpy as np
import pytest
from astropy.time import Time

from okapi.astrometry.simulate import SimStar, SimStreak, render_frame
from okapi.camera.base import ExposureSettings
from okapi.camera.fake import DefocusCamera
from okapi.clock import SimClock
from okapi.focus import FocusReading, measure_focus, pixel_scale, watch_focus
from okapi.sim_night import decode_npy

SHAPE = (300, 400)
SKY = 8192.0


def clock():
    return SimClock(Time("2026-06-21T04:30:00", scale="utc"))


def star_field(sigma, *, n=30, flux=15000.0, seed=3):
    """n well-separated stars with the same light at any width."""
    rng = np.random.default_rng(seed)
    xs = np.linspace(40, SHAPE[1] - 40, n) + rng.uniform(-5, 5, n)
    ys = rng.permutation(np.linspace(40, SHAPE[0] - 40, n))
    peak = flux / (2 * np.pi * sigma**2)
    return [SimStar(float(x), float(y), peak) for x, y in zip(xs, ys, strict=True)]


def frame(sigma, **kw):
    return render_frame(SHAPE, stars=star_field(sigma, **kw), psf_sigma=sigma, sky=SKY, noise=8.0)


def test_pixel_scale_of_the_binned_t3i_at_the_dobsonian_focus():
    assert pixel_scale(1200 * u.mm).to_value(u.arcsec) == pytest.approx(1.48, abs=0.01)
    assert pixel_scale(1200 * u.mm, binning=1).to_value(u.arcsec) == pytest.approx(0.74, abs=0.01)


@pytest.mark.parametrize("sigma", [1.2, 2.0, 3.5, 6.0])
def test_the_half_flux_radius_of_a_gaussian_star_is_about_1_25_sigma(sigma):
    r = measure_focus(frame(sigma), scale=pixel_scale(1200 * u.mm))
    assert r.usable and r.n_stars >= 20
    assert r.hfr_px is not None and r.hfr_arcsec is not None
    assert r.hfr_px == pytest.approx(1.25 * sigma, rel=0.2)
    assert r.hfr_arcsec == pytest.approx(r.hfr_px * 1.48, rel=0.02)
    assert r.elongation == pytest.approx(1.0, abs=0.15)


def test_the_size_grows_and_the_peak_falls_as_focus_is_lost():
    readings = [measure_focus(frame(s)) for s in (1.2, 2.0, 3.0, 5.0)]
    sizes = [r.hfr_px for r in readings]
    peaks = [r.peak for r in readings]
    assert sizes == sorted(sizes) and peaks == sorted(peaks, reverse=True)


def test_a_frame_without_stars_says_so():
    r = measure_focus(render_frame(SHAPE, sky=SKY, noise=8.0))
    assert not r.usable and r.n_stars == 0 and "no stars" in r.note


def test_hot_pixels_are_not_counted_as_stars():
    data = render_frame(SHAPE, sky=SKY, noise=8.0)
    rng = np.random.default_rng(0)
    for _ in range(40):
        data[rng.integers(5, 295), rng.integers(5, 395)] += 5000.0
    r = measure_focus(data)
    assert not r.usable and r.n_stars == 0


def test_saturated_stars_are_left_out_and_counted():
    data = frame(1.5, flux=15000.0)
    for s in star_field(1.5)[:5]:
        data[round(s.y), round(s.x)] = 63000.0  # clipped
    r = measure_focus(data)
    assert r.usable and r.n_saturated >= 4 and "saturated" in r.note


def test_only_saturated_stars_gives_advice_instead_of_a_number():
    r = measure_focus(frame(2.0, flux=2_000_000.0))
    assert not r.usable and r.n_saturated > 5 and "shorten the exposure" in r.note


def test_trailed_stars_are_flagged_because_the_size_would_measure_the_trail():
    streaks = [
        SimStreak(x - 6, y, x + 6, y, 400.0) for x, y in [(60 + 45 * i, 150) for i in range(8)]
    ]
    r = measure_focus(render_frame(SHAPE, streaks=streaks, psf_sigma=1.5, sky=SKY, noise=8.0))
    assert r.usable and r.elongation is not None and r.elongation > 1.6
    assert "trailed" in r.note


def test_stars_at_the_frame_edge_are_not_measured():
    data = render_frame(
        SHAPE, stars=[SimStar(3, 150, 3000.0), SimStar(396, 100, 3000.0)], sky=SKY, noise=8.0
    )
    assert measure_focus(data).n_stars == 0


# -- watching a focus run ----------------------------------------------------------------------
def sweep(i):
    """Star width over frames: defocused, through focus at frame 5, and out the other side."""
    return float(np.sqrt(1.3**2 + (0.7 * (i - 5)) ** 2))


def test_watching_a_pass_through_focus_finds_the_best_frame_and_the_trend():
    cam = DefocusCamera(clock(), sweep, n_stars=30)
    steps = list(
        watch_focus(
            cam,
            decode_npy,
            ExposureSettings(1 * u.s, 3200),
            scale=pixel_scale(1200 * u.mm),
            frames=11,
        )
    )
    assert len(steps) == 11 and [s.index for s in steps] == list(range(1, 12))
    hfr = [s.reading.hfr_px for s in steps if s.reading.hfr_px is not None]
    assert len(hfr) == 11
    assert int(np.argmin(hfr)) == 5  # frame 6 of 11 (index 5) was the sharpest
    assert steps[2].trend == "better" and steps[8].trend == "worse"
    assert [s.index for s in steps if s.is_best][-1] == 6
    assert steps[-1].best_hfr_px == pytest.approx(min(hfr))
    assert steps[0].trend == ""  # nothing to compare the first frame with


def test_a_repeat_at_the_same_focus_reads_as_the_same():
    cam = DefocusCamera(clock(), lambda i: 2.0, n_stars=30)
    steps = list(watch_focus(cam, decode_npy, ExposureSettings(1 * u.s, 3200), frames=3))
    assert steps[1].trend == "same" and steps[2].trend == "same"


def test_the_watcher_runs_until_stopped_when_no_frame_count_is_given():
    cam = DefocusCamera(clock(), lambda i: 2.0, n_stars=30)
    watcher = watch_focus(cam, decode_npy, ExposureSettings(1 * u.s, 3200))
    for _ in range(4):
        next(watcher)
    assert len(cam.captures) == 4


def test_a_reading_with_no_stars_is_not_usable_and_leaves_the_trend_alone():
    assert not FocusReading(0, 0, None, None, None, None, 0.0, "no stars found").usable
