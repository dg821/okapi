"""Scan mode: tile geometry, then whole scans in simulation (both tracking modes, dithering,
resuming, failures)."""

import json
import math
from itertools import pairwise

import astropy.units as u
import numpy as np
import pytest
from astropy.coordinates import SkyCoord
from astropy.time import Time
from astropy.wcs import WCS

from okapi.coords import AltAzPosition, altaz_to_radec, radec_to_altaz
from okapi.session.calibrate import calibrate
from okapi.session.scan import (
    ScanConfig,
    ScanSpec,
    SkyScanSpec,
    estimate_duration,
    field_of_view,
    format_scan,
    plan_sky_tiles,
    plan_tiles,
    run_scan,
    wcs_summary,
)
from okapi.sim_night import make_night_rig

FOV = (1.0 * u.deg, 0.7 * u.deg)


def spec(**kw) -> ScanSpec:
    base = dict(
        az_min=100 * u.deg,
        az_max=102.5 * u.deg,
        alt_min=40 * u.deg,
        alt_max=41.5 * u.deg,
        fov=FOV,
        exposure=20 * u.s,
    )
    base.update(kw)
    return ScanSpec(**base)  # type: ignore[arg-type]


# -- geometry ------------------------------------------------------------------------------
def test_field_of_view_of_the_t3i_at_the_dobsonian_focus():
    w, h = field_of_view(1200 * u.mm)
    assert w.to_value(u.deg) == pytest.approx(1.065, abs=0.002)
    assert h.to_value(u.deg) == pytest.approx(0.711, abs=0.002)


def test_a_range_smaller_than_one_field_is_one_centred_tile():
    tiles = plan_tiles(spec(az_max=100.4 * u.deg, alt_max=40.3 * u.deg))
    assert len(tiles) == 1
    assert tiles[0].az.to_value(u.deg) == pytest.approx(100.2)
    assert tiles[0].alt.to_value(u.deg) == pytest.approx(40.15)


def test_tile_counts_follow_the_field_size_and_overlap():
    # 1.4 deg of altitude with 0.7 deg tiles and no overlap: exactly two rows
    s = spec(overlap=0.0, alt_max=41.4 * u.deg)
    assert max(t.row for t in plan_tiles(s)) + 1 == 2
    # overlap adds tiles
    more = plan_tiles(spec(overlap=0.5, alt_max=41.4 * u.deg))
    assert len(more) > len(plan_tiles(s))


def _covered(tiles, s, az, alt) -> bool:
    """Is (az, alt) inside some tile? Footprints are rectangles in the local tangent plane."""
    w, h = (f.to_value(u.deg) for f in s.fov)
    for t in tiles:
        d_az = (az - t.az.to_value(u.deg) + 180) % 360 - 180
        if (
            abs(d_az) * math.cos(math.radians(alt)) <= w / 2 + 1e-9
            and abs(alt - t.alt.to_value(u.deg)) <= h / 2 + 1e-9
        ):
            return True
    return False


@pytest.mark.parametrize(
    "az_min, az_max, alt_min, alt_max",
    [
        (100, 105, 40, 42),  # ordinary
        (350, 10, 20, 22),  # crosses north
        (200, 215, 70, 76),  # high up, where azimuth degrees are narrow
        (10, 30, 12, 18),  # low
    ],
)
def test_the_tiles_cover_every_point_of_the_range(az_min, az_max, alt_min, alt_max):
    s = spec(az_min=az_min * u.deg, az_max=az_max * u.deg, alt_min=alt_min * u.deg,
             alt_max=alt_max * u.deg)  # fmt: skip
    tiles = plan_tiles(s)
    span = (az_max - az_min) % 360
    for az in np.linspace(0, span, 25):
        for alt in np.linspace(alt_min, alt_max, 15):
            assert _covered(tiles, s, (az_min + az) % 360, alt), (az_min + az, alt)


def test_neighbouring_tiles_in_a_row_overlap_by_at_least_the_requested_fraction():
    s = spec(az_max=110 * u.deg, overlap=0.2)
    tiles = [t for t in plan_tiles(s) if t.row == 0]
    w = s.fov[0].to_value(u.deg)
    for a, b in pairwise(tiles):
        d_az = abs(b.az.to_value(u.deg) - a.az.to_value(u.deg))
        # at the row's highest edge the same azimuth step is the narrowest on the sky
        top = a.alt.to_value(u.deg) + s.fov[1].to_value(u.deg) / 2
        sky_step = d_az * math.cos(math.radians(top))
        assert sky_step <= w * 0.8 + 1e-9


def test_azimuth_steps_widen_with_altitude():
    low = [t for t in plan_tiles(spec(az_max=112 * u.deg)) if t.row == 0]
    high = [
        t
        for t in plan_tiles(spec(az_max=112 * u.deg, alt_min=70 * u.deg, alt_max=71.5 * u.deg))
        if t.row == 0
    ]
    step_low = low[1].az.to_value(u.deg) - low[0].az.to_value(u.deg)
    step_high = high[1].az.to_value(u.deg) - high[0].az.to_value(u.deg)
    assert step_high > 2 * step_low


def test_scan_order_is_a_serpentine_with_no_long_slews():
    s = spec(az_max=108 * u.deg, alt_max=42 * u.deg)
    tiles = plan_tiles(s)
    assert [t.row for t in tiles] == sorted(t.row for t in tiles)  # low rows first
    for a, b in pairwise(tiles):
        sep = SkyCoord(az=a.az, alt=a.alt, frame="altaz").separation(
            SkyCoord(az=b.az, alt=b.alt, frame="altaz")
        )
        assert sep.to_value(u.deg) < 1.1 * s.fov[0].to_value(u.deg)
    first_row = [t.col for t in tiles if t.row == 0]
    second_row = [t.col for t in tiles if t.row == 1]
    assert first_row == sorted(first_row) and second_row == sorted(second_row, reverse=True)


def test_a_range_across_north_has_the_right_span():
    s = spec(az_min=350 * u.deg, az_max=10 * u.deg)
    assert s.span_az.to_value(u.deg) == pytest.approx(20)
    azs = {round(t.az.to_value(u.deg)) for t in plan_tiles(s)}
    assert any(a >= 350 for a in azs) and any(a <= 10 for a in azs)


@pytest.mark.parametrize(
    "kw, text",
    [
        (dict(mode="orbit"), "mode"),
        (dict(overlap=0.95), "overlap"),
        (dict(frames_per_tile=0), "frames_per_tile"),
        (dict(exposure=45 * u.s), "exposure"),
        (dict(iso=0), "iso"),
        (dict(alt_min=45 * u.deg), "alt_min"),
        (dict(alt_min=2 * u.deg, alt_max=3 * u.deg), "altitude range"),
        (dict(alt_max=89.5 * u.deg), "altitude range"),
        (dict(az_max=100 * u.deg), "differ"),
        (dict(dither=-1 * u.arcsec), "dither"),
        (dict(dither=600 * u.arcsec), "gaps"),
    ],
)
def test_bad_specs_are_rejected(kw, text):
    with pytest.raises(ValueError, match=text):
        spec(**kw)


def test_duration_estimate_scales_with_tiles_and_frames():
    s = spec(frames_per_tile=3)
    assert estimate_duration(s, 10) == pytest.approx(10 * (15 + 3 * (20 + 6)))


def test_wcs_summary_reports_scale_and_rotation():
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval = [10.0, 20.0]
    w.wcs.crpix = [50, 40]
    th = math.radians(30)
    s = 1.5 / 3600
    # north-up east-left, then rotated by 30 degrees
    w.wcs.cd = [[-s * math.cos(th), s * math.sin(th)], [s * math.sin(th), s * math.cos(th)]]
    out = wcs_summary(w)
    assert out["pixel_scale_arcsec"] == pytest.approx(1.5)
    assert out["position_angle_deg"] == pytest.approx(30.0)
    assert out["mirrored"] is False
    assert "CTYPE1" in out["wcs_header"]


# -- scans in simulation -------------------------------------------------------------------
def make_rig(**kw):
    rig = make_night_rig(**kw)
    cal = calibrate(
        mount=rig.mount,
        camera=rig.camera,
        solver=rig.solver,
        gps=rig.gps,
        clock=rig.clock,
        settings=rig.settings,
    )
    return rig, cal


def scan(rig, cal, s, out, **kw):
    return run_scan(
        s,
        mount=cal.mount,
        camera=rig.camera,
        solver=rig.solver,
        clock=rig.clock,
        site=cal.site,
        out_dir=out,
        **kw,
    )


def manifest(out):
    return [json.loads(line) for line in (out / "manifest.jsonl").read_text().splitlines()]


def sep_arcsec(rec, prefix_a="solved", prefix_b="nominal"):
    a = SkyCoord(rec[f"{prefix_a}_ra_deg"] * u.deg, rec[f"{prefix_a}_dec_deg"] * u.deg)
    b = SkyCoord(rec[f"{prefix_b}_ra_deg"] * u.deg, rec[f"{prefix_b}_dec_deg"] * u.deg)
    return a.separation(b).to_value(u.arcsec)


def test_sidereal_scan_covers_every_tile_and_records_what_a_stacker_needs(tmp_path):
    rig, cal = make_rig()
    s = spec(frames_per_tile=2)
    rep = scan(rig, cal, s, tmp_path)
    n = len(plan_tiles(s))
    assert rep.aborted is None and rep.frames == 2 * n and rep.solved == 2 * n
    recs = manifest(tmp_path)
    assert len(recs) == 2 * n
    assert {r["tile"] for r in recs} == set(range(n))
    for r in recs:
        assert (tmp_path / r["file"]).exists() and (tmp_path / r["file"]).with_suffix(
            ".json"
        ).exists()
        assert r["file"].startswith("lights/") and r["kind"] == "light"
        assert r["exposure_s"] == 20 and r["iso"] == 1600 and r["mode"] == "sidereal"
        assert r["tracking"] is True and r["solved"] is True
        assert r["pixel_scale_arcsec"] == pytest.approx(1.48, rel=0.02)
        assert "CRVAL1" in r["wcs_header"] and np.isfinite(r["position_angle_deg"])
        # the aimed tile centre and the solved centre agree to well under a tile
        assert sep_arcsec(r) < 120
    saved = json.loads((tmp_path / "scan_state.json").read_text())
    assert saved["spec"]["mode"] == "sidereal" and len(saved["tiles"]) == n
    assert saved["site"]["lat_deg"] == pytest.approx(40.0, abs=0.01)
    assert not rig.physical.is_tracking  # the scan ends with the mount quiet


def test_sidereal_tiles_are_fixed_in_the_sky_not_in_azimuth(tmp_path):
    rig, cal = make_rig()
    rep = scan(
        rig, cal, spec(az_max=100.4 * u.deg, alt_max=40.3 * u.deg, frames_per_tile=3), tmp_path
    )
    assert rep.aborted is None
    recs = manifest(tmp_path)
    ras = [r["nominal_ra_deg"] for r in recs]
    assert max(ras) - min(ras) < 1e-9  # one tile, one sky position
    azs = [r["mount_az_deg"] for r in recs]
    assert max(azs) - min(azs) > 0.1  # the mount followed it across the sky
    assert all(sep_arcsec(r) < 120 for r in recs)


def test_rate_scan_holds_azimuth_and_altitude_while_the_sky_moves(tmp_path):
    rig, cal = make_rig()
    s = spec(az_max=100.4 * u.deg, alt_max=40.3 * u.deg, frames_per_tile=3, mode="rate")
    rep = scan(rig, cal, s, tmp_path, config=ScanConfig(solve=True))
    assert rep.aborted is None and rep.frames == 3
    recs = manifest(tmp_path)
    assert all(r["tracking"] is False and r["mode"] == "rate" for r in recs)
    azs = [r["mount_az_deg"] for r in recs]
    alts = [r["mount_alt_deg"] for r in recs]
    assert max(azs) - min(azs) < 0.002 and max(alts) - min(alts) < 0.002
    # the patch of sky under the fixed mount drifted at about the sidereal rate (15 arcsec/s)
    drift = sep_arcsec(recs[0], "solved", "nominal")
    sky_move = SkyCoord(
        recs[0]["nominal_ra_deg"] * u.deg, recs[0]["nominal_dec_deg"] * u.deg
    ).separation(SkyCoord(recs[-1]["nominal_ra_deg"] * u.deg, recs[-1]["nominal_dec_deg"] * u.deg))
    assert sky_move.to_value(u.arcsec) > 100  # the nominal sky position moves with time
    assert drift < 400


def test_rate_mode_leaves_the_solver_off_unless_asked(tmp_path):
    rig, cal = make_rig()
    s = spec(az_max=100.4 * u.deg, alt_max=40.3 * u.deg, mode="rate")
    calls = rig.solver.calls
    rep = scan(rig, cal, s, tmp_path, config=ScanConfig(solve=False))
    assert rig.solver.calls == calls and rep.solved == 0
    assert manifest(tmp_path)[0]["solved"] is False


def test_dithering_offsets_each_extra_frame_within_the_requested_radius(tmp_path):
    rig, cal = make_rig()
    s = spec(az_max=100.4 * u.deg, alt_max=40.3 * u.deg, frames_per_tile=5, dither=25 * u.arcsec)
    rep = scan(rig, cal, s, tmp_path)
    assert rep.aborted is None
    recs = manifest(tmp_path)
    assert recs[0]["dither_arcsec"] == [0.0, 0.0]
    offs = [r["dither_arcsec"] for r in recs[1:]]
    assert all(abs(x) <= 25 and abs(y) <= 25 for x, y in offs)
    assert len({tuple(o) for o in offs}) == 4  # all different
    # The frames really are displaced from one another. Each goto lands a little late (the mount
    # arrives a couple of seconds after the lead estimate), so the commanded offsets are not
    # exact: the solved WCS in the manifest is the authoritative position of every frame.
    first = SkyCoord(recs[0]["solved_ra_deg"] * u.deg, recs[0]["solved_dec_deg"] * u.deg)
    for r in recs[1:]:
        here = SkyCoord(r["solved_ra_deg"] * u.deg, r["solved_dec_deg"] * u.deg)
        assert 3 < first.separation(here).to_value(u.arcsec) < 300
        assert r["dither_frame"] == "radec"


def test_rate_mode_dithers_in_azimuth_and_altitude(tmp_path):
    rig, cal = make_rig()
    s = spec(
        az_max=100.4 * u.deg,
        alt_max=40.3 * u.deg,
        frames_per_tile=4,
        dither=25 * u.arcsec,
        mode="rate",
    )
    rep = scan(rig, cal, s, tmp_path)
    assert rep.aborted is None
    recs = manifest(tmp_path)
    assert all(r["dither_frame"] == "altaz" for r in recs)
    for r in recs[1:]:
        d_az = (r["mount_az_deg"] - recs[0]["mount_az_deg"]) * 3600 * math.cos(math.radians(40.2))
        d_alt = (r["mount_alt_deg"] - recs[0]["mount_alt_deg"]) * 3600
        # with no tracking nothing drifts, so the move is the commanded one
        assert d_az == pytest.approx(r["dither_arcsec"][0], abs=2)
        assert d_alt == pytest.approx(r["dither_arcsec"][1], abs=2)


def test_dither_pattern_is_reproducible(tmp_path):
    runs = []
    for i in range(2):
        rig, cal = make_rig()
        s = spec(
            az_max=100.4 * u.deg, alt_max=40.3 * u.deg, frames_per_tile=3, dither=20 * u.arcsec
        )
        scan(rig, cal, s, tmp_path / str(i))
        runs.append([r["dither_arcsec"] for r in manifest(tmp_path / str(i))])
    assert runs[0] == runs[1]


def test_an_interrupted_scan_resumes_without_repeating_or_losing_frames(tmp_path):
    flag = {"fail": False}
    rig, cal = make_rig(camera_fail_on=lambda n: flag["fail"])
    s = spec(frames_per_tile=2)
    n = len(plan_tiles(s))

    def cut_after_four(message: str) -> None:
        if len(manifest(tmp_path)) == 4:
            flag["fail"] = True

    first = scan(rig, cal, s, tmp_path, on_progress=cut_after_four)
    assert first.aborted is not None and "camera" in first.aborted
    assert first.frames == 4
    t_ref = json.loads((tmp_path / "scan_state.json").read_text())["t_ref"]
    flag["fail"] = False
    second = scan(rig, cal, s, tmp_path)
    assert second.aborted is None and second.frames == 2 * n - 4
    keys = [(r["tile"], r["frame_in_tile"]) for r in manifest(tmp_path)]
    assert len(keys) == len(set(keys)) == 2 * n
    assert json.loads((tmp_path / "scan_state.json").read_text())["t_ref"] == t_ref
    again = scan(rig, cal, s, tmp_path)
    assert again.frames == 0 and again.aborted is None


def test_a_different_scan_in_the_same_folder_is_refused(tmp_path):
    rig, cal = make_rig()
    scan(rig, cal, spec(az_max=100.4 * u.deg, alt_max=40.3 * u.deg), tmp_path)
    rep = scan(rig, cal, spec(az_max=100.4 * u.deg, alt_max=40.3 * u.deg, iso=800), tmp_path)
    assert rep.aborted is not None and "different scan" in rep.aborted and rep.frames == 0


def test_a_corrupt_state_file_stops_the_scan_with_a_message(tmp_path):
    (tmp_path / "scan_state.json").write_text("{not json")
    rig, cal = make_rig()
    rep = scan(rig, cal, spec(), tmp_path)
    assert rep.aborted is not None and "unreadable" in rep.aborted and rep.frames == 0


def test_a_dead_camera_aborts_after_three_failed_frames(tmp_path):
    rig, cal = make_rig(camera_fail_on=lambda n: n > 8)
    rep = scan(rig, cal, spec(frames_per_tile=5), tmp_path)
    assert rep.aborted is not None and "camera" in rep.aborted
    assert not rig.physical.is_tracking
    assert "ABORTED" in format_scan(rep)


def test_one_failed_exposure_is_retried_and_the_scan_goes_on(tmp_path):
    seen = {"n": 0}

    def fail_once(n):
        seen["n"] += 1
        return seen["n"] == 40  # a single bad call somewhere during the scan

    rig, cal = make_rig(camera_fail_on=fail_once)
    s = spec(frames_per_tile=2)
    rep = scan(rig, cal, s, tmp_path)
    assert rep.aborted is None and rep.frames == 2 * len(plan_tiles(s))


def test_solving_is_switched_off_after_repeated_failures_but_the_scan_continues(tmp_path):
    flag = {"fail": False}
    rig, cal = make_rig(solver_fail_on=lambda n: flag["fail"])
    flag["fail"] = True
    s = spec(frames_per_tile=2)
    n = len(plan_tiles(s))
    rep = scan(rig, cal, s, tmp_path, config=ScanConfig(solve_give_up_after=3))
    assert rep.aborted is None and rep.frames == 2 * n and rep.solved == 0
    assert any("not solving" in w for w in rep.warnings)
    recs = manifest(tmp_path)
    assert all(not r["solved"] for r in recs)
    assert "solve_error" in recs[0] and "solve_error" not in recs[-1]  # gave up before the end


def test_a_tile_that_sets_before_its_turn_is_skipped_and_reported(tmp_path):
    rig, cal = make_rig()
    # 30 frames of 30 s per tile is 15 minutes a tile, and a western tile loses ~0.2 deg a minute
    s = spec(
        az_min=270 * u.deg,
        az_max=271 * u.deg,
        alt_min=12 * u.deg,
        alt_max=14 * u.deg,
        exposure=30 * u.s,
        frames_per_tile=30,
        min_altitude=10 * u.deg,
    )
    rep = scan(rig, cal, s, tmp_path)
    assert rep.aborted is None
    assert rep.skipped_tiles and all("below the limit" in why for why in rep.skipped_tiles.values())
    done = {r["tile"] for r in manifest(tmp_path)}
    assert done.isdisjoint(rep.skipped_tiles) and done
    assert "skipped tile" in format_scan(rep)
    # skipped tiles stay skipped on a resume
    again = scan(rig, cal, s, tmp_path)
    assert again.frames == 0 and set(again.skipped_tiles) == set(rep.skipped_tiles)


# -- a region given in RA/Dec ---------------------------------------------------------------
def sky_spec(**kw) -> SkyScanSpec:
    base = dict(
        ra_min=80 * u.deg,
        ra_max=82 * u.deg,
        dec_min=-2 * u.deg,
        dec_max=0 * u.deg,
        fov=FOV,
        exposure=20 * u.s,
    )
    base.update(kw)
    return SkyScanSpec(**base)  # type: ignore[arg-type]


def _sky_points(s, n, seed=1):
    rng = np.random.default_rng(seed)
    ra = s.ra_min.to_value(u.deg) + rng.uniform(0, s.span_ra.to_value(u.deg), n)
    dec = rng.uniform(s.dec_min.to_value(u.deg), s.dec_max.to_value(u.deg), n)
    return SkyCoord((ra % 360) * u.deg, dec * u.deg)


@pytest.mark.parametrize(
    "ra_min, ra_max, dec_min, dec_max",
    [
        (80, 85, -5, 3),
        (350, 10, 20, 26),
        (10, 14, 60, 64),
        (200, 203, -62, -57),
        (50, 50.4, 10, 10.3),
    ],
)
def test_sky_tiles_cover_every_point_whatever_the_camera_rotation(ra_min, ra_max, dec_min, dec_max):
    s = sky_spec(
        ra_min=ra_min * u.deg,
        ra_max=ra_max * u.deg,
        dec_min=dec_min * u.deg,
        dec_max=dec_max * u.deg,
    )
    tiles = plan_sky_tiles(s)
    centres = SkyCoord([t.ra for t in tiles], [t.dec for t in tiles])
    # The frame turns against RA/Dec as the sky turns. A point is safe when it is within the
    # circle inscribed in the frame (half the short side) of some tile: that holds at any angle.
    reach = min(f.to_value(u.deg) for f in s.fov) / 2
    pts = _sky_points(s, 600)
    nearest = np.min([c.separation(pts).deg for c in centres], axis=0)
    assert nearest.max() <= reach + 1e-6


def test_sky_tiles_stay_inside_a_margin_of_the_requested_range():
    s = sky_spec(ra_min=350 * u.deg, ra_max=10 * u.deg, dec_min=-1 * u.deg, dec_max=1 * u.deg)
    tiles = plan_sky_tiles(s)
    assert all(-1.4 < t.dec.to_value(u.deg) < 1.4 for t in tiles)
    assert all(not (20 < t.ra.to_value(u.deg) < 340) for t in tiles)  # none on the far side


def test_a_range_across_0h_has_the_right_span():
    s = sky_spec(ra_min=350 * u.deg, ra_max=10 * u.deg)
    assert s.span_ra.to_value(u.deg) == pytest.approx(20)
    assert {round(t.ra.to_value(u.deg)) % 360 for t in plan_sky_tiles(s)} & {355, 0, 5}


def test_a_sky_range_smaller_than_one_circle_is_one_centred_tile():
    tiles = plan_sky_tiles(sky_spec(ra_max=80.1 * u.deg, dec_max=-1.9 * u.deg))
    assert len(tiles) == 1
    assert tiles[0].ra.to_value(u.deg) == pytest.approx(80.05, abs=0.01)


def test_sky_rows_run_low_to_high_declination_and_are_swept_both_ways():
    tiles = plan_sky_tiles(sky_spec(ra_max=85 * u.deg, dec_max=2 * u.deg))
    rows = max(t.row for t in tiles) + 1
    assert rows >= 3
    assert [t.row for t in tiles] == sorted(t.row for t in tiles)
    first = [t.ra.to_value(u.deg) for t in tiles if t.row == 0]
    second = [t.ra.to_value(u.deg) for t in tiles if t.row == 1]
    assert first == sorted(first) and second == sorted(second, reverse=True)


def test_sky_columns_widen_in_ra_toward_the_pole():
    def ra_step(dec_lo):
        s = sky_spec(
            ra_min=0 * u.deg,
            ra_max=10 * u.deg,
            dec_min=dec_lo * u.deg,
            dec_max=(dec_lo + 1) * u.deg,
        )
        first, second = plan_sky_tiles(s)[:2]
        return abs(second.ra.to_value(u.deg) - first.ra.to_value(u.deg))

    assert ra_step(70) > 2 * ra_step(0)


@pytest.mark.parametrize(
    "kw, text",
    [
        (dict(dec_min=1 * u.deg, dec_max=0 * u.deg), "dec_min"),
        (dict(dec_min=-90 * u.deg), "declination range"),
        (dict(dec_max=89.5 * u.deg), "declination range"),
        (dict(ra_max=80 * u.deg), "differ"),
        (dict(mode="drift"), "mode"),
        (dict(exposure=60 * u.s), "exposure"),
        (dict(frames_per_tile=0), "frames_per_tile"),
        (dict(dither=999 * u.arcsec), "dither"),
    ],
)
def test_bad_sky_specs_are_rejected(kw, text):
    with pytest.raises(ValueError, match=text):
        sky_spec(**kw)


def _sky_around(rig, cal, half=0.3):
    """An RA/Dec box around where az 100, alt 40 is now, so it is up for the whole test."""
    c = altaz_to_radec(AltAzPosition(100 * u.deg, 40 * u.deg), cal.site, rig.clock.now())
    return dict(
        ra_min=(c.ra.deg - half) * u.deg,
        ra_max=(c.ra.deg + half) * u.deg,
        dec_min=(c.dec.deg - half) * u.deg,
        dec_max=(c.dec.deg + half) * u.deg,
    )


def test_a_sidereal_sky_scan_points_at_the_tiles_it_was_given_and_tracks_them(tmp_path):
    rig, cal = make_rig()
    s = sky_spec(**_sky_around(rig, cal))
    tiles = plan_sky_tiles(s)
    rep = scan(rig, cal, s, tmp_path)
    assert rep.aborted is None and rep.frames == len(tiles) and rep.solved == len(tiles)
    recs = manifest(tmp_path)
    for rec, tile in zip(recs, tiles, strict=True):
        # the nominal centre is exactly the requested RA/Dec, not a round trip through Az/Alt
        assert rec["nominal_ra_deg"] == pytest.approx(tile.ra.to_value(u.deg), abs=1e-9)
        assert rec["nominal_dec_deg"] == pytest.approx(tile.dec.to_value(u.deg), abs=1e-9)
        assert rec["tracking"] is True and rec["solved"] is True
        assert sep_arcsec(rec) < 120
        assert np.isfinite(rec["tile_az_deg"]) and np.isfinite(rec["tile_alt_deg"])
    saved = json.loads((tmp_path / "scan_state.json").read_text())
    assert saved["spec"]["ra_min_deg"] == pytest.approx(s.ra_min.to_value(u.deg))
    assert "ra_deg" in saved["tiles"][0] and "az_deg" in saved["tiles"][0]


def test_a_rate_sky_scan_holds_the_horizon_position_the_region_had_at_the_start(tmp_path):
    rig, cal = make_rig()
    s = sky_spec(mode="rate", frames_per_tile=3, **_sky_around(rig, cal, half=0.1))
    rep = scan(rig, cal, s, tmp_path)
    assert rep.aborted is None
    recs = manifest(tmp_path)
    assert all(r["tracking"] is False for r in recs)
    azs = [r["mount_az_deg"] for r in recs]
    assert max(azs) - min(azs) < 0.2  # held in Az/Alt while the sky moved on
    ras = [r["nominal_ra_deg"] for r in recs]
    assert max(ras) - min(ras) > 0.1  # so the same tile is a different RA on each frame
    # at the start the held position was that RA/Dec
    first = recs[0]
    tile = plan_sky_tiles(s)[0]
    here = radec_to_altaz(SkyCoord(tile.ra, tile.dec), cal.site, rig.clock.now())
    assert abs(first["tile_az_deg"] - 100) < 1.0 and abs(first["tile_alt_deg"] - 40) < 1.0
    assert here.alt.to_value(u.deg) > 0


def test_a_sky_scan_resumes_and_will_not_share_a_folder_with_a_horizon_scan(tmp_path):
    rig, cal = make_rig()
    s = sky_spec(**_sky_around(rig, cal))
    scan(rig, cal, s, tmp_path)
    again = scan(rig, cal, s, tmp_path)
    assert again.frames == 0 and again.aborted is None
    other = scan(rig, cal, spec(), tmp_path)
    assert other.aborted and "different scan" in other.aborted


# -- aimed mode: sky-fixed tiles without tracking ------------------------------------------
def _mid_exposure_error_arcsec(rec, site) -> float:
    """How far the held mount points from the tile's sky centre at the middle of the exposure."""
    mid = Time(rec["start_time_utc"], scale="utc") + rec["exposure_s"] / 2 * u.s
    held = altaz_to_radec(
        AltAzPosition(rec["mount_az_deg"] * u.deg, rec["mount_alt_deg"] * u.deg), site, mid
    )
    centre = SkyCoord(rec["nominal_ra_deg"] * u.deg, rec["nominal_dec_deg"] * u.deg)
    return float(held.separation(centre).to_value(u.arcsec))


def test_an_aimed_scan_does_not_track_yet_stays_on_its_sky_tile_through_the_night(tmp_path):
    rig, cal = make_rig()
    s = sky_spec(mode="aimed", frames_per_tile=6, **_sky_around(rig, cal, half=0.1))
    rep = scan(rig, cal, s, tmp_path, config=ScanConfig(solve=False))
    assert rep.aborted is None
    recs = manifest(tmp_path)
    assert all(r["tracking"] is False and r["mode"] == "aimed" for r in recs)
    # the mount moved between frames to follow the tile, and held still during each
    azs = [r["mount_az_deg"] for r in recs]
    assert max(azs) - min(azs) > 0.05
    errors = [_mid_exposure_error_arcsec(r, cal.site) for r in recs]
    assert max(errors[1:]) < 60  # after the first frame has taught it the overhead
    assert errors[0] < 600  # the first guess (20 s of slew and settle) is rough but close
    # the same scan held in Az/Alt walks away from the tile at the sidereal rate
    rig2, cal2 = make_rig()
    held = scan(
        rig2,
        cal2,
        sky_spec(mode="rate", frames_per_tile=6, **_sky_around(rig2, cal2, half=0.1)),
        tmp_path / "rate",
        config=ScanConfig(solve=False),
    )
    assert held.aborted is None
    tiles = json.loads((tmp_path / "rate" / "scan_state.json").read_text())["tiles"]
    drifts = []
    for r in manifest(tmp_path / "rate"):
        centre = tiles[r["tile"]]
        r = {**r, "nominal_ra_deg": centre["ra_deg"], "nominal_dec_deg": centre["dec_deg"]}
        drifts.append(_mid_exposure_error_arcsec(r, cal2.site))
    assert drifts[-1] > 5 * max(errors[1:])  # the horizon-held tile walked off the sky tile


def test_aimed_frames_record_the_lead_and_the_overhead_is_learned(tmp_path):
    rig, cal = make_rig()
    s = sky_spec(mode="aimed", frames_per_tile=3, **_sky_around(rig, cal, half=0.1))
    scan(rig, cal, s, tmp_path, config=ScanConfig(solve=False))
    leads = [r["aim_lead_s"] for r in manifest(tmp_path)]
    assert all(lead > 10 for lead in leads)  # the half exposure plus the overhead
    assert leads[0] != leads[-1]  # the first guess is replaced by what the moves really took


def test_an_aimed_scan_with_dither_offsets_each_frame_on_the_sky(tmp_path):
    rig, cal = make_rig()
    s = sky_spec(
        mode="aimed", frames_per_tile=4, dither=40 * u.arcsec, **_sky_around(rig, cal, half=0.1)
    )
    scan(rig, cal, s, tmp_path, config=ScanConfig(solve=False))
    recs = manifest(tmp_path)
    assert recs[0]["dither_arcsec"] == [0.0, 0.0] and recs[1]["dither_arcsec"] != [0.0, 0.0]
    assert all(r["dither_frame"] == "radec" for r in recs)


def test_an_aimed_azalt_scan_fixes_its_tiles_in_the_sky_as_of_the_start(tmp_path):
    rig, cal = make_rig()
    s = spec(az_max=100.4 * u.deg, alt_max=40.3 * u.deg, frames_per_tile=4, mode="aimed")
    scan(rig, cal, s, tmp_path, config=ScanConfig(solve=False))
    recs = manifest(tmp_path)
    assert max(r["nominal_ra_deg"] for r in recs) - min(r["nominal_ra_deg"] for r in recs) < 1e-9
    assert max(_mid_exposure_error_arcsec(r, cal.site) for r in recs[1:]) < 60


def test_an_aimed_scan_resumes(tmp_path):
    rig, cal = make_rig()
    s = sky_spec(mode="aimed", frames_per_tile=2, **_sky_around(rig, cal, half=0.1))
    first = scan(rig, cal, s, tmp_path, config=ScanConfig(solve=False))
    again = scan(rig, cal, s, tmp_path, config=ScanConfig(solve=False))
    assert first.frames > 0 and again.frames == 0 and again.aborted is None


def test_an_aimed_tile_that_has_set_is_skipped_and_reported(tmp_path):
    rig, cal = make_rig()
    s = sky_spec(
        mode="aimed", ra_min=0 * u.deg, ra_max=1 * u.deg, dec_min=-80 * u.deg, dec_max=-79 * u.deg
    )
    rep = scan(rig, cal, s, tmp_path, config=ScanConfig(solve=False))
    assert rep.frames == 0 and rep.skipped_tiles


def test_modes_are_validated():
    with pytest.raises(ValueError, match="mode"):
        spec(mode="nonsense")
