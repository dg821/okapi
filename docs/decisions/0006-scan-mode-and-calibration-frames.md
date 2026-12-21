# 0006: Scan mode, dithering and calibration frames; stacking stays external

Status: accepted (2026-11-29); exercised only against the simulator

## Context

Besides stares at known targets (ADR 0005) we want to cover an area: an Az/Alt range tiled with
camera-sized fields, either following the stars or fixed in the Az/Alt frame so geostationary
objects stay put. Deep-sky imaging also needs dithering and dark, bias and flat frames.

## Decisions

1. **A separate module, not a plan item.** `session/scan.py` (`okapi scan`) shares the pieces of the
   night runner (calibration, aligned mount, frame metadata, resumable state) but not its loop. A
   scan has no orbit fitting, trims or streak extraction, and its unit of work is a tile.
2. **Two tracking modes.** `sidereal`: tile centres are fixed in the sky at the scan's start time
   `t_ref` (stored, so a resume reproduces them) and each is tracked, giving a coherent patch of sky;
   tiles that set before their turn are skipped and reported. `rate`: the mount holds each Az/Alt
   tile with tracking off. A geostationary object has no motion in the Az/Alt frame of a ground site,
   so "GEO rate" is zero rate, and the scan covers the same Az/Alt patch all night. Stars trail.
3. **Tiles follow the sensor.** The camera is fixed to the alt-az mount, so its edges are
   altitude and azimuth directions and rectangular tiles fit without gaps. Azimuth steps are sized
   at the row's lowest edge (where an azimuth degree is widest on the sky), so the overlap is at
   least the requested fraction everywhere in the row. Rows go low to high altitude, each row swept
   in alternating directions. A range that crosses north is given as
   `az_max < az_min` (350 to 10 is 20 degrees).
4. **Dither is an absolute re-slew.** A relative nudge while tracking loses the sky's drift during
   the move (found in simulation: a 25 arcsec dither came out 12 arcsec). Each extra frame is
   re-slewed to an offset from the tile centre, east/north on the sky in sidereal mode, Az/Alt in
   rate mode. The offsets are seeded by (tile, frame), so a resumed scan repeats them. Gotos land
   a couple of seconds late, which is a few tens of arcseconds of sky, so the recorded dither is
   the *commanded* offset and the solved WCS is the authoritative position of each frame.
5. **Solving is best effort.** Sidereal scans solve each frame; rate scans do not by default,
   because trailed stars rarely solve and a failed solve can cost a five-minute blind attempt. After
   five solve failures in a row, solving is switched off for the rest of the scan. Positions then
   come from the mount's pointing model; the manifest says which frames are solved.
6. **Calibration frames are their own command** (`okapi calframes`, `session/calframes.py`): darks
   and bias with the telescope covered, flats optional. Flat exposure is found automatically by
   searching the camera's own 1/3-stop shutter speeds for a median near 40% of the sensor range;
   test frames are not kept. The black level (2048 per pixel) is assumed and the saturation level
   (about 15300) was seen in real frames; both only shift where "40%" lands.
7. **Stacking is external.** Registration, calibration, rejection and drizzle in Siril,
   DeepSkyStacker or PixInsight are far better than anything we would write. The repo's job is to
   hand them clean input: one flat folder per frame type (`lights/ darks/ biases/ flats/`) and
   `manifest.jsonl`, one line per light frame with the file, tile, UTC start, exposure, ISO,
   tracking mode, commanded and reported pointing, dither, and, when solved, the solved centre,
   pixel scale, position angle, handedness and full WCS header (for the *binned* 2x2 image the solver
   saw). Field rotation needs no capture-side handling: each solved frame carries its own WCS and a
   stacker derotates from the stars. A generated Siril script is deliberately not provided yet:
   it would be unverified until used once with real frames.

## Consequences

- An az/el scan is slow because the field is small: 1.06 x 0.71 deg means a 60 x 30 deg patch is
  about 2,300 tiles (`okapi scan --preview` prints the count and a rough time before any hardware
  is touched).
- Nothing here has met a real mount. Unverified: whether a goto on the real handset lands within
  tens of arcseconds, nudge-free dithering on real hardware, and whether trailed stars ever solve.
- The solver hint after calibration is now the aligned mount's own position (`TargetRecorder.follow`).
  Before this fix, slews through the pointing model bypassed the recorder, so the hint stayed on the
  last alignment star and every hinted solve fell through to a slow blind search. It affects
  `okapi night` as well.

### Addendum: a third mode, `aimed` (no tracking, sky-fixed tiles)

The range convention (Az/Alt or RA/Dec) and the mode are separate choices, and both are fixed at
the scan's `t_ref`: every tile centre is converted to both frames as of `t_ref`, `sidereal` follows
the sky position and `rate` holds the horizon position computed at `t_ref`. So an RA/Dec scan in
`rate` mode is right only at the start: the tiles drift off the sky at 15 degrees an hour.

`aimed` keeps the tiles fixed in the sky without tracking. Before every frame (dithered frames
included) the mount is slewed to where the tile will be at the *middle* of that exposure and holds
still, so the sky drifts half the exposure's worth to either side (7.5 arcsec per second of
exposure) and stars trail by all of it (15 arcsec per second), as in `rate`. GEO objects stay put
as in `rate`. It exists because Pi-driven tracking on the older handset is not good enough for
exposures of tens of seconds (`okapi goto --track`: drift mostly 5-15 arcsec, with jumps of
110-200 arcsec about every 20 s). The lead is the slew-and-settle time of the previous move, plus
the camera start-up time, plus half the exposure; if a slew took more than 3 s longer or shorter
than guessed, a short second move re-aims with the real timings. In simulation the error settles
at about 18 arcsec from the second frame. Solving is off by default (trails of 15 arcsec per second
defeat the solver beyond about a second).
