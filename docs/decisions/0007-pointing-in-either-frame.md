# 0007: Every pointing can be given as RA/Dec or as Az/Alt

Status: accepted

## Context

Until now, pointings were frame-specific. A night plan could say where a target is in the sky
(`fixed` RA/Dec, a catalogue star, a TLE, a geostationary slot) but not where it is over the
horizon; a scan could cover an Az/Alt range but not an RA/Dec range; a plate-solve hint could
only be RA/Dec. RA/Dec was only ever typed in decimal degrees, though catalogues and planetarium
programs give hours and sexagesimal.

Converting between the two needs a site and a time. The GPS (or `--fallback-lat/--fallback-lon`)
and the clock supply both, so the conversion adds no new unknown. It is `okapi.coords`'s
`altaz_to_radec` / `radec_to_altaz`, which ignore refraction exactly as the handset does.

## Decisions

1. **One reader for typed coordinates** (`okapi/direction.py`). Plain numbers are always degrees,
   which keeps every earlier command line valid. Right ascension may also be hours (`5h35m17s`,
   `5.5h`, a bare `05:35:17` is hours), declination, azimuth and altitude sexagesimal degrees. Errors
   name the coordinate. Frame is always ICRS (J2000 for practical purposes), not the epoch of date.
2. **Night plan.** `fixed` accepts `ra`/`dec` text as well as `ra_deg`/`dec_deg` (not both).
   New `altaz` kind: `az_deg`, `alt_deg`. It is a direction fixed to the ground, resolved to one
   RA/Dec per frame from the site and the time the frame is exposed at (`AltAzTarget`). The mount
   is aimed there and then tracks the sky for the exposure, like every other plan target. To hold
   Az/Alt through the exposure instead, use a `rate` scan.
3. **Scan region.** `okapi scan` takes either `--az-min --az-max --alt-min --alt-max` or
   `--ra-min --ra-max --dec-min --dec-max`, all four of one kind and not both. The RA/Dec form is a
   `SkyScanSpec`; both run through the same `run_scan`, with the same two modes.
   * *sidereal*: the tiles are fixed in the sky, as before. An RA/Dec region uses its tile
     centres exactly; an Az/Alt region is converted at the scan's start time.
   * *rate*: the tile centres are converted to Az/Alt at the scan's start time and held there. For
     an RA/Dec region this means "the patch of sky as it stood when the scan began", which then
     drifts through the held tiles.
   The reference time and the site are saved with the scan, so a resumed scan uses the same ones.
4. **RA/Dec tiles are circles, not rectangles** (`plan_sky_tiles`). The camera is fixed to the
   alt-az mount, so its frame turns against RA/Dec as the sky turns, by an amount that depends on
   where and when. A grid of axis-aligned rectangles would leave corners uncovered. Instead the
   tiles are a hexagonal grid of circles of radius half the frame's short side, less the overlap,
   which the frame covers whatever its rotation. The cost is about three times as many tiles as an
   Az/Alt range of the same area; `--preview` prints the count. A smarter plan would use the
   rotation each tile will actually have at its turn. It is not worth the complexity until a real
   scan shows the cost matters.
5. **Solve hint.** `okapi solve` accepts `--az/--alt` with `--lat/--lon [--height]` and `--time`
   (default: the file's modification time, which the output says it used) in place of `--ra/--dec`.

## Consequences

- `altaz_to_radec` now returns a plain ICRS coordinate. It used to leave the observation time
  and site attached, and such a coordinate cannot be compared with a plain one; the first night
  run aimed at an `altaz` target tripped over it.
- There is still no direct `goto` command: pointings are entered through a night plan, a scan or
  a solve hint. A direct "slew here, in either frame" command is a possible next step.
- `okapi calibrate` still chooses its alignment stars from the built-in catalogue; they cannot be
  typed in.
- The RA/Dec scan tiling and the Az/Alt hint conversion are checked in simulation only.
