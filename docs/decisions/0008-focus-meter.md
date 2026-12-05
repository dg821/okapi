# 0008: Focus is a meter, not an autofocus

Status: accepted

## Context

At prime focus the T3i has no lens, so its own autofocus has nothing to drive, and the Dobsonian's
focuser is a manual Crayford with no motor. There is nothing the software can turn.

## Decisions

1. **`okapi focus` measures; the person turns the knob.** It takes short frames over and over
   and prints how tight the stars are, with a trend against the previous frame and the best seen so
   far. A Bahtinov mask is the better primary tool; this is the backup and works without a mask.
2. **The metric is the half-flux radius (HFR)** of the stars, the flux-weighted mean distance of a
   star's light from its centre, taken as the median over the frame. It needs no model of the
   star's shape, falls to a minimum at best focus, and is robust to a few bad stars. It is measured
   on the same 2x2 binned frame the solver uses, so it shares the decoder (`rawpy_decoder`).
3. **Only stars that can be trusted count.** Left out: stars touching the edge, crowded or merged
   stars, saturated stars (counted and reported, since a clipped core hides the size), and single
   hot pixels (nothing around the peak, where even a perfectly focused star has a halo).
4. **Trailed stars are flagged, not corrected.** Untracked, a star trails about 15 arcsec per second;
   the HFR then measures the trail. The median elongation is reported and a note appears above 1.6.
   Keep the exposure short (about 1 s) or run the mount tracking.
5. **Motorized autofocus is not built.** If a motorized focuser is added later, the same measurement
   is the figure of merit for a V-curve sweep (`watch_focus` already yields it per frame).

## Consequences

- The numbers are relative. Good focus is the smallest value you see, not a fixed threshold: it
  depends on seeing, collimation and the exposure.
- Checked against synthetic stars only (a Gaussian star's HFR is about 1.25 of its sigma, and the
  measurement falls, bottoms out and rises as the simulated focus passes through the best point).
  It has not seen a real sky; the thresholds (5 sigma detection, the hot-pixel and edge rules) may
  need adjusting once it has.
