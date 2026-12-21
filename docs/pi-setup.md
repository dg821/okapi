# Raspberry Pi setup

Written without access to a Pi: every command is standard but untested here. When a step
differs on your system, fix this file.

## 1. Operating system
- Flash **Raspberry Pi OS Lite, 64-bit** with Raspberry Pi Imager. In the Imager's settings set the
  hostname, a user, your Wi-Fi, and enable SSH. Lite avoids the desktop auto-mounting the camera.
- After first boot: `uname -m` must print `aarch64`. `sudo apt update && sudo apt full-upgrade`.

## 2. Packages
```
sudo apt install -y git gphoto2 chrony libgphoto2-dev
curl -LsSf https://astral.sh/uv/install.sh | sh   # then reopen the shell
git clone git@github.com:dg821/okapi.git && cd okapi
uv sync --extra raw
```

## 3. Permissions and stable names
- `sudo usermod -aG dialout $USER`, then log out and in. Serial ports need this group.
- Plug in devices one at a time and note `ls -l /dev/serial/by-id/`. Use those paths (they
  survive reboots and re-plugging) for `--mount-port` and `--gps-port`.
- Stop programs that grab ports: `sudo systemctl disable --now gpsd.socket gpsd` if installed,
  and `sudo apt remove modemmanager` if present.

## 4. ASTAP (plate solver)
- From hnsky.org/astap.htm, row "Linux 64 bit arm", download the Debian **.deb** (GTK2) and the
  **D50 (debian)** star database `.deb` (about 830 MB: download on the Mac and `scp` it over, or
  use `wget -c` inside tmux).
- `sudo apt install ./astap.deb ./d50_star_database.deb` (keep the `./`).
- The GUI program `/opt/astap/astap` needs desktop libraries and will not run on Lite. The package
  also installs **`/opt/astap/astap_cli`**, which is what okapi uses (its default is `astap_cli`):
  `sudo ln -sf /opt/astap/astap_cli /usr/local/bin/astap_cli`.
- Check: `astap_cli -h` prints usage. `uv run okapi doctor` reports the database.

## 5. Clock
Frame timestamps come from the Pi's system clock, and a Pi has no battery clock. Needs either
internet time or GPS time:
- With a network that reaches the internet, `chrony` (installed above) syncs automatically.
  Check `chronyc tracking`: "System time" within ~0.05 s.
- Without internet at the telescope, feed chrony from the GPS (a USB GPS gives NMEA time only,
  good to about a second, which is not good enough for LEO). Prefer a network.
- `okapi doctor --gps-port ...` compares the clock with the GPS time and warns above 0.5 s.

## 5b. How to power the telescope up (it matters for scan and night)
The handset's zero is wherever the tube points when it is powered on. Okapi's pointing model
(`pointing.py`) is a rotation fitted on two stars: it handles a base that is level but pointing the
wrong way (the azimuth zero), and a slightly unlevel one. It cannot handle an **altitude** zero
offset: with the tube raised 20 degrees at power-up the model is wrong by about 23 degrees across
the sky (measured in `tests/test_pointing.py`). So power up with the tube **horizontal** (level
with the horizon, checked with a level or a phone), pointing roughly north if you can. `goto`
without `--align` works in the handset's own frame; `goto --align` runs the same two-star alignment
as `scan` first, so its Az/Alt and RA/Dec are true.

## 6. Camera
- T3i: mode dial **M**, auto power-off **off**, image quality RAW only, long-exposure noise
  reduction **off**. USB cable direct to the Pi.
- `gphoto2 --auto-detect` lists it; `gphoto2 --get-config shutterspeed` lists speeds.
- Bulb mode (exposures over 30 s) is untested: plan files cap exposures at 30 s.

## 6b. Bench tests without the telescope
- **Untracked frames trail.** At 2400 mm stars drift about 15 arcsec per second of exposure (about
  20 binned pixels), and the plate solver needs them nearly round. `calibrate` (and `goto --align`,
  `night`, `scan`) therefore align with 0.5 s at ISO 6400; use the same for `snap --solve`, on a
  bright star. A 4 s frame of an untracked sky will not solve.
- `uv run okapi snap --exposure 2 --iso 1600` takes one frame and stores the RAW in `data/snaps/`;
  it prints the decoded size, median, and how many pixels hit the maximum (saturation).
- `uv run okapi snap --solve --focal-length 50` also plate-solves it blind. Give the focal length of
  whatever lens you used (the default, 2400, is the telescope with its 2x Barlow; the XT10g alone is 1200). It needs a frame with stars.
- `uv run okapi focus --exposure 1 --iso 3200` takes frame after frame and prints the star size (half-flux
  radius). At the telescope, turn the focuser slowly until it is smallest, then stop with Ctrl-C. Use a
  bright star; keep the exposure short so stars do not trail. A Bahtinov mask is the better primary tool.
- `uv run okapi solve some_photo.cr2 --focal-length 50` solves a RAW image already on disk, so you
  can test the solver on any star-field RAW. Add `--ra`/`--dec` (degrees or `5h35m17s`) or `--az`/`--alt` with `--lat --lon --time` (with
  `--radius`) to hint.

## 7. First run
```
uv run okapi doctor --mount-port /dev/serial/by-id/<handset> --gps-port /dev/serial/by-id/<gps>
uv run okapi mount-info /dev/serial/by-id/<handset>
```
Our handset is an older (2.x) one: it answers the version in two bytes and does not answer the
location, time or tracking-mode queries, so `mount-info` says "no answer" for those and prints a
warning (ADR 0009). The handset's own RA/Dec in that output uses whatever site is stored in it, so
set the site on the handset's keypad once. Goto and tracking are still to be tried on the mount.
Then try the mount, no camera needed. `okapi goto` shows where the mount is and where it will go,
asks, slews, and reports the position it reads back:
```
uv run okapi goto --mount-port /dev/serial/by-id/<handset> --az 100 --alt 40
uv run okapi goto --mount-port ... --gps-port ... --ra 5h35m --dec -5d23m --track 60
```
Do the Az/Alt one first: it sends only the goto. The RA/Dec form and `--track` also send the site
and time to the handset (it may ignore them: you get a warning) and `--track` sends the handset's
tracking-off and variable-rate slew commands, which are untested on an older handset. Keep a hand
near the power switch. If anything seems stuck, add `--trace` (also on `mount-info`):
it prints every command sent, every reply and how long it took, so a command the handset ignores
shows as `no reply after 5.5 s`. Positions are in the handset's own frame until the mount is aligned, so
the thing measured is whether the mount reaches the position, not that a star is in the eyepiece.
Then follow the bring-up checklist in PROJECT_PLAN.md. Use `tmux` so a dropped SSH session does
not stop a night: `tmux new -s night`, run `okapi night ...`, detach with Ctrl-B then D.

## 7b. Scanning an area, and dark/bias/flat frames
- `uv run okapi scan --az-min 90 --az-max 100 --alt-min 40 --alt-max 45 --exposure 15 --preview`
  lists the tiles and a rough time without touching anything. Drop `--preview` and add the ports to
  run it. `--mode sidereal` tracks the stars, `--mode rate` holds Az/Alt (geostationary objects stay put).
  `--frames N --dither 20` takes N frames per tile, each offset by up to 20 arcsec.
  `--mode aimed` keeps sky-fixed tiles (RA/Dec scans) without tracking: each frame is aimed ahead
  to where its tile will be at mid-exposure and the mount holds still; stars trail, GEO objects stay put.
- Run `uv run okapi calframes --darks 20 --dark-exposure 15 --bias 20 --out data/scan` with the
  telescope capped (same ISO and exposure as the lights). Flats are optional: `--flats 20` with a
  light panel or white tablet over the aperture; the exposure is found automatically.
- The results (`lights/ darks/ biases/ flats/ manifest.jsonl`) go straight into Siril.

- Frames of one target the hand control is tracking: `uv run okapi lights --frames 20 --exposure 10
  --iso 1600 --target M42 --out data/scan` takes 20 frames with the camera alone (the mount is not
  touched) into `data/scan/lights/`, with the median of each shown. Run again to add more.

- Planets and the Moon: `uv run okapi bodies data/scan/lights/light_0001.cr2 --body jupiter` solves
  a sidereal-stare frame, predicts each body from the ephemeris and the site (read from the frame's
  `.json` sidecar, or give `--time --exposure --lat --lon`), centroids the brightest compact source near
  the predicted pixel, and prints measured minus predicted in arcseconds east/north. `--json FILE`
  appends the results. It needs round stars to solve, so not frames from `--mode rate` or `aimed`.
  The built-in ephemeris has not been checked against JPL's: treat the offset as measured minus
  that ephemeris. The Sun is deliberately not offered.

## 8. Measuring the shutter delay (do this once, on a clear night)
1. Get a fresh TLE for a bright LEO satellite (the ISS, from celestrak.org) and a pass time.
2. Run a plan that stares at the pass with short exposures (5-10 s) so each streak is a timed
   point, not a line. Keep the Pi clock synced.
3. `uv run okapi timing data/<night>/raw/*/*/*/*.obs.json --tle iss.tle --lat .. --lon ..`
   prints the shutter offset. A consistent value (scatter well under 0.1 s) is the delay to
   add to `FrameMetadata.start_time`; large scatter means a stale TLE or poor timing.
