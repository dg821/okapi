# okapi

Raspberry Pi control of an Orion SkyQuest XT10g GoTo Dobsonian and a Canon EOS Rebel T3i:
slew, track, expose, and automate nightly alignment. See PROJECT_PLAN.md.

    uv sync --extra raw
    uv run pytest -m "not hardware"

First contact with the hand control (read-only, sends only queries):

    uv run okapi mount-info /dev/ttyUSB0      # or --dry-run to try it against a simulator

One goto, with the position read back (no camera needed; asks before it moves):

    uv run okapi goto --mount-port /dev/ttyUSB0 --az 100 --alt 40
    uv run okapi goto --mount-port /dev/ttyUSB0 --gps-port /dev/ttyACM0 --ra 5h35m --dec -5d23m --track 60
    uv run okapi goto --az 100 --alt 40 --dry-run

Real calibration (with the cable and GPS attached):

    uv run okapi calibrate --mount-port /dev/ttyUSB0 --gps-port /dev/ttyACM0 \
        --fallback-lat 40.0 --fallback-lon -105.3

A night, end to end (simulated here; drop `--dry-run` and add the ports on the real rig):

    uv run okapi night plan.json --dry-run --out data/demo
    uv run okapi orbit data/demo/raw/*/*/*/*.obs.json --lat 40 --lon -105

See PROJECT_PLAN.md for the plan-file format and what is still unverified on hardware.
To bring the mount up step by step, follow the [mount bring-up checklist](#mount-bring-up-checklist) below.

Before the first night: `docs/pi-setup.md`, then `uv run okapi doctor --mount-port ... --gps-port ...`
checks every part of the rig. `okapi timing` measures the shutter delay from a known satellite.

Scanning an area and calibration frames (see docs/decisions/0006):

    uv run okapi scan --az-min 90 --az-max 100 --alt-min 40 --alt-max 45 --exposure 15 --preview
    uv run okapi scan ... --mode sidereal|rate --frames 3 --dither 20 --mount-port ... --gps-port ...
    uv run okapi calframes --darks 20 --dark-exposure 15 --bias 20 --flats 20 --out data/scan

Every pointing can be given in either frame (docs/decisions/0007). Coordinates are degrees, or
sexagesimal (`5h35m17s`, `05:35:17`, `-5d23m28s`):

    uv run okapi scan --ra-min 5h30m --ra-max 5h50m --dec-min -8 --dec-max -2 --exposure 15 --preview
    uv run okapi solve frame.cr2 --az 90 --alt 45 --lat 40 --lon -105 --time 2026-11-30T03:27:30
    # night plan:  {"kind": "fixed", "ra": "5h35m17s", "dec": "-5d23m28s"}
    #              {"kind": "altaz", "az_deg": 180, "alt_deg": 60}

`scan` writes `lights/` and `manifest.jsonl`; `calframes` adds `darks/ biases/ flats/` beside them for
a stacking program (Siril, DeepSkyStacker). Stacking itself is not done here.

Focus (there is no autofocus at prime focus; this is a meter for turning the focuser by hand, see
docs/decisions/0008): `uv run okapi focus --exposure 1 --iso 3200` prints the star size of one short
frame after another; turn the focuser until it is at its smallest, Ctrl-C to stop.

Camera-only checks: `okapi snap` (take and inspect one frame) and `okapi solve FILE` (plate-solve a RAW
file) work without the telescope; see docs/pi-setup.md.


## Mount bring-up checklist

The order to try the real mount in, split by what each test needs. Tick a box when it passes.
The ports are the ones on our Pi: `/dev/ttyUSB0` is the hand control and `/dev/ttyACM0` is the
GPS; use `ls -l /dev/serial/by-id/` if yours differ. Our handset is an older (2.x) one, so it
ignores some commands (ADR 0009), and positions are in the handset's own frame until the mount
has been aligned against stars (ADR 0010). Add `--trace` to `goto` and `mount-info` whenever
something is odd: it prints every command, every reply and how long the reply took, and a command
the handset ignores shows as `no reply after 5.5 s`.

Before every session:
- Pull the code on the Pi: `git pull && uv sync --extra raw`.
- Run everything in `tmux` (`tmux new -s scope`; detach with Ctrl-B then D; `tmux attach -t scope`).
  A dropped SSH session would otherwise kill a command abruptly, and the handset has no timer to
  stop the motors if the Pi stops talking to it.
- Power up with the tube **level and pointing true north** (aim at Polaris, then lower the tube to
  horizontal without turning the base). The handset calls that Az 0, Alt 0, and the first thing it
  does is zero there. Then enter the site and time on the keypad and stop before its star alignment.
- Keep a hand near the power switch for anything that moves the mount.

### Done so far
- [x] Serial link and handshake (`mount-info`): firmware 2.2, position reads work
- [x] Preflight (`doctor --skip-camera`): GPS fix, clock within 0.03 s of GPS, ASTAP installed
- [x] Handset site set on the keypad (its Dec matches the latitude)
- [x] First goto (`--az 0 --alt 40`): the tube went up to near Polaris

### A. Indoors: only the numbers the Pi prints
Results so far (December 2026): gotos in both directions land within 0.007 deg (about 30 arcsec) of
the target on both axes, once the driver finishes backwards moves with a forward one.

Nothing here needs you to look at the sky. Keep the tube's path clear, and do these in order.

- [x] **A1. Does a goto return?** (the first goto never gave the prompt back)
  `uv run okapi goto --mount-port /dev/ttyUSB0 --az 0 --alt 20 --timeout 60 --trace`
  Pass: it ends by itself with `arrived:` and an error of a few arcseconds. On our handset the
  first run of this prints `warning: the handset kept answering 'goto in progress'...` and ends
  about 3 s after the tube stops: `L` never goes back to 0 there (ADR 0009), so the driver goes by
  the position. If it still runs to the timeout, paste the trace.
- [x] **A2. Repeatability**
  Go to `--az 0 --alt 40`, then `--az 90 --alt 40`, then `--az 0 --alt 40` again.
  Pass: every reported error is a few tens of arcseconds at most (our handset lands about 20 arcsec
  low: one 16-bit step), and the last position matches the first.
- [x] **A2b. Backwards moves.** This handset lands correctly when an axis moves clockwise or up, but
  stops about 3 deg past the target when it moves counterclockwise or down (az 90 to 0 ended at
  357.003; a move down to alt 20 ended at 17.009). The driver now follows a backwards goto with a
  short forward one. Check it on the real mount, each on one line with `--yes`:
  `--az 100 --alt 40`, then `--az 10 --alt 40`, then `--az 10 --alt 20` (down), then
  `--az 270 --alt 30`. Pass: every one ends within about 30 arcsec of its target, on its own, and
  the backwards ones take a few seconds longer. Add `--trace` to one backwards move: you should see
  two `b` commands, the second moving about 3 deg forward.
- [x] **A3. Abort**
  Start `--az 180 --alt 40`, press Ctrl-C partway, then run `uv run okapi mount-info /dev/ttyUSB0`
  twice a few seconds apart. Pass: the two positions are the same. (Done: the tube stopped at once
  and both reads agreed.)
- [ ] **A4. Site and time from the Pi**
  `uv run okapi goto --mount-port /dev/ttyUSB0 --gps-port /dev/ttyACM0 --az 0 --alt 40 --trace --yes`
  The handset answers the location command (`W`) with `06 23`, an ACK byte and then `#`, and it will
  not read the site back (`w` gets no reply). okapi treats that as a warning, not a failure: it
  keeps its own copy of the site, and the handset's matters only to someone using its keypad.
  Pass: the goto goes ahead and you see `the handset answered the location command with something
  other than '#'`. Whether the handset stored the site is what A5 checks.
- [ ] **A5. Does the handset have the right site and time?**
  `uv run okapi mount-info /dev/ttyUSB0 --gps-port /dev/ttyACM0`
  It computes the RA/Dec for the handset's current Az/Alt from the GPS site and the Pi's clock and
  compares it with the handset's own RA/Dec. Pass: `check: the handset's site and clock agree with
  the GPS`. A difference in RA is about 4 minutes of clock error per degree; in Dec it points to
  latitude. This assumes the tube was level and pointing north at power-up: otherwise the
  difference includes the pose. Do it once with the keypad values, then again after A4 to see
  whether `W`/`H` changed anything.
- [ ] **A6. Rate slews and tracking: the one that decides whether Pi-driven tracking can work**
  `uv run okapi goto --mount-port /dev/ttyUSB0 --gps-port /dev/ttyACM0 --az 270 --alt 40 --track 30 --yes`
  First result (December 2026): the handset answers `T` and non-zero `P` and the axes move
  (the drift was 94 arcsec against 450 for no tracking at all), so rate slews work. But it ended
  94 arcsec out, worse than the 24 and 18 arcsec seen at 11 s and 21 s, and the loop was commanding
  13-22 arcsec/s on az and 17-21 on alt where the sky needs about 9.7 and 11.5: the handset seems
  to apply less rate than it is told, or late. The run now prints the worst and rms drift.
  Pass: worst drift a few arcseconds, and no steady climb. Run `--track 120` to see whether it
  levels off.
  Second result (120 s): the drift stayed near 20 arcsec with bursts to 94 and 115 arcsec that fell
  back (worst 173, rms 52), not a steady climb. The rate test showed the handset turns at 100 %
  of the commanded rate both ways, so the loop was the problem: it assumed each rate lasted 1 s
  but a step takes about 1.5 s on this handset. It now uses the measured cycle time and takes 60 %
  of the position error per step. Rerun with `--track 120 --track-log a6.csv` and paste the
  summary line; the CSV has the drift and the rates set at every step.
  Third result: `ratetest --rate 12 --resend 1.4` gave 58-68 % where a single send gives about
  100 %: the handset loses about 0.5 s of motion on every rate command. Tracking on it now
  re-aims every 5 s and makes up the loss. Rerun the 120 s tracking test with `--track-log` and
  paste the summary; the drift should sit within a few arcseconds. Check the model with
  `uv run okapi ratetest --mount-port /dev/ttyUSB0 --rate 12 --seconds 20 --resend 5 --yes`
  (expect about 88-90 %).
- [ ] **A7. How does the handset answer rate commands?**
  `uv run okapi ratetest --mount-port /dev/ttyUSB0 --trace`  (asks first; moves a few arcminutes)
  It turns each axis both ways at 30 arcsec/s for 6 s with no feedback and reports the speed it
  got, as a percentage of the commanded rate, and how late it starts. Pass: about 100 % both ways
  on both axes and no lag. A different percentage (say 60 %, or different going + and -) is a
  number the tracking loop can be given; paste the four lines and I will use it.

### B. Outdoors, by eye (no camera)
Any clear night. These check what the Pi cannot see.

- [ ] **B1. Azimuth direction.** `goto ... --az 90 --alt 40`: the tube swings clockwise seen from
  above, to the east. Wrong way: stop and say so.
- [ ] **B2. Polaris.** `goto ... --az 0 --alt 40`: Polaris in the finder or a low-power eyepiece. If
  it is off, note how far and which way: that is the power-up pose error.
- [ ] **B3. A real RA/Dec goto.** With `--gps-port` (the site is needed):
  `goto ... --ra 5h16m41s --dec 45d59m53s` (Capella) and
  `goto ... --ra 5h14m32s --dec -8d12m06s` (Rigel). Run each twice: the second slew starts close,
  so it removes the arrival-time guess. A constant offset in the same direction on both is a frame
  error that the pointing model removes later; offsets that change with direction are not.
- [ ] **B4. Tracking by eye** (only if A6 passed). Center a star at high power, then
  `goto ... --track 60`. Does it stay in the field, compared with doing nothing (a 48x field is
  left in about 2 minutes)?

### C. Outdoors, with the camera and a plate solve
Needs the camera working. This is the stage the rest of okapi depends on.

- [ ] **C1. First frames.** `okapi snap --exposure 3 --iso 1600`, focus with `okapi focus`
  (`--exposure 1 --iso 3200`), then `okapi solve FILE` on a frame from the scope. Pass: a solution
  in seconds, with a pixel scale near 1.5 arcsec per binned pixel.
- [ ] **C2. Calibrate.** `okapi calibrate --mount-port /dev/ttyUSB0 --gps-port /dev/ttyACM0
  --fallback-lat 40.0665 --fallback-lon -75.1032`. It aligns on two stars, fits the pointing
  model and checks against a third. Pass: a model RMS and a verification error of an arcminute or
  better. This is the first real measure of pointing accuracy.
- [ ] **C3. Accuracy and tracking on the sky.** Repeat A2 and B3 after calibration: with the model,
  the position error should now be small in both frames. Then solve frames a few minutes apart
  while tracking and measure the drift in arcseconds.
- [ ] **C4. The real work.** A short `okapi scan`, then `okapi night` on a plan, then
  `okapi orbit` on what it wrote.

A6 gates tracking, which C3 and C4 lean on. Everything else can be done in either order.
