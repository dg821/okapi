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
