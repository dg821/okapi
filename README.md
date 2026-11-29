# okapi

Raspberry Pi control of an Orion SkyQuest XT10g GoTo Dobsonian and a Canon EOS Rebel T3i:
slew, track, expose, and automate nightly alignment. See PROJECT_PLAN.md.

    uv sync --extra raw
    uv run pytest -m "not hardware"

First contact with the hand control (read-only, sends only queries):

    uv run okapi mount-info /dev/ttyUSB0      # or --dry-run to try it against a simulator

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

`scan` writes `lights/` and `manifest.jsonl`; `calframes` adds `darks/ biases/ flats/` beside them for
a stacking program (Siril, DeepSkyStacker). Stacking itself is not done here.

Camera-only checks: `okapi snap` (take and inspect one frame) and `okapi solve FILE` (plate-solve a RAW
file) work without the telescope; see docs/pi-setup.md.
