# okapi project

Raspberry Pi control of an Orion XT10g GoTo Dobsonian and a Canon EOS Rebel T3i.
Read PROJECT_PLAN.md before large changes; assumptions A1-A5 there are unverified.

## Commands
- Setup: `uv sync --extra raw` (rawpy decodes the T3i's RAW frames for plate solving)
- Test: `uv run pytest -m "not hardware"`   Lint: `uv run ruff check . && uv run ruff format --check .`
- Types: `uv run pyright`   CLI: `uv run okapi --help`

## Rules
- Use astropy units and Time at API boundaries; no bare-float angles or times.
- Azimuth is north through east, 0-360 deg. Positions from the mount are what it *reports*,
  which may differ from where it truly points until aligned.
- Sequencing code depends only on MountProtocol / CameraProtocol / Clock. Tests use fakes and
  SimClock; never import a hardware driver in a test of logic.
- Every new fake behavior and every driver command needs a test. Hardware-only tests get
  `@pytest.mark.hardware`.
- Record non-obvious decisions as ADRs in docs/decisions/.
- Night code is tested end to end through `okapi.sim_night` (a camera that renders stars and
  satellite streaks); add a simulator behavior and a test for every failure the real night can hit.
- Scan mode (`session/scan.py`) and calibration frames (`session/calframes.py`) follow ADR 0006;
  stacking is done by external software, fed by the manifest.
- Any pointing a person types may be RA/Dec or Az/Alt (`direction.py`, ADR 0007); plain numbers are
  degrees. Converting needs the site and a time.
- Orbit numerics are plain floats in km, s, rad (GCRS); astropy units appear at the boundary.
- Captured data in data/ is never committed.
