import json

from astropy.time import Time
from typer.testing import CliRunner

from okapi.camera.fake import BrightnessCamera
from okapi.cli import app
from okapi.clock import SimClock
from okapi.sim_night import decode_npy

AREA = ["--az-min", "100", "--az-max", "100.6", "--alt-min", "40", "--alt-max", "40.5"]


def run(*args):
    return CliRunner().invoke(app, list(args))


def test_preview_lists_the_tiles_and_touches_no_hardware(tmp_path):
    r = run("scan", *AREA, "--exposure", "20", "--preview", "--out", str(tmp_path / "o"))
    assert r.exit_code == 0, r.output
    assert "field of view 1.06 x 0.71 deg" in r.stdout and "1 tiles" in r.stdout
    assert "tile   0" in r.stdout
    assert not (tmp_path / "o").exists()  # nothing written


def test_preview_of_a_larger_area_counts_rows_and_columns():
    r = run("scan", "--az-min", "100", "--az-max", "104", "--alt-min", "40", "--alt-max", "42",
            "--exposure", "20", "--preview")  # fmt: skip
    assert r.exit_code == 0 and "rows x" in r.stdout and r.stdout.count("\ntile ") > 4


def test_a_bad_mode_or_bad_range_is_a_usage_error():
    assert run("scan", *AREA, "--exposure", "20", "--mode", "orbit", "--preview").exit_code == 2
    r = run("scan", *AREA, "--exposure", "45", "--preview")
    assert r.exit_code == 2 and "scan error" in r.output and "exposure" in r.output
    r = run("scan", "--az-min", "10", "--az-max", "20", "--alt-min", "50", "--alt-max", "40",
            "--exposure", "20", "--preview")  # fmt: skip
    assert r.exit_code == 2 and "alt_min" in r.output


def test_scan_needs_ports_or_dry_run():
    r = run("scan", *AREA, "--exposure", "20")
    assert r.exit_code == 2 and "--mount-port" in r.output


def test_scan_dry_run_sidereal_completes_and_writes_a_manifest(tmp_path):
    out = tmp_path / "o"
    r = run("scan", *AREA, "--exposure", "20", "--frames", "2", "--dry-run", "--out", str(out))
    assert r.exit_code == 0, r.output
    assert "aligned on:" in r.stdout and "tiles: 1  frames taken: 2  plate-solved: 2" in r.stdout
    recs = [json.loads(line) for line in (out / "manifest.jsonl").read_text().splitlines()]
    assert len(recs) == 2 and all(rec["mode"] == "sidereal" and rec["solved"] for rec in recs)
    assert len(list((out / "lights").glob("*.npy"))) == 2


def test_scan_dry_run_rate_mode_skips_solving_by_default(tmp_path):
    out = tmp_path / "o"
    r = run("scan", *AREA, "--exposure", "20", "--mode", "rate", "--dry-run", "--out", str(out))
    assert r.exit_code == 0, r.output
    assert "plate-solved: 0" in r.stdout
    rec = json.loads((out / "manifest.jsonl").read_text().splitlines()[0])
    assert rec["tracking"] is False and rec["solved"] is False


def test_scan_dry_run_rate_mode_can_be_told_to_solve(tmp_path):
    r = run("scan", *AREA, "--exposure", "20", "--mode", "rate", "--solve", "--dry-run",
            "--out", str(tmp_path / "o"))  # fmt: skip
    assert r.exit_code == 0 and "plate-solved: 1" in r.stdout


def test_scan_resumes_and_refuses_a_different_scan(tmp_path):
    out = str(tmp_path / "o")
    run("scan", *AREA, "--exposure", "20", "--dry-run", "--out", out)
    again = run("scan", *AREA, "--exposure", "20", "--dry-run", "--out", out)
    assert again.exit_code == 0 and "frames taken: 0" in again.stdout
    other = run("scan", *AREA, "--exposure", "10", "--dry-run", "--out", out)
    assert other.exit_code == 1 and "different scan" in other.stdout


# -- calframes -----------------------------------------------------------------------------
def test_calframes_dry_run_takes_darks_bias_and_flats(tmp_path):
    out = tmp_path / "o"
    r = run(
        "calframes", "--darks", "3", "--bias", "2", "--flats", "2", "--dry-run", "--out", str(out)
    )
    assert r.exit_code == 0, r.output
    assert "dark: 3 frame(s)" in r.stdout and "bias: 2" in r.stdout and "flat exposure:" in r.stdout
    assert len(list((out / "darks").glob("*.npy"))) == 3
    assert len(list((out / "biases").glob("*.npy"))) == 2
    assert len(list((out / "flats").glob("*.npy"))) == 2


def test_calframes_flats_are_optional(tmp_path):
    r = run("calframes", "--darks", "1", "--dry-run", "--out", str(tmp_path))
    assert r.exit_code == 0 and not (tmp_path / "flats").exists()


def test_calframes_asks_for_something(tmp_path):
    r = run("calframes", "--out", str(tmp_path))
    assert r.exit_code == 2 and "--darks" in r.output


def test_calframes_prompts_before_each_set_unless_told_not_to(tmp_path, monkeypatch):
    asked: list[str] = []
    dark_camera = BrightnessCamera(SimClock(Time("2026-06-21T04:30:00", scale="utc")), lit=False)
    monkeypatch.setattr("okapi.cli._make_camera", lambda: dark_camera)
    monkeypatch.setattr("okapi.solve.astap.rawpy_decoder", lambda binning=2: decode_npy)
    monkeypatch.setattr("typer.prompt", lambda text, **kw: asked.append(text) or "")
    r = run("calframes", "--darks", "1", "--bias", "1", "--out", str(tmp_path))
    assert r.exit_code == 0, r.output
    assert len(asked) == 2 and "Cover the telescope" in asked[0]
    asked.clear()
    r = run("calframes", "--darks", "1", "--yes", "--out", str(tmp_path / "b"))
    assert r.exit_code == 0 and asked == []
