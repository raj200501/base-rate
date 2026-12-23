"""The offline demo is deterministic and matches its golden output."""

from __future__ import annotations

import tomllib
import warnings
from pathlib import Path

import pytest

from baserate import demo
from baserate.estimate import support

ROOT = Path(__file__).resolve().parents[1]


def test_demo_matches_golden(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BASERATE_NO_MODEL_CALLS", "1")
    out = tmp_path / "demo.txt"
    assert demo.main(["--out", str(out)]) == 0
    assert out.read_text() == (ROOT / "demo" / "golden_output.txt").read_text()


def test_fixture_tampering_is_caught(tmp_path: Path) -> None:
    root = tmp_path / "armour"
    src = ROOT / "tests" / "fixtures" / "armour"
    for f in src.rglob("*"):
        if f.is_file():
            dest = root / f.relative_to(src)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(f.read_bytes())
    target = root / "datasets" / "model_agent_runs.jsonl"
    target.write_text(target.read_text() + "\n")
    with pytest.raises(SystemExit, match="fixture check failed"):
        demo.verify_fixtures(root)
    (root / "README.md").write_text("no hashes here\n")
    with pytest.raises(SystemExit, match="no hashes"):
        demo.verify_fixtures(root)


def _copy_fixtures(dest: Path) -> Path:
    src = ROOT / "tests" / "fixtures" / "armour"
    for f in src.rglob("*"):
        if f.is_file():
            target = dest / f.relative_to(src)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(f.read_bytes())
    return dest


def test_demo_uses_the_packaged_fixtures_outside_a_checkout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    packaged = _copy_fixtures(tmp_path / "wheel" / "armour")
    monkeypatch.setattr(demo, "CHECKOUT_FIXTURES", tmp_path / "missing")
    monkeypatch.setattr(demo, "PACKAGED_FIXTURES", packaged)
    monkeypatch.setenv("BASERATE_NO_MODEL_CALLS", "1")
    assert demo.fixtures_dir() == packaged
    out = tmp_path / "demo.txt"
    assert demo.main(["--out", str(out)]) == 0
    assert out.read_text() == (ROOT / "demo" / "golden_output.txt").read_text()


def test_demo_without_fixtures_exits_with_a_clear_message(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(demo, "CHECKOUT_FIXTURES", tmp_path / "a")
    monkeypatch.setattr(demo, "PACKAGED_FIXTURES", tmp_path / "b")
    with pytest.raises(SystemExit) as exc:
        demo.main([])
    assert isinstance(exc.value.code, str)  # printed to stderr, exit status 1
    assert "make demo" in exc.value.code and "tests/fixtures/armour" in exc.value.code


def test_the_wheel_ships_the_demo_fixtures() -> None:
    config = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    force = config["tool"]["hatch"]["build"]["targets"]["wheel"]["force-include"]
    assert force == {"tests/fixtures/armour": "baserate/_demo_fixtures/armour"}
    assert demo.PACKAGED_FIXTURES.parts[-2:] == ("_demo_fixtures", "armour")
    assert demo.CHECKOUT_FIXTURES == ROOT / "tests" / "fixtures" / "armour"


def test_demo_help_is_plain_text(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        demo.main(["--help"])
    out = capsys.readouterr().out
    assert out.startswith("usage: baserate demo")
    assert "``" not in out and ":mod:" not in out
    assert "not study results" in " ".join(out.split())


def test_demo_states_e0_support_and_emits_no_warnings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("BASERATE_NO_MODEL_CALLS", "1")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        lines = demo.report()
    text = "\n".join(lines)
    assert "E0 support for [1] and [2]" in text
    assert support.note_text(support.OUTSIDE_BENIGN) in text


def test_e0_lines_cover_no_warning_and_failing_cells() -> None:
    assert demo._e0_lines([]) == ["    E0 support for [1] and [2]: no warning"]
    one = demo._e0_lines(["budget_recall:x|a|n|p0.1|b5"])
    assert one[-1] == "      a method under-covered in 1 matched E0 cell"
    two = demo._e0_lines(["fixed_fpr:x|a|n|p0.1|b5", "fixed_fpr:x|b|n|p0.1|b5"])
    assert two[-1].endswith("in 2 matched E0 cells")
