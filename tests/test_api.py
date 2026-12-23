"""The top-level API: ``import baserate`` lists the entry points and loads them lazily."""

from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import baserate
from baserate import card, scores
from baserate.card import budget_table, evaluate, jsonable
from baserate.estimate import Interval
from baserate.scores import read_scores

ROOT = Path(__file__).resolve().parents[1]
MONITOR = ROOT / "examples" / "fixtures" / "monitor_scores.csv"


def _python(code: str) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    return subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, env=env, check=False
    )


def test_import_baserate_is_light() -> None:
    proc = _python(
        "import sys, baserate; "
        "print('scipy' in sys.modules, 'baserate.card' in sys.modules, baserate.__version__)"
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.split() == ["False", "False", baserate.__version__]


def test_every_entry_point_is_its_home_modules_object() -> None:
    assert set(baserate.__all__) == {"__version__", *baserate._LAZY}
    assert len(baserate.__all__) == len(baserate._LAZY) + 1
    for name, module in baserate._LAZY.items():
        assert getattr(baserate, name) is getattr(importlib.import_module(module), name)
        assert name in dir(baserate)


def test_unknown_names_and_submodules() -> None:
    with pytest.raises(AttributeError, match="nope"):
        _ = baserate.nope  # type: ignore[attr-defined]  # an unknown name on purpose
    # submodules still import as before (tools load baserate.budget and baserate.guard)
    proc = _python(
        "import sys; from baserate import budget; from baserate.guard import current_problems; "
        "print(budget.__name__, 'scipy' in sys.modules)"
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.split() == ["baserate.budget", "False"]


def test_python_dash_m_baserate_runs_the_cli() -> None:
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    proc = subprocess.run(
        [sys.executable, "-m", "baserate", "--version"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == f"baserate {baserate.__version__}"


def test_evaluate_reads_a_file_and_counts_clusters() -> None:
    s = read_scores(MONITOR)
    rows = evaluate(MONITOR, prevalence=1e-3, budget=20, reps=200)
    assert len(rows) == 1
    (row,) = rows
    assert (row.n_neg_clusters, row.n_pos_clusters) == (s.n_neg_clusters, s.n_pos_clusters)
    assert row == budget_table(s, [1e-3], [20], reps=200)[0]
    many = evaluate(s, prevalence=[1e-2, 1e-3], budget=[5, 20], reps=200)
    assert [(r.prevalence, r.budget_per_10k) for r in many] == [
        (1e-2, 5),
        (1e-2, 20),
        (1e-3, 5),
        (1e-3, 20),
    ]
    assert baserate.evaluate is evaluate


@pytest.mark.parametrize(
    ("prevalence", "budget"),
    [
        (np.float64(1e-3), np.int64(20)),
        (np.float32(1e-3), 20),
        (1e-3, np.int32(20)),
        (np.array(1e-3), np.array(20)),
    ],
)
def test_evaluate_takes_numpy_scalars_as_single_settings(prevalence: Any, budget: Any) -> None:
    s = read_scores(MONITOR)
    (row,) = evaluate(s, prevalence=prevalence, budget=budget, reps=100)
    assert row == budget_table(s, [float(prevalence)], [float(budget)], reps=100)[0]
    assert type(row.prevalence) is float and type(row.budget_per_10k) is float


def test_evaluate_takes_numpy_arrays_and_rows_stay_json_ready() -> None:
    s = read_scores(MONITOR)
    rows = evaluate(s, prevalence=np.array([1e-2, 1e-3]), budget=np.array([5, 20]), reps=100)
    assert rows == evaluate(s, prevalence=[1e-2, 1e-3], budget=[5.0, 20.0], reps=100)
    assert all(type(r.budget_per_10k) is float for r in rows)
    json.dumps(jsonable([r.to_dict() for r in rows]), allow_nan=False)


@pytest.mark.parametrize(
    ("prevalence", "budget", "message"),
    [
        (1e-3, 0, "reviews per 10,000"),
        (1e-3, 20_000, "reviews per 10,000"),
        (0.0, 20, "prevalence"),
        (1.5, 20, "prevalence"),
        ([], 20, "at least one"),
    ],
)
def test_evaluate_rejects_invalid_settings(
    prevalence: object, budget: object, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        evaluate(MONITOR, prevalence=prevalence, budget=budget)  # type: ignore[arg-type]  # invalid on purpose


@pytest.mark.parametrize(
    ("prevalence", "budget", "name"),
    [
        ("0.001", 20, "prevalence"),
        (np.array("0.001"), 20, "prevalence"),
        (1e-3, None, "budget"),
        (1e-3, ["20"], "budget"),
    ],
)
def test_evaluate_rejects_settings_that_are_not_numbers(
    prevalence: object, budget: object, name: str
) -> None:
    with pytest.raises(TypeError, match=f"{name} must be a number or a sequence of numbers"):
        evaluate(MONITOR, prevalence=prevalence, budget=budget)  # type: ignore[arg-type]  # invalid on purpose


def test_public_names_of_card_and_scores() -> None:
    for module in (card, scores):
        assert all(hasattr(module, name) for name in module.__all__)
    assert "evaluate" in card.__all__ and "build_card" in card.__all__
    assert "fmt_prob" not in card.__all__ and "jsonable" not in card.__all__
    assert "read_scores" in scores.__all__ and "ScoreSet" in scores.__all__


def test_interval_prints_compactly() -> None:
    assert str(Interval(0.93, 0.436, 1.0, "composite", 0.05)) == "0.930 [0.436, 1.000]"
    assert str(Interval(0.0021, 0.0007, 0.0049, "cluster_cp", 0.05)) == "0.0021 [0.0007, 0.0049]"
    assert str(Interval(0.0, 0.0, 0.0, "cp", 0.05)) == "0.000 [0.000, 0.000]"
    iv = Interval(float(np.float64(0.5)), 0.25, 0.75, "x", 0.05)
    assert repr(iv).startswith("Interval(estimate=0.5")


def test_main_module_runs_in_process(monkeypatch: pytest.MonkeyPatch) -> None:
    import runpy

    monkeypatch.setattr(sys, "argv", ["baserate", "--version"])
    with pytest.raises(SystemExit) as exc:
        runpy.run_module("baserate", run_name="__main__")
    assert exc.value.code == 0


def test_the_sdist_ships_only_the_test_files_a_wheel_build_needs() -> None:
    # Most tests need the study's artifacts, tools, and demo output, which the source
    # distribution leaves out, so it ships none of them. It keeps the fixtures the wheel
    # force-includes, so a wheel still builds from the source distribution.
    import tomllib

    config = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    targets = config["tool"]["hatch"]["build"]["targets"]
    include = targets["sdist"]["include"]
    from_tests = [p for p in include if p == "/tests" or p.startswith("/tests/")]
    assert from_tests == [f"/{source}" for source in targets["wheel"]["force-include"]]
    assert from_tests == ["/tests/fixtures/armour"]
    assert {"/src", "/examples", "/LICENSE", "/README.md"} <= set(include)


def test_version_and_metadata_agree_across_files() -> None:
    import re
    import tomllib

    from baserate import _links

    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    citation = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    lock = (ROOT / "uv.lock").read_text(encoding="utf-8")
    cff_version = re.search(r"^version: (\S+)$", citation, re.M)
    locked = re.search(r'^name = "baserate"\nversion = "([^"]+)"', lock, re.M)
    assert cff_version is not None and locked is not None
    assert project["version"] == baserate.__version__ == cff_version.group(1) == locked.group(1)
    repository = re.search(r'^repository-code: "([^"]+)"$', citation, re.M)
    assert repository is not None
    assert project["urls"]["Repository"] == repository.group(1) == _links.REPOSITORY
    assert project["urls"]["Documentation"] == _links.USAGE
    family = re.search(r"family-names: (.+)$", citation, re.M)
    given = re.search(r"given-names: (.+)$", citation, re.M)
    assert family is not None and given is not None
    assert project["authors"] == [{"name": f"{given.group(1)} {family.group(1)}"}]
    for keyword in re.findall(r"^  - (.+)$", citation.split("keywords:")[1], re.M):
        assert keyword in project["keywords"]
    # the description promises only what the package computes
    assert "time to catch" not in project["description"]
    assert "Topic :: Scientific/Engineering" in project["classifiers"]
