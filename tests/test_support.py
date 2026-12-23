"""Tests for baserate.estimate.support: E0 support checks follow the design rule of prereg 0001.

Expected cells are read from the banked E0 summary (artifacts/e0/summary.json), never
typed in, so these tests check the library's matching rule against the study itself.
"""

from __future__ import annotations

import json
import warnings
from importlib import resources
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from baserate import _links
from baserate.estimate import (
    UnsupportedCellWarning,
    flag_rate_from_budget,
    recall_at_budget,
    support,
    support_build,
)

ROOT = Path(__file__).resolve().parents[1]
SUMMARY = ROOT / "artifacts" / "e0" / "summary.json"
E2 = ROOT / "artifacts" / "e2" / "results.json"


def _summary() -> dict[str, Any]:
    data: dict[str, Any] = json.loads(SUMMARY.read_text(encoding="utf-8"))
    return data


def _config() -> dict[str, Any]:
    return support_build.read_prereg_config(ROOT / _summary()["prereg"])


def _failing(estimator: str, design: str, prevalence: float, budget: float) -> tuple[str, ...]:
    """Failing cells of the banked summary at one grid point, in distribution order."""
    order = _config()["grid"]["score_distributions"]
    found = {
        c["score_distribution"]: c["id"]
        for c in _summary()["cells"]
        if c["estimator"] == estimator
        and c["sample_size"] == design
        and c["prevalence"] == prevalence
        and c["budget_per_10k"] == budget
        and not c["passes"]
    }
    return tuple(found[s] for s in order if s in found)


def _fake_grid(**overrides: Any) -> support.Grid:
    """A tiny v2 grid: one estimator, two unclustered designs, one clustered design."""
    data: dict[str, Any] = {
        "schema": support.SCHEMA,
        "source": "fake",
        "alpha": 0.05,
        "grid": {
            "estimators": ["budget_recall:plugin_cp"],
            "prevalences": [0.01, 0.001],
            "budgets_per_10k": [5, 20],
            "score_distributions": ["a", "b"],
        },
        "designs": {
            "small": {"neg_clusters": 100, "neg_cluster_size": 1, "n_pos": 20},
            "big": {"neg_clusters": 1000, "neg_cluster_size": 1, "n_pos": 50},
            "clus": {"neg_clusters": 100, "neg_cluster_size": 5, "n_pos": 50},
        },
        "cells": [{"id": "budget_recall:plugin_cp|b|small|p0.001|b20", "coverage": 0.5}],
    }
    data.update(overrides)
    return support.parse_grid(data)


# ------------------------------------------------------------ packaged data


def test_packaged_data_is_built_from_the_banked_e0_summary() -> None:
    packaged = json.loads(
        resources.files("baserate.estimate").joinpath(support.DATA_FILE).read_text("utf-8")
    )
    assert packaged == support_build.build_support_data(_summary(), _config())
    assert packaged["schema"] == support.SCHEMA
    assert packaged["source"] == "artifacts/e0/summary.json"


def test_packaged_cells_are_exactly_the_failing_cells() -> None:
    packaged = json.loads(
        resources.files("baserate.estimate").joinpath(support.DATA_FILE).read_text("utf-8")
    )
    failing = [c["id"] for c in _summary()["cells"] if not c["passes"]]
    assert [c["id"] for c in packaged["cells"]] == failing
    grid = support.load_grid()
    assert set(grid.failing) == set(failing)
    assert len(grid.designs) == len(_config()["designs"])


def test_builder_rejects_a_summary_from_another_config() -> None:
    config = _config()
    config["alpha"] = 0.1
    with pytest.raises(ValueError, match="prereg config"):
        support_build.build_support_data(_summary(), config)


def test_builder_rejects_an_incomplete_grid() -> None:
    summary = _summary()
    summary["cells"] = summary["cells"][:-1]
    with pytest.raises(ValueError, match="grid"):
        support_build.build_support_data(summary, _config())


def test_builder_rejects_a_mislabeled_cell() -> None:
    summary = _summary()
    summary["cells"][0] = {**summary["cells"][0], "id": "wrong"}
    with pytest.raises(ValueError, match="does not match"):
        support_build.build_support_data(summary, _config())


def test_read_prereg_config_needs_one_block(tmp_path: Path) -> None:
    path = tmp_path / "p.md"
    path.write_text("no block\n")
    with pytest.raises(ValueError, match="prereg-config"):
        support_build.read_prereg_config(path)


def test_main_checks_and_rewrites_the_packaged_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = tmp_path / "repo"
    (root / "artifacts" / "e0").mkdir(parents=True)
    (root / "prereg").mkdir()
    (root / "src" / "baserate" / "estimate").mkdir(parents=True)
    (root / "artifacts" / "e0" / "summary.json").write_bytes(SUMMARY.read_bytes())
    prereg = _summary()["prereg"]
    (root / prereg).write_bytes((ROOT / prereg).read_bytes())
    target = root / "src" / "baserate" / "estimate" / support.DATA_FILE
    assert support_build.main(["--root", str(root), "--check"]) == 1
    assert "out of date" in capsys.readouterr().out
    assert support_build.main(["--root", str(root)]) == 0
    assert "failing cells" in capsys.readouterr().out
    packaged = resources.files("baserate.estimate").joinpath(support.DATA_FILE)
    assert target.read_text(encoding="utf-8") == packaged.read_text("utf-8")
    assert support_build.main(["--root", str(root), "--check"]) == 0
    assert "up to date" in capsys.readouterr().out


def test_parse_grid_rejects_other_schemas() -> None:
    with pytest.raises(ValueError, match="schema"):
        support.parse_grid({"schema": "baserate-unsupported/1", "cells": []})


# ------------------------------------------------- the prereg 0001 matching rule


def test_a_call_relies_on_its_own_budget_not_a_failing_cell_elsewhere() -> None:
    # The old matcher snapped every dimension to the failing cells only, so a 20/10k
    # call at 2,000 benign and 100 violations cited a cell at 5/10k.
    for n_neg in (2000, 5000):
        loc = support.locate("composite", 1e-3, 0.002, n_neg, 100, False)
        assert loc is not None
        assert (loc.design, loc.prevalence, loc.budget_per_10k) == ("n2000_p100", 1e-3, 20)
        assert loc.failing == _failing("budget_recall:composite", "n2000_p100", 1e-3, 20)
        assert all("|b5" not in c for c in loc.cells)
    assert support.check("composite", 1e-3, 0.002, 2000, 100, False, emit=False) == ()


def test_no_false_alarm_at_an_exact_design() -> None:
    for prevalence, budget in ((1e-3, 5), (1e-4, 5), (1e-2, 100)):
        q = flag_rate_from_budget(budget)
        loc = support.locate("composite", prevalence, q, 20000, 500, False)
        assert loc is not None and loc.design == "n20000_p500"
        expected = _failing("budget_recall:composite", "n20000_p500", prevalence, budget)
        assert loc.failing == expected
        assert support.check("composite", prevalence, q, 20000, 500, False, emit=False) == expected


@pytest.mark.parametrize(
    ("method", "prevalence", "n_neg", "n_pos", "design"),
    [
        ("plugin_cp", 1e-4, 2000, 500, "n2000_p100"),
        ("plugin_cp", 1e-4, 3000, 400, "n2000_p100"),
        ("plugin_cp", 1e-4, 20000, 100, "n20000_p500"),
        ("cluster_bootstrap", 1e-3, 2000, 500, "n2000_p100"),
    ],
)
def test_off_design_samples_use_the_closest_design(
    method: str, prevalence: float, n_neg: int, n_pos: int, design: str
) -> None:
    loc = support.locate(method, prevalence, 5e-4, n_neg, n_pos, False)
    assert loc is not None and loc.design == design
    expected = _failing(f"budget_recall:{method}", design, prevalence, 5)
    assert expected, "the banked summary has failing cells at this point"
    assert loc.failing == expected


def test_every_grid_point_matches_the_banked_summary() -> None:
    config = _config()
    grid = config["grid"]
    for name, d in config["designs"].items():
        n_neg = int(d["neg_clusters"]) * int(d["neg_cluster_size"])
        clustered = int(d["neg_cluster_size"]) > 1
        for estimator in grid["estimators"]:
            metric, method = estimator.split(":", 1)
            for p in grid["prevalences"]:
                for b in grid["budgets_per_10k"]:
                    loc = support.locate(
                        method,
                        p,
                        flag_rate_from_budget(b),
                        n_neg,
                        int(d["n_pos"]),
                        clustered,
                        metric=metric,
                        n_neg_clusters=int(d["neg_clusters"]),
                    )
                    assert loc is not None and loc.design == name
                    assert loc.failing == _failing(estimator, name, p, b)
                    assert loc.notes == ()


def test_the_library_matches_the_cells_every_e2_estimate_relies_on() -> None:
    estimates = json.loads(E2.read_text(encoding="utf-8"))["estimates"]
    assert estimates
    for e in estimates:
        loc = support.locate(
            e["method"],
            e["prevalence"],
            flag_rate_from_budget(e["budget"]),
            e["n_neg"],
            e["n_pos"],
            e["clustered"],
        )
        assert loc is not None
        assert loc.cells == tuple(e["e0_cells"])


def test_only_the_design_rule_is_credited_to_prereg_0001() -> None:
    # The prereg matches prevalence and budget exactly and picks the design on a log
    # scale; snapping an off-grid prevalence or budget is the library's own extension.
    prereg = (ROOT / "prereg" / "0001-e0-statistical-engine.md").read_text(encoding="utf-8")
    assert "the same estimator, prevalence, and review budget" in " ".join(prereg.split())
    usage = (ROOT / "docs" / "USAGE.md").read_text(encoding="utf-8")
    for doc in (support.__doc__, support.locate.__doc__, usage):
        text = " ".join(str(doc).split())
        assert "own extension" in text
        assert "froze for E2: the nearest" not in text
        assert "froze for the main study: the nearest" not in text
    loc = support.locate("composite", 3e-3, flag_rate_from_budget(50), 2000, 100, False)
    assert loc is not None and (loc.prevalence, loc.budget_per_10k) == (1e-3, 100)
    assert loc.notes == ()  # between grid points: snapped, with no note


def test_samples_far_below_every_design_are_outside_e0() -> None:
    # 8 benign and 7 violation clusters (the example fixture): the old matcher said nothing
    found = support.check(
        "composite", 1e-3, 0.002, 138, 110, True, emit=False, n_neg_clusters=8, n_pos_clusters=7
    )
    assert support.OUTSIDE_BENIGN in found
    assert support.OUTSIDE_VIOLATIONS in found
    assert support.CLUSTERED_VIOLATIONS in found


def test_range_notes() -> None:
    def notes(prevalence: float, budget: float, **kw: Any) -> tuple[str, ...]:
        loc = support.locate("composite", prevalence, flag_rate_from_budget(budget), **kw)
        assert loc is not None
        return loc.notes

    base: dict[str, Any] = {"n_neg": 2000, "n_pos": 100, "clustered": False}
    assert notes(1e-3, 20, **base) == ()
    assert notes(3e-3, 50, **base) == ()  # between grid points, inside the range
    assert notes(1e-5, 20, **base) == (support.OUTSIDE_PREVALENCE,)
    assert notes(0.05, 20, **base) == (support.OUTSIDE_PREVALENCE,)
    assert notes(1e-3, 1, **base) == (support.OUTSIDE_BUDGET,)
    assert notes(1e-3, 200, **base) == (support.OUTSIDE_BUDGET,)
    assert notes(1e-3, 20, n_neg=999, n_pos=100, clustered=False) == (support.OUTSIDE_BENIGN,)
    assert notes(1e-3, 20, n_neg=1000, n_pos=50, clustered=False) == ()
    assert notes(1e-3, 20, n_neg=2000, n_pos=49, clustered=False) == (support.OUTSIDE_VIOLATIONS,)
    clustered = notes(1e-3, 20, n_neg=2000, n_pos=100, clustered=False, n_pos_clusters=80)
    assert clustered == (support.CLUSTERED_VIOLATIONS,)
    unknown = notes(1e-3, 20, n_neg=20000, n_pos=500, clustered=True)
    assert unknown == ()  # benign clusters unknown: no benign-run note
    assert notes(1e-3, 20, alpha=0.1, **base) == (support.OUTSIDE_ALPHA,)
    assert notes(1e-3, 20, alpha=0.05, **base) == ()


def test_outside_notes_are_the_notes_of_locate_and_a_zero_flag_rate_is_outside() -> None:
    base: dict[str, Any] = {"n_neg": 138, "n_pos": 110, "clustered": True}
    sizes: dict[str, Any] = {"n_neg_clusters": 8, "n_pos_clusters": 7}
    for prevalence, budget, alpha in [(1e-3, 20, 0.05), (1e-5, 1, 0.1), (0.05, 500, None)]:
        flag_rate = flag_rate_from_budget(budget)
        loc = support.locate("composite", prevalence, flag_rate, **base, **sizes, alpha=alpha)
        assert loc is not None
        assert support.outside_notes(prevalence, flag_rate, **base, **sizes, alpha=alpha) == (
            loc.notes
        )
    assert support.outside_notes(1e-3, 0.0, **base, **sizes) == (
        support.OUTSIDE_BUDGET,
        support.OUTSIDE_BENIGN,
        support.OUTSIDE_VIOLATIONS,
        support.CLUSTERED_VIOLATIONS,
    )
    assert support.outside_notes(1e-3, 0.0, 2000, 100, False) == (support.OUTSIDE_BUDGET,)
    with pytest.raises(ValueError, match="prevalence must be positive"):
        support.outside_notes(0.0, 0.002, 2000, 100, False)
    with pytest.raises(ValueError, match="flag rate must not be negative"):
        support.outside_notes(1e-3, -0.1, 2000, 100, False)


def test_note_text_states_what_e0_tested() -> None:
    config = _config()
    smallest = min(int(d["neg_clusters"]) for d in config["designs"].values())
    assert f"{smallest:,}" in support.note_text(support.OUTSIDE_BENIGN)
    fewest = min(int(d["n_pos"]) for d in config["designs"].values())
    assert f"{fewest:,}" in support.note_text(support.OUTSIDE_VIOLATIONS)
    for note in support.NOTES:
        assert support.note_text(note)
    with pytest.raises(ValueError, match="unknown"):
        support.note_text("nope")


def test_describe_cells_and_notes() -> None:
    cell = "budget_recall:composite|binormal_d3|n2000_p100|p0.001|b5"
    assert support.describe(cell, "composite") == f"composite under-covered in E0 cell {cell}"
    assert support.describe(support.WEIGHTED, "composite") == support.note_text(support.WEIGHTED)


def test_check_warns_once_per_cell_with_coverage_and_a_link() -> None:
    with pytest.warns(UnsupportedCellWarning) as record:
        found = support.check("plugin_cp", 1e-4, 5e-4, 2000, 100, False)
    assert found == _failing("budget_recall:plugin_cp", "n2000_p100", 1e-4, 5)
    messages = [str(w.message) for w in record]
    assert len(messages) == len(found)
    assert all("simulated coverage" in m and _links.UNSUPPORTED in m for m in messages)
    with pytest.warns(UnsupportedCellWarning, match="coverage is unknown"):
        support.check("composite", 1e-5, 0.002, 2000, 100, False)


def test_unknown_estimators_and_bad_inputs() -> None:
    assert support.locate("nope", 1e-3, 0.002, 2000, 100, False) is None
    assert support.check("nope", 1e-3, 0.002, 2000, 100, False) == ()
    with pytest.raises(ValueError, match="positive"):
        support.locate("composite", 0.0, 0.002, 2000, 100, False)
    with pytest.raises(ValueError, match="positive"):
        support.locate("composite", 1e-3, 0.002, 0, 100, False)


def test_fake_grid_matching(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(support, "load_grid", lambda: _fake_grid())
    loc = support.locate("plugin_cp", 0.002, 0.0015, 150, 30, False)
    assert loc is not None and loc.design == "small"
    assert loc.cells == (
        "budget_recall:plugin_cp|a|small|p0.001|b20",
        "budget_recall:plugin_cp|b|small|p0.001|b20",
    )
    assert loc.failing == ("budget_recall:plugin_cp|b|small|p0.001|b20",)
    clus = support.locate("plugin_cp", 0.002, 0.0015, 150, 30, True)
    assert clus is not None and clus.design == "clus" and clus.failing == ()
    nothing = _fake_grid(designs={"clus": {"neg_clusters": 9, "neg_cluster_size": 2, "n_pos": 5}})
    monkeypatch.setattr(support, "load_grid", lambda: nothing)
    assert support.locate("plugin_cp", 0.002, 0.0015, 150, 30, False) is None


def test_recall_at_budget_reports_outside_notes_with_cluster_counts() -> None:
    rng = np.random.default_rng(1)
    neg_c = np.repeat([f"n{i}" for i in range(40)], 3)
    pos_c = np.repeat([f"p{i}" for i in range(15)], 2)
    neg, pos = rng.normal(size=neg_c.size), rng.normal(2, 1, size=pos_c.size)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UnsupportedCellWarning)
        est = recall_at_budget(
            neg, pos, 1e-3, 0.002, "composite", neg_clusters=neg_c, pos_clusters=pos_c, reps=50
        )
    assert support.OUTSIDE_BENIGN in est.warnings
    assert support.OUTSIDE_VIOLATIONS in est.warnings
    assert support.CLUSTERED_VIOLATIONS in est.warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        quiet = recall_at_budget(neg, pos, 1e-3, 0.002, "composite", reps=50, warn=False)
    assert quiet.warnings == ()
