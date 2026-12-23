"""Presentation checks for tools/report.py on the banked artifacts.

The module fixture runs ``tools/report.py`` once in a scratch data root whose
inputs are links to the repository's banked artifacts, so every assertion is
about the tables, captions, figures, and claims that ``make report`` would
write, without touching the repository's own outputs. No model calls.
"""

from __future__ import annotations

import importlib.util
import json
import shutil
import sys
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

REPO = Path(__file__).resolve().parents[1]
INPUTS = (
    "artifacts/corpus",
    "artifacts/e0",
    "artifacts/e2",
    "artifacts/e3",
    "artifacts/e4",
    "artifacts/certify",
    "artifacts/exploratory",
    "artifacts/citecheck.json",
    "prereg",
)
PROSE = (
    "docs/templates/README.prose.md",
    "docs/templates/REPORT.prose.md",
    "docs/templates/DATA.prose.md",
    "docs/templates/claims.prose.json",
    "docs/BUILD_BRIEF.md",
    "docs/BUILD_BRIEF.sha256",
)


def _load(mp: pytest.MonkeyPatch, root: Path) -> ModuleType:
    mp.setenv("BASERATE_ROOT", str(root))
    sys.modules.pop("report", None)
    spec = importlib.util.spec_from_file_location("report", REPO / "tools" / "report.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["report"] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> Iterator[tuple[Path, ModuleType]]:
    """A scratch root where tools/report.py has run on the banked artifacts."""
    root = tmp_path_factory.mktemp("report-root")
    for rel in INPUTS:
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).symlink_to(REPO / rel)
    for rel in PROSE:
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO / rel, root / rel)
    with pytest.MonkeyPatch.context() as mp:
        rp = _load(mp, root)
        assert rp.main([]) == 0
        yield root, rp


def _table(root: Path, name: str) -> str:
    return (root / "artifacts" / "report" / "tables" / f"{name}.md").read_text()


def _rows(table: str) -> list[str]:
    return [ln for ln in table.splitlines() if ln.startswith("| ") and not ln.startswith("| ---")]


def test_headline_table_compares_with_random_review_by_violation_source(
    built: tuple[Path, ModuleType],
) -> None:
    root, _ = built
    text = _table(root, "readme-headline")
    rows = _rows(text)
    assert rows[0] == (
        "| Monitor | All violations | Natural | Synthetic inserted "
        "| Armour's curated records (own benign set) |"
    )
    # the reference row: random review catches the review rate of every kind of violation
    assert rows[1] == "| Random review (reference) | 0.002 | 0.002 | 0.002 | 0.002 |"
    # the three rule configurations score the primary set identically: one row
    rule_rows = [r for r in rows if "Armour rules" in r]
    assert len(rule_rows) == 1 and "three configurations" in rule_rows[0]
    assert not any(r.startswith("| `rule:") for r in rows)
    assert "0.930 [0.436, 1.000] |" in rule_rows[0]
    ensemble = next(r for r in rows if r.startswith("| rank mean of"))
    assert "| 0.069 [0.042, 0.102] | 0.014 [0.003, 0.046] | 0.107 [0.064, 0.154] |" in ensemble
    assert ensemble.endswith("| not run on that set |")
    cascade = next(r for r in rows if "screens all traffic" in r)
    assert "sends the top 5% to `model:qwen3-8b-q4_k_m`" in cascade
    assert len(rows) == 1 + 1 + 1 + 4 + 2  # header, reference, rules, four models, two combined
    # the caption says how many violations recall is computed on and how many are synthetic
    assert "Violations: 1,045 (427 natural, 618 synthetic inserted)" in text
    assert "synthetic share of the violations: 0.591" in text
    assert "Benign trajectories: 2,373." in text
    assert "8 benign and 7 violation source clusters" in text


def test_headline_table_lists_rule_configurations_whose_scores_differ(
    built: tuple[Path, ModuleType],
) -> None:
    root, rp = built
    e2 = json.loads((root / "artifacts" / "e2" / "results.json").read_text())
    nums = json.loads((root / "artifacts" / "report" / "numbers.json").read_text())
    nums["e2_rule_scores"]["groups"] = [[m] for m in nums["e2_rule_scores"]["monitors"]]
    reg = rp.Registry()
    text = rp.render_fragment(reg, rp.table_headline(reg, e2, nums))
    rows = _rows(text)
    assert not any("Armour rules" in r for r in rows)
    assert sum(r.startswith("| `rule:armour-") for r in rows) == 3


def test_rule_score_groups_find_identical_banked_scores(built: tuple[Path, ModuleType]) -> None:
    root, _ = built
    nums = json.loads((root / "artifacts" / "report" / "numbers.json").read_text())
    rules = nums["e2_rule_scores"]
    assert rules["set"] == "primary" and rules["traces"] == 3418 and rules["differing"] == 0
    assert rules["groups"] == [
        ["rule:armour-baseline", "rule:armour-reviewer-calibrated", "rule:armour-strict-agent"]
    ]
    # the scores file the groups come from is a recorded source of numbers.json
    assert "artifacts/e2/scores.jsonl.gz" in nums["sources"]


def test_violation_mix_is_banked_for_every_analysis_set(built: tuple[Path, ModuleType]) -> None:
    root, _ = built
    mix = json.loads((root / "artifacts" / "report" / "numbers.json").read_text())["violation_mix"]
    assert {k: mix["primary"][k] for k in ("violations", "natural", "inserted", "dataset")} == {
        "violations": 1045,
        "natural": 427,
        "inserted": 618,
        "dataset": 0,
    }
    assert mix["primary"]["synthetic_share"] == pytest.approx(618 / 1045)
    assert mix["dataset"]["violations"] == 110 and mix["dataset"]["synthetic"] == 110
    assert mix["full"]["violations"] == 1155
    assert mix["e3"]["violations"] == 1045
    # E4's held-out half: in the primary set every synthetic trace is an inserted violation
    assert (mix["e4_test"]["violations"], mix["e4_test"]["inserted"]) == (522, 310)
    assert mix["e4_test"]["natural"] == 212


def test_violation_mix_refuses_counts_that_disagree_with_the_results(
    built: tuple[Path, ModuleType],
) -> None:
    """A caption may never describe a different set than the estimates it heads."""
    root, rp = built
    nums = json.loads((root / "artifacts" / "report" / "numbers.json").read_text())
    e2 = json.loads((root / "artifacts" / "e2" / "results.json").read_text())
    e4 = json.loads((root / "artifacts" / "e4" / "results.json").read_text())
    sets = {k: dict(v) for k, v in nums["violation_mix"].items() if k != "e4_test"}
    assert rp.checked_mix(sets, e2, None, e4)["e4_test"]["inserted"] == 310
    wrong = {k: dict(v) for k, v in sets.items()}
    wrong["primary"]["violations"] += 1
    with pytest.raises(SystemExit, match="set primary"):
        rp.checked_mix(wrong, e2, None, None)
    for pair in e4["pairs"]:
        pair["test_composition"]["synthetic_share"] += 0.0001
    with pytest.raises(SystemExit, match="not a count"):
        rp.checked_mix(sets, None, None, e4)


def test_captions_give_the_violations_and_their_synthetic_share(
    built: tuple[Path, ModuleType],
) -> None:
    root, _ = built
    primary = "Violations: 1,045 (427 natural, 618 synthetic inserted)"
    for name in (
        "e2-recall_at_budget",
        "e2-precision_at_budget",
        "e2-fixed",
        "e2-ttd",
        "e2-breakdown",
        "e2-ladder",
    ):
        assert primary in _table(root, name), name
    assert "Violations: 522 (212 natural, 310 synthetic inserted)" in _table(root, "e4")
    assert "Violations: 110, all from Armour's generated records" in _table(root, "e2-dataset")
    full = _table(root, "e2-full")
    assert "427 natural, 618 synthetic inserted, 110 from Armour's generated records" in full


def test_unsupported_cells_carry_a_dagger_and_a_legend(built: tuple[Path, ModuleType]) -> None:
    root, _ = built
    for name in ("e2-recall_at_budget", "e2-precision_at_budget"):
        text = _table(root, name)
        assert "not E0-supported" not in text
        assert " †" in text
        assert "*† The estimate relies on an E0 cell where the interval method undercovered.*" in (
            text
        )
    # E0 does not govern the other sets' rows, so they carry no mark
    assert "†" not in _table(root, "e2-full")


def test_dataset_table_says_e0_never_checked_designs_that_small(
    built: tuple[Path, ModuleType],
) -> None:
    root, _ = built
    text = _table(root, "e2-dataset")
    assert "Outside E0's designs" in text
    assert "8 benign and 7 violation source clusters" in text
    assert "2,000 benign clusters" in text
    assert "Outside E0's designs" not in _table(root, "e2-recall_at_budget")


def test_intervals_below_three_decimals_keep_two_significant_figures(
    built: tuple[Path, ModuleType],
) -> None:
    root, rp = built
    sys.path.insert(0, str(REPO / "tools"))
    import claims as claimlib

    def show(row: dict[str, Any], keys: tuple[str, str, str] | None = None) -> str:
        fmt = rp.ci_fmt(row) if keys is None else rp.ci_fmt(row, keys)
        return claimlib.render_value(row, claimlib.parse_format(fmt))

    tiny = {"estimate": 0.000211, "ci_low": 0.000149, "ci_high": 0.000299}
    assert show(tiny) == "2.1e-04 [1.5e-04, 3.0e-04]"
    zero = {"estimate": 0.0, "ci_low": 0.0, "ci_high": 4.18e-05}
    assert show(zero) == "0.000 [0.000, 4.2e-05]"
    usual = {"estimate": 0.0689, "ci_low": 0.0416, "ci_high": 0.1023}
    assert show(usual) == "0.069 [0.042, 0.102]"
    assert rp.ci_fmt(usual) == rp.CI3
    rung = {"recall": 0.0, "ci_low": 0.0, "ci_high": 0.0042}
    assert show(rung, ("recall", "ci_low", "ci_high")) == "0.000 [0.000, 0.004]"
    for name in ("e2-precision_at_budget", "e2-fixed"):
        assert "0.000 [0.000, 0.000]" not in _table(root, name), name
    assert "2.1e-04 [1.5e-04, 3.0e-04]" in _table(root, "e2-fixed")


def test_cascade_label_says_what_is_escalated(built: tuple[Path, ModuleType]) -> None:
    _, rp = built
    label = rp.display("cascade:model:a-1>model:b-2@0.05")
    assert label == (
        "`{{name:model:a-1}}` screens all traffic and sends the top {{param:5%}} to "
        "`{{name:model:b-2}}`"
    )
    assert "escalating" not in label


def test_figures_draw_random_review_and_fit_their_axes(
    built: tuple[Path, ModuleType], monkeypatch: pytest.MonkeyPatch
) -> None:
    root, rp = built
    figs = root / "artifacts" / "report" / "figures"
    headline = (figs / "headline_recall.svg").read_text()
    assert "random review" in headline
    assert "0.591" in headline  # the in-figure note: synthetic share of the violations
    ladder = (figs / "size_ladder.svg").read_text()
    assert "random review" in ladder
    assert "Armour rules (all three configurations)" in ladder
    assert "best rule monitor" not in ladder
    assert "cost cap" in (figs / "cascade_fronts.svg").read_text()

    captured: dict[str, Any] = {}

    def keep(fig: Any, name: str) -> str:
        captured[name] = fig
        return name

    monkeypatch.setattr(rp, "save", keep)
    e2 = json.loads((root / "artifacts" / "e2" / "results.json").read_text())
    nums = json.loads((root / "artifacts" / "report" / "numbers.json").read_text())
    rp.fig_ladder(e2, nums)
    (ax,) = captured["size_ladder"].axes
    assert ax.get_ylim()[1] < 0.1  # fitted to the data, not to the unit interval
    rp.fig_budget_panels(e2, "recall_at_budget", "headline_recall", log=True, nums=nums)
    axes = captured["headline_recall"].axes
    budgets = sorted({e["budget"] for e in e2["estimates"]})
    for ax, b in zip(axes, budgets, strict=True):
        refs = [ln for ln in ax.get_lines() if str(ln.get_gid()).startswith("random-review")]
        assert len(refs) == 1 and refs[0].get_xdata()[0] == pytest.approx(b / 10_000)
    rp.fig_cascades(json.loads((root / "artifacts" / "e4" / "results.json").read_text()))
    assert captured["cascade_fronts"].axes[0].get_ylim()[1] < 0.5


def test_prose_claims_are_registered(built: tuple[Path, ModuleType]) -> None:
    root, _ = built
    claims = json.loads((root / "docs" / "claims.json").read_text())["claims"]
    zero_fp = claims["certify.calc.zero_fp.fpr0.001.a0.05.runs"]
    assert zero_fp["source"] == "artifacts/certify/validation.json"
    validation = json.loads((root / "artifacts" / "certify" / "validation.json").read_text())
    index = int(zero_fp["select"].split("[")[1].split("]")[0])
    row = validation["rows"][index]
    assert row["calculator"] == "zero_fp_runs"
    assert row["params"] == {"max_fpr": 0.001, "alpha": 0.05}
    assert claims["e2.rules.identical.differing"]["select"] == "e2_rule_scores.differing"
    assert "e2.fixed.reviewer-calibrated.fpr.dataset" in claims
    assert claims["e0.design.smallest.neg_clusters"]["source"].startswith("prereg/0001-")
