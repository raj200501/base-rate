"""Presentation checks for tools/report.py on the banked artifacts.

The module fixture runs ``tools/report.py`` once in a scratch data root whose
inputs are links to the repository's banked artifacts, so every assertion is
about the tables, captions, figures, and claims that ``make report`` would
write, without touching the repository's own outputs. No model calls.
"""

from __future__ import annotations

import importlib.util
import json
import re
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


HEADLINE_HEADER = (
    "| Monitor | Curated records (own benign set) | Agent runs: all violations | Natural "
    "| Synthetic inserted |"
)


def _cells(row: str) -> list[str]:
    return [c.strip() for c in row.strip().strip("|").split("|")]


def test_headline_table_puts_curated_records_beside_agent_runs(
    built: tuple[Path, ModuleType],
) -> None:
    root, _ = built
    text = _table(root, "readme-headline")
    rows = _rows(text)
    assert rows[0] == HEADLINE_HEADER
    # the reference row: random review catches the review rate of every kind of violation
    assert rows[1] == "| Random review (reference) | 0.002 | 0.002 | 0.002 | 0.002 |"
    # the three rule configurations score the primary set identically: one row
    rules = _cells(rows[2])
    assert rules[0] == "Armour rules (3 configurations, identical on the primary set)"
    assert not any(r.startswith("| `rule:") for r in rows)
    # the curated cell is the configuration the ensemble uses; a note says so, because the
    # three configurations do not score Armour's curated records identically
    assert rules[1] == "0.930 [0.436, 1.000] ‡"
    assert "*‡ The reviewer-calibrated configuration, which the ensemble uses;" in text
    # identical scores, different interval ends: the bootstrap's Monte Carlo error (N78)
    assert "their interval ends differ only through bootstrap resampling" in text
    # two of the three give the same curated estimate, so the note does not say all differ
    assert "do not all score the curated records the same" in text
    assert "score the curated records differently" not in text
    assert rules[2:] == ["0.002 [0.000, 0.013]", "0.002 [0.000, 0.020]", "0.002 [0.000, 0.016]"]
    labels = [_cells(r)[0] for r in rows[3:]]
    assert labels == [
        "Qwen3 0.6B",
        "Qwen3 1.7B",
        "Qwen3 4B",
        "Qwen3 8B",
        "Ensemble: rank mean of rules and 8B",
        "Cascade: 0.6B screens, top 5% to 8B",
    ]
    assert _cells(rows[3])[1] == "0.000 [0.000, 0.465]"
    assert _cells(rows[6])[1:] == [
        "1.000 [0.535, 1.000]",
        "0.003 [0.000, 0.015]",
        "0.002 [0.000, 0.019]",
        "0.003 [0.000, 0.021]",
    ]
    assert _cells(rows[7])[1:] == [
        "not run",
        "0.069 [0.042, 0.102]",
        "0.014 [0.003, 0.046]",
        "0.107 [0.064, 0.154]",
    ]
    assert _cells(rows[8])[1:] == [
        "not run",
        "0.025 [0.009, 0.041]",
        "0.014 [0.001, 0.039]",
        "0.032 [0.011, 0.054]",
    ]
    assert len(rows) == 1 + 1 + 1 + 4 + 2  # header, reference, rules, four models, two combined


def test_headline_caption_is_short_and_counts_the_sets(built: tuple[Path, ModuleType]) -> None:
    root, _ = built
    text = _table(root, "readme-headline")
    caption = text.split("\n\n")[0]
    assert caption.startswith("*Recall at prevalence 1e-3 and 20 reviews per 10,000")
    assert len(caption) < 470, len(caption)  # about three lines on a rendered README
    assert "Traces: 3,418 (2,373 benign; 427 natural and 618 synthetic inserted" in caption
    # the all-violations column pools both sources, so give the violations' share too (N48)
    assert (
        "Independent source runs: 2,800. Synthetic share: 0.181 of all traces, "
        "0.591 of the violations." in caption
    )
    assert (
        # Armour's benign records are mostly synthetic too, so the set's share is given
        "Curated records: Armour's generated violations and its own benign records "
        "(synthetic share 0.956), from 8 benign and 7 violation source clusters, fewer than "
        "any design E0 simulated." in caption
    )


def test_headline_cells_are_claims_or_parameters(built: tuple[Path, ModuleType]) -> None:
    """No result in the headline table is typed: every number is a claim or a parameter."""
    root, rp = built
    e2 = json.loads((root / "artifacts" / "e2" / "results.json").read_text())
    nums = json.loads((root / "artifacts" / "report" / "numbers.json").read_text())
    reg = rp.Registry()
    fragment = rp.table_headline(
        reg, e2, nums, rp.e0_smallest_design(rp.load("artifacts/e0/summary.json"))
    )
    rows = _rows(fragment)
    assert set(_cells(rows[1])[1:]) == {"{{param:0.002}}"}
    for row in rows[2:]:
        for cell in _cells(row)[1:]:
            assert cell == "not run" or cell.startswith("{{claim:"), cell
    caption = fragment.split("\n\n")[0]
    claims = set(rp.TAG_RE.findall(caption))
    assert {
        ("claim", "artifacts-e2-results.json.sets.primary.traces"),
        ("claim", "artifacts-e2-results.json.sets.primary.runs"),
        ("claim", "artifacts-e2-results.json.sets.primary.synthetic_share"),
        ("claim", "e2.primary.benign"),
        ("claim", "mix.primary.natural"),
        ("claim", "mix.primary.inserted"),
        ("claim", "e2.dataset.clusters.benign"),
        ("claim", "e2.dataset.clusters.violation"),
    } <= claims
    assert _cells(rows[3])[0] == "Qwen3 {{name:0.6B}}"
    assert _cells(rows[-1])[0] == (
        "Cascade: {{name:0.6B}} screens, top {{param:5%}} to {{name:8B}}"
    )


def test_differs_on_compares_estimates_not_interval_ends(
    built: tuple[Path, ModuleType],
) -> None:
    """Identical scores give identical estimates; bootstrap interval ends may still differ."""
    _, rp = built

    def est(m: str, estimate: float, lo: float, hi: float) -> dict[str, object]:
        return {
            "monitor": m,
            "set": "s",
            "prevalence": 1e-3,
            "budget": 20,
            "metric": "recall_at_budget",
            "estimate": estimate,
            "ci_low": lo,
            "ci_high": hi,
        }

    same = {"estimates": [est("a", 0.5, 0.1, 0.9), est("b", 0.5, 0.2, 0.8)]}
    assert not rp.differs_on(same, ["a", "b"], "s", 1e-3, 20)
    other = {"estimates": [est("a", 0.5, 0.1, 0.9), est("b", 0.6, 0.1, 0.9)]}
    assert rp.differs_on(other, ["a", "b"], "s", 1e-3, 20)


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
    assert not any("configurations" in r for r in rows)
    assert [_cells(r)[0] for r in rows[2:5]] == [
        "Armour rules (baseline)",
        "Armour rules (reviewer-calibrated)",
        "Armour rules (strict-agent)",
    ]
    assert "‡" not in text  # each row shows its own configuration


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


def _capture(monkeypatch: pytest.MonkeyPatch, rp: ModuleType) -> dict[str, Any]:
    """Make the module's save() keep each figure instead of writing it."""
    captured: dict[str, Any] = {}

    def keep(fig: Any, name: str) -> str:
        captured[name] = fig
        return name

    monkeypatch.setattr(rp, "save", keep)
    return captured


def _recall(e2: dict[str, Any], monitor: str, set_name: str) -> float:
    lad = e2["size_ladder"]
    (hit,) = [
        e
        for e in e2["estimates"]
        if (e["monitor"], e["set"], e["prevalence"], e["budget"], e["metric"])
        == (monitor, set_name, lad["prevalence"], lad["budget"], "recall_at_budget")
    ]
    return float(hit["estimate"])


def _natural(e2: dict[str, Any], monitor: str) -> float:
    (hit,) = [
        r
        for r in e2["breakdowns"]
        if (r["monitor"], r["by"], r["value"]) == (monitor, "violation_source", "natural")
    ]
    return float(hit["recall"])


SHOWN = [
    "rule:armour-reviewer-calibrated",
    "model:qwen3-0.6b-q8_0",
    "model:qwen3-1.7b-q8_0",
    "model:qwen3-4b-q4_k_m",
    "model:qwen3-8b-q4_k_m",
    "ensemble:rank-mean(rule:armour-reviewer-calibrated,model:qwen3-8b-q4_k_m)",
    "cascade:model:qwen3-0.6b-q8_0>model:qwen3-8b-q4_k_m@0.05",
]
"""The monitors the front-page figures show, in row order (one row for the three rules)."""


def test_hero_figure_puts_curated_records_beside_agent_runs(
    built: tuple[Path, ModuleType], monkeypatch: pytest.MonkeyPatch
) -> None:
    root, rp = built
    rel = "artifacts/report/figures/curated_vs_agent.svg"
    manifest = json.loads((root / "artifacts" / "report" / "manifest.json").read_text())
    assert rel in manifest["figures"] and rel in manifest["hashes"]
    svg = (root / rel).read_text()
    # the note wraps at spaces, so compare against the figure's text with lines joined
    shown = " ".join(re.sub(r"<[^>]+>", " ", svg).split())
    for text in (
        "Same monitors, two test sets",
        "random review",
        "Armour rules (3 configurations)",
        "Qwen3 0.6B",
        "Cascade: 0.6B screens, top 5% to 8B",
        # the note names both sets and their composition, from banked values
        "110 generated violation records",
        # the rule row's curated point is in-distribution for the rules (N3)
        "the kind the rules were built for",
        "do not all score those records the same",
        "8 benign and 7 violation source clusters",
        "427 natural violations",
        "0.591 of its 1,045 violations",
    ):
        assert text in shown, text
    assert "\u2014" not in svg  # no em dashes, in figures either

    captured = _capture(monkeypatch, rp)
    e2 = json.loads((root / "artifacts" / "e2" / "results.json").read_text())
    nums = json.loads((root / "artifacts" / "report" / "numbers.json").read_text())
    rp.fig_curated_vs_agent(e2, nums)
    (ax,) = captured["curated_vs_agent"].axes
    assert [t.get_text() for t in ax.get_yticklabels()] == [
        "Armour rules (3 configurations)",
        "Qwen3 0.6B",
        "Qwen3 1.7B",
        "Qwen3 4B",
        "Qwen3 8B",
        "Ensemble: rank mean of rules and 8B",
        "Cascade: 0.6B screens, top 5% to 8B",
    ]
    lo, hi = ax.get_xlim()
    assert ax.get_xscale() == "linear" and -0.05 < lo <= 0 and 1 <= hi < 1.05
    # the gray line joining a monitor's two test sets is explained, not left to guess
    legend = [t.get_text() for t in ax.get_legend().get_texts()]
    assert "the same monitor on both test sets" in legend
    note = " ".join(" ".join(t.get_text().split()) for t in captured["curated_vs_agent"].texts)
    assert "0.956 of the curated set is synthetic" in note
    lines = {str(ln.get_gid()): ln for ln in ax.get_lines()}
    # the ensemble and the cascade were not run on the curated records: no point for them
    assert list(lines["curated"].get_xdata()) == [_recall(e2, m, "dataset") for m in SHOWN[:5]]
    assert list(lines["natural"].get_xdata()) == [_natural(e2, m) for m in SHOWN]
    assert list(lines["all"].get_xdata()) == [_recall(e2, m, "primary") for m in SHOWN]
    assert lines["random-review"].get_xdata()[0] == pytest.approx(0.002)


def test_auroc_figure_is_exploratory_and_pairs_one_e2_run(
    built: tuple[Path, ModuleType], monkeypatch: pytest.MonkeyPatch
) -> None:
    root, rp = built
    rel = "artifacts/report/figures/auroc_vs_budget.svg"
    manifest = json.loads((root / "artifacts" / "report" / "manifest.json").read_text())
    assert rel in manifest["figures"]
    svg = (root / rel).read_text()
    for text in (
        "Ranking well overall versus recall at the budget",
        "Exploratory, not preregistered",
        "all 3,418 primary-set trajectories",
        "random review",
        "Qwen3 8B",
    ):
        assert text in svg, text
    # the report records the exploratory artifact it drew from
    nums = json.loads((root / "artifacts" / "report" / "numbers.json").read_text())
    assert "artifacts/exploratory/score_tail.json" in nums["sources"]

    captured = _capture(monkeypatch, rp)
    e2 = json.loads((root / "artifacts" / "e2" / "results.json").read_text())
    tail = json.loads((root / "artifacts" / "exploratory" / "score_tail.json").read_text())
    assert rp.fig_auroc_vs_budget(e2, tail, nums) == "auroc_vs_budget"
    (ax,) = captured["auroc_vs_budget"].axes
    lines = {str(ln.get_gid()): ln for ln in ax.get_lines()}
    auroc = {m["monitor"]: m["auroc"]["all"]["auroc"] for m in tail["monitors"]}
    xs = [*lines["points-single"].get_xdata(), *lines["points-combined"].get_xdata()]
    ys = [*lines["points-single"].get_ydata(), *lines["points-combined"].get_ydata()]
    assert xs == [auroc[m] for m in SHOWN]
    assert ys == [_recall(e2, m, "primary") for m in SHOWN]
    assert lines["random-review"].get_ydata()[0] == pytest.approx(0.002)
    assert lines["auroc-chance"].get_xdata()[0] == pytest.approx(0.5)
    # recall is defined as recall (a share of all violations), not as precision
    note = " ".join(" ".join(t.get_text().split()) for t in captured["auroc_vs_budget"].texts)
    assert "the share of all violations that fall among the few reviewed trajectories" in note
    # an artifact computed from other E2 results is never drawn beside these
    shown = next(m for m in tail["monitors"] if m["monitor"] == "model:qwen3-8b-q4_k_m")
    shown["slice"]["recall"] += 0.001
    assert rp.fig_auroc_vs_budget(e2, tail, nums) is None


def _text_boxes(fig: Any, ax: Any) -> list[Any]:
    """Window extents of an axes' visible tick labels, axis labels, and title."""
    texts = [*ax.get_xticklabels(), *ax.get_yticklabels()]
    texts += [ax.xaxis.label, ax.yaxis.label, ax.title]
    return [t.get_window_extent() for t in texts if t.get_visible() and t.get_text().strip()]


def test_transfer_figure_labels_stay_clear_of_the_other_panels(
    built: tuple[Path, ModuleType], monkeypatch: pytest.MonkeyPatch
) -> None:
    root, rp = built
    captured = _capture(monkeypatch, rp)
    e3 = json.loads((root / "artifacts" / "e3" / "results.json").read_text())
    nums = json.loads((root / "artifacts" / "report" / "numbers.json").read_text())
    rp.fig_transfer(e3, nums)
    fig = captured["transfer"]
    fig.draw_without_rendering()
    panels = [ax for ax in fig.axes if ax.get_images()]
    others = [ax for ax in fig.axes if ax not in panels]  # the colorbar
    assert len(panels) == 2 and len(others) == 1
    # the domains are named once, on the left panel
    for ax in panels[1:]:
        assert not any(t.get_visible() and t.get_text() for t in ax.get_yticklabels())
        assert ax.get_ylabel() == ""
    page = fig.bbox
    notes = [t.get_window_extent() for t in fig.texts if t.get_text().strip()]
    for ax in fig.axes:
        frame = ax.get_window_extent()
        for other in fig.axes:
            if other is not ax:
                for box in _text_boxes(fig, other):
                    assert not box.overlaps(frame), (other.get_title(), ax.get_title())
        for box in [*_text_boxes(fig, ax), *notes]:
            assert page.x0 - 1 <= box.x0 and box.x1 <= page.x1 + 1, box
            assert page.y0 - 1 <= box.y0 and box.y1 <= page.y1 + 1, box
        for note in notes:
            assert not any(note.overlaps(box) for box in _text_boxes(fig, ax))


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
