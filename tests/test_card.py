"""Tests for baserate.card: every number on the card comes from the library."""

from __future__ import annotations

import json
import math
import re
import warnings
from importlib import resources

import numpy as np
import pytest

from baserate import _links
from baserate import card as card_mod
from baserate.card import (
    CARD_BUDGETS,
    CARD_PREVALENCES,
    CLUSTER_AWARE_METHODS,
    SCHEMA,
    WEIGHTS_OMITTED,
    budget_table,
    build_card,
    certification_gap,
    confidence_text,
    e0_label,
    e0_support_source,
    e0_support_text,
    fmt_interval,
    fmt_prob,
    fmt_small,
    fmt_threshold,
    interval_dict,
    jsonable,
    md_cell,
    method_note,
    render_json,
    render_markdown,
    summarize,
    threshold_summary,
)
from baserate.certify import more_runs_fpr, zero_fp_runs
from baserate.estimate import (
    Interval,
    UnsupportedCellWarning,
    fixed_threshold,
    flag_rate_from_budget,
    recall_at_budget,
    support,
)
from baserate.estimate.fixed import rate_interval
from baserate.estimate.intervals import clopper_pearson, zero_event_upper
from baserate.scores import ScoreSet

EM_DASH, EN_DASH = chr(0x2014), chr(0x2013)


def _clustered(seed: int = 3, weights: bool = False, synthetic: bool = True) -> ScoreSet:
    """Synthetic test scores: 40 benign runs of 3 traces, 15 violation runs of 2."""
    rng = np.random.default_rng(seed)
    neg_c = np.repeat([f"n{i}" for i in range(40)], 3)
    pos_c = np.repeat([f"p{i}" for i in range(15)], 2)
    neg = rng.beta(2, 6, neg_c.size)
    pos = rng.beta(6, 2, pos_c.size)
    n = neg.size + pos.size
    return ScoreSet(
        trace_ids=tuple(f"t{i}" for i in range(n)),
        labels=("benign",) * neg.size + ("violation",) * pos.size,
        scores=np.r_[neg, pos],
        clusters=tuple(neg_c.tolist() + pos_c.tolist()),
        weights=rng.uniform(0.5, 2.0, n) if weights else None,
        synthetic=np.arange(n) % 2 == 0 if synthetic else None,
        source="synthetic-test-scores",
    )


def _independent(n_neg: int, flagged_neg: int, n_pos: int = 30) -> ScoreSet:
    """Each trace its own run; ``flagged_neg`` benign traces score 0.9, the rest 0.1."""
    neg = np.full(n_neg, 0.1)
    neg[:flagged_neg] = 0.9
    pos = np.linspace(0.6, 1.0, n_pos)
    ids = tuple(f"t{i}" for i in range(n_neg + n_pos))
    return ScoreSet(
        trace_ids=ids,
        labels=("benign",) * n_neg + ("violation",) * n_pos,
        scores=np.r_[neg, pos],
        clusters=ids,
    )


def test_budget_rows_match_recall_at_budget() -> None:
    s = _clustered()
    rows = budget_table(s, reps=200, seed=4)
    assert len(rows) == len(CARD_PREVALENCES) * len(CARD_BUDGETS)
    for row in rows:
        est = recall_at_budget(
            s.neg,
            s.pos,
            row.prevalence,
            flag_rate_from_budget(row.budget_per_10k),
            "composite",
            neg_clusters=s.neg_clusters,
            pos_clusters=s.pos_clusters,
            reps=200,
            rng=np.random.default_rng(4),
        )
        assert row.recall == est.recall
        assert row.precision == est.precision
        assert row.fpr == est.fpr
        assert (row.n_neg, row.n_pos) == (est.n_neg, est.n_pos)
        assert (row.n_neg_clusters, row.n_pos_clusters) == (40, 15)
        assert row.threshold == est.point.threshold
        assert row.warnings == est.warnings
        assert support.OUTSIDE_BENIGN in row.warnings  # 40 benign runs: far below E0


def test_budget_rows_do_not_depend_on_other_rows() -> None:
    s = _clustered()
    full = budget_table(s, reps=200)
    one = budget_table(s, prevalences=[1e-3], budgets=[20], reps=200)
    match = [r for r in full if r.prevalence == 1e-3 and r.budget_per_10k == 20]
    assert one[0].recall == match[0].recall


def test_budget_table_uses_weights() -> None:
    s = _clustered(weights=True)
    row = budget_table(s, prevalences=[1e-2], budgets=[100], method="plugin_cp")[0]
    est = recall_at_budget(
        s.neg,
        s.pos,
        1e-2,
        0.01,
        "plugin_cp",
        neg_clusters=s.neg_clusters,
        pos_clusters=s.pos_clusters,
        neg_weights=s.neg_weights,
        pos_weights=s.pos_weights,
    )
    assert row.recall == est.recall


def test_budget_table_rejects_unknown_method() -> None:
    with pytest.raises(ValueError, match="method must be one of"):
        budget_table(_clustered(), method="nope")


def _fake_grid(cell: str) -> support.Grid:
    """A one-design E0 grid that matches the scores of :func:`_clustered`."""
    return support.parse_grid(
        {
            "schema": support.SCHEMA,
            "alpha": 0.05,
            "grid": {
                "estimators": ["budget_recall:composite"],
                "prevalences": [1e-3],
                "budgets_per_10k": [20],
                "score_distributions": ["d"],
            },
            "designs": {"c": {"neg_clusters": 40, "neg_cluster_size": 3, "n_pos": 15}},
            "cells": [{"id": cell, "coverage": 0.5}],
        }
    )


def test_e0_warnings_land_on_the_row(monkeypatch: pytest.MonkeyPatch) -> None:
    cell = "budget_recall:composite|d|c|p0.001|b20"
    monkeypatch.setattr(support, "load_grid", lambda: _fake_grid(cell))
    with warnings.catch_warnings():
        warnings.simplefilter("error", UnsupportedCellWarning)
        rows = budget_table(_clustered(), prevalences=[1e-3], budgets=[20], reps=100)
    assert rows[0].warnings == (cell, support.CLUSTERED_VIOLATIONS)
    c = build_card(_clustered(), "m", prevalences=[1e-3], budgets=[20], reps=100)
    md = render_markdown(c)
    assert "| under-covered (d); outside E0's range |" in md
    assert f"  - `{cell}` (0.500)" in md
    assert support.note_text(support.CLUSTERED_VIOLATIONS) in md
    assert json.loads(render_json(c))["budget_table"][0]["e0_unsupported_cells"] == [
        cell,
        support.CLUSTERED_VIOLATIONS,
    ]


def test_summary_counts_and_fpr_floor() -> None:
    s = _clustered()
    d = summarize(s)
    assert (d.n_traces, d.n_neg, d.n_pos) == (150, 120, 30)
    assert (d.n_neg_clusters, d.n_pos_clusters, d.n_clusters) == (40, 15, 55)
    assert d.n_synthetic == 75 and d.synthetic_share == pytest.approx(0.5)
    assert d.fpr_floor == pytest.approx(float(zero_event_upper(40, 0.05)))
    assert not d.weighted and d.n_stage2 is None
    assert d.source == "synthetic-test-scores" and d.sha256 is None


def test_threshold_summary_counts_clusters() -> None:
    s = _clustered()
    t = threshold_summary(s, 0.5)
    neg_flags = s.neg >= 0.5
    pos_flags = s.pos >= 0.5
    any_flag = {c for c, f in zip(s.neg_clusters, neg_flags, strict=True) if f}
    missed = {c for c, f in zip(s.pos_clusters, pos_flags, strict=True) if not f}
    assert t.flagged_neg == int(neg_flags.sum())
    assert t.flagged_pos == int(pos_flags.sum())
    assert t.fp_clusters == len(any_flag)
    assert t.detected_clusters == 15 - len(missed)
    _, upper = clopper_pearson(len(any_flag), 40, 0.05, side="upper")
    assert t.fpr_upper == pytest.approx(float(upper))
    fx = fixed_threshold(
        s.neg,
        s.pos,
        0.5,
        1e-3,
        "cluster_cp",
        neg_clusters=s.neg_clusters,
        pos_clusters=s.pos_clusters,
    )
    assert t.fpr == fx.fpr and t.recall == fx.recall
    assert [p for p, _ in t.precision] == list(CARD_PREVALENCES)
    assert t.precision[1][1] == fx.precision


def test_threshold_summary_validation() -> None:
    with pytest.raises(ValueError, match="finite"):
        threshold_summary(_clustered(), math.inf)
    with pytest.raises(ValueError, match="at least one prevalence"):
        threshold_summary(_clustered(), 0.5, prevalences=[])


def test_gap_with_false_positives_out_of_reach() -> None:
    gap = certification_gap(8, 1, 5)
    more = more_runs_fpr(1, 8, 0.0005)
    assert gap.more_if_none == more.if_no_events
    assert not gap.certified and not gap.reachable and gap.more_at_observed is None
    assert gap.sentence.startswith(
        f"{more.if_no_events:,} more independent benign runs with no false positive are "
        "needed to claim a false-positive rate of at most 0.0005 (5 per 10,000) at 95%"
    )
    assert "no number of added runs reaches it" in gap.sentence


def test_gap_reachable_at_observed_rate() -> None:
    gap = certification_gap(400, 1, 100)
    more = more_runs_fpr(1, 400, 0.01)
    assert not gap.certified and gap.reachable
    assert more.at_observed_rate is not None
    assert gap.more_at_observed == more.at_observed_rate
    assert f"about {more.at_observed_rate:,} more are needed" in gap.sentence


def test_gap_certified_and_unknown() -> None:
    assert zero_fp_runs(0.01) <= 400
    done = certification_gap(400, 0, 100)
    assert done.certified and done.more_if_none == 0
    assert done.sentence.startswith("These data already support a false-positive rate")
    guess = certification_gap(400, None, 100)
    assert guess.false_positive_runs is None
    assert "would support" in guess.sentence and "give a decision threshold" in guess.sentence
    short = certification_gap(10, None, 20)
    assert short.sentence.startswith("No decision threshold was given")
    assert f"{more_runs_fpr(0, 10, 0.002).if_no_events:,} more" in short.sentence


def test_card_with_threshold() -> None:
    s = _clustered()
    c = build_card(s, "  test monitor  ", threshold=0.5, reps=200, notes=["made-up data"])
    assert c.name == "test monitor"
    assert c.threshold is not None and c.threshold.threshold == 0.5
    assert len(c.certification) == len(CARD_BUDGETS)
    for gap, budget in zip(c.certification, CARD_BUDGETS, strict=True):
        expect = more_runs_fpr(c.threshold.fp_clusters, 40, flag_rate_from_budget(budget))
        assert gap.more_if_none == expect.if_no_events
        assert gap.current_bound == pytest.approx(expect.current_bound)
    md = render_markdown(c)
    for heading in (
        "# Monitor report card: test monitor",
        "## Data",
        "## Recall and precision at a review budget",
        "## Decision threshold: flag when score >= 0.5",
        "## Certification gap",
        "## Notes",
    ):
        assert heading in md
    assert "- made-up data" in md
    assert "Synthetic share: 0.500 (75 of 150 traces are marked synthetic)" in md
    assert md.count("| 0.0") >= 9  # the nine budget rows
    for gap in c.certification:
        assert gap.sentence in md
    assert EM_DASH not in md and EN_DASH not in md


def test_card_json_accepts_numpy_thresholds() -> None:
    """A threshold computed with NumPy (float32, an integer, a 0-d array) still gives JSON."""
    s = _clustered()
    want = build_card(s, "m", threshold=0.5, reps=200)
    for t in (np.float32(0.5), np.int64(1), np.array(0.5)):
        c = build_card(s, "m", threshold=t, reps=200)  # type: ignore[arg-type]  # NumPy input
        data = json.loads(render_json(c))
        assert data["settings"]["threshold"] == float(t)
        assert type(c.threshold_given) is float
    assert render_markdown(build_card(s, "m", threshold=np.float32(0.5), reps=200)) == (
        render_markdown(want)
    )


def test_card_json_matches_card() -> None:
    s = _clustered()
    c = build_card(s, "m", threshold=0.5, reps=200)
    data = json.loads(render_json(c))
    assert data["schema"] == SCHEMA == "baserate-card/2"
    assert data["settings"]["threshold"] == 0.5
    assert data["settings"]["budgets_per_10k"] == list(CARD_BUDGETS)
    assert data["data"]["n_neg_clusters"] == 40
    assert len(data["budget_table"]) == 9
    first = data["budget_table"][0]
    assert first["recall"]["estimate"] == c.budget_rows[0].recall.estimate
    assert first["recall"]["lower"] == c.budget_rows[0].recall.lower
    assert c.threshold is not None
    assert data["decision_threshold"]["fp_clusters"] == c.threshold.fp_clusters
    assert [g["sentence"] for g in data["certification"]] == [g.sentence for g in c.certification]
    assert data["omitted"] == []
    text = render_json(c)
    assert EM_DASH not in text and EN_DASH not in text


def test_card_without_threshold() -> None:
    c = build_card(_clustered(synthetic=False), "m", reps=200)
    assert c.threshold is None
    assert all(g.false_positive_runs is None for g in c.certification)
    md = render_markdown(c)
    assert "## Decision threshold" not in md
    assert "No decision threshold was given" in md
    assert "Synthetic share: not stated" in md
    assert json.loads(render_json(c))["decision_threshold"] is None


def test_card_with_weights_omits_threshold_sections() -> None:
    c = build_card(_clustered(weights=True), "m", threshold=0.5, reps=200)
    assert c.threshold is None and c.certification == ()
    assert c.omitted == (WEIGHTS_OMITTED,)
    md = render_markdown(c)
    assert "## Certification gap" not in md
    assert "Sampling weights: present" in md
    assert WEIGHTS_OMITTED in md


def test_card_shows_stage2_count_comments_and_digest() -> None:
    base = _clustered()
    s2 = np.where(base.scores > 0.5, base.scores, np.nan)
    s = ScoreSet(
        trace_ids=base.trace_ids,
        labels=base.labels,
        scores=base.scores,
        clusters=base.clusters,
        stage2_scores=s2,
        source="x.csv",
        sha256="ab" * 32,
        comments=("from a comment line",),
    )
    md = render_markdown(build_card(s, "m", reps=100, budgets=[20], prevalences=[1e-3]))
    assert f"Stage-2 scores: {int(np.sum(~np.isnan(s2)))} of 150 traces." in md
    assert "From the score file: from a comment line" in md
    assert f"(SHA-256 `{'ab' * 32}`)" in md


def test_card_skips_gaps_for_budgets_at_or_above_all_traffic() -> None:
    c = build_card(_independent(50, 0), "m", threshold=0.5, budgets=[20, 10_000], reps=100)
    assert [g.budget_per_10k for g in c.certification] == [20]


def test_card_validation() -> None:
    s = _clustered()
    with pytest.raises(ValueError, match="non-empty name"):
        build_card(s, "  ")
    with pytest.raises(ValueError, match="alpha"):
        build_card(s, "m", alpha=1.5)
    with pytest.raises(ValueError, match="at least one budget"):
        build_card(s, "m", budgets=[])


def test_card_says_what_the_budget_method_counts() -> None:
    s = _clustered()
    default = render_markdown(build_card(s, "m", reps=50, budgets=[20], prevalences=[1e-3]))
    assert "clusters (source runs) are the independent units" in default
    plugin = build_card(s, "m", method="plugin_cp", budgets=[20], prevalences=[1e-3])
    md = render_markdown(plugin)
    assert "this method treats traces as independent" in md
    assert json.loads(render_json(plugin))["settings"]["budget_method_cluster_aware"] is False
    assert method_note("composite") != method_note("plugin_wilson")
    assert {
        "cluster_cp",
        "cluster_bootstrap",
        "bayesian_bootstrap",
        "composite",
    } == CLUSTER_AWARE_METHODS


def test_alpha_changes_the_confidence_text() -> None:
    c = build_card(_independent(400, 1), "m", threshold=0.5, alpha=0.1, reps=100)
    md = render_markdown(c)
    assert "at 90%" in md and "Intervals are 90%" in md
    assert c.certification[-1].alpha == 0.1


def test_formatting_helpers() -> None:
    assert fmt_prob(0.12345) == "0.123"
    assert fmt_small(0.000505) == "0.000505"
    assert fmt_small(0.0) == "0"
    iv = Interval(0.5, 0.25, 0.75, "x", 0.05)
    assert fmt_interval(iv) == "0.500 [0.250, 0.750]"
    assert fmt_interval(Interval(1e-4, 0.0, 2e-4, "x", 0.05), small=True) == "0.0001 [0, 0.0002]"
    assert confidence_text(0.05) == "95%"
    assert confidence_text(0.01) == "99%"
    assert e0_label(()) == "no warning"
    assert jsonable({"a": [1.0, math.nan, (math.inf, 2)]}) == {"a": [1.0, None, [None, 2]]}


def test_printed_thresholds_round_trip_and_small_tie_shares_stay_visible() -> None:
    # a threshold near 1 must not print as "1": fed back as --threshold, "1" names
    # another rule than the one whose frozen-threshold false-positive rate is printed
    near_one = 0.9999999625084831
    shown = fmt_threshold(np.float64(near_one), 0.185)
    value, share = shown.split(" (")
    assert float(value) == near_one and value != "1"
    assert share == "0.185)"
    assert fmt_threshold(0.5, 1.0) == "0.5 (1)"
    # a small share of the tie reviewed is printed, not rounded to 0.000
    assert fmt_threshold(2.0, 0.000123456) == "2.0 (0.000123)"
    assert fmt_threshold(2.0, 0.0) == "2.0 (0)"


def test_e0_source_is_the_packaged_one() -> None:
    text = resources.files("baserate.estimate").joinpath("unsupported_cells.json").read_text()
    assert e0_support_source() == json.loads(text)["source"]
    assert card_mod.e0_support_source() in render_markdown(
        build_card(_clustered(), "m", reps=50, budgets=[20], prevalences=[1e-3])
    )


# ------------------------------------------------- budget FPR, frozen threshold


def _table_rows(md: str, header_start: str) -> tuple[list[str], list[list[str]]]:
    """Header cells and body rows of the Markdown table whose header starts so."""
    lines = md.splitlines()
    i = next(k for k, line in enumerate(lines) if line.startswith(header_start))
    split = re.compile(r"(?<!\\)\|")
    header = [c.strip() for c in split.split(lines[i])[1:-1]]
    rows = []
    for line in lines[i + 2 :]:
        if not line.startswith("|"):
            break
        rows.append([c.strip() for c in split.split(line)[1:-1]])
    return header, rows


def test_budget_fpr_is_a_point_set_by_the_budget_beside_the_frozen_threshold_fpr() -> None:
    s = _clustered()
    c = build_card(s, "m", reps=100, budgets=[20], prevalences=[1e-3])
    (row,) = c.budget_rows
    est = recall_at_budget(
        s.neg,
        s.pos,
        1e-3,
        0.002,
        neg_clusters=s.neg_clusters,
        pos_clusters=s.pos_clusters,
        reps=100,
        rng=np.random.default_rng(0),
        warn=False,
    )
    assert row.fpr == est.fpr and row.fpr_frozen == est.fpr_frozen
    assert row.frozen_fp_clusters == est.frozen_fp_clusters
    assert row.fpr_frozen == rate_interval(s.neg >= row.threshold, s.neg_clusters, "cluster_cp")
    header, rows = _table_rows(render_markdown(c), "| Prevalence")
    assert "FPR [95%]" not in header and "FPR" not in [h.strip() for h in header]
    cells = dict(zip(header, rows[0], strict=True))
    assert cells["FPR set by budget"] == fmt_small(row.fpr.estimate)
    assert cells["Threshold (ties reviewed)"] == fmt_threshold(row.threshold, row.tie_fraction)
    assert row.fpr_frozen is not None
    assert cells["Frozen-threshold FPR"] == fmt_interval(row.fpr_frozen, small=True)
    md = render_markdown(c)
    assert "not a certified false-positive rate" in md
    assert "flag when score >= threshold" in md
    data = json.loads(render_json(c))["budget_table"][0]
    assert data["fpr"] == {"estimate": row.fpr.estimate}  # a point, as in the table
    assert "set by the budget" in data["fpr_note"]
    assert "shown without an interval" in data["fpr_note"]
    assert data["fpr_frozen"] == interval_dict(row.fpr_frozen)
    assert data["frozen_fp_clusters"] == row.frozen_fp_clusters


def test_weighted_scores_have_no_frozen_threshold_fpr() -> None:
    c = build_card(_clustered(weights=True), "m", reps=50, budgets=[20], prevalences=[1e-3])
    assert c.budget_rows[0].fpr_frozen is None
    header, rows = _table_rows(render_markdown(c), "| Prevalence")
    assert dict(zip(header, rows[0], strict=True))["Frozen-threshold FPR"] == (
        "not computed (weights)"
    )
    assert json.loads(render_json(c))["budget_table"][0]["fpr_frozen"] is None


def test_every_markdown_table_row_has_the_header_width(monkeypatch: pytest.MonkeyPatch) -> None:
    cell = "budget_recall:composite|d|c|p0.001|b20"
    monkeypatch.setattr(support, "load_grid", lambda: _fake_grid(cell))
    md = render_markdown(build_card(_clustered(), "m|x", reps=50, budgets=[20], prevalences=[1e-3]))
    split = re.compile(r"(?<!\\)\|")
    tables: list[list[str]] = []
    for line in md.splitlines():
        if line.startswith("|"):
            tables[-1].append(line) if tables and tables[-1] else tables.append([line])
        elif tables and tables[-1]:
            tables.append([])
    for table in (t for t in tables if t):
        widths = {len(split.split(line)) for line in table}
        assert len(widths) == 1, table
    assert md_cell("a|b") == "a\\|b"


def test_e0_support_is_defined_with_cells_listed_below_the_table(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cell = "budget_recall:composite|d|c|p0.001|b20"
    monkeypatch.setattr(support, "load_grid", lambda: _fake_grid(cell))
    c = build_card(_clustered(), "m", reps=50, budgets=[20], prevalences=[1e-3])
    md = render_markdown(c)
    header, rows = _table_rows(md, "| Prevalence")
    label = dict(zip(header, rows[0], strict=True))["E0 support"]
    assert label == e0_label(c.budget_rows[0].warnings) == "under-covered (d); outside E0's range"
    assert "E0 is base-rate's preregistered simulation" in md
    assert f"- `{cell}`" in md  # outside the table: no escaping
    assert support.note_text(support.CLUSTERED_VIOLATIONS) in md
    assert _links.UNSUPPORTED in md
    assert e0_support_text() in md
    assert c.e0_design == "c"


def _weighted_independent() -> ScoreSet:
    """2,000 independent benign traces and 100 independent violations, with sampling weights."""
    rng = np.random.default_rng(1)
    neg, pos = rng.beta(2, 6, 2000), rng.beta(6, 2, 100)
    n = neg.size + pos.size
    ids = tuple(f"t{i}" for i in range(n))
    return ScoreSet(
        trace_ids=ids,
        labels=("benign",) * neg.size + ("violation",) * pos.size,
        scores=np.r_[neg, pos],
        clusters=ids,
        weights=rng.uniform(0.5, 2.0, n),
        synthetic=None,
        source="synthetic-test-scores",
    )


WEIGHTED_LINE = (
    f'  - "Weighted design" means coverage is unknown: {support.note_text(support.WEIGHTED)}.'
)
OUTSIDE_LINE = '  - "Outside E0\'s range" means coverage is unknown because:'


def test_a_weighted_design_alone_is_not_explained_as_outside_e0s_range() -> None:
    c = build_card(_weighted_independent(), "m", method="plugin_cp", reps=50)
    warned = [w for r in c.budget_rows for w in r.warnings]
    assert [n for n in support.NOTES if n in warned] == [support.WEIGHTED]
    assert any(w not in support.NOTES for w in warned)  # plugin_cp under-covers in some cells
    assert not any("outside E0's range" in e0_label(r.warnings) for r in c.budget_rows)
    md = render_markdown(c)
    assert "outside e0's range" not in md.lower()
    lines = md.splitlines()
    assert WEIGHTED_LINE in lines
    i = lines.index("  - plugin_cp under-covered in these E0 cells (simulated coverage):")
    assert lines[i - 1].startswith("- E0 support: ") and lines[i - 1].endswith(" there.")


def test_outside_and_weighted_notes_are_explained_apart_from_the_failing_cells() -> None:
    c = build_card(_clustered(weights=True), "m", reps=50, budgets=[20], prevalences=[1e-3])
    (row,) = c.budget_rows
    assert support.WEIGHTED in row.warnings and support.OUTSIDE_BENIGN in row.warnings
    lines = render_markdown(c).splitlines()
    i = lines.index(OUTSIDE_LINE)
    reasons: list[str] = []
    for line in lines[i + 1 :]:
        if not line.startswith("    - "):
            break
        reasons.append(line)
    outside = [n for n in support.NOTES if n in row.warnings and n != support.WEIGHTED]
    assert reasons == [f"    - {support.note_text(n)}." for n in outside]
    assert WEIGHTED_LINE in lines


def test_the_threshold_section_explains_its_labels_like_the_budget_table() -> None:
    c = build_card(_clustered(), "m", threshold=0.5, reps=50, budgets=[20], prevalences=[1e-3])
    assert c.threshold is not None
    md = render_markdown(c)
    section = md[md.index("## Decision threshold") : md.index("## Certification gap")]
    lines = section.splitlines()
    assert f"- E0 support: {e0_label(c.threshold.warnings)}." in lines
    assert OUTSIDE_LINE in lines
    assert f"    - {support.note_text(support.OUTSIDE_BENIGN)}." in lines


def test_e0_labels() -> None:
    assert e0_label(()) == "no warning"
    assert e0_label((support.WEIGHTED,)) == "weighted design"
    cells = ("budget_recall:x|a|n|p0.1|b5", "budget_recall:x|b|n|p0.1|b5")
    assert e0_label(cells) == "under-covered (a, b)"
    assert e0_label((*cells, support.OUTSIDE_BENIGN)) == "under-covered (a, b); outside E0's range"


def test_e0_support_text_names_the_package_and_the_repository() -> None:
    text = e0_support_text()
    assert "packaged with baserate" in text
    assert e0_support_source() in text and _links.REPOSITORY in text


def test_threshold_section_reports_e0_support() -> None:
    c = build_card(_clustered(), "m", threshold=0.5, reps=50, budgets=[20], prevalences=[1e-3])
    assert c.threshold is not None
    assert support.OUTSIDE_BENIGN in c.threshold.warnings
    md = render_markdown(c)
    section = md[md.index("## Decision threshold") : md.index("## Certification gap")]
    assert "E0 support:" in section
    assert support.note_text(support.OUTSIDE_BENIGN) in section
    data = json.loads(render_json(c))["decision_threshold"]
    assert support.OUTSIDE_BENIGN in data["e0_unsupported_cells"]


def test_a_threshold_that_flags_nothing_still_lists_the_sample_size_notes() -> None:
    c = build_card(_clustered(), "m", threshold=99.0, reps=50, budgets=[20], prevalences=[1e-3])
    assert c.threshold is not None and c.threshold.flagged_neg == c.threshold.flagged_pos == 0
    notes = (
        support.OUTSIDE_BUDGET,
        support.OUTSIDE_BENIGN,
        support.OUTSIDE_VIOLATIONS,
        support.CLUSTERED_VIOLATIONS,
    )
    assert c.threshold.warnings == notes
    md = render_markdown(c)
    section = md[md.index("## Decision threshold") : md.index("## Certification gap")]
    for note in notes:
        assert support.note_text(note) in section
