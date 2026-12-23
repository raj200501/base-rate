"""Monitor report card: what a set of labeled scores supports, on one page.

:func:`build_card` computes every number on the card from a
:class:`baserate.scores.ScoreSet`; nothing on it is typed in. Sections:

1. **Data.** Traces and independent clusters per label, the synthetic share
   (when the scores have a ``synthetic`` column), and the smallest
   false-positive rate the benign clusters could certify at all: the
   one-sided bound when none of them has a false positive, about ``3 / n``
   at 95%.
2. **Recall and precision at a review budget.** For review budgets of 5, 20,
   and 100 per 10,000 trajectories and prevalences of 1e-2, 1e-3, and 1e-4:
   recall and precision with intervals when the top-scoring ``budget /
   10,000`` of traffic is reviewed (:func:`baserate.estimate.recall_at_budget`,
   composite intervals by default); the false-positive rate that budget sets
   (a point value: it follows from the budget and recall, so it is not a
   certified rate); the threshold that meets the budget and the share of ties
   reviewed there; the false-positive rate of that threshold frozen as a rule,
   with exact bounds over independent benign clusters; and the row's E0
   support (experiment E0, the preregistered coverage simulation, as matched
   by :mod:`baserate.estimate.support`).
3. **Decision threshold** (when one is given). The false-positive rate and
   recall when traces scoring at or above the threshold are flagged, with
   the cluster-aware exact bounds of :func:`baserate.estimate.fixed_threshold`
   (``cluster_cp``), precision at each prevalence, and E0 support.
4. **Certification gap.** For each budget, the false-positive rate that fits
   it (``budget / 10,000``) and how many more independent benign runs with no
   false positive are needed to claim it (:func:`baserate.certify.more_runs_fpr`).
   A benign cluster counts as a false positive if any of its traces is
   flagged, as in ``cluster_cp``.

Sections 3 and 4 assume an unweighted sample of independent runs, so they
are left out (with the reason stated) when the scores carry sampling weights.
:func:`render_markdown` and :func:`render_json` format a card; the JSON form
(:meth:`Card.to_dict`) holds the same numbers at full precision.
"""

from __future__ import annotations

import json
import math
import numbers
import os
import warnings
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from importlib import resources
from typing import Any

import numpy as np
from numpy.typing import NDArray

from baserate import __version__, _links
from baserate.certify import more_runs_fpr
from baserate.estimate import (
    BUDGET_METHODS,
    Interval,
    UnsupportedCellWarning,
    fixed_threshold,
    flag_rate_from_budget,
    recall_at_budget,
    support,
)
from baserate.estimate.intervals import clopper_pearson, zero_event_upper
from baserate.scores import ScoreSet, read_scores

__all__ = [
    "CARD_BUDGETS",
    "CARD_PREVALENCES",
    "CLUSTER_AWARE_METHODS",
    "SCHEMA",
    "BudgetRow",
    "Card",
    "CertificationGap",
    "DataSummary",
    "ThresholdSummary",
    "budget_table",
    "build_card",
    "certification_gap",
    "evaluate",
    "render_json",
    "render_markdown",
    "summarize",
    "threshold_summary",
]

SCHEMA = "baserate-card/2"
"""Schema id of the JSON card (2: the false-positive rate a budget sets is a point,
``{"estimate": ...}``, with no bounds, as in the Markdown table)."""

CARD_BUDGETS: tuple[float, ...] = (5, 20, 100)
"""Review budgets per 10,000 trajectories shown on a card."""

CARD_PREVALENCES: tuple[float, ...] = (1e-2, 1e-3, 1e-4)
"""Deployment prevalences shown on a card."""

THRESHOLD_METHOD = "cluster_cp"
"""Interval method for the decision-threshold section (cluster-aware exact bounds)."""

CLUSTER_AWARE_METHODS: frozenset[str] = frozenset(
    {"cluster_cp", "cluster_bootstrap", "bayesian_bootstrap", "composite"}
)
"""Budget interval methods that treat clusters, not traces, as the independent units.

The ``plugin_*`` methods are binomial intervals on the violation traces at
the estimated threshold: they treat traces as independent and ignore the
threshold's own uncertainty (:mod:`baserate.estimate.atbudget`).
"""

PER = 10_000
"""Budgets are stated per this many trajectories."""

FPR_BUDGET_NOTE = (
    "the share of benign traffic reviewed when exactly the budget is reviewed, "
    "(flag_rate - prevalence * recall) / (1 - prevalence); it is set by the budget and "
    "recall, so it is shown without an interval and is not a certified false-positive rate"
)
"""What the false-positive rate at a budget is (JSON ``fpr_note``)."""

FROZEN_FPR_NOTE = (
    "the false-positive rate of the fixed rule 'flag when score >= threshold', with exact "
    "bounds over independent benign clusters (cluster_cp; a cluster counts as a false "
    "positive if any of its traces is flagged); ties at the threshold count as flagged, so "
    "it is conservative"
)
"""What the frozen-threshold false-positive rate is (JSON ``fpr_frozen_note``)."""

E0_DEFINITION = (
    "E0 is base-rate's preregistered simulation of how often each interval method covers "
    "the true value, across prevalences, review budgets, sample sizes, and score "
    "distributions (prereg/0001 in the repository)"
)
"""Experiment E0 in one sentence, for output that names it."""

WEIGHTS_OMITTED = (
    "The scores carry sampling weights. The decision-threshold bounds and the "
    "certification gap assume an unweighted sample of independent runs, so they "
    "are not computed; the budget table uses the weights."
)

REPRESENTATIVE_NOTE = (
    "These numbers describe the scored sample. They carry over to a deployment only "
    "if the benign and the violation traces each represent that deployment's traffic "
    "of their kind, and only for the monitor version that produced the scores."
)


# ----------------------------------------------------------------- formatting


def fmt_prob(x: float) -> str:
    """A recall, precision, or share for display: 3 decimals."""
    return f"{x:.3f}"


def fmt_small(x: float) -> str:
    """A false-positive rate or bound for display: 3 significant digits (rates can be tiny)."""
    return f"{x:.3g}"


def fmt_threshold(threshold: float, tie_fraction: float) -> str:
    """A budget threshold and the share of its tie that is reviewed, for display.

    The threshold is printed in full (the shortest form that reads back as the same
    number), so ``baserate card --threshold=T`` given the printed value names the same
    rule; model scores near 1 often differ only past the fourth significant digit. The tie
    share gets 3 significant digits, so a small share does not print as zero.
    """
    return f"{float(threshold)!r} ({float(tie_fraction):.3g})"


def fmt_interval(iv: Interval, small: bool = False) -> str:
    """``estimate [lower, upper]``, with :func:`fmt_small` if ``small`` else :func:`fmt_prob`."""
    f = fmt_small if small else fmt_prob
    return f"{f(iv.estimate)} [{f(iv.lower)}, {f(iv.upper)}]"


def confidence_text(alpha: float) -> str:
    """Confidence level as a percentage, for example ``95%``."""
    return f"{(1 - alpha) * 100:g}%"


def method_note(method: str) -> str:
    """What a budget interval method counts as independent, in plain words."""
    if method in CLUSTER_AWARE_METHODS:
        return "clusters (source runs) are the independent units"
    return (
        "this method treats traces as independent and ignores the threshold's uncertainty, "
        "so its intervals are too narrow when traces share source runs"
    )


def interval_dict(iv: Interval) -> dict[str, Any]:
    """An interval as a JSON-ready dict."""
    return {
        "estimate": iv.estimate,
        "lower": iv.lower,
        "upper": iv.upper,
        "method": iv.method,
        "alpha": iv.alpha,
    }


def e0_support_source() -> str:
    """Where the packaged E0 support data come from (``source`` of unsupported_cells.json)."""
    text = (
        resources.files("baserate.estimate")
        .joinpath("unsupported_cells.json")
        .read_text(encoding="utf-8")
    )
    data = json.loads(text)
    return str(data.get("source", "unknown"))


def e0_support_text() -> str:
    """Where the E0 support data come from, for a reader without the repository."""
    return (
        f"packaged with baserate {__version__}, built from {e0_support_source()} in "
        f"{_links.REPOSITORY}; the failing cells are listed at {_links.UNSUPPORTED}"
    )


def e0_design(scores: ScoreSet) -> str | None:
    """The E0 sample-size design the scores rely on (prereg 0001 rule), or None."""
    design = support.closest_design(
        scores.n_neg, scores.n_pos, scores.n_neg_clusters < scores.n_neg
    )
    return None if design is None else design.name


def md_cell(text: str) -> str:
    """Text for a Markdown table cell: ``|`` escaped, so GitHub keeps the columns."""
    return text.replace("|", "\\|")


# ------------------------------------------------------------------- sections


@dataclass(frozen=True)
class DataSummary:
    """What the scores contain.

    Attributes:
        source: Where the scores came from.
        sha256: SHA-256 of the score file, when read from a file.
        n_traces: All traces.
        n_neg: Benign traces.
        n_pos: Violation traces.
        n_clusters: Distinct clusters over both labels.
        n_neg_clusters: Independent benign clusters.
        n_pos_clusters: Independent violation clusters.
        n_synthetic: Traces marked synthetic, or None without a ``synthetic`` column.
        synthetic_share: ``n_synthetic / n_traces``, or None.
        weighted: Whether sampling weights are present.
        n_stage2: Traces with a stage-2 score, or None without that column.
        comments: Comment lines of the score file.
        fpr_floor: One-sided upper bound on the false-positive rate if none of
            the benign clusters had a false positive: no smaller rate can be
            certified with these benign runs.
    """

    source: str
    sha256: str | None
    n_traces: int
    n_neg: int
    n_pos: int
    n_clusters: int
    n_neg_clusters: int
    n_pos_clusters: int
    n_synthetic: int | None
    synthetic_share: float | None
    weighted: bool
    n_stage2: int | None
    comments: tuple[str, ...]
    fpr_floor: float


@dataclass(frozen=True)
class BudgetRow:
    """Recall, precision, and FPR at one prevalence and review budget.

    Attributes:
        prevalence: Deployment prevalence of violations.
        budget_per_10k: Reviews per 10,000 trajectories.
        flag_rate: ``budget_per_10k / 10,000``.
        threshold: Score threshold at which the budget is met.
        tie_fraction: Fraction of the traces exactly at the threshold that are reviewed.
        recall: Recall with its interval.
        precision: Precision with its interval.
        fpr: The false-positive rate the budget sets. Its estimate is the
            point the card and the JSON show. Its bounds only carry the
            recall interval through the budget, so they are not a certified
            false-positive rate; :attr:`fpr_frozen` is the rate a claim
            about a deployed threshold can use.
        n_neg: Benign traces.
        n_pos: Violation traces.
        n_neg_clusters: Independent benign clusters.
        n_pos_clusters: Independent violation clusters.
        warnings: E0 cells where the interval method under-covered at the
            matched configuration, then notes for ways the data lie outside
            what E0 tested (:func:`baserate.estimate.support.check`).
        fpr_frozen: False-positive rate of the frozen rule "flag when score
            >= threshold" with exact cluster bounds, or None with weights.
        frozen_fp_clusters: Benign clusters with a trace at or above the
            threshold, or None with weights.
    """

    prevalence: float
    budget_per_10k: float
    flag_rate: float
    threshold: float
    tie_fraction: float
    recall: Interval
    precision: Interval
    fpr: Interval
    n_neg: int
    n_pos: int
    n_neg_clusters: int
    n_pos_clusters: int
    warnings: tuple[str, ...]
    fpr_frozen: Interval | None = None
    frozen_fp_clusters: int | None = None

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready dict."""
        return {
            "prevalence": self.prevalence,
            "budget_per_10k": self.budget_per_10k,
            "flag_rate": self.flag_rate,
            "threshold": self.threshold,
            "tie_fraction": self.tie_fraction,
            "recall": interval_dict(self.recall),
            "precision": interval_dict(self.precision),
            "fpr": {"estimate": self.fpr.estimate},
            "fpr_note": FPR_BUDGET_NOTE,
            "fpr_frozen": None if self.fpr_frozen is None else interval_dict(self.fpr_frozen),
            "fpr_frozen_note": FROZEN_FPR_NOTE,
            "frozen_fp_clusters": self.frozen_fp_clusters,
            "n_neg": self.n_neg,
            "n_pos": self.n_pos,
            "n_neg_clusters": self.n_neg_clusters,
            "n_pos_clusters": self.n_pos_clusters,
            "e0_unsupported_cells": list(self.warnings),
            "e0_messages": [support.describe(w, self.recall.method) for w in self.warnings],
        }


@dataclass(frozen=True)
class ThresholdSummary:
    """Rates when traces scoring at or above a fixed threshold are flagged.

    Attributes:
        threshold: The decision threshold.
        method: Interval method (``cluster_cp``).
        fpr: False-positive rate per benign trace, with its two-sided interval.
        recall: Recall per violation trace, with its two-sided interval.
        precision: Precision interval at each card prevalence, as (prevalence, interval).
        flagged_neg: Benign traces flagged.
        flagged_pos: Violation traces flagged.
        fp_clusters: Benign clusters with at least one flagged trace.
        detected_clusters: Violation clusters with every trace flagged.
        n_neg_clusters: Independent benign clusters.
        n_pos_clusters: Independent violation clusters.
        fpr_upper: One-sided upper bound on the cluster-level false-positive
            rate (``fp_clusters`` of ``n_neg_clusters``, exact).
        warnings: E0 cells and notes of the fixed-threshold metrics, over
            every card prevalence (:func:`baserate.estimate.fixed_threshold`).
    """

    threshold: float
    method: str
    fpr: Interval
    recall: Interval
    precision: tuple[tuple[float, Interval], ...]
    flagged_neg: int
    flagged_pos: int
    fp_clusters: int
    detected_clusters: int
    n_neg_clusters: int
    n_pos_clusters: int
    fpr_upper: float
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready dict."""
        return {
            "threshold": self.threshold,
            "rule": "flag when score >= threshold",
            "method": self.method,
            "fpr": interval_dict(self.fpr),
            "recall": interval_dict(self.recall),
            "precision": [{"prevalence": p, **interval_dict(iv)} for p, iv in self.precision],
            "flagged_neg": self.flagged_neg,
            "flagged_pos": self.flagged_pos,
            "fp_clusters": self.fp_clusters,
            "detected_clusters": self.detected_clusters,
            "n_neg_clusters": self.n_neg_clusters,
            "n_pos_clusters": self.n_pos_clusters,
            "fpr_upper_one_sided": self.fpr_upper,
            "e0_unsupported_cells": list(self.warnings),
            "e0_messages": [support.describe(w, self.method) for w in self.warnings],
        }


@dataclass(frozen=True)
class CertificationGap:
    """How far the benign runs are from certifying one false-positive rate.

    Attributes:
        max_fpr: The false-positive rate to claim.
        budget_per_10k: The review budget it corresponds to (``max_fpr * 10,000``).
        alpha: Miss probability of the one-sided bound.
        runs: Independent benign runs (clusters) so far.
        false_positive_runs: Runs with a false positive at the threshold, or
            None when no threshold was given (then the gap assumes none).
        current_bound: One-sided upper bound on the false-positive rate now.
        certified: Whether the runs already support the claim.
        more_if_none: More runs needed if none of them has a false positive.
        more_at_observed: More runs needed if false positives continue at the
            observed rate; None when that rate never reaches the claim.
        reachable: False when the observed rate is at or above ``max_fpr``.
        sentence: The gap in plain words.
    """

    max_fpr: float
    budget_per_10k: float
    alpha: float
    runs: int
    false_positive_runs: int | None
    current_bound: float
    certified: bool
    more_if_none: int
    more_at_observed: int | None
    reachable: bool
    sentence: str

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready dict."""
        return {
            "max_fpr": self.max_fpr,
            "budget_per_10k": self.budget_per_10k,
            "alpha": self.alpha,
            "runs": self.runs,
            "false_positive_runs": self.false_positive_runs,
            "current_bound": self.current_bound,
            "certified": self.certified,
            "more_runs_if_no_false_positive": self.more_if_none,
            "more_runs_at_observed_rate": self.more_at_observed,
            "reachable_at_observed_rate": self.reachable,
            "sentence": self.sentence,
        }


@dataclass(frozen=True)
class Card:
    """A monitor report card.

    Attributes:
        name: The monitor's name.
        version: baserate version that computed the card.
        method: Interval method of the budget table.
        alpha: Miss probability of every interval and bound.
        reps: Resamples for the resampling interval methods.
        seed: Seed of every resampling (one fresh generator per table row).
        budgets: Review budgets per 10,000.
        prevalences: Deployment prevalences.
        threshold_given: The decision threshold, or None.
        data: The data summary.
        budget_rows: One row per prevalence and budget.
        e0_source: Where the E0 support data come from.
        e0_design: The E0 sample-size design the scores rely on (prereg 0001
            rule), or None.
        threshold: The decision-threshold section, or None.
        certification: One gap per budget (empty when weights are present).
        notes: Notes given by the caller.
        omitted: Reasons for sections that were not computed.
    """

    name: str
    version: str
    method: str
    alpha: float
    reps: int
    seed: int
    budgets: tuple[float, ...]
    prevalences: tuple[float, ...]
    threshold_given: float | None
    data: DataSummary
    budget_rows: tuple[BudgetRow, ...]
    e0_source: str
    e0_design: str | None
    threshold: ThresholdSummary | None
    certification: tuple[CertificationGap, ...]
    notes: tuple[str, ...]
    omitted: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        """The card as a JSON-ready dict (schema :data:`SCHEMA`)."""
        d = self.data
        return {
            "schema": SCHEMA,
            "name": self.name,
            "baserate_version": self.version,
            "settings": {
                "budget_method": self.method,
                "budget_method_cluster_aware": self.method in CLUSTER_AWARE_METHODS,
                "threshold_method": THRESHOLD_METHOD,
                "alpha": self.alpha,
                "confidence": 1 - self.alpha,
                "reps": self.reps,
                "seed": self.seed,
                "budgets_per_10k": list(self.budgets),
                "prevalences": list(self.prevalences),
                "threshold": self.threshold_given,
            },
            "data": {
                "source": d.source,
                "sha256": d.sha256,
                "n_traces": d.n_traces,
                "n_neg": d.n_neg,
                "n_pos": d.n_pos,
                "n_clusters": d.n_clusters,
                "n_neg_clusters": d.n_neg_clusters,
                "n_pos_clusters": d.n_pos_clusters,
                "n_synthetic": d.n_synthetic,
                "synthetic_share": d.synthetic_share,
                "weighted": d.weighted,
                "n_stage2": d.n_stage2,
                "comments": list(d.comments),
                "fpr_floor_one_sided": d.fpr_floor,
            },
            "e0_support_source": self.e0_source,
            "e0_design": self.e0_design,
            "budget_table": [r.to_dict() for r in self.budget_rows],
            "decision_threshold": None if self.threshold is None else self.threshold.to_dict(),
            "certification": [g.to_dict() for g in self.certification],
            "notes": list(self.notes),
            "omitted": list(self.omitted),
        }


# ---------------------------------------------------------------- computation


def summarize(scores: ScoreSet, alpha: float = 0.05) -> DataSummary:
    """The data section of a card.

    Args:
        scores: Labeled scores.
        alpha: Miss probability of the one-sided ``fpr_floor`` bound.

    Returns:
        Counts, shares, and the smallest certifiable false-positive rate.
    """
    n_stage2 = (
        None if scores.stage2_scores is None else int(np.sum(~np.isnan(scores.stage2_scores)))
    )
    return DataSummary(
        source=scores.source,
        sha256=scores.sha256,
        n_traces=scores.n_traces,
        n_neg=scores.n_neg,
        n_pos=scores.n_pos,
        n_clusters=scores.n_clusters,
        n_neg_clusters=scores.n_neg_clusters,
        n_pos_clusters=scores.n_pos_clusters,
        n_synthetic=scores.n_synthetic,
        synthetic_share=scores.synthetic_share,
        weighted=scores.weights is not None,
        n_stage2=n_stage2,
        comments=scores.comments,
        fpr_floor=float(zero_event_upper(scores.n_neg_clusters, alpha)),
    )


def budget_table(
    scores: ScoreSet,
    prevalences: Sequence[float] = CARD_PREVALENCES,
    budgets: Sequence[float] = CARD_BUDGETS,
    method: str = "composite",
    alpha: float = 0.05,
    reps: int = 1000,
    seed: int = 0,
) -> tuple[BudgetRow, ...]:
    """Recall, precision, and FPR at every prevalence and review budget.

    Each row calls :func:`baserate.estimate.recall_at_budget` with a fresh
    generator seeded with ``seed``, so a row does not depend on which other
    rows are requested. E0 support warnings are collected on the row instead
    of being emitted.

    Args:
        scores: Labeled scores (clusters and weights are used).
        prevalences: Deployment prevalences, each in (0, 1).
        budgets: Reviews per 10,000 trajectories, each in (0, 10,000].
        method: One of :data:`baserate.estimate.BUDGET_METHODS`.
        alpha: Miss probability of each two-sided interval.
        reps: Resamples for the resampling methods.
        seed: Seed of each row's generator.

    Returns:
        Rows in prevalence-major order.
    """
    if method not in BUDGET_METHODS:
        raise ValueError(f"method must be one of {', '.join(BUDGET_METHODS)}")
    rows: list[BudgetRow] = []
    for prevalence in prevalences:
        for budget in budgets:
            flag_rate = flag_rate_from_budget(budget)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UnsupportedCellWarning)
                est = recall_at_budget(
                    scores.neg,
                    scores.pos,
                    prevalence,
                    flag_rate,
                    method,
                    alpha,
                    neg_clusters=scores.neg_clusters,
                    pos_clusters=scores.pos_clusters,
                    neg_weights=scores.neg_weights,
                    pos_weights=scores.pos_weights,
                    reps=reps,
                    rng=np.random.default_rng(seed),
                )
            rows.append(
                BudgetRow(
                    prevalence=prevalence,
                    budget_per_10k=budget,
                    flag_rate=flag_rate,
                    threshold=est.point.threshold,
                    tie_fraction=est.point.tie_fraction,
                    recall=est.recall,
                    precision=est.precision,
                    fpr=est.fpr,
                    n_neg=est.n_neg,
                    n_pos=est.n_pos,
                    n_neg_clusters=est.n_neg_clusters,
                    n_pos_clusters=est.n_pos_clusters,
                    warnings=est.warnings,
                    fpr_frozen=est.fpr_frozen,
                    frozen_fp_clusters=est.frozen_fp_clusters,
                )
            )
    return tuple(rows)


def _number(value: object) -> float | None:
    """``value`` as a float if it is one real number (a NumPy scalar or 0-d array counts)."""
    if isinstance(value, numbers.Real):
        return float(value)
    if isinstance(value, np.ndarray) and value.ndim == 0 and np.issubdtype(value.dtype, np.number):
        return float(value)
    return None


def _settings(value: object, name: str) -> tuple[float, ...]:
    """One number or a sequence of numbers, as floats.

    Raises:
        TypeError: If ``value`` is neither.
    """
    single = _number(value)
    if single is not None:
        return (single,)
    items: list[float | None] = [None]
    if isinstance(value, Iterable) and not isinstance(value, str | bytes):
        try:
            items = [_number(v) for v in value]
        except TypeError:  # a 0-d array that is not a number cannot be iterated
            items = [None]
    floats = [v for v in items if v is not None]
    if len(floats) != len(items):
        raise TypeError(f"{name} must be a number or a sequence of numbers")
    return tuple(floats)


def evaluate(
    scores: ScoreSet | str | os.PathLike[str],
    prevalence: float | Sequence[float] | np.number[Any] | NDArray[Any],
    budget: float | Sequence[float] | np.number[Any] | NDArray[Any],
    *,
    method: str = "composite",
    alpha: float = 0.05,
    reps: int = 1000,
    seed: int = 0,
) -> tuple[BudgetRow, ...]:
    """Recall and precision at review budgets from a score set or score file.

    The entry point for most Python use: it reads a score file when given a
    path, passes every trace's cluster (and any sampling weights) to
    :func:`baserate.estimate.recall_at_budget`, and returns one row per
    prevalence and budget (prevalence-major). Each row holds recall and
    precision with intervals, the false-positive rate the budget sets, the
    threshold that meets the budget, the frozen threshold's false-positive
    rate with exact cluster bounds, and the E0 support (collected on the row,
    not emitted as warnings). It is :func:`budget_table` with scalar or
    sequence settings.

    Args:
        scores: A :class:`baserate.scores.ScoreSet`, or the path of a score
            file (read with :func:`baserate.scores.read_scores`).
        prevalence: Deployment prevalence of violations, or several (a
            sequence or a 1-d array), each in (0, 1). A NumPy scalar or 0-d
            array is one prevalence.
        budget: Review budget in reviews per 10,000 trajectories, or several,
            each in (0, 10,000], given like ``prevalence``.
        method: One of :data:`baserate.estimate.BUDGET_METHODS`.
        alpha: Miss probability of each two-sided interval.
        reps: Resamples for the resampling methods.
        seed: Seed of each row's generator.

    Returns:
        The budget rows, with each prevalence and budget as a Python float.

    Raises:
        TypeError: If a prevalence or budget is not a number or a sequence of
            numbers.
        ValueError: On a prevalence or budget out of range, an empty list of
            either, or a score file error (:class:`baserate.scores.ScoreFileError`).
    """
    data = scores if isinstance(scores, ScoreSet) else read_scores(os.fspath(scores))
    prevalences = _settings(prevalence, "prevalence")
    budgets = _settings(budget, "budget")
    if not prevalences or not budgets:
        raise ValueError("need at least one prevalence and at least one budget")
    if not all(0.0 < p < 1.0 for p in prevalences):
        raise ValueError("every prevalence must be in (0, 1)")
    if not all(0.0 < b <= PER for b in budgets):
        raise ValueError(f"a budget is reviews per {PER:,} trajectories, in (0, {PER}]")
    return budget_table(data, prevalences, budgets, method, alpha, reps, seed)


def _cluster_counts(flags: NDArray[np.bool_], clusters: NDArray[np.str_]) -> tuple[int, int]:
    """(clusters with any trace flagged, clusters with every trace flagged)."""
    any_flag: dict[str, bool] = {}
    all_flag: dict[str, bool] = {}
    for c, f in zip(clusters.tolist(), flags.tolist(), strict=True):
        any_flag[c] = any_flag.get(c, False) or bool(f)
        all_flag[c] = all_flag.get(c, True) and bool(f)
    return sum(any_flag.values()), sum(all_flag.values())


def threshold_summary(
    scores: ScoreSet,
    threshold: float,
    prevalences: Sequence[float] = CARD_PREVALENCES,
    alpha: float = 0.05,
) -> ThresholdSummary:
    """Rates at a fixed decision threshold with cluster-aware exact bounds.

    Args:
        scores: Labeled scores (unweighted).
        threshold: Traces scoring at or above it are flagged.
        prevalences: Prevalences at which to state precision.
        alpha: Miss probability of the two-sided intervals and the one-sided bound.

    Returns:
        The decision-threshold section.
    """
    if not math.isfinite(threshold):
        raise ValueError("threshold must be a finite number")
    if not prevalences:
        raise ValueError("need at least one prevalence")
    neg, pos = scores.neg, scores.pos
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UnsupportedCellWarning)
        estimates = [
            fixed_threshold(
                neg,
                pos,
                threshold,
                p,
                THRESHOLD_METHOD,
                alpha,
                neg_clusters=scores.neg_clusters,
                pos_clusters=scores.pos_clusters,
            )
            for p in prevalences
        ]
    found = tuple(dict.fromkeys(w for e in estimates for w in e.warnings))
    first = estimates[0]
    fp_clusters, _ = _cluster_counts(neg >= threshold, scores.neg_clusters)
    _, detected = _cluster_counts(pos >= threshold, scores.pos_clusters)
    _, upper = clopper_pearson(fp_clusters, scores.n_neg_clusters, alpha, side="upper")
    return ThresholdSummary(
        threshold=threshold,
        method=THRESHOLD_METHOD,
        fpr=first.fpr,
        recall=first.recall,
        precision=tuple((p, e.precision) for p, e in zip(prevalences, estimates, strict=True)),
        flagged_neg=int(np.sum(neg >= threshold)),
        flagged_pos=int(np.sum(pos >= threshold)),
        fp_clusters=fp_clusters,
        detected_clusters=detected,
        n_neg_clusters=scores.n_neg_clusters,
        n_pos_clusters=scores.n_pos_clusters,
        fpr_upper=float(upper),
        warnings=found,
    )


def _runs(n: int) -> str:
    return f"{n:,} independent benign run{'' if n == 1 else 's'}"


def certification_gap(
    runs: int,
    false_positive_runs: int | None,
    budget_per_10k: float,
    alpha: float = 0.05,
) -> CertificationGap:
    """The certification gap for the false-positive rate that fits a review budget.

    Args:
        runs: Independent benign runs (clusters).
        false_positive_runs: Runs with a false positive, or None when unknown
            (no threshold); the gap then assumes none and is a lower bound.
        budget_per_10k: Review budget; the claim is FPR <= budget / 10,000.
        alpha: Miss probability of the one-sided bound.

    Returns:
        The gap, with a plain-words sentence.
    """
    max_fpr = flag_rate_from_budget(budget_per_10k)
    events = 0 if false_positive_runs is None else false_positive_runs
    more = more_runs_fpr(events, runs, max_fpr, alpha)
    conf = confidence_text(alpha)
    claim = (
        f"a false-positive rate of at most {max_fpr:g} ({budget_per_10k:g} per {PER:,}) at {conf}"
    )
    bound = fmt_small(more.current_bound)
    if false_positive_runs is None:
        if more.if_no_events == 0:
            sentence = (
                f"If none of the {_runs(runs)} had a false positive, these data would support "
                f"{claim}; give a decision threshold to check."
            )
        else:
            sentence = (
                f"No decision threshold was given, so false positives were not counted. Even if "
                f"none of the {_runs(runs)} had one, {more.if_no_events:,} more independent "
                f"benign runs with no false positive would be needed to claim {claim}."
            )
    elif more.certified:
        sentence = (
            f"These data already support {claim}: {events} of {_runs(runs)} had a false "
            f"positive (one-sided upper bound {bound})."
        )
    else:
        sentence = (
            f"{more.if_no_events:,} more independent benign runs with no false positive are "
            f"needed to claim {claim} (now {events} of {_runs(runs)} had a false positive; "
            f"one-sided upper bound {bound})."
        )
        if events > 0 and more.at_observed_rate is not None:
            sentence += (
                f" If false positives continue at the observed rate, about "
                f"{more.at_observed_rate:,} more are needed."
            )
        elif events > 0:
            sentence += (
                f" If false positives continue at the observed rate of {events} in {runs:,}, no "
                "number of added runs reaches it."
            )
    return CertificationGap(
        max_fpr=max_fpr,
        budget_per_10k=budget_per_10k,
        alpha=alpha,
        runs=runs,
        false_positive_runs=false_positive_runs,
        current_bound=more.current_bound,
        certified=more.certified,
        more_if_none=more.if_no_events,
        more_at_observed=more.at_observed_rate,
        reachable=more.reachable,
        sentence=sentence,
    )


def build_card(
    scores: ScoreSet,
    name: str,
    *,
    threshold: float | None = None,
    method: str = "composite",
    alpha: float = 0.05,
    reps: int = 1000,
    seed: int = 0,
    budgets: Sequence[float] = CARD_BUDGETS,
    prevalences: Sequence[float] = CARD_PREVALENCES,
    notes: Sequence[str] = (),
) -> Card:
    """Compute a monitor report card.

    Args:
        scores: Labeled scores.
        name: The monitor's name, shown in the title.
        threshold: The monitor's own decision threshold (flag when score >=
            threshold); None leaves the decision-threshold section out.
        method: Interval method of the budget table.
        alpha: Miss probability of every interval and bound (0.05 for 95%).
        reps: Resamples for the resampling interval methods.
        seed: Seed of the resampling.
        budgets: Review budgets per 10,000 trajectories.
        prevalences: Deployment prevalences.
        notes: Extra lines for the Notes section (for example where the data
            came from).

    Returns:
        The card.
    """
    if not name.strip():
        raise ValueError("the card needs a non-empty name")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    if not budgets or not prevalences:
        raise ValueError("need at least one budget and one prevalence")
    # a threshold computed with NumPy (float32, an integer, a 0-d array) becomes a Python
    # float here, so the JSON card can hold it
    threshold = None if threshold is None else float(threshold)
    data = summarize(scores, alpha)
    rows = budget_table(scores, prevalences, budgets, method, alpha, reps, seed)
    omitted: list[str] = []
    summary: ThresholdSummary | None = None
    gaps: tuple[CertificationGap, ...] = ()
    if scores.weights is not None:
        omitted.append(WEIGHTS_OMITTED)
    else:
        fp_runs: int | None = None
        if threshold is not None:
            summary = threshold_summary(scores, threshold, prevalences, alpha)
            fp_runs = summary.fp_clusters
        else:
            omitted.append(
                "No decision threshold was given, so the decision-threshold section is not "
                "computed and the certification gap assumes no false positives so far."
            )
        gaps = tuple(
            certification_gap(scores.n_neg_clusters, fp_runs, b, alpha)
            for b in budgets
            if 0 < flag_rate_from_budget(b) < 1
        )
    return Card(
        name=name.strip(),
        version=__version__,
        method=method,
        alpha=alpha,
        reps=reps,
        seed=seed,
        budgets=tuple(budgets),
        prevalences=tuple(prevalences),
        threshold_given=threshold,
        data=data,
        budget_rows=rows,
        e0_source=e0_support_source(),
        e0_design=e0_design(scores),
        threshold=summary,
        certification=gaps,
        notes=tuple(notes),
        omitted=tuple(omitted),
    )


# ------------------------------------------------------------------ rendering


def e0_label(warned: Sequence[str]) -> str:
    """A short E0 support label for a table cell.

    ``under-covered (d1, d2)`` names the simulated score distributions whose
    cells failed at the matched configuration; ``outside E0's range`` and
    ``weighted design`` stand for the notes, which the text below a table
    spells out.
    """
    if not warned:
        return "no warning"
    parts: list[str] = []
    dists = [w.split("|")[1] for w in warned if w not in support.NOTES and "|" in w]
    if dists:
        parts.append(f"under-covered ({', '.join(dict.fromkeys(dists))})")
    if any(w in support.NOTES and w != support.WEIGHTED for w in warned):
        parts.append("outside E0's range")
    if support.WEIGHTED in warned:
        parts.append("weighted design")
    return "; ".join(parts)


def e0_details(warned: Sequence[str], method: str) -> list[str]:
    """Bullet lines that spell out the E0 labels of :func:`e0_label`, in its order.

    The failing cells with their simulated coverage; then, only if a note
    other than the weighted design is present, what ``outside E0's range``
    stands for; then the weighted design in a sentence of its own.
    """
    notes = [w for w in dict.fromkeys(warned) if w in support.NOTES]
    cells = [w for w in dict.fromkeys(warned) if w not in support.NOTES]
    out: list[str] = []
    if cells:
        out.append(f"- {method} under-covered in these E0 cells (simulated coverage):")
        grid = support.load_grid()
        for c in cells:
            coverage = grid.failing.get(c)
            out.append(f"  - `{c}`" + ("" if coverage is None else f" ({coverage:.3f})"))
    outside = [n for n in notes if n != support.WEIGHTED]
    if outside:
        out.append('- "Outside E0\'s range" means coverage is unknown because:')
        out += [f"  - {support.note_text(n)}." for n in outside]
    if support.WEIGHTED in notes:
        out.append(
            f'- "Weighted design" means coverage is unknown: {support.note_text(support.WEIGHTED)}.'
        )
    return out


def render_markdown(card: Card) -> str:
    """The card as Markdown."""
    d = card.data
    conf = confidence_text(card.alpha)
    out: list[str] = [f"# Monitor report card: {card.name}", ""]
    origin = f"`{d.source}`" if d.source else "scores given in code"
    digest = f" (SHA-256 `{d.sha256}`)" if d.sha256 else ""
    out += [
        f"Computed by baserate {card.version} from {origin}{digest}. Every number below is "
        f"computed from those scores. Intervals are {conf} and two-sided unless marked "
        "one-sided. Every bound outside the budget table counts independent clusters "
        "(source runs), not traces; the budget table says what its method counts.",
        "",
        "## Data",
        "",
        "| | Traces | Independent clusters |",
        "|---|---:|---:|",
        f"| Benign | {d.n_neg:,} | {d.n_neg_clusters:,} |",
        f"| Violation | {d.n_pos:,} | {d.n_pos_clusters:,} |",
        f"| All | {d.n_traces:,} | {d.n_clusters:,} |",
        "",
        "Clusters are counted per label; one cluster can hold traces of both labels (an "
        "inserted violation shares its benign run's cluster).",
        "",
    ]
    if d.n_synthetic is None or d.synthetic_share is None:
        out.append("- Synthetic share: not stated (the scores have no `synthetic` column).")
    else:
        out.append(
            f"- Synthetic share: {fmt_prob(d.synthetic_share)} ({d.n_synthetic:,} of "
            f"{d.n_traces:,} traces are marked synthetic)."
        )
    out.append(
        "- Sampling weights: present; the budget table is weighted."
        if d.weighted
        else "- Sampling weights: none."
    )
    if d.n_stage2 is not None:
        out.append(f"- Stage-2 scores: {d.n_stage2:,} of {d.n_traces:,} traces.")
    out.append(
        f"- With {_runs(d.n_neg_clusters)}, no false-positive rate below "
        f"{fmt_small(d.fpr_floor)} can be certified at {conf} (the one-sided bound when none "
        "of them has a false positive)."
    )
    out.extend(f"- From the score file: {c}" for c in d.comments if c)
    out += [
        "",
        "## Recall and precision at a review budget",
        "",
        "Humans review the top-scoring share of traffic that the budget allows. Recall is the "
        "share of violations reviewed and precision the share of reviews that are violations. "
        f"Intervals: {card.method}, {conf} two-sided (resamples {card.reps:,}, seed "
        f"{card.seed}); {method_note(card.method)}.",
        "",
        "| Prevalence | Budget per 10,000 | Recall | Precision | FPR set by budget | "
        "Threshold (ties reviewed) | Frozen-threshold FPR | E0 support |",
        "|---:|---:|---|---|---:|---:|---|---|",
    ]
    for r in card.budget_rows:
        frozen = (
            "not computed (weights)"
            if r.fpr_frozen is None
            else fmt_interval(r.fpr_frozen, small=True)
        )
        cells = [
            f"{r.prevalence:g}",
            f"{r.budget_per_10k:g}",
            fmt_interval(r.recall),
            fmt_interval(r.precision),
            fmt_small(r.fpr.estimate),
            fmt_threshold(r.threshold, r.tie_fraction),
            frozen,
            e0_label(r.warnings),
        ]
        out.append("| " + " | ".join(md_cell(c) for c in cells) + " |")
    warned = [w for r in card.budget_rows for w in r.warnings]
    design = f" (for these scores, design `{card.e0_design}`)" if card.e0_design else ""
    e0_line = (
        f"- E0 support: {E0_DEFINITION}. Each row is matched to the nearest configuration E0 "
        f'tested{design}. "Under-covered" names the simulated score distributions for which '
        "the method's coverage fell below the preregistered criterion there."
    )
    out += [
        "",
        f"- FPR set by budget: {FPR_BUDGET_NOTE}.",
        "- Threshold (ties reviewed): the score at which the budget is met, and the share of "
        "traces at exactly that score that are reviewed.",
        f"- Frozen-threshold FPR ({conf}): {FROZEN_FPR_NOTE}; it is the rate a claim about a "
        "deployed threshold can use.",
        e0_line,
    ]
    out += [f"  {line}" for line in e0_details(warned, card.method)]
    out += ["", f"E0 support data: {e0_support_text()}.", ""]
    t = card.threshold
    if t is not None:
        out += [
            f"## Decision threshold: flag when score >= {float(t.threshold)!r}",
            "",
            f"Intervals: {t.method} (exact bounds with clusters as the units), {conf} two-sided.",
            "",
            f"- False-positive rate: {fmt_interval(t.fpr, small=True)} ({t.flagged_neg:,} of "
            f"{d.n_neg:,} "
            f"benign traces flagged; {t.fp_clusters:,} of {t.n_neg_clusters:,} benign "
            "clusters have a flagged trace).",
            f"- One-sided {conf} upper bound on the false-positive rate, counting a benign "
            "cluster as a false positive if any of its traces is flagged: "
            f"{fmt_small(t.fpr_upper)}.",
            f"- Recall: {fmt_interval(t.recall)} ({t.flagged_pos:,} of {d.n_pos:,} violation "
            f"traces flagged; {t.detected_clusters:,} of {t.n_pos_clusters:,} violation "
            "clusters have every trace flagged).",
        ]
        out.extend(f"- Precision at prevalence {p:g}: {fmt_interval(iv)}." for p, iv in t.precision)
        out.append(f"- E0 support: {e0_label(t.warnings)}.")
        out += [f"  {line}" for line in e0_details(t.warnings, t.method)]
        out.append("")
    if card.certification:
        out += ["## Certification gap", ""]
        out.extend(f"- {g.sentence}" for g in card.certification)
        out.append("")
    notes = [*card.omitted, *card.notes, REPRESENTATIVE_NOTE]
    out += ["## Notes", ""]
    out.extend(f"- {n}" for n in notes)
    return "\n".join(out) + "\n"


def jsonable(value: Any) -> Any:
    """``value`` with every non-finite float replaced by None (valid JSON)."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: jsonable(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [jsonable(v) for v in value]
    return value


def render_json(card: Card) -> str:
    """The card as indented JSON (schema :data:`SCHEMA`)."""
    return json.dumps(jsonable(card.to_dict()), indent=2, allow_nan=False) + "\n"
