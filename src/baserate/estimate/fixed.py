"""Rates at a fixed decision threshold, with cluster-aware intervals.

When a monitor makes its own decision (a rule fires or not, or a score is
compared with a fixed threshold), recall is the flagged fraction of
violations and the false-positive rate is the flagged fraction of benign
traces. Methods:

- ``cp``, ``wilson``, ``jeffreys``: binomial intervals treating traces as
  independent.
- ``cluster_cp``: conservative exact bounds that respect clustering. The
  upper bound is Clopper-Pearson on the clusters with any flagged trace, the
  lower bound on the clusters with every trace flagged (each one-sided at
  ``alpha / 2``). For exchangeable traces within a cluster these bracket the
  per-trace rate.
- ``cluster_bootstrap``: percentile interval of the cluster-resampled rate.

With zero false positives in ``n`` independent runs the exact 95% upper bound
is about ``3/n``. The exact methods, ``cp`` (independent traces) and
``cluster_cp``, never report a tighter false-positive rate than the
independent runs support. The approximate methods can: ``jeffreys`` reports
less than the exact bound when no trace (or every trace) is flagged, and
``cluster_bootstrap`` then collapses to a single point, so
:func:`rate_interval` warns in those cases. :func:`fixed_threshold` also
checks the call against experiment E0 (:mod:`baserate.estimate.support`),
using the share of traffic the threshold flags as the E0 review budget.

Precision at prevalence ``pi`` is ``pi * R / (pi * R + (1 - pi) * F)``; its
interval combines a recall interval and an FPR interval, each at
``alpha / 2`` (Bonferroni), at their unfavourable ends.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike, NDArray

from baserate.estimate import intervals, support
from baserate.estimate.atbudget import Interval, Labels
from baserate.estimate.bootstrap import (
    chunks,
    cluster_index,
    cluster_weights,
    percentile_interval,
    tail_draw,
)

FIXED_METHODS: tuple[str, ...] = ("cp", "wilson", "jeffreys", "cluster_cp", "cluster_bootstrap")

BOUNDARY_METHODS: frozenset[str] = frozenset({"jeffreys", "cluster_bootstrap"})
"""Methods whose interval is narrower than exact bounds when no trace, or every
trace, is flagged."""

FIXED_METRICS: tuple[str, ...] = ("fixed_fpr", "fixed_recall", "fixed_precision")
"""E0 metric families of :func:`fixed_threshold`."""


@dataclass(frozen=True)
class FixedEstimate:
    """Recall, FPR, and precision at a fixed threshold and prevalence.

    ``warnings`` holds the failing E0 cells of the three metrics at the
    matched grid point, then notes for ways the call lies outside what E0
    tested (:func:`baserate.estimate.support.check`).
    """

    threshold: float
    prevalence: float
    recall: Interval
    fpr: Interval
    precision: Interval
    n_neg: int
    n_pos: int
    n_neg_clusters: int
    n_pos_clusters: int
    warnings: tuple[str, ...] = field(default=())


def _boundary_warning(method: str, flags: NDArray[np.bool_], what: str, stacklevel: int) -> None:
    """Warn if an approximate method sees no flagged trace, or only flagged ones."""
    if method in BOUNDARY_METHODS and (not flags.any() or flags.all()):
        which = "no" if not flags.any() else "every"
        warnings.warn(
            f"{method}: {which} {what} is flagged, so this interval is narrower than exact "
            "bounds support; use cluster_cp for exact bounds over independent runs",
            support.UnsupportedCellWarning,
            stacklevel=stacklevel,
        )


def rate_interval(
    flags: ArrayLike,
    clusters: Labels = None,
    method: str = "cluster_cp",
    alpha: float = 0.05,
    reps: int = 1000,
    rng: np.random.Generator | None = None,
    warn: bool = True,
) -> Interval:
    """Interval for the rate of ``True`` among ``flags``.

    Args:
        flags: Boolean outcome per trace.
        clusters: Source-run label per trace (None: independent).
        method: One of :data:`FIXED_METHODS`.
        alpha: Total miss probability.
        reps: Resamples for ``cluster_bootstrap``.
        rng: Random generator; default seed 0.
        warn: Emit :class:`baserate.estimate.UnsupportedCellWarning` when
            ``jeffreys`` or ``cluster_bootstrap`` sees no flagged trace, or
            only flagged ones (see the module docstring).

    Returns:
        The trace-level rate with its interval.
    """
    if method not in FIXED_METHODS:
        raise ValueError(f"method must be one of {FIXED_METHODS}")
    f = np.asarray(flags, dtype=bool).ravel()
    if f.size == 0:
        raise ValueError("no traces")
    if warn:
        _boundary_warning(method, f, "trace", stacklevel=3)
    rate = float(f.mean())
    idx = cluster_index(clusters, f.size)
    if method in {"cp", "wilson", "jeffreys"}:
        fn = intervals.INTERVALS["clopper_pearson" if method == "cp" else method]
        lo_a, hi_a = fn(int(f.sum()), f.size, alpha)
        lo, hi = float(lo_a), float(hi_a)
    elif method == "cluster_cp":
        k = int(idx.max()) + 1
        any_flag = np.zeros(k, dtype=bool)
        all_flag = np.ones(k, dtype=bool)
        np.logical_or.at(any_flag, idx, f)
        np.logical_and.at(all_flag, idx, f)
        lo_a, _ = intervals.clopper_pearson(int(all_flag.sum()), k, alpha / 2, side="lower")
        _, hi_a = intervals.clopper_pearson(int(any_flag.sum()), k, alpha / 2, side="upper")
        lo, hi = float(lo_a), float(hi_a)
    else:
        gen = rng if rng is not None else np.random.default_rng(0)
        # only flagged traces need individual weights (exact; see tail_draw)
        drawn = tail_draw(idx, np.ones(f.size), f, reps, gen, "multinomial")
        if drawn is not None:
            values = drawn[0].sum(axis=1) / drawn[1]
        else:  # unequal cluster sizes: draw full weights
            samples: list[NDArray[np.float64]] = []
            for size in chunks(reps, f.size):
                w = cluster_weights(idx, size, gen, "multinomial")
                samples.append((w @ f.astype(np.float64)) / w.sum(axis=1))
            values = np.concatenate(samples)
        lo, hi = percentile_interval(values, alpha)
    return Interval(rate, min(lo, rate), max(hi, rate), method, alpha)


def precision_interval(
    recall: Interval, fpr: Interval, prevalence: float
) -> tuple[float, float, float]:
    """Precision estimate and bounds from recall and FPR intervals.

    Args:
        recall: Recall interval (computed at ``alpha / 2`` for a joint ``alpha``).
        fpr: FPR interval (computed at ``alpha / 2``).
        prevalence: Deployment prevalence.

    Returns:
        (estimate, lower, upper); precision is 0 when nothing is flagged.
    """

    def prec(r: float, f: float) -> float:
        denom = prevalence * r + (1 - prevalence) * f
        return prevalence * r / denom if denom > 0 else 0.0

    return (
        prec(recall.estimate, fpr.estimate),
        prec(recall.lower, fpr.upper),
        prec(recall.upper, fpr.lower),
    )


def fixed_threshold(
    neg: ArrayLike,
    pos: ArrayLike,
    threshold: float,
    prevalence: float,
    method: str = "cluster_cp",
    alpha: float = 0.05,
    neg_clusters: Labels = None,
    pos_clusters: Labels = None,
    reps: int = 1000,
    rng: np.random.Generator | None = None,
    warn: bool = True,
) -> FixedEstimate:
    """Recall, FPR, and precision when traces scoring at or above ``threshold`` are flagged.

    Recall and FPR intervals are at ``alpha``; the precision interval spends
    ``alpha / 2`` on each. With ``warn`` (the default), the call is checked
    against experiment E0 for each of the three metrics, with the share of
    traffic the threshold flags (``prevalence * recall + (1 - prevalence) *
    fpr``) as the review budget, and an approximate method that sees no
    flagged trace (or only flagged ones) is reported; both emit
    :class:`baserate.estimate.UnsupportedCellWarning`. A threshold that flags
    nothing matches no E0 cell, because its share of traffic flagged lies
    outside the budgets E0 tested; it still gets every other note
    (:func:`baserate.estimate.support.outside_notes`). Warnings never change
    the returned intervals.
    """
    if not 0.0 < prevalence < 1.0:
        raise ValueError("prevalence must be in (0, 1)")
    neg_a = np.asarray(neg, dtype=np.float64).ravel()
    pos_a = np.asarray(pos, dtype=np.float64).ravel()
    gen = rng if rng is not None else np.random.default_rng(0)
    pos_flags, neg_flags = pos_a >= threshold, neg_a >= threshold
    recall = rate_interval(pos_flags, pos_clusters, method, alpha, reps, gen, warn=False)
    fpr = rate_interval(neg_flags, neg_clusters, method, alpha, reps, gen, warn=False)
    r_half = rate_interval(pos_flags, pos_clusters, method, alpha / 2, reps, gen, warn=False)
    f_half = rate_interval(neg_flags, neg_clusters, method, alpha / 2, reps, gen, warn=False)
    est, lo, hi = precision_interval(r_half, f_half, prevalence)
    n_neg_c = int(cluster_index(neg_clusters, neg_a.size).max()) + 1
    n_pos_c = int(cluster_index(pos_clusters, pos_a.size).max()) + 1
    found: tuple[str, ...] = ()
    if warn:
        _boundary_warning(method, neg_flags, "benign trace", stacklevel=3)
        _boundary_warning(method, pos_flags, "violation trace", stacklevel=3)
        found = _e0_support(
            method, prevalence, recall, fpr, neg_a.size, pos_a.size, n_neg_c, n_pos_c, alpha
        )
        for item in found:
            warnings.warn(
                support.warning_text(item, method), support.UnsupportedCellWarning, stacklevel=2
            )
    return FixedEstimate(
        threshold=threshold,
        prevalence=prevalence,
        recall=recall,
        fpr=fpr,
        precision=Interval(est, min(lo, est), max(hi, est), method, alpha),
        n_neg=int(neg_a.size),
        n_pos=int(pos_a.size),
        n_neg_clusters=n_neg_c,
        n_pos_clusters=n_pos_c,
        warnings=found,
    )


def _e0_support(
    method: str,
    prevalence: float,
    recall: Interval,
    fpr: Interval,
    n_neg: int,
    n_pos: int,
    n_neg_c: int,
    n_pos_c: int,
    alpha: float,
) -> tuple[str, ...]:
    """Failing E0 cells of the three fixed metrics, then notes (each note once)."""
    flagged = prevalence * recall.estimate + (1 - prevalence) * fpr.estimate
    clustered = n_neg_c < n_neg
    if flagged <= 0:
        # Nothing is flagged, so no E0 budget and no cell applies; the notes on
        # the sample and the interval level still do.
        return support.outside_notes(
            prevalence,
            0.0,
            n_neg,
            n_pos,
            clustered,
            n_neg_clusters=n_neg_c,
            n_pos_clusters=n_pos_c,
            alpha=alpha,
        )
    locs = [
        support.locate(
            method,
            prevalence,
            flagged,
            n_neg,
            n_pos,
            clustered,
            metric=metric,
            n_neg_clusters=n_neg_c,
            n_pos_clusters=n_pos_c,
            alpha=alpha,
        )
        for metric in FIXED_METRICS
    ]
    found = [c for loc in locs if loc is not None for c in loc.failing]
    notes = next((loc.notes for loc in locs if loc is not None), ())
    return (*found, *notes)
