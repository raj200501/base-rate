"""Where each interval method is statistically supported (experiment E0).

Experiment E0 (prereg/0001) measured, by simulation, how often each interval
method covers the true value on a grid of deployment prevalences, review
budgets, sample-size designs, and score distributions. The package ships that
grid, its designs, and the cells where a method under-covered in
``unsupported_cells.json`` (schema :data:`SCHEMA`), built from the banked E0
summary by :mod:`baserate.estimate.support_build`.

:func:`locate` places a call on the grid. The rule prereg 0001 froze for E2
fixes the design: the one with the same benign cluster structure whose sizes
(benign traces and violations) are closest on a log scale. That rule takes
the call's prevalence and review budget as they are (every E2 call is on the
grid). Snapping an off-grid prevalence or budget to the nearest grid point on
a log scale is the library's own extension, not part of the preregistered
rule; a value beyond the grid's range also gets a note. The call relies on
the cells there for every simulated score distribution, because a real
monitor's score distribution is unknown. :func:`check` returns the failing
cells among them and a note for each way the call lies outside what E0
tested (too few independent runs, a prevalence or budget beyond the grid,
clustered violations, another interval level), and by default emits
:class:`UnsupportedCellWarning` for each. :func:`outside_notes` gives the
notes alone, which also covers a rule that flags nothing.
"""

from __future__ import annotations

import json
import math
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from importlib import resources
from typing import Any

from baserate import _links

DATA_FILE = "unsupported_cells.json"
"""The packaged support data, beside this module."""

SCHEMA = "baserate-unsupported/2"
"""Schema id of the packaged support data."""

SOURCE = "artifacts/e0/summary.json"
"""The banked E0 summary the packaged data are built from (repository path)."""

PER = 10_000
"""Review budgets are stated per this many trajectories."""

RANGE_FACTOR = 2.0
"""A sample with fewer independent runs than E0's smallest design divided by this
is outside what E0 tested."""

WEIGHTED = "weighted-design"
"""Pseudo cell id: sampling weights were used (E0 simulated unweighted samples)."""
OUTSIDE_BENIGN = "outside-e0:benign-runs"
"""Pseudo cell id: too few independent benign runs."""
OUTSIDE_VIOLATIONS = "outside-e0:violation-runs"
"""Pseudo cell id: too few independent violation runs."""
OUTSIDE_PREVALENCE = "outside-e0:prevalence"
"""Pseudo cell id: the prevalence is beyond the E0 grid."""
OUTSIDE_BUDGET = "outside-e0:budget"
"""Pseudo cell id: the review budget is beyond the E0 grid."""
CLUSTERED_VIOLATIONS = "outside-e0:clustered-violations"
"""Pseudo cell id: violation traces share source runs (E0 simulated independent ones)."""
OUTSIDE_ALPHA = "outside-e0:alpha"
"""Pseudo cell id: an interval level other than the one E0 tested."""

NOTES: tuple[str, ...] = (
    WEIGHTED,
    OUTSIDE_PREVALENCE,
    OUTSIDE_BUDGET,
    OUTSIDE_ALPHA,
    OUTSIDE_BENIGN,
    OUTSIDE_VIOLATIONS,
    CLUSTERED_VIOLATIONS,
)
"""Every pseudo cell id, in the order they are reported."""

_TOL = 1e-9


class UnsupportedCellWarning(UserWarning):
    """The interval method under-covered in E0 for a configuration like this
    one, or the configuration lies outside what E0 tested."""


@dataclass(frozen=True)
class Design:
    """One E0 sample-size design.

    Attributes:
        name: Design id, for example ``n2000_p100``.
        neg_clusters: Independent benign runs.
        neg_cluster_size: Benign traces per run (1: independent traces).
        n_pos: Violations (always independent in E0).
    """

    name: str
    neg_clusters: int
    neg_cluster_size: int
    n_pos: int

    @property
    def n_neg(self) -> int:
        """Benign traces."""
        return self.neg_clusters * self.neg_cluster_size

    @property
    def clustered(self) -> bool:
        """Whether benign traces share source runs."""
        return self.neg_cluster_size > 1


@dataclass(frozen=True)
class Grid:
    """The E0 grid and its failing cells, as packaged.

    Attributes:
        source: The banked E0 summary the data were built from.
        alpha: Miss probability of the intervals E0 simulated.
        estimators: ``metric:method`` ids, for example ``budget_recall:composite``.
        prevalences: Grid prevalences.
        budgets_per_10k: Grid review budgets per 10,000 trajectories.
        score_distributions: Simulated score distributions.
        designs: Sample-size designs.
        failing: Coverage of each failing cell, by cell id.
    """

    source: str
    alpha: float
    estimators: tuple[str, ...]
    prevalences: tuple[float, ...]
    budgets_per_10k: tuple[float, ...]
    score_distributions: tuple[str, ...]
    designs: tuple[Design, ...]
    failing: Mapping[str, float]


@dataclass(frozen=True)
class Location:
    """Where a call sits on the E0 grid.

    Attributes:
        estimator: ``metric:method`` id.
        design: The matched design.
        prevalence: The matched grid prevalence.
        budget_per_10k: The matched grid budget.
        cells: Every E0 cell the call relies on, one per score distribution.
        failing: The cells among them where the method under-covered.
        notes: Pseudo cell ids (:data:`NOTES`) for ways the call lies outside
            what E0 tested.
    """

    estimator: str
    design: str
    prevalence: float
    budget_per_10k: float
    cells: tuple[str, ...]
    failing: tuple[str, ...]
    notes: tuple[str, ...]

    @property
    def warnings(self) -> tuple[str, ...]:
        """Failing cells, then notes: what :func:`check` reports."""
        return (*self.failing, *self.notes)


def cell_id(
    estimator: str, distribution: str, design: str, prevalence: float, budget: float
) -> str:
    """The id E0 gives a cell (tools/run_e0.py)."""
    return f"{estimator}|{distribution}|{design}|p{prevalence:g}|b{budget:g}"


def parse_grid(data: Mapping[str, Any]) -> Grid:
    """The grid held by packaged support data.

    Raises:
        ValueError: If the data do not have schema :data:`SCHEMA`.
    """
    if data.get("schema") != SCHEMA:
        raise ValueError(f"E0 support data have schema {data.get('schema')!r}, need {SCHEMA!r}")
    g = data["grid"]
    designs = tuple(
        Design(name, int(d["neg_clusters"]), int(d["neg_cluster_size"]), int(d["n_pos"]))
        for name, d in sorted(data["designs"].items())
    )
    return Grid(
        source=str(data.get("source", "unknown")),
        alpha=float(data["alpha"]),
        estimators=tuple(str(e) for e in g["estimators"]),
        prevalences=tuple(float(p) for p in g["prevalences"]),
        budgets_per_10k=tuple(float(b) for b in g["budgets_per_10k"]),
        score_distributions=tuple(str(s) for s in g["score_distributions"]),
        designs=designs,
        failing={str(c["id"]): float(c["coverage"]) for c in data.get("cells", [])},
    )


@cache
def load_grid() -> Grid:
    """The packaged E0 grid (read once)."""
    text = resources.files("baserate.estimate").joinpath(DATA_FILE).read_text(encoding="utf-8")
    return parse_grid(json.loads(text))


def _log_gap(a: float, b: float) -> float:
    return abs(math.log(a) - math.log(b))


def _nearest(value: float, grid: Sequence[float]) -> float:
    return min(grid, key=lambda g: (_log_gap(g, value), g))


def _within(value: float, grid: Sequence[float]) -> bool:
    return min(grid) * (1 - _TOL) <= value <= max(grid) * (1 + _TOL)


def closest_design(n_neg: int, n_pos: int, clustered: bool) -> Design | None:
    """The E0 design a sample relies on (the rule of prereg 0001).

    The design with the same benign cluster structure and the smallest
    log-scale distance in benign traces plus violations (ties by name).

    Raises:
        ValueError: If a sample size is not positive.
    """
    if min(n_neg, n_pos) < 1:
        raise ValueError("sample sizes must be positive")
    pool = [d for d in load_grid().designs if d.clustered == clustered]
    if not pool:
        return None
    return min(pool, key=lambda d: (_log_gap(d.n_neg, n_neg) + _log_gap(d.n_pos, n_pos), d.name))


def locate(
    method: str,
    prevalence: float,
    flag_rate: float,
    n_neg: int,
    n_pos: int,
    clustered: bool,
    *,
    metric: str = "budget_recall",
    n_neg_clusters: int | None = None,
    n_pos_clusters: int | None = None,
    alpha: float | None = None,
) -> Location | None:
    """Place a call on the E0 grid.

    The design follows the rule of prereg 0001 (:func:`closest_design`). An
    off-grid prevalence or budget is snapped to the nearest grid point on a
    log scale, which is the library's own extension of that rule.

    Args:
        method: Interval method name.
        prevalence: Deployment prevalence.
        flag_rate: Review flag rate (for fixed-threshold metrics, the share of
            traffic the threshold flags).
        n_neg: Benign traces.
        n_pos: Violation traces.
        clustered: Whether benign traces share source runs.
        metric: E0 metric family: ``budget_recall``, ``fixed_fpr``,
            ``fixed_recall``, or ``fixed_precision``.
        n_neg_clusters: Independent benign runs; None means every trace when
            ``clustered`` is False, and unknown (no benign-run note) otherwise.
        n_pos_clusters: Independent violation runs; None means every trace.
        alpha: Miss probability of the interval; None skips the level check.

    Returns:
        The location, or None when E0 did not simulate this estimator or no
        design has this cluster structure.

    Raises:
        ValueError: If a rate or a size is not positive.
    """
    if min(prevalence, flag_rate) <= 0:
        raise ValueError("prevalence and flag rate must be positive")
    grid = load_grid()
    estimator = f"{metric}:{method}"
    design = closest_design(n_neg, n_pos, clustered)
    if estimator not in grid.estimators or design is None:
        return None
    p = _nearest(prevalence, grid.prevalences)
    b = _nearest(flag_rate * PER, grid.budgets_per_10k)
    cells = tuple(cell_id(estimator, s, design.name, p, b) for s in grid.score_distributions)
    return Location(
        estimator=estimator,
        design=design.name,
        prevalence=p,
        budget_per_10k=b,
        cells=cells,
        failing=tuple(c for c in cells if c in grid.failing),
        notes=outside_notes(
            prevalence,
            flag_rate,
            n_neg,
            n_pos,
            clustered,
            n_neg_clusters=n_neg_clusters,
            n_pos_clusters=n_pos_clusters,
            alpha=alpha,
        ),
    )


def outside_notes(
    prevalence: float,
    flag_rate: float,
    n_neg: int,
    n_pos: int,
    clustered: bool,
    *,
    n_neg_clusters: int | None = None,
    n_pos_clusters: int | None = None,
    alpha: float | None = None,
) -> tuple[str, ...]:
    """Pseudo cell ids (:data:`NOTES`) for ways a call lies outside what E0 tested.

    These are the notes of :func:`locate`. They do not depend on the matched
    cells, so they can be stated for a rule that flags nothing (``flag_rate``
    0): no E0 cell applies to it, its share of traffic flagged lies outside
    the budgets E0 tested, and the notes about the sample and the interval
    level still hold. Arguments as for :func:`locate`.

    Raises:
        ValueError: If the prevalence is not positive or the flag rate is negative.
    """
    if prevalence <= 0:
        raise ValueError("prevalence must be positive")
    if flag_rate < 0:
        raise ValueError("flag rate must not be negative")
    grid = load_grid()
    notes: list[str] = []
    if not _within(prevalence, grid.prevalences):
        notes.append(OUTSIDE_PREVALENCE)
    if not _within(flag_rate * PER, grid.budgets_per_10k):
        notes.append(OUTSIDE_BUDGET)
    if alpha is not None and not math.isclose(alpha, grid.alpha):
        notes.append(OUTSIDE_ALPHA)
    benign_runs = n_neg if n_neg_clusters is None and not clustered else n_neg_clusters
    if benign_runs is not None and benign_runs * RANGE_FACTOR < _fewest_benign(grid):
        notes.append(OUTSIDE_BENIGN)
    violation_runs = n_pos if n_pos_clusters is None else n_pos_clusters
    if violation_runs * RANGE_FACTOR < _fewest_violations(grid):
        notes.append(OUTSIDE_VIOLATIONS)
    if violation_runs < n_pos:
        notes.append(CLUSTERED_VIOLATIONS)
    return tuple(notes)


def _fewest_benign(grid: Grid) -> int:
    return min(d.neg_clusters for d in grid.designs)


def _fewest_violations(grid: Grid) -> int:
    return min(d.n_pos for d in grid.designs)


def note_text(note: str) -> str:
    """A pseudo cell id in plain words (numbers from the packaged grid)."""
    grid = load_grid()
    benign, violations = _fewest_benign(grid), _fewest_violations(grid)
    texts = {
        WEIGHTED: "sampling weights were used; E0 simulated unweighted samples only",
        OUTSIDE_PREVALENCE: (
            f"the prevalence is outside the range E0 tested ({min(grid.prevalences):g} to "
            f"{max(grid.prevalences):g})"
        ),
        OUTSIDE_BUDGET: (
            f"the share of traffic reviewed is outside the range E0 tested "
            f"({min(grid.budgets_per_10k):g} to {max(grid.budgets_per_10k):g} per {PER:,})"
        ),
        OUTSIDE_ALPHA: (
            f"E0 simulated {100 * (1 - grid.alpha):g}% intervals only, not this interval level"
        ),
        OUTSIDE_BENIGN: (
            f"fewer than {benign / RANGE_FACTOR:,.0f} independent benign runs; E0's smallest "
            f"design had {benign:,}"
        ),
        OUTSIDE_VIOLATIONS: (
            f"fewer than {violations / RANGE_FACTOR:,.0f} independent violation runs; E0's "
            f"smallest design had {violations:,}"
        ),
        CLUSTERED_VIOLATIONS: (
            "violation traces share source runs; E0 simulated independent violations only"
        ),
    }
    if note not in texts:
        raise ValueError(f"unknown E0 support note {note!r}")
    return texts[note]


def describe(found: str, method: str) -> str:
    """One entry of :func:`check` in plain words: a failing cell or a note."""
    if found in NOTES:
        return note_text(found)
    return f"{method} under-covered in E0 cell {found}"


def warning_text(found: str, method: str) -> str:
    """The warning message for one entry of :func:`check`."""
    if found in NOTES:
        return f"{note_text(found)}, so interval coverage is unknown here"
    coverage = load_grid().failing.get(found)
    simulated = "" if coverage is None else f" (simulated coverage {coverage:.3f})"
    return f"{describe(found, method)}{simulated}; see {_links.UNSUPPORTED}"


def check(
    method: str,
    prevalence: float,
    flag_rate: float,
    n_neg: int,
    n_pos: int,
    clustered: bool,
    emit: bool = True,
    metric: str = "budget_recall",
    *,
    n_neg_clusters: int | None = None,
    n_pos_clusters: int | None = None,
    alpha: float | None = None,
) -> tuple[str, ...]:
    """Return (and by default warn about) the E0 cells and notes for a call.

    Args:
        method: Interval method name.
        prevalence: Deployment prevalence.
        flag_rate: Review flag rate.
        n_neg: Benign traces.
        n_pos: Violation traces.
        clustered: Whether benign traces share source runs.
        emit: Emit :class:`UnsupportedCellWarning` for each entry.
        metric: E0 metric family of the call (``budget_recall`` for
            :func:`baserate.estimate.recall_at_budget`).
        n_neg_clusters: Independent benign runs (see :func:`locate`).
        n_pos_clusters: Independent violation runs (see :func:`locate`).
        alpha: Miss probability of the interval (see :func:`locate`).

    Returns:
        Ids of the failing cells at the matched grid point, then pseudo cell
        ids (:data:`NOTES`) for ways the call lies outside what E0 tested.
    """
    loc = locate(
        method,
        prevalence,
        flag_rate,
        n_neg,
        n_pos,
        clustered,
        metric=metric,
        n_neg_clusters=n_neg_clusters,
        n_pos_clusters=n_pos_clusters,
        alpha=alpha,
    )
    if loc is None:
        return ()
    if emit:
        for found in loc.warnings:
            warnings.warn(warning_text(found, method), UnsupportedCellWarning, stacklevel=3)
    return loc.warnings
