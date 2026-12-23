"""base-rate: prevalence-aware evaluation of AI agent monitors.

Entry points, by task (each importable from ``baserate`` directly):

- Read a score file: :func:`read_scores` returns a :class:`ScoreSet`.
- Recall and precision at a review budget: :func:`evaluate` from a score set
  or file (it passes the clusters and weights for you), or
  :func:`recall_at_budget` with :func:`flag_rate_from_budget` from arrays.
- Rates at a fixed decision threshold: :func:`fixed_threshold`.
- Independent runs a claim needs: :func:`zero_fp_runs`,
  :func:`zero_miss_runs`, :func:`fpr_runs_for_power`,
  :func:`recall_runs_for_power`, :func:`joint_plan`, :func:`more_runs_fpr`,
  :func:`more_runs_recall`.
- Two-stage cascades: :func:`sweep_cascade`, :func:`split_by_run`,
  :func:`validate_holdout`.
- A monitor report card: :func:`build_card`, :func:`render_markdown`,
  :func:`render_json`.

The names load on first use, so ``import baserate`` stays light. The full API
is in :mod:`baserate.estimate`, :mod:`baserate.certify`,
:mod:`baserate.cascade`, :mod:`baserate.scores`, and :mod:`baserate.card`;
``baserate.budget``, ``baserate.guard``, and ``baserate.backends`` are the
study's model-call infrastructure, not part of this API.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

__version__ = "1.0.0"

_LAZY: dict[str, str] = {
    "ScoreSet": "baserate.scores",
    "read_scores": "baserate.scores",
    "evaluate": "baserate.card",
    "recall_at_budget": "baserate.estimate",
    "flag_rate_from_budget": "baserate.estimate",
    "fixed_threshold": "baserate.estimate",
    "zero_fp_runs": "baserate.certify",
    "zero_miss_runs": "baserate.certify",
    "fpr_runs_for_power": "baserate.certify",
    "recall_runs_for_power": "baserate.certify",
    "joint_plan": "baserate.certify",
    "more_runs_fpr": "baserate.certify",
    "more_runs_recall": "baserate.certify",
    "sweep_cascade": "baserate.cascade",
    "split_by_run": "baserate.cascade",
    "validate_holdout": "baserate.cascade",
    "build_card": "baserate.card",
    "render_markdown": "baserate.card",
    "render_json": "baserate.card",
}
"""Each entry point and the module that defines it."""

__all__ = [
    "ScoreSet",
    "__version__",
    "build_card",
    "evaluate",
    "fixed_threshold",
    "flag_rate_from_budget",
    "fpr_runs_for_power",
    "joint_plan",
    "more_runs_fpr",
    "more_runs_recall",
    "read_scores",
    "recall_at_budget",
    "recall_runs_for_power",
    "render_json",
    "render_markdown",
    "split_by_run",
    "sweep_cascade",
    "validate_holdout",
    "zero_fp_runs",
    "zero_miss_runs",
]

if TYPE_CHECKING:
    from baserate.card import build_card, evaluate, render_json, render_markdown
    from baserate.cascade import split_by_run, sweep_cascade, validate_holdout
    from baserate.certify import (
        fpr_runs_for_power,
        joint_plan,
        more_runs_fpr,
        more_runs_recall,
        recall_runs_for_power,
        zero_fp_runs,
        zero_miss_runs,
    )
    from baserate.estimate import fixed_threshold, flag_rate_from_budget, recall_at_budget
    from baserate.scores import ScoreSet, read_scores


def __getattr__(name: str) -> Any:
    """Import an entry point on first use (PEP 562)."""
    module = _LAZY.get(name)
    if module is None:
        raise AttributeError(f"module 'baserate' has no attribute {name!r}")
    value = getattr(importlib.import_module(module), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *_LAZY})
