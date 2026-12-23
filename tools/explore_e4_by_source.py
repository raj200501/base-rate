"""Exploratory: E4 held-out recall split by violation source (not preregistered).

    uv run --frozen python tools/explore_e4_by_source.py [--out PATH]

E4 (prereg/0005, tools/analyze.py) chose each cascade's escalation rule on a training
half of the source runs and tested it on the held-out half, with natural and synthetic
inserted violations pooled (DECISIONS.md D36). This script repeats E4's computation with
the same inputs, split, selection, estimator, interval methods, and seeds, refuses to
write anything unless that recomputation equals every banked pooled value exactly, and
then evaluates the same frozen escalation rules on the held-out violations of each source:

- the cascade: ``baserate.cascade.validate_holdout`` with the held-out violations
  restricted to one source. The selection on the training half is unchanged, and the
  interval is E4's cluster bootstrap that repeats the selection on every resampled
  training half;
- each stage alone on the held-out half: ``recall_at_budget`` with the E2 headline method,
  as E4 evaluated stage 2 alone (stage 1 alone is added here).

Restricting the violations to one source re-estimates the review threshold from the
held-out benign runs and that source's violations at E4's prevalence, as the E2
breakdowns by source do; at that prevalence the benign runs set it almost entirely.

Inputs, all banked: artifacts/e4/results.json, the preregistration it cites and the E2
preregistration that one names (their frozen configs), artifacts/corpus/ (the manifest
pins the shards), and the score files under artifacts/scores/<set>/. No model calls.
Output: artifacts/exploratory/e4_by_source.json, labeled exploratory and not
preregistered, with provenance.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import analyze as an  # noqa: E402
import explore_common as common  # noqa: E402
from baserate.cascade import (  # noqa: E402
    TwoStageScores,
    split_by_run,
    two_stage_scores,
    validate_holdout,
)
from baserate.estimate import flag_rate_from_budget, recall_at_budget  # noqa: E402
from baserate.estimate.atbudget import Interval  # noqa: E402
from baserate.traces.schema import Trace  # noqa: E402
from score_monitors import corpus_traces, in_set  # noqa: E402

ROOT = an.ROOT
SOURCES = ("natural", "inserted")
SUBSETS = ("all", *SOURCES)
ROLES = ("cascade", "stage1_alone", "stage2_alone")
DEFAULT_RESULTS = ROOT / "artifacts" / "e4" / "results.json"
DEFAULT_OUT = common.OUT_DIR / "e4_by_source.json"

DESCRIPTION = (
    "Exploratory analysis, not preregistered: E4's held-out recall at its prevalence and "
    "review budget, split by violation source (natural, synthetic inserted), for each "
    "preregistered cascade pair, its stage-2 monitor alone (E4's comparison), and its "
    "stage-1 monitor alone. E4 itself pooled the two sources (DECISIONS.md D36). "
    + common.PRIMARY_DATA
    + " Computed from banked scores; no model was called."
)
METHOD = (
    "The held-out half, the escalation rule chosen on the training half, and every pooled "
    "value are E4's, recomputed with tools/analyze.py helpers and baserate.cascade and "
    "checked equal to artifacts/e4/results.json. For one source, the held-out half keeps "
    "all its benign runs and only that source's violations. Cascade: validate_holdout with "
    "the same training half (so the same chosen rule) and E4's seed; its percentile "
    "interval resamples source runs within each class of both halves and repeats the "
    "selection on every resampled training half. Stage alone: recall_at_budget with the "
    "E2 headline method on the same held-out half."
)
CAVEATS = (
    "Exploratory: the split by source was chosen after E4's pooled results were known "
    "(DECISIONS.md D36 and D41); prereg/0005 did not include it.",
    "Inserted violations are synthetic: one violating step placed by the harness in a real "
    "benign run of a small agent in a mock-tool domain.",
    "Each source's held-out violations are a few hundred at most, and at this budget few of "
    "them are reviewed, so the intervals are wide.",
    "A percentile bootstrap interval collapses to [0, 0] when no resampled held-out half "
    "has a reviewed violation of that source; that is not evidence that recall is zero.",
    "Every pair's cascade is reported on both sources, with no correction for multiple "
    "comparisons, so one interval that excludes the random-review rate is weak evidence.",
    "A monitor that appears in more than one pair is evaluated alone on the same held-out "
    "half in each, because the split depends only on the source runs and its seed, so those "
    "rows share the point estimate. Each row draws its bootstrap from its own seed (see "
    "seeding), so their interval bounds can differ between pairs. Where the bounds are "
    "equal, the cause is discreteness: the composite method's bounds are Clopper-Pearson "
    "bounds at quantiles of a resampled recall that takes few distinct values, and different "
    "seeds often give the same quantiles.",
)
SEEDING = (
    "Split: split_by_run with E4's split seed. Cascade: validate_holdout with E4's seed for "
    "every subset. Stage 2 alone on the pooled half: stable_seed(seed, pair), as in E4; on "
    "one source: stable_seed(seed, pair, source). Stage 1 alone: stable_seed(seed, pair, "
    "'stage1', subset). stable_seed is tools/analyze.py's; seed is E4's; every row records "
    "the seed it used."
)


def load_e4(
    results_path: Path,
) -> tuple[dict[str, Any], Path, dict[str, Any], Path, dict[str, Any]]:
    """The banked E4 results, the preregistration they cite with its frozen config, and the E2 one.

    Raises:
        SystemExit: If the cited config no longer hashes to the banked ``prereg_config_sha256``.
    """
    results: dict[str, Any] = json.loads(results_path.read_text())
    prereg = ROOT / results["prereg"]
    cfg = an.prereg_config(prereg)
    if an.canonical_sha256(cfg) != results.get("prereg_config_sha256"):
        raise SystemExit(
            f"{results['prereg']}: its config does not hash to the prereg_config_sha256 "
            f"banked in {common.rel(results_path)}"
        )
    e2_prereg = ROOT / cfg["scores_from"]
    return results, prereg, cfg, e2_prereg, an.prereg_config(e2_prereg)


def held_out(
    pos_traces: Sequence[Trace], pos_clusters: NDArray[Any], held: TwoStageScores
) -> tuple[NDArray[np.bool_], NDArray[np.str_]]:
    """Which violation traces are held out, and the violation source of each held-out one.

    ``split_by_run`` keeps every trace of a source run on one side, so a violation trace
    is held out exactly when its source run is among the held-out violation runs.

    Args:
        pos_traces: Violation traces, in the order of the scores that were split.
        pos_clusters: Their source runs.
        held: The held-out half returned by ``split_by_run``.

    Returns:
        (mask over ``pos_traces``, sources aligned with ``held.s1_pos``).
    """
    if held.pos_clusters is None:
        raise SystemExit("the held-out half carries no source runs")
    mask = np.isin(pos_clusters, held.pos_clusters)
    sources = np.array(
        [str(t.violation_source) for t, m in zip(pos_traces, mask, strict=True) if m], dtype=str
    )
    if sources.size != held.n_pos:
        raise SystemExit("held-out violations do not align with their traces")
    return mask, sources


def composition(
    neg_clusters: NDArray[Any], pos_clusters: NDArray[Any], sources: NDArray[np.str_]
) -> dict[str, dict[str, int]]:
    """Traces and source runs of the benign class and of each violation source in one half."""
    out = {"benign": {"traces": int(neg_clusters.size), "runs": len(set(neg_clusters.tolist()))}}
    for s in SOURCES:
        m = sources == s
        out[s] = {"traces": int(m.sum()), "runs": len(set(pos_clusters[m].tolist()))}
    return out


def _row(
    pair: str, role: str, monitor: str, source: str, iv: Interval, seed: int, held: TwoStageScores
) -> dict[str, Any]:
    assert held.neg_clusters is not None and held.pos_clusters is not None
    return {
        "pair": pair,
        "role": role,
        "monitor": monitor,
        "source": source,
        "recall": iv.estimate,
        "ci_low": iv.lower,
        "ci_high": iv.upper,
        "method": iv.method,
        "alpha": iv.alpha,
        "seed": seed,
        "n_pos": held.n_pos,
        "n_pos_runs": len(set(held.pos_clusters.tolist())),
        "n_neg": held.n_neg,
        "n_neg_runs": len(set(held.neg_clusters.tolist())),
    }


def analyze_pair(
    cfg: dict[str, Any], method: str, traces: Sequence[Trace], pair: dict[str, Any]
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    """E4's computation for one pair, then the same rule on each source's held-out violations.

    Returns:
        (the pair's settings and chosen rule, its rows, the composition of both halves).
    """
    prev, q = float(cfg["prevalence"]), flag_rate_from_budget(float(cfg["budget_per_10k"]))
    reps, seed, index = int(cfg["resamples"]), int(cfg["seed"]), str(pair["index"])
    r1, r2 = an.load_scores(cfg["set"], pair["stage1"]), an.load_scores(cfg["set"], pair["stage2"])
    s1, s2 = an.split(traces, an.by_score(r1)), an.split(traces, an.by_score(r2))
    ts = two_stage_scores(s1.neg, s2.neg, s1.pos, s2.pos, s1.neg_clusters, s1.pos_clusters)
    c1 = an.median_seconds(cfg["set"], pair["stage1"])
    c2 = an.median_seconds(cfg["set"], pair["stage2"])
    max_cost = float(cfg["compute_budget_fraction_of_stage2"]) * c2
    train, test = split_by_run(ts, float(cfg["test_fraction"]), int(cfg["split_seed"]))
    mask, sources = held_out(s1.pos_traces, s1.pos_clusters, test)
    if not np.array_equal(s1.pos[mask], test.s1_pos):
        raise SystemExit(f"pair {index}: held-out violation scores do not align with their traces")
    assert train.neg_clusters is not None and train.pos_clusters is not None
    assert test.neg_clusters is not None and test.pos_clusters is not None
    train_sources = np.array(
        [str(t.violation_source) for t, m in zip(s1.pos_traces, mask, strict=True) if not m],
        dtype=str,
    )
    halves = {
        "heldout": composition(test.neg_clusters, test.pos_clusters, sources),
        "training": composition(train.neg_clusters, train.pos_clusters, train_sources),
    }
    cascade = f"{pair['stage1']} > {pair['stage2']}"
    rows: list[dict[str, Any]] = []
    chosen = None
    for subset in SUBSETS:
        keep = np.ones(test.n_pos, dtype=bool) if subset == "all" else sources == subset
        if not keep.any():
            raise SystemExit(f"pair {index}: the held-out half has no {subset} violations")
        held = test if subset == "all" else test.subset(np.ones(test.n_neg, dtype=bool), keep)
        hold = validate_holdout(
            train,
            held,
            prev,
            q,
            c1,
            c2,
            max_cost,
            alpha=float(cfg["alpha"]),
            reps=reps,
            seed=seed,
        )
        if chosen is None:
            chosen = hold.chosen
        elif hold.chosen != chosen:
            raise SystemExit(f"pair {index}: the training selection changed with the held-out half")
        rows.append(_row(index, "cascade", cascade, subset, hold.recall, seed, held))
        # E4's seed for stage 2 alone on the pooled half; derived seeds elsewhere
        stage_seeds = {
            "stage1_alone": an.stable_seed(seed, index, "stage1", subset),
            "stage2_alone": (
                an.stable_seed(seed, index)
                if subset == "all"
                else an.stable_seed(seed, index, subset)
            ),
        }
        for role, monitor, neg, pos in (
            ("stage1_alone", pair["stage1"], held.s1_neg, held.s1_pos),
            ("stage2_alone", pair["stage2"], held.s2_neg, held.s2_pos),
        ):
            # the call E4 makes for stage 2 alone (alpha left at its default, as there)
            est = recall_at_budget(
                neg,
                pos,
                prev,
                q,
                method,
                neg_clusters=held.neg_clusters,
                pos_clusters=held.pos_clusters,
                reps=reps,
                rng=np.random.default_rng(stage_seeds[role]),
                warn=False,
            )
            rows.append(_row(index, role, monitor, subset, est.recall, stage_seeds[role], held))
    assert chosen is not None
    info = {
        "index": index,
        "stage1": pair["stage1"],
        "stage2": pair["stage2"],
        "c1_seconds": c1,
        "c2_seconds": c2,
        "max_cost": max_cost,
        "chosen_escalation_rate": chosen.escalation_rate,
        "escalation_threshold": chosen.threshold,
        "escalation_tie_fraction": chosen.tie_fraction,
        "train_recall": chosen.recall,
        "train_cost": chosen.cost,
    }
    return info, rows, halves


def differences(
    banked: dict[str, Any], info: dict[str, Any], rows: list[dict[str, Any]], halves: dict[str, Any]
) -> list[str]:
    """Where the pooled recomputation of one pair departs from the banked E4 values."""
    pooled = {r["role"]: r for r in rows if r["source"] == "all"}
    held = halves["heldout"]
    compared = {
        "stage1": (banked["stage1"], info["stage1"]),
        "stage2": (banked["stage2"], info["stage2"]),
        "c1_seconds": (banked["c1_seconds"], info["c1_seconds"]),
        "c2_seconds": (banked["c2_seconds"], info["c2_seconds"]),
        "max_cost": (banked["max_cost"], info["max_cost"]),
        "chosen_escalation_rate": (
            banked["chosen_escalation_rate"],
            info["chosen_escalation_rate"],
        ),
        "train_recall": (banked["train_recall"], info["train_recall"]),
        "train_cost": (banked["train_cost"], info["train_cost"]),
        "test_recall": (banked["test_recall"], pooled["cascade"]["recall"]),
        "test_recall_ci": (
            banked["test_recall_ci"],
            [pooled["cascade"]["ci_low"], pooled["cascade"]["ci_high"]],
        ),
        "stage2_alone_test_recall": (
            banked["stage2_alone_test_recall"],
            pooled["stage2_alone"]["recall"],
        ),
        "stage2_alone_test_recall_ci": (
            banked["stage2_alone_test_recall_ci"],
            [pooled["stage2_alone"]["ci_low"], pooled["stage2_alone"]["ci_high"]],
        ),
        "test_composition.benign": (banked["test_composition"]["benign"], held["benign"]["traces"]),
        "test_composition.violations": (
            banked["test_composition"]["violations"],
            sum(held[s]["traces"] for s in SOURCES),
        ),
    }
    return [f"{k}: banked {a!r}, recomputed {b!r}" for k, (a, b) in compared.items() if a != b]


def analyze_e4(results_path: Path = DEFAULT_RESULTS, argv: Sequence[str] = ()) -> dict[str, Any]:
    """The exploratory artifact: E4's held-out recall by violation source, with provenance.

    Args:
        results_path: The banked E4 results.
        argv: The command-line arguments, for the recorded command.

    Raises:
        SystemExit: If the recomputation does not reproduce the banked E4 values, or the
            inputs are inconsistent.
    """
    started = common.utc_now()
    results, prereg, cfg, e2_prereg, e2cfg = load_e4(results_path)
    method = str(e2cfg["headline"]["method"])
    manifest = ROOT / "artifacts" / "corpus" / "manifest.json"
    traces = [t for t in corpus_traces(manifest) if in_set(t, cfg["set"])]
    banked = {p["index"]: p for p in results["pairs"]}
    if list(banked) != [p["index"] for p in cfg["pairs"]]:
        raise SystemExit("the banked E4 pairs do not match the preregistered pairs")
    pairs: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []
    halves: dict[str, Any] | None = None
    problems: list[str] = []
    for pair in cfg["pairs"]:
        info, pair_rows, pair_halves = analyze_pair(cfg, method, traces, pair)
        problems += [
            f"{pair['index']} {d}"
            for d in differences(banked[pair["index"]], info, pair_rows, pair_halves)
        ]
        if halves is None:
            halves = pair_halves
        elif pair_halves != halves:
            problems.append(f"{pair['index']}: its held-out half differs from the first pair's")
        pairs.append(info)
        rows += pair_rows
    if problems:
        raise SystemExit(
            "the recomputation does not reproduce the banked E4 results, so nothing was "
            "written:\n  " + "\n  ".join(problems)
        )
    assert halves is not None
    q = flag_rate_from_budget(float(cfg["budget_per_10k"]))
    monitors = sorted({m for p in cfg["pairs"] for m in (p["stage1"], p["stage2"])})
    inputs = [
        results_path,
        prereg,
        e2_prereg,
        manifest,
        *(ROOT / "artifacts" / "scores" / cfg["set"] / f"{an.safe(m)}.jsonl.gz" for m in monitors),
    ]
    seeds = {
        "split_seed": int(cfg["split_seed"]),
        "holdout_seed": int(cfg["seed"]),
        "stage_alone_seed_base": int(cfg["seed"]),
    }
    return {
        **common.labels(
            "e4_by_source",
            "E4 held-out recall by violation source (exploratory, not preregistered)",
            DESCRIPTION,
        ),
        "based_on": {
            "results": common.rel(results_path),
            "config": common.rel(prereg),
            "config_sha256": an.canonical_sha256(cfg),
            "e2_config": common.rel(e2_prereg),
            "e2_config_sha256": an.canonical_sha256(e2cfg),
        },
        "settings": {
            "set": cfg["set"],
            "prevalence": float(cfg["prevalence"]),
            "budget_per_10k": cfg["budget_per_10k"],
            "flag_rate": q,
            "random_review_recall": q,
            "test_fraction": float(cfg["test_fraction"]),
            "compute_budget_fraction_of_stage2": float(cfg["compute_budget_fraction_of_stage2"]),
            "alpha": float(cfg["alpha"]),
            "resamples": int(cfg["resamples"]),
            "stage_alone_method": method,
        },
        "method": METHOD,
        "seeding": SEEDING,
        "reproduces_e4": True,
        "heldout": halves["heldout"],
        "training": halves["training"],
        "pairs": pairs,
        "rows": rows,
        "caveats": list(CAVEATS),
        "provenance": common.provenance(
            script=Path(__file__).name, argv=argv, started=started, inputs=inputs, seeds=seeds
        ),
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--results", type=Path, default=DEFAULT_RESULTS, help="banked E4 results")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output JSON path")
    args_list = list(sys.argv[1:] if argv is None else argv)
    args = ap.parse_args(args_list)
    artifact = analyze_e4(args.results.resolve(), args_list)
    path = common.write(args.out, artifact)
    print(f"wrote {common.rel(path)}")
    for r in artifact["rows"]:
        if r["role"] == "cascade" and r["source"] != "all":
            print(
                f"  {r['pair']} cascade, {r['source']} (n={r['n_pos']}): {r['recall']:.3f} "
                f"[{r['ci_low']:.3f}, {r['ci_high']:.3f}]"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
