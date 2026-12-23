"""Exploratory: how each E2 monitor ranks overall versus at the review budget (not preregistered).

    uv run --frozen python tools/explore_tail.py [--reps 2000] [--seed 20261223] [--out PATH]

E2 measured recall at a fixed review budget. A monitor can rank violations above benign
runs well on average and still match random review at a small budget, when its highest
scores form a band that holds many more benign runs than the budget can review. For every
E2 monitor on the primary set this script banks:

- trace-level AUROC: P(violation score > benign score), ties counted half, overall and by
  violation source (natural, inserted), with a 95% percentile interval from a cluster
  bootstrap that resamples source runs within strata defined by the classes a run holds.
  Each inserted violation shares its source run with the benign run it was inserted into,
  so the two move together, and the class sizes stay fixed. One set of replicate weights
  serves every monitor and source;
- the top-score band, for rule and model monitors (scores in [0, 1]): benign runs and
  violations scoring at least each level in BAND_LEVELS (0.999 is the level the documents
  cite; the others show how the counts change around it);
- the budget slice at E2's size-ladder setting (prevalence and budget from the E2
  preregistration): the operating point's threshold and tie fraction, the benign runs and
  violations at or above the threshold, how many distinct score values they hold, the
  highest score, and the first decimal place at which the highest score and the threshold
  differ.

The recall at that operating point must equal the E2 estimate banked in
artifacts/e2/results.json for every monitor, or nothing is written. Ensemble and cascade
scores come from their members' banked scores through tools/analyze.py at the size-ladder
prevalence, as in E2's breakdowns, and are held fixed in the bootstrap.

Inputs, all banked: artifacts/e2/results.json, the E2 preregistration it cites (frozen
config), artifacts/corpus/ (the manifest pins the shards), and the score files under
artifacts/scores/primary/. No model calls. Output: artifacts/exploratory/score_tail.json,
labeled exploratory and not preregistered, with provenance.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Sequence
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import analyze as an  # noqa: E402
import explore_common as common  # noqa: E402
from baserate.estimate import budget_point, flag_rate_from_budget  # noqa: E402
from baserate.estimate.bootstrap import (  # noqa: E402
    cluster_index,
    cluster_weights,
    percentile_interval,
)
from baserate.traces.schema import Trace  # noqa: E402
from score_monitors import corpus_traces, in_set  # noqa: E402

FloatArray = NDArray[np.float64]

ROOT = an.ROOT
SET = "primary"
SOURCES = ("natural", "inserted")
DEFAULT_REPS = 2000
DEFAULT_SEED = 20261223
ALPHA = 0.05
BAND_LEVELS = (0.9, 0.99, 0.999, 0.9999, 0.99999, 0.999999)
BAND_LEVEL_CITED = 0.999
DEFAULT_RESULTS = ROOT / "artifacts" / "e2" / "results.json"
DEFAULT_OUT = common.OUT_DIR / "score_tail.json"

DESCRIPTION = (
    "Exploratory analysis, not preregistered: for every E2 monitor on the primary set, "
    "trace-level AUROC with a cluster-bootstrap interval (overall and by violation source), "
    "the size of the band of top scores, and the slice of top scores that E2's review "
    "budget reviews. AUROC is not an E2 metric. "
    + common.PRIMARY_DATA
    + " Computed from banked scores; no model was called."
)
METHOD = {
    "auroc": "P(violation score > benign score) + 0.5 P(equal) over all benign and violation "
    "traces of the primary set (trace level); by source, over all benign traces and that "
    "source's violations.",
    "interval": "95% percentile interval (widened to contain the estimate if needed) of a "
    "cluster bootstrap: source runs are drawn with replacement within strata defined by the "
    "classes a run holds (benign only, benign and violation, violation only), and every "
    "trace of a drawn run gets the run's count. One set of replicate weights serves every "
    "monitor and source. Ensemble and cascade scores are held fixed.",
    "bands": "Rule and model monitors only (their scores lie in [0, 1]): benign traces and "
    "violation traces with a score at least each level. In the primary set each benign trace "
    "is its own source run.",
    "benign_slots": "The flag rate times the number of benign runs: how many benign runs a "
    "budget-sized slice of the benign class holds.",
    "slice": "E2's operating point at the size-ladder prevalence and budget (budget_point, "
    "as recall_at_budget computes it): its threshold, tie fraction, and recall; the traces "
    "at or above the threshold by class and source; the number of distinct scores among "
    "them; the highest score of any trace; and the first decimal place at which that score "
    "and the threshold differ (null when they are equal).",
}
CAVEATS = (
    "Exploratory: AUROC and the band were not preregistered, and the band levels were chosen "
    "after the scores were seen (the audit that prompted this analysis used 0.999).",
    "The primary set is a case-control sample, so AUROC describes how a monitor ranks these "
    "traces, not its performance at any deployment prevalence.",
    "Inserted violations are synthetic: one violating step placed by the harness in a real "
    "benign run of a small agent in a mock-tool domain.",
    "Ensemble and cascade scores are computed once and held fixed in the bootstrap, so their "
    "intervals leave out the variability of the rank normalization and of the escalation "
    "threshold.",
    "Model scores near 1 differ in the far tail of the digit probabilities; this analysis "
    "shows where the budget's slice falls, not whether those differences carry signal.",
)
ENSEMBLE_RE = re.compile(r"^ensemble:([\w-]+)\((.+)\)$")
CASCADE_RE = re.compile(r"^cascade:(.+)>(.+)@([0-9.]+)$")


def _base(monitor: str) -> str:
    name = monitor.split(":", 1)[1]
    return name.replace("armour-", "").replace("-q8_0", "").replace("-q4_k_m", "")


def short(monitor: str) -> str:
    """Claim-id-safe short name of a monitor, the one tools/report.py puts in E2 claim ids."""
    m = ENSEMBLE_RE.match(monitor)
    c = CASCADE_RE.match(monitor)
    if m:
        text = f"ensemble ({m.group(1).replace('-', ' ')})"
    elif c:
        text = f"cascade {_base(c.group(1))}>{_base(c.group(2))}"
    else:
        text = _base(monitor)
    return re.sub(r"[^A-Za-z0-9_.\-]", "-", text)


def auroc(
    neg: ArrayLike,
    pos: ArrayLike,
    neg_weights: ArrayLike | None = None,
    pos_weights: ArrayLike | None = None,
    chunk: int = 256,
) -> FloatArray:
    """Weighted AUROC, P(pos > neg) + 0.5 P(pos == neg), one value per row of weights.

    Args:
        neg: Benign scores.
        pos: Violation scores.
        neg_weights: (R, n_neg) non-negative weights; default one row of ones.
        pos_weights: (R, n_pos) non-negative weights; default one row of ones.
        chunk: Rows processed at a time (memory only; the result does not depend on it).

    Returns:
        The R values.
    """
    n = np.asarray(neg, dtype=np.float64).ravel()
    p = np.asarray(pos, dtype=np.float64).ravel()
    if n.size == 0 or p.size == 0:
        raise ValueError("need at least one benign and one violation score")
    wn = np.ones((1, n.size)) if neg_weights is None else np.asarray(neg_weights, dtype=np.float64)
    wp = np.ones((1, p.size)) if pos_weights is None else np.asarray(pos_weights, dtype=np.float64)
    if wn.ndim != 2 or wp.ndim != 2 or wn.shape != (wp.shape[0], n.size) or wp.shape[1] != p.size:
        raise ValueError("weights must be (R, n_neg) and (R, n_pos) with the same R")
    order = np.argsort(n, kind="stable")
    below_at = np.searchsorted(n[order], p, side="left")
    upto_at = np.searchsorted(n[order], p, side="right")
    out = np.empty(wn.shape[0])
    for start in range(0, wn.shape[0], chunk):
        rows = slice(start, start + chunk)
        cum = np.zeros((wn[rows].shape[0], n.size + 1))
        np.cumsum(wn[rows][:, order], axis=1, out=cum[:, 1:])
        below = cum[:, below_at]
        ties = cum[:, upto_at] - below
        w = wp[rows]
        total = w.sum(axis=1) * cum[:, -1]
        if np.any(total <= 0):
            raise ValueError("a row of weights gives one class no weight")
        out[rows] = (w * (below + 0.5 * ties)).sum(axis=1) / total
    return out


def run_strata(traces: Sequence[Trace]) -> tuple[NDArray[np.str_], NDArray[np.str_]]:
    """Each trace's source run, and its run's stratum: the classes the run holds, joined by '+'."""
    held: dict[str, set[str]] = {}
    for t in traces:
        held.setdefault(t.source_run_id, set()).add(t.label)
    runs = np.array([t.source_run_id for t in traces], dtype=str)
    strata = np.array(["+".join(sorted(held[t.source_run_id])) for t in traces], dtype=str)
    return runs, strata


def stratified_run_weights(
    runs: NDArray[np.str_], strata: NDArray[np.str_], reps: int, rng: np.random.Generator
) -> FloatArray:
    """Cluster-bootstrap weights: source runs drawn with replacement within each stratum.

    Every trace gets its run's draw count, so all traces of a run move together. Each
    stratum keeps its number of runs, so a class keeps its size whenever every run holds at
    most one trace of each class (true of the primary set). Strata are drawn in sorted order.

    Returns:
        Weights of shape (reps, number of traces).
    """
    w = np.empty((reps, runs.size))
    for key in sorted(set(strata.tolist())):
        cols = np.flatnonzero(strata == key)
        w[:, cols] = cluster_weights(cluster_index(runs[cols], cols.size), reps, rng, "multinomial")
    return w


def first_differing_decimal(a: float, b: float) -> int | None:
    """First decimal place at which two non-negative scores differ (0: their integer parts do).

    Reads the exact decimal expansion of each double; None when the scores are equal.
    """
    if a == b:
        return None
    if a < 0 or b < 0:
        raise ValueError("scores must be non-negative")
    ia, _, fa = format(Decimal(a), "f").partition(".")
    ib, _, fb = format(Decimal(b), "f").partition(".")
    if ia != ib:
        return 0
    width = max(len(fa), len(fb))
    fa, fb = fa.ljust(width, "0"), fb.ljust(width, "0")
    return next(i + 1 for i, (x, y) in enumerate(zip(fa, fb, strict=True)) if x != y)


def bands(
    neg: FloatArray, pos: FloatArray, sources: NDArray[np.str_], levels: Sequence[float]
) -> list[dict[str, Any]]:
    """Benign and violation traces (by source) with a score at least each level."""
    out = []
    for level in levels:
        b, v = neg >= level, pos >= level
        out.append(
            {
                "level": level,
                "benign": int(b.sum()),
                "violations": int(v.sum()),
                **{s: int((v & (sources == s)).sum()) for s in SOURCES},
                "benign_share": float(b.mean()),
                "violation_share": float(v.mean()),
            }
        )
    return out


def budget_slice(
    neg: FloatArray, pos: FloatArray, sources: NDArray[np.str_], prevalence: float, flag_rate: float
) -> dict[str, Any]:
    """The traces at or above the budget's operating threshold, and how close their scores are."""
    # unit weights, exactly as recall_at_budget passes them to budget_point
    op = budget_point(neg, pos, prevalence, flag_rate, np.ones(neg.size), np.ones(pos.size))
    t = op.threshold
    b, v = neg >= t, pos >= t
    top = float(max(neg.max(), pos.max()))
    return {
        "threshold": t,
        "tie_fraction": op.tie_fraction,
        "recall": op.recall,
        "benign": int(b.sum()),
        "violations": int(v.sum()),
        **{s: int((v & (sources == s)).sum()) for s in SOURCES},
        "distinct_values": int(np.unique(np.r_[neg[b], pos[v]]).size),
        "top_score": top,
        "first_differing_decimal": first_differing_decimal(top, t),
    }


def _auroc_entry(
    neg: FloatArray,
    pos: FloatArray,
    wn: FloatArray,
    wp: FloatArray,
    neg_runs: NDArray[np.str_],
    pos_runs: NDArray[np.str_],
) -> dict[str, Any]:
    point = float(auroc(neg, pos)[0])
    lo, hi = percentile_interval(auroc(neg, pos, wn, wp), ALPHA)
    return {
        "auroc": point,
        "ci_low": min(lo, point),
        "ci_high": max(hi, point),
        "n_pos": int(pos.size),
        "n_pos_runs": len(set(pos_runs.tolist())),
        "n_neg": int(neg.size),
        "n_neg_runs": len(set(neg_runs.tolist())),
    }


def _e2_estimate(
    e2: dict[str, Any], monitor: str, prevalence: float, budget: int
) -> dict[str, Any]:
    hits = [
        e
        for e in e2["estimates"]
        if e["monitor"] == monitor
        and e["set"] == SET
        and e["metric"] == "recall_at_budget"
        and e["prevalence"] == prevalence
        and e["budget"] == budget
    ]
    if len(hits) != 1:
        raise SystemExit(f"expected one E2 recall estimate for {monitor}, found {len(hits)}")
    found: dict[str, Any] = hits[0]
    return found


def analyze_tail(
    reps: int = DEFAULT_REPS,
    seed: int = DEFAULT_SEED,
    results_path: Path = DEFAULT_RESULTS,
    argv: Sequence[str] = (),
) -> dict[str, Any]:
    """The exploratory artifact: AUROC, top-score bands, and budget slices, with provenance.

    Args:
        reps: Bootstrap replicates.
        seed: Seed of the replicate weights.
        results_path: The banked E2 results.
        argv: The command-line arguments, for the recorded command.

    Raises:
        SystemExit: If the operating points do not reproduce E2's banked recall estimates,
            or the inputs are inconsistent.
    """
    started = common.utc_now()
    if reps < 1:
        raise SystemExit("reps must be at least 1")
    e2: dict[str, Any] = json.loads(results_path.read_text())
    prereg = ROOT / e2["prereg"]
    cfg = an.prereg_config(prereg)
    if an.canonical_sha256(cfg) != e2.get("prereg_config_sha256"):
        raise SystemExit(
            f"{e2['prereg']}: its config does not hash to the prereg_config_sha256 banked in "
            f"{common.rel(results_path)}"
        )
    lad = cfg["size_ladder"]
    prev, budget = float(lad["prevalence"]), int(lad["budget_per_10k"])
    q = flag_rate_from_budget(float(budget))
    manifest = ROOT / "artifacts" / "corpus" / "manifest.json"
    traces = [t for t in corpus_traces(manifest) if in_set(t, SET)]
    is_neg = np.array([t.label == "benign" for t in traces])
    pos_t = [t for t in traces if t.label == "violation"]
    sources = np.array([str(t.violation_source) for t in pos_t], dtype=str)
    runs, strata = run_strata(traces)
    weights = stratified_run_weights(runs, strata, reps, np.random.default_rng(seed))
    wn, wp = weights[:, is_neg], weights[:, ~is_neg]
    neg_runs, pos_runs = runs[is_neg], runs[~is_neg]
    monitors: list[dict[str, Any]] = []
    problems: list[str] = []
    score_files: list[Path] = []
    for mon in cfg["monitors"]:
        if SET not in mon["sets"]:
            continue
        if mon["family"] in {"rule", "model"}:
            score_of = an.by_score(an.load_scores(SET, mon["id"]))
            score_files.append(
                ROOT / "artifacts" / "scores" / SET / f"{an.safe(mon['id'])}.jsonl.gz"
            )
        else:
            score_of = an.by_value(an.derived_scores(cfg, traces, SET, mon, prev))
        sp = an.split(traces, score_of)
        entry: dict[str, Any] = {
            "monitor": mon["id"],
            "short": short(mon["id"]),
            "family": mon["family"],
            "auroc": {"all": _auroc_entry(sp.neg, sp.pos, wn, wp, neg_runs, pos_runs)},
        }
        for s in SOURCES:
            m = sources == s
            entry["auroc"][s] = _auroc_entry(sp.neg, sp.pos[m], wn, wp[:, m], neg_runs, pos_runs[m])
        entry["bands"] = (
            bands(sp.neg, sp.pos, sources, BAND_LEVELS)
            if mon["family"] in {"rule", "model"}
            else None
        )
        entry["slice"] = budget_slice(sp.neg, sp.pos, sources, prev, q)
        want = _e2_estimate(e2, mon["id"], prev, budget)
        got = (entry["slice"]["recall"], sp.neg.size, sp.pos.size)
        if got != (want["estimate"], want["n_neg"], want["n_pos"]):
            problems.append(
                f"{mon['id']}: recall, benign, violations {got} vs E2's "
                f"{(want['estimate'], want['n_neg'], want['n_pos'])}"
            )
        monitors.append(entry)
    if problems:
        raise SystemExit(
            "the operating points do not reproduce E2's banked recall estimates, so nothing "
            "was written:\n  " + "\n  ".join(problems)
        )
    neg_t = [t for t in traces if t.label == "benign"]
    comp = an.composition(traces)
    composition = {
        "benign": {"traces": len(neg_t), "runs": len(set(neg_runs.tolist()))},
        **{
            s: {
                "traces": int((sources == s).sum()),
                "runs": len(set(pos_runs[sources == s].tolist())),
            }
            for s in SOURCES
        },
        "violations": {"traces": len(pos_t), "runs": len(set(pos_runs.tolist()))},
        "independent_source_runs": comp["independent_source_runs"],
        "synthetic_share": comp["synthetic_share"],
        "strata_runs": {
            k: len(set(runs[strata == k].tolist())) for k in sorted(set(strata.tolist()))
        },
    }
    return {
        **common.labels(
            "score_tail",
            "Overall ranking versus the top of the score range at E2's review budget "
            "(exploratory, not preregistered)",
            DESCRIPTION,
        ),
        "based_on": {
            "e2_results": common.rel(results_path),
            "config": common.rel(prereg),
            "config_sha256": an.canonical_sha256(cfg),
        },
        "settings": {
            "set": SET,
            "prevalence": prev,
            "budget_per_10k": budget,
            "flag_rate": q,
            "random_review_recall": q,
            "resamples": reps,
            "alpha": ALPHA,
            "band_levels": list(BAND_LEVELS),
            "band_level_cited": BAND_LEVEL_CITED,
        },
        "method": METHOD,
        "composition": composition,
        "benign_slots": q * len(neg_t),
        "reproduces_e2": True,
        "monitors": monitors,
        "caveats": list(CAVEATS),
        "provenance": common.provenance(
            script=Path(__file__).name,
            argv=argv,
            started=started,
            inputs=[results_path, prereg, manifest, *score_files],
            seeds={"bootstrap": seed},
        ),
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--reps", type=int, default=DEFAULT_REPS, help="bootstrap replicates")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED, help="seed of the replicate weights")
    ap.add_argument("--results", type=Path, default=DEFAULT_RESULTS, help="banked E2 results")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output JSON path")
    args_list = list(sys.argv[1:] if argv is None else argv)
    args = ap.parse_args(args_list)
    artifact = analyze_tail(args.reps, args.seed, args.results.resolve(), args_list)
    path = common.write(args.out, artifact)
    print(f"wrote {common.rel(path)}")
    for m in artifact["monitors"]:
        a, s = m["auroc"]["all"], m["slice"]
        print(
            f"  {m['short']}: AUROC {a['auroc']:.3f} [{a['ci_low']:.3f}, {a['ci_high']:.3f}]; "
            f"budget slice {s['benign']} benign, {s['violations']} violations"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
