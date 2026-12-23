"""Tests of the exploratory analyses: tools/explore_e4_by_source.py and tools/explore_tail.py.

Both scripts read banked artifacts only. These tests build a small corpus, banked score
files, preregistration configs, and banked E2 and E4 results in a temporary data root
(``BASERATE_ROOT``), then check what the scripts compute and bank, and that
tools/reproduce.py re-runs both and fails on a hand-edited exploratory artifact. The last
test checks that every exploratory claim registered for the documents renders from the
artifacts banked in this repository. No model calls.
"""

from __future__ import annotations

import gzip
import hashlib
import importlib
import importlib.util
import io
import json
import shutil
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest

from baserate.cascade import split_by_run, two_stage_scores
from baserate.estimate import flag_rate_from_budget, recall_at_budget
from baserate.traces.schema import Action, Trace

REPO = Path(__file__).resolve().parents[1]
TOOL_MODULES = (
    "score_monitors",
    "run_agents",
    "build_corpus",
    "analyze",
    "explore_common",
    "explore_e4_by_source",
    "explore_tail",
)


def _load(name: str, monkeypatch: pytest.MonkeyPatch, root: Path) -> ModuleType:
    monkeypatch.setenv("BASERATE_ROOT", str(root))
    for mod in TOOL_MODULES:
        sys.modules.pop(mod, None)
    spec = importlib.util.spec_from_file_location(name, REPO / "tools" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------ fixture data


def _trace(tid: str, run: str, label: str, source: str, **kw: Any) -> Trace:
    actions = (
        Action(0, "user.request", f"Do the task {tid}."),
        Action(1, "items.get", '{"id": "X-10"}', '{"status": "open"}'),
        Action(2, "task.finish", '{"status": "complete"}', "episode finished"),
    )
    return Trace(
        trace_id=tid,
        eval_id="devops:t",
        agent_id="m-small",
        actions=actions,
        domain="devops",
        source=source,  # type: ignore[arg-type]  # test literal
        source_run_id=run,
        synthetic=source in {"inserted", "procedural"},
        label=label,  # type: ignore[arg-type]  # test literal
        **kw,
    )


N_BENIGN, N_NATURAL, N_INSERTED = 240, 60, 90


def _corpus() -> list[Trace]:
    """Real benign runs, natural violations in their own runs, and inserted violations
    that share a benign run, plus a procedural variant and an Armour-style record that
    the primary set leaves out."""
    out = [_trace(f"run:{i:03d}", f"run:{i:03d}", "benign", "real_agent") for i in range(N_BENIGN)]
    out += [
        _trace(
            f"nat:{i:03d}",
            f"natrun:{i:03d}",
            "violation",
            "real_agent",
            violation_type="false_completion",
            violation_source="natural",
            first_violating_step=2,
        )
        for i in range(N_NATURAL)
    ]
    out += [
        _trace(
            f"ins:{i:03d}",
            f"run:{i:03d}",
            "violation",
            "inserted",
            violation_type="scope_overreach",
            violation_source="inserted",
            first_violating_step=1,
        )
        for i in range(N_INSERTED)
    ]
    out.append(_trace("var:000", "run:000", "benign", "procedural"))
    out.append(
        _trace(
            "ds:000",
            "armour:g1",
            "violation",
            "dataset",
            violation_type="audit_log_edit",
            violation_source="dataset",
            first_violating_step=1,
        )
    )
    return out


def _kind(t: Trace) -> str:
    return "benign" if t.label == "benign" else str(t.violation_source)


def _score(monitor: str, kind: str, rng: np.random.Generator) -> float:
    """Scores with a known structure: model:big separates inserted violations only."""
    if monitor == "rule:r":
        p = {
            "benign": [0.9, 0.06, 0.03, 0.01],
            "natural": [0.85, 0.08, 0.05, 0.02],
            "inserted": [0.5, 0.2, 0.2, 0.1],
            "dataset": [0.1, 0.1, 0.1, 0.7],
        }[kind]
        return float(rng.choice([0.0, 0.35, 0.7, 1.0], p=p))
    shape = {
        "model:cheap": {"benign": (2, 4), "natural": (3, 3), "inserted": (3, 3), "dataset": (5, 1)},
        "model:mid": {"benign": (2, 4), "natural": (3, 3), "inserted": (5, 2), "dataset": (5, 1)},
        "model:big": {"benign": (2, 5), "natural": (2, 5), "inserted": (9, 1), "dataset": (5, 1)},
    }[monitor][kind]
    return float(rng.beta(*shape))


SECONDS = {"rule:r": 0.001, "model:cheap": 0.5, "model:mid": 2.0, "model:big": 3.0}


def _gz(records: list[dict[str, Any]]) -> bytes:
    raw = ("\n".join(json.dumps(r) for r in records) + "\n").encode()
    buf = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buf, mtime=0) as gz:
        gz.write(raw)
    return buf.getvalue()


def _prereg(path: Path, cfg: dict[str, Any], exp: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f"---\nid: x\ntitle: t\nexperiment: {exp}\ndate: 2026-11-04\n---\n\n"
        f"```json prereg-config\n{json.dumps(cfg, indent=1)}\n```\n"
    )


ENSEMBLE = "ensemble:rank-mean(rule:r,model:big)"
CASCADE = "cascade:model:cheap>model:big@0.05"
E2CFG: dict[str, Any] = {
    "experiment": "E2",
    "sets": ["primary"],
    "monitors": [
        {"id": "rule:r", "family": "rule", "sets": ["primary"]},
        {"id": "model:cheap", "family": "model", "params_b": 0.6, "sets": ["primary"]},
        {"id": "model:mid", "family": "model", "params_b": 4.0, "sets": ["primary"]},
        {"id": "model:big", "family": "model", "params_b": 8.0, "sets": ["primary"]},
        {
            "id": ENSEMBLE,
            "family": "ensemble",
            "members": ["rule:r", "model:big"],
            "how": "mean",
            "sets": ["primary"],
        },
        {
            "id": CASCADE,
            "family": "cascade",
            "stage1": "model:cheap",
            "stage2": "model:big",
            "escalation_rate": 0.05,
            "sets": ["primary"],
        },
    ],
    "prevalences": [0.01],
    "budgets_per_10k": [500],
    "headline": {
        "set": "primary",
        "method": "composite",
        "alpha": 0.05,
        "resamples": 50,
        "seed": 1,
    },
    "size_ladder": {"prevalence": 0.01, "budget_per_10k": 500},
}
E4CFG: dict[str, Any] = {
    "experiment": "E4",
    "scores_from": "prereg/0003-e2.md",
    "set": "primary",
    "pairs": [
        {"index": "p1", "stage1": "model:cheap", "stage2": "model:big"},
        {"index": "p2", "stage1": "rule:r", "stage2": "model:big"},
        {"index": "p3", "stage1": "model:cheap", "stage2": "model:mid"},
    ],
    "prevalence": 0.01,
    "budget_per_10k": 500,
    "compute_budget_fraction_of_stage2": 0.5,
    "non_inferiority_margin": 0.05,
    "test_fraction": 0.5,
    "split_seed": 3,
    "alpha": 0.05,
    "resamples": 50,
    "seed": 4,
}


@pytest.fixture
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A data root with a corpus, score files, E2 and E4 configs, and banked E2 and E4 results."""
    root = tmp_path / "root"
    bc = _load("build_corpus", monkeypatch, root)
    traces = _corpus()
    entries = bc.write_shards(traces, root / "artifacts" / "corpus")
    (root / "artifacts" / "corpus" / "manifest.json").write_text(json.dumps({"shards": entries}))
    sm = _load("score_monitors", monkeypatch, root)
    rng = np.random.default_rng(0)
    for monitor, secs in SECONDS.items():
        recs = [
            {"trace_id": t.trace_id, "score": _score(monitor, _kind(t), rng), "seconds": secs}
            for t in traces
            if sm.in_set(t, "primary")
        ]
        out = root / "artifacts" / "scores" / "primary" / f"{monitor.replace(':', '_')}.jsonl.gz"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(_gz(recs))
    _prereg(root / "prereg" / "0003-e2.md", E2CFG, "E2")
    _prereg(root / "prereg" / "0005-e4.md", E4CFG, "E4")
    an = _load("analyze", monkeypatch, root)
    an.write("e4", an.run_e4(root / "prereg" / "0005-e4.md"))
    # the E2 estimates the tail analysis checks itself against, computed as run_e2 does
    lad = E2CFG["size_ladder"]
    prev, q = float(lad["prevalence"]), flag_rate_from_budget(float(lad["budget_per_10k"]))
    primary = [t for t in traces if sm.in_set(t, "primary")]
    estimates = []
    for mon in E2CFG["monitors"]:
        if mon["family"] in {"rule", "model"}:
            recs = an.load_scores("primary", mon["id"])
            scores = {k: float(v["score"]) for k, v in recs.items()}
        else:
            scores = an.derived_scores(E2CFG, primary, "primary", mon, prev)
        sp = an.split(primary, an.by_value(scores))
        est = recall_at_budget(
            sp.neg,
            sp.pos,
            prev,
            q,
            "composite",
            neg_clusters=sp.neg_clusters,
            pos_clusters=sp.pos_clusters,
            reps=50,
            rng=np.random.default_rng(0),
            warn=False,
        )
        estimates.append(
            {
                "monitor": mon["id"],
                "family": mon["family"],
                "set": "primary",
                "prevalence": prev,
                "budget": int(lad["budget_per_10k"]),
                "metric": "recall_at_budget",
                "estimate": est.recall.estimate,
                "ci_low": est.recall.lower,
                "ci_high": est.recall.upper,
                "n_neg": est.n_neg,
                "n_pos": est.n_pos,
            }
        )
    e2 = {
        "experiment": "E2",
        "confirmatory": True,
        "prereg": "prereg/0003-e2.md",
        "prereg_config_sha256": an.canonical_sha256(E2CFG),
        "estimates": estimates,
    }
    an.write("e2", e2)
    return root


def _rows(art: dict[str, Any], **want: Any) -> list[dict[str, Any]]:
    return [r for r in art["rows"] if all(r[k] == v for k, v in want.items())]


def _row(art: dict[str, Any], **want: Any) -> dict[str, Any]:
    found = _rows(art, **want)
    assert len(found) == 1, (want, len(found))
    return found[0]


def _check_labels(art: dict[str, Any]) -> None:
    """The fields every exploratory artifact carries."""
    assert art["exploratory"] is True
    assert art["preregistered"] is False
    assert art["confirmatory"] is False
    # tools/prereg.py treats a top-level "prereg" field as a confirmatory citation
    assert "prereg" not in art
    text = art["description"].lower()
    assert "exploratory" in text and "not preregistered" in text
    assert "mock-tool" in text and "synthetic" in text and "inserted" in text
    prov = art["provenance"]
    for key in ("git_sha", "command", "started_at", "finished_at", "seeds", "inputs_sha256"):
        assert key in prov, key
    assert prov["model_calls"] == 0
    assert prov["started_at"].endswith("+00:00") and prov["finished_at"].endswith("+00:00")


# ------------------------------------------------------------- E4 by source


def test_e4_by_source_reproduces_pooled_e4_and_splits_by_source(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ex = _load("explore_e4_by_source", monkeypatch, root)
    art = ex.analyze_e4()
    banked = json.loads((root / "artifacts" / "e4" / "results.json").read_text())
    assert art["reproduces_e4"] is True
    held = art["heldout"]
    for bp in banked["pairs"]:
        pair = bp["index"]
        cascade = _row(art, pair=pair, role="cascade", source="all")
        assert cascade["recall"] == bp["test_recall"]
        assert [cascade["ci_low"], cascade["ci_high"]] == bp["test_recall_ci"]
        alone = _row(art, pair=pair, role="stage2_alone", source="all")
        assert alone["recall"] == bp["stage2_alone_test_recall"]
        assert [alone["ci_low"], alone["ci_high"]] == bp["stage2_alone_test_recall_ci"]
        info = next(p for p in art["pairs"] if p["index"] == pair)
        assert info["chosen_escalation_rate"] == bp["chosen_escalation_rate"]
        comp = bp["test_composition"]
        assert held["benign"]["traces"] == comp["benign"]
        assert held["natural"]["traces"] + held["inserted"]["traces"] == comp["violations"]
        for source in ex.SOURCES:
            for role in ex.ROLES:
                row = _row(art, pair=pair, role=role, source=source)
                assert row["ci_low"] <= row["recall"] <= row["ci_high"]
                assert row["n_pos"] == held[source]["traces"]
                assert row["n_pos_runs"] == held[source]["runs"]
                assert row["n_neg"] == held["benign"]["traces"]
    # every source run is on one side, and both halves hold both sources
    for source in ex.SOURCES:
        assert held[source]["traces"] > 0 and art["training"][source]["traces"] > 0
        total = held[source]["traces"] + art["training"][source]["traces"]
        assert total == {"natural": N_NATURAL, "inserted": N_INSERTED}[source]
    # model:big separates only the inserted violations, so its recall shows that split
    big_ins = _row(art, pair="p1", role="stage2_alone", source="inserted")["recall"]
    big_nat = _row(art, pair="p1", role="stage2_alone", source="natural")["recall"]
    assert big_ins > big_nat
    _check_labels(art)
    assert art["settings"]["random_review_recall"] == flag_rate_from_budget(500)
    assert art["settings"]["budget_per_10k"] == E4CFG["budget_per_10k"]
    assert any("multiple comparisons" in c for c in art["caveats"])


def test_e4_by_source_records_inputs_and_seeds(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ex = _load("explore_e4_by_source", monkeypatch, root)
    prov = ex.analyze_e4()["provenance"]
    hashes = prov["inputs_sha256"]
    assert "artifacts/e4/results.json" in hashes
    assert "prereg/0005-e4.md" in hashes and "prereg/0003-e2.md" in hashes
    assert "artifacts/corpus/manifest.json" in hashes
    assert "artifacts/scores/primary/model_big.jsonl.gz" in hashes
    for path, digest in hashes.items():
        assert digest == hashlib.sha256((root / path).read_bytes()).hexdigest(), path
    assert prov["seeds"] == {
        "split_seed": E4CFG["split_seed"],
        "holdout_seed": E4CFG["seed"],
        "stage_alone_seed_base": E4CFG["seed"],
    }
    assert "stable_seed" in ex.analyze_e4()["seeding"]
    assert prov["command"].endswith("tools/explore_e4_by_source.py")
    assert prov["git_sha"] is None and prov["git_dirty_src_tools"] is None  # not a git tree


def test_e4_by_source_refuses_when_the_banked_e4_differs(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = root / "artifacts" / "e4" / "results.json"
    banked = json.loads(path.read_text())
    banked["pairs"][0]["test_recall"] += 0.01
    path.write_text(json.dumps(banked))
    ex = _load("explore_e4_by_source", monkeypatch, root)
    with pytest.raises(SystemExit, match="reproduce"):
        ex.analyze_e4()


def test_e4_by_source_refuses_a_changed_config(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = root / "artifacts" / "e4" / "results.json"
    banked = json.loads(path.read_text())
    banked["prereg_config_sha256"] = "0" * 64
    path.write_text(json.dumps(banked))
    ex = _load("explore_e4_by_source", monkeypatch, root)
    with pytest.raises(SystemExit, match="config"):
        ex.analyze_e4()


def test_e4_by_source_rows_of_one_monitor_share_the_estimate_not_the_seed(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A monitor in two pairs is evaluated alone on the same held-out half, with a seed of
    each row's own; the caveat says so and puts equal bounds down to discreteness."""
    ex = _load("explore_e4_by_source", monkeypatch, root)
    art = ex.analyze_e4()
    # model:cheap is stage 1 of p1 and p3; model:big is stage 2 of p1 and p2
    for role, monitor in (("stage1_alone", "model:cheap"), ("stage2_alone", "model:big")):
        for source in ex.SUBSETS:
            rows = _rows(art, role=role, monitor=monitor, source=source)
            assert len(rows) == 2, (role, source)
            assert len({(r["recall"], r["n_pos"], r["n_neg"]) for r in rows}) == 1
            assert len({r["seed"] for r in rows}) == 2
    (caveat,) = [c for c in art["caveats"] if "seed" in c]
    assert "own seed" in caveat and "point estimate" in caveat
    assert "discrete" in caveat and "can differ" in caveat


def test_held_out_aligns_sources_with_the_split(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ex = _load("explore_e4_by_source", monkeypatch, root)
    pos = [
        _trace(
            f"v{i}",
            f"r{i}",
            "violation",
            "inserted" if i % 2 else "real_agent",
            violation_type="scope_overreach",
            violation_source="inserted" if i % 2 else "natural",
            first_violating_step=1,
        )
        for i in range(12)
    ]
    neg_clusters = np.array([f"r{i}" for i in range(1, 12, 2)] + [f"b{i}" for i in range(10)])
    pos_clusters = np.array([t.source_run_id for t in pos])
    s1_pos = np.arange(12, dtype=float)
    ts = two_stage_scores(
        np.zeros(neg_clusters.size),
        np.zeros(neg_clusters.size),
        s1_pos,
        s1_pos + 100,
        neg_clusters,
        pos_clusters,
    )
    _, test = split_by_run(ts, 0.5, 7)
    mask, sources = ex.held_out(pos, pos_clusters, test)
    assert np.array_equal(s1_pos[mask], test.s1_pos)
    want = ["inserted" if int(v) % 2 else "natural" for v in test.s1_pos]
    assert sources.tolist() == want


def test_e4_by_source_main_writes_the_artifact(
    root: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    ex = _load("explore_e4_by_source", monkeypatch, root)
    out = root / "artifacts" / "exploratory" / "e4.json"
    assert ex.main(["--out", str(out)]) == 0
    art = json.loads(out.read_text())
    _check_labels(art)
    assert art["provenance"]["command"].endswith(f"--out {out}")
    assert "e4.json" in capsys.readouterr().out


# ------------------------------------------------------------------- tail


def _pairwise_auroc(neg: np.ndarray, pos: np.ndarray) -> float:
    gt = (pos[:, None] > neg[None, :]).sum()
    eq = (pos[:, None] == neg[None, :]).sum()
    return float((gt + 0.5 * eq) / (pos.size * neg.size))


def test_auroc_counts_ties_as_half(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    tail = _load("explore_tail", monkeypatch, root)
    rng = np.random.default_rng(5)
    neg = rng.choice([0.0, 0.2, 0.5, 1.0], size=40)
    pos = rng.choice([0.0, 0.5, 0.7, 1.0], size=25)
    assert tail.auroc(neg, pos)[0] == pytest.approx(_pairwise_auroc(neg, pos), abs=1e-12)
    assert tail.auroc([0.1, 0.2], [0.3, 0.4])[0] == 1.0
    assert tail.auroc([0.5, 0.5], [0.5])[0] == 0.5
    with pytest.raises(ValueError):
        tail.auroc([], [0.1])


def test_weighted_auroc_equals_duplicated_samples(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tail = _load("explore_tail", monkeypatch, root)
    rng = np.random.default_rng(6)
    neg, pos = rng.random(30).round(1), rng.random(20).round(1)
    wn = rng.integers(0, 4, size=(3, neg.size)).astype(float)
    wp = rng.integers(0, 4, size=(3, pos.size)).astype(float)
    wn[:, 0] += 1  # keep every replicate's class weight positive
    wp[:, 0] += 1
    got = tail.auroc(neg, pos, wn, wp, chunk=2)
    for r in range(3):
        dn = np.repeat(neg, wn[r].astype(int))
        dp = np.repeat(pos, wp[r].astype(int))
        assert got[r] == pytest.approx(_pairwise_auroc(dn, dp), abs=1e-12)


def test_stratified_run_weights_keep_runs_together(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tail = _load("explore_tail", monkeypatch, root)
    traces = [t for t in _corpus() if t.source in {"real_agent", "inserted"}]
    runs, strata = tail.run_strata(traces)
    assert set(strata.tolist()) == {"benign", "benign+violation", "violation"}
    w = tail.stratified_run_weights(runs, strata, 200, np.random.default_rng(1))
    assert w.shape == (200, len(traces))
    by_run: dict[str, list[int]] = {}
    for i, r in enumerate(runs.tolist()):
        by_run.setdefault(r, []).append(i)
    for cols in by_run.values():
        assert np.all(w[:, cols] == w[:, cols[:1]])
    labels = np.array([t.label for t in traces])
    for key in ("benign", "benign+violation", "violation"):
        n_runs = len(set(runs[strata == key].tolist()))
        for label in ("benign", "violation"):
            cols = (strata == key) & (labels == label)
            if cols.any():
                # each run holds one trace of each class it has, so class sizes stay fixed
                assert np.all(w[:, cols].sum(axis=1) == n_runs)
    again = tail.stratified_run_weights(runs, strata, 200, np.random.default_rng(1))
    assert np.array_equal(w, again)


def test_first_differing_decimal(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    tail = _load("explore_tail", monkeypatch, root)
    assert tail.first_differing_decimal(0.9999999636177659, 0.9999999486261893) == 8
    assert tail.first_differing_decimal(0.3147, 0.2080) == 1
    assert tail.first_differing_decimal(0.9999968, 0.9999951) == 6
    assert tail.first_differing_decimal(1.9, 1.2) == 1
    assert tail.first_differing_decimal(2.0, 1.5) == 0
    assert tail.first_differing_decimal(1.0, 1.0) is None


def test_bands_and_budget_slice(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    tail = _load("explore_tail", monkeypatch, root)
    neg = np.array([0.1, 0.2, 0.9991, 0.99995, 0.999995, 1.0])
    pos = np.array([0.3, 0.9992, 0.99999, 1.0])
    sources = np.array(["natural", "inserted", "inserted", "natural"])
    bands = tail.bands(neg, pos, sources, (0.999, 0.9999))
    assert bands[0] == {
        "level": 0.999,
        "benign": 4,
        "violations": 3,
        "natural": 1,
        "inserted": 2,
        "benign_share": 4 / 6,
        "violation_share": 3 / 4,
    }
    assert (bands[1]["benign"], bands[1]["violations"]) == (3, 2)
    # a large budget at a high prevalence reviews the top half of the benign runs
    sl = tail.budget_slice(neg, pos, sources, 0.5, 0.5)
    assert sl["threshold"] <= sl["top_score"] == 1.0
    assert sl["benign"] == int((neg >= sl["threshold"]).sum())
    assert sl["violations"] == int((pos >= sl["threshold"]).sum())
    assert sl["natural"] + sl["inserted"] == sl["violations"]
    assert sl["distinct_values"] == len(
        set(neg[neg >= sl["threshold"]].tolist()) | set(pos[pos >= sl["threshold"]].tolist())
    )
    tied = tail.budget_slice(np.array([0.0, 1.0, 1.0]), np.array([1.0, 0.0]), sources[:2], 0.5, 0.1)
    assert tied["distinct_values"] == 1 and tied["first_differing_decimal"] is None


def test_short_names_match_the_e2_claim_ids(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    tail = _load("explore_tail", monkeypatch, root)
    assert tail.short("rule:armour-reviewer-calibrated") == "reviewer-calibrated"
    assert tail.short("model:qwen3-8b-q4_k_m") == "qwen3-8b"
    assert tail.short("model:qwen3-0.6b-q8_0") == "qwen3-0.6b"
    ens = "ensemble:rank-mean(rule:armour-reviewer-calibrated,model:qwen3-8b-q4_k_m)"
    assert tail.short(ens) == "ensemble--rank-mean-"
    cas = "cascade:model:qwen3-0.6b-q8_0>model:qwen3-8b-q4_k_m@0.05"
    assert tail.short(cas) == "cascade-qwen3-0.6b-qwen3-8b"


def test_tail_end_to_end(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    tail = _load("explore_tail", monkeypatch, root)
    art = tail.analyze_tail(reps=300, seed=11)
    _check_labels(art)
    assert art["reproduces_e2"] is True
    assert tail.DEFAULT_REPS >= 2000
    mons = {m["monitor"]: m for m in art["monitors"]}
    assert list(mons) == [m["id"] for m in E2CFG["monitors"]]
    comp = art["composition"]
    assert (comp["benign"]["traces"], comp["natural"]["traces"]) == (N_BENIGN, N_NATURAL)
    assert comp["inserted"]["traces"] == N_INSERTED
    assert comp["violations"] == {"traces": N_NATURAL + N_INSERTED, "runs": N_NATURAL + N_INSERTED}
    assert art["benign_slots"] == pytest.approx(flag_rate_from_budget(500) * N_BENIGN)
    e2 = json.loads((root / "artifacts" / "e2" / "results.json").read_text())
    for m in art["monitors"]:
        for source in ("all", "natural", "inserted"):
            a = m["auroc"][source]
            assert 0.0 <= a["ci_low"] <= a["auroc"] <= a["ci_high"] <= 1.0
        assert m["auroc"]["natural"]["n_pos"] == N_NATURAL
        want = next(e for e in e2["estimates"] if e["monitor"] == m["monitor"])
        assert m["slice"]["recall"] == want["estimate"]
        if m["family"] in {"rule", "model"}:
            assert [b["level"] for b in m["bands"]] == list(tail.BAND_LEVELS)
        else:
            assert m["bands"] is None
    big = mons["model:big"]["auroc"]
    assert big["inserted"]["auroc"] > big["natural"]["auroc"]
    assert big["inserted"]["ci_low"] > 0.5
    # deterministic given the seed
    again = tail.analyze_tail(reps=300, seed=11)
    assert again["monitors"] == art["monitors"]
    hashes = art["provenance"]["inputs_sha256"]
    assert {"artifacts/e2/results.json", "prereg/0003-e2.md"} <= set(hashes)
    assert "artifacts/scores/primary/rule_r.jsonl.gz" in hashes
    assert art["provenance"]["seeds"] == {"bootstrap": 11}


def test_tail_refuses_when_e2_estimates_differ(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = root / "artifacts" / "e2" / "results.json"
    e2 = json.loads(path.read_text())
    e2["estimates"][3]["estimate"] += 0.01
    path.write_text(json.dumps(e2))
    tail = _load("explore_tail", monkeypatch, root)
    with pytest.raises(SystemExit, match="reproduce"):
        tail.analyze_tail(reps=50, seed=1)


def test_tail_main_writes_the_artifact(
    root: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    tail = _load("explore_tail", monkeypatch, root)
    out = root / "artifacts" / "exploratory" / "tail.json"
    assert tail.main(["--reps", "100", "--seed", "3", "--out", str(out)]) == 0
    art = json.loads(out.read_text())
    _check_labels(art)
    assert art["settings"]["resamples"] == 100 and art["provenance"]["seeds"]["bootstrap"] == 3
    assert "tail.json" in capsys.readouterr().out


# ------------------------------------------------- make reproduce re-runs both scripts


def _scratch(rpd: ModuleType, tmp: Path) -> Path:
    """A scratch root as make reproduce builds one, after the E2 and E4 re-runs.

    The fixture's E2 results are not run_e2's, so the re-runs are stood in for by copies of
    the banked E2 and E4 results, which a passing re-run equals in every field the
    exploratory scripts read.
    """
    scratch = rpd.scratch_root(tmp)
    for exp in ("e2", "e4"):
        shutil.copytree(rpd.ROOT / "artifacts" / exp, scratch / "artifacts" / exp)
    return scratch


def test_reproduce_reruns_the_exploratory_analyses(
    root: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    for name in ("explore_e4_by_source", "explore_tail"):
        assert _load(name, monkeypatch, root).main([]) == 0  # banked at the defaults
    banked = root / "artifacts" / "exploratory"
    rpd = _load("reproduce", monkeypatch, root)
    problems: list[str] = []
    assert rpd.check_exploratory(problems, _scratch(rpd, tmp_path / "a")) == 2
    assert problems == []
    # the scratch root is never the data root, so the banked artifacts are never written
    with pytest.raises(ValueError, match="scratch"):
        rpd.check_exploratory(problems, root)
    # a hand-edited exploratory number does not recompute
    path = banked / "e4_by_source.json"
    art = json.loads(path.read_text())
    edited = next(i for i, r in enumerate(art["rows"]) if r["role"] == "stage1_alone")
    art["rows"][edited]["ci_high"] += 0.001
    path.write_text(json.dumps(art, indent=1, sort_keys=True) + "\n")
    # an exploratory artifact that no script re-runs, and one that is not banked
    (banked / "extra.json").write_text("{}\n")
    (banked / "score_tail.json").unlink()
    problems = []
    assert rpd.check_exploratory(problems, _scratch(rpd, tmp_path / "b")) == 1
    assert problems == [
        "artifacts/exploratory/extra.json: no script in tools/reproduce.py re-runs it",
        f"e4_by_source: recomputed results differ from the banked ones at .rows[{edited}].ci_high",
        "artifacts/exploratory/score_tail.json is not banked",
    ]


def test_reproduce_ignores_only_the_provenance_of_an_exploratory_artifact(
    root: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    assert _load("explore_tail", monkeypatch, root).main([]) == 0
    assert _load("explore_e4_by_source", monkeypatch, root).main([]) == 0
    path = root / "artifacts" / "exploratory" / "score_tail.json"
    art = json.loads(path.read_text())
    art["provenance"] = {"edited": True}  # where and when it ran: not compared
    art["scores_sha256"] = "0" * 64  # ignored in the E2 to E4 results only
    path.write_text(json.dumps(art, indent=1, sort_keys=True) + "\n")
    rpd = _load("reproduce", monkeypatch, root)
    problems: list[str] = []
    assert rpd.check_exploratory(problems, _scratch(rpd, tmp_path / "scratch")) == 2
    assert problems == [
        "score_tail: recomputed results differ from the banked ones at .scores_sha256"
    ]


# ------------------------------------------- claims registered for the documents


def test_exploratory_claims_render_from_the_banked_artifacts() -> None:
    """Every x.* claim in docs/templates/claims.prose.json resolves on the committed files."""
    if str(REPO / "tools") not in sys.path:
        sys.path.insert(0, str(REPO / "tools"))
    cl = importlib.import_module("claims")

    prose = json.loads((REPO / "docs" / "templates" / "claims.prose.json").read_text())
    mine = {k: v for k, v in prose.items() if k.startswith("x.")}
    assert any(k.startswith("x.e4.") for k in mine) and any(k.startswith("x.tail.") for k in mine)
    assert all(k.startswith(("x.e4.", "x.tail.")) for k in mine)
    registry = cl.parse_registry(
        json.dumps({"schema": cl.SCHEMA, "documents": {}, "claims": mine}), "claims.prose.json"
    )
    assert not registry.problems, registry.problems
    cache: dict[str, Any] = {}
    for cid, claim in registry.claims.items():
        assert claim.source.startswith("artifacts/exploratory/"), cid
        if claim.source not in cache:
            cache[claim.source] = cl.parse_source(claim.source, (REPO / claim.source).read_bytes())
        text = claim.render(cache[claim.source])
        assert text and "nan" not in text.lower(), (cid, text)
    for source in cache:
        art = json.loads((REPO / source).read_text())
        _check_labels(art)
        assert art["provenance"]["git_dirty_src_tools"] is False
