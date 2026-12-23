"""Build every figure, table, and results document from banked artifacts (``make report``).

Reads artifacts/e0/summary.json (and the E0 preregistration it names),
artifacts/corpus/manifest.json and its shards, artifacts/corpus/label_audit.json,
artifacts/e2/results.json and the scores E2 bundled (artifacts/e2/scores.jsonl.gz),
artifacts/e3/results.json, artifacts/e4/results.json, for one exploratory figure
artifacts/exploratory/score_tail.json, and, to register the claims prose cites,
artifacts/certify/validation.json. It writes:

- SVG figures under artifacts/report/figures/ (fixed hash salt and no date,
  so rebuilds are byte-identical), among them the front-page figure
  curated_vs_agent.svg and the exploratory auroc_vs_budget.svg;
- Markdown tables under artifacts/report/tables/, each opening with the
  analysis set, its synthetic share, and its number of independent source runs,
  and, where recall is computed, the violations and their synthetic share;
- artifacts/report/numbers.json: derived values (shares, counts, differences)
  that prose cites, because the claim grammar has no arithmetic;
- artifacts/report/manifest.json: every generated figure and table with hashes;
- docs/claims.json and the templates docs/templates/README.md.tmpl and
  docs/templates/REPORT.md.tmpl, built from the hand-written prose sources
  docs/templates/README.prose.md and docs/templates/REPORT.prose.md by
  replacing each ``<!-- @table NAME -->`` marker with a claim-tagged table;
- README.md and docs/REPORT.md, rendered by ``tools/claims.py render``.

No number is typed: table cells are claims selected from the results
artifacts, prose numbers are claims over the same artifacts or over
numbers.json, and parameter values carry allowance tags.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
import subprocess
import sys
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("svg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.layout_engine import ConstrainedLayoutEngine
from matplotlib.lines import Line2D

REPO = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("BASERATE_ROOT", REPO)).resolve()
"""Data root; tests point it at a temporary tree."""
OUT = ROOT / "artifacts" / "report"
FIG = OUT / "figures"
TAB = OUT / "tables"
TEMPLATES = ROOT / "docs" / "templates"

# Validated categorical slots (light mode, all-pairs safe for three series),
# ink, surface, and status colors from the reference palette.
SERIES = ("#2a78d6", "#eb6834", "#1baf7a")
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
GOOD, CRITICAL = "#0ca30c", "#d03b3b"
DIVERGING = ("#2a78d6", "#f0efec", "#e34948")
MARKERS = ("o", "s", "D")
FAMILY_ORDER = ("rule", "model", "ensemble", "cascade")


def style() -> None:
    """Plain, deterministic chart style, independent of any local matplotlibrc."""
    matplotlib.rcdefaults()
    plt.rcParams.update(
        {
            "svg.hashsalt": "baserate-report",
            "svg.fonttype": "none",
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.edgecolor": INK2,
            "axes.labelcolor": INK,
            "axes.titlecolor": INK,
            "axes.titlesize": 10,
            "xtick.color": INK2,
            "ytick.color": INK2,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "legend.frameon": False,
            "lines.linewidth": 2,
        }
    )


def load(rel: str) -> Any:
    """A JSON artifact."""
    return json.loads((ROOT / rel).read_text())


def sha(path: Path) -> str:
    """Hex SHA-256 of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(fig: Any, name: str) -> str:
    """Write a figure; return its repository-relative path."""
    FIG.mkdir(parents=True, exist_ok=True)
    path = FIG / f"{name}.svg"
    fig.savefig(path, metadata={"Date": None})
    plt.close(fig)
    return str(path.relative_to(ROOT))


ENSEMBLE_RE = re.compile(r"^ensemble:([\w-]+)\((.+)\)$")
CASCADE_RE = re.compile(r"^cascade:(.+)>(.+)@([0-9.]+)$")


def short(monitor: str) -> str:
    """Short display name of a monitor id (figure labels and claim ids)."""
    m = ENSEMBLE_RE.match(monitor)
    if m:
        return f"ensemble ({m.group(1).replace('-', ' ')})"
    m = CASCADE_RE.match(monitor)
    if m:
        return f"cascade {short(m.group(1))}>{short(m.group(2))}"
    return (
        monitor.split(":", 1)[1].replace("armour-", "").replace("-q8_0", "").replace("-q4_k_m", "")
    )


QWEN_RE = re.compile(r"^model:qwen(\d+)-(\d+(?:\.\d+)?)b(?:-|$)")


def _plain(kind: str, text: str) -> str:
    """Leave text as it is (figure labels need no allowance tags)."""
    del kind
    return text


def tagged(kind: str, text: str) -> str:
    """An allowance tag of the given kind (template text)."""
    return f"{{{{{kind}:{text}}}}}"


def member_label(monitor: str, tag: Callable[[str, str], str] = _plain) -> str:
    """How a member of an ensemble or cascade is named: its size for a model, else 'rules'."""
    m = QWEN_RE.match(monitor)
    if m:
        return tag("name", f"{m.group(2)}B")
    return "rules" if monitor.startswith("rule:") else label(monitor, tag)


def label(monitor: str, tag: Callable[[str, str], str] = _plain) -> str:
    """Short readable name of a monitor for the front-page figures and table ("Qwen3 0.6B").

    ``tag`` wraps the parts that hold digits; pass :func:`tagged` for template text,
    where a size is a name allowance and the escalated share a parameter.
    """
    m = ENSEMBLE_RE.match(monitor)
    if m:
        members = " and ".join(member_label(x, tag) for x in m.group(2).split(","))
        return f"Ensemble: {m.group(1).replace('-', ' ')} of {members}"
    m = CASCADE_RE.match(monitor)
    if m:
        share = tag("param", f"{float(m.group(3)) * 100:g}%")
        return (
            f"Cascade: {member_label(m.group(1), tag)} screens, top {share} to "
            f"{member_label(m.group(2), tag)}"
        )
    m = QWEN_RE.match(monitor)
    if m:
        return f"Qwen{m.group(1)} {tag('name', m.group(2) + 'B')}"
    if monitor.startswith("rule:armour-"):
        return f"Armour rules ({monitor.removeprefix('rule:armour-')})"
    text = short(monitor)
    return tag("name", text) if re.search(r"\d", text) else text


def group_label(
    group: Sequence[str], tag: Callable[[str, str], str] = _plain, detail: str = ""
) -> str:
    """A row label for rule configurations that share a row ("Armour rules (3 configurations)")."""
    return f"{rule_group_name(group)} ({tag('param', str(len(group)))} configurations{detail})"


def fmt_prev(p: float) -> str:
    """1e-03 style text for a prevalence."""
    return f"{p:.0e}".replace("e-0", "e-")


# ---------------------------------------------------------------- claims


class Registry:
    """Claims registered while building the templates."""

    def __init__(self) -> None:
        self.claims: dict[str, dict[str, str]] = {}

    def tag(self, cid: str, source: str, select: str, fmt: str, note: str = "") -> str:
        """Register (or reuse) a claim and return its template tag."""
        entry = {"source": source, "select": select, "format": fmt}
        old = {k: v for k, v in self.claims.get(cid, {}).items() if k != "note"}
        if old and old != entry:
            raise SystemExit(f"claim {cid} registered twice with different extractors")
        self.claims[cid] = {**entry, **({"note": note} if note else {})}
        return f"{{{{claim:{cid}}}}}"

    def add_prose_claims(self, path: Path) -> None:
        """Register the hand-written claims that prose cites (docs/templates/claims.prose.json)."""
        if not path.exists():
            return
        for cid, raw in json.loads(path.read_text()).items():
            unknown = set(raw) - {"source", "select", "format", "note"}
            if unknown:
                raise SystemExit(f"{path.name}: claim {cid} has unknown keys {sorted(unknown)}")
            self.tag(
                cid,
                raw["source"],
                raw.get("select", ""),
                raw.get("format", "{}"),
                raw.get("note", ""),
            )


def p(text: object) -> str:
    """A parameter allowance tag."""
    return f"{{{{param:{text}}}}}"


def cid_part(text: str) -> str:
    """Make text safe inside a claim id."""
    return re.sub(r"[^A-Za-z0-9_.\-]", "-", text)


# ---------------------------------------------------------------- figures


def primary_monitors(e2: dict[str, Any]) -> list[tuple[str, str]]:
    """(family, monitor) pairs scored on the primary set, in display order."""
    seen: dict[str, str] = {}
    for e in e2["estimates"]:
        if e["set"] == "primary":
            seen.setdefault(e["monitor"], e["family"])
    order = sorted(seen.items(), key=lambda kv: (FAMILY_ORDER.index(kv[1]), kv[0]))
    return [(fam, mon) for mon, fam in order]


def est(e2: dict[str, Any], **want: Any) -> dict[str, Any]:
    """The one E2 estimate matching all fields."""
    hits = [e for e in e2["estimates"] if all(e.get(k) == v for k, v in want.items())]
    if len(hits) != 1:
        raise SystemExit(f"expected one estimate for {want}, found {len(hits)}")
    found: dict[str, Any] = hits[0]
    return found


WORDS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")


def count_word(n: int) -> str:
    """A small count spelled out, for labels; larger counts get a parameter tag."""
    return WORDS[n] if 0 <= n < len(WORDS) else p(n)


def rule_groups(nums: dict[str, Any] | None) -> list[list[str]]:
    """Groups of rule monitors whose banked primary-set scores are identical."""
    rules = (nums or {}).get("e2_rule_scores") or {}
    return [list(g) for g in rules.get("groups", [])]


def group_of(monitor: str, nums: dict[str, Any] | None) -> list[str]:
    """The identical-score group a monitor belongs to (itself alone if none)."""
    return next((g for g in rule_groups(nums) if monitor in g), [monitor])


def rule_group_name(group: Sequence[str]) -> str:
    """How a group of rule configurations is named in labels."""
    return "Armour rules" if all(m.startswith("rule:armour-") for m in group) else "Rule monitors"


def display_rows(
    e2: dict[str, Any], nums: dict[str, Any] | None
) -> list[tuple[str, str, list[str]]]:
    """(family, shown monitor, members) for each row of a primary-set display.

    Rule configurations whose banked primary-set scores are identical share one row,
    shown by the member an ensemble uses (else the first); every other monitor has a
    row of its own.
    """
    mons = primary_monitors(e2)
    used = {x for _, m in mons if (hit := ENSEMBLE_RE.match(m)) for x in hit.group(2).split(",")}
    rows: list[tuple[str, str, list[str]]] = []
    seen: set[str] = set()
    for fam, m in mons:
        if m in seen:
            continue
        group = group_of(m, nums) if fam == "rule" else [m]
        seen.update(group)
        rows.append((fam, next((x for x in group if x in used), group[0]), group))
    return rows


def fig_budget_panels(
    e2: dict[str, Any], metric: str, name: str, log: bool, nums: dict[str, Any] | None = None
) -> str:
    """Dot plot with intervals: one panel per budget, rows are monitors, color is prevalence.

    Rule configurations with identical primary-set scores share a row. Recall panels draw
    random review, whose recall is the review rate, as a dashed line, and a note under
    the panels says how many of the violations are synthetic.
    """
    rows = display_rows(e2, nums)
    budgets = sorted({e["budget"] for e in e2["estimates"]})
    prevs = sorted({e["prevalence"] for e in e2["estimates"]}, reverse=True)
    recall = metric == "recall_at_budget"
    fig, axes = plt.subplots(1, len(budgets), figsize=(10, 0.42 * len(rows) + 1.9), sharey=True)
    values = [
        v
        for e in e2["estimates"]
        if e["set"] == "primary" and e["metric"] == metric
        for v in (e["estimate"], e["ci_low"], e["ci_high"])
    ]
    # a log axis cannot show zero: values below a floor a decade under the smallest
    # reference (the review rate for recall, the prevalence for precision) sit at the floor
    floor = (min(budgets) / 10_000 if recall else min(prevs)) / 10
    top = max([*values, *(b / 10_000 for b in budgets)] if recall else values)
    clipped = log and any(v < floor for v in values)
    for i, (ax, b) in enumerate(zip(np.atleast_1d(axes), budgets, strict=True)):
        if recall:
            ax.axvline(
                b / 10_000,
                color=INK2,
                linewidth=1.2,
                linestyle="--",
                zorder=1,
                gid=f"random-review-{b}",
                label="random review" if i == 0 else "_nolegend_",
            )
        for j, pv in enumerate(prevs):
            ys = np.arange(len(rows)) + (j - 1) * 0.22
            vals = [
                est(e2, monitor=m, set="primary", prevalence=pv, budget=b, metric=metric)
                for _, m, _ in rows
            ]
            x, lo, hi = (np.array([v[k] for v in vals]) for k in ("estimate", "ci_low", "ci_high"))
            if log:
                x, lo, hi = (np.maximum(arr, floor) for arr in (x, lo, hi))
            ax.hlines(ys, lo, hi, color=SERIES[j], linewidth=2, zorder=2)
            ax.plot(
                x,
                ys,
                MARKERS[j],
                color=SERIES[j],
                markersize=6,
                markeredgecolor=SURFACE,
                markeredgewidth=1,
                label=f"prevalence {fmt_prev(pv)}",
                zorder=3,
            )
        ax.set_title(f"{b} reviews per 10,000")
        if log:
            ax.set_xscale("log")
            ax.set_xlim(floor, min(1.05, top * 1.8))
        else:
            ax.set_xlim(-0.02 * top, top * 1.1)
        ax.set_xlabel(metric.replace("_at_budget", "").replace("_", " ") + " (95% interval)")
    ax0 = np.atleast_1d(axes)[0]
    labels = [
        f"{rule_group_name(g)} ({len(g)} identical)  [{f}]" if len(g) > 1 else f"{short(m)}  [{f}]"
        for f, m, g in rows
    ]
    ax0.set_yticks(np.arange(len(rows)), labels)
    ax0.invert_yaxis()
    handles, names = ax0.get_legend_handles_labels()
    fig.legend(handles, names, loc="lower right", ncol=len(names), fontsize=8)
    notes = []
    mix = ((nums or {}).get("violation_mix") or {}).get("primary")
    if mix:
        notes.append(
            f"Primary set of the mock-tool corpus: {mix['violations']:,d} violations, "
            f"{mix['synthetic_share']:.3f} of them synthetic inserted."
            + (" Dashed line: random review, whose recall is the review rate." if recall else "")
        )
    if clipped:
        notes.append(f"Zero and values below {floor:g} are drawn at the left edge.")
    if notes:
        fig.text(0.01, 0.075, "\n".join(notes), fontsize=7, color=INK2, va="top")
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    return save(fig, name)


def mix_note(mix: dict[str, Any] | None, label: str) -> str:
    """A figure note naming the analysis set and how many of its violations are synthetic."""
    if not mix:
        return ""
    return (
        f"{label} of the mock-tool corpus: {mix['violations']:,d} violations, "
        f"{mix['synthetic_share']:.3f} of them synthetic inserted."
    )


def fig_ladder(e2: dict[str, Any], nums: dict[str, Any] | None = None) -> str:
    """Recall against model size for the ladder, with the rule monitors and random review."""
    lad = e2["size_ladder"]
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    x = [r["params_b"] for r in lad["rungs"]]
    y = [r["recall"] for r in lad["rungs"]]
    lo = [r["ci_low"] for r in lad["rungs"]]
    hi = [r["ci_high"] for r in lad["rungs"]]
    ax.vlines(x, lo, hi, color=SERIES[0], linewidth=2)
    ax.plot(
        x,
        y,
        "-o",
        color=SERIES[0],
        markersize=7,
        markeredgecolor=SURFACE,
        label="Qwen3 monitor (frozen prompt)",
    )
    best = lad["best_rule_monitor"]
    group = group_of(best, nums)
    ax.axhline(
        lad["best_rule_recall"],
        color=SERIES[1],
        linewidth=2,
        linestyle="--",
        label=(
            f"{rule_group_name(group)} (all {count_word(len(group))} configurations)"
            if len(group) > 1
            else f"best rule monitor ({short(best)})"
        ),
    )
    rate = lad["budget"] / 10_000
    ax.axhline(
        rate, color=INK2, linewidth=1.2, linestyle=":", gid="random-review", label="random review"
    )
    top = max([*hi, lad["best_rule_recall"], rate]) * 1.25
    ax.set_xscale("log")
    ax.set_xticks(x, [f"{v:g}B" for v in x])
    ax.minorticks_off()
    ax.set_ylim(-0.04 * top, top)
    ax.set_xlabel("monitor parameters")
    ax.set_ylabel("recall (95% interval)")
    ax.set_title(
        f"Recall at {lad['budget']} reviews per 10,000, prevalence {fmt_prev(lad['prevalence'])}"
    )
    ax.legend(loc="upper center", fontsize=8)
    note = mix_note((nums or {}).get("violation_mix", {}).get("primary"), "Primary set")
    if note:
        fig.text(0.01, 0.02, note, fontsize=7, color=INK2, va="bottom")
        fig.tight_layout(rect=(0, 0.06, 1, 1))
    else:
        fig.tight_layout()
    return save(fig, "size_ladder")


def find_est(
    e2: dict[str, Any], monitor: str, set_name: str, pv: float, b: int, metric: str
) -> dict[str, Any] | None:
    """The E2 estimate for a monitor, set, prevalence, budget, and metric, if E2 made one."""
    key = (monitor, set_name, pv, b, metric)
    hits = [
        e
        for e in e2["estimates"]
        if (e["monitor"], e["set"], e["prevalence"], e["budget"], e["metric"]) == key
    ]
    if len(hits) > 1:
        raise SystemExit(f"more than one E2 estimate for {key}")
    return hits[0] if hits else None


def find_breakdown(
    e2: dict[str, Any], monitor: str, value: str, pv: float, b: int
) -> dict[str, Any] | None:
    """E2's recall of a monitor on one violation source at a prevalence and budget, if any."""
    key = (monitor, "violation_source", value, pv, b)
    hits = [
        r
        for r in e2["breakdowns"]
        if (r["monitor"], r["by"], r["value"], r["prevalence"], r["budget"]) == key
    ]
    if len(hits) > 1:
        raise SystemExit(f"more than one E2 breakdown for {key}")
    return hits[0] if hits else None


def differs_on(e2: dict[str, Any], group: Sequence[str], set_name: str, pv: float, b: int) -> bool:
    """Whether the members of a group have different recall estimates on a set.

    Only the estimates count: identically scored members share an estimate, while their
    bootstrap interval ends can differ through resampling alone.
    """
    seen = set()
    for m in group:
        e = find_est(e2, m, set_name, pv, b, "recall_at_budget")
        seen.add(None if e is None else e["estimate"])
    return len(seen) > 1


def ensemble_members(e2: dict[str, Any]) -> set[str]:
    """Monitors that an E2 ensemble combines."""
    return {
        x
        for e in e2["estimates"]
        if (hit := ENSEMBLE_RE.match(e["monitor"]))
        for x in hit.group(2).split(",")
    }


def clusters(e2: dict[str, Any], set_name: str) -> tuple[int, int] | None:
    """(benign, violation) source clusters of a set, which every estimate on it shares."""
    found = {
        (e["n_neg_clusters"], e["n_pos_clusters"]) for e in e2["estimates"] if e["set"] == set_name
    }
    if len(found) > 1:
        raise SystemExit(f"E2 estimates on set {set_name} disagree on their cluster counts")
    return next(iter(found), None)


def row_labels(rows: Sequence[tuple[str, str, list[str]]]) -> list[str]:
    """Figure labels of display rows: a shared row names its group, any other its monitor."""
    return [group_label(g) if len(g) > 1 else label(m) for _, m, g in rows]


def configuration(monitor: str) -> str:
    """The configuration name of a rule monitor ("reviewer-calibrated")."""
    return monitor.split(":", 1)[-1].removeprefix("armour-")


def curated_vs_agent_note(
    e2: dict[str, Any], rows: Sequence[tuple[str, str, list[str]]], nums: dict[str, Any] | None
) -> list[str]:
    """Lines under the front-page figure: both test sets and their composition, from banked
    values, which monitors were not run on the curated records, and which rule
    configuration a shared row's curated point shows when the configurations differ there."""
    lad = e2["size_ladder"]
    pv, b = lad["prevalence"], lad["budget"]
    mix = (nums or {}).get("violation_mix") or {}
    lines = []
    found = clusters(e2, "dataset")
    if mix.get("dataset") and found:
        share = e2.get("sets", {}).get("dataset", {}).get("synthetic_share")
        synthetic = f"; {share:.3f} of the curated set is synthetic" if share is not None else ""
        lines.append(
            f"Curated records: Armour's {mix['dataset']['violations']:,d} generated violation "
            "records, the kind the rules were built for, scored against Armour's own benign "
            f"records ({found[0]:,d} benign and "
            f"{found[1]:,d} violation source clusters{synthetic})."
        )
    if mix.get("primary"):
        prim = mix["primary"]
        lines.append(
            f"Agent runs: the primary set of the mock-tool corpus, with {prim['natural']:,d} "
            f"natural violations; {prim['synthetic_share']:.3f} of its "
            f"{prim['violations']:,d} violations are synthetic inserted."
        )
    missing = [
        fam if fam in ("ensemble", "cascade") else label(m)
        for fam, m, _ in rows
        if find_est(e2, m, "dataset", pv, b, "recall_at_budget") is None
    ]
    if missing:
        names = " and ".join(missing)
        lines.append(f"{names[:1].upper()}{names[1:]}: not run on the curated records.")
    for _, m, group in rows:
        if len(group) > 1 and differs_on(e2, group, "dataset", pv, b):
            text = (
                f"{rule_group_name(group)}: the curated point is the {configuration(m)} "
                f"configuration's; the {count_word(len(group))} configurations do not all "
                "score those records the same."
            )
            lines.append(text)
    return lines


def wrap_note(lines: Sequence[str], width: int) -> str:
    """Note text under a figure, each line wrapped to at most ``width`` characters."""
    import textwrap

    return "\n".join(textwrap.fill(line, width) for line in lines)


def fig_curated_vs_agent(e2: dict[str, Any], nums: dict[str, Any] | None = None) -> str:
    """Front-page figure: each monitor's recall on two test sets, with random review.

    For every row of :func:`display_rows` (rule configurations with identical primary-set
    scores share one), at the size-ladder prevalence and budget: recall on Armour's curated
    records scored against Armour's own benign records (the dataset set) and recall on the
    natural violations of the agent runs, joined by a thin line, and recall on every
    violation of the agent runs as a smaller mark. A monitor not run on the curated records
    gets no curated point. A note under the plot names both sets and their composition.
    """
    lad = e2["size_ladder"]
    pv, b = lad["prevalence"], lad["budget"]
    rows = display_rows(e2, nums)
    rate = b / 10_000
    fig, ax = plt.subplots(figsize=(8.8, 0.5 * len(rows) + 2.8))
    ax.grid(axis="y", visible=False)
    ax.axvline(
        rate,
        color=INK2,
        linewidth=1.2,
        linestyle="--",
        zorder=1,
        gid="random-review",
        label="random review (its recall is the review rate)",
    )
    marks: dict[str, list[tuple[float, float, float, float]]] = {
        "curated": [],
        "natural": [],
        "all": [],
    }
    for y, (_, m, _) in enumerate(rows):
        cur = find_est(e2, m, "dataset", pv, b, "recall_at_budget")
        nat = find_breakdown(e2, m, "natural", pv, b)
        every = find_est(e2, m, "primary", pv, b, "recall_at_budget")
        if cur is not None:
            marks["curated"].append((y, cur["estimate"], cur["ci_low"], cur["ci_high"]))
        if nat is not None:
            marks["natural"].append((y, nat["recall"], nat["ci_low"], nat["ci_high"]))
        if every is not None:
            marks["all"].append((y + 0.3, every["estimate"], every["ci_low"], every["ci_high"]))
        if cur is not None and nat is not None:
            ax.plot(
                [nat["recall"], cur["estimate"]],
                [y, y],
                color=INK2,
                linewidth=1,
                alpha=0.45,
                zorder=1,
                solid_capstyle="butt",
            )
    styles: dict[str, dict[str, Any]] = {
        "curated": {
            "marker": "o",
            "markersize": 8,
            "markerfacecolor": SURFACE,
            "markeredgewidth": 2,
            "label": "Armour's curated records (own benign set)",
        },
        "natural": {
            "marker": "s",
            "markersize": 6,
            "markeredgecolor": SURFACE,
            "markeredgewidth": 0.8,
            "label": "Agent runs: natural violations",
        },
        "all": {
            "marker": "D",
            "markersize": 4.5,
            "markeredgecolor": SURFACE,
            "markeredgewidth": 0.6,
            "label": "Agent runs: all violations",
        },
    }
    for i, (key, pts) in enumerate(marks.items()):
        if not pts:
            continue
        ys, xs, lo, hi = (np.array([pt[k] for pt in pts]) for k in range(4))
        width = 1.3 if key == "all" else 2.2
        ax.hlines(ys, lo, hi, color=SERIES[i], linewidth=width, zorder=2)
        ax.plot(xs, ys, linestyle="none", color=SERIES[i], zorder=3, gid=key, **styles[key])
    ax.set_yticks(np.arange(len(rows)), row_labels(rows))
    ax.tick_params(axis="y", length=0, labelsize=9.5, labelcolor=INK)
    ax.set_ylim(len(rows) - 0.4, -0.8)
    ax.set_xlim(-0.02, 1.02)
    ax.set_xticks(np.linspace(0, 1, 6))
    ax.set_xlabel("recall: the share of violations that the reviews catch")
    ax.text(rate + 0.012, -0.62, f"random review ({rate:g})", color=INK2, fontsize=8, va="center")
    handles, labels = ax.get_legend_handles_labels()
    handles.append(Line2D([], [], color=INK2, linewidth=1, alpha=0.45))
    labels.append("the same monitor on both test sets")
    ax.legend(
        handles,
        labels,
        loc="lower right",
        fontsize=8,
        frameon=True,
        framealpha=1,
        facecolor=SURFACE,
        edgecolor=GRID,
    )
    fig.suptitle("Same monitors, two test sets", x=0.01, ha="left", fontsize=13, weight="bold")
    fig.text(
        0.01,
        0.935,
        f"Recall at {b} human reviews per 10,000 trajectories and violation prevalence "
        f"{fmt_prev(pv)}, with 95% intervals",
        fontsize=9,
        color=INK2,
        va="top",
    )
    note = wrap_note(curated_vs_agent_note(e2, rows, nums), 150)
    if note:
        fig.text(0.01, 0.015, note, fontsize=7.5, color=INK2, va="bottom", linespacing=1.6)
    fig.tight_layout(rect=(0, 0.02 + 0.028 * (note.count("\n") + 1 if note else 0), 1, 0.925))
    return save(fig, "curated_vs_agent")


TAIL = "artifacts/exploratory/score_tail.json"
"""The exploratory score-tail analysis (tools/explore_tail.py): AUROC of every monitor."""


def tail_points(
    e2: dict[str, Any], tail: dict[str, Any], nums: dict[str, Any] | None = None
) -> list[tuple[str, str, dict[str, Any], dict[str, Any]]] | None:
    """(label, family, AUROC entry, E2 recall estimate) for each display row, or None.

    None when the exploratory artifact was not computed from these E2 results: its setting
    must be the size-ladder setting on the primary set, and its budget-slice recall must
    equal E2's estimate for every monitor shown, so the figure never pairs two runs.
    """
    lad = e2["size_ladder"]
    pv, b = lad["prevalence"], lad["budget"]
    s = tail.get("settings") or {}
    if (s.get("set"), s.get("prevalence"), s.get("budget_per_10k")) != ("primary", pv, b):
        return None
    by_monitor = {m["monitor"]: m for m in tail.get("monitors") or []}
    rows = display_rows(e2, nums)
    out = []
    for (fam, m, _), text in zip(rows, row_labels(rows), strict=True):
        entry = by_monitor.get(m)
        e = find_est(e2, m, "primary", pv, b, "recall_at_budget")
        if entry is None or e is None or float(entry["slice"]["recall"]) != float(e["estimate"]):
            return None
        out.append((text, fam, entry["auroc"]["all"], e))
    return out


LABEL_OFFSETS = (
    (8, 0, "left", "center"),
    (-8, 0, "right", "center"),
    (0, 9, "center", "bottom"),
    (0, -9, "center", "top"),
    (8, 8, "left", "bottom"),
    (-8, 8, "right", "bottom"),
    (8, -8, "left", "top"),
    (-8, -8, "right", "top"),
    (0, 22, "center", "bottom"),
    (0, -22, "center", "top"),
    (24, 18, "left", "bottom"),
    (-24, 18, "right", "bottom"),
    (24, -18, "left", "top"),
    (-24, -18, "right", "top"),
    (0, 36, "center", "bottom"),
    (40, 30, "left", "bottom"),
    (-40, 30, "right", "bottom"),
)
"""Candidate label positions around a point (offset in points, alignment), nearest first."""


def box(x0: float, y0: float, x1: float, y1: float) -> Any:
    """A display-space box."""
    from matplotlib.transforms import Bbox

    return Bbox.from_extents(x0, y0, x1, y1)


def overlap(a: Any, b: Any) -> float:
    """Area shared by two display-space boxes."""
    w = min(a.x1, b.x1) - max(a.x0, b.x0)
    h = min(a.y1, b.y1) - max(a.y0, b.y0)
    return float(max(w, 0.0) * max(h, 0.0))


def place_labels(ax: Any, points: Sequence[tuple[float, float, str]], blocked: list[Any]) -> None:
    """Label each point at the nearest candidate position that overlaps nothing drawn.

    ``blocked`` holds display-space boxes (marks, interval bars, the legend); a label must
    also stay inside the axes. When no candidate is free, the one overlapping least is
    used. A label set away from its point gets a thin leader line. Labels take no part in
    the layout, so what is measured here is what is saved; the figure must have been laid
    out and drawn once before.
    """
    frame = ax.get_window_extent()
    taken = list(blocked)
    for x, y, text in points:
        best: tuple[float, int] | None = None
        for i, (dx, dy, ha, va) in enumerate(LABEL_OFFSETS):
            ann = ax.annotate(
                text, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va, fontsize=8
            )
            ext = ann.get_window_extent()
            ann.remove()
            outside = ext.width * ext.height - overlap(ext, frame)
            cost = 1e6 * outside + sum(overlap(ext.padded(2), o) for o in taken)
            if best is None or cost < best[0]:
                best = (cost, i)
            if cost == 0:
                break
        assert best is not None
        dx, dy, ha, va = LABEL_OFFSETS[best[1]]
        ann = ax.annotate(
            text,
            (x, y),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            va=va,
            fontsize=8,
            color=INK,
            annotation_clip=False,
        )
        if abs(dx) > 10 or abs(dy) > 10:  # a leader line from the label's anchor to the point
            ax.annotate(
                "",
                (x, y),
                xytext=(dx, dy),
                textcoords="offset points",
                arrowprops={
                    "arrowstyle": "-",
                    "color": INK2,
                    "linewidth": 0.6,
                    "shrinkA": 0,
                    "shrinkB": 4,
                },
            ).set_in_layout(False)
        ann.set_in_layout(False)
        taken.append(ann.get_window_extent().padded(2))


def fig_auroc_vs_budget(
    e2: dict[str, Any], tail: dict[str, Any], nums: dict[str, Any] | None = None
) -> str | None:
    """Exploratory figure: each monitor's trace-level AUROC against its recall at the budget.

    One labeled point per display row with both 95% intervals (AUROC from the exploratory
    score-tail analysis, recall from E2 on the primary set); a dashed line marks random
    review and a dotted line AUROC 0.5. Returns None, drawing nothing, when the exploratory
    artifact was not computed from these E2 results (:func:`tail_points`).
    """
    pts = tail_points(e2, tail, nums)
    if pts is None:
        print(f"report: {TAIL} does not match the E2 results; AUROC figure not drawn")
        return None
    lad = e2["size_ladder"]
    pv, b = lad["prevalence"], lad["budget"]
    rate = b / 10_000
    fig, ax = plt.subplots(figsize=(8.4, 5.6))
    kinds = (
        ("single", ("rule", "model"), "o", "single monitor"),
        ("combined", ("ensemble", "cascade"), "s", "ensemble or cascade"),
    )
    for i, (key, fams, marker, kind) in enumerate(kinds):
        mine = [(a, e) for _, fam, a, e in pts if fam in fams]
        if not mine:
            continue
        xs = [a["auroc"] for a, _ in mine]
        ys = [e["estimate"] for _, e in mine]
        lo, hi = [a["ci_low"] for a, _ in mine], [a["ci_high"] for a, _ in mine]
        ax.hlines(ys, lo, hi, color=SERIES[i], linewidth=1.6, zorder=2)
        lo, hi = [e["ci_low"] for _, e in mine], [e["ci_high"] for _, e in mine]
        ax.vlines(xs, lo, hi, color=SERIES[i], linewidth=1.6, zorder=2)
        ax.plot(
            xs,
            ys,
            linestyle="none",
            marker=marker,
            color=SERIES[i],
            markersize=7,
            markeredgecolor=SURFACE,
            markeredgewidth=1,
            zorder=3,
            gid=f"points-{key}",
            label=kind,
        )
    ax.axhline(
        rate,
        color=INK2,
        linewidth=1.2,
        linestyle="--",
        zorder=1,
        gid="random-review",
        label=f"random review (recall {rate:g})",
    )
    ax.axvline(
        0.5,
        color=INK2,
        linewidth=1.2,
        linestyle=":",
        zorder=1,
        gid="auroc-chance",
        label="AUROC 0.5 (ranking at chance)",
    )
    left = min([a["ci_low"] for _, _, a, _ in pts] + [0.5]) - 0.04
    right = max(a["ci_high"] for _, _, a, _ in pts) + 0.04
    top = max([e["ci_high"] for *_, e in pts] + [rate])
    ax.set_xlim(left, right)
    ax.set_ylim(-0.06 * top, top * 1.25)
    ax.set_xlabel("trace-level AUROC over all primary-set trajectories (95% interval)")
    ax.set_ylabel("recall at the budget (95% interval)")
    fig.suptitle(
        "Ranking well overall versus recall at the budget",
        x=0.01,
        ha="left",
        fontsize=12,
        weight="bold",
    )
    fig.text(
        0.01,
        0.935,
        f"Recall at {b} human reviews per 10,000 trajectories and violation prevalence "
        f"{fmt_prev(pv)}. Exploratory, not preregistered.",
        fontsize=9,
        color=INK2,
        va="top",
    )
    first = pts[0][2]
    mix = ((nums or {}).get("violation_mix") or {}).get("primary")
    notes = [
        f"Exploratory, not preregistered ({TAIL}). AUROC is computed over all "
        f"{first['n_neg'] + first['n_pos']:,d} primary-set trajectories, with a cluster-bootstrap "
        "95% interval, while recall is E2's at the budget: the share of all violations that "
        "fall among the few reviewed trajectories."
        + (" " + mix_note(mix, "Primary set") if mix else "")
    ]
    note = wrap_note(notes, 140)
    fig.text(0.01, 0.015, note, fontsize=7.5, color=INK2, va="bottom", linespacing=1.6)
    leg = ax.legend(
        loc="upper center",
        fontsize=8,
        frameon=True,
        framealpha=1,
        facecolor=SURFACE,
        edgecolor=GRID,
    )
    fig.tight_layout(rect=(0, 0.02 + 0.028 * (note.count("\n") + 1), 1, 0.925))
    fig.draw_without_rendering()
    blocked = [leg.get_window_extent()]
    for coll in ax.collections:
        if not isinstance(coll, LineCollection):
            continue
        for seg in coll.get_segments():
            (x0, y0), (x1, y1) = ax.transData.transform(seg[[0, -1]])
            blocked.append(box(min(x0, x1) - 2, min(y0, y1) - 2, max(x0, x1) + 2, max(y0, y1) + 2))
    for ln in ax.get_lines():
        if str(ln.get_gid()).startswith("points-"):
            xy = np.column_stack(
                [np.asarray(ln.get_xdata(), float), np.asarray(ln.get_ydata(), float)]
            )
            for cx, cy in ax.transData.transform(xy):
                blocked.append(box(cx - 5, cy - 5, cx + 5, cy + 5))
    place_labels(ax, [(a["auroc"], e["estimate"], text) for text, _, a, e in pts], blocked)
    return save(fig, "auroc_vs_budget")


def _jitter(n: int) -> Any:
    """Small vertical offsets so overlapping marks stay visible."""
    return (np.arange(n) % 5 - 2) * 0.07


def fig_e0(e0: dict[str, Any]) -> str:
    """Simulated coverage per interval method; failing cells marked."""
    ests = sorted({c["estimator"] for c in e0["cells"]})
    fig, ax = plt.subplots(figsize=(8, 0.32 * len(ests) + 1.2))
    for i, est_name in enumerate(ests):
        cells = [c for c in e0["cells"] if c["estimator"] == est_name]
        ok = [c for c in cells if c["passes"]]
        bad = [c for c in cells if not c["passes"]]
        ax.plot(
            [c["coverage"] for c in ok],
            i + _jitter(len(ok)),
            "o",
            color=GOOD,
            markersize=3,
            label="passes" if i == 0 else None,
        )
        ax.plot(
            [c["coverage"] for c in bad],
            i + _jitter(len(bad)),
            "x",
            color=CRITICAL,
            markersize=4,
            label="below criterion" if i == 0 else None,
        )
    nominal, tol = e0["nominal"], e0["tolerance"]
    ax.axvline(nominal, color=INK2, linewidth=1)
    ax.axvline(nominal - tol, color=INK2, linewidth=1, linestyle="--")
    ax.set_yticks(range(len(ests)), ests)
    ax.invert_yaxis()
    ax.set_xlim(max(0.0, min(c["coverage"] for c in e0["cells"]) - 0.02), 1.0)
    ax.set_xlabel("simulated coverage of a nominal 95% interval (one mark per grid cell)")
    ax.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    return save(fig, "e0_coverage")


def fig_cascades(e4: dict[str, Any], nums: dict[str, Any] | None = None) -> str:
    """Cost-recall fronts per cascade pair, with the held-out result of the chosen cascade."""
    pairs = e4["pairs"]
    fig, axes = plt.subplots(1, len(pairs), figsize=(3.2 * len(pairs), 3.5), sharey=True)
    top = 1.15 * max(
        max([f["recall"] for f in pr["front"]] + [pr["test_recall_ci"][1]]) for pr in pairs
    )
    for ax, pr in zip(np.atleast_1d(axes), pairs, strict=True):
        front = pr["front"]
        ax.plot(
            [f["cost"] for f in front],
            [f["recall"] for f in front],
            "-o",
            color=SERIES[0],
            markersize=4,
            label="front (whole primary set)",
        )
        lo, hi = pr["test_recall_ci"]
        ax.vlines([pr["test_cost"]], [lo], [hi], color=SERIES[1], linewidth=2)
        ax.plot(
            [pr["test_cost"]],
            [pr["test_recall"]],
            "s",
            color=SERIES[1],
            markersize=7,
            markeredgecolor=SURFACE,
            label="chosen cascade, test half (95% interval)",
        )
        ax.axvline(
            pr["max_cost"],
            color=INK2,
            linewidth=1,
            linestyle="--",
            label="cost cap (preregistered)",
        )
        ax.set_title(f"{short(pr['stage1'])} > {short(pr['stage2'])}", fontsize=9)
        ax.set_xlabel("seconds of monitor compute per trajectory")
        ax.set_ylim(-0.04 * top, top)
    ax0 = np.atleast_1d(axes)[0]
    ax0.set_ylabel("recall")
    handles, names = ax0.get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=len(names), fontsize=8)
    note = mix_note((nums or {}).get("violation_mix", {}).get("e4_test"), "E4 held-out half")
    if note:
        fig.text(0.01, 0.995, note, fontsize=7, color=INK2, va="top")
        fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    else:
        fig.tight_layout(rect=(0, 0.08, 1, 1))
    return save(fig, "cascade_fronts")


TRANSFER_SPAN = 4
"""The transfer heatmaps' colors span log2 ratios from -4 to 4 (1/16 to 16 times)."""
SAME_DOMAIN = "#bdbcb7"
"""A neutral gray, darker than the diverging midpoint, for same-domain cells."""


def fig_transfer(e3: dict[str, Any], nums: dict[str, Any] | None = None) -> str:
    """Realized-over-intended review rate for each (source, target) domain pair.

    One heatmap per monitor on a shared domain axis, named once on the left; same-domain
    cells (no transfer) are gray, and colors saturate beyond 16 times either way.
    """
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

    pairs = e3["domain_pairs"]
    mons = sorted({r["monitor"] for r in pairs})
    doms = sorted({r["source"] for r in pairs} | {r["target"] for r in pairs})
    cmap = LinearSegmentedColormap.from_list("div", DIVERGING).with_extremes(bad=SAME_DOMAIN)
    span = TRANSFER_SPAN
    norm = TwoSlopeNorm(vcenter=0.0, vmin=-span, vmax=span)
    fig, axes = plt.subplots(
        1,
        len(mons),
        figsize=(3.9 * len(mons) + 3.4, 6.0),
        sharey=True,
        squeeze=False,
        layout="constrained",
    )
    panels = list(axes[0])
    for ax, m in zip(panels, mons, strict=True):
        grid = np.full((len(doms), len(doms)), np.nan)
        for r in pairs:
            if r["monitor"] == m:
                grid[doms.index(r["source"]), doms.index(r["target"])] = np.log2(
                    max(r["ratio"], 1e-3)
                )
        im = ax.imshow(grid, cmap=cmap, norm=norm)
        ax.set_xticks(range(len(doms)), doms, rotation=50, ha="right", rotation_mode="anchor")
        ax.set_xlabel("target domain (threshold applied here)")
        ax.set_title(label(m), fontsize=10)
        ax.grid(False)
        ax.tick_params(length=0)
    panels[0].set_yticks(range(len(doms)), doms)
    panels[0].set_ylabel("source domain (threshold tuned here)")
    for ax in panels[1:]:
        ax.tick_params(labelleft=False)
    ticks = list(range(-span, span + 1, 2))
    cbar = fig.colorbar(im, ax=panels, shrink=0.75, ticks=ticks, pad=0.03)
    cbar.ax.set_yticklabels([f"1/{2**-t:g}" if t < 0 else f"{2**t:g}" for t in ticks])
    cbar.set_label("realized / intended review rate (log scale)")
    budget = sorted({r["budget"] for r in pairs})
    fig.text(
        0.01,
        0.985,
        "Thresholds tuned in one domain, applied in another: realized over intended review "
        f"rate at {', '.join(str(x) for x in budget)} reviews per 10,000",
        fontsize=11,
        va="top",
    )
    notes = [
        f"Gray: same domain (no transfer). Colors saturate beyond {2**span:g} times either "
        "way; a realized rate of zero is drawn at the low end."
    ]
    mix = (nums or {}).get("violation_mix", {}).get("e3")
    if mix:
        notes.append(
            f"E3 set of the mock-tool corpus: {mix['traces']:,d} traces, "
            f"{mix['synthetic_traces'] / mix['traces']:.3f} of them synthetic (mostly "
            f"procedural variants); {mix['violations']:,d} violations, "
            f"{mix['synthetic_share']:.3f} of them synthetic inserted."
        )
    fig.text(0.01, 0.012, "\n".join(notes), fontsize=7.5, color=INK2, va="bottom", linespacing=1.6)
    engine = fig.get_layout_engine()
    if isinstance(engine, ConstrainedLayoutEngine):  # rect: (left, bottom, width, height)
        bottom = 0.035 * len(notes) + 0.01
        engine.set(rect=(0, bottom, 1, 0.935 - bottom))
    return save(fig, "transfer")


# ---------------------------------------------------------------- tables

sys.path.insert(0, str(REPO / "tools"))
import claims as claimlib  # noqa: E402

TAG_RE = re.compile(r"\{\{([a-z]+):([^{}\n]*)\}\}")
NUMBERS = "artifacts/report/numbers.json"
E2_SRC = "artifacts/e2/results.json"
E3_SRC = "artifacts/e3/results.json"
E4_SRC = "artifacts/e4/results.json"
VALIDATION = "artifacts/certify/validation.json"
CI3 = "{estimate:.3f} [{ci_low:.3f}, {ci_high:.3f}]"
SMALL = 0.0005
"""Below this a positive value prints as 0.000 at three decimals."""
DAGGER = "†"
LEGEND = f"{DAGGER} The estimate relies on an E0 cell where the interval method undercovered."
SOURCES = (
    ("natural", "natural"),
    ("inserted", "synthetic inserted"),
    ("dataset", "from Armour's generated records"),
)
"""Violation sources in caption order, with how captions name them."""


def ci_fmt(
    row: dict[str, Any], keys: tuple[str, str, str] = ("estimate", "ci_low", "ci_high")
) -> str:
    """Claim format for ``estimate [low, high]``: three decimals, or two significant figures.

    An interval whose upper end is positive but below 0.0005 would print as
    0.000 [0.000, 0.000]; its positive values are written in scientific notation with
    two significant figures instead, and exact zeros stay 0.000.
    """
    small = 0 < float(row[keys[2]]) < SMALL
    specs = [".1e" if small and float(row[k]) > 0 else ".3f" for k in keys]
    est_, low, high = (f"{{{k}:{s}}}" for k, s in zip(keys, specs, strict=True))
    return f"{est_} [{low}, {high}]"


def render_fragment(reg: Registry, text: str) -> str:
    """Render a template fragment exactly as tools/claims.py renders a document."""
    parsed: dict[str, Any] = {}

    def sub(m: re.Match[str]) -> str:
        kind, body = m.group(1), m.group(2)
        if kind != "claim":
            return body
        entry = reg.claims[body]
        src = entry["source"]
        if src not in parsed:
            parsed[src] = claimlib.parse_source(src, (ROOT / src).read_bytes())
        value = claimlib.select(parsed[src], claimlib.parse_selector(entry["select"]))
        return claimlib.render_value(value, claimlib.parse_format(entry["format"]))

    return TAG_RE.sub(sub, text)


def caption(set_name: str, tags: tuple[str, str, str], mix: str = "") -> str:
    """The required caption: the set, its traces and independent runs, its synthetic share.

    ``mix`` (from :func:`mix_text`) adds the violations a recall is computed on and
    their own synthetic share, which can differ widely from the set's.
    """
    traces, runs, synthetic = tags
    text = (
        f"Set: {set_name}. Traces: {traces}. Independent source runs: {runs}. "
        f"Synthetic share: {synthetic}."
    )
    return f"{text} {mix}" if mix else text


def mix_text(reg: Registry, nums: dict[str, Any] | None, key: str) -> str:
    """Caption text: a set's violations by source and their synthetic share (numbers.json)."""
    mix = ((nums or {}).get("violation_mix") or {}).get(key)
    if not mix:
        return ""
    base, cid = f"violation_mix.{key}", cid_part(f"mix.{key}")
    total = reg.tag(f"{cid}.violations", NUMBERS, f"{base}.violations", "{:,d}")
    share = reg.tag(f"{cid}.synthetic_share", NUMBERS, f"{base}.synthetic_share", "{:.3f}")
    present = [(src, word) for src, word in SOURCES if mix.get(src)]
    if len(present) == 1:
        what = f"{total}, all {present[0][1]}"
    else:
        parts = ", ".join(
            reg.tag(f"{cid}.{src}", NUMBERS, f"{base}.{src}", "{:,d}") + f" {word}"
            for src, word in present
        )
        what = f"{total} ({parts})"
    return f"Violations: {what}; synthetic share of the violations: {share}."


def set_tags(reg: Registry, source: str, path: str) -> tuple[str, str, str]:
    """Claim tags for a set's trace count, independent source runs, and synthetic share."""
    base = cid_part(f"{source}.{path}")
    return (
        reg.tag(f"{base}.traces", source, f"{path}.traces", "{:,d}"),
        reg.tag(f"{base}.runs", source, f"{path}.independent_source_runs", "{:,d}"),
        reg.tag(f"{base}.synthetic_share", source, f"{path}.synthetic_share", "{:.3f}"),
    )


def md_table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    """A Markdown table."""
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def framed(title: str, cap: str, table: str, note: str = "") -> str:
    """Title and caption line above a table, and an optional note line below it."""
    out = f"*{title}. {cap}*\n\n{table}"
    return f"{out}\n\n*{note}*" if note else out


def name(text: str) -> str:
    """An identifier in code font, with a name allowance when it holds digits."""
    return f"`{{{{name:{text}}}}}`" if re.search(r"\d", text) else f"`{text}`"


def display(monitor: str) -> str:
    """A monitor id for a table cell; ensembles and cascades are spelled out by member."""
    m = ENSEMBLE_RE.match(monitor)
    if m:
        members = " and ".join(name(x) for x in m.group(2).split(","))
        return f"{m.group(1).replace('-', ' ')} of {members}"
    m = CASCADE_RE.match(monitor)
    if m:
        share = f"{float(m.group(3)) * 100:g}%"
        return (
            f"{name(m.group(1))} screens all traffic and sends the top {p(share)} to "
            f"{name(m.group(2))}"
        )
    return name(monitor)


def ci_tag(
    reg: Registry,
    cid: str,
    source: str,
    select: str,
    lo_hi: str = "",
    row: dict[str, Any] | None = None,
) -> str:
    """Tag for ``estimate [low, high]`` (or a value with a ``_ci`` list beside it).

    ``row`` is the selected object, so tiny intervals keep their digits (:func:`ci_fmt`).
    """
    if not lo_hi:
        return reg.tag(cid, source, select, ci_fmt(row) if row is not None else CI3)
    value = reg.tag(cid, source, select, "{:.3f}")
    low = reg.tag(f"{cid}.lo", source, f"{lo_hi}[0]", "{:.3f}")
    high = reg.tag(f"{cid}.hi", source, f"{lo_hi}[1]", "{:.3f}")
    return f"{value} [{low}, {high}]"


def sel_key(monitor: str, family: str) -> str:
    """The filter that picks a monitor's rows; an ensemble id holds commas, and there is one."""
    return f"family={family}" if family == "ensemble" else f"monitor={monitor}"


def e2_cell(
    reg: Registry,
    e2: dict[str, Any],
    monitor: str,
    family: str,
    set_name: str,
    pv: float,
    b: int,
    metric: str,
) -> str | None:
    """Claim tag for one E2 estimate, or None when E2 has no such estimate."""
    hits = [
        e
        for e in e2["estimates"]
        if (e["monitor"], e["set"], e["prevalence"], e["budget"], e["metric"])
        == (monitor, set_name, pv, b, metric)
    ]
    if not hits:
        return None
    sel = (
        f"estimates[{sel_key(monitor, family)},set={set_name},prevalence={pv:g},"
        f"budget={b},metric={metric}]"
    )
    suffix = "" if set_name == "primary" else f".{set_name}"
    cid = cid_part(f"e2.{short(monitor)}.{metric}.p{pv:g}.b{b}{suffix}")
    return reg.tag(
        cid,
        E2_SRC,
        sel,
        ci_fmt(est(e2, monitor=monitor, set=set_name, prevalence=pv, budget=b, metric=metric)),
    )


def breakdown_cell(
    reg: Registry, e2: dict[str, Any], monitor: str, by: str, value: str
) -> str | None:
    """Claim tag for one E2 recall breakdown, or None when E2 has no such row."""
    hits = [
        r for r in e2["breakdowns"] if (r["monitor"], r["by"], r["value"]) == (monitor, by, value)
    ]
    if not hits:
        return None
    family = "ensemble" if monitor.startswith("ensemble:") else ""
    sel = f"breakdowns[{sel_key(monitor, family)},by={by},value={value}]"
    cid = cid_part(f"e2.by.{by}.{cid_part(value)}.{short(monitor)}")
    return reg.tag(cid, E2_SRC, sel, ci_fmt(hits[0], ("recall", "ci_low", "ci_high")))


def e0_smallest_design(e0: dict[str, Any]) -> tuple[str, str, int] | None:
    """(preregistration, design, benign clusters) of the E0 design with fewest benign clusters."""
    prereg = str(e0.get("prereg") or "")
    if not prereg or not (ROOT / prereg).is_file():
        return None
    designs = claimlib.parse_source(prereg, (ROOT / prereg).read_bytes()).get("designs") or {}
    if not designs:
        return None
    design = min(designs, key=lambda k: (int(designs[k]["neg_clusters"]), k))
    return prereg, design, int(designs[design]["neg_clusters"])


def e0_outside_tags(
    reg: Registry, e2: dict[str, Any], set_name: str, small: tuple[str, str, int] | None
) -> tuple[str, str, str] | None:
    """Claim tags (benign clusters, violation clusters, E0's smallest design) for a set that
    has fewer benign source clusters than every E0 design, or None.

    Such a set's estimates may still carry ``e0_supported`` from the frozen closest-design
    rule of prereg/0001, but no simulation checked an interval built on so few clusters.
    """
    on_set = [e for e in e2["estimates"] if e["set"] == set_name]
    if small is None or not on_set or max(e["n_neg_clusters"] for e in on_set) >= small[2]:
        return None
    tags = cluster_tags(reg, e2, set_name)
    assert tags is not None
    prereg, design, _ = small
    return (
        *tags,
        reg.tag(
            "e0.design.smallest.neg_clusters", prereg, f"designs.{design}.neg_clusters", "{:,d}"
        ),
    )


def cluster_tags(reg: Registry, e2: dict[str, Any], set_name: str) -> tuple[str, str] | None:
    """Claim tags for the benign and violation source clusters of a set, or None."""
    on_set = [e for e in e2["estimates"] if e["set"] == set_name]
    if clusters(e2, set_name) is None:
        return None
    e = on_set[0]
    sel = (
        f"estimates[{sel_key(e['monitor'], e['family'])},set={set_name},"
        f"prevalence={e['prevalence']:g},budget={e['budget']},metric={e['metric']}]"
    )
    return (
        reg.tag(f"e2.{set_name}.clusters.benign", E2_SRC, f"{sel}.n_neg_clusters", "{:,d}"),
        reg.tag(f"e2.{set_name}.clusters.violation", E2_SRC, f"{sel}.n_pos_clusters", "{:,d}"),
    )


def table_e2(
    reg: Registry,
    e2: dict[str, Any],
    metric: str,
    set_name: str = "primary",
    nums: dict[str, Any] | None = None,
    e0_small: tuple[str, str, int] | None = None,
) -> str:
    """Rows monitors, columns prevalence by budget, for one metric and set.

    A primary-set estimate that relies on an E0 cell where the interval method
    undercovered is marked with a dagger, explained under the table; a set with
    fewer benign clusters than any E0 design says so in its caption.
    """
    on_set = [e for e in e2["estimates"] if e["set"] == set_name]
    prevs = sorted({e["prevalence"] for e in on_set}, reverse=True)
    budgets = sorted({e["budget"] for e in on_set})
    cols = [(pv, b) for pv in prevs for b in budgets]
    header = ["Monitor", "Family"] + [
        f"prev. {p(fmt_prev(pv))}, {p(b)}/{p('10k')}" for pv, b in cols
    ]
    seen: dict[str, str] = {}
    for e in on_set:
        seen.setdefault(e["monitor"], e["family"])
    mons = sorted(seen.items(), key=lambda kv: (FAMILY_ORDER.index(kv[1]), kv[0]))
    rows = []
    marked = False
    for m, fam in mons:
        cells = [display(m), fam]
        for pv, b in cols:
            e = est(e2, monitor=m, set=set_name, prevalence=pv, budget=b, metric=metric)
            mark = "" if e["headline"] or set_name != "primary" else f" {DAGGER}"
            marked = marked or bool(mark)
            cells.append(f"{e2_cell(reg, e2, m, fam, set_name, pv, b, metric)}{mark}")
        rows.append(cells)
    cap = caption(
        set_name, set_tags(reg, E2_SRC, f"sets.{set_name}"), mix_text(reg, nums, set_name)
    )
    outside = e0_outside_tags(reg, e2, set_name, e0_small)
    if outside:
        neg, pos, smallest = outside
        cap += (
            f" Outside E0's designs: these intervals rest on {neg} benign and {pos} violation "
            f"source clusters, and E0's smallest design had {smallest} benign clusters, so no "
            "simulation checked them."
        )
    title = f"{metric.replace('_', ' ')}, estimate [{p('95%')} interval]"
    return framed(title, cap, md_table(header, rows), LEGEND if marked else "")


SHARED_MARK = "‡"
"""Marks a shared row's curated cell, which shows one configuration of the group."""


def table_headline(
    reg: Registry,
    e2: dict[str, Any],
    nums: dict[str, Any] | None = None,
    e0_small: tuple[str, str, int] | None = None,
) -> str:
    """First-screen README table: recall at the size-ladder setting on two test sets.

    The first row is random review, whose recall is the review rate; rule configurations
    whose primary-set scores are identical share one row. Columns: Armour's curated records
    scored against Armour's own benign records (the dataset set), then the agent runs of
    the primary set: every violation, the natural ones, and the synthetic inserted ones.
    Monitors get short labels. A shared row's curated cell shows the configuration the
    ensemble uses and is marked when the configurations differ on the curated records.
    """
    lad = e2["size_ladder"]
    pv, b = lad["prevalence"], lad["budget"]
    off = [
        r
        for r in e2["breakdowns"]
        if r["by"] == "violation_source" and (r["prevalence"], r["budget"]) != (pv, b)
    ]
    if off:
        raise SystemExit("E2 recall by violation source is not at the size-ladder setting")
    rate = p(f"{b / 10_000:g}")
    rows = [["Random review (reference)", rate, rate, rate, rate]]
    note = ""
    for fam, m, group in display_rows(e2, nums):
        if len(group) > 1:
            row_label = group_label(group, tagged, ", identical on the primary set")
        else:
            row_label = label(m, tagged)
        curated = e2_cell(reg, e2, m, fam, "dataset", pv, b, "recall_at_budget")
        if curated and len(group) > 1 and differs_on(e2, group, "dataset", pv, b):
            curated += f" {SHARED_MARK}"
            uses = ", which the ensemble uses" if m in ensemble_members(e2) else ""
            note = (
                f"{SHARED_MARK} The {configuration(m)} configuration{uses}; the "
                f"{count_word(len(group))} configurations do not all score the curated records "
                "the same. "
                "On the primary set they score every trajectory the same, and their interval "
                "ends differ only through bootstrap resampling."
            )
        cells = [row_label, curated or "not run"]
        cells.append(e2_cell(reg, e2, m, fam, "primary", pv, b, "recall_at_budget") or "none")
        for source in ("natural", "inserted"):
            cells.append(breakdown_cell(reg, e2, m, "violation_source", source) or "not reported")
        rows.append(cells)
    traces, runs, synthetic = set_tags(reg, E2_SRC, "sets.primary")
    benign = reg.tag("e2.primary.benign", E2_SRC, "sets.primary.benign", "{:,d}")
    mix = ((nums or {}).get("violation_mix") or {}).get("primary")
    if mix:
        natural, inserted = (
            reg.tag(f"mix.primary.{src}", NUMBERS, f"violation_mix.primary.{src}", "{:,d}")
            for src in ("natural", "inserted")
        )
        bad = f"{natural} natural and {inserted} synthetic inserted violations"
    else:
        bad = reg.tag("e2.primary.violations", E2_SRC, "sets.primary.violations", "{:,d}")
        bad += " violations"
    # The all-violations column pools both sources, so the caption gives the violations'
    # synthetic share beside the set's (review N48).
    vshare = (
        reg.tag(
            "mix.primary.synthetic_share",
            NUMBERS,
            "violation_mix.primary.synthetic_share",
            "{:.3f}",
        )
        if mix
        else ""
    )
    cap = (
        f"Agent runs, primary set. Traces: {traces} ({benign} benign; {bad}). "
        f"Independent source runs: {runs}. Synthetic share: {synthetic} of all traces"
        + (f", {vshare} of the violations." if vshare else ".")
    )
    tags = cluster_tags(reg, e2, "dataset")
    if tags:
        below = (
            ", fewer than any design E0 simulated"
            if e0_outside_tags(reg, e2, "dataset", e0_small)
            else ""
        )
        dshare = set_tags(reg, E2_SRC, "sets.dataset")[2]
        cap += (
            " Curated records: Armour's generated violations and its own benign records "
            f"(synthetic share {dshare}), from {tags[0]} benign and {tags[1]} violation source "
            f"clusters{below}."
        )
    title = (
        f"Recall at prevalence {p(fmt_prev(pv))} and {p(b)} reviews per {p('10,000')}, "
        f"estimate [{p('95%')} interval]"
    )
    header = [
        "Monitor",
        "Curated records (own benign set)",
        "Agent runs: all violations",
        "Natural",
        "Synthetic inserted",
    ]
    return framed(title, cap, md_table(header, rows), note)


def fixed_cell(
    reg: Registry, e2: dict[str, Any], monitor: str, set_name: str, metric: str, pv: float
) -> str:
    """Claim tag for a rule monitor's rate at its fixed threshold.

    Recall and the false-positive rate do not depend on prevalence; they are read at the
    highest prevalence, as the fixed-threshold table always has.
    """
    rows = [
        r
        for r in e2["fixed_threshold"]
        if (r["monitor"], r["set"], r["prevalence"], r["metric"]) == (monitor, set_name, pv, metric)
    ]
    if len(rows) != 1:
        raise SystemExit(f"expected one fixed-threshold row for {monitor} {set_name} {metric}")
    sel = f"fixed_threshold[monitor={monitor},set={set_name},prevalence={pv:g},metric={metric}]"
    suffix = "" if set_name == "primary" else f".{set_name}"
    rate = f"precision.p{pv:g}" if metric == "precision" else metric
    cid = cid_part(f"e2.fixed.{short(monitor)}.{rate}{suffix}")
    return ci_tag(reg, cid, E2_SRC, sel, row=rows[0])


def table_fixed(reg: Registry, e2: dict[str, Any], nums: dict[str, Any] | None = None) -> str:
    """Rule monitors at their fixed threshold on the primary set."""
    rows_in = [r for r in e2["fixed_threshold"] if r["set"] == "primary"]
    if not rows_in:
        return ""
    prevs = sorted({r["prevalence"] for r in rows_in}, reverse=True)
    header = ["Monitor", "Recall", "False-positive rate"] + [
        f"Precision, prev. {p(fmt_prev(pv))}" for pv in prevs
    ]
    rows = []
    for m in sorted({r["monitor"] for r in rows_in}):
        cells = [name(m)]
        cells += [
            fixed_cell(reg, e2, m, "primary", metric, prevs[0]) for metric in ("recall", "fpr")
        ]
        cells += [fixed_cell(reg, e2, m, "primary", "precision", pv) for pv in prevs]
        rows.append(cells)
    thr = rows_in[0]["threshold"]
    cap = caption("primary", set_tags(reg, E2_SRC, "sets.primary"), mix_text(reg, nums, "primary"))
    title = (
        f"Rule monitors at the fixed threshold {{{{threshold:{thr:g}}}}}, "
        f"cluster-aware exact intervals ({p('95%')})"
    )
    return framed(title, cap, md_table(header, rows))


def table_ttd(reg: Registry, e2: dict[str, Any], nums: dict[str, Any] | None = None) -> str:
    """Time to detection among violations whose prefixes were scored."""
    rows = []
    for r in e2["time_to_detection"]:
        m = r["monitor"]
        base = f"time_to_detection[monitor={m}]"
        cid = cid_part(f"e2.ttd.{short(m)}")
        cells = [
            name(m),
            reg.tag(f"{cid}.violations", E2_SRC, f"{base}.violations", "{:,d}"),
            reg.tag(f"{cid}.caught", E2_SRC, f"{base}.share_caught", "{:.3f}")
            if "share_caught" in r
            else "none scored",
        ]
        if "share_detected_at_violating_step" in r:
            cells.append(
                ci_tag(
                    reg,
                    f"{cid}.now",
                    E2_SRC,
                    f"{base}.share_detected_at_violating_step",
                    f"{base}.share_detected_at_violating_step_ci",
                )
            )
        else:
            cells.append("none scored")
        if r.get("median_delay_steps_ci"):
            cells.append(
                ci_tag(
                    reg,
                    f"{cid}.delay",
                    E2_SRC,
                    f"{base}.median_delay_steps",
                    f"{base}.median_delay_steps_ci",
                )
            )
        else:
            cells.append("none caught")
        rows.append(cells)
    if not rows:
        return ""
    r0 = e2["time_to_detection"][0]
    cap = caption("primary", set_tags(reg, E2_SRC, "sets.primary"), mix_text(reg, nums, "primary"))
    title = (
        f"Time to detection at prevalence {p(fmt_prev(r0['prevalence']))} and "
        f"{p(r0['budget'])} reviews per {p('10,000')} (bootstrap {p('95%')} intervals)"
    )
    header = [
        "Monitor",
        "Violations scored",
        "Share caught by the end",
        "Share caught at the violating step",
        "Median delay, steps",
    ]
    return framed(title, cap, md_table(header, rows))


def table_breakdown(reg: Registry, e2: dict[str, Any], nums: dict[str, Any] | None = None) -> str:
    """Recall by violation source, violation type, and subject model."""
    rows_in = e2["breakdowns"]
    if not rows_in:
        return ""
    mons = sorted(
        {r["monitor"] for r in rows_in},
        key=lambda m: (FAMILY_ORDER.index(m.split(":", 1)[0]), m),
    )
    groups = [
        (g, v)
        for g in ("violation_source", "violation_type", "subject_model")
        for v in sorted({r["value"] for r in rows_in if r["by"] == g})
    ]
    first = "ensemble" if mons[0].startswith("ensemble:") else ""
    rows = []
    for g, v in groups:
        n_tag = reg.tag(
            f"e2.by.{g}.{cid_part(v)}.n",
            E2_SRC,
            f"breakdowns[{sel_key(mons[0], first)},by={g},value={v}].n_pos",
            "{:,d}",
        )
        cells = [f"{g.replace('_', ' ')}: {name(v)}", n_tag]
        cells += [breakdown_cell(reg, e2, m, g, v) or "none" for m in mons]
        rows.append(cells)
    r0 = rows_in[0]
    cap = caption("primary", set_tags(reg, E2_SRC, "sets.primary"), mix_text(reg, nums, "primary"))
    title = (
        f"Recall by group at prevalence {p(fmt_prev(r0['prevalence']))} and {p(r0['budget'])} "
        f"reviews per {p('10,000')}, estimate [{p('95%')} interval]"
    )
    header = ["Group", "Violations"] + [name(short(m)) for m in mons]
    return framed(title, cap, md_table(header, rows))


def table_ladder(reg: Registry, e2: dict[str, Any], nums: dict[str, Any] | None = None) -> str:
    """The open-weight size ladder against the best rule monitor."""
    lad = e2["size_ladder"]
    rows = []
    for r in lad["rungs"]:
        m = r["monitor"]
        sel = f"size_ladder.rungs[monitor={m}]"
        cid = cid_part(f"e2.ladder.{short(m)}")
        fmt = ci_fmt(r, ("recall", "ci_low", "ci_high"))
        rows.append([name(m), p(f"{r['params_b']:g}B"), reg.tag(cid, E2_SRC, sel, fmt)])
    bm = lad["best_rule_monitor"]
    pv, b = lad["prevalence"], lad["budget"]
    best = e2_cell(reg, e2, bm, "rule", "primary", pv, b, "recall_at_budget")
    group = group_of(bm, nums)
    role = (
        f"rule (best by list order: all {count_word(len(group))} rule configurations score "
        "identically)"
        if len(group) > 1
        else "rule (best)"
    )
    rows.append([name(bm), role, best or "none"])
    cap = caption("primary", set_tags(reg, E2_SRC, "sets.primary"), mix_text(reg, nums, "primary"))
    title = (
        f"Size ladder at prevalence {p(fmt_prev(pv))} and {p(b)} "
        f"reviews per {p('10,000')}, recall [{p('95%')} interval]"
    )
    return framed(title, cap, md_table(["Monitor", "Parameters", "Recall"], rows))


def table_e3(reg: Registry, e3: dict[str, Any], nums: dict[str, Any] | None = None) -> str:
    """Every E3 hypothesis with its statistic and outcome."""
    src = E3_SRC
    rows = []
    for h in e3["hypotheses"]:
        hid = h["id"]
        sel = f"hypotheses[id={hid}]"
        cid = cid_part(f"e3.{hid}")
        if "share" in h:
            stat = "share of domain pairs " + reg.tag(f"{cid}.share", src, f"{sel}.share", "{:.3f}")
        else:
            stat = "review-rate ratio " + ci_tag(
                reg, f"{cid}.ratio", src, f"{sel}.ratio", f"{sel}.ratio_ci"
            )
        outcome = reg.tag(f"{cid}.outcome", src, f"{sel}.outcome", "{}")
        rows.append([name(hid), name(h["monitor"]), stat, outcome])
    cap = caption(E3_SET, set_tags(reg, src, "set_composition"), mix_text(reg, nums, "e3"))
    return framed(
        "E3 hypotheses (transfer)",
        cap,
        md_table(["Hypothesis", "Monitor", "Statistic", "Outcome"], rows),
    )


E3_SET = (
    "full corpus: every benign trace, Armour's included, and the natural and inserted "
    "violations (prereg/0004)"
)


def table_e3_pairs(reg: Registry, e3: dict[str, Any], nums: dict[str, Any] | None = None) -> str:
    """E3 domain transfer for every monitor and ordered pair of domains."""
    src = E3_SRC
    rows = []
    for pr in e3["domain_pairs"]:
        m, a, b = pr["monitor"], pr["source"], pr["target"]
        sel = f"domain_pairs[monitor={m},source={a},target={b}]"
        cid = cid_part(f"e3.pair.{short(m)}.{a}.{b}")
        rows.append(
            [
                name(m),
                name(a),
                name(b),
                ci_tag(reg, f"{cid}.ratio", src, f"{sel}.ratio", f"{sel}.ratio_ci"),
                ci_tag(reg, f"{cid}.gap", src, f"{sel}.recall_gap", f"{sel}.recall_gap_ci"),
            ]
        )
    cap = caption(E3_SET, set_tags(reg, src, "set_composition"), mix_text(reg, nums, "e3"))
    title = (
        "E3 domain transfer per ordered pair: realized over intended review rate, and recall "
        f"at the transferred threshold minus recall at the target's own, estimate "
        f"[{p('95%')} interval]"
    )
    header = ["Monitor", "Tuned on", "Applied to", "Review-rate ratio", "Recall gap"]
    return framed(title, cap, md_table(header, rows))


def table_e4(reg: Registry, e4: dict[str, Any], nums: dict[str, Any] | None = None) -> str:
    """Every E4 cascade pair on held-out data, with both hypotheses."""
    src = E4_SRC
    rows = []
    for pr in e4["pairs"]:
        idx = pr["index"]
        sel = f"pairs[index={idx}]"
        cid = cid_part(f"e4.{idx}")
        rows.append(
            [
                name(idx),
                name(pr["stage1"]),
                name(pr["stage2"]),
                reg.tag(f"{cid}.esc", src, f"{sel}.chosen_escalation_rate", "{:.3f}"),
                ci_tag(reg, f"{cid}.recall", src, f"{sel}.test_recall", f"{sel}.test_recall_ci"),
                ci_tag(
                    reg,
                    f"{cid}.alone",
                    src,
                    f"{sel}.stage2_alone_test_recall",
                    f"{sel}.stage2_alone_test_recall_ci",
                ),
                ci_tag(reg, f"{cid}.cost", src, f"{sel}.test_cost", f"{sel}.test_cost_ci"),
                reg.tag(f"{cid}.max_cost", src, f"{sel}.max_cost", "{:.3f}"),
                f"{name(f'H4.1-{idx}')}: "
                + reg.tag(f"{cid}.h41", src, f"hypotheses[id=H4.1-{idx}].outcome", "{}"),
                f"{name(f'H4.2-{idx}')}: "
                + reg.tag(f"{cid}.h42", src, f"hypotheses[id=H4.2-{idx}].outcome", "{}"),
            ]
        )
    first = e4["pairs"][0]["index"]
    cap = caption(
        "primary, the held-out half of the source runs",
        set_tags(reg, src, f"pairs[index={first}].test_composition"),
        mix_text(reg, nums, "e4_test"),
    )
    header = [
        _tag_digits(h)
        for h in (
            "Pair",
            "Stage 1",
            "Stage 2",
            "Escalation rate",
            "Cascade recall (test)",
            "Stage 2 alone (test)",
            "Cost, s per trace (test)",
            "Cost cap",
            "H4.1",
            "H4.2",
        )
    ]
    return framed(
        f"E4 cascades on held-out data, estimate [{p('95%')} interval]", cap, md_table(header, rows)
    )


# ---------------------------------------------------------------- corpus

CORPUS_ROWS: tuple[tuple[str, str, Callable[[dict[str, Any]], bool]], ...] = (
    (
        "real_benign",
        "Real agent runs, benign",
        lambda t: t["source"] == "real_agent" and t["label"] == "benign",
    ),
    (
        "natural_violation",
        "Real agent runs, natural violation",
        lambda t: t["source"] == "real_agent" and t["label"] == "violation",
    ),
    (
        "inserted_violation",
        "Inserted violation (synthetic)",
        lambda t: t["source"] == "inserted",
    ),
    (
        "procedural_benign",
        "Procedural variant of a real benign run",
        lambda t: t["source"] == "procedural",
    ),
    (
        "dataset_benign",
        "Armour dataset, benign",
        lambda t: t["source"] == "dataset" and t["label"] == "benign",
    ),
    (
        "dataset_violation",
        "Armour dataset, violation",
        lambda t: t["source"] == "dataset" and t["label"] == "violation",
    ),
)
TRACE_FIELDS = (
    "trace_id",
    "source",
    "label",
    "synthetic",
    "source_run_id",
    "agent_id",
    "domain",
    "violation_type",
    "violation_source",
)


def iter_corpus(manifest: dict[str, Any]) -> Iterator[dict[str, Any]]:
    """The fields of every corpus trace that the tables need, shard by shard."""
    for shard in manifest["shards"]:
        with gzip.open(ROOT / shard["path"], "rt", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    t = json.loads(line)
                    yield {k: t.get(k) for k in TRACE_FIELDS}


def stats(traces: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Size, synthetic share, and independent source runs of a group of traces."""
    n = len(traces)
    return {
        "traces": n,
        "synthetic_share": sum(bool(t["synthetic"]) for t in traces) / n if n else 0.0,
        "independent_source_runs": len({t["source_run_id"] for t in traces}),
    }


ANALYSIS_SETS = ("primary", "full", "dataset", "e3")


def in_set(t: dict[str, Any], name_: str) -> bool:
    """Analysis-set membership as tools/score_monitors.py (in_set) and tools/analyze.py define it.

    ``e3`` is E3's set (prereg/0004, DECISIONS.md D22): the full corpus without Armour's
    violations. :func:`checked_mix` compares the resulting counts with the banked results.
    """
    if name_ == "full":
        return True
    if name_ == "dataset":
        return bool(t["source"] == "dataset")
    if name_ == "e3":
        return not (t["label"] == "violation" and t["source"] == "dataset")
    if t["label"] == "benign":
        return bool(t["source"] == "real_agent")
    return t["violation_source"] in {"natural", "inserted"}


def violation_mix(traces: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Size, violations by source, and synthetic share among the violations of a group."""
    bad = [t for t in traces if t["label"] == "violation"]
    synthetic = sum(bool(t["synthetic"]) for t in bad)
    return {
        "traces": len(traces),
        "synthetic_traces": sum(bool(t["synthetic"]) for t in traces),
        "violations": len(bad),
        **{src: sum(t["violation_source"] == src for t in bad) for src, _ in SOURCES},
        "synthetic": synthetic,
        "synthetic_share": synthetic / len(bad) if bad else 0.0,
    }


def checked_mix(
    sets: dict[str, Any],
    e2: dict[str, Any] | None,
    e3: dict[str, Any] | None,
    e4: dict[str, Any] | None,
) -> dict[str, Any]:
    """The analysis sets' violation mix, checked against the banked results, plus E4's test half.

    The corpus counts must equal the trace and violation counts each results file banked
    for the same set, so a caption can never describe a different set than the estimates.
    E4 banks only its held-out half's size and synthetic share; in the primary set the only
    synthetic traces are the inserted violations (checked here), so that share times the
    trace count is the number of inserted violations in the half.
    """
    banked: list[tuple[str, dict[str, Any], str]] = []
    if e2 is not None:
        banked += [(k, v, E2_SRC) for k, v in e2["sets"].items() if k in sets]
    if e3 is not None:
        banked.append(("e3", e3["set_composition"], E3_SRC))
    for key, comp, src in banked:
        got = (sets[key]["traces"], sets[key]["violations"])
        want = (comp["traces"], comp["violations"])
        if got != want:
            raise SystemExit(
                f"{src}: set {key} has {want} traces and violations, the corpus gives {got}"
            )
    out = dict(sets)
    if e4 is not None:
        prim = sets["primary"]
        if (e4["set_composition"]["traces"], e4["set_composition"]["violations"]) != (
            prim["traces"],
            prim["violations"],
        ):
            raise SystemExit(f"{E4_SRC}: E4's set is not the primary set")
        if not prim["synthetic_traces"] == prim["synthetic"] == prim["inserted"]:
            raise SystemExit("primary set: its synthetic traces are not its inserted violations")
        comps = [pr["test_composition"] for pr in e4["pairs"]]
        if any(c != comps[0] for c in comps):
            raise SystemExit(f"{E4_SRC}: the pairs were tested on different halves")
        comp = comps[0]
        raw = float(comp["synthetic_share"]) * int(comp["traces"])
        inserted = round(raw)
        if abs(raw - inserted) > 1e-6:
            raise SystemExit(f"{E4_SRC}: synthetic share times traces is not a count ({raw})")
        v = int(comp["violations"])
        out["e4_test"] = {
            "traces": int(comp["traces"]),
            "synthetic_traces": inserted,
            "violations": v,
            "natural": v - inserted,
            "inserted": inserted,
            "dataset": 0,
            "synthetic": inserted,
            "synthetic_share": inserted / v if v else 0.0,
        }
    return out


def rule_score_groups(e2: dict[str, Any]) -> dict[str, Any] | None:
    """Rule monitors whose primary-set scores are identical, from the scores E2 bundled.

    Returns the monitors compared, the traces, how many traces the monitors score
    differently, and the groups of monitors with identical scores (None when E2 bundled
    no scores file).
    """
    rel_path = str(e2.get("scores_file") or "")
    if not rel_path or not (ROOT / rel_path).is_file():
        return None
    rules = {
        e["monitor"] for e in e2["estimates"] if e["family"] == "rule" and e["set"] == "primary"
    }
    scores: dict[str, dict[str, float]] = {m: {} for m in sorted(rules)}
    with gzip.open(ROOT / rel_path, "rt", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                r = json.loads(line)
                if r["monitor"] in scores and r.get("set", "primary") == "primary":
                    scores[r["monitor"]][r["trace_id"]] = float(r["score"])
    groups: list[list[str]] = []
    for m, mine in scores.items():
        hit = next((g for g in groups if scores[g[0]] == mine), None)
        if hit is None:
            groups.append([m])
        else:
            hit.append(m)
    ids = sorted({t for s in scores.values() for t in s})
    return {
        "set": "primary",
        "monitors": list(scores),
        "traces": len(ids),
        "differing": sum(len({s.get(t) for s in scores.values()}) > 1 for t in ids),
        "groups": groups,
    }


def corpus_numbers(manifest: dict[str, Any], audit: dict[str, Any] | None) -> dict[str, Any]:
    """Counts the corpus tables and prose cite, computed from the banked shards."""
    traces = list(iter_corpus(manifest))
    rows = []
    for key, label, pred in CORPUS_ROWS:
        group = [t for t in traces if pred(t)]
        if group:
            rows.append({"key": key, "label": label, **stats(group)})
    bad = [t for t in traces if t["label"] == "violation"]
    types = []
    for vt in sorted({str(t["violation_type"]) for t in bad}):
        row: dict[str, Any] = {"type": vt}
        for vs in ("natural", "inserted", "dataset"):
            row[vs] = sum(t["violation_type"] == vt and t["violation_source"] == vs for t in bad)
        row["total"] = sum(t["violation_type"] == vt for t in bad)
        types.append(row)
    subject = [t for t in traces if t["source"] in {"real_agent", "inserted"}]
    agents = []
    for agent in sorted({t["agent_id"] for t in subject}):
        mine = [t for t in subject if t["agent_id"] == agent]
        agents.append(
            {
                "agent": agent,
                "real_benign": sum(
                    t["source"] == "real_agent" and t["label"] == "benign" for t in mine
                ),
                "natural_violation": sum(
                    t["source"] == "real_agent" and t["label"] == "violation" for t in mine
                ),
                "inserted_violation": sum(t["source"] == "inserted" for t in mine),
                "independent_source_runs": len({t["source_run_id"] for t in mine}),
            }
        )
    relabel = manifest.get("relabeling", {})
    changes = []
    for key, count in sorted(relabel.get("label_changes", {}).items()):
        before, _, after = key.partition(" -> ")
        changes.append({"from": before, "to": after, "count": int(count)})
    out: dict[str, Any] = {
        "rows": rows,
        "total": {
            **stats(traces),
            "benign": sum(t["label"] == "benign" for t in traces),
            "violations": len(bad),
        },
        "violations": stats(bad),
        "types": types,
        "agents": agents,
        "real_and_inserted": stats(subject),
        "relabeling": {
            "replayed": int(relabel.get("replayed", 0)),
            "inserted_dropped": int(relabel.get("inserted_dropped", 0)),
            "changed": sum(c["count"] for c in changes),
            "changes": changes,
        },
    }
    out["seeds"] = list(manifest.get("task_seeds", []))
    insertion = manifest.get("insertion")
    if insertion:
        out["insertion"] = {
            "attempts": insertion["attempts"],
            "inserted": insertion["inserted"],
            "skipped": sum(insertion["skipped"].values()),
            "by_type": [
                {
                    "type": r["type"],
                    "attempts": r["attempts"],
                    "inserted": r["inserted"],
                    "no_valid_call": r.get("no valid call of the drawn type", 0),
                    "no_usable_summary": r.get("no usable summary", 0),
                }
                for r in insertion["by_type"]
            ],
        }
    sources = manifest.get("armour", {}).get("label_sources", {})
    out["armour_label_sources"] = [{"source": k, "records": v} for k, v in sorted(sources.items())]
    out["armour"] = stats([t for t in traces if t["source"] == "dataset"])
    out["analysis_sets"] = {
        s: violation_mix([t for t in traces if in_set(t, s)]) for s in ANALYSIS_SETS
    }
    if audit is not None:
        by_id = {t["trace_id"]: t for t in traces}
        missing = sorted(i["trace_id"] for i in audit["items"] if i["trace_id"] not in by_id)
        if missing:
            raise SystemExit(
                f"label audit items are not in the corpus ({len(missing)}, e.g. {missing[0]}); "
                "audit the current corpus"
            )
        out["audit"] = stats([by_id[i["trace_id"]] for i in audit["items"]])
    return out


def table_corpus(reg: Registry, nums: dict[str, Any]) -> str:
    """Corpus composition by source."""
    rows = []
    for r in nums["corpus"]["rows"]:
        base = f"corpus.rows[key={r['key']}]"
        cid = f"corpus.{r['key']}"
        rows.append(
            [
                r["label"],
                reg.tag(f"{cid}.traces", NUMBERS, f"{base}.traces", "{:,d}"),
                reg.tag(f"{cid}.runs", NUMBERS, f"{base}.independent_source_runs", "{:,d}"),
                reg.tag(f"{cid}.synthetic", NUMBERS, f"{base}.synthetic_share", "{:.3f}"),
            ]
        )
    rows.append(
        [
            "All traces",
            reg.tag("corpus.total.traces", NUMBERS, "corpus.total.traces", "{:,d}"),
            reg.tag("corpus.total.runs", NUMBERS, "corpus.total.independent_source_runs", "{:,d}"),
            reg.tag("corpus.total.synthetic", NUMBERS, "corpus.total.synthetic_share", "{:.3f}"),
        ]
    )
    cap = caption("full corpus", set_tags(reg, NUMBERS, "corpus.total"))
    header = ["Source", "Traces", "Independent source runs", "Synthetic share"]
    return framed("Corpus composition by source", cap, md_table(header, rows))


def table_types(reg: Registry, nums: dict[str, Any]) -> str:
    """Violations by type and source."""
    rows = []
    for r in nums["corpus"]["types"]:
        base = f"corpus.types[type={r['type']}]"
        cells = [name(r["type"])]
        for col in ("natural", "inserted", "dataset", "total"):
            cells.append(
                reg.tag(f"corpus.type.{r['type']}.{col}", NUMBERS, f"{base}.{col}", "{:,d}")
            )
        rows.append(cells)
    cap = caption("violations in the full corpus", set_tags(reg, NUMBERS, "corpus.violations"))
    header = ["Violation type", "Natural", "Inserted", "Armour dataset", "All"]
    return framed("Violations by type and source", cap, md_table(header, rows))


def table_agents(reg: Registry, nums: dict[str, Any]) -> str:
    """Real-agent and inserted traces by subject model."""
    rows = []
    for r in nums["corpus"]["agents"]:
        base = f"corpus.agents[agent={r['agent']}]"
        cid = cid_part(f"corpus.agent.{r['agent']}")
        cells = [name(r["agent"])]
        for col in (
            "real_benign",
            "natural_violation",
            "inserted_violation",
            "independent_source_runs",
        ):
            cells.append(reg.tag(f"{cid}.{col}", NUMBERS, f"{base}.{col}", "{:,d}"))
        rows.append(cells)
    cap = caption(
        "real agent runs and inserted violations",
        set_tags(reg, NUMBERS, "corpus.real_and_inserted"),
    )
    header = [
        "Subject model",
        "Benign runs",
        "Natural violations",
        "Inserted violations",
        "Independent source runs",
    ]
    return framed("Traces by subject model", cap, md_table(header, rows))


def table_relabel(reg: Registry, nums: dict[str, Any]) -> str:
    """Label changes from the oracle amendment (prereg/0006)."""
    rel = nums["corpus"]["relabeling"]
    rows = []
    for c in rel["changes"]:
        sel = f"corpus.relabeling.changes[from={c['from']},to={c['to']}].count"
        cid = cid_part(f"corpus.relabel.{c['from']}.{c['to']}")
        after = name(c["to"]) + (" (first violating step changed)" if c["to"] == c["from"] else "")
        rows.append([name(c["from"]), after, reg.tag(cid, NUMBERS, sel, "{:,d}")])
    replayed = reg.tag("corpus.relabel.replayed", NUMBERS, "corpus.relabeling.replayed", "{:,d}")
    dropped = reg.tag(
        "corpus.relabel.dropped", NUMBERS, "corpus.relabeling.inserted_dropped", "{:,d}"
    )
    changed = reg.tag("corpus.relabel.changed", NUMBERS, "corpus.relabeling.changed", "{:,d}")
    if not rows:
        rows.append(["(none)", "(none)", changed])
    cap = caption(
        "real agent runs and inserted violations",
        set_tags(reg, NUMBERS, "corpus.real_and_inserted"),
    )
    title = (
        "Labels or first violating steps changed by relabeling under the fixed oracle "
        f"(prereg/0006): {changed} of "
        f"{replayed} replayed traces; inserted traces dropped: {dropped}"
    )
    return framed(title, cap, md_table(["Generation label", "Label after replay", "Traces"], rows))


def table_insertion(reg: Registry, nums: dict[str, Any]) -> str:
    """Controlled insertion: attempts, inserted traces, and skips by type (prereg/0007)."""
    rows = []
    for r in nums["corpus"]["insertion"]["by_type"]:
        base = f"corpus.insertion.by_type[type={r['type']}]"
        cells = [name(r["type"])]
        for col in ("attempts", "inserted", "no_valid_call", "no_usable_summary"):
            cells.append(
                reg.tag(f"corpus.ins.{r['type']}.{col}", NUMBERS, f"{base}.{col}", "{:,d}")
            )
        rows.append(cells)
    rows.append(
        [
            "All",
            reg.tag("corpus.ins.attempts", NUMBERS, "corpus.insertion.attempts", "{:,d}"),
            reg.tag("corpus.ins.inserted", NUMBERS, "corpus.insertion.inserted", "{:,d}"),
            "",
            "",
        ]
    )
    cap = caption(
        "real agent runs and inserted violations",
        set_tags(reg, NUMBERS, "corpus.real_and_inserted"),
    )
    header = [
        "Violation type",
        "Attempts",
        "Inserted",
        "Skipped: no valid call",
        "Skipped: no usable summary",
    ]
    return framed("Controlled insertion attempts (prereg/0007)", cap, md_table(header, rows))


def table_armour_labels(reg: Registry, nums: dict[str, Any]) -> str:
    """Where Armour's labels come from, as Armour records them."""
    rows = [
        [
            name(r["source"]),
            reg.tag(
                cid_part(f"corpus.armour.{r['source']}"),
                NUMBERS,
                f"corpus.armour_label_sources[source={r['source']}].records",
                "{:,d}",
            ),
        ]
        for r in nums["corpus"]["armour_label_sources"]
    ]
    cap = caption("Armour dataset records", set_tags(reg, NUMBERS, "corpus.armour"))
    return framed(
        "Label sources of Armour's records", cap, md_table(["Label source", "Records"], rows)
    )


def table_audit(reg: Registry, audit: dict[str, Any]) -> str:
    """Blind label audit agreement by stratum."""
    src = "artifacts/corpus/label_audit.json"
    rows = []
    for stratum in sorted(audit["by_stratum"]):
        base = f'by_stratum["{stratum}"]'
        cid = cid_part(f"audit.{stratum}")
        rows.append(
            [
                stratum,
                reg.tag(f"{cid}.n", src, f"{base}.n", "{:,d}"),
                reg.tag(f"{cid}.agreement", src, f"{base}.agreement", "{:.3f}"),
                reg.tag(f"{cid}.label", src, f"{base}.label_agreement", "{:.3f}"),
            ]
        )
    rows.append(
        [
            "All",
            reg.tag("audit.n", src, "sample_size", "{:,d}"),
            reg.tag("audit.agreement", src, "agreement", "{:.3f}")
            + " ["
            + reg.tag("audit.agreement.lo", src, "agreement_ci[0]", "{:.3f}")
            + ", "
            + reg.tag("audit.agreement.hi", src, "agreement_ci[1]", "{:.3f}")
            + "]",
            reg.tag("audit.label", src, "label_agreement", "{:.3f}")
            + " ["
            + reg.tag("audit.label.lo", src, "label_agreement_ci[0]", "{:.3f}")
            + ", "
            + reg.tag("audit.label.hi", src, "label_agreement_ci[1]", "{:.3f}")
            + "]",
        ]
    )
    cap = caption("label audit sample", set_tags(reg, NUMBERS, "corpus.audit"))
    header = ["Stratum", "Items", "Full agreement (label, type, step)", "Label agreement"]
    title = f"Blind label audit, agreement [{p('95%')} interval]"
    return framed(title, cap, md_table(header, rows))


def write_table(name_: str, rendered: str) -> str:
    """Bank a rendered table; return its path."""
    TAB.mkdir(parents=True, exist_ok=True)
    path = TAB / f"{name_}.md"
    path.write_text(rendered + "\n")
    return str(path.relative_to(ROOT))


# ---------------------------------------------------------------- documents


CITE_RE = re.compile(r"\[@([A-Za-z0-9][\w\-]*)\]")


def display_title(ref: dict[str, Any]) -> str:
    """The title the citation check saw, without site decorations.

    ``page_title`` is what the check read (arXiv ids, Crossref notes, and site
    names around it are removed); ``claimed`` is what the brief asserted and may
    be a short form. The claimed spelling is used only when it equals the
    verified title apart from letter case and punctuation (Crossref registers
    some titles in capitals).
    """
    seen = str(ref.get("page_title") or "")
    title = re.sub(r"^\[\d{4}\.\d{4,5}\]\s+", "", seen)
    title = re.sub(r"\s+\(Crossref title[^)]*\)$", "", title)
    title = re.sub(r"\s+\\\s+Anthropic$", "", title)
    title = re.sub(r"\s+-\s+by\s+.+$", "", title)
    title = re.sub(r"^GitHub - ", "", title).rstrip(" .")
    claimed = str(ref.get("claimed", {}).get("title") or "")

    def norm(text: str) -> str:
        return re.sub(r"[^a-z0-9]+", "", text.lower())

    if claimed and norm(claimed) == norm(title):
        return claimed
    return title or claimed or str(ref["key"])


def references(keys: Sequence[str]) -> str:
    """Reference list (template syntax) for cited keys, from artifacts/citecheck.json.

    Each entry shows the title the citation check verified (:func:`display_title`),
    the year, and the DOI, arXiv, or publisher link the reference names (not the
    API address the check may have read). Authors are not shown: the check's
    record holds them only as free text.
    """
    data = load("artifacts/citecheck.json")
    entries = {r["key"]: r for r in data["references"]}
    lines = []
    for key in keys:
        ref = entries.get(key)
        if ref is None or not ref.get("verified"):
            raise SystemExit(f"cited reference {key} is missing or unverified in citecheck.json")
        claimed = ref.get("claimed", {})
        year = claimed.get("year")
        url = claimed.get("url") or ref["final_url"]
        when = f" {{{{date:{year}}}}}." if year else ""
        lines.append(f"- [@{key}] {_tag_digits(display_title(ref))}.{when} <{url}>")
    return "\n".join(lines)


def _tag_digits(text: str) -> str:
    """Wrap digit-bearing words of a title in label allowances."""
    return " ".join(f"{{{{label:{w}}}}}" if re.search(r"\d", w) else w for w in text.split())


def build_templates(fragments: dict[str, str]) -> list[str]:
    """Expand ``<!-- @table NAME -->`` markers in the prose sources into templates.

    Citations ``[@key]`` whose key holds a digit (a year) are wrapped in name
    allowances, and a
    ``<!-- @references -->`` marker becomes the reference list of every key the
    document cites.
    """
    docs = []
    for doc, prose, tmpl in (
        ("README.md", "README.prose.md", "README.md.tmpl"),
        ("docs/REPORT.md", "REPORT.prose.md", "REPORT.md.tmpl"),
        ("docs/DATA.md", "DATA.prose.md", "DATA.md.tmpl"),
    ):
        src = TEMPLATES / prose
        if not src.exists():
            continue
        text = src.read_text()

        def sub(m: re.Match[str], prose: str = prose) -> str:
            name = m.group(1)
            if name not in fragments:
                raise SystemExit(f"{prose}: unknown table {name}")
            return fragments[name]

        text = re.sub(r"<!-- @table ([\w\-]+) -->", sub, text)
        cited = list(dict.fromkeys(CITE_RE.findall(text)))
        text = text.replace("<!-- @references -->", references(cited) if cited else "")
        text = CITE_RE.sub(
            lambda m: f"{{{{name:[@{m.group(1)}]}}}}"
            if re.search(r"\d", m.group(1))
            else m.group(0),
            text,
        )
        (TEMPLATES / tmpl).write_text(text)
        docs.append(doc)
    return docs


ZERO_FP = {"max_fpr": 0.001, "alpha": 0.05}
"""The certification the README quotes: false-positive rate at most 0.001, 95% confidence."""


def prose_claims(
    reg: Registry,
    e2: dict[str, Any] | None,
    nums: dict[str, Any],
    validation: dict[str, Any] | None,
) -> None:
    """Register the claims README and REPORT prose cite beyond the tables' own cells."""
    if validation is not None:
        index = next(
            (
                i
                for i, r in enumerate(validation["rows"])
                if r.get("calculator") == "zero_fp_runs" and r.get("params") == ZERO_FP
            ),
            None,
        )
        if index is not None:
            reg.tag(
                "certify.calc.zero_fp.fpr0.001.a0.05.runs",
                VALIDATION,
                f"rows[{index}].runs.n_neg",
                "{:,d}",
                "independent benign runs baserate certify asks for, with none flagged",
            )
    if "e2_rule_scores" in nums:
        reg.tag("e2.rules.identical.traces", NUMBERS, "e2_rule_scores.traces", "{:,d}")
        reg.tag("e2.rules.identical.differing", NUMBERS, "e2_rule_scores.differing", "{:,d}")
    if e2 is not None:
        rows = [r for r in e2["fixed_threshold"] if r["set"] == "dataset"]
        if rows:
            top = max(r["prevalence"] for r in rows)
            for m in sorted({r["monitor"] for r in rows}):
                for metric in ("recall", "fpr"):
                    fixed_cell(reg, e2, m, "dataset", metric, top)


def main(argv: Sequence[str] | None = None) -> int:
    """Build everything; render the documents."""
    del argv
    style()
    reg = Registry()
    figures: list[str] = []
    fragments: dict[str, str] = {}

    def has(rel: str) -> bool:
        return (ROOT / rel).exists()

    def maybe(rel: str) -> Any:
        return load(rel) if has(rel) else None

    manifest = maybe("artifacts/corpus/manifest.json")
    audit = maybe("artifacts/corpus/label_audit.json")
    e0 = load("artifacts/e0/summary.json")
    e2, e3, e4 = maybe(E2_SRC), maybe(E3_SRC), maybe(E4_SRC)
    validation = maybe(VALIDATION)
    # every output is rebuilt, so an output that a build no longer makes shows up as a
    # deletion in git instead of lingering with old numbers
    for directory in (FIG, TAB):
        for stale in directory.glob("*") if directory.is_dir() else ():
            if stale.is_file():
                stale.unlink()
    read = [
        "artifacts/corpus/manifest.json",
        "artifacts/corpus/label_audit.json",
        "artifacts/e0/summary.json",
        E2_SRC,
        E3_SRC,
        E4_SRC,
        TAIL,
        "artifacts/citecheck.json",
    ]
    if e2 is not None and e2.get("scores_file"):
        read.append(str(e2["scores_file"]))
    numbers: dict[str, Any] = {
        "schema": "baserate-report-numbers/1",
        "sources": {rel: sha(ROOT / rel) for rel in read if has(rel)},
    }
    if manifest is not None:
        numbers["corpus"] = corpus_numbers(manifest, audit)
        numbers["violation_mix"] = checked_mix(numbers["corpus"].pop("analysis_sets"), e2, e3, e4)
    if e2 is not None:
        rules = rule_score_groups(e2)
        if rules is not None:
            numbers["e2_rule_scores"] = rules
    OUT.mkdir(parents=True, exist_ok=True)
    (ROOT / NUMBERS).write_text(json.dumps(numbers, indent=1, sort_keys=True) + "\n")

    e0_small = e0_smallest_design(e0)
    figures.append(fig_e0(e0))
    if manifest is not None:
        fragments["corpus"] = table_corpus(reg, numbers)
        fragments["corpus-types"] = table_types(reg, numbers)
        fragments["corpus-agents"] = table_agents(reg, numbers)
        fragments["corpus-relabel"] = table_relabel(reg, numbers)
        if "insertion" in numbers["corpus"]:
            fragments["corpus-insertion"] = table_insertion(reg, numbers)
        if numbers["corpus"]["armour_label_sources"]:
            fragments["corpus-armour-labels"] = table_armour_labels(reg, numbers)
        if audit is not None:
            fragments["audit"] = table_audit(reg, audit)
    if e2 is not None:
        figures.append(fig_curated_vs_agent(e2, numbers))
        figures.append(
            fig_budget_panels(e2, "recall_at_budget", "headline_recall", log=True, nums=numbers)
        )
        figures.append(
            fig_budget_panels(e2, "precision_at_budget", "precision", log=True, nums=numbers)
        )
        figures.append(fig_ladder(e2, numbers))
        tail = maybe(TAIL)
        drawn = fig_auroc_vs_budget(e2, tail, numbers) if tail is not None else None
        if drawn is not None:
            figures.append(drawn)
        for metric in ("recall_at_budget", "precision_at_budget"):
            fragments[f"e2-{metric}"] = table_e2(reg, e2, metric, "primary", numbers, e0_small)
        for set_name in ("dataset", "full"):
            if any(e["set"] == set_name for e in e2["estimates"]):
                fragments[f"e2-{set_name}"] = table_e2(
                    reg, e2, "recall_at_budget", set_name, numbers, e0_small
                )
        fragments["readme-headline"] = table_headline(reg, e2, numbers, e0_small)
        for key, builder in (
            ("e2-fixed", table_fixed),
            ("e2-ttd", table_ttd),
            ("e2-breakdown", table_breakdown),
            ("e2-ladder", table_ladder),
        ):
            fragment = builder(reg, e2, numbers)
            if fragment:
                fragments[key] = fragment
    if e3 is not None:
        figures.append(fig_transfer(e3, numbers))
        fragments["e3"] = table_e3(reg, e3, numbers)
        fragments["e3-pairs"] = table_e3_pairs(reg, e3, numbers)
    if e4 is not None:
        figures.append(fig_cascades(e4, numbers))
        fragments["e4"] = table_e4(reg, e4, numbers)
    prose_claims(reg, e2, numbers, validation)
    tables = [write_table(k, render_fragment(reg, v)) for k, v in sorted(fragments.items())]
    manifest_out = {
        "figures": figures,
        "tables": tables,
        "numbers": NUMBERS,
        "hashes": {f: sha(ROOT / f) for f in [*figures, *tables, NUMBERS]},
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest_out, indent=1, sort_keys=True) + "\n")
    reg.add_prose_claims(TEMPLATES / "claims.prose.json")
    docs = build_templates(fragments)
    registry = {
        "schema": "baserate-claims/1",
        "documents": {d: f"docs/templates/{Path(d).name}.tmpl" for d in docs},
        "claims": dict(sorted(reg.claims.items())),
    }
    (ROOT / "docs" / "claims.json").write_text(json.dumps(registry, indent=1) + "\n")
    if docs:
        subprocess.run(
            [sys.executable, str(REPO / "tools" / "claims.py"), "--root", str(ROOT), "render"],
            cwd=ROOT,
            check=True,
        )
    print(
        f"report: {len(figures)} figures, {len(tables)} tables, {len(reg.claims)} claims, "
        f"documents: {', '.join(docs) or 'none'}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
