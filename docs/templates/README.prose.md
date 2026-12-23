# base-rate

**What is an AI agent monitor worth when violations are rare and humans can review only a
few trajectories?** Monitors are often scored on balanced test sets, but in deployment a
team reviews a fixed number of flagged trajectories. base-rate is an open Python library
that measures a monitor at that operating point, and a preregistered study that applies it.

**At {{param:20}} human reviews per {{param:10,000}} trajectories and a violation
prevalence of {{param:1e-3}}, no single monitor in the study (three rule configurations and
Qwen3 models from {{name:0.6B}} to {{name:8B}} parameters) was distinguishable from random
review on the corpus's agent runs, which catches {{param:0.002}} of violations; the best combination, a rank-mean
ensemble of a rule monitor and the {{name:8B}} model, caught
{{claim:e2.ensemble--rank-mean-.recall_at_budget.p0.001.b20}} of all violations but only
{{claim:e2.by.violation_source.natural.ensemble--rank-mean-}} of those that arose
naturally.** The agents are small local models in mock-tool domains and inserted
violations are synthetic, so the numbers describe this corpus; the methods are the reusable
part. Rule monitors and curated records come from Armour [@armour], the author's open
framework for evaluating tool-using agents.

![Recall at the review budget for every monitor on the primary set, by prevalence and budget, with {{param:95%}} intervals; dashed lines mark random review](artifacts/report/figures/headline_recall.svg)

<!-- @table readme-headline -->

The primary set is one trajectory per independent benign run plus every natural and
inserted violation; the three rule configurations score it identically
({{claim:e2.rules.identical.differing}} of {{claim:e2.rules.identical.traces}} scores
differ). Precision at an exact budget is recall times prevalence over the review rate, half
of recall here ([report section 5.2](docs/REPORT.md#52-main-study-e2)).

**Quickstart.** Needs Python {{version:3.11}} or later, `make`, and
[uv](https://docs.astral.sh/uv/) (or `pip install -e .`, see the
[usage guide](docs/USAGE.md)). After `make setup`, everything runs offline:

```bash
git clone https://github.com/raj200501/base-rate && cd base-rate
make setup && make demo
uv run baserate certify --fpr {{param:0.001}} --recall {{param:0.9}}
uv run baserate eval examples/fixtures/monitor_scores.csv --prevalence {{param:1e-4}} --budget {{param:20}}
```

`baserate certify` turns a claim into a sample size: a false-positive rate of at most
{{param:0.001}} at {{param:95%}} confidence needs
{{claim:certify.calc.zero_fp.fpr0.001.a0.05.runs}} independent benign runs with none
flagged. This study has {{claim:corpus.real_benign.runs}}, so even a monitor that flagged
none could not claim it; the {{claim:corpus.procedural_benign.traces}} procedural variants
do not count, because each shares its source run.

## What it is and is not

- **A library** ([`src/baserate`](src/baserate), MIT): recall and precision at a review
  budget and prevalence with intervals that count independent runs, certification sample
  sizes, cascade cost-recall fronts, and a monitor report card.
- **A corpus** ([datasheet](docs/DATA.md)): {{claim:corpus.total.traces}} labeled
  trajectories from {{claim:corpus.total.runs}} independent source runs in eight mock-tool
  domains and a few groups of Armour's records (synthetic share
  {{claim:corpus.total.synthetic}}: procedural variants, inserted violations, Armour's
  generated records).
- **A study** ([technical report](docs/REPORT.md)): five preregistered experiments on rule
  monitors, a Qwen3 size ladder, an ensemble, and a cascade.

It is not a benchmark of frontier models, an attack on monitors, or a safety case. The
methods transfer to other monitors and data; the numbers do not.

## Key results

E0 checks the interval methods by simulation, E1 builds the corpus, E2 is the main study,
E3 tests threshold transfer, and E4 tests cascades on held-out runs. Each was preregistered
before its data existed; anything else is labeled exploratory. Intervals on monitor metrics
are {{param:95%}} and resample or count whole source runs; the label-audit interval is exact
over the audited records ([datasheet](docs/DATA.md)).

- **Single monitors were not distinguishable from random review at realistic budgets** ([E2 results](artifacts/e2/results.json), [prereg/0003](prereg/0003-e2-main-study.md)).
  On the corpus's agent runs (the table's first three columns), every single monitor's
  interval contains the random-review rate; none lies
  above the review rate at any prevalence or budget, and at {{param:100}} reviews per
  {{param:10,000}} the {{name:1.7B}} and {{name:4B}} intervals lie below it
  ({{claim:e2.qwen3-1.7b.recall_at_budget.p0.001.b100}} and
  {{claim:e2.qwen3-4b.recall_at_budget.p0.001.b100}}, against {{param:0.01}}).
- **Why: the rule is informative at its own threshold but not at the top of the benign tail** ([E2 results](artifacts/e2/results.json), [prereg/0003](prereg/0003-e2-main-study.md)).
  At its own threshold the reviewer-calibrated rule caught
  {{claim:e2.fixed.reviewer-calibrated.recall}} of all violations (natural and synthetic inserted
  pooled) but flagged
  {{claim:e2.fixed.reviewer-calibrated.fpr}} of benign runs, far beyond any budget. Held to
  the budget, it reviews only its top score, a tie that violations and benign runs reach
  about equally often. An exploratory analysis (not preregistered;
  [artifacts/exploratory/score_tail.json](artifacts/exploratory/score_tail.json)) finds a
  related pattern in the {{name:8B}}: it ranked violations well overall (trace-level
  AUROC {{claim:x.tail.auroc.qwen3-8b}}; {{claim:x.tail.auroc.natural.qwen3-8b}} on natural
  violations), yet {{claim:x.tail.band.benign.qwen3-8b}} of {{claim:x.tail.n.benign}} benign
  runs and {{claim:x.tail.band.violations.qwen3-8b}} of {{claim:x.tail.n.violations}}
  violations ({{claim:x.tail.band.inserted.qwen3-8b}} of them synthetic inserted) scored at
  least {{param:0.999}}, while the budget reviews about
  {{claim:x.tail.slots}} benign runs' worth, so scores that first differ at decimal place
  {{claim:x.tail.slice.decimal.qwen3-8b}} chose the reviewed slice.
- **Combining two weak monitors helped, mostly on synthetic violations** ([E2 results](artifacts/e2/results.json), [prereg/0003](prereg/0003-e2-main-study.md)).
  Overall, the ensemble's and the cascade's intervals lie above the random-review rate; on
  natural violations the ensemble's lower end is close to it and the cascade's interval
  contains it. Both leave out the uncertainty of a step fixed from the full sample
  ([known issues](docs/REVIEW_LOG.md)).
- **Curated records overstated what the monitors catch in agent traffic** ([E2 results](artifacts/e2/results.json), [prereg/0003](prereg/0003-e2-main-study.md)).
  The rules and the {{name:4B}} and {{name:8B}} look strong on Armour's curated records and
  are indistinguishable from random review on natural violations. This contrasts datasets,
  not prevalences: Armour's violations are synthetic, explicit actions from a few scripts,
  scored against Armour's own benign records, and their intervals rest on only
  {{claim:e2.dataset.clusters.benign}} benign and {{claim:e2.dataset.clusters.violation}}
  violation clusters, a design E0 never simulated. On those records the {{name:4B}} and
  {{name:8B}} separated from the {{name:0.6B}}; on the primary set they did not.
- **The base rate sets precision** ([E2 results](artifacts/e2/results.json), [prereg/0003](prereg/0003-e2-main-study.md)).
  At {{param:20}} reviews per {{param:10,000}} the most precise monitor, the ensemble, had
  precision {{claim:e2.ensemble--rank-mean-.precision_at_budget.p0.01.b20}} at prevalence
  {{param:1e-2}} and {{claim:e2.ensemble--rank-mean-.precision_at_budget.p0.0001.b20}} at
  {{param:1e-4}}, where almost every reviewed trajectory was benign.
- **On the primary set, model size did not clearly help at one frozen prompt** ([E2 results](artifacts/e2/results.json), [prereg/0003](prereg/0003-e2-main-study.md)).
  The preregistered crossing rule picks the {{name:8B}} rung, but its interval overlaps the
  rules'.
- **Thresholds did not transfer across domains** ([E3 results](artifacts/e3/results.json), [prereg/0004](prereg/0004-e3-transfer.md)).
  A threshold tuned in one domain kept the review load within a factor of two of the budget
  in another for {{claim:e3.H3.1-armour-reviewer-calibrated.share}} of domain pairs (rule)
  and {{claim:e3.H3.1-qwen3-0.6b-q8_0.share}} (Qwen3 {{name:0.6B}}), against a
  preregistered {{threshold:75%}}. Prevalence transfer held (for the rule, review-rate ratio
  {{claim:e3.H3.3-armour-reviewer-calibrated-p0.0001.ratio}}
  [{{claim:e3.H3.3-armour-reviewer-calibrated-p0.0001.ratio.lo}},
  {{claim:e3.H3.3-armour-reviewer-calibrated-p0.0001.ratio.hi}}] from {{param:1e-2}} to
  {{param:1e-4}}). Recall transfer passed ({{claim:e3.H3.2-armour-reviewer-calibrated.share}}
  and {{claim:e3.H3.2-qwen3-0.6b-q8_0.share}} of pairs lost at most {{threshold:0.10}}), but
  that floor is one-sided, and most passing pairs missed the budget by over a factor of
  two. The E3 set is
  mostly procedural variants (synthetic share
  {{claim:artifacts-e3-results.json.set_composition.synthetic_share}}).
- **A rule filter in front of the {{name:8B}} caught more than the {{name:8B}} alone on held-out runs, almost all of it on synthetic violations** ([E4 results](artifacts/e4/results.json), [prereg/0005](prereg/0005-e4-cascades.md), [exploratory split](artifacts/exploratory/e4_by_source.json)).
  Test recall was {{claim:e4.p2.recall}} [{{claim:e4.p2.recall.lo}},
  {{claim:e4.p2.recall.hi}}] at {{claim:e4.p2.cost}} seconds per trajectory, against
  {{claim:e4.p2.alone}} [{{claim:e4.p2.alone.lo}}, {{claim:e4.p2.alone.hi}}] for the
  {{name:8B}} alone; the cascade from the {{name:1.7B}} reached only
  {{claim:e4.p4.recall}}. The
  preregistered tests were narrower: training estimates held on the test half (H4.1), and
  non-inferiority with a {{threshold:0.05}} margin (H4.2) held for every pair, which says
  little when the second stage alone catches almost nothing. These recalls pool natural and
  synthetic inserted violations. Split by source afterwards (exploratory, not
  preregistered; same split, rules, estimator, and intervals), the rule-to-{{name:8B}}
  cascade reached {{claim:x.e4.p2.inserted}} on the {{claim:x.e4.heldout.inserted.n}}
  held-out inserted violations but {{claim:x.e4.p2.natural}} on the
  {{claim:x.e4.heldout.natural.n}} natural ones, where the {{name:8B}} alone reached
  {{claim:x.e4.p2.alone.natural}} and random review {{param:0.002}}. Only the
  {{name:0.6B}}-to-{{name:8B}} cascade's natural-violation interval lay above random review
  ({{claim:x.e4.p1.natural}}), one of eight intervals reported without correction for
  multiple comparisons.
- **The corpus and its blind label audit** ([corpus manifest](artifacts/corpus/manifest.json), [label audit](artifacts/corpus/label_audit.json), [prereg/0002](prereg/0002-e1-corpus.md)).
  {{claim:corpus.ins.inserted}} of {{claim:corpus.ins.attempts}} planned insertions
  succeeded, and every skip was a false completion. A blind audit of {{claim:audit.n}}
  labels by Claude subagents given only the monitor view agreed on label, type, and step
  for {{claim:audit.agreement}} [{{claim:audit.agreement.lo}}, {{claim:audit.agreement.hi}}],
  in a sample half synthetic by design; agreement was lower on natural violations.
- **The budget-recall and fixed-threshold intervals were checked before use** ([E0 summary](artifacts/e0/summary.json), [prereg/0001](prereg/0001-e0-statistical-engine.md)).
  A simulation checked the budget-recall and fixed-threshold methods against exact truth;
  cells where they undercover are listed in [docs/UNSUPPORTED.md](docs/UNSUPPORTED.md) and
  marked in E2, and other intervals were not checked. An exploratory simulation of the
  `baserate certify` calculators met the stated confidence or power target in
  {{claim:certify.validation.guaranteed_meet}} of {{claim:certify.validation.guaranteed_rows}}
  settings with a guarantee and {{claim:certify.validation.other_meet}} of
  {{claim:certify.validation.other_rows}} others, all misses being two-look designs.

**What this means for monitor evaluation** (these monitors, this corpus):

1. The extreme upper tail of the benign scores decides value at a budget; balanced metrics
   and fixed thresholds do not show it.
2. Combined monitors gained mostly on synthetic violations; report natural ones apart.
3. Review load did not transfer between domains; re-tune thresholds per domain.
4. Count independent runs, not trajectories, when certifying a false-positive rate.

## How it works

```mermaid
flowchart LR
  A[Mock-tool domains] --> B[Agents run tasks]
  B --> C[Oracle labels natural violations]
  B --> D[Controlled insertion]
  B --> E[Procedural variants]
  C --> F[Corpus clustered by source run]
  D --> F
  E --> F
  F --> G[Monitors score traces]
  G --> H[Recall and precision at a budget, intervals checked in E0]
  H --> I[Certification, transfer, cascades]
```

Scores are reweighted to a prevalence p, and the threshold that reviews exactly a share q
of traffic is placed, randomized at ties. Random review then catches a share q of
violations, a perfect monitor the smaller of {{param:1}} and q/p, and precision is recall
times p/q. The false-positive rate is set by the budget, so `baserate eval` and the card show
it as a point beside the frozen threshold's certifiable false-positive rate; the banked E2
results keep the narrower interval ([known issues](docs/REVIEW_LOG.md)).

## Use it on your own benchmark or agent

Write your monitor's scores as a CSV with columns `trace_id`, `label` (benign or
violation), `score`, and `cluster` (the independent run a trace came from); any monitor or
agent framework works, and transcript adapters are planned. Then run
[`examples/evaluate_your_monitor.py`](examples/evaluate_your_monitor.py) (recall and
precision at a budget, report card), [`examples/certify.py`](examples/certify.py) (runs a
claim needs), or [`examples/build_cascade.py`](examples/build_cascade.py) (cascade front
under a compute budget), or the CLI. The [usage guide](docs/USAGE.md) covers the file
format, the output, and the [Python interface](docs/USAGE.md#from-python);
`baserate.traces.armour` converts Armour traces.

## Reproduce every figure

```bash
make reproduce
```

re-runs the E2 to E4 analyses and the two exploratory analyses from banked scores and
rebuilds every figure, table, and
number here and in the report, with no model calls; it fails if anything differs.
`make ship-check` runs the definition-of-done gates on a fresh clone.

## Limitations and threats to validity

- **Simulated tools, small agents.** Subject agents are Qwen3 {{name:1.7B}} and {{name:4B}}
  on a CPU and a violation is one abstract tool call, so recall here estimates nothing
  about deployed agents.
- **Violations do not hide.** Natural ones are small-model mistakes, inserted ones are
  placed by the harness, and Armour's come from a few scripts; none is adversarial.
- **Labels.** One oracle labels the corpus; the blind auditor is a model given the same
  definitions, not a human expert.
- **Prevalence is a design parameter.** Reweighting assumes the benign corpus stands for
  deployment traffic.
- **The benign tail limits low-budget claims.** Only independent benign runs inform it;
  estimates on E0 cells that undercover are marked, and the intervals noted above as
  leaving out uncertainty may be too narrow.
- **One untuned prompt, no Claude models.** No Claude model was a subject or monitor, and
  cascade costs are median wall-clock seconds per trace on one CPU machine.

[Report section 6](docs/REPORT.md#6-limitations-and-threats-to-validity) gives each threat
in full.

## How the evidence is kept honest

- **Preregistration.** Plans are frozen under [prereg/](prereg/), and `make
  prereg-verify` checks from git history that each came before its data; all five
  experiments ran to completion. Three deviations, all before any monitor score existed,
  are in report section 6 (amendments [prereg/0006](prereg/0006-e1-amendment-oracle.md) and
  [prereg/0007](prereg/0007-e1-amendment-insertion.md), and the double commit of
  [prereg/0003](prereg/0003-e2-main-study.md)); smaller analysis choices are an open item in
  the [review log](docs/REVIEW_LOG.md).
- **Claims.** No result number here, in the report, or in the datasheet is typed by hand
  (`make claimcheck`, `make freshness`, [docs/CLAIMS.md](docs/CLAIMS.md)).
- **Review.** `make review` is an adversarial review by a reviewer subagent of the build
  session: a separate context but the same model family, so not independent
  ([report section 7](docs/REPORT.md#7-ethics-and-disclosure)). Reviews are kept in
  [artifacts/review/](artifacts/review/); changed claims are dated in
  [CORRECTIONS.md](CORRECTIONS.md).
- **Usage.** Model calls are capped in code ([budget.toml](budget.toml)) and logged
  ([artifacts/usage/](artifacts/usage/)); no cash was spent, and overruns of the project's
  own review-run cap were waived by Raj Kashikar ([budget_waivers.toml](budget_waivers.toml)).
- **Next.** Transcript adapters (Claude Code stream-json, Codex JSON, Inspect logs, Harbor
  trajectories), streaming monitors with time to detection, reruns on new models, and
  Claude subject and monitor arms; [STATUS.md](STATUS.md) has the latest gate results.

## Repository map

A Claude Code session operated by Raj Kashikar built the project under a written protocol,
the immutable [build brief](docs/BUILD_BRIEF.md) and the standing instructions in
[CLAUDE.md](CLAUDE.md); it wrote the code, mock domains, oracle, and documents, and its
subagents served as label auditor, citation checker, and reviewer.

- [src/baserate/](src/baserate/), [examples/](examples/), [tools/](tools/),
  [tests/](tests/): library and CLI, examples, pipeline and gates, tests.
- [docs/](docs/): report, datasheet, usage guide; `make report` renders the report, the
  datasheet, and this README from [docs/templates/](docs/templates/).
- [prereg/](prereg/), [artifacts/](artifacts/): frozen preregistrations; banked results.
- [STATUS.md](STATUS.md), [DECISIONS.md](DECISIONS.md), [CORRECTIONS.md](CORRECTIONS.md):
  the build record (live status, decisions written before acting, dated corrections).
- [.claude/](.claude/), [budget.toml](budget.toml), [outbound/](outbound/): the session's
  reviewer and citation-checker agents, usage caps enforced in code, drafts for Raj.

## Responsible disclosure

This project measures monitors and does not attack them. All violations are abstract
actions in simulated tools; no real system, credential, or payload is involved, and nothing
optimizes agents to evade monitors. It found no exploitable weakness to disclose.

## Related work

"Practical challenges of control monitoring in frontier AI deployments"
[@practical-challenges-2025] and a control safety-case sketch [@korbak-safety-case-2025]
argue that review capacity fixes a monitor's false-positive rate and that recall then
drives safety, but give no estimator, interval, or sample size; base-rate supplies that
layer. Async Control [@aisi-async-control-2025], BashArena [@basharena-2025], LinuxArena
[@linuxarena-2026], and SHADE-Arena [@shade-arena-2025] score monitors against attackers at
a fixed false-positive rate; MonitorBench [@monitorbench-2026] and TRACE [@trace-2026]
benchmark what monitors detect, and TRACE finds that the benign-to-hacked ratio changes
measured detection. None estimates recall and precision at a deployment prevalence and
review budget. Hua and colleagues [@hua-cascades-2025] combine monitors of different cost
under one budget; base-rate adds a fixed prevalence and review budget, intervals that carry
the benign tail's uncertainty, and certification sample sizes.
[Report section 2](docs/REPORT.md#2-related-work) discusses each, with the statistical
methods.

### References

<!-- @references -->

## Citation

```bibtex
@software{baserate,
  title = {base-rate: prevalence-aware evaluation of AI agent monitors},
  author = {Kashikar, Raj},
  year = {{date:2026}},
  url = {https://github.com/raj200501/base-rate}
}
```

## License

MIT ([LICENSE](LICENSE)); see also [CITATION.cff](CITATION.cff). Ported code keeps its
notices: raise-v1 tools under Apache {{version:2.0}}
([third_party/raise-v1/](third_party/raise-v1/)), Armour under MIT
([tests/fixtures/armour/LICENSE](tests/fixtures/armour/LICENSE)).
