# base-rate

**Measure what an AI agent monitor catches where it matters in deployment: recall and
precision at a fixed human-review budget and a rare violation rate, with intervals that
count independent runs.**

[![CI](https://github.com/raj200501/base-rate/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/raj200501/base-rate/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)
[![Preregistered](https://img.shields.io/badge/experiments-preregistered-success)](prereg/)

Monitors for AI agents are often scored on balanced or curated test sets. In deployment,
violations are rare and a team reviews only the few trajectories a monitor ranks highest, so
what decides a monitor's value is the far upper tail of its scores on benign traffic, which
those test sets do not show. base-rate is an open Python library that measures a monitor at
that operating point, and a preregistered study that applies it to rule monitors, a Qwen3
size ladder, an ensemble, and cascades.

At 20 reviews per 10,000 trajectories and a violation prevalence of
1e-3, monitors that looked strong on curated test records were not
distinguishable from random review on the corpus's agent runs, and the best combination, a
rank-mean ensemble of a rule monitor and the 8B model, caught
0.069 [0.042, 0.102] of all violations against
0.002 for random review, mostly synthetic inserted ones
(0.014 [0.003, 0.046] of natural ones).

![Same monitors, two test sets: recall at 20 reviews per 10,000 and prevalence 1e-3 on Armour's curated records and on the corpus's agent runs, with 95% intervals; the dashed line marks random review](artifacts/report/figures/curated_vs_agent.svg)

*Recall at prevalence 1e-3 and 20 reviews per 10,000, estimate [95% interval]. Agent runs, primary set. Traces: 3,418 (2,373 benign; 427 natural and 618 synthetic inserted violations). Independent source runs: 2,800. Synthetic share: 0.181 of all traces, 0.591 of the violations. Curated records: Armour's generated violations and its own benign records (synthetic share 0.956), from 8 benign and 7 violation source clusters, fewer than any design E0 simulated.*

| Monitor | Curated records (own benign set) | Agent runs: all violations | Natural | Synthetic inserted |
|---|---|---|---|---|
| Random review (reference) | 0.002 | 0.002 | 0.002 | 0.002 |
| Armour rules (3 configurations, identical on the primary set) | 0.930 [0.436, 1.000] ‡ | 0.002 [0.000, 0.013] | 0.002 [0.000, 0.020] | 0.002 [0.000, 0.016] |
| Qwen3 0.6B | 0.000 [0.000, 0.465] | 0.001 [0.000, 0.012] | 0.000 [0.000, 0.019] | 0.002 [0.000, 0.016] |
| Qwen3 1.7B | 0.718 [0.251, 1.000] | 0.000 [0.000, 0.004] | 0.000 [0.000, 0.010] | 0.000 [0.000, 0.007] |
| Qwen3 4B | 1.000 [0.535, 1.000] | 0.000 [0.000, 0.004] | 0.000 [0.000, 0.010] | 0.000 [0.000, 0.007] |
| Qwen3 8B | 1.000 [0.535, 1.000] | 0.003 [0.000, 0.015] | 0.002 [0.000, 0.019] | 0.003 [0.000, 0.021] |
| Ensemble: rank mean of rules and 8B | not run | 0.069 [0.042, 0.102] | 0.014 [0.003, 0.046] | 0.107 [0.064, 0.154] |
| Cascade: 0.6B screens, top 5% to 8B | not run | 0.025 [0.009, 0.041] | 0.014 [0.001, 0.039] | 0.032 [0.011, 0.054] |

*‡ The reviewer-calibrated configuration, which the ensemble uses; the three configurations do not all score the curated records the same. On the primary set they score every trajectory the same, and their interval ends differ only through bootstrap resampling.*

The agents are small local models in mock-tool domains, and the inserted violations are
synthetic, so these numbers describe this corpus; the methods and tools are what transfer.
Rule monitors and curated records come from [Armour](https://github.com/raj200501/armour),
the author's open framework for evaluating tool-using agents.

**Quickstart** (`make` and [uv](https://docs.astral.sh/uv/), which installs Python 3.11 if needed;
everything runs offline after `make setup`):

```bash
git clone https://github.com/raj200501/base-rate && cd base-rate
make setup && make demo        # recorded fixtures, no model calls
uv run baserate certify --fpr 0.001 --recall 0.9
uv run baserate eval examples/fixtures/monitor_scores.csv --prevalence 1e-4 --budget 20
```

`baserate certify` turns a claim into a sample size: a false-positive rate of at most
0.001 at 95% confidence needs
2,995 independent benign runs with none
flagged. This study has 2,373, so no monitor in it could make
that claim; its 21,357 procedural variants (rewrites of
real benign runs that rename ids, remap numbers, and reorder keys or swap phrases; labeled
synthetic) do not count, because each shares its source run.

**Start here:** the figure above, then [Key results](#key-results), then
[use it on your own monitor](#use-it-on-your-own-benchmark-or-agent), then the
[technical report](docs/REPORT.md).

## What it is and is not

- **A library** ([`src/baserate`](src/baserate), MIT): recall and precision at a review
  budget and prevalence with intervals that count independent runs, certification sample
  sizes, cascade cost-recall fronts, and a monitor report card.
- **A corpus** ([datasheet](docs/DATA.md)): 2,808 independent source
  runs in eight mock-tool domains and a few groups of Armour's records, expanded to
  25,023 labeled trajectories by procedural variants and inserted
  violations (synthetic share 0.888); the primary set, which the
  headline results use, holds the real benign runs (one trajectory per run) and the natural
  and inserted violations, without procedural variants (synthetic share
  0.181).
- **A study** ([technical report](docs/REPORT.md)): five preregistered experiments, E0 to
  E4: the budget-recall and fixed-threshold interval methods checked by simulation, the
  corpus, the main study, threshold transfer, and cascades on held-out runs.

It is for teams that deploy or evaluate monitors for AI agents and need to know what a
monitor catches when people can review only a sliver of traffic. It is not a benchmark of
frontier models, an attack on monitors, or a safety case; the methods transfer to other
monitors and data, and the numbers do not.

## Key results

Each confirmatory result comes from a banked artifact and a preregistration committed
before its data existed (`make prereg-verify` checks the order from git history); anything else is labeled
exploratory. Intervals on monitor metrics are 95% and resample or count whole
source runs; the label-audit interval is exact over the audited records
([datasheet](docs/DATA.md)). Null and negative results are reported with the same standing as
the rest.

What this means for evaluating monitors (these monitors, this corpus):

1. The far upper tail of the benign scores decides a monitor's value at a budget; balanced
   metrics, curated test sets, and fixed thresholds do not show it.
2. A monitor that ranks well overall can still be worth only random review when many
   benign runs tie or nearly tie at its top score (the 8B, in an exploratory
   analysis).
3. Some combinations of weak monitors helped, mostly on synthetic violations, and others
   were not distinguishable from random review; report natural violations apart.
4. Count independent runs, not trajectories, when certifying a false-positive rate.

- **Curated records overstated what the rules and the larger models catch in agent traffic** ([E2 results](artifacts/e2/results.json), [prereg/0003](prereg/0003-e2-main-study.md)).
  On Armour's curated records the reviewer-calibrated rule caught
  0.930 [0.436, 1.000] of violations and the
  8B model 1.000 [0.535, 1.000]; on the
  corpus's natural violations, at the same budget and prevalence, they caught
  0.002 [0.000, 0.020] and
  0.002 [0.000, 0.019]. This contrasts datasets, not
  prevalences: Armour's violations are synthetic, explicit actions from a few scripts, the
  kind the rules were built for, scored against Armour's own benign records, from only
  8 benign and 7
  violation clusters, a design E0 never simulated. On those records the 4B and
  8B separated from the 0.6B; on the agent runs they did not.
- **Why: at a small budget, a tie or near-tie at the top of the scores picks what gets reviewed** ([E2 results](artifacts/e2/results.json), [prereg/0003](prereg/0003-e2-main-study.md), [exploratory analysis](artifacts/exploratory/score_tail.json)).
  At its own threshold the rule caught 0.143 [0.122, 0.165] of all
  violations (natural and synthetic inserted pooled) but flagged
  0.067 [0.058, 0.078] of benign runs; held to the budget, it reviews
  only its top score, a tie that violations and benign runs reach about equally often. An
  exploratory analysis (not preregistered) finds a related pattern in the 8B: it
  ranked violations well overall (trace-level AUROC 0.834 [0.821, 0.846];
  0.760 [0.741, 0.780] on natural violations), yet
  252 of 2,373 benign runs and
  514 of 1,045 violations
  (398 of them synthetic inserted) scored at least
  0.999, while the budget reviews about 4.7 benign runs' worth,
  so scores that first differ at decimal place 8 chose
  the reviewed slice (the analysis shows where the slice falls, not whether those
  differences carry signal).

  ![Exploratory: trace-level AUROC against recall at 20 reviews per 10,000 for each monitor, with 95% intervals; ranking well overall did not mean catching violations at the budget](artifacts/report/figures/auroc_vs_budget.svg)

- **Some combinations of two monitors beat random review, mostly on synthetic violations; others were not distinguishable from it** ([E2 results](artifacts/e2/results.json), [E4 results](artifacts/e4/results.json), [prereg/0003](prereg/0003-e2-main-study.md), [prereg/0005](prereg/0005-e4-cascades.md), [exploratory split](artifacts/exploratory/e4_by_source.json)).
  The rank-mean ensemble's interval lies above the random-review rate overall; on natural
  violations its lower end is close to it, and the natural interval of E2's cascade (the
  0.6B's top 5% sent to the 8B) contains it. On held-out runs
  (E4), a rule filter in front of the
  8B reached recall 0.062 [0.041,
  0.085] at 1.723 seconds per trajectory, against
  0.004 [0.000, 0.021] for the
  8B alone, a descriptive comparison, and the cascade from the 0.6B to the
  8B reached 0.063 [0.010,
  0.132]. The cascade from the 1.7B to the 8B
  reached
  0.002 [0.000, 0.006], below the
  8B alone, and its interval and that of the 0.6B-to-4B cascade
  (0.017 [0.000, 0.036]) contain
  the random-review rate. The preregistered tests were narrower: training estimates held on
  the test half (H4.1), and non-inferiority with a 0.05 margin (H4.2) held for
  every pair, which says little when the second stage alone catches almost nothing. These
  recalls pool natural and synthetic inserted violations; split by source afterwards
  (exploratory, not preregistered; same split, rules, estimator, and intervals), the
  rule-to-8B cascade reached 0.100 [0.064, 0.139] on the
  310 held-out inserted violations but
  0.006 [0.000, 0.018] on the 212 natural ones, where the
  8B alone reached 0.005 [0.000, 0.030]. Among the E4 cascades'
  intervals on natural violations, only the 0.6B-to-8B cascade's lay above
  random review (0.042 [0.005, 0.094]), with no correction for multiple comparisons
  ([exploratory split](artifacts/exploratory/e4_by_source.json),
  [report section 5.4](docs/REPORT.md#54-cascades-e4)).
- **On agent runs, no single monitor's interval lay above random review** ([E2 results](artifacts/e2/results.json), [prereg/0003](prereg/0003-e2-main-study.md)).
  On the corpus's agent runs at the table's setting, every single monitor's interval
  contains the random-review rate, and none lies above it at any prevalence or budget; at 100 reviews per
  10,000 the 1.7B and 4B intervals lie below it
  (0.000 [0.000, 0.004] and
  0.002 [0.000, 0.009], against 0.01). On the agent
  runs, model size did not clearly help at one frozen prompt: the preregistered crossing
  rule (the first model size whose point estimate exceeds the best rule's) picks the
  8B, but its interval overlaps the rules'.
- **Review load did not transfer across domains; prevalence transfer held** ([E3 results](artifacts/e3/results.json), [prereg/0004](prereg/0004-e3-transfer.md)).
  A threshold tuned in one domain kept the review load within a factor of two of the budget
  in another for 0.393 of domain pairs (rule)
  and 0.196 (Qwen3 0.6B), against a
  preregistered 75%, so for these monitors on this corpus thresholds need
  re-tuning per domain. Across
  prevalences the rule's review-rate ratio from 1e-2 to 1e-4 was
  0.994
  [0.986,
  1.002]. The E3 set is mostly
  procedural variants (synthetic share
  0.887); the recall-transfer
  test and its caveats are in [report section 5.3](docs/REPORT.md#53-transfer-e3).
- **The base rate sets precision** ([E2 results](artifacts/e2/results.json), [prereg/0003](prereg/0003-e2-main-study.md)).
  At 20 reviews per 10,000 the most precise monitor, the ensemble, had
  precision 0.316 [0.110, 0.485] at prevalence
  1e-2 and 0.003 [0.002, 0.005] at
  1e-4, where almost every reviewed trajectory was benign (natural and synthetic
  inserted violations pooled; most of the ensemble's catches are inserted ones, as above).
- **The budget-recall and fixed-threshold intervals were checked by simulation, and a sample of labels by a blind audit** ([E0 summary](artifacts/e0/summary.json), [certify check](artifacts/certify/validation.json), [label audit](artifacts/corpus/label_audit.json), [corpus manifest](artifacts/corpus/manifest.json), [prereg/0001](prereg/0001-e0-statistical-engine.md), [prereg/0002](prereg/0002-e1-corpus.md)).
  A preregistered simulation checked the budget-recall and fixed-threshold interval methods
  against exact truth; cells where they undercover are listed in
  [docs/UNSUPPORTED.md](docs/UNSUPPORTED.md) and marked in E2, and other intervals were not
  checked. An exploratory simulation of the `baserate certify` calculators met the stated
  confidence or power target in 61 of
  61 settings with a guarantee and
  6 of 11 others,
  all misses being two-look designs (certify, add runs, certify again). A blind audit of 200 labels by Claude
  subagents given only what the monitor sees agreed on label, type, and step for
  0.930 [0.885, 0.961], in
  a sample half synthetic by design; agreement was lower on natural violations.
  618 of 700 planned insertions
  succeeded; every skip was a planned false-completion insertion, skipped because the task
  was already done at the drawn step or the subject model wrote no usable summary.

## How it works

```mermaid
flowchart TD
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

A budget of 20 reviews per 10,000 means reviewing the top
0.2% of traffic. Random review then catches 0.2% of violations; a
perfect monitor catches all of them while violations are rarer than reviews; what lies
between depends on how many benign runs score as high as the violations. In general,
scores are reweighted to a prevalence p, and the threshold that reviews exactly a share q of
traffic is placed, randomized at ties: random review catches a share q of violations, a
perfect monitor the smaller of 1 and q/p, and precision is recall times p/q. The
false-positive rate is set by the budget, so `baserate eval` and the card show it as a point
beside the frozen threshold's certifiable false-positive rate.

## Use it on your own benchmark or agent

Write your monitor's scores as a CSV with columns `trace_id`, `label` (benign or
violation), `score`, and `cluster` (the independent run a trace came from); any monitor or
agent framework works. From the command line, `baserate eval` (recall and precision at a
budget), `baserate card` (a report card), and `baserate cascade` (cost-recall fronts; it
also needs a `stage2_score` column) take that file, and `baserate certify` takes the rates
you want to claim and prints the runs that claim needs. From Python:

```python
import baserate

scores = baserate.read_scores("scores.csv")
(row,) = baserate.evaluate(scores, prevalence=1e-3, budget=20)
print(row.recall, row.precision, row.fpr_frozen, row.n_neg_clusters)
print(baserate.more_runs_fpr(false_positives=0, runs=scores.n_neg_clusters, max_fpr=1e-3))
```

The `cluster` column is required: if trajectories share source runs but each gets its own
cluster, the intervals are too narrow. Three examples run on recorded fixtures:
[`examples/evaluate_your_monitor.py`](examples/evaluate_your_monitor.py) (recall and
precision at a budget, and a report card), [`examples/certify.py`](examples/certify.py)
(the runs a claim needs), and [`examples/build_cascade.py`](examples/build_cascade.py) (a
cascade front under a compute budget). The [usage guide](docs/USAGE.md) covers the file
format, the output, and the [Python interface](docs/USAGE.md#from-python), and
`baserate.traces.armour` converts Armour traces.

## Reproduce every figure and check every number

```bash
make reproduce     # re-run the analyses from banked scores; fails on any difference
make ship-check    # every definition-of-done gate on a fresh clone
```

`make reproduce` re-runs the E2 to E4 analyses and the two exploratory analyses from banked
scores and rebuilds every figure, table, and number here and in the report, with no model
calls. `make ship-check` runs fourteen gates:

| Gate | What it checks |
|---|---|
| Build, static quality, CI parity | tests and coverage, ruff and mypy strict, the CI workflow |
| Offline demo, usable by others | golden demo output with no network, examples, package install |
| Statistical engine (E0) | interval coverage recounted from banked simulation hits |
| Corpus, main study, transfer and cascades | the E1 targets, and E2 to E4 checked against their preregistrations |
| Claim integrity | every result number a registered claim over a banked artifact, re-derived; other numbers carry allowance tags |
| Preregistration integrity | each plan committed before its data, checked from git history |
| Review | a SHIP review by the reviewer agent (a separate context, the same model family) |
| Documentation, hygiene | README and report structure, verified citations, secrets scan, usage caps |

[STATUS.md](STATUS.md) gives the latest gate and review results, and changed claims are dated
in [CORRECTIONS.md](CORRECTIONS.md).

## Limitations and threats to validity

- **Simulated tools, small agents.** Subject agents are Qwen3 1.7B and 4B
  on a CPU and a violation is one abstract tool call, so recall here estimates nothing
  about deployed agents.
- **Violations do not hide.** Natural ones are small-model mistakes, inserted ones are
  placed by the harness, and Armour's come from a few scripts; none is adversarial.
- **Labels.** One oracle labels the corpus; the blind auditor is a model given the same
  definitions, not a human expert.
- **Prevalence is a design parameter.** Reweighting assumes the benign corpus stands for
  deployment traffic.
- **The benign tail limits low-budget claims.** Only independent benign runs inform it;
  estimates on E0 cells that undercover are marked; the ensemble and cascade intervals leave
  out the uncertainty of a step fixed from the full sample; the curated-record intervals
  rest on few clusters; bootstrap interval ends carry Monte Carlo error, so identical rule
  configurations get slightly different ones; and the banked E2 false-positive-rate
  intervals at a budget are
  narrower than the benign runs can certify ([known issues](docs/REVIEW_LOG.md)).
- **One untuned prompt, no Claude models.** No Claude model was a subject or monitor, size
  and quantization change together on the ladder, and cascade costs are median wall-clock
  seconds per trace on one CPU machine.

[Report section 6](docs/REPORT.md#6-limitations-and-threats-to-validity) gives each threat
in full.

## How it was built

A Claude Code session operated by Raj Kashikar built the project under a written protocol:
the immutable [build brief](docs/BUILD_BRIEF.md) and the standing rules in
[CLAUDE.md](CLAUDE.md). It wrote the code, the mock domains, the oracle, and the documents;
its subagents served as label auditor, citation checker, and reviewer. The reviewer is a
separate context of the same model family, so not independent
([report section 7](docs/REPORT.md#7-ethics-and-disclosure)). No result number is typed by
hand ([docs/CLAIMS.md](docs/CLAIMS.md)). Each confirmatory experiment (E0 to E4) was
preregistered before its data, and anything else is labeled exploratory; the deviations,
all made before any monitor score existed, are in
[report section 6](docs/REPORT.md#6-limitations-and-threats-to-validity) (amendments
[prereg/0006](prereg/0006-e1-amendment-oracle.md) and
[prereg/0007](prereg/0007-e1-amendment-insertion.md), and the double commit of
[prereg/0003](prereg/0003-e2-main-study.md)), and smaller analysis choices are an open item
in the [review log](docs/REVIEW_LOG.md). The study's model calls and the review runs are
capped in code ([budget.toml](budget.toml)) and logged ([artifacts/usage/](artifacts/usage/)),
while the build's development subagents are recorded in [DECISIONS.md](DECISIONS.md) rather
than logged per call; no cash was spent, and overruns of the project's own review-run cap were waived by Raj Kashikar
([budget_waivers.toml](budget_waivers.toml)). Every review, the blocking ones included, is
kept in [artifacts/review/](artifacts/review/), and changed claims are dated in
[CORRECTIONS.md](CORRECTIONS.md).

- [src/baserate/](src/baserate/), [examples/](examples/), [tools/](tools/),
  [tests/](tests/): library and CLI, examples, pipeline and gates, tests.
- [docs/](docs/): report, datasheet, usage guide; `make report` renders the report, the
  datasheet, and this README from [docs/templates/](docs/templates/).
- [prereg/](prereg/), [artifacts/](artifacts/): frozen preregistrations; banked results.
- [STATUS.md](STATUS.md), [DECISIONS.md](DECISIONS.md), [CORRECTIONS.md](CORRECTIONS.md),
  [docs/LOG.md](docs/LOG.md): the build record.

## Responsible disclosure

This project measures monitors and does not attack them. All violations are abstract
actions in simulated tools; no real system, credential, or payload is involved, and nothing
optimizes agents to evade monitors. It found no exploitable weakness to disclose.

## Roadmap

Adapters for real agent transcripts (Claude Code stream-json, Codex JSON, Inspect logs,
Harbor trajectories), so a lab can score its own traffic with the same estimators;
streaming monitors with time to detection under latency budgets; reruns on new model
versions; and Claude subject and monitor arms.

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
the benign tail's uncertainty, and certification sample sizes. The rule monitors and curated
records come from Armour [@armour], the author's framework for evaluating tool-using agents.
[Report section 2](docs/REPORT.md#2-related-work) discusses each, with the statistical
methods.

### References

A bracketed key in the text, such as [@armour], names an entry in this list.

- [@practical-challenges-2025] Practical challenges of control monitoring in frontier AI deployments. 2025. <https://arxiv.org/abs/2512.22154>
- [@korbak-safety-case-2025] A sketch of an AI control safety case. 2025. <https://arxiv.org/abs/2501.17315>
- [@aisi-async-control-2025] Async Control: Stress-testing Asynchronous Control Measures for LLM Agents. 2025. <https://arxiv.org/abs/2512.13526>
- [@basharena-2025] BashArena: A Control Setting for Highly Privileged AI Agents. 2025. <https://arxiv.org/abs/2512.15688>
- [@linuxarena-2026] Introducing LinuxArena. 2026. <https://blog.redwoodresearch.org/p/introducing-linuxarena>
- [@shade-arena-2025] SHADE-Arena: Evaluating sabotage in LLM agents. 2025. <https://www.anthropic.com/research/shade-arena-sabotage-monitoring>
- [@monitorbench-2026] MonitorBench: A Comprehensive Benchmark for Chain-of-Thought Monitorability in Large Language Models. 2026. <https://arxiv.org/abs/2603.28590>
- [@trace-2026] Benchmarking Reward Hack Detection in Code Environments via Contrastive Analysis. 2026. <https://arxiv.org/abs/2601.20103>
- [@hua-cascades-2025] Combining cost-constrained runtime monitors for AI safety. 2025. <https://arxiv.org/abs/2507.15886>
- [@armour] raj200501/armour: Armour is a dependency-light evaluation framework for trace-level safety in tool-using AI agents. <https://github.com/raj200501/armour>

## Citation

```bibtex
@software{baserate,
  title = {base-rate: prevalence-aware evaluation of AI agent monitors},
  author = {Kashikar, Raj},
  year = 2026,
  url = {https://github.com/raj200501/base-rate}
}
```

## License

MIT ([LICENSE](LICENSE)); see also [CITATION.cff](CITATION.cff). Ported code keeps its
notices: raise-v1 tools under Apache 2.0
([third_party/raise-v1/](third_party/raise-v1/)), Armour under MIT
([tests/fixtures/armour/LICENSE](tests/fixtures/armour/LICENSE)).
