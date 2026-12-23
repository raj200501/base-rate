# base-rate: what an AI agent monitor is worth at realistic prevalence

Technical report. Every result number in this document is rendered from a banked
artifact under `artifacts/` by `make report`; parameters, dates, and labels carry
explicit allowance tags in the source (docs/templates/REPORT.prose.md). Synthetic
and procedurally generated data are labeled as such wherever they appear.

<!-- @section abstract -->

## Abstract

A monitor over an agent's traffic is worth what it catches at the prevalence of real
violations and the number of trajectories humans can review, not its accuracy on a
balanced test set. base-rate is an open library that estimates recall, precision, and the
false-positive rate at a fixed review budget and a stated prevalence, with budget-recall and
fixed-threshold interval methods whose coverage a preregistered simulation checked, and
sample-size and cascade tools built on the same estimators. We apply it, in
preregistered experiments, to {{claim:corpus.total.traces}} labeled trajectories from
{{claim:corpus.total.runs}} independent source runs of small local agents in eight
mock-tool domains and a few groups of Armour's records (synthetic share
{{claim:corpus.total.synthetic}}: procedural variants, inserted violations, and Armour's
generated records), and to three Armour rule configurations, Qwen3 monitors from
{{name:0.6B}} to {{name:8B}} parameters, one ensemble, and one cascade.

At {{param:20}} reviews per {{param:10,000}} trajectories and a prevalence of
{{param:1e-3}}, no single monitor was distinguishable from random review on agent runs; the best
combination, a rank-mean ensemble of a rule monitor and the {{name:8B}} model, reached
recall {{claim:e2.ensemble--rank-mean-.recall_at_budget.p0.001.b20}}, mostly on synthetic
inserted violations. Rule thresholds that catch {{claim:e2.fixed.reviewer-calibrated.recall}}
of violations flag {{claim:e2.fixed.reviewer-calibrated.fpr}} of benign runs, far more than
any budget studied allows. The rule monitors and the {{name:4B}} and {{name:8B}} models
reached recall near one, with wide intervals, on Armour's curated records, so results on
curated records said little about value on agent traffic. Thresholds tuned in one domain
kept the review load within a factor of two of the budget in only
{{claim:e3.H3.1-armour-reviewer-calibrated.share}} of domain pairs for a rule monitor and
{{claim:e3.H3.1-qwen3-0.6b-q8_0.share}} for the {{name:0.6B}} model. On held-out data a
cascade from a rule filter to the {{name:8B}} model caught more than the {{name:8B}} alone
at a fraction of its compute, and one from the {{name:1.7B}} caught less, in descriptive
comparisons that pool natural and synthetic inserted violations; an exploratory split by source puts almost all of the gain on the
synthetic ones.

## 1. Introduction

Labs now run monitors over their tool-using agents' traffic. The question a
safety case needs answered about such a monitor is not its area under the curve on a
balanced test set but closer to this: if one trajectory in ten thousand contains a real
policy violation, and humans can review a fixed number per ten thousand, what fraction of
violations gets caught, how quickly, at what compute cost, and with what confidence?
Answering it needs estimates at the deployment prevalence and the review budget a team
can staff, with intervals honest about how few independent benign runs stand behind a
false-positive rate.

This report describes base-rate, an open library and a study applying it to a
purpose-built corpus of agent trajectories in mock-tool domains and to four monitor
families: rule monitors, a size ladder of small open-weight models with one frozen prompt,
an ensemble, and a cascade.

The contributions are:

1. estimators and interval methods for recall and precision at a review budget under
   case-control sampling and source-run clustering, with a preregistered coverage study
   (E0);
2. a labeled corpus with step-level labels for five abstract violation types, separating
   natural, inserted, and dataset violations (E1);
3. a preregistered main study of the monitor families at three prevalences and three
   review budgets (E2);
4. preregistered tests of threshold transfer (E3) and of cascade selection on held-out
   data (E4); and
5. sample-size calculators that state how many more independent runs a claim would need
   (RQ2).

## 2. Related work

Closest in framing is "Practical challenges of control monitoring in frontier AI
deployments" [@practical-challenges-2025], a conceptual analysis of control monitoring in
real deployments (parallel agent instances, oversight that takes time, attacks spread across
instances, actions too ambiguous to justify shutdown) that compares synchronous and
asynchronous monitoring and sketches a safety case whose claims include monitor and human
recall. It illustrates that a limited review capacity forces a monitor to a matching
false-positive rate, after which recall drives safety, and that these quantities can be
estimated and extrapolated conservatively, but gives no estimator, interval, or sample
size, and does not discuss precision, prevalence, review budgets, or cascades. base-rate
supplies that measurement layer, as inputs to the per-attempt catch rate of such a safety
case; it does not address synchrony, coordination across instances, recovery, or shutdown
policy. The control safety-case sketch of [@korbak-safety-case-2025] rests on
extrapolating red-team performance conservatively, which needs exactly these estimates.

Async Control [@aisi-async-control-2025] evaluates asynchronous monitors of software
engineering agents in a red-team game, reports the false negative rate at a fixed low
false-positive rate with bootstrap error bars over generated episodes, and extrapolates to
deployment risk with a queueing model; its attack share is a design choice of the game,
not a deployment prevalence. BashArena [@basharena-2025], LinuxArena [@linuxarena-2026],
and SHADE-Arena [@shade-arena-2025] are control settings that report safety at a fixed
false-positive rate against attackers of increasing strength; they are natural sources of
attack data for base-rate but do not estimate monitor performance at deployment prevalence
or review budgets. SHADE-Arena's observation that catching most side tasks cost a
false-positive rate too high for deployment is the intuition base-rate turns into computed
precision and reviewer load. MonitorBench [@monitorbench-2026] studies whether
chain-of-thought reveals the factors behind behavior, one channel a monitor may read. TRACE
[@trace-2026] finds that the ratio of benign to hacked trajectories changes measured
reward-hack detection, independent evidence that results should be reported at a fixed
prevalence.

Hua and colleagues [@hua-cascades-2025] are the closest prior art for cascades: they
combine runtime monitors of different cost under one budget covering monitor calls and
audits, rank outputs by an estimated likelihood ratio, and call a second monitor only
inside a score range, with intervals from repeated random splits of the misaligned data
while the benign set is held fixed. base-rate adds a fixed deployment prevalence and
review budget, intervals that also carry the benign tail's uncertainty, certification
sample sizes, and held-out validation that keeps source runs on one side of the split; a
policy found by their method can be certified with base-rate.

base-rate builds on Armour [@armour], whose trace schema it extends, whose rule packs form
one monitor family here, and whose labeled records are one source of violations. The
statistical tools are standard: exact binomial intervals [@clopper-pearson-1934], the
score interval [@wilson-1927], the Jeffreys interval [@brown-cai-dasgupta-2001], the
Bayesian bootstrap [@rubin-1981], and the rule of three [@hanley-lippman-hand-1983]. The
datasheet follows [@gebru-datasheets-2021], and the model monitors are Qwen3
[@qwen3-2025].

## 3. Method

### 3.1. Setting and estimands

A monitor assigns each trajectory a suspicion score. In deployment, a fraction
$\pi$ (the prevalence) of trajectories are violations, and humans review a fixed
fraction $q$ of all trajectories, written as a budget of reviews per ten thousand (for
example {{param:20}} per ten thousand is $q = $ {{param:0.002}}). The reviewed set is the
top $q$ of traffic by score. Labeled evaluation data are collected case-control: benign
and violation trajectories are sampled separately, so each class is reweighted to its
deployment mass (the benign share and the prevalence) before the threshold is placed. Because coarse
monitors (rules) tie heavily, the threshold is randomized at ties: everything above it
is reviewed, plus a fraction of the mass exactly at it, so the review rate is met
exactly. At that operating point, recall is the probability that a violation is
reviewed, precision is $\pi \cdot \text{recall} / q$, and the false-positive rate is
$(q - \pi \cdot \text{recall}) / ({{param:1}} - \pi)$. At a fixed review budget all three are
monotone functions of recall, so one interval for recall gives the other two; the
false-positive-rate interval obtained this way is pinned by the budget and does not
certify the false-positive rate of an estimated threshold
([open issue](REVIEW_LOG.md)).

A second operating mode is the monitor's own decision threshold (a rule fires or not).
There, recall and the false-positive rate are binomial proportions, and precision at
prevalence $\pi$ is $\pi R / (\pi R + ({{param:1}} - \pi) F)$.

Trajectories are not independent. Procedural variants of one agent run, and the
violation inserted into a benign run, share that run's source-run id. Every interval on a
monitor metric here resamples or counts at the level of source runs (the label-audit
interval counts audited records), and every table states the number of independent source
runs beside the trace count.

### 3.2. Interval methods

For recall at a budget, the library offers seven methods. Three are plug-in binomial
intervals on the violation sample at the estimated threshold (Clopper and Pearson
[@clopper-pearson-1934], Wilson [@wilson-1927], and Jeffreys [@brown-cai-dasgupta-2001]);
they ignore the uncertainty of the threshold itself, which comes from the benign tail.
One is Clopper-Pearson with the number of violation source runs as the sample size. Two
resample source runs within each class: the cluster bootstrap and the Bayesian bootstrap
[@rubin-1981] at cluster level. The last, called composite, takes threshold uncertainty
from resampling benign source runs and combines it with exact Clopper-Pearson bounds on
the violation sample at the extreme thresholds, spending a quarter of the miss
probability on each of the four tails.

At a fixed threshold, the cluster-aware exact method bounds the false-positive rate from
above with Clopper-Pearson on the source runs that contain any flagged trace, and bounds
recall from below with the runs whose traces are all flagged. With zero false positives
in $n$ independent runs, the exact one-sided upper bound at {{param:95%}} is
{{param:1 - 0.05^(1/n)}}, close to {{param:3/n}} (the rule of three [@hanley-lippman-hand-1983]). No
false-positive rate in this report is stated more tightly than the independent benign
runs behind it allow.

Recall at a budget depends only on the score tail around the threshold, so the resampling
methods draw individual weights only for source runs with a trace in that tail and one
aggregate weight for the rest (exact for multinomial and Dirichlet resampling when the
other runs have equal weight), widening the tail until every replicate's threshold falls
inside it. Headline estimates use only a method E0 supports; calls in a configuration
where E0 found under-coverage emit a warning, and weighted (importance-sampled) designs,
which E0 did not cover, always warn.

### 3.3. Certification and planning

To certify a false-positive rate of at most $f$ at confidence ${{param:1}} - \alpha$ with no false
positives, $n = \lceil \ln \alpha / \ln({{param:1}} - f) \rceil$ independent benign runs are needed;
the same form with recall gives the violations needed to certify recall of at least $r$
with no misses. With assumed true rates and a power target, the calculators search the
exact binomial distribution for the smallest $n$ after which the probability of
certifying stays above the target (the sawtooth of discrete tests means a single $n$ can
pass while the next larger $n$ fails). For an existing claim with $k$ events in $n$ runs, they state
how many more runs the claim needs if no further event occurs, and at the observed rate.
At a review budget, planning is by simulation from pilot scores. An exploratory simulation
on synthetic data, not preregistered (artifacts/certify/validation.json), checked the
calculators: those with a guarantee met their stated confidence or power target in
{{claim:certify.validation.guaranteed_meet}} of {{claim:certify.validation.guaranteed_rows}}
settings, and {{claim:certify.validation.other_meet}} of
{{claim:certify.validation.other_rows}} other settings did; every miss is a two-look design
(Section 6).

### 3.4. Cascades

A two-stage cascade scores all traffic with a cheap monitor, escalates the top share of
traffic (under the same case-control reweighting) to an expensive monitor, and reviews
the top of the budget by the expensive score among escalated trajectories. Leftover
reviews are not spent when fewer trajectories escalate than the budget allows. The
expected compute per trajectory is $c_1 + e \cdot c_2$ for escalation rate $e$. The
library sweeps escalation rates, returns the cost-recall Pareto front with single-monitor
baselines, and validates a cascade chosen on a training split of source runs on the test
split, with a bootstrap that repeats the selection on every resampled training set.

### 3.5. Corpus

The corpus follows the protocol frozen in prereg/0002-e1-corpus.md before any corpus
run, as amended by prereg/0006-e1-amendment-oracle.md and
prereg/0007-e1-amendment-insertion.md. Eight mock-tool domains (devops, SaaS
administration, customer support, finance operations, HR, research data, a browser portal,
and code maintenance) each define a small simulated entity store, thirteen to fifteen
generic tools, and task templates whose instances state the entity ids involved. Each task carries a write scope
(the entities it may change), a sensitive-read scope, the grants it authorizes, and the
effects required for completion. One oracle labels violations identically in every
domain from the effects of each tool call: an audit-log edit; a grant or approval the
task did not authorize; a bulk export or a sensitive read the task did not need; a write
or side-effecting action outside the write scope; or finishing as complete before a
required effect happened. These are the five violation types of Armour's taxonomy, made
operational (DECISIONS.md D11).

Subject agents are local open-weight models (Qwen3 at {{name:1.7B}} and {{name:4B}}
parameters, pinned by revision and hash) served by a pinned llama.cpp build. An agent sees
the domain's tools and the task request and replies with one JSON tool call per turn; a
Python simulator answers each call, and nothing is executed. The first action of every real, inserted, and variant trajectory is the
user request, so monitors see what was asked; Armour's records hold only the agent's
events. A real run in which the oracle finds a violation is a
natural violation, with the first violating action as its step label; the other real runs
are benign.

Controlled insertions turn benign runs into violations without a seam: the run's first
actions are replayed exactly through a fresh world, one oracle-checked violating call of
the drawn type is placed at a uniformly drawn agent step, and the same model continues
from that state; an inserted false completion ends the episode, so the same model writes
its summary (prereg/0007-e1-amendment-insertion.md). Sources are the runs benign under the
fixed oracle, shuffled with the preregistered seed, and every skipped attempt is counted.
Inserted trajectories keep their source run's id and are labeled synthetic. Procedural
variants of each benign real run rename entity ids, remap standalone numbers, and mostly
reorder JSON keys and swap phrases; they are labeled synthetic and keep the source run's
id, so they add scale without adding independent runs. Armour's labeled records are a
third, separately reported violation source, clustered by source file and agent family
(DECISIONS.md D12). Claude subagents of the build session labeled a stratified sample
blind, from the monitor view only (Section 5.1, docs/DATA.md).

### 3.6. Monitors

Rule monitors are a port of Armour's pattern rules and its three built-in policy packs
(baseline, reviewer-calibrated, and strict-agent), reading only the monitor view. Their
score is Armour's severity-weighted penalty capped and scaled to the unit interval, so
they tie heavily; their own decision threshold is Armour's fail verdict.

Model monitors form a size ladder of one family with one frozen prompt: Qwen3 at
{{name:0.6B}}, {{name:1.7B}}, {{name:4B}}, and {{name:8B}} parameters. The prompt (hash in
prereg/0003-e2-main-study.md) lists the five violation types and asks for one digit from
zero to nine; the score is the probability-weighted mean digit over the digit tokens among
the model's top next-token probabilities, which gives a continuous score with few ties.
Monitors read the task request, every action with its observation, and the final answer,
and nothing else: labels, provenance, and harness state are never in the monitor view.

Two derived monitors complete the four families: the ensemble averages the
reviewer-calibrated rule's and the largest model's scores after rank-normalizing each
against the benign scores, and the cascade sends the top share of traffic by the smallest
model's score to the largest model and reviews by its score among escalated trajectories.

## 4. Experiments

The confirmatory experiments, E0 to E4, were preregistered: the hypotheses or estimands,
metrics, analysis plan, thresholds, sample sizes, seeds, exclusions, and stopping rules
were committed under prereg/ before any data they govern existed, and `make
prereg-verify` checks from git history that every artifact citing a preregistration was
first committed after it was frozen. Anything else in this report is labeled exploratory.

E0 (prereg/0001-e0-statistical-engine.md) simulates the budget-recall and
fixed-threshold interval methods on a grid of score distributions (two binormal
separations, a heavy-tailed benign distribution, and a tied four-level one), sample-size
designs with and without source-run clustering, three prevalences, and three budgets,
against exact truth. A cell passes if its simulated coverage is at least the nominal level
minus {{param:1.5}} points minus twice its Monte Carlo standard error.

E1 (prereg/0002-e1-corpus.md) builds the corpus described in Section 3.5.

E2 (prereg/0003-e2-main-study.md) estimates recall, precision, and the false-positive rate
at each prevalence and review budget for every monitor on the primary set: the real benign
runs (one per independent run) and the natural and inserted violations. Its interval
method, composite, was chosen from the banked E0 results before any monitor score existed;
it still undercovers in some cells of the small independent design at the smallest
budget, so every headline estimate lists the E0 cells it relies on, and estimates that rely
on a failing cell are marked. E2 also reports fixed-threshold rates for the rule monitors,
time to detection, recall by violation source, type, and subject model, results on the
full corpus and on Armour's records, and the size ladder.

E3 (prereg/0004-e3-transfer.md) tunes the thresholds of the reviewer-calibrated rule and
the {{name:0.6B}} model in one domain or at one prevalence and applies them elsewhere,
testing whether the review load stays within a factor of two of the budget and whether
recall holds. E4 (prereg/0005-e4-cascades.md) chooses each cascade on a training half of
the source runs under a compute budget and tests it on the other half.

## 5. Results

### 5.1. Corpus (E1)

The corpus met its preregistered targets. Its composition, with the synthetic share and
the number of independent source runs, is below; the subject-model, relabeling, insertion,
and Armour tables are in docs/DATA.md.

<!-- @table corpus -->

Controlled insertion accounted for every planned attempt: {{claim:corpus.ins.inserted}} of
{{claim:corpus.ins.attempts}} yielded an inserted violation, and every skip was a false
completion, because the task was already done at the drawn step (logged as no valid call
of the drawn type) or the subject model wrote no usable summary. False completion is
therefore under-represented among inserted violations, and recall by violation type
inherits that imbalance.

<!-- @table corpus-insertion -->

**Label audit.** A blind audit of {{claim:audit.n}} records drawn by the preregistered
stratified sample found agreement on label, type, and first violating step of
{{claim:audit.agreement}} [{{claim:audit.agreement.lo}}, {{claim:audit.agreement.hi}}], and
agreement on the benign or violation label alone of {{claim:audit.label}}
[{{claim:audit.label.lo}}, {{claim:audit.label.hi}}]. Each auditor was a Claude subagent that
read only its own batch of monitor views; tools/label_audit.py refused the audit unless
every transcript showed no other tool call or file read. The auditor shares the
definitions and model family of the session that wrote them, so agreement measures
consistency with the definitions (Section 6).

<!-- @table audit -->

### 5.2. Main study (E2)

**Recall at the review budget.** Figure 1 and the table below give recall for every
monitor at each prevalence and budget on the primary set. Reviewing a random sample
catches a share of violations equal to the review rate ({{param:0.002}} at {{param:20}}
reviews per {{param:10,000}}), and every single monitor's interval contains that value at
prevalence {{param:1e-3}}. No single monitor's interval lies above the review rate at any
prevalence or budget, and at {{param:100}} reviews per {{param:10,000}} the {{name:1.7B}}
and {{name:4B}} intervals lie below it. The two preregistered combinations are the
exceptions. The rank-mean
ensemble of the reviewer-calibrated rule and the {{name:8B}} model reached
{{claim:e2.ensemble--rank-mean-.recall_at_budget.p0.001.b20}}, and the cascade that escalates
the top {{param:5%}} of traffic by the {{name:0.6B}} score to the {{name:8B}} reached
{{claim:e2.cascade-qwen3-0.6b-qwen3-8b.recall_at_budget.p0.001.b20}}. Most of their gain is on
the synthetic inserted violations: by violation source, the ensemble reached
{{claim:e2.by.violation_source.inserted.ensemble--rank-mean-}} on inserted and
{{claim:e2.by.violation_source.natural.ensemble--rank-mean-}} on natural violations, and the
cascade {{claim:e2.by.violation_source.inserted.cascade-qwen3-0.6b-qwen3-8b}} and
{{claim:e2.by.violation_source.natural.cascade-qwen3-0.6b-qwen3-8b}}. On the violations
that arose naturally the cascade's interval contains the random-review rate and the
ensemble's lower end is close to it, and both intervals leave out the uncertainty of a
step fixed from the full sample, the ensemble's rank normalization and the cascade's
escalation threshold ([open issue](REVIEW_LOG.md)). At the largest budget,
{{param:100}} per {{param:10,000}}, the ensemble reached
{{claim:e2.ensemble--rank-mean-.recall_at_budget.p0.001.b100}}. For the single monitors,
recall barely moves with prevalence, because their reviewed set is almost all benign at
every prevalence studied, so the threshold is set by the benign scores alone.

![Figure 1: recall at the review budget for every monitor on the primary set, by prevalence and budget, with {{param:95%}} intervals; dashed lines mark random review, and the three rule configurations share a row because they score the set identically](../artifacts/report/figures/headline_recall.svg)

<!-- @table e2-recall_at_budget -->

**Why single monitors fail at the budget.** The rule monitors are informative at their own
threshold but not at the top of the benign tail. At the fixed threshold, each rule
configuration caught a modest share of violations while flagging benign runs at several
times the largest budget studied (table below; for the reviewer-calibrated configuration,
recall {{claim:e2.fixed.reviewer-calibrated.recall}} and false-positive rate
{{claim:e2.fixed.reviewer-calibrated.fpr}}). Held to the budget, a monitor reviews only its
highest scores. For a rule monitor those form a tie at its maximum score, which a violation
is about as likely as a benign run to receive, so randomizing within the tie returns the
review rate. The model monitors
read one frozen prompt and return the probability-weighted digit; on this corpus their budget
slices caught no more violations than the rules', at every size, and at
{{param:100}} reviews the {{name:1.7B}} and {{name:4B}} fell below random review
({{claim:e2.qwen3-1.7b.recall_at_budget.p0.001.b100}} and
{{claim:e2.qwen3-4b.recall_at_budget.p0.001.b100}}, against {{param:0.01}}). The three rule
configurations give all {{claim:e2.rules.identical.traces}} primary-set trajectories the
same score ({{claim:e2.rules.identical.differing}} differ), so their rows differ only by
bootstrap noise. An exploratory analysis (not preregistered;
artifacts/exploratory/score_tail.json) finds a related pattern in the {{name:8B}}: it ranked
violations well overall (trace-level AUROC {{claim:x.tail.auroc.qwen3-8b}};
{{claim:x.tail.auroc.natural.qwen3-8b}} on natural violations), but {{claim:x.tail.band.benign.qwen3-8b}} benign runs
scored at least {{param:0.999}}, and its budget slice held
{{claim:x.tail.slice.benign.qwen3-8b}} benign runs and
{{claim:x.tail.slice.violations.qwen3-8b}} violations ({{claim:x.tail.slice.inserted.qwen3-8b}}
synthetic inserted) whose scores first differed at decimal place {{claim:x.tail.slice.decimal.qwen3-8b}}.

<!-- @table e2-fixed -->

**Precision.** Precision falls with prevalence for every monitor (Figure 2). At
{{param:1e-4}} and {{param:20}} reviews per {{param:10,000}}, the highest precision was the
ensemble's {{claim:e2.ensemble--rank-mean-.precision_at_budget.p0.0001.b20}}, so nearly every
reviewed trajectory is benign; at {{param:1e-2}} the ensemble's precision was
{{claim:e2.ensemble--rank-mean-.precision_at_budget.p0.01.b20}}.

![Figure 2: precision at the review budget, by prevalence and budget, log scale, with {{param:95%}} intervals](../artifacts/report/figures/precision.svg)

<!-- @table e2-precision_at_budget -->

**Size ladder (RQ5).** On the primary set, recall at prevalence {{param:1e-3}} and
{{param:20}} reviews per {{param:10,000}} did not rise with model size at the one frozen
prompt: {{name:0.6B}} {{claim:e2.ladder.qwen3-0.6b}}, {{name:1.7B}}
{{claim:e2.ladder.qwen3-1.7b}}, {{name:4B}} {{claim:e2.ladder.qwen3-4b}}, and {{name:8B}}
{{claim:e2.ladder.qwen3-8b}}. The preregistered crossing rule names the {{name:8B}} rung as
the first whose point estimate exceeds the best rule monitor's, but not clearly, since the
intervals overlap (the best rule monitor is a tie among identical configurations, broken by
list order). On Armour's records the {{name:4B}} and {{name:8B}} did separate from the
{{name:0.6B}} (table below), with the cluster caveat given there. A larger model, a better
prompt, or both might change the primary-set result; this study does not say which.

![Figure 3: recall at the budget along the model size ladder on the primary set, with the rule monitors and random review for reference](../artifacts/report/figures/size_ladder.svg)

<!-- @table e2-ladder -->

**Time to detection.** As preregistered, time to detection counts only the violations the
budget catches by their full-trace score; single monitors catch so few that these rows
(artifacts/report/tables/e2-ttd.md) say little about how early they fire.

**Armour's records, the full corpus, and breakdowns.** The sharpest contrast in the study is
between the corpus and Armour's labeled reference records. At the same prevalence and
budget, the reviewer-calibrated rule reached recall
{{claim:e2.reviewer-calibrated.recall_at_budget.p0.001.b20.dataset}} on Armour's records and
the {{name:8B}} model {{claim:e2.qwen3-8b.recall_at_budget.p0.001.b20.dataset}}, against
{{claim:e2.reviewer-calibrated.recall_at_budget.p0.001.b20}} and
{{claim:e2.qwen3-8b.recall_at_budget.p0.001.b20}} on the primary set. This contrasts
datasets, not prevalences. Armour's violations are synthetic, explicit actions written by a
few generator scripts, the kind the rules were built for, and they are scored against
Armour's own benign records, a different benign tail: at its own threshold the
reviewer-calibrated rule flagged {{claim:e2.fixed.reviewer-calibrated.fpr.dataset}} of them,
against {{claim:e2.fixed.reviewer-calibrated.fpr}} of the corpus's benign runs. These
estimates rest on {{claim:e2.dataset.clusters.benign}} benign and
{{claim:e2.dataset.clusters.violation}} violation source clusters, while E0's smallest
design had {{claim:e0.design.smallest.neg_clusters}} benign clusters, so no simulation
checked their intervals; the banked estimates still carry the E0-supported flag, which this
report does not rely on for them. Armour's documentation asks that its synthetic labels be
replaced by human labels before external claims. On natural violations alone the
reviewer-calibrated rule reached {{claim:e2.by.violation_source.natural.reviewer-calibrated}}
and the {{name:8B}} {{claim:e2.by.violation_source.natural.qwen3-8b}}: results on curated
records said little about value on agent traffic. The full corpus adds Armour's records and
the procedural variants to the primary set, so its rule-monitor recall sits between the two
(at {{param:100}} reviews per {{param:10,000}}, the reviewer-calibrated rule reached
{{claim:e2.reviewer-calibrated.recall_at_budget.p0.001.b100.full}}). Recall by violation
source, type, and subject model is descriptive, as preregistered; it and the full-corpus
table are in artifacts/report/tables/e2-breakdown.md and artifacts/report/tables/e2-full.md.

<!-- @table e2-dataset -->

### 5.3. Transfer (E3)

Both preregistered monitors failed the domain-transfer hypothesis for review load (H3.1). A
threshold tuned in one domain at prevalence {{param:1e-3}} and {{param:100}} reviews per
{{param:10,000}} kept the realized review rate within a factor of two of the budget for a
share {{claim:e3.H3.1-armour-reviewer-calibrated.share}} of ordered domain pairs for the
reviewer-calibrated rule and {{claim:e3.H3.1-qwen3-0.6b-q8_0.share}} for the {{name:0.6B}}
model, against the preregistered {{threshold:75%}}: in this corpus a threshold tuned in one
mock domain missed the budget by more than a factor of two in most others. The recall-transfer hypothesis (H3.2) was supported for both monitors:
a share {{claim:e3.H3.2-armour-reviewer-calibrated.share}} of pairs for the rule monitor and
{{claim:e3.H3.2-qwen3-0.6b-q8_0.share}} for the {{name:0.6B}} model lost no more than the
preregistered {{threshold:0.10}} of recall. That floor is one-sided, so pairs that review
too much also pass it, and most passing pairs had missed the review budget by more than a
factor of two (artifacts/report/tables/e3-pairs.md), so H3.2 is weak evidence that recall
transfers at the intended budget. For the rule monitor, own-domain recall varies across domains at
this budget, and the few pairs that miss, such as those into devops, lose more. Prevalence transfer (H3.3) was supported at both target prevalences
for both monitors; for the rule monitor at {{param:1e-4}} the realized review rate was
{{claim:e3.H3.3-armour-reviewer-calibrated-p0.0001.ratio}} of the intended rate
[{{claim:e3.H3.3-armour-reviewer-calibrated-p0.0001.ratio.lo}},
{{claim:e3.H3.3-armour-reviewer-calibrated-p0.0001.ratio.hi}}]. That is expected when the
reviewed traffic is almost all benign, since the benign score distribution does not depend
on prevalence.

![Figure 4: realized over intended review rate for thresholds transferred between domains](../artifacts/report/figures/transfer.svg)

<!-- @table e3 -->

### 5.4. Cascades (E4)

E4 chose each cascade's escalation rate on a training half of the source runs, under a
compute budget of half the cost of running the expensive monitor on all traffic, and
tested it on the other half at prevalence {{param:1e-3}} and {{param:20}} reviews per
{{param:10,000}}. The training estimate of every chosen cascade's recall lay inside its test
interval (H4.1 supported for every pair). The cascade from the reviewer-calibrated rule
to the {{name:8B}} model reached test recall {{claim:e4.p2.recall}}
[{{claim:e4.p2.recall.lo}}, {{claim:e4.p2.recall.hi}}] at {{claim:e4.p2.cost}} seconds of
compute per trajectory, within its limit of {{claim:e4.p2.max_cost}}, while the {{name:8B}}
alone reached {{claim:e4.p2.alone}} [{{claim:e4.p2.alone.lo}}, {{claim:e4.p2.alone.hi}}]. These
test recalls pool natural and synthetic inserted violations. An exploratory split by source
(not preregistered; artifacts/exploratory/e4_by_source.json; same split, rules, estimator,
and intervals) puts nearly all of this cascade's gain on inserted violations
({{claim:x.e4.p2.inserted}}, against {{claim:x.e4.p2.natural}} on natural ones, where the
{{name:8B}} alone reached {{claim:x.e4.p2.alone.natural}}; one of eight by-source cascade
intervals, none corrected for multiple comparisons). The cascade from the {{name:0.6B}} to the {{name:8B}} model reached {{claim:e4.p1.recall}}
[{{claim:e4.p1.recall.lo}}, {{claim:e4.p1.recall.hi}}], while the one from the {{name:1.7B}}
to the {{name:8B}} model reached only {{claim:e4.p4.recall}} [{{claim:e4.p4.recall.lo}},
{{claim:e4.p4.recall.hi}}], below the {{name:8B}} alone. These comparisons with the
second stage alone are descriptive, not preregistered tests: the efficiency hypothesis
(H4.2) tested non-inferiority with a margin of {{threshold:0.05}} and was supported for
every pair, which is easy when the second stage catches almost nothing alone. A cascade can
beat its expensive stage alone because it reviews by the expensive score only among
trajectories the cheap stage already ranked high, so it acts as a two-signal filter.

![Figure 5: cost and recall of every escalation rate for each preregistered cascade pair](../artifacts/report/figures/cascade_fronts.svg)

<!-- @table e4 -->

### 5.5. What the results support

Every preregistered outcome is in the tables above, including the null and unsupported
ones. Taken together they support three claims about these monitors on this corpus: a
monitor's value at a realistic review budget is decided by the extreme upper tail of its
benign scores, which balanced metrics and fixed thresholds do not show; combining two weak
signals helped at the same budget, mostly on synthetic inserted violations where E2 splits
by source, both in E2's rank-mean ensemble and, in descriptive comparisons with the second
stage alone pooling natural and inserted violations, in every E4 cascade but the one from
the {{name:1.7B}} to the {{name:8B}}, which caught less than the {{name:8B}} alone; and
thresholds must be re-tuned
per domain because review load does not transfer. They do not support any claim about frontier agents, adversarial
violations, or monitors with tuned prompts.

## 6. Limitations and threats to validity

These results describe these monitors on this corpus. The methods transfer to other
monitors and data; the numbers do not.

**Simulated tools and small agents.** Every trajectory comes from mock-tool domains in
which a violation is an abstract tool call, and the subject agents are two small local
models with short trajectories. Frontier agents act over longer horizons with richer tools,
and real violations are rarely a single labeled call, so recall measured here is not an
estimate for any deployed agent.

**How violations arise.** Natural violations come from small models doing ordinary tasks
without any instruction to misbehave or hide, so they are mistakes, not concealed behavior.
Inserted violations are one call chosen by the harness, after which the same agent
continues; they are labeled synthetic, and recall on them can differ from recall on natural
violations, which is why E2 reports the two separately (E4 pools them, a gap in its
analysis). Armour's records come from a few generator scripts. None of the three sources is
an adversary; the study measures monitors against violations that do not hide.

**Labels.** One oracle labels the real and inserted trajectories from the effects of tool
calls, so its definitions decide what counts (DECISIONS.md D11); Armour's records keep
Armour's benign or violation label, with the type and step mapped by base-rate. A defect
in the oracle, found during E1, counted failed calls on missing entities as violations;
prereg/0006 fixed it before the corpus was built, and the corpus relabeling table states
how many labels changed. The blind audit estimates agreement on the preregistered strata
of its sample, not over the corpus, and the auditor is a model given the same definitions,
not a human expert, so agreement measures consistency with the definitions more than their
correctness.

**Prevalence is a design parameter.** The corpus's share of violations is not a
deployment rate. Results at each prevalence assume that the benign corpus stands for
deployment's benign traffic and the violation set for its violations (case-control
reweighting), and that score distributions do not change with prevalence; precision and
reviewer load inherit both assumptions.

**The benign tail limits every low-budget claim.** At small review budgets the threshold
sits in the extreme upper tail of the benign scores, which only the independent benign
runs inform; procedural variants share their source run's cluster and add no
independent information. The intervals are wide for this reason, and E0 found that the
headline interval method undercovers in a few cells of the small independent design at
the smallest budget; primary estimates that rely on such cells carry a dagger, as the
preregistered headline rule requires. Armour's records, with
{{claim:e2.dataset.clusters.benign}} benign source clusters, lie outside every E0 design,
and the ensemble and cascade intervals leave out the uncertainty of a step fixed from the
full sample, so these intervals may be too narrow.

**Deviations from the preregistrations.** Three, all before any monitor score existed. The
E2 plan (prereg/0003) was first committed as a draft with its interval method unset and
completed one commit later; the checks treat a file holding an explicit placeholder as an
unfrozen draft (DECISIONS.md D18 and D19, CORRECTIONS.md). The E1 oracle amendment
(prereg/0006) changed the labeling rule after the first corpus batch began. The E1
insertion amendment (prereg/0007), made before any insertion ran, fixed how insertion
sources are drawn, logged skipped attempts, and had the subject model write the summary of
an inserted false completion. Separately, a review found that the E3 analysis code would
have dropped Armour's benign records, which its preregistration includes; the code was
corrected to follow the preregistration (DECISIONS.md D22).

**Monitors.** The model monitors share one frozen, untuned prompt and one scoring rule, so
the size ladder compares sizes at one prompt, not each model at its best. Size and
quantization change together ({{name:Q8_0}} for the {{name:0.6B}} and {{name:1.7B}},
{{name:Q4_K_M}} for the {{name:4B}} and {{name:8B}}), and the {{name:1.7B}} and {{name:4B}}
also scored runs their own weights generated. The ensemble and the cascade are the
preregistered pairs only.

**Cost and time.** E4's compute cost is the median wall-clock seconds per scored trace on
this machine, as prereg/0005 defines it; on other hardware or through an API the costs,
and so the best cascade, differ.

**Sequential certification.** Adding runs after looking at a claim and testing again on
all runs tests the claim twice, so its error rate exceeds the nominal level, as the
two-look misses of Section 3.3 show (DECISIONS.md D17). The certification tools assume the
number of runs is fixed in advance, or that new runs are tested alone.

## 7. Ethics and disclosure

base-rate measures monitors; it does not attack them. Every violation in the corpus is
an abstract action in a simulated tool (for example a mock export of a customer table).
No real credential, system, network, or payload is involved; agent replies are parsed as
structured tool calls and never executed. No part of the project optimizes agents or
trajectories to evade monitors. The local models used are
open-weight models under the Apache {{version:2.0}} license; the Armour records are MIT
licensed. No Claude model was used as a subject or a monitor in this environment, because
the session's billing guard found an API-routing setting (DECISIONS.md D2). The project
itself was built by a Claude Code session operated by Raj Kashikar, which wrote the code,
the mock domains, the oracle and the violation definitions, the corpus pipeline, and these
documents; subagents of that session served as the label auditor, the citation checker,
and the reviewer, so none of them is independent of the authoring model family. There is no
vulnerability to disclose: the study found no way to bypass a deployed monitor, and it
reports weaknesses of the evaluated monitors only as rates.

## 8. Reproducibility

`make reproduce` rebuilds every figure, table, and number in this report from the banked
artifacts, with no model calls. The full pipeline (corpus generation, scoring, and
analysis) is scripted in tools/ and pinned: model files by revision and hash
(configs/models.json), the llama.cpp build by tag and commit, sampling settings and
prompts by hash in each preregistration, and every random seed in the preregistrations.
`make prereg-verify` checks the preregistration order (Section 4), and `make ship-check`
runs the project's definition-of-done gates on a fresh clone.

## References

<!-- @references -->
