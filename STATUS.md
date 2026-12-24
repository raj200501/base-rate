goal_turn: 17
STATE: ACTIVE

# Status

Updated 2026-12-24 (the brief 10.6 final sequence, after Raj's finishing loop, D40 to D47).
History: docs/LOG.md.

## Gates

The 14/14 of 19dbd5a (2026-11-11) and how it was qualified are in docs/LOG.md and
CORRECTIONS.md. Since then the README changed, so G12 needs a review of the current code.

| Gate | State | What is left |
|---|---|---|
| G1 Build and tests | passes (make test) | |
| G2 Static quality | passes (make lint, make typecheck) | |
| G3 CI parity | passes (make ci) | CI runs only on main and PRs into main (D14) |
| G4 Offline demo | passes (make demo) | |
| G5 Statistical engine | passes | |
| G6 Corpus | passes | |
| G7 Main study | passes (checked against prereg/0003) | |
| G8 Transfer and cascades | passes (hypotheses checked against prereg/0004, 0005) | |
| G9 Usable by others | passes | |
| G10 Claim integrity | passes (claimcheck, freshness, reproduce) | |
| G11 Preregistration integrity | passes | |
| G12 Independent review | fails: the latest review (of 69dad62, 2026-12-23) is BLOCK; its findings and those of the later checks (D45 to D47) are fixed or logged | the review of this commit, started 2026-12-24 (UTC) under the one-review-a-day cap |
| G13 Documentation | passes | |
| G14 Hygiene | passes; review-run overruns waived by Raj: 2026-11-11 (D25, D26) and 2026-11-12 (D31) | |

## Now

On 2026-12-23 Raj asked the session to keep improving the repository with as many agents
as needed, commit progress as him, and then finalize main for public viewing (D40). A
read-only audit by six agents found 49 issues (D40); four agents in separate worktrees
fixed the high-value ones (D41, D42): the library's E0 support check and false-positive-rate
output, the demo from an installed wheel, a public Python entry point and CLI help, a
shorter README with a random-review reference row and natural, inserted, and curated
columns, and exploratory analyses. The exploratory split puts almost all of the
rule-to-8B cascade's gain on synthetic violations, and the score-tail analysis shows, for
the 8B, where the budget's slice falls. Open audit findings are
logged as N60 to N67. A second pre-review QA found no blocking issue; its findings are fixed
or logged as N68 to N76 (D43), `make reproduce` now also re-runs the exploratory analyses
(PASS 6 checks), and the release version 1.0.0 is set before the review (D43). G12 needs a
review of this work. Raj then asked to finish on main
for first-time readers (D44): the README now leads with the curated-versus-agent contrast,
a hero figure of it, an exploratory AUROC figure, a reshaped headline table, a gate table, a
section on how the project was built, and a roadmap. The day's one review (of 69dad62)
blocked: the polish had restored three wordings withdrawn in CORRECTIONS.md and dropped a
negative E4 result (B8, B9). Both are fixed with a CORRECTIONS.md entry that says the D44
entry was wrong, the review's new non-blocking ids N77 and N78 are fixed and logged, and
main moved to 4ecba46 at a fast ship-check of 13/14 (D30, D39, D44). A read-only pre-review
QA (D45) then found a fifth restored withdrawn wording (the gate table's "every number a
registered claim") and smaller issues (N79 to N90), and a QA panel of eight agents (D46)
found more drift: a by-source E4 result D44 had dropped, a REPORT sentence that was wrong
for the 8B, and eval thresholds rounded so that the card named another rule (N91 to N112).
All are fixed or logged with CORRECTIONS.md entries, and CITATION.cff's release date is
2026-12-24 (D43). Main moved to b76324f at 13:49:36Z after make ci, claimcheck, and
freshness passed on a fresh clone, and GitHub CI passed on it (D46). A final read-only
check of b76324f (D47) found the restored by-source E4 sentence scoped too widely, D44's
restored key-results lead-in unrecorded, and smaller issues (N113 to N121); all are fixed
or logged in 3de481e, and main moved to 3de481e at 14:47:01Z by the same procedure. The
session's loop then stopped. On 2026-12-24 (UTC) the brief 10.6 final sequence started: the
fast ship-check was 13/14 (G12 only), `make review-start` logged the day's one review run,
and the reviewer subagent reviews this commit.

## Next three actions

1. The reviewer on this commit (its run logged by `make review-start` on 2026-12-24, UTC).
   On SHIP with no new non-blocking ids: commit only artifacts/review/, run the full make
   ship-check, and on PASS 14/14 tag v1.0 locally and fast-forward main (D30, D39, D43, D44). If the release slips
   past 2026-12-24, correct CITATION.cff's date-released before that day's review-start.
2. If the review raises new ids or blocks, log and fix them and review the next UTC day.
3. Work the open non-blocking issues (docs/REVIEW_LOG.md), then the Stretch Ladder.

## Environment

Linux x86_64, 4 CPUs, no GPU. The study ran with llama.cpp b11700 built locally and Qwen3
0.6B, 1.7B, 4B (Q4_K_M), and 8B (Q4_K_M) pinned and hash-checked; the current container no
longer holds the weights or the build (tools/fetch_model.py re-fetches the weights by hash),
which no gate needs. Claude backend unusable here (billing guard, D2). Sandbox: in-process mock tools only (D3).
ALLOW_PUSH=1 and CAP_SHARE=0.2 (D9). Commits authored as Raj (D13). CI only on main and
pull requests into main; make ci passes locally before every push (D14).

## Usage to date

cash_usd = 0 (`make budget`). artifacts/usage/ledger.jsonl records the local model calls
(logged per batch) and the capped Claude runs (D27): the twenty label-audit auditors as
single calls, and eight `make review` runs: two on 2026-11-11 (logged after the fact; the
second waived, D25, D26), two on 2026-11-12 (the second approved in advance and waived, D31;
its entry written by hand, fixed since), one on 2026-11-13 that Raj's wrap-up stopped before
it banked a review (D37), one on 2026-11-25, one on 2026-12-23 (a BLOCK review of
69dad62), and one on 2026-12-24 (the review of this commit). Claude has run only as subagents of this
session (no headless children). Development workflows are not logged per call (D28 point
3, for Raj to confirm): those through 2026-11-11 are listed in D28, the 2026-11-12
pre-review QA in D34, and its documentation fork in D35; on 2026-12-23 the finishing audit,
the four worktree agents, the second pre-review QA, and its two fix agents (D40, D41, D43),
then the front-page research and first-visitor audit workflow, the figures agent (D44), the
pre-review QA agent (D45), the QA panel of eight agents (D46), and the final check of six
agents (D47), which Raj's instructions of that day cover. `make review-start` audits the
ledger at the share in force (budget.toml records 0.2, D29) as it would stand with the new
run, and logs the run before the reviewer starts.

## Needs Raj

None of these blocks the Definition of Done. (Raj accepted the 2026-11-11 review-run
overrun on 2026-11-11: DECISIONS.md D26.)

1. **Turn on private vulnerability reporting (optional).** GitHub: Settings, Code security,
   Private vulnerability reporting. Until then SECURITY.md asks reporters to open a
   detail-free issue titled "security contact", and you reply there with a private channel.
2. **Third-party facts that are not banked (review N66).** Confirm and bank the llama.cpp
   license at the pinned commit, the download dates of the Qwen3 weights if you have them,
   and whether the terms of the provider behind 22 Armour fixture records (11 of them in the corpus)
   allow redistributing
   those outputs under Armour's MIT license.
3. **The GitHub repository description types a count by hand and has no synthetic label**
   (review N117). It calls the corpus 25,023 labeled agent trajectories: the count matches
   the manifest today but sits outside claimcheck, and most trajectories are synthetic. When
   you edit it, drop the count and label the data, for example "a labeled, mostly synthetic
   corpus of mock-tool agent trajectories".
4. **Confirm D26 and D31 on GitHub** (non-blocking, review N23): the two waivers rest on
   approvals recorded in the session's words, and git cannot tell Raj's commits from the
   session's (D13). A GitHub-side action of Raj's that cites D26 and D31 (a comment, a pull
   request review, or a merge made on GitHub), or a signed commit, would corroborate them.
5. **Decide whether CLAUDE.md names the trailer exception** (non-blocking, review N19):
   CLAUDE.md says commit messages never name the serving model; D30 point 2 records the
   Co-Authored-By trailer you asked for (D13) as the one exception. CLAUDE.md is your file.

6. **Confirm or overrule DECISIONS.md D28 point 3** (non-blocking): the session's development
   subagents (the 2026-11-04 review-and-skeptic workflows, the pre-review QA, fix forks) are
   treated as development work, not logged per call; counted as judging calls, 2026-11-04
   would exceed the single-call cap. The 2026-12-23 agents (D40 to D47) are classed the
   same way (review N25).

7. **Check one reference by hand.** The OpenAI post "How we monitor internal coding
   agents for misalignment"
   (https://openai.com/index/how-we-monitor-internal-coding-agents-misalignment) served
   a bot challenge to scripted access twice. Open it in a browser and confirm the
   title, date, and the brief's description; until then it is not cited.
8. **Claude arms (optional).** Claude subject runs and Claude-judge monitors need a
   machine where `claude` is logged in to the Max plan with none of
   `ANTHROPIC_API_KEY`, `ANTHROPIC_AUTH_TOKEN`, `ANTHROPIC_BASE_URL`, or
   `CLAUDE_CODE_USE_*` set. The study fields four families without them.
9. **Sandbox (optional).** A running Docker daemon or bubblewrap would allow
   third-party code; until then only this project's own tasks with in-process mock
   tools run.

## Blocked

Nothing.

## Backlog (suggestions for Raj, not ladder rungs)

- A machine-readable monitor report card (`baserate card --json`) that states the
  certification gap in words a safety case can quote (built: `baserate card --json`).
- A recorded-fixture adapter for real agent transcripts (Claude Code stream-json,
  Inspect logs), so a lab can score its own traffic with the same estimators.
