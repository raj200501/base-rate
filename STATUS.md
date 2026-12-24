goal_turn: 18
STATE: ACTIVE

# Status

Updated 2026-12-24 (after the brief 10.6 final sequence). History: docs/LOG.md.

## Gates

On 2026-12-24 (UTC) the full `make ship-check` passed 14/14 on 1828761, with REVIEW: SHIP
for 671525d (1828761 adds only that review). This commit changes only STATUS.md and
docs/LOG.md, which G12 allows. The earlier 14/14 of 19dbd5a (2026-11-11) and how it was
qualified are in docs/LOG.md and CORRECTIONS.md.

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
| G12 Independent review | passes: REVIEW: SHIP for 671525d (2026-12-24), no blocking issues, every non-blocking id already in docs/REVIEW_LOG.md | |
| G13 Documentation | passes | |
| G14 Hygiene | passes; review-run overruns waived by Raj: 2026-11-11 (D25, D26) and 2026-11-12 (D31) | |

## Now

The Definition of Done was reached on 2026-12-24 (UTC), at the end of the brief 10.6 final
sequence. The day's one review, of 671525d, ended REVIEW: SHIP with no blocking issue and no
new non-blocking id. The full `make ship-check` then passed 14/14 on 1828761, and v1.0 was
tagged locally at 1828761 (never pushed). Main fast-forwarded to 1828761 at
2026-12-24T00:58:24Z, after make setup, make ci, make claimcheck, and make freshness passed
on a fresh clone, and GitHub CI passed on it for Python 3.11 and 3.12. This record commit
follows, as brief 10.6 asks, and main moves to it by D30. The heartbeat loop is stopped: on
2026-12-23 Raj asked the session to wrap up once the work in motion was finished. The work
of 2026-12-23 that led here (Raj's finishing loop, D40 to D47: the audits, the front-page
rewrite, the BLOCK review of 69dad62 and its fixes, and the checks after them) is in
docs/LOG.md, CORRECTIONS.md, and docs/REVIEW_LOG.md.

## Next three actions

1. Raj: publish the GitHub release from main (the first item under Needs Raj) and edit the
   repository description (Needs Raj 3). The session never pushes tags.
2. The open non-blocking issues in docs/REVIEW_LOG.md, in a change that gets its own review.
3. The Stretch Ladder (brief section 7), in a later session.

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
69dad62), and one on 2026-12-24 (the SHIP review of 671525d). Claude has run only as subagents of this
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

**First, the release (your step).** Create the v1.0 release on GitHub from main. The session
never pushes tags or publishes; its local v1.0 marks 1828761, the commit the final sequence
tagged, and main is one record commit ahead of it (STATUS.md and docs/LOG.md only). After
the release you can delete the session branch if you like.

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
