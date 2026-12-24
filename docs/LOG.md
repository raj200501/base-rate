# Log

Iteration history moved out of STATUS.md. Newest last.

## 2026-10-23 Bootstrap (heartbeat, first turn)

- Copied README.md verbatim to docs/BUILD_BRIEF.md and recorded its SHA-256.
- Wrote `make doctor`; recorded environment, backends, and fallbacks (STATUS.md, docs/PLAN.md).
- Wrote CLAUDE.md, .claude/loop.md, and the `reviewer` and `citation-checker` subagents.
- Scaffolded the package (`baserate.guard`, `baserate.budget`, `baserate.cli`), tests,
  Makefile with every required target, CI workflow, licensing and policy files, state files.
- Wrote tools/ship_check.py (G1 to G14), tools/secrets_scan.py, tools/review.py.
- Wrote docs/PLAN.md with milestones, risks, fallbacks, usage estimates, artifact contracts.

## 2026-10-23 to 2026-11-04 Goal turns 1 and 2

- Goal turn 1: Armour adapter and rule monitors, citations, estimate package with the
  exact tail shortcut, E0 preregistration frozen and run started, domain framework,
  runner, model client; paused by Raj on 2026-10-23 (all work committed and pushed).
- Goal turn 2 (resumed 2026-11-04): integrated the paused subagents' work (seven
  domains, integrity tools, certify, cascade), fixed four ship_check holes found by
  mutation tests, offline demo (make ci passes), runner provenance fix, variants,
  corpus builder, model monitor, scoring and analysis tools, report builder, label
  audit tool, E1 protocol frozen, E1 generation started, E0 resumed.

## 2026-11-04 Goal turn 3

- Raj delegated the prereg 0003 remedy: implemented the draft-stage freeze rule (D19)
  in tools/prereg.py and the G11 check with mutation tests; prereg-verify passes.
- Report builder: every table, numbers.json, docs/DATA.md as a third rendered
  document, prose claims, make report and make reproduce; corpus canary checked by G6.
- The VM was reclaimed at about 04:17 UTC and rebooted at 07:10; the pipeline was
  restarted at 07:12 and is kept alive by a two-hour waiter (D20).
- Adversarial review workflow over the session's integrity-critical changes started.
- Second and third adversarial review rounds (insertion code, G11 edge cases, analysis,
  report, documents, then the code the pipeline runs next): every upheld finding fixed
  with a test; insertion amended before it ran (prereg/0007; readings in D23); the 4B
  model server was killed for memory once and every server now caps its prompt cache
  (D24); the data artifacts now cite their preregistrations so prereg-verify orders them.

- The pipeline finished both insertion runs, built and banked the corpus, drew the audit
  sample, and scored the rule monitors and the Qwen3-0.6B monitor on the primary set
  (all committed). The 0.6B dataset step then stopped on a response cache race (two
  identical requests shared one temporary file); fixed with a test. Its first restart
  was stopped before the build step, which would have rewritten the banked manifest
  (new build time and commit, so a new hash that the score files would not match); the
  build now keeps a current corpus (`--keep-current`: same input hashes and options,
  intact shards), and the pipeline was restarted.
- The blind label audit now has each auditor read only its own batch file, and the
  evidence check allows nothing else.
- Model scoring now writes one usage entry per 15 minutes and one at the end of a run,
  instead of one per ten calls, so the tracked ledger is not changing every minute of a
  long run; local calls have no count cap, so cap checks are unchanged. The container
  restarted once (2026-11-04 22:21 UTC); the pipeline resumed from its banked runs.
- The 8B scoring step stopped once before it began: the server start waited a fixed 240
  polls, and a cold read of the 8B weights after the restart took longer. Servers now
  get a 30-minute deadline (a server that exits still fails at once); the pipeline was
  restarted.
- 2026-11-05 11:17 UTC: the pipeline finished. Every score file prereg/0003 lists is
  banked and committed, each citing prereg/0003 and the corpus manifest hash, and the
  set of files matches the preregistered plan (monitors, sets, and prefix scores).

## 2026-11-11 Final push

- E2, E3, and E4 ran from the banked scores; the E2 independent-run count per estimate
  now counts a source run once across both classes (estimates unchanged).
- The blind label audit ran as a Claude Code workflow: twenty auditors, each reading only
  its own batch file; the evidence check accepted it.
- make report rendered README.md, docs/REPORT.md, and docs/DATA.md from the artifacts;
  the E4 table header's digits are now tagged, and the real-prose test fixture mirrors the
  study's monitors and cascade pairs. Final sequence started.
- First `make review` (reviewer subagent, of e403a4e): BLOCK with five blocking issues
  (preregistered breakdowns missing for the ensemble and cascade; time to detection not
  as preregistered; a false premise in the E3 prose; G7 and G8 able to pass with results
  missing) and twenty non-blocking ones (docs/REVIEW_LOG.md). All five were fixed with
  tests, E2 was re-run, the documents were corrected (CORRECTIONS.md), and G10's status
  parsing was fixed after a full dry run showed uv's stderr warning failing it.
- Interpretation of brief 10.6 step 2: the brief restarts the final sequence "in a later
  turn" after a BLOCK. Raj gave one two-hour window for the final push, so the sequence
  was restarted in the same session after every blocking issue was fixed, with a second
  `make review` before the full ship-check. Nothing else in the sequence changed.

## 2026-11-11 Goal turn 5 (after the public release)

- Raj merged the release commit into main and made the repository public; the branch
  fast-forwarded to that merge commit.
- G14: Raj accepted the 2026-11-11 review-run overrun (D25). DECISIONS.md D26 records the
  dated waiver, budget_waivers.toml states it, and make budget and G14 honor exactly that
  waiver; tests show every other overrun still fails. Fast check 13/14 (G12 waits for the
  next day's review allowance). main updated to 543f7ef (RELEASE-READY).
- Daily caps now count UTC days whatever an entry's offset; D27 records which Claude runs
  the ledger records, from the brief's own cap comments.
- Lapse: commit 5b11611 was pushed with make ci failing on ruff format --check (D14 says
  make ci passes before every push); the next commit (0d38549) formatted the file with make
  ci passing. Commits are now made only when make ci passes in the same command.
- Scheduled: the G12 review at 2026-11-12 00:05 UTC, logged in the ledger when it starts;
  a heartbeat every two hours.
- Development QA (four agents) over every change since the last SHIP review, before the one
  allowed make review: README claims stated too broadly were corrected (CORRECTIONS.md); the
  waiver check now requires an exact approval record (any other field, approver, alias, or
  wording fails), Claude ledger entries must record their share, the cap share is recorded in
  budget.toml (D29), and make review-start enforces and logs the daily review cap (D28 notes
  the turn cap and the development workflows). Each fix has a test that failed first.

## 2026-11-12 Goal turn 6 (final sequence, review blocked)

- make review-start logged the day's one review run (00:06 UTC); the review of d6f9ce0
  returned BLOCK on B6 (G14 did not compare banked reviews with the ledger). Fixed with tests
  in 2633213; README and REPORT wording, D26 (Raj's instruction quoted), and D30 (main pushes,
  commit trailers) answer the cheap non-blocking items. Next review: 2026-11-13 00:05 UTC.
- Lapse: commit 05e65dd (the BLOCK review and its log entries) was pushed before make ci ran;
  make ci then passed on it. Every later push runs make ci in the same command first.

## 2026-11-12 Goal turn 7 (Raj's one-hour sprint)

- Raj asked for all fourteen gates within the hour and approved one extra review run that
  day (D31). The README gained a Highlights section; the waiver test pins D26 and D31.
- The run's ledger entry was written by hand at 01:31:00 UTC, because make review-start
  refused the run (it did not yet count an advance waiver; N26, fixed in turn 8).
- For the record moved from STATUS.md: at 19dbd5a (2026-11-11) the full ship-check printed
  PASS 14/14 with REVIEW: SHIP and the local tag v1.0; that pass is qualified because G14
  then passed on a ledger missing two review runs (D25, D26; CORRECTIONS.md).

## 2026-11-12, goal turn 8 (Raj's one-hour sprint, continued)

- The second review of the day (a1b287b; D31) returned BLOCK on B6 (second round) and B7,
  with new non-blocking N26 to N29 and re-raised N3 and N4. Banked in artifacts/review/.
- B6: reviews are matched to runs logged since the review before them, each day's banked
  reviews are held to the review cap, and G14 reads every committed review file; G12 requires
  latest.json to be the newest review (N27). Tests failed first (budget, review-start, G12 and
  G14 mutations).
- B7, N3, N4, N28: the Highlights, a key result, and REPORT section 5.2 give natural-only
  recall, scope the E0 claim, and state that E4 has no split by source (CORRECTIONS.md).
- N26: review-start audits the ledger with the new run included, so an advance waiver works;
  D31 discloses that its run's entry was written by hand. D32 records the design, D33 the
  end-of-sprint update of main.
- End of the sprint: make ci passed on a fresh clone of 7d1e31e, claimcheck and freshness
  passed, and main was fast-forwarded to 7d1e31e (D33). The fast ship-check was 13/14
  (G12: latest review BLOCK).

## 2026-11-12 Goal turn 9 (pre-review QA)

- D34: a read-only QA workflow of three agents probed the fixes before the next review. It
  reproduced three gate defects (ledger read only at HEAD, review versions missed by path
  quoting, side branches, and merges, renames hiding drift) and two mislabeled claims (E4
  without a synthetic label, the corpus without its synthetic share in the abstract).
- D35: G14 and G12 now read every commit's review files and ledger (`rev-list` and
  `ls-tree -z`), count every ledger entry ever committed, reject a banked review edited in
  place, and list renamed files under both names; a review's run must be logged at most six
  hours before it, replacing D32's per-day review count, which failed a legitimate
  after-midnight history. Tests failed first. A documentation fork fixed the claims
  (CORRECTIONS.md). All QA findings are logged as N30 to N58.

## 2026-11-12 Goal turns 10 and 11 (waiting for the next review allowance)

- `make reproduce` passed on a fresh clone of 8a0c390 (REPRODUCE: PASS 4 checks), and the
  documentation fork's qualitative statements were checked against the artifacts. Later
  heartbeats found nothing new and committed nothing.

## 2026-11-13 Goal turn 12 (wrap-up)

- `make review-start` logged the day's review run (00:05:57 UTC, e0f56d1). Raj then ended
  the build to save usage: the reviewer was stopped at its start, before it wrote anything,
  and every scheduled task of this session was deleted (D37). Raj merged the branch into
  main as pull request #2 (418630d), opened by another Claude Code session (D38).

## 2026-11-25 Goal turn 13 (finalize)

- The replaced container needed `make setup`, and its shallow checkout failed G5 and G11
  until `git fetch --unshallow`. The branch fast-forwarded to main (same tree).
- The README opening now explains the review-budget operating point and lists `baserate
  eval`, `certify`, `cascade`, and `card`.
- The day's one review (2a611f4) returned REVIEW: SHIP with no blocking issue and one new
  non-blocking id, N59, logged with the reviewer's new evidence on N15, N21, N29, and N48.

## 2026-11-25 Goal turn 14 (finish on main)

- Raj asked to finish on main (D39): the README reported the certification-calculator
  validation (N59), its Status section was condensed, and a Next item listed the stretch
  goals. make ci passed on a fresh clone and main was fast-forwarded to c110144. The fast
  ship-check was 13/14 (G12: README changed since the review of 2a611f4).

## 2026-12-23 Goal turn 15 (finishing loop)

- Raj asked the session to keep improving the repository with as many agents as needed, to
  commit as him, and to finalize main (D40). A read-only audit by six agents found 49
  issues. Four agents in separate worktrees fixed the high-value ones (D41, D42): the
  library's E0 support check and false-positive-rate output, the demo from a wheel, a public
  API and CLI help, a shorter README with a random-review reference row and columns by
  violation source, exploratory splits of E4 and of the score tail, and release hygiene.
- The exploratory split showed the E4 cascade's gain came almost entirely from synthetic
  violations; the score-tail analysis showed the 8B ranks violations well overall but its
  top band holds far more benign runs than the budget reviews.
- A second pre-review QA (four agents) found no blocking issue and 42 non-blocking ones,
  fixed or logged as N68 to N76 (D43). The release version is set before the review.
- The D40 audit's open findings are logged as N60 to N67. D43 also made `make reproduce`
  re-run the exploratory analyses and set the release version to 1.0.0.

## 2026-12-23 Goal turn 16 (finish on main)

Raj asked to finish on main for first-time readers (D44). A research and visitor-audit
workflow set the front page's order; a worktree agent drew the hero figure (curated records
against agent runs), an exploratory AUROC-against-budget figure, reshaped the headline
table, and fixed the transfer figure's overlapping labels; the README was rewritten to lead
with the curated-versus-agent contrast. `make review-start` logged the day's one review run
and the reviewer subagent reviewed 69dad62: BLOCK (B8: restored withdrawn wording; B9: a
dropped negative E4 result and the H4.2 caveat), with new non-blocking ids N77 and N78. All
four are fixed the same day with a CORRECTIONS.md entry, and the SHIP review waits for
2026-12-24 (UTC).

- Main moved from c110144 to 4ecba46 at 2026-12-23T12:02:30Z, after make ci, claimcheck,
  and freshness passed on a fresh clone of 4ecba46; the fast ship-check was 13/14 (G12:
  the latest review is BLOCK). D44's addendum, as in D39, covers the move.
- A read-only pre-review QA agent (D45) checked bf115f4 (4ecba46 plus D45). It found a fifth
  wording withdrawn earlier and restored by D44 (the gate table's "every number") and smaller
  issues, fixed in 66e2010 and logged as N79 to N90; CITATION.cff's release date moved to
  2026-12-24. make ci, claimcheck, freshness, and reproduce passed; the fast ship-check was
  13/14 (G12).
- A read-only QA panel of eight agents (D46) checked 66e2010: six finders with one lens
  each and two refuters. Its confirmed findings are fixed or logged as N91 to N112 or as
  updates to existing ids, with a CORRECTIONS.md entry, in the commit that adds this entry.
  The largest: a by-source E4 result that D44 dropped while saying the report stated it, a
  REPORT sentence from D43 that was wrong for the 8B, and eval thresholds printed rounded,
  so that a card given the printed value named another rule. Main moves to that commit by
  D30's procedure (D46 point 3).
- Main moved from 4ecba46 to b76324f at 2026-12-23T13:49:36Z, after make ci, claimcheck,
  and freshness passed on a fresh clone of b76324f (D46 point 3); GitHub CI passed on it.
  The fast ship-check of b76324f was 13/14 (G12) and `make reproduce` passed.
- A final read-only check of b76324f (D47; six agents: finders for claims, records, code,
  and a first-time reader of public main from screenshots, and two refuters) found that the
  restored by-source E4 sentence was scoped too widely (three by-source cascade intervals lay
  above random review, not one), that D44's restored key-results lead-in had no CORRECTIONS
  entry, and smaller issues. All are fixed or logged as N113 to N121 or as updates, in the
  commit that adds this entry; main moves to it by D30's procedure.
- Main moved from b76324f to 3de481e at 2026-12-23T14:47:01Z, after make ci, claimcheck,
  and freshness passed on a fresh clone of 3de481e; `make reproduce` passed, the fast
  ship-check was 13/14 (G12), and GitHub CI passed on it. A screenshot of public main showed the README's diagram
  clear of GitHub's controls (N121). The session then stopped its loop and scheduled the
  2026-12-24 review (D45, D47).

## 2026-12-24 Goal turn 17 (final sequence)

- The scheduled message started the brief 10.6 final sequence (D45 to D47). The fast
  ship-check on 7d2f3d1 was 13/14 (G12 only: the latest review, of 69dad62, is BLOCK).
  `make review-start` logged the day's one review run (cap 1 at CAP_SHARE 0.2), and the
  reviewer subagent reviews the commit that adds this entry.
- The reviewer subagent reviewed 671525d (the commit that adds the entry above) at
  2026-12-24T00:37:40Z: REVIEW: SHIP, with no blocking issue and only non-blocking ids
  already in docs/REVIEW_LOG.md. 1828761 commits only that review; the review of 69dad62
  moved to artifacts/review/history/.
- The full `make ship-check` on 1828761 printed SHIP-CHECK: PASS 14/14, and v1.0 was tagged
  locally at 1828761 (never pushed). That turn made no commit after the ship-check.
- Main moved from 3de481e to 1828761 at 2026-12-24T00:58:24Z, after make setup, make ci,
  make claimcheck, and make freshness passed on a fresh clone of 1828761; GitHub CI passed
  on it for Python 3.11 and 3.12.

## 2026-12-24 Goal turn 18 (record)

- The commit that adds this entry records the final sequence's outcome in STATUS.md and
  docs/LOG.md, the only files G12 lets change after the review, as brief 10.6 asks. v1.0
  stays at 1828761, where the final sequence set it, and main moves to this commit by D30.
