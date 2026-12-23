# Contributing

Thank you for considering a contribution.

## Setup

```bash
make setup      # uv sync from uv.lock (Python 3.11 by default)
make test       # tests with coverage
make lint typecheck
```

## Rules that every change follows

- Every public function has type hints, a docstring, and a test.
- `ruff check`, `ruff format --check`, and `mypy --strict` pass with zero errors.
  A `type: ignore` names its error code and carries a reason comment.
- No result number is typed by hand. README.md, docs/REPORT.md, and docs/DATA.md
  are rendered by `make report` from the prose sources in `docs/templates/`, and
  every result number in them is a claim read from a banked artifact under
  `artifacts/`. Edit the `*.prose.md` sources, not the rendered files;
  docs/CLAIMS.md explains the tags. `make claimcheck` and `make freshness`
  enforce this.
- Confirmatory analyses follow a preregistration in `prereg/` that was
  committed before the data existed. Changes are new amendment files; frozen
  files are never edited. `make prereg-verify` checks this.
- Synthetic and mock data are labeled as such everywhere.
- Scope is defensive: mock tools, abstract violations, no evasion research.
- Keys and tokens stay in environment variables. Run `make secrets-scan`.
- Plain writing: precise, scoped claims, no hype words, no em dashes.

## Before you open a pull request

Run `make ci` (lint, typecheck, tests, the offline demo, and the secrets scan).
If the change touches results or the documents, also run `make report`, commit
the files it regenerates with your change, and check that `make claimcheck`,
`make freshness`, and `make reproduce` pass. `make ship-check` checks the whole
definition of done (docs/BUILD_BRIEF.md section 6) on a fresh clone; one of its
gates (G12) needs a SHIP review by the project's reviewer agent (a separate context, not
independent of the build session) of HEAD, or of an ancestor that differs from HEAD only in
STATUS.md, docs/LOG.md, and artifacts/review/, so it fails on a new commit until that
review is banked.

Report security problems as SECURITY.md describes, not in a public issue.
