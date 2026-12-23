# raise-v1: ported code

These files in base-rate come from https://github.com/raj200501/raise-v1-public at
commit `9330c9d396b328cef4736356e0c8962218f0ecd2`. raise-v1-public is by the author of
this repository and is licensed under the Apache License, Version 2.0: the full text is
in `LICENSE` here and the attribution in `NOTICE`.

| File in base-rate | Source in raise-v1-public |
|---|---|
| `tools/prereg.py` | ported from `tools/prereg.py` |
| `tools/chainlib.py` | ported from `tools/chainlib.py` |
| `tools/claimcheck.py` | ported from `tools/claimcheck.py` |
| `tools/freshness.py` | ported from `tools/freshness.py` |
| `tools/claims.py` | adapted from `tools/claimcheck.py` and `tools/freshness.py` |

Each file's header names its source and states what base-rate changed, as section 4(b)
of the license asks of modified files. The files were added to this repository in commit
950d513 (2026-11-04).
