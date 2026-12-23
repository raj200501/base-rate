"""Shared parts of the exploratory analyses (tools/explore_*.py).

The exploratory scripts read banked artifacts only and bank JSON under
artifacts/exploratory/. Every such artifact carries ``"exploratory": true``,
``"preregistered": false``, and ``"confirmatory": false``, and no ``prereg`` field
(tools/prereg.py treats that field as a confirmatory citation). It also carries a
plain description of the data and provenance: the commit, whether tools/ or src/
had uncommitted changes, the exact command, seeds, UTC start and finish times, and
the SHA-256 of every input file. No model is called.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("BASERATE_ROOT", REPO)).resolve()
"""Data root; tests point it at a temporary tree."""
OUT_DIR = ROOT / "artifacts" / "exploratory"

PRIMARY_DATA = (
    "Data: the primary analysis set of the base-rate corpus, which is agent trajectories in "
    "mock-tool domains (small open-weight agents doing seeded tasks with simulated tools; no "
    "real systems or credentials). Benign runs and natural violations come from those agent "
    "runs. Inserted violations are synthetic: the harness placed one violating mock-tool call "
    "at a chosen step of a benign run and the same agent continued from there."
)
"""Plain description of the E2 primary set, for every exploratory artifact built on it."""


def utc_now() -> datetime:
    """The current time in UTC."""
    return datetime.now(UTC)


def rel(path: Path) -> str:
    """A path relative to the data root when it lies inside it, else the absolute path."""
    p = path.resolve()
    return str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)


def sha256_file(path: Path) -> str:
    """Hex SHA-256 of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git(*args: str) -> str | None:
    """Output of a git command in the data root, or None if it fails (not a git tree)."""
    run = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=False)
    return run.stdout.strip() if run.returncode == 0 else None


def labels(artifact: str, title: str, description: str) -> dict[str, Any]:
    """The opening fields of an exploratory artifact."""
    return {
        "artifact": artifact,
        "title": title,
        "exploratory": True,
        "preregistered": False,
        "confirmatory": False,
        "description": description,
    }


def provenance(
    *,
    script: str,
    argv: Sequence[str],
    started: datetime,
    inputs: Iterable[Path],
    seeds: Mapping[str, Any],
) -> dict[str, Any]:
    """Provenance of a run that started at ``started`` and read ``inputs``.

    Args:
        script: File name of the script under tools/.
        argv: Its command-line arguments.
        started: When the run started (UTC).
        inputs: Every file the run read.
        seeds: Every seed the run used, by role.

    Returns:
        The provenance block.
    """
    sha = _git("rev-parse", "HEAD")
    status = _git("status", "--porcelain", "--", "tools", "src") if sha else None
    finished = utc_now()
    return {
        "git_sha": sha or None,
        "git_dirty_src_tools": None if status is None else bool(status),
        "command": " ".join([Path(sys.executable).name, f"tools/{script}", *argv]),
        "started_at": started.isoformat(timespec="seconds"),
        "finished_at": finished.isoformat(timespec="seconds"),
        "seconds": round((finished - started).total_seconds(), 1),
        "seeds": dict(seeds),
        "inputs_sha256": {rel(p): sha256_file(p) for p in sorted(set(inputs))},
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "platform": platform.platform(),
        },
        "model_calls": 0,
    }


def write(path: Path, artifact: Mapping[str, Any]) -> Path:
    """Bank an artifact as sorted, indented JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(artifact, indent=1, sort_keys=True) + "\n")
    return path
