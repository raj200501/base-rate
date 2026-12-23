"""Build the packaged E0 support data from the banked E0 summary.

``unsupported_cells.json`` (read by :mod:`baserate.estimate.support`) is
derived data: the E0 grid, its sample-size designs, and every cell where an
interval method under-covered, taken from ``artifacts/e0/summary.json`` and
the prereg-config block of the preregistration it cites. In a source
checkout::

    python -m baserate.estimate.support_build            # rewrite the packaged file
    python -m baserate.estimate.support_build --check    # exit 1 if it is out of date

Nothing here re-runs E0; the summary is read, never rewritten.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from baserate.estimate.support import DATA_FILE, PER, SCHEMA, SOURCE, cell_id


def canonical_sha256(obj: Any) -> str:
    """SHA-256 of canonical JSON (as tools/run_e0.py hashes the prereg config)."""
    text = json.dumps(obj, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()


def read_prereg_config(path: Path) -> dict[str, Any]:
    """The ``json prereg-config`` block of a preregistration file.

    Raises:
        ValueError: Unless the file holds exactly one such block.
    """
    blocks = re.findall(r"```json prereg-config\n(.*?)```", path.read_text("utf-8"), re.S)
    if len(blocks) != 1:
        raise ValueError(f"{path} needs exactly one prereg-config block")
    config: dict[str, Any] = json.loads(blocks[0])
    return config


def build_support_data(
    summary: Mapping[str, Any], config: Mapping[str, Any], source: str = SOURCE
) -> dict[str, Any]:
    """The packaged support data from the banked E0 summary and its prereg config.

    Args:
        summary: The banked E0 summary (``artifacts/e0/summary.json``).
        config: The prereg-config block of the preregistration it cites.
        source: Repository path of the summary, recorded in the data.

    Returns:
        JSON-ready data of schema :data:`baserate.estimate.support.SCHEMA`:
        the grid, the designs, and every failing cell in summary order.

    Raises:
        ValueError: If the config is not the one E0 ran under, or the cells do
            not cover the preregistered grid exactly.
    """
    if canonical_sha256(config) != summary["prereg_config_sha256"]:
        raise ValueError("the prereg config does not match the one the E0 summary records")
    g = config["grid"]
    expected = {
        cell_id(e, s, d, p, b)
        for e in g["estimators"]
        for s in g["score_distributions"]
        for d in g["sample_sizes"]
        for p in g["prevalences"]
        for b in g["budgets_per_10k"]
    }
    seen: set[str] = set()
    for c in summary["cells"]:
        cid = cell_id(
            c["estimator"],
            c["score_distribution"],
            c["sample_size"],
            c["prevalence"],
            c["budget_per_10k"],
        )
        if cid != c["id"]:
            raise ValueError(f"cell id {c['id']!r} does not match its fields")
        seen.add(cid)
    if seen != expected or len(seen) != len(summary["cells"]):
        raise ValueError("the E0 summary does not cover the preregistered grid exactly")
    return {
        "schema": SCHEMA,
        "source": source,
        "prereg": summary["prereg"],
        "prereg_config_sha256": summary["prereg_config_sha256"],
        "nominal": summary["nominal"],
        "tolerance": summary["tolerance"],
        "alpha": config["alpha"],
        "grid": {
            "estimators": list(g["estimators"]),
            "prevalences": list(g["prevalences"]),
            "budgets_per_10k": list(g["budgets_per_10k"]),
            "score_distributions": list(g["score_distributions"]),
        },
        "designs": {
            name: {
                "neg_clusters": int(config["designs"][name]["neg_clusters"]),
                "neg_cluster_size": int(config["designs"][name]["neg_cluster_size"]),
                "n_pos": int(config["designs"][name]["n_pos"]),
            }
            for name in g["sample_sizes"]
        },
        "cells": [
            {
                "id": c["id"],
                "metric": c["estimator"].split(":", 1)[0],
                "estimator": c["estimator"].split(":", 1)[1],
                "score_distribution": c["score_distribution"],
                "design": c["sample_size"],
                "prevalence": c["prevalence"],
                "budget_per_10k": c["budget_per_10k"],
                "flag_rate": c["budget_per_10k"] / PER,
                "n_neg": c["n_neg"],
                "n_pos": c["n_pos"],
                "clustered": c["clustered"],
                "truth": c["truth"],
                "coverage": c["coverage"],
                "replicates": c["replicates"],
            }
            for c in summary["cells"]
            if not c["passes"]
        ],
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Rewrite (or check) the packaged support data from the banked E0 summary."""
    parser = argparse.ArgumentParser(
        prog="python -m baserate.estimate.support_build",
        description="Rebuild src/baserate/estimate/unsupported_cells.json from the banked "
        "E0 summary in a source checkout of base-rate.",
    )
    parser.add_argument("--root", type=Path, default=Path("."), help="repository root")
    parser.add_argument(
        "--check", action="store_true", help="exit 1 if the packaged file is out of date"
    )
    args = parser.parse_args(argv)
    root: Path = args.root
    summary = json.loads((root / SOURCE).read_text(encoding="utf-8"))
    data = build_support_data(summary, read_prereg_config(root / summary["prereg"]))
    text = json.dumps(data, indent=1) + "\n"
    target = root / "src" / "baserate" / "estimate" / DATA_FILE
    if args.check:
        current = target.read_text(encoding="utf-8") if target.is_file() else ""
        fresh = current == text
        print(f"{target}: {'up to date' if fresh else 'out of date'}")
        return 0 if fresh else 1
    target.write_text(text, encoding="utf-8")
    print(f"wrote {target} ({len(data['cells'])} failing cells)")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
