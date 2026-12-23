"""Links to the base-rate repository, for messages an installed user can follow.

Command output and warnings name these full URLs instead of repository paths,
because a package installed from a wheel has no docs/ directory.
"""

REPOSITORY = "https://github.com/raj200501/base-rate"
"""The source repository (also in CITATION.cff and pyproject.toml)."""

USAGE = f"{REPOSITORY}/blob/main/docs/USAGE.md"
"""The usage guide: score-file format, commands, and how to read their output."""

UNSUPPORTED = f"{REPOSITORY}/blob/main/docs/UNSUPPORTED.md"
"""The list of E0 cells where an interval method under-covered."""
