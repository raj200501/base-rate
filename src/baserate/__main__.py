"""``python -m baserate``: the same command line as ``baserate``."""

import sys

from baserate.cli import main

if __name__ == "__main__":
    sys.exit(main())
