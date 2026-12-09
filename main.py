"""Shim: delegate to ``apple_depth.cli.main``."""

import sys

from apple_depth.cli import main

if __name__ == "__main__":
    sys.exit(main())
