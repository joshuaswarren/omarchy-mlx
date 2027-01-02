"""CLI entrypoint for `python3 -m tools.verify` and `PYTHONPATH=tools python3 -m verify`."""
from __future__ import annotations

import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
