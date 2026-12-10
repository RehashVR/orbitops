"""Allow running the CLI as `python -m orbitops.cli`."""

import sys

from .main import main

if __name__ == "__main__":
    sys.exit(main())
