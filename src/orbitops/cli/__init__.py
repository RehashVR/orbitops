"""OrbitOps Command-Line Interface.

This package provides the CLI entry point and subcommands for mission analysis,
maneuver design, orbit determination, and orbit smoothing.
"""

from __future__ import annotations

__all__ = [
    "main",
]

from .main import main
