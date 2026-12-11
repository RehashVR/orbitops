"""OrbitOps CLI main entry point.

Provides the `orbitops` console script with subcommands for mission analysis,
maneuver design, orbit determination, and orbit smoothing.

The CLI delegates all computational orchestration to the shared service layer
in :mod:`orbitops.cli.services` and only handles argument parsing, config
loading, output writing, and exit codes.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .. import __version__
from .services import (
    run_maneuver_design,
    run_mission_analysis,
    run_orbit_estimate,
    run_orbit_smooth,
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="orbitops",
        description="OrbitOps - Deterministic Astrodynamics and Mission Analysis",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    # mission analyze
    mission_parser = subparsers.add_parser(
        "mission",
        help="Mission analysis: propagation, ground track, access, eclipse, events",
    )
    mission_sub = mission_parser.add_subparsers(dest="subcommand", required=True)

    analyze_parser = mission_sub.add_parser(
        "analyze",
        help="Run mission analysis from TLE or initial state",
    )
    analyze_parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to JSON configuration file",
    )
    analyze_parser.add_argument(
        "--output",
        type=Path,
        help="Output file path (default: stdout)",
    )
    analyze_parser.add_argument(
        "--indent",
        type=int,
        default=2,
        help="JSON indentation (default: 2)",
    )

    # maneuver design
    maneuver_parser = subparsers.add_parser(
        "maneuver",
        help="Maneuver design: transfers, Lambert, delta-v, propellant",
    )
    maneuver_sub = maneuver_parser.add_subparsers(dest="subcommand", required=True)

    design_parser = maneuver_sub.add_parser(
        "design",
        help="Design transfers and compute delta-v/propellant budgets",
    )
    design_parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to JSON configuration file",
    )
    design_parser.add_argument(
        "--output",
        type=Path,
        help="Output file path (default: stdout)",
    )
    design_parser.add_argument(
        "--indent",
        type=int,
        default=2,
        help="JSON indentation (default: 2)",
    )

    # orbit estimate
    orbit_parser = subparsers.add_parser(
        "orbit",
        help="Orbit determination: batch, EKF, UKF estimation and smoothing",
    )
    orbit_sub = orbit_parser.add_subparsers(dest="subcommand", required=True)

    estimate_parser = orbit_sub.add_parser(
        "estimate",
        help="Run batch or sequential orbit determination",
    )
    estimate_parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to JSON configuration file",
    )
    estimate_parser.add_argument(
        "--output",
        type=Path,
        help="Output file path (default: stdout)",
    )
    estimate_parser.add_argument(
        "--indent",
        type=int,
        default=2,
        help="JSON indentation (default: 2)",
    )

    smooth_parser = orbit_sub.add_parser(
        "smooth",
        help="Run RTS fixed-interval smoothing on EKF/UKF results",
    )
    smooth_parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to JSON configuration file",
    )
    smooth_parser.add_argument(
        "--output",
        type=Path,
        help="Output file path (default: stdout)",
    )
    smooth_parser.add_argument(
        "--indent",
        type=int,
        default=2,
        help="JSON indentation (default: 2)",
    )

    return parser


def _load_config(config_path: Path) -> dict[str, Any]:
    """Load and validate JSON configuration file."""
    try:
        with config_path.open("r") as f:
            config = json.load(f)
    except FileNotFoundError:
        sys.stderr.write(f"Error: Configuration file not found: {config_path}\n")
        sys.exit(1)
    except json.JSONDecodeError as e:
        sys.stderr.write(f"Error: Invalid JSON in {config_path}: {e}\n")
        sys.exit(1)
    return config


def _json_default(obj: Any) -> Any:
    """Default JSON serializer for OrbitOps domain objects."""
    import numpy as np
    from astropy.time import Time, TimeDelta

    from ..core.state import FramedState
    from ..core.state_vectors import StateVector

    if isinstance(obj, (Time, TimeDelta)):
        return obj.isot
    if isinstance(obj, FramedState):
        return {
            "x": obj.x,
            "y": obj.y,
            "z": obj.z,
            "vx": obj.vx,
            "vy": obj.vy,
            "vz": obj.vz,
            "frame": obj.frame,
            "epoch": obj.epoch.isot,
            "model": obj.model,
            "provenance": obj.provenance,
        }
    if isinstance(obj, StateVector):
        return {
            "x": obj.x,
            "y": obj.y,
            "z": obj.z,
            "vx": obj.vx,
            "vy": obj.vy,
            "vz": obj.vz,
        }
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (set, frozenset)):
        return list(obj)
    # Mission models
    if hasattr(obj, "to_dict"):
        return obj.to_dict()
    # DeltaV
    if hasattr(obj, "vector_gcrs_km_s"):
        return {
            "vector_gcrs_km_s": list(obj.vector_gcrs_km_s),
            "magnitude_km_s": obj.magnitude_km_s,
            "frame": obj.frame,
        }
    # EarthModel
    if hasattr(obj, "name") and hasattr(obj, "equatorial_radius_km"):
        return {"name": obj.name, "equatorial_radius_km": obj.equatorial_radius_km}
    # Objects with __dict__ (e.g., dynamically created diagnostics objects)
    if hasattr(obj, "__dict__"):
        return obj.__dict__
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def _write_output(data: dict, output_path: Path | None, indent: int) -> None:
    """Write JSON output to file or stdout."""
    json_str = json.dumps(data, indent=indent, default=_json_default)
    if output_path:
        try:
            output_path.write_text(json_str)
        except OSError as e:
            sys.stderr.write(f"Error writing output file: {e}\n")
            sys.exit(1)
    else:
        sys.stdout.write(json_str + "\n")


def _run_mission_analyze(config: dict, indent: int, output_path: Path | None) -> int:
    """Run mission analysis from config."""
    try:
        output = run_mission_analysis(config)
        _write_output(output, output_path, indent)
        return 0
    except Exception as e:
        sys.stderr.write(f"Error: {e}\n")
        return 1


def _run_maneuver_design(config: dict, indent: int, output_path: Path | None) -> int:
    """Run maneuver design from config."""
    try:
        output = run_maneuver_design(config)
        _write_output(output, output_path, indent)
        return 0
    except Exception as e:
        sys.stderr.write(f"Error: {e}\n")
        return 1


def _run_orbit_estimate(config: dict, indent: int, output_path: Path | None) -> int:
    """Run orbit determination (batch, EKF, UKF)."""
    try:
        output = run_orbit_estimate(config)
        _write_output(output, output_path, indent)
        return 0
    except Exception as e:
        sys.stderr.write(f"Error: {e}\n")
        return 1


def _run_orbit_smooth(config: dict, indent: int, output_path: Path | None) -> int:
    """Run RTS smoothing on EKF/UKF results."""
    try:
        output = run_orbit_smooth(config)
        _write_output(output, output_path, indent)
        return 0
    except Exception as e:
        sys.stderr.write(f"Error: {e}\n")
        return 1


def main() -> int:
    parser = _build_parser()
    args = parser.parse_args()

    if args.command == "mission":
        if args.subcommand == "analyze":
            config = _load_config(args.config)
            return _run_mission_analyze(config, args.indent, args.output)
        else:
            sys.stderr.write(f"Unknown mission subcommand: {args.subcommand}\n")
            return 1

    elif args.command == "maneuver":
        if args.subcommand == "design":
            config = _load_config(args.config)
            return _run_maneuver_design(config, args.indent, args.output)
        else:
            sys.stderr.write(f"Unknown maneuver subcommand: {args.subcommand}\n")
            return 1

    elif args.command == "orbit":
        if args.subcommand == "estimate":
            config = _load_config(args.config)
            return _run_orbit_estimate(config, args.indent, args.output)
        elif args.subcommand == "smooth":
            config = _load_config(args.config)
            return _run_orbit_smooth(config, args.indent, args.output)
        else:
            sys.stderr.write(f"Unknown orbit subcommand: {args.subcommand}\n")
            return 1

    else:
        sys.stderr.write(f"Unknown command: {args.command}\n")
        return 1


if __name__ == "__main__":
    sys.exit(main())
