"""Basic CLI tests: version, help, invalid commands, config handling.

These tests invoke the real `orbitops` console entry point via subprocess
to verify the command-line interface end-to-end.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest


def _run_orbitops(*args: str) -> subprocess.CompletedProcess:
    """Run the orbitops CLI with the given arguments."""
    return subprocess.run(
        [sys.executable, "-m", "orbitops.cli", *args],
        capture_output=True,
        text=True,
    )


def test_orbitops_version() -> None:
    """`orbitops --version` prints the version."""
    result = _run_orbitops("--version")
    assert result.returncode == 0
    assert "orbitops 1.0.0" in result.stdout


def test_orbitops_help() -> None:
    """`orbitops --help` prints usage information."""
    result = _run_orbitops("--help")
    assert result.returncode == 0
    assert "orbitops" in result.stdout
    assert "mission" in result.stdout
    assert "maneuver" in result.stdout
    assert "orbit" in result.stdout


def test_orbitops_no_command() -> None:
    """`orbitops` with no command exits non-zero."""
    result = _run_orbitops()
    assert result.returncode != 0


def test_orbitops_unknown_command() -> None:
    """`orbitops unknown-command` exits non-zero with an error."""
    result = _run_orbitops("unknown-command")
    assert result.returncode != 0


def test_orbitops_missing_config() -> None:
    """`orbitops mission analyze --config nonexistent.json` exits non-zero."""
    result = _run_orbitops("mission", "analyze", "--config", "/nonexistent/path.json")
    assert result.returncode == 1
    assert "not found" in result.stderr


def test_orbitops_invalid_json_config(tmp_path: Path) -> None:
    """An invalid JSON config file exits non-zero."""
    bad_config = tmp_path / "bad.json"
    bad_config.write_text("{not valid json")
    result = _run_orbitops("mission", "analyze", "--config", str(bad_config))
    assert result.returncode == 1
    assert "Invalid JSON" in result.stderr


def test_orbitops_config_output_file(tmp_path: Path) -> None:
    """`--output` writes JSON to a file instead of stdout."""
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps(
            {
                "transfer_type": "hohmann",
                "radius_initial_km": 7000.0,
                "radius_final_km": 42164.0,
            }
        )
    )
    output_path = tmp_path / "output.json"
    result = _run_orbitops(
        "maneuver", "design", "--config", str(config), "--output", str(output_path)
    )
    assert result.returncode == 0, f"stderr: {result.stderr}"
    assert output_path.exists()
    output_data = json.loads(output_path.read_text())
    assert "maneuver_design" in output_data
    assert "transfer" in output_data["maneuver_design"]


def test_orbitops_unknown_transfer_type(tmp_path: Path) -> None:
    """Unknown transfer_type exits non-zero with an error message."""
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"transfer_type": "not_a_real_transfer"}))
    result = _run_orbitops("maneuver", "design", "--config", str(config))
    assert result.returncode == 1
    assert "Unknown transfer_type" in result.stderr


def test_orbitops_missing_required_config_keys(tmp_path: Path) -> None:
    """Missing required config keys exit non-zero."""
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"transfer_type": "hohmann"}))
    result = _run_orbitops("maneuver", "design", "--config", str(config))
    assert result.returncode == 1


@pytest.mark.parametrize(
    "subcommand",
    ["mission", "maneuver", "orbit"],
)
def test_orbitops_top_level_subcommand_help(subcommand: str) -> None:
    """Each top-level subcommand accepts --help."""
    result = _run_orbitops(subcommand, "--help")
    assert result.returncode == 0


@pytest.mark.parametrize(
    "subcommand",
    ["analyze", "design", "estimate", "smooth"],
)
def test_orbitops_leaf_subcommand_help(subcommand: str) -> None:
    """Each leaf subcommand accepts --help."""
    command = {"analyze": "mission", "design": "maneuver", "estimate": "orbit", "smooth": "orbit"}[
        subcommand
    ]
    result = _run_orbitops(command, subcommand, "--help")
    assert result.returncode == 0
    assert "--config" in result.stdout
    assert "--output" in result.stdout


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
