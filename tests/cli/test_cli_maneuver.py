"""End-to-end maneuver-design CLI tests.

Invokes `orbitops maneuver design` via subprocess for Hohmann, bi-elliptic,
plane-change, combined, Lambert, and sequence transfer types.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest


def _run_orbitops(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "orbitops.cli", *args],
        capture_output=True,
        text=True,
    )


def _write_config(tmp_path: Path, config: dict) -> Path:
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    return path


def test_maneuver_hohmann() -> None:
    """Hohmann transfer design produces structured output."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        config_path = _write_config(
            tmp_path,
            {
                "transfer_type": "hohmann",
                "radius_initial_km": 7000.0,
                "radius_final_km": 42164.0,
            },
        )
        result = _run_orbitops("maneuver", "design", "--config", str(config_path))
        assert result.returncode == 0, f"stderr: {result.stderr}"
        output = json.loads(result.stdout)
        assert "maneuver_design" in output
        transfer = output["maneuver_design"]["transfer"]
        assert "impulses" in transfer
        assert len(transfer["impulses"]) == 2
        assert "total_delta_v_km_s" in transfer
        assert transfer["total_delta_v_km_s"] > 0


def test_maneuver_bi_elliptic() -> None:
    """Bi-elliptic transfer design produces structured output."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        config_path = _write_config(
            tmp_path,
            {
                "transfer_type": "bi_elliptic",
                "radius_initial_km": 7000.0,
                "radius_final_km": 42164.0,
                "radius_intermediate_km": 100000.0,
            },
        )
        result = _run_orbitops("maneuver", "design", "--config", str(config_path))
        assert result.returncode == 0, f"stderr: {result.stderr}"
        output = json.loads(result.stdout)
        assert "maneuver_design" in output
        transfer = output["maneuver_design"]["transfer"]
        assert len(transfer["impulses"]) == 3


def test_maneuver_plane_change() -> None:
    """Pure plane-change transfer design produces structured output."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        config_path = _write_config(
            tmp_path,
            {
                "transfer_type": "plane_change",
                "radius_km": 7000.0,
                "inclination_change_rad": 0.1,
            },
        )
        result = _run_orbitops("maneuver", "design", "--config", str(config_path))
        assert result.returncode == 0, f"stderr: {result.stderr}"
        output = json.loads(result.stdout)
        assert "maneuver_design" in output


def test_maneuver_combined_plane_change() -> None:
    """Combined plane-change transfer design produces structured output."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        config_path = _write_config(
            tmp_path,
            {
                "transfer_type": "combined",
                "radius_initial_km": 7000.0,
                "radius_final_km": 42164.0,
                "inclination_change_rad": 0.1,
            },
        )
        result = _run_orbitops("maneuver", "design", "--config", str(config_path))
        assert result.returncode == 0, f"stderr: {result.stderr}"
        output = json.loads(result.stdout)
        assert "maneuver_design" in output


def test_maneuver_lambert() -> None:
    """Lambert targeting produces structured output."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        config_path = _write_config(
            tmp_path,
            {
                "transfer_type": "lambert",
                "r1": [7000.0, 0.0, 0.0],
                "r2": [0.0, 7000.0, 0.0],
                "tof_seconds": 3600.0,
                "short": True,
            },
        )
        result = _run_orbitops("maneuver", "design", "--config", str(config_path))
        assert result.returncode == 0, f"stderr: {result.stderr}"
        output = json.loads(result.stdout)
        assert "maneuver_design" in output
        transfer = output["maneuver_design"]["transfer"]
        assert "departure_velocity_km_s" in transfer
        assert "arrival_velocity_km_s" in transfer


def test_maneuver_sequence() -> None:
    """Maneuver sequence execution produces structured output."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        config_path = _write_config(
            tmp_path,
            {
                "transfer_type": "sequence",
                "initial_state": {
                    "state": {
                        "x": 7000.0,
                        "y": 0.0,
                        "z": 0.0,
                        "vx": 0.0,
                        "vy": 7.546,
                        "vz": 0.0,
                    },
                    "frame": "GCRS",
                    "epoch": "2026-06-01T00:00:00",
                    "model": "two-body",
                    "provenance": "cli_test",
                },
                "initial_epoch": "2026-06-01T00:00:00",
                "final_epoch": "2026-06-01T02:00:00",
                "maneuvers": [
                    {
                        "epoch": "2026-06-01T01:00:00",
                        "delta_v_km_s": [0.1, 0.0, 0.0],
                        "frame": "GCRS",
                    }
                ],
                "coast_model": "two_body",
            },
        )
        result = _run_orbitops("maneuver", "design", "--config", str(config_path))
        assert result.returncode == 0, f"stderr: {result.stderr}"
        output = json.loads(result.stdout)
        assert "maneuver_design" in output
        seq = output["maneuver_design"]["sequence"]
        assert "final_state" in seq
        assert "maneuver_records" in seq
        assert len(seq["maneuver_records"]) == 1
        assert "total_delta_v_km_s" in seq


def test_maneuver_output_file(tmp_path: Path) -> None:
    """Maneuver design --output writes JSON to a file."""
    config_path = _write_config(
        tmp_path,
        {
            "transfer_type": "hohmann",
            "radius_initial_km": 7000.0,
            "radius_final_km": 42164.0,
        },
    )
    output_path = tmp_path / "maneuver_output.json"
    result = _run_orbitops(
        "maneuver", "design", "--config", str(config_path), "--output", str(output_path)
    )
    assert result.returncode == 0, f"stderr: {result.stderr}"
    assert output_path.exists()
    output_data = json.loads(output_path.read_text())
    assert "maneuver_design" in output_data


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
