"""End-to-end mission-analysis CLI tests.

Invokes `orbitops mission analyze` via subprocess with a valid TLE-based
configuration and validates the JSON output structure.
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


# A valid SGP4-VER test element set from the vendor verification data.
TEST_TLE_LINE1 = "1 00005U 58002B   00179.78495062  .00000023  00000-0  28098-4 0  4753"
TEST_TLE_LINE2 = "2 00005  34.2682 348.7242 1859667 331.7664  19.3264 10.82419157413667     0.00      4320.0        360.00"


def _write_config(tmp_path: Path, config: dict) -> Path:
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    return path


def test_mission_analyze_tle() -> None:
    """Mission analysis with a TLE input produces structured JSON output."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        config_path = _write_config(
            tmp_path,
            {
                "tle": {"line1": TEST_TLE_LINE1, "line2": TEST_TLE_LINE2},
                "start_epoch": "2000-06-27T18:50:15",
                "end_epoch": "2000-06-28T00:00:00",
                "sample_interval_seconds": 300.0,
                "analyses": ["ground_track", "access", "eclipse", "events"],
                "station": {
                    "name": "MADRID",
                    "latitude_deg": 40.4168,
                    "longitude_deg": -3.7038,
                    "altitude_km": 0.65,
                    "min_elevation_deg": 10.0,
                },
            },
        )
        result = _run_orbitops("mission", "analyze", "--config", str(config_path))
        assert result.returncode == 0, f"stderr: {result.stderr}"
        output = json.loads(result.stdout)
        assert "mission_analysis" in output
        assert "config_echo" in output
        ma = output["mission_analysis"]
        assert "ground_track" in ma
        assert "points" in ma["ground_track"]
        assert len(ma["ground_track"]["points"]) > 0
        assert "access_windows" in ma
        assert "eclipse" in ma
        assert "orbital_events" in ma
        # Verify units/frames/provenance are present
        assert "provenance" in ma["ground_track"]
        pt = ma["ground_track"]["points"][0]
        assert "epoch" in pt
        assert "latitude_deg" in pt
        assert "longitude_deg" in pt
        assert "altitude_km" in pt


def test_mission_analyze_state_input() -> None:
    """Mission analysis with a supplied initial state input works."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        config_path = _write_config(
            tmp_path,
            {
                "state": {
                    "x": 7000.0,
                    "y": 0.0,
                    "z": 0.0,
                    "vx": 0.0,
                    "vy": 7.546,
                    "vz": 0.0,
                    "frame": "GCRS",
                    "epoch": "2026-06-01T00:00:00",
                    "model": "two-body",
                    "provenance": "cli_test",
                },
                "start_epoch": "2026-06-01T00:00:00",
                "end_epoch": "2026-06-01T01:00:00",
                "sample_interval_seconds": 300.0,
                "analyses": ["ground_track", "access", "eclipse", "events"],
                "station": {
                    "name": "MADRID",
                    "latitude_deg": 40.4168,
                    "longitude_deg": -3.7038,
                    "altitude_km": 0.65,
                    "min_elevation_deg": 10.0,
                },
            },
        )
        result = _run_orbitops("mission", "analyze", "--config", str(config_path))
        assert result.returncode == 0, f"stderr: {result.stderr}"
        output = json.loads(result.stdout)
        assert "mission_analysis" in output


def test_mission_analyze_missing_tle_and_state() -> None:
    """Mission analysis with neither TLE nor state exits non-zero."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        config_path = _write_config(
            tmp_path,
            {
                "start_epoch": "2000-06-27T18:50:15",
                "end_epoch": "2000-06-28T00:00:00",
                "sample_interval_seconds": 300.0,
            },
        )
        result = _run_orbitops("mission", "analyze", "--config", str(config_path))
        assert result.returncode == 1
        assert "Either 'tle' or 'state'" in result.stderr


def test_mission_analyze_output_file(tmp_path: Path) -> None:
    """Mission analysis --output writes JSON to a file."""
    config_path = _write_config(
        tmp_path,
        {
            "tle": {"line1": TEST_TLE_LINE1, "line2": TEST_TLE_LINE2},
            "start_epoch": "2000-06-27T18:50:15",
            "end_epoch": "2000-06-28T00:00:00",
            "sample_interval_seconds": 300.0,
            "analyses": ["ground_track"],
        },
    )
    output_path = tmp_path / "mission_output.json"
    result = _run_orbitops(
        "mission", "analyze", "--config", str(config_path), "--output", str(output_path)
    )
    assert result.returncode == 0, f"stderr: {result.stderr}"
    assert output_path.exists()
    output_data = json.loads(output_path.read_text())
    assert "mission_analysis" in output_data


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
