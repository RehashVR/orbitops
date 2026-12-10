"""End-to-end orbit-determination and smoothing CLI tests.

Invokes `orbitops orbit estimate` (batch, EKF, UKF) and `orbitops orbit
smooth` (EKF, UKF RTS) via subprocess and validates JSON output structure.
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


# Shared observation set used across batch/EKF/UKF/smoothing tests.
OBSERVATIONS = [
    {
        "observation_id": "madrid_0",
        "station": "MADRID",
        "epoch": "2026-06-01T00:00:00",
        "measurement_type": "range",
        "value": 7000.0,
        "sigma": 0.01,
    },
    {
        "observation_id": "madrid_1",
        "station": "MADRID",
        "epoch": "2026-06-01T01:00:00",
        "measurement_type": "range",
        "value": 7001.0,
        "sigma": 0.01,
    },
    {
        "observation_id": "madrid_2",
        "station": "MADRID",
        "epoch": "2026-06-01T02:00:00",
        "measurement_type": "range",
        "value": 7002.0,
        "sigma": 0.01,
    },
    {
        "observation_id": "madrid_3",
        "station": "MADRID",
        "epoch": "2026-06-01T03:00:00",
        "measurement_type": "range",
        "value": 7003.0,
        "sigma": 0.01,
    },
    {
        "observation_id": "madrid_4",
        "station": "MADRID",
        "epoch": "2026-06-01T04:00:00",
        "measurement_type": "range",
        "value": 7004.0,
        "sigma": 0.01,
    },
    {
        "observation_id": "madrid_5",
        "station": "MADRID",
        "epoch": "2026-06-01T05:00:00",
        "measurement_type": "range",
        "value": 7005.0,
        "sigma": 0.01,
    },
]


def test_orbit_estimate_batch() -> None:
    """Batch weighted least-squares estimation produces structured output."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        config_path = _write_config(
            tmp_path,
            {
                "method": "batch",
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
                "reference_epoch": "2026-06-01T00:00:00",
                "initial_covariance": [
                    [100.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                    [0.0, 100.0, 0.0, 0.0, 0.0, 0.0],
                    [0.0, 0.0, 100.0, 0.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                    [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
                ],
                "observations": OBSERVATIONS,
                "propagator": "two_body",
                "measurement_noise": {"range": 0.01},
            },
        )
        result = _run_orbitops("orbit", "estimate", "--config", str(config_path))
        assert result.returncode == 0, f"stderr: {result.stderr}"
        output = json.loads(result.stdout)
        assert "orbit_estimate" in output
        batch = output["orbit_estimate"]["batch"]
        assert "estimated_state" in batch
        assert "estimated_covariance" in batch
        assert "converged" in batch
        assert "iterations" in batch
        assert "observability_diagnostics" in batch


def test_orbit_estimate_ekf() -> None:
    """Sequential EKF estimation produces structured output."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        config_path = _write_config(
            tmp_path,
            {
                "method": "ekf",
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
                "initial_covariance": [
                    [100.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                    [0.0, 100.0, 0.0, 0.0, 0.0, 0.0],
                    [0.0, 0.0, 100.0, 0.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                    [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
                ],
                "observations": OBSERVATIONS,
                "propagator": "two_body",
                "measurement_noise": {"range": 0.01},
                "process_noise": None,
            },
        )
        result = _run_orbitops("orbit", "estimate", "--config", str(config_path))
        assert result.returncode == 0, f"stderr: {result.stderr}"
        output = json.loads(result.stdout)
        assert "orbit_estimate" in output
        ekf = output["orbit_estimate"]["ekf"]
        assert "states_corrected" in ekf
        assert "states_predicted" in ekf
        assert "covariances_corrected" in ekf
        assert "covariances_predicted" in ekf
        assert "diagnostics" in ekf


def test_orbit_estimate_ukf() -> None:
    """Sequential UKF estimation produces structured output."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        config_path = _write_config(
            tmp_path,
            {
                "method": "ukf",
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
                "initial_covariance": [
                    [100.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                    [0.0, 100.0, 0.0, 0.0, 0.0, 0.0],
                    [0.0, 0.0, 100.0, 0.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                    [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
                ],
                "observations": OBSERVATIONS,
                "propagator": "two_body",
                "measurement_noise": {"range": 0.01},
                "process_noise": None,
            },
        )
        result = _run_orbitops("orbit", "estimate", "--config", str(config_path))
        assert result.returncode == 0, f"stderr: {result.stderr}"
        output = json.loads(result.stdout)
        assert "orbit_estimate" in output
        ukf = output["orbit_estimate"]["ukf"]
        assert "states_corrected" in ukf
        assert "states_predicted" in ukf
        assert "covariances_corrected" in ukf
        assert "covariances_predicted" in ukf


def test_orbit_smooth_ekf() -> None:
    """EKF RTS smoothing produces structured output."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        config_path = _write_config(
            tmp_path,
            {
                "estimator_type": "ekf",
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
                "initial_covariance": [
                    [100.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                    [0.0, 100.0, 0.0, 0.0, 0.0, 0.0],
                    [0.0, 0.0, 100.0, 0.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                    [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
                ],
                "observations": OBSERVATIONS,
                "propagator": "two_body",
                "measurement_noise": {"range": 0.01},
                "process_noise": None,
            },
        )
        result = _run_orbitops("orbit", "smooth", "--config", str(config_path))
        assert result.returncode == 0, f"stderr: {result.stderr}"
        output = json.loads(result.stdout)
        assert "orbit_smoothing" in output
        ekf_smooth = output["orbit_smoothing"]["ekf_smoothing"]
        assert "smoothed_states" in ekf_smooth
        assert "smoothed_covariances" in ekf_smooth
        assert "cross_covariances" in ekf_smooth


def test_orbit_smooth_ukf() -> None:
    """UKF RTS smoothing produces structured output."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        config_path = _write_config(
            tmp_path,
            {
                "estimator_type": "ukf",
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
                "initial_covariance": [
                    [100.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                    [0.0, 100.0, 0.0, 0.0, 0.0, 0.0],
                    [0.0, 0.0, 100.0, 0.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                    [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
                ],
                "observations": OBSERVATIONS,
                "propagator": "two_body",
                "measurement_noise": {"range": 0.01},
                "process_noise": None,
            },
        )
        result = _run_orbitops("orbit", "smooth", "--config", str(config_path))
        assert result.returncode == 0, f"stderr: {result.stderr}"
        output = json.loads(result.stdout)
        assert "orbit_smoothing" in output
        ukf_smooth = output["orbit_smoothing"]["ukf_smoothing"]
        assert "smoothed_states" in ukf_smooth
        assert "smoothed_covariances" in ukf_smooth
        assert "cross_covariances" in ukf_smooth


def test_orbit_estimate_output_file(tmp_path: Path) -> None:
    """Orbit estimate --output writes JSON to a file."""
    config_path = _write_config(
        tmp_path,
        {
            "method": "batch",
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
            "reference_epoch": "2026-06-01T00:00:00",
            "initial_covariance": [[100.0] + [0.0] * 5] + [[0.0] * 5 + [100.0]] + [[0.0] * 6] * 4,
            "observations": OBSERVATIONS,
            "propagator": "two_body",
        },
    )
    output_path = tmp_path / "orbit_output.json"
    result = _run_orbitops(
        "orbit", "estimate", "--config", str(config_path), "--output", str(output_path)
    )
    assert result.returncode == 0, f"stderr: {result.stderr}"
    assert output_path.exists()
    output_data = json.loads(output_path.read_text())
    assert "orbit_estimate" in output_data


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
