"""EKF filter results and per-epoch diagnostic container.

Stores the complete filtering history for a sequential estimation run,
including predicted/corrected states, covariances, and diagnostics at every
observation epoch.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from astropy.time import Time

from ..core.state import FramedState
from .ekf.extended_kalman_filter import EKFDiagnostics, process_noise


@dataclass(frozen=True)
class EKFResult:
    """Result of one EKF sequential filtering run.

    Attributes:
        initial_state: GCRS state the filter started from, at the initial epoch.
        initial_covariance: 6×6 covariance matrix [km², km²/s, km²/s²] in
            state order [x, y, z, vx, vy, vz].
        epochs: Observation epochs in chronological order.
        states_corrected: Corrected (updated) GCRS state at each epoch.
        states_predicted: Predicted GCRS state at each epoch (prior to
            correction at that epoch).
        covariances_corrected: 6×6 corrected covariance at each epoch.
        covariances_predicted: 6×6 predicted covariance at each epoch
            (prior to correction at that epoch).
        diagnostics: EKFDiagnostics for each observation epoch.
        process_noise_config: Explicit process-noise configuration, or None
            if no process noise was active.
        noise_assumptions: Measurement-noise assumptions, recorded for
            provenance.
    """

    initial_state: FramedState
    initial_covariance: np.ndarray
    epochs: tuple[Time, ...]
    states_corrected: tuple[FramedState, ...]
    states_predicted: tuple[FramedState, ...]
    covariances_corrected: tuple[np.ndarray, ...]
    covariances_predicted: tuple[np.ndarray, ...]
    diagnostics: tuple[EKFDiagnostics, ...]
    process_noise_config: process_noise | None
    noise_assumptions: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize the EKFResult to a JSON-compatible dict.

        Returns
        -------
        dict
            JSON-serializable representation of the full filtering history.
        """
        return {
            "initial_state": {
                "x_km": float(self.initial_state.x),
                "y_km": float(self.initial_state.y),
                "z_km": float(self.initial_state.z),
                "vx_km_s": float(self.initial_state.vx),
                "vy_km_s": float(self.initial_state.vy),
                "vz_km_s": float(self.initial_state.vz),
                "frame": self.initial_state.frame,
                "epoch": self.initial_state.epoch.isot,
                "model": self.initial_state.model,
            },
            "initial_covariance": self.initial_covariance.tolist(),
            "epochs": [e.isot for e in self.epochs],
            "states_corrected": [
                {
                    "x_km": float(s.x),
                    "y_km": float(s.y),
                    "z_km": float(s.z),
                    "vx_km_s": float(s.vx),
                    "vy_km_s": float(s.vy),
                    "vz_km_s": float(s.vz),
                    "frame": s.frame,
                    "epoch": s.epoch.isot,
                    "model": s.model,
                }
                for s in self.states_corrected
            ],
            "states_predicted": [
                {
                    "x_km": float(s.x),
                    "y_km": float(s.y),
                    "z_km": float(s.z),
                    "vx_km_s": float(s.vx),
                    "vy_km_s": float(s.vy),
                    "vz_km_s": float(s.vz),
                    "frame": s.frame,
                    "epoch": s.epoch.isot,
                    "model": s.model,
                }
                for s in self.states_predicted
            ],
            "covariances_corrected": [c.tolist() for c in self.covariances_corrected],
            "covariances_predicted": [c.tolist() for c in self.covariances_predicted],
            "diagnostics": [serialize_diagnostics(d) for d in self.diagnostics],
            "process_noise_config": (
                {
                    "Qa": self.process_noise_config.Qa,
                    "name": self.process_noise_config.name,
                }
                if self.process_noise_config is not None
                else None
            ),
            "noise_assumptions": list(self.noise_assumptions),
        }


def serialize_diagnostics(d: EKFDiagnostics) -> dict[str, object]:
    """Convert EKFDiagnostics to a JSON-compatible dict."""
    return {
        "epoch": d.epoch.isot,
        "innovation": d.innovation.tolist(),
        "innovation_covariance": d.innovation_covariance.tolist(),
        "kalman_gain": d.kalman_gain.tolist(),
        "normalized_innovation_squared": float(d.normalized_innovation_squared),
        "normalized_innovation_covariance_condition": (
            float(d.normalized_innovation_covariance_condition)
            if d.normalized_innovation_covariance_condition is not None
            else None
        ),
        "state_prediction": {
            "x_km": float(d.state_prediction.x),
            "y_km": float(d.state_prediction.y),
            "z_km": float(d.state_prediction.z),
            "vx_km_s": float(d.state_prediction.vx),
            "vy_km_s": float(d.state_prediction.vy),
            "vz_km_s": float(d.state_prediction.vz),
            "frame": d.state_prediction.frame,
            "epoch": d.state_prediction.epoch.isot,
        },
        "state_correction": {
            "x_km": float(d.state_correction.x),
            "y_km": float(d.state_correction.y),
            "z_km": float(d.state_correction.z),
            "vx_km_s": float(d.state_correction.vx),
            "vy_km_s": float(d.state_correction.vy),
            "vz_km_s": float(d.state_correction.vz),
            "frame": d.state_correction.frame,
            "epoch": d.state_correction.epoch.isot,
        },
        "covariance_prediction": d.covariance_prediction.tolist(),
        "covariance_correction": d.covariance_correction.tolist(),
        "process_noise_contribution": (
            d.process_noise_contribution.tolist()
            if d.process_noise_contribution is not None
            else None
        ),
        "large_standardized_residual_ids": list(d.large_standardized_residual_ids),
        "filter_converged": d.filter_converged,
    }
