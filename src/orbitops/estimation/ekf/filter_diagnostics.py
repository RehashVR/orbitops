"""EKF filtering diagnostics: NIS, NEES, covariance consistency."""

from __future__ import annotations

import numpy as np

from ...core.state import FramedState
from .extended_kalman_filter import EKFDiagnostics


def compute_nis(diagnostics: EKFDiagnostics) -> float:
    """Normalized Innovation Squared: NIS = yᵀ S⁻¹ y.

    Uses a numerically stable solve instead of explicit inversion.
    """
    S = diagnostics.innovation_covariance
    y = diagnostics.innovation
    # Solve S @ z = y, then NIS = yᵀ z
    try:
        z = np.linalg.solve(S, y)
        nis = float(y @ z)
    except np.linalg.LinAlgError:
        nis = float("inf")
    return nis


def compute_nees(
    estimated_state: FramedState,
    true_state: FramedState,
    covariance: np.ndarray,
) -> float | None:
    """Normalized Estimation Error Squared: NEES = eᵀ P⁻¹ e.

    Only computed when truth is available and covariance is valid.
    Returns None if covariance is singular or non-PSD.
    """
    if covariance is None:
        return None
    try:
        # Check positive-semidefinite
        eigenvalues = np.linalg.eigvalsh(covariance)
        if eigenvalues[0] < -1e-8 * max(1.0, eigenvalues[-1]):
            return None
        e = np.array(
            [
                estimated_state.x - true_state.x,
                estimated_state.y - true_state.y,
                estimated_state.z - true_state.z,
                estimated_state.vx - true_state.vx,
                estimated_state.vy - true_state.vy,
                estimated_state.vz - true_state.vz,
            ],
            dtype=float,
        )
        P_inv = np.linalg.inv(covariance)
        nees = float(e @ P_inv @ e)
        return nees
    except (np.linalg.LinAlgError, ValueError):
        return None


def consistency_bounds(n_scalar: int, confidence: float = 0.95) -> tuple[float, float]:
    """Chi-square bounds for NIS consistency analysis.

    For n_scalar scalar measurements at one epoch, the NIS follows a
    chi-square distribution with n_scalar degrees of freedom.
    """
    from scipy.stats import chi2

    lower = float(chi2.ppf((1 - confidence) / 2, n_scalar))
    upper = float(chi2.ppf((1 + confidence) / 2, n_scalar))
    return lower, upper


def evaluate_nis_consistency(
    nis: float,
    n_scalar: int,
    confidence: float = 0.95,
) -> dict[str, object]:
    """Return NIS consistency status and chi-square bounds."""
    lower, upper = consistency_bounds(n_scalar, confidence)
    within = lower <= nis <= upper
    return {
        "nis": nis,
        "lower_bound": lower,
        "upper_bound": upper,
        "within_bounds": within,
        "confidence": confidence,
        "degrees_of_freedom": n_scalar,
    }
