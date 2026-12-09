"""Core data structures for Rauch-Tung-Striebel smoothing.

Provides the immutable data containers used by both the EKF and UKF
smoothers. All timestamps are astropy Time objects; all state vectors are
6-dimensional [rx, ry, rz, vx, vy, vz] in km and km/s; all covariance
matrices are 6×6 in [km², km²/s, km²/s²].
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from astropy.time import Time

from ...core.state import FramedState
from ...core.state_vectors import StateVector


@dataclass(frozen=True)
class SmoothingInputRecord:
    """Input record for smoothing at one epoch.

    Captures the filtered state and covariance at a single observation epoch,
    along with the predicted state and covariance (before the measurement
    update at that epoch) and the process-noise contribution. These are the
    inputs required by the RTS backward recursion.
    """

    epoch: Time
    """Epoch of this record."""

    state: FramedState
    """Filtered (corrected) GCRS state at this epoch."""

    covariance: np.ndarray
    """Filtered (corrected) 6×6 covariance at this epoch."""

    predicted_state: np.ndarray
    """Predicted state vector [rx, ry, rz, vx, vy, vz] at this epoch
    (before the measurement update)."""

    predicted_covariance: np.ndarray
    """Predicted 6×6 covariance at this epoch (before the measurement
    update), including process-noise contribution."""

    process_noise_contribution: np.ndarray | None
    """Process-noise Qd added over the interval leading to this epoch,
    or None if process noise was disabled."""

    estimator_provenance: str
    """Estimator that produced this record: ``"ekf"`` or ``"ukf"``."""


@dataclass(frozen=True)
class CrossCovarianceEntry:
    """Inter-epoch cross-covariance between consecutive filter epochs.

    For the EKF smoother this is the state-transition matrix Φ_k mapping
    from epoch k to k+1. For the UKF smoother this is the cross-covariance
    C_k computed from propagated sigma points.
    """

    epoch_from: Time
    """Earlier epoch of the interval."""

    epoch_to: Time
    """Later epoch of the interval."""

    cross_covariance: np.ndarray
    """6x6 cross-covariance matrix (Phi_k for EKF, C_k for UKF)."""


@dataclass(frozen=True)
class SmoothedHistoryEntry:
    """Smoothed result at one epoch."""

    epoch: Time
    """Epoch of this smoothed record."""

    state: np.ndarray
    """Smoothed 6-dimensional state vector [rx, ry, rz, vx, vy, vz]."""

    covariance: np.ndarray
    """Smoothed 6×6 covariance matrix."""


@dataclass(frozen=True)
class SmoothingResult:
    """Complete result of an RTS smoothing run."""

    epochs: tuple[Time, ...]
    """Observation epochs in chronological order."""

    smoothed_states: tuple[np.ndarray, ...]
    """Smoothed state vectors at each epoch."""

    smoothed_covariances: tuple[np.ndarray, ...]
    """Smoothed covariance matrices at each epoch."""

    cross_covariances: tuple[CrossCovarianceEntry, ...]
    """Inter-epoch cross-covariances (one fewer than the number of epochs)."""

    filter_history: tuple[SmoothingInputRecord, ...]
    """Filter history used as input to the smoother."""

    estimator_type: str
    """Estimator type: ``"ekf"`` or ``"ukf"``."""

    diagnostics: dict
    """Smoothing diagnostics (e.g., computation time, per-epoch metrics)."""


def state_to_vector(state: FramedState) -> np.ndarray:
    """Convert a FramedState to a 6-dimensional state vector.

    Parameters
    ----------
    state : FramedState
        GCRS spacecraft state.

    Returns
    -------
    np.ndarray, shape (6,)
        State vector [rx, ry, rz, vx, vy, vz] in km and km/s.
    """
    if isinstance(state, np.ndarray):
        return state
    return np.array(
        [
            float(state.x),
            float(state.y),
            float(state.z),
            float(state.vx),
            float(state.vy),
            float(state.vz),
        ],
        dtype=float,
    )


def vector_to_state(
    vector: np.ndarray,
    reference_state: FramedState,
    epoch: Time,
    provenance: str = "smoother",
) -> FramedState:
    """Convert a 6-dimensional state vector to a FramedState.

    Parameters
    ----------
    vector : np.ndarray, shape (6,)
        State vector [rx, ry, rz, vx, vy, vz].
    reference_state : FramedState
        Reference state for frame, model, and other metadata.
    epoch : Time
        Epoch of the new state.
    provenance : str
        Provenance string for the new state.

    Returns
    -------
    FramedState
        GCRS framed state at the given epoch.
    """
    return FramedState(
        state=StateVector(
            float(vector[0]),
            float(vector[1]),
            float(vector[2]),
            float(vector[3]),
            float(vector[4]),
            float(vector[5]),
        ),
        frame="GCRS",
        epoch=epoch,
        model=reference_state.model,
        provenance=provenance,
    )


# Alias for clarity in smoothing documentation; functionally identical to
# SmoothingInputRecord.
FilterHistoryEntry = SmoothingInputRecord

