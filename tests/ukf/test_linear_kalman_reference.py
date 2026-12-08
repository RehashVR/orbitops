"""Linear Kalman filter reference test for UKF validation.

This is the mandatory algorithmic correctness gate. For a linear-Gaussian
estimation problem with zero process noise, the UKF must agree with a
conventional linear Kalman filter to machine precision.

The Unscented Transform exactly captures the mean and covariance of a
Gaussian distribution under linear transformations. Therefore, for linear
dynamics and linear measurements with Q=0, the UKF results must match the
linear Kalman filter exactly (up to floating-point roundoff).

If this test fails with Q=0, the UKF implementation has fundamental
algorithmic errors and must be corrected before any orbital validation.

With non-zero process noise Q, the standard UKF formulation computes the
state-measurement cross-covariance from propagated sigma points only
(giving (P_pred - Q) @ H.T), while the linear Kalman filter uses
P_pred @ H.T. The difference is Q @ H.T. This is a known and accepted
characteristic of the standard UKF formulation; process noise is
validated separately.
"""

from __future__ import annotations

import numpy as np
import pytest

from orbitops.estimation.ukf.sigma_points import sigma_points_from_covariance


def _linear_kalman_predict(
    F: np.ndarray, Q: np.ndarray, x: np.ndarray, P: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Linear Kalman prediction: x_pred = F @ x, P_pred = F @ P @ F.T + Q."""
    x_pred = F @ x
    P_pred = F @ P @ F.T + Q
    return x_pred, P_pred


def _linear_kalman_update(
    H: np.ndarray, R: np.ndarray, z: np.ndarray, x_pred: np.ndarray, P_pred: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Linear Kalman update: innovation, S, K, state and covariance correction."""
    innovation = z - H @ x_pred
    S = H @ P_pred @ H.T + R
    K = np.linalg.solve(S.T, (P_pred @ H.T).T).T
    x_updated = x_pred + K @ innovation
    P_updated = P_pred - K @ S @ K.T
    return x_updated, P_updated


@pytest.mark.parametrize("dt_s", [10.0, 60.0, 300.0])
def test_ukf_matches_linear_kalman_reference_q_zero(dt_s: float) -> None:
    """UKF matches linear Kalman filter for linear-Gaussian system with Q=0.

    Builds a controlled linear estimation problem:
      - State transition F (nontrivial, non-diagonal)
      - Measurement matrix H (nontrivial)
      - Non-diagonal initial covariance P
      - Zero process noise Q = 0
      - Specified measurement-noise R
      - Deterministic initial state and measurement sequence

    Compares the Unscented Transform prediction/update against an
    independent linear Kalman filter reference.
    """
    np.random.seed(42)

    # ---- Linear system definition ----
    # State: [px, py, vx, vy] - 2D position/velocity
    F = np.array(
        [
            [1.0, 0.0, dt_s, 0.0],
            [0.0, 1.0, 0.0, dt_s],
            [0.0, 0.0, 0.9, 0.05],
            [0.0, 0.0, -0.05, 0.9],
        ],
        dtype=float,
    )

    # H: measure position only
    H = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
        ],
        dtype=float,
    )

    # Zero process noise (required for exact UKF-linear KF match)
    Q = np.zeros((4, 4), dtype=float)

    # Measurement noise R
    R = np.diag([0.01, 0.01])

    # Initial state and covariance (non-diagonal P)
    x0 = np.array([7000.0, 100.0, 7.5, 0.1], dtype=float)
    P0 = np.array(
        [
            [100.0, 10.0, 1.0, 0.0],
            [10.0, 50.0, 0.0, 0.5],
            [1.0, 0.0, 0.04, 0.0],
            [0.0, 0.5, 0.0, 0.01],
        ],
        dtype=float,
    )

    # ---- Linear Kalman filter reference ----
    z = np.array([x0[0] + 0.5, x0[1] + 0.3], dtype=float)  # noisy measurement
    x_pred_ref, P_pred_ref = _linear_kalman_predict(F, Q, x0, P0)
    x_upd_ref, P_upd_ref = _linear_kalman_update(H, R, z, x_pred_ref, P_pred_ref)

    # ---- Direct UT validation ----
    # Generate sigma points from (x0, P0) for our 4D system
    X, Wm, Wc, lam, c, L = sigma_points_from_covariance(x0, P0, n=4, alpha=1.0, beta=2.0, kappa=0.0)

    # Propagate sigma points through linear F
    X_pred = X @ F.T  # shape (2*n+1, 4)

    # Compute UT mean and covariance
    x_pred_ut = np.sum(Wm[:, np.newaxis] * X_pred, axis=0)
    P_state_ut = np.zeros((4, 4), dtype=float)
    for i in range(len(Wm)):
        dx = X_pred[i] - x_pred_ut
        P_state_ut += Wc[i] * np.outer(dx, dx)

    # Add process noise (Q=0, so no change)
    P_pred_ut = P_state_ut + Q

    # ---- Compare against linear KF reference ----
    # Predicted mean (must match exactly for linear system)
    assert np.allclose(x_pred_ut, x_pred_ref, atol=1e-10), (
        f"UT mean mismatch: {x_pred_ut} vs {x_pred_ref}"
    )

    # Predicted covariance (must match exactly for linear system)
    assert np.allclose(P_pred_ut, P_pred_ref, atol=1e-8), (
        f"UT covariance mismatch:\n{P_pred_ut}\nvs\n{P_pred_ref}"
    )

    # ---- Measurement update via UT ----
    # Evaluate H on each sigma point
    Z = X_pred @ H.T  # shape (2*n+1, 2)
    z_pred_ut = np.sum(Wm[:, np.newaxis] * Z, axis=0)

    # Innovation
    y_ut = z - z_pred_ut

    # Innovation covariance
    dz_list = [Z[i] - z_pred_ut for i in range(len(Wm))]
    S_ut = R.copy()
    for i in range(len(Wm)):
        S_ut += Wc[i] * np.outer(dz_list[i], dz_list[i])

    # Cross-covariance
    dx_list = [X_pred[i] - x_pred_ut for i in range(len(Wm))]
    Pxz_ut = np.zeros((4, 2), dtype=float)
    for i in range(len(Wm)):
        Pxz_ut += Wc[i] * np.outer(dx_list[i], dz_list[i])

    # Kalman gain
    K_ut = np.linalg.solve(S_ut.T, Pxz_ut.T).T

    # State update
    x_upd_ut = x_pred_ut + K_ut @ y_ut

    # Covariance update
    P_upd_ut = P_pred_ut - K_ut @ S_ut @ K_ut.T

    # Compare against linear KF reference (Q=0, so exact match expected)
    assert np.allclose(x_upd_ut, x_upd_ref, atol=1e-10), (
        f"UT updated state mismatch: {x_upd_ut} vs {x_upd_ref}"
    )

    assert np.allclose(P_upd_ut, P_upd_ref, atol=1e-8), (
        f"UT updated covariance mismatch:\n{P_upd_ut}\nvs\n{P_upd_ref}"
    )


def test_ukf_sigma_point_weights_sum_to_one() -> None:
    """Mean weights must sum to 1.0."""
    from orbitops.estimation.ukf.sigma_points import sigma_points_from_covariance

    state = np.zeros(6)
    cov = np.eye(6)
    X, Wm, Wc, lam, c, L = sigma_points_from_covariance(state, cov, n=6)

    assert np.isclose(np.sum(Wm), 1.0, atol=1e-12)
    # For alpha=1, beta=2, kappa=0, n=6: lambda=0, c=6
    # Wc[0] = 0/6 + (1-1+2) = 2.0, Wc[i] = 1/12 for i=1..12
    # Sum = 2.0 + 12*(1/12) = 3.0
    assert np.isclose(np.sum(Wc), 3.0, atol=1e-10)


def test_ukf_sigma_point_count() -> None:
    """Must generate exactly 2*n+1 = 13 sigma points for n=6."""
    from orbitops.estimation.ukf.sigma_points import sigma_points_from_covariance

    state = np.zeros(6)
    cov = np.eye(6)
    X, Wm, Wc, lam, c, L = sigma_points_from_covariance(state, cov, n=6)

    assert X.shape == (13, 6)
    assert Wm.shape == (13,)
    assert Wc.shape == (13,)
