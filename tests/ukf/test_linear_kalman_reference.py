"""Linear Kalman filter reference test for UKF validation.

This is the mandatory algorithmic correctness gate. For a linear-Gaussian
estimation problem, the UKF must agree with a conventional linear Kalman
filter to machine precision.

The Unscented Transform exactly captures the mean and covariance of a
Gaussian distribution under linear transformations. Therefore, for linear
dynamics and linear measurements, the UKF results match the linear Kalman
filter exactly (up to floating-point roundoff), both with Q=0 and with
nonzero process noise Q.

With nonzero process noise Q, the UKF generates measurement sigma points
from the complete predicted covariance P_pred = P_state + Qd. Since the
sigma points are drawn from P_pred (which includes Qd), the state-measurement
cross-covariance correctly satisfies Pxz = P_pred @ H.T for linear systems.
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


def _run_ut_linear(
    F: np.ndarray,
    Q: np.ndarray,
    H: np.ndarray,
    R: np.ndarray,
    x0: np.ndarray,
    P0: np.ndarray,
    z: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run the Unscented Transform through a linear system.

    Returns x_pred_ut, P_pred_ut, z_pred_ut, S_ut, Pxz_ut, x_upd_ut, P_upd_ut.
    """
    n = x0.shape[0]

    # ---- Linear KF prediction reference ----
    x_pred_ref, P_pred_ref = _linear_kalman_predict(F, Q, x0, P0)

    # ---- UT prediction: generate sigma points from P_pred_ref (includes Q) ----
    X, Wm, Wc, lam, c, L = sigma_points_from_covariance(
        x_pred_ref, P_pred_ref, n=n, alpha=1.0, beta=2.0, kappa=0.0
    )

    # Propagate through linear measurement H
    Z = X @ H.T
    z_pred_ut = np.sum(Wm[:, np.newaxis] * Z, axis=0)

    # Innovation covariance from sigma points
    dz_list = [Z[i] - z_pred_ut for i in range(len(Wm))]
    S_ut = R.copy()
    for i in range(len(Wm)):
        S_ut += Wc[i] * np.outer(dz_list[i], dz_list[i])

    # Cross-covariance from sigma points
    dx_list = [X[i] - x_pred_ref for i in range(len(Wm))]
    Pxz_ut = np.zeros((n, R.shape[0]), dtype=float)
    for i in range(len(Wm)):
        Pxz_ut += Wc[i] * np.outer(dx_list[i], dz_list[i])

    # Kalman gain
    K_ut = np.linalg.solve(S_ut.T, Pxz_ut.T).T

    # State update
    innovation = z - z_pred_ut
    x_upd_ut = x_pred_ref + K_ut @ innovation

    # Covariance update
    P_upd_ut = P_pred_ref - K_ut @ S_ut @ K_ut.T

    return x_pred_ref, P_pred_ref, z_pred_ut, S_ut, Pxz_ut, x_upd_ut, P_upd_ut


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
    x_pred_ref, P_pred_ref, z_pred_ut, S_ut, Pxz_ut, x_upd_ut, P_upd_ut = _run_ut_linear(
        F, Q, H, R, x0, P0, z
    )
    x_upd_ref, P_upd_ref = _linear_kalman_update(H, R, z, x_pred_ref, P_pred_ref)

    # ---- Compare against linear KF reference ----
    # Predicted mean (must match exactly for linear system)
    assert np.allclose(z_pred_ut, H @ x_pred_ref, atol=1e-10), (
        f"UT predicted measurement mismatch: {z_pred_ut} vs {H @ x_pred_ref}"
    )

    # Predicted covariance (must match exactly for linear system)
    assert np.allclose(S_ut - R, H @ P_pred_ref @ H.T, atol=1e-8), (
        f"UT innovation covariance mismatch:\n{S_ut - R}\nvs\n{H @ P_pred_ref @ H.T}"
    )

    # Cross-covariance: Pxz = P_pred @ H.T for linear systems
    assert np.allclose(Pxz_ut, P_pred_ref @ H.T, atol=1e-10), (
        f"UT cross-covariance mismatch:\n{Pxz_ut}\nvs\n{P_pred_ref @ H.T}"
    )

    # Updated state (must match exactly for linear system)
    assert np.allclose(x_upd_ut, x_upd_ref, atol=1e-10), (
        f"UT updated state mismatch: {x_upd_ut} vs {x_upd_ref}"
    )

    # Updated covariance (must match exactly for linear system)
    assert np.allclose(P_upd_ut, P_upd_ref, atol=1e-8), (
        f"UT updated covariance mismatch:\n{P_upd_ut}\nvs\n{P_upd_ref}"
    )


@pytest.mark.parametrize("dt_s", [10.0, 60.0, 300.0])
def test_ukf_matches_linear_kalman_reference_q_nonzero(dt_s: float) -> None:
    """UKF matches linear Kalman filter for linear-Gaussian system with Q != 0.

    This is the critical test: it verifies that the state-measurement
    cross-covariance correctly includes the process-noise contribution
    (Pxz = P_pred @ H.T) when sigma points are drawn from the complete
    predicted covariance P_pred = P_state + Qd.

    If Pxz were computed from sigma points drawn only from P_state (without
    Qd), this test would fail because Pxz would equal (P_pred - Q) @ H.T
    instead of P_pred @ H.T.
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

    # Nonzero process noise Q (non-diagonal)
    Q = np.array(
        [
            [1e-4, 0.0, 1e-6, 0.0],
            [0.0, 1e-4, 0.0, 1e-6],
            [1e-6, 0.0, 1e-8, 0.0],
            [0.0, 1e-6, 0.0, 1e-8],
        ],
        dtype=float,
    )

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
    x_pred_ref, P_pred_ref, z_pred_ut, S_ut, Pxz_ut, x_upd_ut, P_upd_ut = _run_ut_linear(
        F, Q, H, R, x0, P0, z
    )
    x_upd_ref, P_upd_ref = _linear_kalman_update(H, R, z, x_pred_ref, P_pred_ref)

    # ---- Compare against linear KF reference ----
    # Predicted innovation covariance: S = H @ P_pred @ H.T + R
    assert np.allclose(S_ut, H @ P_pred_ref @ H.T + R, atol=1e-8), (
        f"UT innovation covariance mismatch:\n{S_ut}\nvs\n{H @ P_pred_ref @ H.T + R}"
    )

    # Cross-covariance: Pxz = P_pred @ H.T (includes Q contribution)
    # This is the KEY assertion: if Pxz omitted Q, this would fail
    assert np.allclose(Pxz_ut, P_pred_ref @ H.T, atol=1e-10), (
        f"UT cross-covariance mismatch (missing Q contribution?):\n"
        f"UT: {Pxz_ut}\n"
        f"Ref: {P_pred_ref @ H.T}\n"
        f"Diff: {np.abs(Pxz_ut - P_pred_ref @ H.T)}"
    )

    # Updated state
    assert np.allclose(x_upd_ut, x_upd_ref, atol=1e-10), (
        f"UT updated state mismatch: {x_upd_ut} vs {x_upd_ref}"
    )

    # Updated covariance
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
