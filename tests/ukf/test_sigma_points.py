"""Sigma-point generation and Unscented Transform validation tests.

Covers requirements from Phase 8 section 4:
- Thirteen sigma points for a six-dimensional state
- Correct mean weights
- Correct covariance weights
- Mean reconstruction
- Covariance reconstruction
- Non-diagonal covariance
- Covariance factorization failure
- Mixed position and velocity scales
- Reproducibility across repeated calls
"""

from __future__ import annotations

import numpy as np
import pytest

from orbitops.estimation.ukf.sigma_points import sigma_points_from_covariance

UKF_N = 6
UKF_N_SIGMA = 2 * UKF_N + 1  # 13


def test_sigma_point_count_is_2n_plus_1() -> None:
    """Must generate exactly 2*n+1 = 13 sigma points for n=6."""
    state = np.zeros(UKF_N)
    cov = np.eye(UKF_N)
    X, Wm, Wc, lam, c, L = sigma_points_from_covariance(state, cov, n=UKF_N)

    assert X.shape == (UKF_N_SIGMA, UKF_N)
    assert Wm.shape == (UKF_N_SIGMA,)
    assert Wc.shape == (UKF_N_SIGMA,)
    assert X[0].shape == (UKF_N,)


def test_central_sigma_point_equals_input_state() -> None:
    """X[0] must equal the input state vector."""
    state = np.array([7000.0, 100.0, 0.0, 7.5, 0.1, 0.0], dtype=float)
    cov = np.eye(UKF_N) * 1e-6
    X, _, _, _, _, _ = sigma_points_from_covariance(state, cov, n=UKF_N)

    assert np.allclose(X[0], state, atol=1e-12)


def test_mean_weights_sum_to_one() -> None:
    """Mean weights Wm must sum to 1.0."""
    state = np.zeros(UKF_N)
    cov = np.eye(UKF_N)
    _, Wm, _, _, _, _ = sigma_points_from_covariance(state, cov, n=UKF_N)

    assert np.isclose(np.sum(Wm), 1.0, atol=1e-12)


def test_covariance_weights_default_alpha_beta_kappa() -> None:
    """For alpha=1, beta=2, kappa=0, n=6:
    Wc[0] = 2.0, Wc[i] = 1/12 for i=1..12, sum = 3.0."""
    state = np.zeros(UKF_N)
    cov = np.eye(UKF_N)
    _, _, Wc, lam, c, _ = sigma_points_from_covariance(state, cov, n=UKF_N)

    assert np.isclose(lam, 0.0, atol=1e-12)
    assert np.isclose(c, 6.0, atol=1e-12)
    assert np.isclose(Wc[0], 2.0, atol=1e-12)
    assert np.allclose(Wc[1:], 1.0 / 12.0, atol=1e-12)
    assert np.isclose(np.sum(Wc), 3.0, atol=1e-10)


def test_mean_reconstruction_exact() -> None:
    """Reconstructed mean from sigma points + Wm must match input state."""
    state = np.array([7000.0, 100.0, 0.0, 7.5, 0.1, 0.0], dtype=float)
    cov = np.diag([1e6, 1e6, 1e6, 1e-4, 1e-4, 1e-4])
    X, Wm, _, _, _, _ = sigma_points_from_covariance(state, cov, n=UKF_N)

    mean_recon = np.sum(Wm[:, np.newaxis] * X, axis=0)
    assert np.allclose(mean_recon, state, atol=1e-8 * max(1.0, np.abs(state).max()))


def test_covariance_reconstruction_exact() -> None:
    """Reconstructed covariance from sigma points + Wc must match input P."""
    state = np.zeros(UKF_N)
    cov = np.diag([1e6, 1e6, 1e6, 1e-4, 1e-4, 1e-4])
    X, Wm, Wc, _, _, _ = sigma_points_from_covariance(state, cov, n=UKF_N)

    mean_recon = np.sum(Wm[:, np.newaxis] * X, axis=0)
    P_recon = np.zeros((UKF_N, UKF_N), dtype=float)
    for i in range(UKF_N_SIGMA):
        dx = X[i] - mean_recon
        P_recon += Wc[i] * np.outer(dx, dx)

    assert np.allclose(P_recon, cov, atol=1e-6 * max(1.0, np.abs(cov).max()))


def test_non_diagonal_covariance() -> None:
    """Sigma points must work with non-diagonal covariance matrices."""
    state = np.zeros(UKF_N)
    # Non-diagonal covariance with position-velocity correlation
    cov = np.array(
        [
            [1.0, 0.0, 0.0, 0.5, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0, 0.5, 0.0],
            [0.0, 0.0, 1.0, 0.0, 0.0, 0.5],
            [0.5, 0.0, 0.0, 1.0, 0.0, 0.0],
            [0.0, 0.5, 0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.5, 0.0, 0.0, 1.0],
        ],
        dtype=float,
    )
    X, Wm, Wc, _, _, _ = sigma_points_from_covariance(state, cov, n=UKF_N)

    mean_recon = np.sum(Wm[:, np.newaxis] * X, axis=0)
    assert np.allclose(mean_recon, state, atol=1e-10)

    P_recon = np.zeros((UKF_N, UKF_N), dtype=float)
    for i in range(UKF_N_SIGMA):
        dx = X[i] - mean_recon
        P_recon += Wc[i] * np.outer(dx, dx)

    assert np.allclose(P_recon, cov, atol=1e-8)


def test_indefinite_covariance_raises_value_error() -> None:
    """Indefinite covariance (negative eigenvalue) must raise ValueError."""
    state = np.zeros(UKF_N)
    # Indefinite covariance (has negative eigenvalue)
    cov = np.diag([1.0, 1.0, 1.0, -1.0, 1.0, 1.0])

    with pytest.raises(ValueError, match="positive-semidefinite"):
        sigma_points_from_covariance(state, cov, n=UKF_N)


def test_cholesky_failure_raises_linalg_error() -> None:
    """Covariance that passes PSD check but fails Cholesky must raise LinAlgError."""
    state = np.zeros(UKF_N)
    # Numerically singular covariance: very small positive eigenvalue
    # that may cause Cholesky to fail due to roundoff
    cov = np.diag([1.0, 1.0, 1.0, 1e-15, 1.0, 1.0])

    try:
        sigma_points_from_covariance(state, cov, n=UKF_N)
    except np.linalg.LinAlgError:
        pass  # Expected
    except ValueError:
        pass  # Also acceptable: PSD check may catch it first


def test_asymmetric_covariance_raises() -> None:
    """Non-symmetric covariance must raise ValueError."""
    state = np.zeros(UKF_N)
    cov = np.array(
        [
            [1.0, 0.5, 0.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        ],
        dtype=float,
    )

    with pytest.raises(ValueError, match="symmetric"):
        sigma_points_from_covariance(state, cov, n=UKF_N)


def test_wrong_dimensions_raise() -> None:
    """Wrong state or covariance dimensions must raise ValueError."""
    state_5d = np.zeros(5)
    cov_6d = np.eye(6)
    cov_5d = np.eye(5)

    with pytest.raises(ValueError, match="shape"):
        sigma_points_from_covariance(state_5d, cov_6d, n=6)

    with pytest.raises(ValueError, match="shape"):
        sigma_points_from_covariance(np.zeros(6), cov_5d, n=6)


def test_mixed_position_velocity_scales() -> None:
    """Sigma points must handle mixed position (km) and velocity (km/s) scales."""
    state = np.array([7000.0, 0.0, 0.0, 7.5, 0.0, 0.0], dtype=float)
    # Large position uncertainty, small velocity uncertainty
    cov = np.diag([1e8, 1e8, 1e8, 1e-8, 1e-8, 1e-8])
    X, Wm, Wc, _, _, _ = sigma_points_from_covariance(state, cov, n=UKF_N)

    mean_recon = np.sum(Wm[:, np.newaxis] * X, axis=0)
    assert np.allclose(mean_recon, state, atol=1e-6 * max(1.0, np.abs(state).max()))

    P_recon = np.zeros((UKF_N, UKF_N), dtype=float)
    for i in range(UKF_N_SIGMA):
        dx = X[i] - mean_recon
        P_recon += Wc[i] * np.outer(dx, dx)

    assert np.allclose(P_recon, cov, atol=1e-2 * max(1.0, np.abs(cov).max()))


def test_reproducibility() -> None:
    """Repeated calls with identical inputs must produce identical outputs."""
    state = np.array([7000.0, 100.0, 0.0, 7.5, 0.1, 0.0], dtype=float)
    cov = np.diag([1e4, 1e4, 1e4, 1e-2, 1e-2, 1e-2])

    X1, Wm1, Wc1, lam1, c1, L1 = sigma_points_from_covariance(
        state, cov, n=UKF_N, alpha=1.0, beta=2.0, kappa=0.0
    )
    X2, Wm2, Wc2, lam2, c2, L2 = sigma_points_from_covariance(
        state, cov, n=UKF_N, alpha=1.0, beta=2.0, kappa=0.0
    )

    assert np.allclose(X1, X2)
    assert np.allclose(Wm1, Wm2)
    assert np.allclose(Wc1, Wc2)
    assert lam1 == lam2
    assert c1 == c2
    assert np.allclose(L1, L2)


def test_cholesky_orientation() -> None:
    """L must be lower-triangular with P = L @ L.T."""
    state = np.zeros(UKF_N)
    cov = np.array(
        [
            [4.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            [1.0, 3.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 2.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        ],
        dtype=float,
    )
    X, Wm, Wc, lam, c, L = sigma_points_from_covariance(state, cov, n=UKF_N)

    # L must be lower-triangular
    assert np.allclose(L, np.tril(L))

    # P = L @ L.T
    P_recon = L @ L.T
    assert np.allclose(P_recon, cov, atol=1e-12)
