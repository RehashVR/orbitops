"""Scaled Unscented Transform sigma-point generation.

Implements the central column convention for Cholesky factor L where:
  P = L @ L.T
  X[0]       = x
  X[i]       = x + sqrt(c) * L[:, i-1]     for i = 1,...,n
  X[i+n]     = x - sqrt(c) * L[:, i-1]     for i = 1,...,n

where n = state dimension, c = n + lambda, lambda = alpha^2 * (n + kappa) - n.

The mean weights are:
  Wm[0] = lambda / c
  Wm[i] = 1 / (2*c)

The covariance weights are:
  Wc[0] = lambda/c + (1 - alpha^2 + beta)
  Wc[i] = 1 / (2*c)

for all non-central points.

Requirements:
- Validate state and covariance dimensions.
- Validate covariance symmetry and positive definiteness before Cholesky factorization.
- Handle factorization failure explicitly.
- Support non-diagonal covariance matrices.
- Verify exact reconstruction of the input mean and covariance within numerical tolerances.
- Do not silently add arbitrary diagonal jitter.
- Account for mixed position and velocity units.
- Make the scaling parameters configurable.
"""

from __future__ import annotations

import numpy as np


def sigma_points_from_covariance(
    state: np.ndarray,
    covariance: np.ndarray,
    *,
    n: int = 6,
    alpha: float = 1.0,
    beta: float = 2.0,
    kappa: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float, np.ndarray]:
    """Generate scaled unscented transform sigma points and weights.

    Parameters
    ----------
    state : np.ndarray, shape (n,)
        Initial state vector.
    covariance : np.ndarray, shape (n, n)
        Initial covariance matrix. Must be symmetric positive-semidefinite.
    n : int, default 6
        State dimension.
    alpha : float, default 1.0
        Spread of sigma points. Recommended 1e-3 <= alpha <= 1.
    beta : float, default 2.0
        Incorporates prior knowledge of the distribution.
        beta = 2 is optimal for Gaussian distributions.
    kappa : float, default 0.0
        Secondary scaling parameter. kappa = 3 - n is often used.

    Returns
    -------
    X : np.ndarray, shape (2*n + 1, n)
        Sigma points. X[0] is the central point.
    Wm : np.ndarray, shape (2*n + 1,)
        Mean weights.
    Wc : np.ndarray, shape (2*n + 1,)
        Covariance weights.
    lam : float
        lambda = alpha^2 * (n + kappa) - n.
    c : float
        c = n + lambda.
    L : np.ndarray, shape (n, n)
        Lower-triangular Cholesky factor of P, i.e. P = L @ L.T.

    Raises
    ------
    ValueError
        If covariance is not square, not symmetric, or not positive-semidefinite.
    LinAlgError
        If Cholesky factorization fails.
    """
    # Validate state and covariance dimensions
    state = np.asarray(state, dtype=float).ravel()
    covariance = np.asarray(covariance, dtype=float)

    if state.shape != (n,):
        raise ValueError(f"state must have shape ({n},), got {state.shape}.")

    if covariance.shape != (n, n):
        raise ValueError(f"covariance must have shape ({n}, {n}), got {covariance.shape}.")

    # Validate symmetry and positive definiteness before Cholesky factorization
    if not np.allclose(covariance, covariance.T):
        raise ValueError("covariance matrix must be symmetric.")

    # Check positive semidefiniteness via eigenvalues
    eigvals = np.linalg.eigvalsh(covariance)
    if np.any(eigvals < -1e-12 * max(1.0, eigvals.max())):
        raise ValueError("covariance matrix must be positive-semidefinite.")

    # Compute UT parameters
    lam = alpha**2 * (n + kappa) - n
    c = n + lam

    # Cholesky factorization
    try:
        L = np.linalg.cholesky(covariance)
    except np.linalg.LinAlgError as e:
        raise np.linalg.LinAlgError(
            f"Cholesky factorization failed: {e}. Covariance matrix is not positive-definite."
        ) from e

    # Generate sigma points
    # X[0] = x
    X = np.zeros((2 * n + 1, n), dtype=float)
    X[0] = state

    # X[i] = x + sqrt(c) * L[:, i-1]
    # X[i+n] = x - sqrt(c) * L[:, i-1]
    sqrt_c = np.sqrt(max(c, 0.0))
    chol_cols = sqrt_c * L

    for i in range(1, n + 1):
        X[i] = state + chol_cols[:, i - 1]
        X[i + n] = state - chol_cols[:, i - 1]

    # Mean weights
    Wm = np.zeros(2 * n + 1, dtype=float)
    Wm[0] = lam / c
    Wm[1:] = 1.0 / (2.0 * c)

    # Covariance weights
    Wc = np.zeros(2 * n + 1, dtype=float)
    Wc[0] = lam / c + (1.0 - alpha**2 + beta)
    Wc[1:] = 1.0 / (2.0 * c)

    # Validate: exact reconstruction of mean and covariance
    # Mean reconstruction
    mean_recon = np.sum(Wm[:, np.newaxis] * X, axis=0)
    if not np.allclose(mean_recon, state, atol=1e-10 * max(1.0, np.abs(state).max())):
        raise ValueError(
            "Mean reconstruction failed: reconstructed mean does not match input state."
        )

    # Covariance reconstruction
    P_recon = np.zeros((n, n), dtype=float)
    for i in range(2 * n + 1):
        dx = X[i] - mean_recon
        P_recon += Wc[i] * np.outer(dx, dx)
    if not np.allclose(P_recon, covariance, atol=1e-8 * max(1.0, np.abs(covariance).max())):
        raise ValueError(
            "Covariance reconstruction failed: reconstructed covariance does not match input."
        )

    return X, Wm, Wc, lam, c, L
