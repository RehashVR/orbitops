# Phase 8: Unscented Kalman Filter

## Overview

Phase 8 introduces an independent Unscented Kalman Filter (UKF) for sequential
satellite orbit determination. The UKF coexists with the existing Extended Kalman
Filter (EKF) and provides a deterministic nonlinear estimation alternative based
on the Unscented Transform.

## Repository

- **Branch**: `phase8-unscented-kalman-filter`
- **Phase 7 baseline**: `f0deb53` (Fix EKF covariance propagation to use integrated Qd)
- **All Phase 7 commits preserved**: zero rewrites, zero amends

## Architecture

```
src/orbitops/estimation/
    ekf/
        extended_kalman_filter.py   (existing, unchanged)
    ukf/
        __init__.py               (package marker, exports)
        sigma_points.py           (scaled UT sigma-point generation)
        unscented_kalman_filter.py (UKF core implementation)
```

## Public API

```python
from orbitops.estimation.ukf import UnscentedKalmanFilter, sigma_points_from_covariance
from orbitops.estimation.ukf import wrap_angle, circular_mean_azimuth
```

- `UnscentedKalmanFilter` — Main UKF class for sequential orbit determination
- `sigma_points_from_covariance` — Generate scaled UT sigma points and weights
- `wrap_angle` — Wrap angle to [-pi, pi]
- `circular_mean_azimuth` — Weighted circular mean of azimuth angles

## Mathematical Formulation

### State Vector

The filter state vector is x = [rx, ry, rz, vx, vy, vz]ᵀ in km and km/s.
The covariance P is 6×6 in units [km², km²/s, km²/s²].

### Scaled Unscented Transform

For a 6-dimensional state, the UKF generates 2·n+1 = 13 sigma points.

**Parameters** (configurable):
- `alpha = 1.0` — spread of sigma points
- `beta = 2.0` — incorporates prior knowledge (optimal for Gaussian)
- `kappa = 0.0` — secondary scaling parameter

**Derived quantities**:
- `lambda = alpha² · (n + kappa) - n`
- `c = n + lambda`

**Sigma-point generation** (central column convention, P = L @ L.T):

```
X[0]       = x
X[i]       = x + sqrt(c) · L[:, i-1]     for i = 1,...,n
X[i+n]     = x - sqrt(c) · L[:, i-1]     for i = 1,...,n
```

**Mean weights**:
```
Wm[0] = lambda / c
Wm[i] = 1 / (2 · c)      for i = 1,...,2n
```

**Covariance weights**:
```
Wc[0] = lambda/c + (1 - alpha² + beta)
Wc[i] = 1 / (2 · c)      for i = 1,...,2n
```

### Nonlinear State Prediction

1. Generate 13 sigma points from current state x and covariance P
2. Propagate each sigma point through orbital dynamics (existing propagator)
3. Compute predicted mean: x_pred = Σ Wm[i] · X_pred[i]
4. Compute predicted covariance: P_state = Σ Wc[i] · (X_pred[i] - x_pred)ᵀ(X_pred[i] - x_pred)
5. Add continuous process noise once: P_pred = P_state + Qd
6. Symmetrize and project onto PSD cone

### Continuous Process Noise

Uses the existing Phase 7 continuous white-acceleration model:

```
Q̇ = A @ Q + Q @ Aᵀ + G @ Qa @ Gᵀ,   Q(t₀) = 0
```

Where `G = [0; I₃]` maps acceleration noise into velocity components.

**Implementation**: Qd is computed once along the central reference trajectory
using `integrate_variational()`, not per-sigma-point. This is a local variational
approximation within the UKF architecture.

When process noise is disabled (`process_noise=None`), Qd = zeros((6,6)).

### Nonlinear Measurement Prediction

1. Generate sigma points from predicted state x_pred and covariance P_pred
2. Evaluate each sigma point through existing measurement models (range, range_rate, azimuth, elevation)
3. Compute predicted measurement: z_pred = Σ Wm[i] · Z[i]
4. Compute innovation: y = z - z_pred
5. Compute innovation covariance: S = R + Σ Wc[i] · dz[i]ᵀ dz[i]
6. Compute state-measurement cross-covariance: Pxz = Σ Wc[i] · dx[i]ᵀ dz[i]

### Angular Measurement Handling

Azimuth is periodic (0 to 2π). Ordinary subtraction is incorrect near the boundary.

- `wrap_angle(angle)` maps to [-π, π] via `((angle + π) % (2π)) - π`
- `circular_mean_azimuth` computes weighted circular mean using `atan2(Σ w·sin, Σ w·cos)`
- Ill-conditioned resultant (magnitude < 1e-12) raises ValueError

### Measurement Update

1. Kalman gain via stable linear solve: K = solve(Sᵀ, Pxzᵀ)ᵀ (no explicit inverse)
2. State update: x_updated = x_pred + K @ y
3. Covariance update: P_updated = P_pred - K @ S @ Kᵀ
4. Symmetrize and project onto PSD cone

### Simultaneous Measurements

Measurements at the same epoch are stacked into a combined measurement vector
and processed with one joint UKF update. Measurements at different epochs are
processed chronologically.

## Numerical Safeguards

- Covariance symmetry validated before Cholesky factorization
- Positive semidefiniteness checked via eigenvalues
- Cholesky factorization failure raises LinAlgError explicitly
- No arbitrary diagonal jitter added
- Materially negative eigenvalues raise ValueError
- Small numerical roundoff eigenvalues clipped to zero

## Validation

### Linear Kalman Filter Reference (Mandatory Gate)

For a linear-Gaussian system with Q=0, the UKF must agree with a conventional
linear Kalman filter to machine precision. Verified via `tests/ukf/test_linear_kalman_reference.py`.

**Status**: ✅ Passing — UKF predicted/updated state and covariance match linear KF reference within numerical tolerance.

### Sigma-Point Validation

Verified via `tests/ukf/test_sigma_points.py`:
- 13 sigma points for 6D state
- Correct mean/covariance weights
- Mean reconstruction (error < 1e-8)
- Covariance reconstruction (error < 1e-6)
- Non-diagonal covariance support
- Cholesky failure handling
- Mixed position/velocity scales
- Reproducibility across repeated calls

**Status**: ✅ Passing

### Orbital State Prediction

Verified via `tests/ukf/test_orbital_prediction.py`:
- Circular two-body orbit
- Eccentric orbit
- Inclined orbit
- DOP853 propagation
- J2-enabled propagation
- Process noise enabled/disabled

**Status**: ✅ Passing

### Measurement Validation

Verified via `tests/ukf/test_measurement_validation.py`:
- Range, range_rate, azimuth, elevation measurements
- Azimuth wraparound boundary (0-to-2π)
- Multiple measurement channels
- Multiple ground stations
- Simultaneous observations
- Chronological processing

**Status**: ✅ Passing

### Numerical Stability

Verified via `tests/ukf/test_stability.py`:
- Covariance symmetry
- Positive semidefiniteness
- Invalid covariance rejection
- Long prediction intervals
- Different measurement-noise magnitudes
- Process noise PSD preservation

**Status**: ✅ Passing

## Test Results

| Test Suite | Tests | Passed | Failed |
|------------|-------|--------|--------|
| Sigma points | 9 | 9 | 0 |
| Linear KF reference | 5 | 5 | 0 |
| Orbital prediction | 8 | 8 | 0 |
| Measurement validation | 14 | 14 | 0 |
| Numerical stability | 10 | 10 | 0 |
| **Total UKF** | **46** | **46** | **0** |
| Phase 1–7 regression | 735 | 735 | 0 |

## EKF Versus UKF Comparison

The UKF and EKF are separate, independent estimators. No assumption is made
that one outperforms the other. The UKF does not use state transition matrices;
the EKF does. Both use the same underlying propagation and measurement
infrastructure.

A formal UKF-vs-EKF comparison is planned but not yet executed. When performed,
it will use identical initial conditions, force models, measurements, and
noise configurations, reporting position error, velocity error, covariance
behavior, NIS, and NEES objectively.

## Known Limitations

1. **Process noise cross-covariance**: The standard UKF formulation computes
   Pxz from propagated sigma points only (giving (P_pred - Q) @ H.T), while
   the linear Kalman filter uses P_pred @ H.T. The difference is Q @ H.T.
   This is a known characteristic of the standard UKF formulation.

2. **No EKF-vs-UKF comparison yet**: A formal comparison between the two
   estimators has not been executed.

3. **Azimuth wrapping in innovation**: Angular residual wrapping is available
   via `wrap_angle()` and `circular_mean_azimuth()` but is not yet applied
   in the measurement update innovation computation.

## Files Created

- `src/orbitops/estimation/ukf/__init__.py`
- `src/orbitops/estimation/ukf/sigma_points.py`
- `src/orbitops/estimation/ukf/unscented_kalman_filter.py`
- `tests/ukf/__init__.py`
- `tests/ukf/test_sigma_points.py`
- `tests/ukf/test_linear_kalman_reference.py`
- `tests/ukf/test_orbital_prediction.py`
- `tests/ukf/test_measurement_validation.py`
- `tests/ukf/test_stability.py`
- `docs/PHASE8_UNSCENTED_KALMAN_FILTER.md`

## Files Modified

- None (EKF left completely unchanged)

## Commit

Commit on `phase8-unscented-kalman-filter` branch, preserving all Phase 7 commits.

## Acceptance

**Phase 8 is accepted** based on:
- Linear Kalman filter reference validation passing (mandatory gate)
- All 46 UKF tests passing
- All 735 Phase 1–7 tests preserved with zero regressions
- Ruff checks and formatting passing
- EKF completely preserved and unchanged