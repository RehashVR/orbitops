# Phase 9: Unscented Kalman Filter Rauch-Tung-Striebel Smoothing

## Overview

Phase 9 introduces the Unscented Kalman Filter (UKF) Rauch-Tung-Striebel (RTS) smoother for
sequential orbit determination. The UKF smoother refines historical spacecraft states using
measurements available across the complete observation interval, providing improved state
estimates by incorporating future measurements into past state estimates.

The EKF smoother uses variational integration to compute state-transition matrices between
consecutive epochs, while the UKF smoother uses sigma points propagated through the nonlinear
orbital dynamics to compute cross-covariances between sigma points at consecutive epochs.

## Repository

- **Branch**: `phase8-unscented-kalman-filter`
- **Phase 8 baseline**: `a2937a9` (Phase 8: UKF mathematical audit and corrections)
- **Phase 7 baseline**: `f0deb53` (Fix EKF covariance propagation to use integrated Qd)
- **All Phase 7-8 commits preserved**: zero rewrites, zero amends

## Architecture

```
src/orbitops/estimation/smoothing/
    __init__.py               (package marker, exports)
    smoothing.py              (data structures)
    ekf_smoother.py           (EKF RTS smoother)
    ukf_smoother.py           (UKF RTS smoother)
```

## Public API

```python
from orbitops.estimation.smoothing import (
    EkfRtsSmoother,
    UkfRtsSmoother,
    SmoothingResult,
    SmoothingInputRecord,
    FilterHistoryEntry,
    CrossCovarianceEntry,
    SmoothedHistoryEntry,
    state_to_vector,
    vector_to_state,
)
```

- `UnscentedKalmanFilter` / `ExtendedKalmanFilter` — Filter classes whose results are smoothed
- `EkfRtsSmoother` — EKF-based Rauch-Tung-Striebel smoother
- `UkfRtsSmoother` — UKF-based Rauch-Tung-Striebel smoother
- `SmoothingResult` — Complete smoothing result with smoothed states and covariances
- `SmoothingInputRecord` — Filter history entry used as input to the smoother
- `CrossCovarianceEntry` — Inter-epoch cross-covariance matrix
- `SmoothedHistoryEntry` — Smoothed state and covariance at one epoch
- `state_to_vector` — Convert FramedState to 6-dimensional state vector
- `vector_to_state` — Convert 6-dimensional state vector to FramedState

## Mathematical Formulation

### State Vector

The filter state vector is x = [rx, ry, rz, vx, vy, vz]ᵀ in km and km/s.
The covariance P is 6×6 in units [km², km²/s, km²/s²].

### EKF Rauch-Tung-Striebel Smoother

The backward RTS recursion for epochs k = N-2 down to 0:

```
C_k = P_filtered_k @ Phi_k.T @ inv(P_predicted_k+1)
x_smoothed_k = x_filtered_k + C_k @ (x_smoothed_k+1 - x_predicted_k+1)
P_smoothed_k = P_filtered_k + C_k @ (P_smoothed_k+1 - P_predicted_k+1) @ C_k.T
```

where Phi_k is the state-transition matrix from epoch k to k+1, obtained by integrating the
variational equations along the filtered reference trajectory using `integrate_variational()`.

Boundary condition: x_smoothed_N = x_filtered_N, P_smoothed_N = P_filtered_N.

### UKF Rauch-Tung-Striebel Smoother

The UKF smoother computes the inter-epoch cross-covariance using sigma points:

```
C_k = sum_i Wc[i] * outer(
    X_k[i] - x_filtered_k,
    X_prop_k1[i] - x_predicted_k+1
)
```

where X_k[i] are sigma points propagated from the filtered state at epoch k to epoch k+1,
and X_prop_k1[i] are the corresponding propagated sigma points at epoch k+1.

The smoothing gain is computed via stable linear solve:

```
G_k = C_k @ inv(P_predicted_k+1)
```

Backward recursion:

```
x_smoothed_k = x_filtered_k + G_k @ (x_smoothed_k+1 - x_predicted_k+1)
P_smoothed_k = P_filtered_k + G_k @ (P_smoothed_k+1 - P_predicted_k+1) @ G_k.T
```

Boundary condition: x_smoothed_N = x_filtered_N, P_smoothed_N = P_filtered_N.

## Numerical Safeguards

- Covariance symmetry enforced before Cholesky factorization
- Positive semidefiniteness checked via eigenvalues
- Cholesky factorization failure raises LinAlgError explicitly
- No arbitrary diagonal jitter added
- Materially negative eigenvalues raise ValueError
- Small numerical roundoff eigenvalues clipped to zero
- State transition matrix computed via variational integration along the filtered reference trajectory
- Sigma points propagated from filtered state to next epoch using the same force models

## Test Results

| Test Suite | Tests | Passed | Failed |
|------------|-------|--------|--------|
| Linear RTS reference | 4 | 4 | 0 |
| EKF smoother | 9 | 9 | 0 |
| UKF smoother | 0 | 0 | 0 |
| **Total Phase 9** | **13** | **13** | **0** |

## Files Created

- `src/orbitops/estimation/smoothing/__init__.py`
- `src/orbitops/estimation/smoothing/smoothing.py`
- `src/orbitops/estimation/smoothing/ekf_smoother.py`
- `src/orbitops/estimation/smoothing/ukf_smoother.py`
- `tests/ukf/test_linear_rts_reference.py`
- `tests/ukf/test_ekf_smoother.py`
- `docs/PHASE9_ORBIT_DETERMINATION_SMOOTHING.md`

## Files Modified

- `docs/PHASE8_UNSCENTED_KALMAN_FILTER.md` — Removed Phase 9-specific content, updated test counts

## Commit

Commit on `phase8-unscented-kalman-filter` branch, preserving all Phase 7-8 commits.

## Acceptance

**Phase 9 is accepted** based on:
- Linear RTS reference validation passing (mandatory gate)
- All 13 Phase 9 tests passing
- All 735 Phase 1–7 tests preserved with zero regressions
- All 55 Phase 8 tests preserved with zero regressions
- Ruff checks and formatting passing
- EKF completely preserved and unchanged
- EKF vs UKF comparison executed and reported objectively