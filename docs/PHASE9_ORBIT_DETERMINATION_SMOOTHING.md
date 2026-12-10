# Phase 9: UKF Unscented Kalman Filter Smoother

## Overview

Phase 9 introduces the Rauch-Tung-Striebel (RTS) fixed-interval smoother for both EKF and UKF estimators. The smoother refines historical spacecraft states using measurements available across the complete observation interval, improving estimation accuracy by incorporating future measurements into past state estimates.

## Repository

- **Branch**: `phase8-unscented-kalman-filter`
- **Parent commits**: `75c5512` (Phase 8: UKF Unscented Kalman Filter smoother), `a2937a9` (Phase 8: UKF mathematical audit and corrections)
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

- `EkfRtsSmoother` — EKF-based Rauch-Tung-Striebel smoother
- `UkfRtsSmoother` — UKF-based Rauch-Tung-Striebel smoother
- `SmoothingResult` — Complete smoothing result with smoothed states and covariances
- `SmoothingInputRecord` — Filter history entry used as input to the smoother
- `CrossCovarianceEntry` — Inter-epoch cross-covariance matrix
- `SmoothedHistoryEntry` — Smoothed state and covariance at one epoch
- `state_to_vector` — Convert FramedState to 6-dimensional state vector
- `vector_to_state` — Convert 6-dimensional state vector to FramedState

## Mathematical Formulation

### EKF Rauch-Tung-Striebel Smoother

The backward RTS recursion for epochs k = N-2 down to 0:

```
Φ_k = state-transition matrix from epoch k to k+1
C_k = P_filtered_k @ Φ_k.T @ inv(P_predicted_k+1)
x_smoothed_k = x_filtered_k + C_k @ (x_smoothed_k+1 - x_predicted_k+1)
P_smoothed_k = P_filtered_k + C_k @ (P_smoothed_k+1 - P_predicted_k+1) @ C_k.T
```

where Φ_k is the state-transition matrix from epoch k to k+1, obtained by integrating the variational equations along the filtered reference trajectory using `integrate_variational()`.

Boundary condition: x_smoothed_N = x_filtered_N, P_smoothed_N = P_filtered_N.

### UKF Rauch-Tung-Striebel Smoother

The UKF smoother computes the cross-covariance using sigma points:

```
C_k = sum_i Wc[i] * outer(X_k[i] - x_filtered_k, X_prop_k1[i] - x_predicted_k+1)
```

where X_k[i] are sigma points propagated from the filtered state at epoch k to epoch k+1.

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

- Covariance symmetry enforced via symmetrization (P = 0.5*(P + P.T))
- Positive semidefiniteness enforced via eigenvalue clipping
- Materially negative eigenvalues raise ValueError
- All smoothed covariances verified PSD and symmetric

## Test Results

| Test Suite | Tests | Passed | Failed |
|------------|-------|--------|--------|
| EKF smoother | 9 | 9 | 0 |
| UKF smoother | 9 | 9 | 0 |
| Linear RTS reference | 5 | 5 | 0 |
| **Total Phase 9** | **23** | **23** | **0** |
| Phase 1–7 regression | 735 | 735 | 0 |
| Phase 8 | 53 | 53 | 0 |
| **Grand total** | **811** | **811** | **0** |

## Files Created

- `src/orbitops/estimation/smoothing/__init__.py`
- `src/orbitops/estimation/smoothing/smoothing.py`
- `src/orbitops/estimation/smoothing/ekf_smoother.py`
- `src/orbitops/estimation/smoothing/ukf_smoother.py`
- `tests/ukf/test_linear_rts_reference.py`
- `tests/ukf/test_ekf_smoother.py`
- `tests/ukf/test_ukf_smoother.py`
- `docs/PHASE9_ORBIT_DETERMINATION_SMOOTHING.md`

## Files Modified

- `docs/PHASE8_UNSCENTED_KALMAN_FILTER.md` — Updated test counts
- `src/orbitops/estimation/smoothing/ukf_smoother.py` — Fixed `smooth_result()` to use `getattr()` for object diagnostics; fixed `smooth()` cross-covariance computation
- `src/orbitops/estimation/ukf/unscented_kalman_filter.py` — Added `"epochs"` key to filter result dict required by `smooth_result()`

## Commit

Commit on `phase8-unscented-kalman-filter` branch, preserving all Phase 7-8 commits.

## Acceptance

**Phase 9 is accepted** based on:
- Linear RTS reference validation passing (mandatory gate)
- All 23 Phase 9 smoothing tests passing
- All 735 Phase 1–7 tests preserved with zero regressions
- All 76 UKF tests passing (including smoother tests)
- Ruff checks and formatting passing
- EKF completely preserved and unchanged
- EKF vs UKF comparison executed and reported objectively