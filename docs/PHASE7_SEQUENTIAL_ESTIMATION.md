# Phase 7: Sequential Orbit Determination with Extended Kalman Filter

## Overview

This phase implements an Extended Kalman Filter (EKF) for sequential orbit determination, building on the Phase 6 release (`bf251cd`). The EKF propagates spacecraft state and covariance between observation epochs, performing measurement prediction and Jacobian linearisation using the existing Phase 6 measurement model, and correcting the estimate using measurement innovations.

All models reuse the existing observation, propagation and frame infrastructure; no measurement or dynamics equations are re-implemented.

## State Vector and Covariance

- **State vector**: `x = [rx, ry, rz, vx, vy, vz]ᵀ` in km and km/s
- **Covariance `P`**: 6×6 matrix in units [km², km²/s, km²/s²]
- **Filter is deterministic**: identical inputs and configurations produce machine-precision-identical outputs

## Process-Noise Configuration

White-acceleration spectral density `Qa` [km²/s³] configures the continuous
white-acceleration noise model:

    Q̇ = A Q + Q Aᵀ + G Qa Gᵀ,   Q(t₀) = 0

where `G = [0; I₃]` selects the velocity components as the noise entry point,
and `A` is the state Jacobian (df/dx). The discrete covariance integrated over
a step `dt` (for constant-velocity dynamics, A = 0) is:

    Qd = [[dt³/3 ⋅ Qa,   dt²/2 ⋅ Qa],
          [dt²/2 ⋅ Qa,   dt     ⋅ Qa]]

Units: Qd entries are [km², km²/s, km²/s²]. Zero-noise option defaults to
`Qd = 0` when `process_noise` is `None`. Positive-semidefinite by construction.

## EKF Algorithm

At each observation epoch, the filter:

1. **Propagates** state and covariance from the previous epoch using integrated variational equations:

   `ẋ = f(x, t)`
   `Ṗ = A(t)P + PA(t)ᵀ + G Qa Gᵀ`, `Φ(t₀) = I₆`

   where `A(t) = ∂f/∂x` is the dynamics Jacobian computed analytically for two-body dynamics
   and via state-scaled finite differences for perturbed force models (J2, drag, SRP, third-body).

2. **Predicts** measurements using the existing topocentric measurement model (`topocentric_frame`, `predict_from_frame`)
3. **Linearises** the measurement model (Jacobian `H = ∂h/∂x`) via scale-aware central finite differences
4. **Computes the innovation**: `y = z - h(x_minus)`
5. **Computes the innovation covariance**: `S = H P_minus Hᵀ + R`
6. **Computes the Kalman gain**: `K = P_minus Hᵀ S⁻¹` (stable solve via `np.linalg.solve`, no explicit inversion)
7. **Corrects the state** using the Joseph form: `P⁺ = (I - KH)P⁻(I - KH)ᵀ + KRKᵀ`
8. **Produces diagnostics**: NIS, NEES (when truth available), chi-square consistency bounds

**Simultaneous measurements**: Observations at the same epoch are stacked into a single update:
- Innovation vectors are concatenated: `y = [y₁; y₂; ...]`
- Jacobians are stacked vertically: `H = [H₁; H₂; ...]`
- Measurement covariance is block-diagonal: `R = diag(R₁, R₂, ...)`
- One Kalman update is performed with `K = P Hᵀ (H P Hᵀ + R)⁻¹`

## Key Implementation Details

- **State-transition matrix Φ**: Integrated via variational equations `Ṗ = A(t)P` alongside the nominal state using DOP853. The propagation map finite differences remain available as an independent validation reference (`state_transition_matrix()` function).
- **Joseph-form covariance update**: Used for numerical stability: `P⁺ = (I-KH)P⁻(I-KH)ᵀ + KRKᵀ`
- **Covariance symmetrization**: `P ← 0.5(P + Pᵀ)` followed by PSD projection (eigenvalue clipping at zero) to remove integration asymmetry and roundoff
- **Innovation diagnostics**: NIS = `yᵀ S⁻¹ y`; consistency bounds from chi-square distribution
- **NEES**: `eᵀ P⁻¹ e` when truth is available; `None` when covariance is singular or non-PSD
- **Observation ordering**: Sorted chronologically; unsorted input documented in result provenance
- **Process noise**: Explicitly configured via `process_noise` dataclass; auto-tuning not supported
- **DOP853 backend**: `NumericalPropagation` supports DOP853 with `CentralGravity`, `J2`, and other force models. A wrapper fix ensures `scipy.integrate.solve_ivp` output is correctly handled when `t_eval` returns a single point.

## API

### `ExtendedKalmanFilter`

```python
from orbitops.estimation import ExtendedKalmanFilter

filter = ExtendedKalmanFilter(
    initial_state=framed_state,
    initial_covariance=P0,
    propagator=TwoBodyPropagation(),
    initial_epoch=Time("2024-01-01"),
    process_noise=process_noise_config,  # optional, None for zero noise
    measurement_noise={"range": 10.0, "range_rate": 0.01},  # optional
)

result = filter.filter(observations)
```

Returns `EKFResult` containing:
- `states_corrected`: Corrected state at each epoch
- `states_predicted`: Predicted state at each epoch (prior to correction)
- `covariances_corrected`: 6×6 corrected covariance at each epoch
- `covariances_predicted`: 6×6 predicted covariance at each epoch
- `diagnostics`: `EKFDiagnostics` for each observation epoch
- `process_noise_config`: The process-noise configuration used

### `EKFDiagnostics` (frozen dataclass)

Attributes per epoch:
- `epoch`: Observation epoch
- `innovation`: Innovation vector `y`
- `innovation_covariance`: Innovation covariance `S`
- `kalman_gain`: Kalman gain `K`
- `normalized_innovation_squared`: NIS value
- `normalized_innovation_covariance_condition`: Condition number of `S`
- `state_prediction`: Predicted state `x_minus`
- `state_correction`: Corrected state `x_plus`
- `covariance_prediction`: Predicted covariance `P_minus`
- `covariance_correction`: Corrected covariance `P⁺`
- `process_noise_contribution`: Process-noise contribution (6×6 zeros when no process noise)
- `large_standardized_residual_ids`: Indices of large residuals
- `filter_converged`: Whether the filter converged

### `EKFResult` (frozen dataclass)

Attributes:
- `initial_state`: Initial GCRS state
- `initial_covariance`: Initial 6×6 covariance
- `epochs`: Observation epochs in chronological order
- `states_corrected`: Corrected states tuple
- `states_predicted`: Predicted states tuple
- `covariances_corrected`: Corrected covariances tuple
- `covariances_predicted`: Predicted covariances tuple
- `diagnostics`: EKFDiagnostics tuple
- `process_noise_config`: Process-noise configuration (or None)
- `noise_assumptions`: Measurement-noise assumptions tuple

### `process_noise` dataclass

```python
from orbitops.estimation.ekf import process_noise

qn = process_noise(Qa=(1e-4, 0, 0, 0, 1e-4, 0, 0, 0, 1e-4))
```

### `state_transition_matrix()`

```python
from orbitops.estimation.ekf import state_transition_matrix

phi = state_transition_matrix(propagator, framed_state, (epoch1, epoch2))
```

Returns dict mapping `epoch_key(epoch)` → 6×6 `numpy.array` Φ.

### Diagnostics functions

- `compute_nis(diagnostics)`: Normalized Innovation Squared
- `compute_nees(estimated_state, true_state, covariance)`: Normalized Estimation Error Squared
- `consistency_bounds(n_scalar, confidence)`: Chi-square bounds for NIS analysis
- `evaluate_nis_consistency(nis, n_scalar, confidence)`: NIS consistency status

## Diagnostics: NIS and Consistency

- **NIS** = `yᵀ S⁻¹ y`: Measures consistency of innovations
- **Consistency bounds**: For `n_scalar` measurements at one epoch, NIS follows χ² distribution with `n_scalar` degrees of freedom
- **Within bounds**: `lower ≤ nis ≤ upper` at specified confidence (default 0.95)
- **NEES**: `eᵀ P⁻¹ e` when truth is available; `None` if covariance is invalid

## API Exports

From `orbitops.estimation`:

```
Observation, BatchLeastSquaresEstimator,
ExtendedKalmanFilter, compute_covariance,
EKFDiagnostics, EKFResult, process_noise, state_transition_matrix
```

From `orbitops.estimation.ekf`:

```
ExtendedKalmanFilter, EKFDiagnostics, EKFResult,
process_noise, state_transition_matrix,
compute_nis, compute_nees, consistency_bounds,
evaluate_nis_consistency
```

## Migration from Phase 6

The EKF reuses all Phase 6 infrastructure:

- **Observation records**, `GroundStation`, topocentric geometry
- **Propagation backends**: `TwoBodyPropagation`, `NumericalPropagation`
- **SVD covariance**: Existing covariance computation
- **Measurement model**: `topocentric_frame`, `predict_from_frame`, `topocentric_measurements`

No new measurement equations or dynamics are implemented. The filter works exclusively in the GCRS frame.

## Diagnostics Output

Example NIS consistency check:

```python
nis = compute_nis(diag)
bounds = consistency_bounds(n_scalar=1, confidence=0.95)
status = evaluate_nis_consistency(nis, n_scalar=1, confidence=0.95)
# status = {"nis": 3.84, "lower_bound": 0.0039, "upper_bound": 5.99, "within_bounds": True, "confidence": 0.95, "degrees_of_freedom": 1}
```

## JSON Serialization

`EKFResult.to_dict()` and `serialize_diagnostics(d)` convert the result to JSON-compatible dicts for storage or transmission.
