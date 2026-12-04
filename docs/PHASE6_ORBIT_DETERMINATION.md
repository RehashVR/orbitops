# Phase 6 — Deterministic Batch Orbit Determination

This document records the Phase 6 batch orbit-determination layer: its data
model, measurement geometry, propagation use, estimator, covariance, diagnostics,
validation approach and limitations.

Phase 6 estimates one osculating Cartesian **GCRS** state
`[x, y, z, vx, vy, vz]` at a caller-supplied reference epoch from ground-station
range, range-rate, azimuth and elevation observations. It is a single
deterministic batch weighted least-squares fit; it is not a sequential filter,
smoother or initial-orbit-determination method.

## 1. Scope and module map

In scope:

- Range, closing range-rate, azimuth and elevation observations from one or
  more ground stations at one or more epochs.
- Multiple measurement types at the same epoch and station, and multiple
  stations at the same epoch.
- A six-parameter GCRS state at a caller-supplied reference epoch, with
  observations before and after that epoch.
- Two-body universal-variable propagation and DOP853 propagation with an
  explicitly configured, fixed force-model set.
- Weighted least squares, SVD-based covariance, observability diagnostics and
  structured warnings.

Out of scope, deliberately:

- EKF/UKF, sequential estimation, RTS smoothing and process-noise models.
- Angles-only or Gibbs/Gauss initial orbit determination.
- Optical right ascension/declination, GNSS pseudorange, inter-satellite
  ranging.
- Estimation of measurement biases, station coordinates, drag or SRP
  coefficients, atmospheric delay or clock bias.
- Cross-channel and cross-epoch measurement correlation.
- SGP4/TLE mean elements as a Cartesian propagator.
- Any AI/LLM, MCP, FastAPI or GUI integration.

```
src/orbitops/estimation/
    observations.py  Observation record, validation, residual convention.
    measurement.py   Station frame in GCRS and topocentric predictions.
    propagation.py   TwoBodyPropagation and NumericalPropagation wrappers.
    estimation.py    ResidualEvaluator, SVD covariance, batch estimator.
    results.py       ResidualRecord, diagnostics and result serialization.
    __init__.py      Public API.
```

Project units: position km, velocity km/s, time s, gravitational parameter
km^3/s^2, angles rad.

## 2. Observation model

One `Observation` is one scalar measurement:

| Field | Meaning |
|---|---|
| `observation_id` | Caller identifier, unique within the data set. |
| `epoch` | Scalar astropy `Time`, any supported scale; preserved, never relabelled. |
| `station` | Existing `orbitops.mission.ground_station.GroundStation`. |
| `measurement_type` | `range`, `range_rate`, `azimuth` or `elevation`. |
| `value` | Observed value in the canonical unit of the type. |
| `sigma` | Standard deviation, finite and strictly positive, same unit as `value`. |
| `provenance` | Free-text source description. |

Validation rejects a non-`Time` epoch, a non-scalar or non-finite epoch, a
non-`GroundStation` station, an unknown measurement type, a non-finite value,
a non-positive or non-finite sigma, a non-positive range, an azimuth outside
`[0, 2*pi)`, and an elevation outside `[-pi/2, pi/2]`. Observation identifiers
must be unique. The epoch's `Time` object is stored unchanged, so its scale and
two-part Julian date are not degraded to a formatted string.

`Observation.to_dict()` reports the identifier, epoch, time scale, station,
type, value, sigma, canonical unit and provenance. This keeps the record
self-describing without inventing a second unit convention.

### 2.1 Units and sign conventions

| Type | Unit | Convention |
|---|---|---|
| `range` | km | Geometric station-to-spacecraft slant range. |
| `range_rate` | km/s | Closing rate, **positive when the range decreases**. |
| `azimuth` | rad | East of true north: 0 = N, pi/2 = E, pi = S, 3pi/2 = W. |
| `elevation` | rad | Geometric angle above the local horizon. |

These match the existing mission-layer topocentric conventions (ADR-007,
ADR-012). No new angle or range-rate convention is introduced.

### 2.2 Measurement-error assumptions

Measurement errors are independent, zero-mean and Gaussian with the supplied
standard deviations. Cross-channel correlation (for example range/range-rate
covariance from one tracking solution) and cross-epoch correlation are not
represented. This assumption is recorded in every result's
`noise_assumptions`; callers must not assume that correlated data are handled.

## 3. Measurement geometry

Let `r_s` and `v_s` be the station position and inertial velocity in GCRS, and
`r` and `v` the spacecraft state at the same epoch. The line of sight and
relative velocity are

```
rho    = r - r_s
v_rel  = v - v_s
range  = |rho|
```

so the closing rate is

```
range_rate = -d|rho|/dt = -(rho . v_rel) / |rho|
```

The station is fixed in ITRS. Its GCRS position and inertial velocity are
obtained from the existing astropy-backed `ITRS -> GCRS` transformation by
transforming the station's ITRS position with **zero ITRS velocity**; the
resulting GCRS velocity is the Earth-rotation velocity of the station. The
local East-North-Up axes are transformed by the same path: each ITRS offset
point is transformed and differenced with the station point, then normalised.
No precession, nutation, Earth-rotation or polar-motion equation is
implemented locally, and GCRS/ITRS/TEME frames are never mixed.

Azimuth and elevation are projections onto the transformed ENU basis:

```
east  = e_hat . rho
north = n_hat . rho
up    = u_hat . rho
azimuth   = atan2(east, north)  mod 2*pi
elevation = atan2(up, hypot(east, north))
```

Elevation is geometric; no atmospheric refraction is applied. A spacecraft
coincident with the station is rejected as invalid geometry.

The station frame depends only on the station and the observation epoch, not on
the candidate spacecraft state. It is therefore built once per station/epoch
pair when the estimator is constructed and reused for every residual
evaluation. This is a performance choice; it does not change the model.

### 3.1 Residual convention

Every residual is **predicted minus observed**. Azimuth residuals are wrapped
to `[-pi, pi)` so a prediction near 0 and an observation near 2*pi produce a
small residual rather than a spurious full turn. All other types use the plain
difference.

## 4. Propagation

The estimator owns no dynamics. `TwoBodyPropagation` wraps the existing
universal-variable propagator and `NumericalPropagation` wraps the existing
DOP853 propagator with an explicitly supplied force-model list and numerical
settings. Both:

- require a GCRS initial state;
- propagate to the exact observation epochs (no nearest-sample interpolation);
- propagate once per distinct epoch within a residual evaluation, sharing the
  result across all observations at that epoch;
- report propagation failure explicitly (`PropagationError`, surfaced as
  `EstimationError`) instead of silently substituting a previous state;
- record their model name and full force-model configuration in the result.

Forward and backward epochs are both supported. DOP853 groups epochs by
direction and integrates to the furthest requested epoch, requesting exact
output epochs. Force models are fixed for the whole run; no force-model
parameter is estimated. SGP4 is not a backend because a TLE mean-element state
is not an osculating Cartesian state and must never be relabelled as one.

## 5. Estimator

The cost is ordinary weighted least squares:

```
minimize  sum_i ( (predicted_i - observed_i) / sigma_i )^2
```

The six parameters are `[x, y, z, vx, vy, vz]` at the reference epoch. The
solve uses `scipy.optimize.least_squares` with the trust-region reflective
(`trf`) method and a caller-supplied initial state.

- **Scaling.** Position parameters use a scale of 1 km and velocity parameters
  1e-3 km/s by default. The optimizer works in scaled coordinates, so position
  and velocity are numerically comparable; the scales are recorded in the
  result.
- **Numerical Jacobian.** Central differences are taken in scaled space with a
  relative step of 1e-6 by default. The physical step is
  `rel_step * max(|scaled_i|, 1) * scale_i`, so position and velocity never
  share an increment and no unit conversion is hidden in the step. For a
  7000 km position the default step is 7 m; for a 7.5 km/s velocity it is
  7.5e-6 km/s. A step that is too small is dominated by integration round-off;
  a step that is too large is dominated by truncation. The central difference
  removes most second-order truncation error.
- **Tolerances.** `ftol`, `xtol` and `gtol` default to 1e-10. `max_iterations`
  bounds the solver's residual-evaluation budget (SciPy `max_nfev`, default
  200); SciPy has no separate iteration cap, so this name is documented rather
  than pretending otherwise. The result reports both `nfev` and the number of
  Jacobian evaluations as `iterations`.
- **Outcome.** On convergence the final Jacobian is used for covariance. On
  non-convergence the result is still returned, with `converged=False`, no
  covariance, and an explicit `nonconvergent` warning. Hard failures raise
  `EstimationError`.

SciPy's trust-region solver factorises the Jacobian with QR internally;
OrbitOps does not solve the normal equations. The only normal-equation-like
expression is the SVD-based covariance in Section 6, which also avoids
inverting `J^T J`.

No observation is discarded or modified during the fit. A large standardized
residual is reported and flagged, never trimmed.

## 6. Covariance

Let `J` be the `(m, 6)` Jacobian of weighted residuals with respect to the
scaled parameters, and `D = diag(scale_i)` the physical-to-scaled matrix. The
SVD is

```
J = U S V^T
C_scaled = V diag(1 / s_i^2) V^T
C = D C_scaled D
```

The normal matrix `J^T J` is never inverted. The reported covariance preserves
position-velocity cross terms and is symmetrised after the scaling.

- Rank is the number of singular values above
  `max(m, n) * eps * s_max`. Rank below 6 means the six-parameter state is not
  observable from the data; no covariance is fabricated.
- The condition number is `s_max / s_min`; a value above 1e10 raises a
  `poor_conditioning` warning.
- The covariance is checked for positive semidefiniteness; a non-PSD result is
  withheld rather than reported.
- Units are km^2, km^2/s and km^2/s^2 in the parameter order
  `[x, y, z, vx, vy, vz]`.

The covariance is conditional on the configured dynamics, the stated
independent Gaussian noise, fixed station coordinates and fixed force-model
parameters. It is not an independent accuracy claim against truth condensed
from unmodelled biases, integration error or model error.

## 7. Diagnostics and warnings

Each result reports:

- observation count and scalar measurement count (one per record);
- six parameters, final weighted-residual norm, chi-square, degrees of freedom
  (`n - 6`) and reduced chi-square;
- RMS residual by measurement type and every standardized residual;
- maximum absolute standardized residual and the IDs above 5 sigma;
- Jacobian rank, all singular values, condition number and covariance
  availability;
- solver status, convergence flag, function and Jacobian evaluations;
- propagation model, force-model configuration, station definitions, IERS
  quality per epoch, numerical tolerances and assumptions.

Warnings are emitted for non-convergence, rank deficiency, poor conditioning,
unavailable covariance, fewer than three distinct epochs, fewer than two
measurement types, an arc shorter than 120 s, a reduced chi-square above 10
(residuals inconsistent with the stated noise), large standardized residuals,
predicted IERS data, and an unavailable reference-epoch IERS record. Warnings
never remove or alter data. Propagation failure and unavailable IERS data at an
observation epoch are hard errors rather than warnings: no valid residual or
estimate exists for those cases, so a warning-bearing result would imply a
usability that is not there. An unavailable *reference-epoch* IERS record is only
a warning because observation epochs still drive the geometry.

## 8. Time, Earth orientation and frames

The estimated state and its covariance are explicitly GCRS. Observation epochs
remain astropy `Time` objects with their original scale; the estimator never
substitutes UTC for UT1 and never relabels one frame as another.

Earth-orientation validity is checked before any fit:

- An observation epoch outside the installed IERS table's coverage raises
  `EstimationError` at construction; the GCRS -> ITRS geometry cannot be
  supported there.
- A predicted (rather than definitive) observation epoch is accepted and
  flagged with `iers_predicted`.
- An unavailable reference-epoch record is flagged with
  `iers_unavailable_reference_epoch`; observation epochs still drive the
  geometry.

Frame transformations and UT1 handling remain in the Phase 2 frames/time layer
(ADR-001, ADR-010, ADR-011). No new transformation mathematics is implemented
in the estimation package.

## 9. Result object

`OrbitDeterminationResult` contains the estimated GCRS state and reference
epoch; the 6x6 covariance or `None`; every residual record; the initial and
final states; solver status, convergence flag, iterations and evaluations;
weighted-residual statistics; observability diagnostics; propagation and
force-model configuration; noise assumptions; station definitions; per-epoch
IERS quality; numerical tolerances; warnings and assumptions. `to_dict()`
returns a JSON-compatible structure; only local computation is used, with no
database or cloud dependency.

The same inputs, initial state and configuration produce the same estimate and
statistics. There is no random component in the estimator; random test data
are generated with explicit seeds.

## 10. Validation

The Phase 6 suite contains 98 tests. Key strategies:

- **Independent measurement references.** Synthetic measurements are generated
  through a separate path: GCRS station states from `ITRS -> GCRS`, direct
  GCRS line-of-sight range and closing rate, and ENU projections of the ITRS
  line of sight. The estimation measurement model is not used to generate its
  own truth.
- **Known geometry.** Azimuth quadrants, an overhead elevation, horizontal and
  below-horizon elevations, a co-rotating spacecraft with zero range rate, and
  closing/receding sign checks.
- **Branch cut.** Azimuth residuals are checked across 0/2*pi in both
  directions.
- **Recovery.** Circular, eccentric and inclined orbits; one station and
  multiple stations; range only, range-rate only, angles only, and all four
  types combined; small and large initial errors; noise-free recovery; seeded
  Gaussian noise with a Mahalanobis gate and reduced chi-square check;
  forward-only and backward-only arcs.
- **Determinism.** Repeated fits of the same observations are identical; a
  four-seed deterministic Monte Carlo checks individual and mean errors against
  the reported covariance.
- **Covariance.** Identity-Jacobian scaling, rank deficiency, condition number,
  symmetry, positive semidefiniteness, position-velocity cross terms and
  unavailable-covariance paths.
- **Propagation.** Two-body and DOP853 central gravity agree when the physics
  is identical; a deterministic radial perturbation is recovered when it is in
  the model and produces a much larger weighted residual when fitted with
  two-body dynamics. Different physics is never required to give identical
  estimates.
- **Failure handling.** Propagation failure, non-GCRS states, mismatched
  reference epochs, invalid settings, conflicting station definitions,
  duplicate observation IDs and out-of-coverage IERS epochs are rejected.

## 11. Known limitations

- Only range, range-rate, azimuth and elevation from fixed ground stations are
  supported; no optical, GNSS, inter-satellite or bias parameters.
- Measurement errors are independent; cross-channel correlation is not
  modelled.
- Elevation is geometric and excludes refraction; no atmospheric delay or clock
  bias is modelled.
- Station coordinates and force-model parameters are fixed, not estimated.
- The covariance is conditional and cannot capture unmodelled dynamics,
  measurement biases or correlation.
- The numerical Jacobian is sensitive to the finite-difference step; the
  default is documented and configurable, but extreme scaling may require
  tuning.
- IERS coverage is finite; epochs outside the installed table are rejected.
- DOP853 fits are materially slower than two-body fits, especially with
  expensive force models such as J2, which performs an Earth-orientation
  transformation per evaluation.
- No outlier rejection, no sequential update and no smoothing are provided by
  design.
