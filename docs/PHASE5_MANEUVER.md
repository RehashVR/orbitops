# Phase 5 — Orbital Maneuver and Trajectory Design

This document records the Phase 5 maneuver and trajectory layer: its
algorithms, mathematical formulation, conventions, numerical tolerances,
independent-validation references and known limitations.

## 1. Scope

Phase 5 implements impulsive maneuver design and low-thrust-free trajectory
analysis for the two-body central-gravity problem:

- Impulsive maneuvers applied to framed Cartesian states.
- RTN (Radial–Transverse–Normal) local-orbital frame transformations.
- Classical transfers: Hohmann, bi-elliptic, pure plane change, combined
  plane change.
- The Lambert boundary-value solver (zero revolution).
- Delta-v budgeting (scalar magnitudes) and propellant budgeting (ideal
  rocket equation).
- A deterministic maneuver-sequence execution service with coast propagation.

Out of scope (unchanged from the project boundary): finite-burn arcs,
low-thrust trajectory optimisation, orbit determination, numerical targeting
beyond Lambert, and any AI/LLM, MCP, FastAPI or GUI integration.

## 2. Module map

```
src/orbitops/maneuver/
    models.py       Data models: DeltaV, ImpulsiveManeuver, ImpulsiveManeuver
                    execution result, OrbitalTransferSolution, PropellantBudget,
                    ManeuverSequence, ManeuverDeltaVBudget.
    frames.py       RTN frame construction and RTN<->GCRS delta-v conversion.
    impulses.py     Impulsive maneuver engine.
    transfers.py    Hohmann, bi-elliptic, pure plane change, combined plane change.
    lambert.py      Lambert boundary-value solver (zero revolution).
    delta_v.py      Scalar delta-v budgeting.
    propellant.py   Ideal-rocket-equation mass budgeting.
    sequences.py    Maneuver-sequence execution service.
```

Unit convention (project-wide): position km, velocity km/s, time s,
acceleration km/s^2, gravitational parameter km^3/s^2, angles rad, mass kg.

## 3. Impulsive maneuver engine

An impulsive (instantaneous) maneuver changes velocity only:

    r_after = r_before
    v_after = v_before + delta_v

The delta-v may be given in GCRS or in RTN components.  An RTN delta-v is
resolved against the *pre-maneuver* state, so the RTN frame is built from the
state immediately before the burn.  Specific-energy and angular-momentum
changes are computed from the pre/post states with the project's
`specific_orbital_energy` and `specific_angular_momentum` helpers.

Frame semantics: `DeltaV.frame` and `ImpulsiveManeuver.frame` record the frame
in which the delta-v was *expressed* ("GCRS" or "RTN").  This is distinct from
the state reference frame ("GCRS", "TEME", "ITRS").  An RTN delta-v applied to
a GCRS state is valid; the pre- and post-maneuver states always share the same
reference frame.

## 4. RTN frame

Built from the pre-maneuver position `r` and velocity `v`:

    R = r / |r|                          (radial)
    h = r x v;  N = h / |h|              (normal)
    T = N x R                            (transverse, completes right-handed triad)

The triad is re-normalised (`N = R x T`) to remove residual non-orthogonality,
guaranteeing an exactly right-handed orthonormal basis.  Conversion uses the
3x3 matrices with the RTN basis as columns (RTN->GCRS) and its transpose
(GCRS->RTN).  Degenerate states are rejected: zero position, zero velocity, or
specific angular momentum below `_H_MIN_MAG_KM2_S = 1e-6` (near-rectilinear or
rectilinear orbits).

## 5. Classical transfers

All transfers assume two-body central gravity, circular initial/final orbits,
impulsive velocity changes, and Isp-free (kinematic) delta-v.

- **Hohmann** (two impulses): transfer ellipse a = (r1+r2)/2.  Departure at the
  transfer apsis at r1, arrival at the apoapsis at r2.  Both raising and
  lowering are supported symmetrically:
  - raising: `dv1 = v_peri - v_circ1`, `dv2 = v_circ2 - v_apo`
  - lowering: `dv1 = v_circ1 - v_apo`, `dv2 = v_peri - v_circ2`
  Transfer time = half the transfer-ellipse period.
- **Bi-elliptic** (three impulses): intermediate apsis radius `rb` strictly
  greater than both r1 and r2.
- **Pure plane change**: single impulse, `dv = 2 v sin(delta_i / 2)` at constant
  speed; `delta_i in (0, pi]`.
- **Combined plane change** (Hohmann + plane change folded into the departure
  burn):
  - `dv1 = sqrt(v_circ1^2 + v_peri^2 - 2 v_circ1 v_peri cos(delta_i))`
  - `dv2 = |v_circ2 - v_apo|` (plain circularisation in the new plane)

## 6. Lambert solver

The solver returns the departure velocity `v1` and arrival velocity `v2` for a
zero-revolution transfer from `r1` to `r2` in time `tof`.

### Method

The departure velocity is decomposed in the transfer plane:

    v1 = v_r * e_r + v_t * e_theta

where `e_r` is the radial unit vector at `r1` and `e_theta` is the transverse
unit vector in the transfer plane (the direction of `r2`'s component
perpendicular to `r1`).  Because `r1` and `r2` span the transfer plane, an exact
solution has no out-of-plane velocity component.

The two unknowns `(v_r, v_t)` are found with a damped Newton iteration on the
two-dimensional residual — the in-plane components of the propagated miss
vector `propagate(r1, v1, tof).position - r2` — with a numerical Jacobian and a
back-tracking line search.  Propagation uses the project's two-body
universal-variable propagator, so the time-of-flight equation, the root-solving
equation and the returned `v1`/`v2` are consistent by construction: the
propagator itself supplies the arrival position, time and velocity.

The initial guess is a ladder of transverse speed scales (0..4 x circular
speed) crossed with a small set of radial components; the best-converging
branch is retained for robustness across elliptical, hyperbolic and retrograde
cases.

### Conventions

- `short=True` is the documented short-way convention; `long=True` the
  long-way convention.  The solver directly finds the velocity that reaches
  `r2` at `tof` for the requested geometry; the short/long flag selects the
  transfer-plane sign for the parameterisation.
- Zero-revolution only.  Multi-revolution requests are out of scope (a separate
  rev parameter is not exposed; the documented solver always returns the
  zero-revolution arc that reaches `r2` at `tof`).

### Numerical tolerances

- Miss-distance convergence: `_MISS_TOL = 1e-6` km.
- Newton iterations: up to `_MAX_NEWTON = 40`.
- Numerical Jacobian step: `_JACOBIAN_STEP = 1e-6` km/s.
- Near-collinear endpoints rejected (`_COLLINEAR_ANGLE = 1e-12` rad).

### Singular / unsupported geometries

These raise rather than fabricate velocities:

- Collinear `r1`, `r2` (angle below `_COLLINEAR_ANGLE`).
- Zero/negative time of flight, zero position vectors.
- A time of flight below the physical minimum for the geometry (best miss
  distance above tolerance) raises `RuntimeError`.

## 7. Delta-v and propellant budgeting

- **Delta-v budgeting** (`delta_v.py`): total, per-maneuver and cumulative
  delta-v are sums of individual maneuver *magnitudes*.  Velocity vectors from
  different epochs are never vector-summed (which would allow cancellation).
- **Propellant** (`propellant.py`): ideal rocket equation
  `dv = Isp g0 ln(m0/mf)`, so `mf = m0 exp(-dv/(Isp g0))`.  Delta-v is
  converted km/s -> m/s explicitly; `g0 = 9.80665 m/s^2`.  A per-burn budget and
  a sequence budget enforce an optional dry-mass lower bound and carry mass
  forward between burns.

## 8. Maneuver-sequence execution

`execute_sequence` runs an ordered list of impulses:

1. Validate the initial GCRS state and `mu`.
2. Validate strictly chronological maneuver epochs.
3. Coast-propagate each arc to the next burn epoch (exact event-time handling,
   no nearest-sample approximation).
4. Apply the impulse; update mass if a propellant model is requested
   (sequential depletion with dry-mass enforcement).
5. Coast to the final analysis epoch.
6. Produce a report (final state, per-maneuver records, total scalar delta-v,
   propellant/mass budgets, transfer time).

Coast models: `"two_body"` (universal-variable two-body propagator) and
`"dop853"` (DOP853 numerical propagator with central gravity, GCRS).  For central
gravity only the two agree; the DOP853 path is intended for future perturbed
coasts.  The initial-state frame (GCRS) is preserved throughout.

## 9. Independent validation

Reference answers are computed independently of the code under test:

- **Lambert**: departure states are re-propagated with the project's
  `propagate_two_body` (universal-variable two-body propagator) and compared to
  `r2`/`v2`.  Known-ellipse half-orbit cases recover the input semi-major axis
  and eccentricity; hyperbolic cases give a < 0, e > 1.  The Lambert function
  never generates its own reference.
- **Transfers**: expected delta-v from vis-viva and the plane-change identity.
  Hohmann raising and lowering are checked to be symmetric.
- **Sequences**: final states and mass budgets are reproduced by a manual
  step-by-step propagation and a manual sequential rocket-equation
  reference; two-body and DOP853 coasts are cross-checked for agreement.

Recorded accuracies (from the Phase 5 suite): independent-propagation position
error below `1e-6` km and velocity error below `1e-6` km/s for all Lambert
transfer cases; transfer delta-v matches analytic references to relative
`1e-9`; sequence final state matches the independent benchmark to `1e-6` km /
`1e-9` km/s.

## 10. Known limitations

- The Lambert solver finds the zero-revolution arc for the requested geometry
  and time of flight; it does not expose or enumerate multi-revolution
  solutions.
- The Lambert solver assumes two-body central gravity; perturbed or multi-body
  intercepts are not modelled.
- Combined plane change folds the entire plane change into the departure burn
  (a defensible, standard strategy); an optimal split between the two burns is
  not implemented.
- `execute_sequence` propellant budgeting assumes a per-burn specific impulse
  supplied in each maneuver dict; spacecraft physical-property coupling into the
  FramedState mass is not performed in this phase.
- No finite-burn, low-thrust, or targeting/optimisation capability.