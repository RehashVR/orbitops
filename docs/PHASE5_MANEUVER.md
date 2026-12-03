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

The solver works in two stages.

1. **Branch-controlled seed.**  The unsigned transfer angle `dnu` is the angle
   between `r1` and `r2` (`0 < dnu < pi`).  The requested branch fixes the
   signed transfer angle: `dnu` for the short way, `2*pi - dnu` for the long
   way.  The classical universal-variable (Battin/Vallado) time-of-flight
   equation

       tof(z) = [ (y/C(z))^(3/2) S(z) + A sqrt(y) ] / sqrt(mu)
       y(z)   = r1 + r2 + A (z S(z) - 1) / sqrt(C(z))
       A      = sin(dnu_signed) sqrt(r1 r2 / (1 - cos(dnu_signed)))

   is solved for the dimensionless Stumpff argument `z`.  The root is
   restricted to `z < 4*pi^2`.  This is the key to branch control:
   multi-revolution solutions live at `z > 4*pi^2` and are therefore
   unreachable, so the seed always belongs to the requested zero-revolution
   arc.

2. **Propagator-consistent polish.**  The seed departure velocity is refined
   with a damped Newton iteration (numerical Jacobian, back-tracking line
   search) on the in-plane components of the propagated miss vector
   `propagate(r1, v1, tof).position - r2`, using the project's two-body
   universal-variable propagator.  The returned `v2` and closure error come
   from that same propagation, so the returned states are mutually consistent
   by construction.  The polish also recovers full precision in the
   ill-conditioned near-180-degree regime.

The departure velocity is represented in the transfer plane as
`v1 = v_r e_r + v_t e_theta`, where `e_r` points to `r1` and `e_theta` is the
normalised component of `r2` perpendicular to `r1` (the short-way transverse
direction).  An exact planar solution has no out-of-plane component.

### Conventions

- `short=True` follows the short way: the signed transfer angle is `+dnu`.
  `short=False` follows the long way: `-(2*pi - dnu)`.
- **Reference normal.** `n = e_r x e_theta`.  The signed swept angle is
  measured about `n`: positive for the short way, negative for the long way.
  The returned `swept_angle_rad` uses this convention.
- Zero-revolution only.  After solving, the propagated arc is sampled and its
  signed swept angle must match the requested branch to `1e-6` rad and have
  magnitude below `2*pi`; otherwise the candidate is rejected.  A request
  that admits only a multi-revolution transfer raises `RuntimeError` rather
  than returning the wrong branch.
- Exact 180-degree transfers are geometrically degenerate (the transfer plane
  is undefined).  A deterministic plane is chosen, the short and long arcs
  coincide, and the Newton stage solves the problem directly.

### Numerical tolerances

- Newton convergence: `_MISS_TOL = 1e-9` km (1 micrometre).
- Endpoint-closure acceptance: `_CLOSURE_TOL_KM = 1e-6` km (1 millimetre).
- Newton iterations: up to `_MAX_NEWTON = 30`.
- Numerical Jacobian step: `_JACOBIAN_STEP = 1e-6` km/s.
- Swept-angle tolerance: `_SWEEP_TOL = 1e-6` rad, measured from 360 samples.
- Near-collinear endpoints rejected: `_COLLINEAR_ANGLE = 1e-12` rad.
- Exact-antipodal detection: `pi - dnu < 1e-9` rad.

These are solver and closure tolerances, not a claim of trajectory accuracy.
The actual observed discrepancy against the independent conic reference is
recorded in §9.

### Singular / unsupported geometries

These raise rather than fabricate velocities:

- Collinear `r1`, `r2` (angle below `_COLLINEAR_ANGLE`).
- Zero/negative time of flight, zero position vectors, non-positive `mu`.
- A requested arc that cannot be realised as a zero-revolution transfer (for
  example, a 180-degree geometry whose time of flight admits only a
  multi-revolution solution) raises `RuntimeError`.
- Extremely short flights close to the parabolic boundary (`y -> 0`) are
  numerically ill-conditioned; when the seed/polish cannot close the endpoint
  to tolerance the solver raises `RuntimeError` instead of returning a state
  that misses the target.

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
`"dop853"` (DOP853 numerical propagator, GCRS).  The DOP853 coast accepts an
optional `force_models` list, e.g. `[CentralGravity(mu), J2()]`; when omitted
it uses central gravity only.  Perturbed force models are rejected with the
two-body coast, which cannot represent them.  For central gravity the two
models agree; the J2-perturbed path is validated against a manual
step-by-step numerical propagation.  The initial-state frame (GCRS) is
preserved throughout.

## 9. Independent validation

Reference answers are computed independently of the code under test:

- **Lambert**: departure and arrival velocities are compared against
  `tests/maneuver/lambert_reference.py`, which constructs a two-body conic from
  its orbital elements and obtains the flight time from Kepler's equation.
  That reference uses neither the Lambert solver nor the propagator, so it is
  genuinely independent.  Cases cover elliptical (short and long way),
  hyperbolic, high eccentricity, inclined, retrograde and near-circular
  geometry, and near-180-degree transfers.  Endpoint closure is additionally
  re-propagated with the project propagator; that is a *consistency/closure*
  check only, not independent algorithm validation, because it reuses the
  propagation engine.  Known-ellipse half-orbit cases recover the input
  semi-major axis and eccentricity; hyperbolic cases give a < 0, e > 1.
- **Transfers**: expected delta-v from vis-viva and the plane-change identity.
  Hohmann raising and lowering are checked to be symmetric.
- **Sequences**: final states and mass budgets are reproduced by a manual
  step-by-step propagation and a manual sequential rocket-equation
  reference; two-body and DOP853 coasts are cross-checked for agreement, and
  the J2-perturbed DOP853 coast is checked against a manual step-by-step
  numerical propagation (with a non-zero drift versus central gravity to
  prove the perturbation is applied).

Recorded accuracies (from the Phase 5 suite): Lambert departure/arrival
velocities agree with the independent conic reference to better than
`1e-9` km/s on well-conditioned cases (typically `1e-11` to `1e-15` km/s),
`1.1e-10` km/s at 179.9999 degrees and `4.0e-8` km/s at 179.999999 degrees;
endpoint closure is below `1e-6` km (1 mm).  Closer than about `1e-8` rad to
exact antipodal the transfer plane is numerically undefined, so the velocity is
not comparable with an arbitrarily oriented reference plane even though the
endpoint still closes.  Transfer delta-v matches analytic references to
relative `1e-9`; sequence final state matches the independent benchmark to
`1e-6` km / `1e-9` km/s.

## 10. Known limitations

- The Lambert solver returns the requested zero-revolution arc only; it does
  not expose or enumerate multi-revolution solutions.  A request that would
  require a multi-revolution branch is rejected, not silently solved.
- The Lambert seed uses the universal-variable formulation, which is
  ill-conditioned very close to the parabolic boundary (`y -> 0`, extremely
  short flights).  Such cases raise `RuntimeError` rather than returning an
  inaccurate state.
- Exact 180-degree transfers are degenerate in plane orientation; a
  deterministic plane is selected.  The speed along that arc is unique for a
  given time of flight.
- The Lambert solver assumes two-body central gravity; perturbed or multi-body
  intercepts are not modelled.
- Combined plane change folds the entire plane change into the departure burn
  (a defensible, standard strategy); an optimal split between the two burns is
  not implemented.
- `execute_sequence` propellant budgeting assumes a per-burn specific impulse
  supplied in each maneuver dict; spacecraft physical-property coupling into the
  FramedState mass is not performed in this phase.
- No finite-burn, low-thrust, or targeting/optimisation capability.