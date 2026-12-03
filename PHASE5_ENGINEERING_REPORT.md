# Phase 5 Engineering Report — Orbital Maneuver and Trajectory Design

## 1. Git ancestry and final state

- **Branch**: `phase5-maneuver-trajectory`
- **Phase 4 baseline**: `4c5a881` — "Phase 4: deterministic numerical
  propagation with composable force models"
- **Ancestry**: `4c5a881` (Phase 4) → `dc20ec7` → `35c4a64` → `996379f` →
  `ea158aa` (Phase 3)
- **First Phase 5 delivery**: `ce71c28`, on top of `4c5a881`.
- **This correction**: a new commit on top of `ce71c28`.  `ce71c28` was **not**
  amended and nothing was pushed.
- **Tracked state at the time of the first delivery audit**: `git ls-files`
  contained **zero** tracked files under `src/orbitops/maneuver/` or
  `tests/maneuver/`; the maneuver package was untracked working-tree work.  No
  tracked Phase 1–4 source or test file was modified.

The correction replaces the branch-uncontrolled Lambert solve and adds genuinely
independent Lambert validation, adds perturbed DOP853 coasts to the maneuver
sequence service, and corrects the accuracy terminology in the documentation.

## 2. Lambert implementation methodology

The `ce71c28` Lambert solver used a damped Newton shooting method on the
transfer-plane position residual, seeded by a ladder of transverse/radial
speed guesses.  Audit of that implementation established that it **could not
control the transfer branch**: the ladder only produced a positive transverse
departure, so a `short=False` (long-way) request was answered with a
multi-revolution short-direction orbit.  Concretely, for `r1=(7000,0,0)`,
`r2=(0,7000,0)`, `tof=30000 s`, `short=False`, the returned arc swept
`6.5*pi` instead of `1.5*pi`; and the committed "hyperbolic" test case
(`r=10000`, 60 degrees, `tof=1500 s`, `short=True`) returned the long-way
arc (`-300` degree sweep) that dipped to `r=547 km`, i.e. inside the Earth.
Endpoint re-propagation passed in both cases, which is why the defect was
invisible: the solver found *a* root, not *the requested* root.

Because a single Newton solve cannot guarantee a zero-revolution branch, the
solver was replaced with a branch-controlled formulation:

1. **Universal-variable seed.**  The transfer angle is fixed by the requested
   branch (`+dnu` short, `-(2*pi - dnu)` long, where `dnu` is the unsigned
   angle between `r1` and `r2`).  The Battin/Vallado universal-variable
   time-of-flight equation is solved for the Stumpff argument `z`,
   restricting the root to `z < 4*pi^2`.  Multi-revolution roots live at
   `z > 4*pi^2` and are unrepresentable in this domain, which supplies
   explicit short/long-way and prograde/retrograde branch control.
2. **Propagator-consistent polish.**  The seed is refined by a damped Newton
   iteration on the in-plane position residual evaluated with the project
   two-body universal-variable propagator (numerical Jacobian, back-tracking
   line search).  The returned arrival velocity and closure error come from
   that propagation, so `v1`/`v2` are consistent by construction.
3. **Arc verification.**  The propagated arc is sampled and its signed swept
   angle about `n = e_r x e_theta` must match the requested branch within
   `1e-6` rad and have magnitude below `2*pi`.  Candidates that fail are
   rejected; if none pass, the solver raises `RuntimeError`.

Exact 180-degree transfers are geometrically degenerate (the transfer plane
is undefined); a deterministic plane is selected and the Newton stage solves
them directly.

## 3. Lambert numerical validation

**Independent reference.**  `tests/maneuver/lambert_reference.py` builds a
two-body conic from its orbital elements `(a, e, i, raan, argp)`, evaluates the
Cartesian position and velocity at a true anomaly from the conic equations, and
obtains the flight time from Kepler's equation.  It uses **neither** the
OrbitOps Lambert solver **nor** the OrbitOps propagator.  This is the
independent algorithm comparison.

**Closure check (not independent validation).**  Re-propagating the returned
`v1` with the project propagator and comparing to `r2`/`v2` reuses the
propagation engine and is therefore reported as an endpoint-closure check
only, not as independent algorithm validation.

Recorded discrepancies against the independent conic reference
(`tests/maneuver/test_lambert_independent.py`):

| Case | departure dv (km/s) | arrival dv (km/s) | endpoint closure (km) |
|---|---|---|---|
| Elliptical, short 90 degrees | 1.7e-12 | 1.3e-12 | 2.6e-12 |
| Elliptical, long 240 degrees | 1.6e-12 | 1.4e-12 | 4.2e-11 |
| Elliptical, short 45 / 135 degrees | 1.2e-11 / 2.5e-12 | 4.3e-12 / 3.5e-12 | < 1e-10 |
| High eccentricity e=0.7, short/long | 5.1e-12 / 4.0e-15 | 3.4e-12 / 1.7e-14 | < 1e-10 |
| Hyperbolic, short | 3.3e-15 | 8.0e-15 | 4.1e-12 |
| Hyperbolic, retrograde i=150 deg | 1.8e-15 | 2.0e-15 | 4.6e-12 |
| Retrograde, short/long | 1.4e-15 / 2.0e-15 | 2.2e-15 / 3.3e-14 | < 1e-10 |
| Near-circular | 2.7e-12 | 2.7e-12 | 3.0e-13 |
| Near-180 degrees (179 to 179.99) | <= 2.2e-11 | <= 1.4e-11 | <= 4.5e-10 |

Interpretation of accuracy terms:

- **Solver convergence tolerance**: `_MISS_TOL = 1e-9` km (1 micrometre) on
  the Newton position residual.
- **Endpoint closure error**: the propagated miss distance at `tof`; accepted
  below `_CLOSURE_TOL_KM = 1e-6` km (**1 mm**).  This is not a
  sub-micrometre claim.
- **Independent reference discrepancy**: departure/arrival velocity difference
  against the conic reference, observed at `1e-15` to `1e-11` km/s on
  well-conditioned cases.
- **Actual trajectory accuracy** is limited by the two-body model, not by
  these numerical residuals.

Singular configurations raise: collinear endpoints, zero/negative time of
flight, zero position, and requests that admit only a multi-revolution branch.
No placeholder or fabricated velocities are returned.

**Near-antipodal conditioning.**  Measured departure-velocity discrepancy
against the conic reference is `1.1e-10 km/s` at 179.9999 degrees, `2.9e-11` at
179.99999 degrees and `4.0e-8` at 179.999999 degrees
(`|pi - dnu| = 1.7e-8 rad`), with endpoint closure at `1e-11` to `1e-12 km`.
Closer than about `1e-8 rad` to exact antipodal the transfer plane is
numerically undefined: the solver still closes the endpoint, but the returned
velocity corresponds to its deterministic plane and is not comparable with an
arbitrarily oriented external reference.  Exact 180-degree geometry is treated
as degenerate explicitly.

## 4. Hohmann and bi-elliptic validation

A genuine defect was found and corrected: the **Hohmann orbit-lowering branch
swapped the departure and arrival transfer-ellipse speeds** (it used the
periapsis speed at the apoapsis burn and vice versa), over-reporting the
lowering cost by ~3x. The branch was corrected to
`dv1 = v_circ1 - v_apo`, `dv2 = v_peri - v_circ2`. Hohmann raising and lowering
are now symmetric (both 1.7959142243765247 km/s for 10000↔20000 km).

Bi-elliptic three-impulse costs match the analytic reference to relative 1e-9;
the intermediate-radius-before-both-orbits constraint is enforced.

## 5. RTN and impulsive-maneuver validation

Two genuine defects were found and corrected:

- The `ImpulsiveManeuver` and `apply_impulsive_maneuver` frame-consistency
  checks forced the delta-v *expression* frame ("RTN"/"GCRS") to equal the state
  *reference* frame ("GCRS"/"TEME"/"ITRS"), which made every RTN delta-v
  application raise. The checks were relaxed to enforce the meaningful
  invariant (pre/post states share a reference frame) and the correct GCRS-on-
  non-GCRS-state guard.
- The `DeltaV` model validated magnitude against the GCRS vector norm even for
  RTN delta-v (whose GCRS vector is a zero placeholder), making every RTN
  delta-v construction raise. Magnitude is now validated against the vector in
  the frame it was specified in.

RTN validation (`tests/maneuver/test_frames.py`): unit-length and mutually
orthogonal R/T/N; `R × T = N` right-handedness; normal follows `r × v`; radial
follows `r`; RTN↔GCRS round-trip; radial-component maps along position;
transverse-component perpendicular to position; degenerate states rejected.

Impulsive validation (`tests/maneuver/test_impulses.py`): position continuity;
velocity discontinuity equals the applied delta-v (GCRS and RTN); epoch and
frame preservation; energy and angular-momentum changes match independent
analytic computations; a radial burn changes energy but not angular momentum.

## 6. Maneuver-sequence validation

Genuine defects found and corrected in `execute_sequence`: the coast propagator
default was signature-incompatible with `propagate_two_body`; spacecraft mass
was not carried between burns (a fixed 1000 kg fallback); no dry-mass
enforcement followed the resolver; DOP853 coast was unsupported. The service was
rewritten to support `two_body` and `dop853` coasts, exact burn epochs via
astropy epoch differences, sequential mass depletion with dry-mass enforcement,
and frame preservation.  The DOP853 coast was then extended to accept an
optional `force_models` list (for example J2), with perturbation rejected for
the unperturbed two-body coast.

Validation (`tests/maneuver/test_sequences.py`): the final state matches an
independent manual step-by-step two-body propagation to 1e-6 km / 1e-9 km/s;
total scalar delta-v equals the sum of magnitudes; per-burn masses chain
(`m1.final == m2.initial`); dry-mass limit and chronological-ordering violations
raise; two-body and DOP853 coasts agree for central gravity; and a J2-perturbed
DOP853 coast matches a manual step-by-step numerical reference to
`1e-6` km / `1e-9` km/s while differing from the central-gravity trajectory by
about 15 km over 1500 s (so the perturbation is demonstrably applied).

## 7. Propellant calculations

Ideal rocket equation with explicit km/s→m/s conversion and
`g0 = 9.80665 m/s^2`. Sequential mass depletion and dry-mass enforcement via
`propellant.sequence_budget` and inline in `execute_sequence`.  A genuine defect
was corrected: `sequence_budget` applied the dry-mass limit only to the first
burn, so a violation appearing after the second burn was not raised; the limit
is now enforced after every burn.  Covered by `tests/maneuver/test_propellant.py`
and `test_delta_v.py`.

## 8. Complete test breakdown

**Total: 590 tests, all passing** (`python -m pytest tests/`: 490.97 s).

**Phase 1–4 (unchanged): 447 tests.**

```
tests/core/dynamics/test_atmospheric_drag.py           8
tests/core/dynamics/test_central_gravity.py            5
tests/core/dynamics/test_force_composition.py          4
tests/core/dynamics/test_j2.py                          5
tests/core/dynamics/test_shadow_geometry.py           11
tests/core/dynamics/test_solar_radiation_pressure.py   7
tests/core/dynamics/test_third_body.py                 6
tests/core/test_constants.py                           7
tests/core/test_orbital_elements.py                   12
tests/core/test_orbital_mechanics.py                  51
tests/core/test_state_vectors.py                       9
tests/frames/test_transformations.py                  20
tests/mission/test_access_windows.py                  24
tests/mission/test_eclipse.py                          22
tests/mission/test_eclipse_geometry.py                29
tests/mission/test_ground_station.py                  39
tests/mission/test_ground_track.py                     24
tests/mission/test_orbital_events.py                  28
tests/propagation/test_numerical.py                    8
tests/propagation/test_perturbation_analysis.py        5
tests/propagation/test_sgp4.py                        32
tests/propagation/test_two_body.py                     19
tests/propagation/test_two_body_dop853.py              29
tests/test_state.py                                   10
tests/time/test_time_systems.py                       33
```

**Phase 5 (new in this phase): 143 tests.**

```
tests/maneuver/test_delta_v.py              16   (pre-existing Phase 5)
tests/maneuver/test_propellant.py           11   (pre-existing Phase 5; +1 dry-mass check)
tests/maneuver/test_frames.py               14   (new)
tests/maneuver/test_impulses.py             13   (new)
tests/maneuver/test_lambert.py              20   (new)
tests/maneuver/test_lambert_independent.py  38   (new: independent + zero-rev)
tests/maneuver/test_sequences.py            15   (new, incl. perturbed coast)
tests/maneuver/test_transfers.py            16   (new, incl. plane change)
```

## 9. Ruff results

- `ruff check src/orbitops/ tests/`: All checks passed.
- `ruff format --check src/orbitops/ tests/`: 83 files already formatted.
- Lint debt in the pre-existing Phase 5 test files (unused imports) was cleaned;
  no assertions were weakened and no tests skipped.

## 10. Files in the Phase 5 delivery and this correction

**Source (first delivery):**
- `src/orbitops/maneuver/lambert.py` — Lambert solver.  **Replaced in this
  correction**: the branch-uncontrolled shooting solver was superseded by the
  universal-variable seed plus propagator-consistent polish and arc
  verification.
- `src/orbitops/maneuver/transfers.py` — added `plane_change_transfer` and
  `combined_plane_change_transfer`; fixed Hohmann lowering branch.

**Created (tests):**
- `tests/maneuver/test_lambert.py`, `test_frames.py`, `test_impulses.py`,
  `test_sequences.py`, `test_transfers.py`.
- `tests/maneuver/lambert_reference.py` — independent conic-geometry reference.
- `tests/maneuver/test_lambert_independent.py` — independent velocity
  comparison, zero-revolution arc verification and robustness cases.

**Modified (defect fixes):**
- `src/orbitops/maneuver/models.py` — DeltaV magnitude check for RTN;
  ImpulsiveManeuver frame-consistency semantics.
- `src/orbitops/maneuver/impulses.py` — frame-consistency guard corrected.
- `src/orbitops/maneuver/sequences.py` — rewritten execution service; optional
  perturbed DOP853 coasts (`force_models`).
- `src/orbitops/maneuver/propellant.py` — dry-mass limit enforced after every
  sequence burn, not only the first.
- `tests/maneuver/test_lambert.py` — the hyperbolic test's 1500 s case was
  actually an elliptic short-way transfer (the old solver returned the wrong
  long-way branch); corrected to a genuinely hyperbolic 300 s case.  All other
  Lambert assertions preserved.

**Documentation:**
- `docs/PHASE5_MANEUVER.md` — algorithms, formulation, conventions, tolerances,
  validation, known limitations.
- `PHASE5_ENGINEERING_REPORT.md` — this report.

## 11. Remaining limitations

- The Lambert solver returns the requested zero-revolution arc only; it does
  not enumerate multi-revolution solutions, and rejects requests that admit
  only a multi-revolution branch.
- Very short flights close to the parabolic boundary (`y -> 0`) are
  ill-conditioned; the solver raises `RuntimeError` rather than returning a
  state that misses the target.  In the test geometry (`r=10000 km`,
  60 degrees) convergence was reliable from about 300 s upward.
- Exact 180-degree transfers are degenerate in plane orientation; a
  deterministic plane is selected.
- The combined plane change folds the entire plane change into the departure
  burn; an optimal split between burns is not implemented.
- `execute_sequence` carries mass numerically but does not write it back into
  `FramedState` (no mass field there yet).
- No finite-burn, low-thrust, or optimisation capability.

## 12. Phase 5 acceptance recommendation

**Accept.** All 447 Phase 1–4 tests remain unchanged and passing; 143 Phase 5
tests (102 as committed plus 41 new validation and correction tests) pass;
the Lambert solver now controls the requested zero-revolution branch explicitly
(short/long way verified by sampled swept angle), matches an independent
conic-geometry reference to `1e-15`–`1e-11` km/s on well-conditioned cases, and
closes endpoints to better than 1 mm (`1e-6` km).  The previously reported
"sub-micrometre" wording was incorrect and has been corrected.  Classical
transfers (including the previously missing pure and combined plane change)
match analytic references; the impulsive, RTN, sequence and propellant layers
were audited, their genuine defects corrected, and independently validated.
Ruff check and format are clean.  No Phase 6 work, AI/LLM, MCP, FastAPI or GUI
functionality was introduced.
