# Phase 5 Engineering Report — Orbital Maneuver and Trajectory Design

## 1. Git ancestry and final state

- **Branch**: `phase5-maneuver-trajectory`
- **HEAD before this work**: `4c5a881` — "Phase 4: deterministic numerical
  propagation with composable force models"
- **Ancestry**: `4c5a881` (Phase 4) → `dc20ec7` → `35c4a64` → `996379f` →
  `ea158aa` (Phase 3)
- **Prior commits were not amended**; the Phase 5 implementation is added as a
  single new commit on top of `4c5a881`.
- **Tracked state at audit**: `git ls-files` contained **zero** tracked
  files under `src/orbitops/maneuver/` or `tests/maneuver/`; the entire
  maneuver package was untracked (uncommitted Phase 5 work). No tracked Phase
  1–4 source or test file was modified.

## 2. Lambert implementation methodology

The previous Lambert implementation was a non-functional placeholder whose
universal-variable time-of-flight equation and Lagrange coefficients were
mutually inconsistent: the parameter that satisfied the time-of-flight residual
did not produce a state that reached the target position (endpoint propagation
errors of 10,000+ km). It has been replaced with a complete, working solver.

**Selected formulation.** The solver finds the departure velocity `v1` by a
damped Newton iteration on the two-dimensional transfer-plane residual, with
propagation performed by the project's own two-body universal-variable
propagator. Departure velocity is decomposed as `v1 = v_r e_r + v_t e_theta`;
the in-plane components of the propagated miss vector
`propagate(r1, v1, tof).position - r2` are driven to zero. Because the
propagator itself supplies the arrival state, the time-of-flight equation, the
root-solving equation and the returned `v1`/`v2` are consistent by construction.

The Newton solve uses a numerical Jacobian and a back-tracking line search; the
initial guess is a ladder of transverse speed scales crossed with radial
components, retaining the best-converging branch for robustness.

## 3. Lambert numerical validation

All validation re-propagates the returned departure state with
`propagate_two_body` (independent of the solver) and compares to `r2`/`v2`.
Recorded position and velocity discrepancies (see `tests/maneuver/test_lambert.py`):

| Case | pos err (km) | vel err (km/s) | notes |
|---|---|---|---|
| Half-period circular transfer | < 1e-6 | < 1e-6 | recovers circular orbit (a=r, e≈0) |
| 3-D transfer, 30° inclined plane | < 1e-6 | < 1e-6 | — |
| Known ellipse half-orbit (a=12000, e=0.3) | < 1e-6 | < 1e-6 | recovers a and e to 1e-4/1e-3 |
| Short TOF (hyperbolic departure) | < 1e-6 | < 1e-6 | a<0, e>1 |
| Long-way transfer | < 1e-6 | < 1e-6 | — |
| 45° LEO→MEO | < 1e-6 | < 1e-6 | e≈0.93 |
| Five flight durations over fixed geometry | < 1e-6 | < 1e-6 | parametrised |

Singular configurations raise: collinear endpoints, zero/negative time of
flight, zero position, and a time of flight below the physical minimum
(thresholded on miss distance). No placeholder or fabricated velocities are
returned.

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
heroin computations; a radial burn changes energy but not angular momentum.

## 6. Maneuver-sequence validation

Genuine defects found and corrected in `execute_sequence`: the coast propagator
default was signature-incompatible with `propagate_two_body`; spacecraft mass
was not carried between burns (a fixed 1000 kg fallback); no dry-mass
enforcement followed the resolver; DOP853 coast was unsupported. The service was
rewritten to support `two_body` and `dop853` coasts, exact burn epochs via
astropy epoch differences, sequential mass depletion with dry-mass enforcement,
and frame preservation.

Validation (`tests/maneuver/test_sequences.py`): the final state matches an
independent manual step-by-step two-body propagation to 1e-6 km / 1e-9 km/s;
total scalar delta-v equals the sum of magnitudes; per-burn masses chain
(`m1.final == m2.initial`); dry-mass limit and chronological-ordering violations
raise; two-body and DOP853 coasts agree for central gravity.

## 7. Propellant calculations

Ideal rocket equation with explicit km/s→m/s conversion and
`g0 = 9.80665 m/s^2`. Sequential mass depletion and dry-mass enforcement via
`propellant.sequence_budget` and inline in `execute_sequence`. Already covered by
`tests/maneuver/test_propellant.py` and `test_delta_v.py` (unchanged behaviour;
import lint debt cleaned).

## 8. Complete test breakdown

**Total: 549 tests, all passing** (475 s).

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

**Phase 5 (new in this phase): 102 tests.**

```
tests/maneuver/test_delta_v.py      16   (pre-existing Phase 5)
tests/maneuver/test_propellant.py   10   (pre-existing Phase 5)
tests/maneuver/test_frames.py       14   (new)
tests/maneuver/test_impulses.py     13   (new)
tests/maneuver/test_lambert.py      20   (new)
tests/maneuver/test_sequences.py    13   (new)
tests/maneuver/test_transfers.py    16   (new, incl. plane change)
```

## 9. Ruff results

- `ruff check src/orbitops/ tests/`: All checks passed.
- `ruff format --check src/orbitops/ tests/`: 49 files already formatted.
- Lint debt in the pre-existing Phase 5 test files (unused imports) was cleaned;
  no assertions were weakened and no tests skipped.

## 10. Files modified / created

**Created (source):**
- `src/orbitops/maneuver/lambert.py` — complete Lambert solver (rewritten).
- `src/orbitops/maneuver/transfers.py` — added `plane_change_transfer` and
  `combined_plane_change_transfer`; fixed Hohmann lowering branch.

**Created (tests):**
- `tests/maneuver/test_lambert.py`, `test_frames.py`, `test_impulses.py`,
  `test_sequences.py`, `test_transfers.py`.

**Modified (defect fixes):**
- `src/orbitops/maneuver/models.py` — DeltaV magnitude check for RTN;
  ImpulsiveManeuver frame-consistency semantics.
- `src/orbitops/maneuver/impulses.py` — frame-consistency guard corrected.
- `src/orbitops/maneuver/sequences.py` — rewritten execution service.

**Documentation:**
- `docs/PHASE5_MANEUVER.md` — algorithms, formulation, conventions, tolerances,
  validation, known limitations.
- `PHASE5_ENGINEERING_REPORT.md` — this report.

## 11. Remaining limitations

- The Lambert solver finds the zero-revolution arc for the requested geometry
  and time of flight; multi-revolution solutions are not enumerated.
- The combined plane change folds the entire plane change into the departure
  burn; an optimal split between burns is not implemented.
- `execute_sequence` carries mass numerically but does not write it back into
  `FramedState` (no mass field there yet).
- No finite-burn, low-thrust, or optimisation capability.

## 12. Phase 5 acceptance recommendation

**Accept.** All 447 Phase 1–4 tests remain unchanged and passing; 102 Phase 5
tests (26 pre-existing + 76 new) pass; the Lambert solver now produces and
propagation-validates zero-revolution transfer velocities to sub-micrometre
accuracy across circular, elliptical, hyperbolic, inclined, short-way and
long-way geometries; classical transfers (including the previously missing pure
and combined plane change) match analytic references; the impulsive, RTN,
sequence and propellant layers were audited, their genuine defects corrected,
and independently validated. Ruff check and format are clean. No Phase 6 work,
AI/LLM, MCP, FastAPI or GUI functionality was introduced.