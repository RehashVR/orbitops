# Development Roadmap

This roadmap is structured into incremental phases so an aerospace engineering student can deliver a working, validated system at each stage.

## Phase 1: Deterministic Astrodynamics Core — COMPLETE (79 tests)
**Goal:** Build and validate the pure numerical engine with zero AI dependencies.

- **Deliverables (accepted):**
  - Earth constants, Classical Orbital Elements, Cartesian state vectors.
  - State conversions (COE $\leftrightarrow$ Cartesian) with singularity-safe auxiliaries.
  - Automated `pytest` suite.
- **Completion Criteria (met):**
  - All state conversion round-trips accurate to $< 10^{-10}$ relative error.
  - Numerical stability near circular/equatorial singularities verified.

## Phase 2: Orbit Propagation and Reference Frames — COMPLETE (222 tests)
- **Deliverables:**
  - Two-body universal-variable propagator (elliptic, parabolic, hyperbolic).
  - SGP4/TLE propagation (WGS-72) with validation against published vectors.
  - Time systems (UTC, TAI, TT, UT1) with split Julian Date handling.
  - Frame transformations (TEME, GCRS, ITRS) via astropy, position and velocity.
  - IERS validity enforcement (out-of-coverage epochs rejected, never extrapolated).
  - Independent DOP853 integration benchmark.
- **Completion Criteria:**
  - Energy, angular-momentum and eccentricity-vector conservation to $< 10^{-9}$ relative.
  - Frame round-trips to $< 10^{-8}$ km.
  - Full Phase 1A regression suite still passing.

## Phase 3: Mission Analysis Services — COMPLETE (348 tests)
- **Deliverables:**
  - `mission/models.py` — result models with full provenance (frame, epoch,
    model, sampling, Earth model, IERS quality, TLE age, assumptions, warnings).
  - `mission/ground_track.py` — sub-satellite ground tracks on the WGS-84
    ellipsoid, with explicit geodetic-vs-geocentric distinction and documented
    longitude normalisation.
  - `mission/ground_station.py` — station model and topocentric azimuth,
    elevation, slant range and range rate in an explicit ENU basis.
  - `mission/access_windows.py` — AOS/LOS with maximum elevation, range and
    azimuths, refined by bisection with a documented event tolerance.
  - `mission/eclipse.py` — conical shadow model (sunlight, penumbra, umbra)
    using astropy's built-in solar ephemeris, with margin-based event refinement.
  - `mission/orbital_events.py` — ascending/descending node, perigee and
    apogee detection with direction-aware classification.
  - 126 mission-analysis tests, including independent geometric references.
- **Completion Criteria:**
  - Ground-referenced results use ITRS; abstract Phase 1A states are rejected.
  - Multiple passes, boundary-active passes, zero-access and short-pass cases
    are all covered.
  - Full Phase 1A and Phase 2 suites still passing unchanged.

## Phase 4: Perturbed Orbital Dynamics �?" COMPLETE
- **Deliverables:**
  - `orbitops.core.dynamics` �?" composable force models: central gravity, Earth J2
    oblateness, atmospheric drag (configurable exponential atmosphere), cannonball
    solar radiation pressure, and third-body gravity (Sun/Moon).
  - `orbitops.core.propagation.numerical` �?" deterministic numerical propagator
    using ``scipy.integrate.solve_ivp`` with DOP853, forward and backward
    propagation, explicit GCRS frame, configurable tolerances and max step.
  - `orbitops.core.propagation.perturbation` �?" trajectory comparison metrics
    (position/velocity, classical elements, energy, angular momentum).
  - `orbitops.core.dynamics.SpacecraftProperties` �?" validated physical model
    shared by drag and SRP.
  - ``orbitops.core.dynamics.shadow_geometry`` �?" shared conical shadow and
    illumination-fraction calculation used consistently by SRP and eclipse.
  - SciPy promoted to a runtime dependency (``pyproject.toml``, ``uv.lock``).
- **Completion Criteria:**
  - All force models independently validated against independent analytical
    references.
  - Numerical central-gravity propagation matches the universal-variable
    two-body propagator; forward/backward round-trip verified.
  - J2 secular RAAN and argument-of-perigee drift match analytical predictions.
  - Drag produces orbital energy loss; SRP points away from the Sun with
    inverse-square scaling; third-body uses the differential (tidal) form.
  - Full Phase 1–3 regression suite (388 tests) still passing unchanged.

## Phase 5: Orbital Maneuver and Trajectory Design — COMPLETE
- **Deliverables:**
  - Impulsive maneuver engine with RTN frame transformations.
  - Hohmann, bi-elliptic, pure plane-change and combined plane-change transfers.
  - Zero-revolution Lambert boundary-value solver with propagator-consistent
    Newton polish.
  - Delta-v and ideal-rocket propellant budgeting; maneuver-sequence execution.
- **Completion Criteria (met):**
  - Transfer geometry and delta-v validated against independent analytical
    references.
  - Lambert arcs verified against the existing two-body propagator; branch
    selection is swept-angle checked.
  - Full Phase 1–4 regression suite still passing unchanged.

## Phase 6: Deterministic Batch Orbit Determination - COMPLETE (98 tests)
- **Deliverables:**
  - `orbitops.estimation` observation record with preserved epoch, station,
    type, value, sigma, units and provenance.
  - Ground-station range, closing range-rate, azimuth and geometric elevation
    measurement models built on the existing frames and mission geometry.
  - Two-body and DOP853 propagation backends with fixed force models.
  - Scaled batch weighted least squares over the six Cartesian GCRS state
    components, with configurable tolerances.
  - SVD covariance, observability diagnostics, structured warnings and a
    JSON-compatible result object.
  - 98 Phase 6 tests, including independent measurement references, recovery
    across orbit regimes and channel combinations, seeded Monte Carlo,
    covariance/rank checks and propagation-model comparisons.
- **Completion Criteria (met):**
  - Noise-free recovery from range, range-rate, angles and combined data.
  - Seeded-noise estimates consistent with the reported covariance.
  - Rank-deficient and poorly conditioned geometries reported without a
    fabricated covariance.
  - Two-body and DOP853 central-gravity estimates agree; different physics is
    never required to produce identical estimates.
  - Full Phase 1–5 regression suite still passing unchanged.

## Phase 7: Mission Analysis Extensions (future)
- Finite-burn and limited-thrust modeling.
- J3 and higher-order gravity field perturbations.
- Station-network scheduling and dynamical opportunity search.
- Constellation and cluster analysis.

## Phase 8: AI Copilot & API Surface (future)
- Provider-agnostic LLM tool-calling layer over the mission services.
- FastAPI HTTP surface with typed request/response schemas.
- Deterministic-to-LLM boundary enforcement tests.