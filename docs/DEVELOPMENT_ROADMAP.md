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

## Phase 4: Mission Analysis Extensions (future)
- Finite-burn and limited-thrust modeling.
- J2 and higher-order gravity field perturbations.
- Station-network scheduling and dynamical opportunity search.
- Constellation and cluster analysis.

## Phase 5: AI Copilot & API Surface (future)
- Provider-agnostic LLM tool-calling layer over the mission services.
- FastAPI HTTP surface with typed request/response schemas.
- Deterministic-to-LLM boundary enforcement tests.