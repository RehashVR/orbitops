# Project Scope

## 1. Functional Requirements (MVP)

### 1.1 Astrodynamics & Orbit Propagation
- **FR-1:** Propagate satellite states using the two-body (Keplerian) universal-variable model, SGP4/TLE, and deterministic numerical propagation with composable force models (central gravity, Earth J2 oblateness, atmospheric drag, solar radiation pressure, Sun/Moon third-body gravity) implemented in Phase 4.
- **FR-2:** Convert between Classical Orbital Elements (COE: $a, e, i, \Omega, \omega, \nu$) and Cartesian state vectors ($\mathbf{r}, \mathbf{v}$) in an abstract right-handed inertial frame, and transform explicitly-framed states between TEME, GCRS and ITRS.
- **FR-3:** Support standard time scales (UTC, TAI, TT, UT1) and epoch conversions with leap-second and Earth-orientation handling.

### 1.2 Mission Analysis
- **FR-4:** Compute ground-station access windows (AOS/LOS, max elevation, slant range, azimuths, duration) given a station lat/lon/alt and minimum elevation mask.
- **FR-5:** Compute basic maneuver $\Delta v$ budgets (Hohmann transfer, inclination change, combined plane/altitude change).
- **FR-6:** Generate sub-satellite ground tracks (latitude, longitude, altitude over time) on the WGS-84 ellipsoid.
- **FR-12:** Predict Earth-shadow conditions (sunlight, penumbra, umbra) with ingress/egress event times and regime durations.
- **FR-13:** Detect orbital events (ascending/descending node, perigee, apogee where physically defined) with direction-aware classification.
- **FR-14:** Estimate an osculating GCRS Cartesian state at a reference epoch from ground-station range, range-rate, azimuth and elevation observations using deterministic batch weighted least squares, with covariance and observability diagnostics.

### 1.3 AI-Assisted Operations Layer
- **FR-7:** Accept natural-language mission queries and map them to structured, deterministic astrodynamics tool calls.
- **FR-8:** Present numerical results with units, reference frames, and assumptions explicitly stated.
- **FR-9:** Refuse or flag requests that exceed model fidelity (e.g., high-precision conjunction assessment using two-body propagation).

### 1.4 Interface & Reproducibility
- **FR-10:** Expose core capabilities via a clean CLI and/or local web UI.
- **FR-11:** Export simulation configurations and results (JSON/CSV) for reproducibility.

## 2. Non-Functional Requirements

- **NFR-1 (Determinism):** Identical inputs and configurations must produce bit-identical or machine-precision-identical numerical outputs.
- **NFR-2 (Accuracy):** Numerical propagators must meet defined tolerances against reference tools (see [ENGINEERING_VALIDATION.md](ENGINEERING_VALIDATION.md)).
- **NFR-3 (Modularity):** Astrodynamics core must have zero dependency on AI/LLM libraries.
- **NFR-4 (Testability):** Core physics functions must be unit-tested with automated regression suites.
- **NFR-5 (Safety & Honesty):** No claims of flight qualification or real-time spacecraft commanding.

## 3. MVP Boundaries (In-Scope vs. Out-of-Scope)

| Area | In-Scope (MVP) | Out-of-Scope (Post-MVP) |
| :--- | :--- | :--- |
| **Force Models** | Two-body, SGP4 (WGS-72); numerical propagation with central gravity, J2, drag, SRP and Sun/Moon third-body (Phase 4) | J3+ and higher-order gravity harmonics (EGM2008), operational density models (NRLMSISE-00) |
| **Maneuvers** | Impulsive $\Delta v$ (Hohmann, bi-elliptic, plane change), Lambert targeting, propellant budgeting | Finite-burn/low-thrust optimization |
| **Orbit Determination** | Batch weighted least squares from ground-station range, range-rate, azimuth and elevation, with covariance and observability diagnostics | EKF/UKF, sequential estimation, angles-only IOD, measurement-bias or station-coordinate estimation, optical RA/Dec, GNSS pseudorange |
| **Operations** | Single-satellite analysis, single/multi-station access | Constellation scheduling, automated collision avoidance |
| **Data** | Manual TLE/COE input, local JSON/CSV | Live telemetry ingestion, CCSDS/XTCE parsing, ground-station hardware links |
| **UI** | CLI + lightweight 2D/3D web dashboard | Real-time mission control room displays |

## 4. Future Capabilities

- High-fidelity numerical propagation (Cowell's method with RK45/DOP853, drag, SRP, lunar/solar perturbations).
- Conjunction screening (CDM parsing, probability of collision $P_c$).
- Multi-satellite constellation coverage and revisit-time optimization.
- Sequential estimation (EKF/UKF), smoothing and measurement-bias estimation are post-MVP extensions, deliberately not implemented in Phase 6.
