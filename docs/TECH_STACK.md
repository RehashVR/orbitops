# Technology Stack

## 1. Core Language & Environment
- **Python 3.12+:** Standard ecosystem for scientific computing, astrodynamics, and AI tooling.
- **Package Management:** `uv` for reproducible environments and lockfiles.

## 2. Astrodynamics & Scientific Computing
- **NumPy:** Numerical computation and linear algebra.
- **Astropy 8.0.3+:** Time systems (UTC, TAI, TT, UT1) and coordinate-frame transformations. Accepted per ADR-001 and ADR-009. Astropy provides native `TEME`, `GCRS` and `ITRS` frames; no custom precession, nutation, Earth-rotation or polar-motion mathematics is implemented in OrbitOps.
- **astropy-iers-data:** Bundled IERS Earth-orientation table. Automatic download is disabled per ADR-010 so that operation and tests do not require network access.
- **Python `sgp4` 2.27+:** TLE-based SGP4/SDP4 propagation. Accepted per ADR-002 and implemented in Phase 2 with the WGS-72 gravity constant.
- *Note:* `poliastro` is unmaintained upstream; avoided as a black-box dependency.
- *Alternative:* **Orekit** (Java via `orekit-jpype`)—industry-grade, but adds JVM complexity to an MVP.

## 2a. Gravity models
| Model | Constant | Used by |
|-------|----------|---------|
| **WGS-72** | `398600.8 km^3/s^2` (via `sgp4.api.WGS72`) | SGP4/SDP4 — the model the SGP4 theory was fitted to. The documented default. |
| **IERS / NASA GSFC** | `398600.4418 km^3/s^2` (`constants.EARTH_MU_KM3_S2`) | The OrbitOps universal-variable two-body propagator. |

These are **not interchangeable**. Each propagator exposes which constant it uses
and never silently substitutes one for the other.

## 3. Data Validation & Serialization
- **Pydantic v2:** Strict schema validation for orbital states, maneuver inputs, and AI tool-call contracts.
- **JSON / CSV:** Human-readable, version-controllable simulation inputs and outputs.

## 3a. Mission Analysis
- **Earth model:** WGS-84 ellipsoid via `astropy.coordinates.EarthLocation`
  (geodetic and geocentric coordinates both available, never conflated).
- **Solar ephemeris:** `astropy.coordinates.get_sun` — built-in, offline, no
  network access.
- **Shadow model:** Conical apparent-disc construction with a selected spherical
  Earth radius and the IAU nominal solar radius. Oblateness not modeled.
- **Result models:** `orbitops.mission.models` dataclasses carrying full
  provenance; each result is convertible to a JSON-compatible dictionary.

## 4. AI Orchestration
- Deferred until Phase 3+ per ADR-005. No LLM provider selected yet; a provider-agnostic interface will be designed when AI integration begins.

## 5. Testing & Code Quality
- **pytest:** Unit, integration, and numerical regression testing.
- **Ruff:** Fast linting and formatting.
- **Hypothesis (optional):** Property-based testing for coordinate/state round-trip conversions.
- **SciPy 1.18.1+ (runtime dependency):** `scipy.integrate.solve_ivp` with DOP853 powers the production numerical propagator (`orbitops.core.propagation.numerical`). Promoted from a development-only benchmark dependency in Phase 4 (ADR-016).

## 5a. Numerical propagation and force models
- **`orbitops.core.dynamics`:** Composable, stateless force models, each returning a GCRS acceleration [km/s^2] with full parameter metadata:
  - Central gravity (point mass).
  - Earth J2 oblateness (second-degree zonal harmonic, ADR-017).
  - Atmospheric drag with a configurable exponential atmosphere (ADR-018).
  - Cannonball solar radiation pressure (ADR-019).
  - Third-body gravity from the Sun and Moon (ADR-020).
- **`orbitops.core.dynamics.shadow_geometry`:** Shared conical shadow geometry and illumination-fraction calculation, used consistently by SRP and the Phase 3 eclipse service.
- **`orbitops.core.dynamics.SpacecraftProperties`:** Validated spacecraft physical model (mass, drag area/coefficient, SRP area/coefficient) shared by drag and SRP.
- **`orbitops.core.propagation.numerical`:** Deterministic numerical propagator (DOP853) with forward/backward propagation, explicit GCRS frame, configurable tolerances and max step, and explicit integration-failure handling (ADR-016).
- **`orbitops.core.propagation.perturbation`:** Trajectory-comparison metrics between force-model configurations.

## 5b. Orbit determination (Phase 6)
- **`orbitops.estimation`:** Deterministic batch weighted least squares over one six-parameter GCRS Cartesian state. Uses `scipy.optimize.least_squares` (trust-region reflective) with a scale-aware central-difference Jacobian; position and velocity are scaled separately (1 km, 1e-3 km/s).
- **NumPy linear algebra:** SVD of the final weighted Jacobian for covariance, rank, singular values and condition number. The normal matrix is never inverted.
- **Reused propagation and frames:** `TwoBodyPropagation` wraps the universal-variable propagator; `NumericalPropagation` wraps DOP853 with an explicitly configured force-model set. All GCRS/ITRS transformations and IERS validity checks come from the existing core layers.
- **No new runtime dependency:** SciPy and NumPy are already runtime dependencies; the estimation layer adds none.

## 6. Visualization & Interface (MVP & Near-Term)
- **CLI:** `Typer` for clean command-line workflows. Accepted per ADR-003 (implementation deferred to Phase 2+).
- **FastAPI:** Deferred until required per ADR-004.
- **Plotting:** `Matplotlib` / `Plotly` for 2D ground tracks and orbital plots.
- **Web UI (Post-MVP / Phase 3):** `FastAPI` backend + lightweight frontend (e.g., `CesiumJS` or `Plotly Dash`).

## 7. Unresolved Technology Decisions

None — all prior open decisions (UD-3 time/frame library, UD-4 LLM provider) are resolved by ADR-001/ADR-005. Atmospheric drag tolerances remain deferred per ADR-006.
