# Technology Stack

## 1. Core Language & Environment
- **Python 3.12+:** Standard ecosystem for scientific computing, astrodynamics, and AI tooling.
- **Package Management:** `uv` for reproducible environments and lockfiles.

## 2. Astrodynamics & Scientific Computing
- **NumPy:** Numerical computation and linear algebra.
- **Astropy:** Time systems (UTC, TAI, TT). Accepted per ADR-001. Coordinate-frame transformations (GCRS/J2000, ECEF/ITRS) are deferred to Phase 1B; Phase 1A uses an abstract right-handed inertial frame.
- **Python `sgp4`:** TLE-based SGP4 propagation. Accepted per ADR-002 (implementation deferred to Phase 1B+).
- *Note:* `poliastro` is unmaintained upstream; avoided as a black-box dependency.
- *Alternative:* **Orekit** (Java via `orekit-jpype`)—industry-grade, but adds JVM complexity to an MVP.

## 3. Data Validation & Serialization
- **Pydantic v2:** Strict schema validation for orbital states, maneuver inputs, and AI tool-call contracts.
- **JSON / CSV:** Human-readable, version-controllable simulation inputs and outputs.

## 4. AI Orchestration
- Deferred until Phase 3+ per ADR-005. No LLM provider selected yet; a provider-agnostic interface will be designed when AI integration begins.

## 5. Testing & Code Quality
- **pytest:** Unit, integration, and numerical regression testing.
- **Ruff:** Fast linting and formatting.
- **Hypothesis (optional):** Property-based testing for coordinate/state round-trip conversions.

## 6. Visualization & Interface (MVP & Near-Term)
- **CLI:** `Typer` for clean command-line workflows. Accepted per ADR-003 (implementation deferred to Phase 2+).
- **FastAPI:** Deferred until required per ADR-004.
- **Plotting:** `Matplotlib` / `Plotly` for 2D ground tracks and orbital plots.
- **Web UI (Post-MVP / Phase 3):** `FastAPI` backend + lightweight frontend (e.g., `CesiumJS` or `Plotly Dash`).

## 7. Unresolved Technology Decisions

None — all prior open decisions (UD-3 time/frame library, UD-4 LLM provider) are resolved by ADR-001/ADR-005. Atmospheric drag tolerances remain deferred per ADR-006.
