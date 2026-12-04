# System Architecture

## 1. Architectural Philosophy

OrbitOps enforces a strict separation between **deterministic numerical computation** and **probabilistic AI reasoning**:

- **The Physics Engine never calls an LLM.** It is a pure, deterministic library.
- **The AI Layer never performs orbital math.** It translates user intent into validated tool calls, inspects structured outputs, and synthesizes explanations.

## 2. Modular Component Diagram

```text
+-------------------------------------------------------------------+
|                        Presentation Layer                         |
|              CLI (Typer/Click)  |  Web UI (Optional)              |
+---------------------------------+---------------------------------+
                                  |
                                  v
+-------------------------------------------------------------------+
|                      AI Orchestration Layer                       |
|  - Intent & Parameter Extraction                                  |
|  - Tool/Function Calling Router                                   |
|  - Assumption & Fidelity Guardrails                               |
|  - Explanation & Trade-off Synthesis                              |
+---------------------------------+---------------------------------+
                                  | (Validated JSON/Pydantic Schemas)
                                  v
+-------------------------------------------------------------------+
|                     Mission Analysis Services                     |
|  - Ground Track (ITRS -> WGS-84 geodetic conversion)             |
|  - Ground Station Topocentric Geometry (Az/El/Range/Range-rate)  |
|  - Access Windows (AOS/LOS, max elevation, azimuths, duration)   |
|  - Eclipse Prediction (Sunlight / Penumbra / Umbra)              |
|  - Orbital Events (Node crossings, Perigee, Apogee)              |
|  - Mission Result Models with run provenance (JSON-compatible)   |
+---------------------------------+---------------------------------+
                                  |
                                  v
+-------------------------------------------------------------------+
|                      Astrodynamics Core Engine                     |
|  - Orbit Propagators (two-body universal-variable, SGP4)           |
|  - Frame & Time Transformations (TEME / GCRS / ITRS, UTC-TT-UT1)   |
|  - State Conversions (COE <-> Cartesian)                            |
|  - FramedState (frame + epoch + model + provenance metadata)       |
+-------------------------------------------------------------------+
```

## 3. Component Responsibilities

### 3.1 Astrodynamics Core Engine
- Pure numerical functions with explicit units (position [km], velocity [km/s], time [s], gravitational parameter [km^3/s^2], angles [rad]) and reference frames.
- Stateless where possible; all state passed explicitly.
- Zero external network or LLM dependencies.
- **Numerical propagation (Phase 4):** deterministic Cowell-style integration via `scipy.integrate.solve_ivp` (DOP853) in the GCRS frame, with composable force models (central gravity, Earth J2, atmospheric drag, solar radiation pressure, Sun/Moon third-body gravity), explicit integration-failure handling, and full provenance. TEME/ITRS/abstract states are rejected and must be transformed explicitly via the frames API.

### 3.2 Mission Analysis Services
- Composes core astrodynamics functions into mission-level workflows (e.g., propagating over a 24-hour window and computing ground-station passes).
- Validates physical bounds (e.g., eccentricity $0 \le e < 1$ for closed orbits, altitude > Earth radius).
- Attaches metadata (epoch, propagator used, step size, software version) to every result.

### 3.2a Orbit Determination Services (Phase 6)
- `orbitops.estimation` composes the existing propagators, frame transformations and mission ground-station geometry into a deterministic batch weighted least-squares fit.
- Estimates one six-parameter osculating GCRS state at a caller-supplied reference epoch from range, range-rate, azimuth and elevation observations.
- Owns no dynamics or frame mathematics: two-body/DOP853 propagation and all GCRS/ITRS transformations are reused, not reimplemented.
- Returns covariance from the SVD of the weighted Jacobian, observability diagnostics, residuals and full provenance. It does not provide sequential filtering, smoothing, angles-only IOD, bias estimation or outlier rejection.

### 3.3 AI Orchestration Layer
- Receives natural-language prompts from the user.
- Uses structured tool-calling schemas to invoke Mission Analysis Services.
- Enforces guardrails: surfaces model limitations, refuses unsupported flight-ops claims, and never fabricates numerical values.

### 3.4 Presentation Layer
- **CLI:** Primary interface for scripting, batch runs, and developer workflows (Typer, implemented in Phase 2+).
- **Web UI (optional/Phase 4):** Interactive visualization of ground tracks, 3D orbits, and pass timelines.

## 4. Data Flow (Example: Ground-Station Pass Query)

1. **User Input:** *"When is ISS visible from Madrid tonight above 10 degrees?"*
2. **AI Orchestration:** Extracts target (`ISS` / TLE), ground station (`Madrid`, lat/lon/alt), elevation mask (`10 deg`), and time window.
3. **Validation:** Mission Analysis Service validates coordinates, epoch, and TLE format.
4. **Deterministic Execution:** Core Engine propagates the state with an explicitly declared model (two-body universal-variable or SGP4), preserving the input reference frame; frame transforms (TEME/GCRS/ITRS) are applied only through the frames API with explicit epochs.
5. **Ground-Referenced Analysis:** The mission layer converts the propagated state to ITRS geodetic coordinates and projects it onto a station's local ENU basis, computing azimuth, elevation, slant range and range rate.
6. **Structured Output:** Service returns exact AOS/LOS timestamps, max elevation, azimuths, slant range, duration, and a full provenance record covering model, epochs, frame, time scale, sampling, Earth model, IERS quality, TLE age, event tolerance, assumptions and warnings.
7. **AI Synthesis:** AI formats the table and notes SGP4/TLE accuracy limitations.

## 5. Architecture Decision Records

All architectural decisions are documented in `docs/ARCHITECTURE_DECISIONS.md`:

- **ADR-001:** Astropy for time systems & coordinate-frame transformations.
- **ADR-002:** Python `sgp4` for TLE-based SGP4 propagation.
- **ADR-003:** Typer for the initial CLI interface (implementation deferred).
- **ADR-004:** FastAPI deferred until required.
- **ADR-005:** LLM provider selection deferred until AI integration.
- **ADR-006:** Atmospheric drag tolerances deferred until the relevant development phase.
- **ADR-009:** TEME is native to astropy; no custom frame mathematics.
- **ADR-010:** IERS network access disabled for offline reproducibility.
- **ADR-016–ADR-020:** DOP853 numerical propagation and the Phase 4 force models.
- **ADR-021–ADR-023:** Scaled batch least squares, station-fixed measurement geometry, and SVD covariance.

Phase 2 propagators cannot exchange incompatible states without explicit frame and model information: `FramedState` carries the frame, epoch, propagation model and provenance, and frame transformations reject states whose frame label does not match the expected source frame.
