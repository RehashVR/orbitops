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
|  - Access / Visibility Calculator                                 |
|  - Maneuver & Delta-V Planner                                     |
|  - Ground-Track & Eclipse Generator                               |
|  - Run Provenance & Export (JSON/CSV)                             |
+---------------------------------+---------------------------------+
                                  |
                                  v
+-------------------------------------------------------------------+
|                     Astrodynamics Core Engine                     |
|  - Orbit Propagators (Keplerian; J2/SGP4 deferred to Phase 1B)       |
|  - Frame & Time Transformations (abstract inertial frame, UTC/TT)    |
|  - State Conversions (COE <-> Cartesian)                             |
+-------------------------------------------------------------------+
```

## 3. Component Responsibilities

### 3.1 Astrodynamics Core Engine
- Pure numerical functions with explicit units (position [km], velocity [km/s], time [s], gravitational parameter [km^3/s^2], angles [rad]) and reference frames.
- Stateless where possible; all state passed explicitly.
- Zero external network or LLM dependencies.

### 3.2 Mission Analysis Services
- Composes core astrodynamics functions into mission-level workflows (e.g., propagating over a 24-hour window and computing ground-station passes).
- Validates physical bounds (e.g., eccentricity $0 \le e < 1$ for closed orbits, altitude > Earth radius).
- Attaches metadata (epoch, propagator used, step size, software version) to every result.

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
4. **Deterministic Execution:** Core Engine propagates via the two-body (Keplerian) model in an abstract right-handed inertial frame and finds elevation/geometry quantities; Earth-fixed frame transforms (ECI -> ECEF -> Topocentric) are deferred to Phase 1B.
5. **Structured Output:** Service returns exact AOS/LOS timestamps, max elevation, and azimuths.
6. **AI Synthesis:** AI formats the table and notes SGP4/TLE accuracy limitations.

## 5. Architecture Decision Records

All architectural decisions are documented in `docs/ARCHITECTURE_DECISIONS.md`:

- **ADR-001:** Astropy for time systems & coordinate-frame transformations.
- **ADR-002:** Python `sgp4` for TLE-based SGP4 propagation (implementation deferred).
- **ADR-003:** Typer for the initial CLI interface (implementation deferred).
- **ADR-004:** FastAPI deferred until required.
- **ADR-005:** LLM provider selection deferred until AI integration.
- **ADR-006:** Atmospheric drag tolerances deferred until the relevant development phase.

No unresolved architectural decisions remain for Phase 1A.
