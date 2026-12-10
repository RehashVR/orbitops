# OrbitOps v1.0 Readiness Audit

**Repository:** `C:\OrbitOps`  
**Branch:** `phase8-unscented-kalman-filter`  
**HEAD:** `c390020` — Phase 9 validation: UKF smoother nonlinear tests and fixes  
**Working tree:** Clean (only `.superpowers/` untracked)  
**Full regression:** 811 passed, 0 failed, 0 skipped (verified, no re-run for this audit)

---

## 1. Repository Baseline

### 1.1 Git state

| Item | Value |
|------|-------|
| Branch | `phase8-unscented-kalman-filter` |
| HEAD | `c390020` |
| Ancestry preserved | `f0deb53` (Phase 7), `a2937a9` (Phase 8 audit), `75c5512` (Phase 8 UKF), `562a778`, `123f1ab`, `f4dc1de` all confirmed as ancestors |
| Working tree | Clean (`.superpowers/` scratch directory untracked only) |
| Full test suite | 811 tests collected, 811 passed, 0 failed, 0 skipped |

Phase 9 implementation (EKF/UKF RTS smoothing) remains intact and accepted.

### 1.2 Directory structure

```
C:\OrbitOps\
├── pyproject.toml            (project config, uv build backend)
├── uv.lock                   (locked dependency tree)
├── README.md                 (project overview, status through Phase 6)
├── .python-version           (3.12)
├── .gitignore                (Python + venv patterns)
├── PHASE1A_PLAN.md           (legacy phase 1A plan)
├── PHASE5_ENGINEERING_REPORT.md
├── docs/
│   ├── PROJECT_SCOPE.md
│   ├── SYSTEM_ARCHITECTURE.md
│   ├── ARCHITECTURE_DECISIONS.md
│   ├── TECH_STACK.md
│   ├── DEVELOPMENT_ROADMAP.md
│   ├── ENGINEERING_VALIDATION.md
│   ├── PHASE6_ORBIT_DETERMINATION.md
│   ├── PHASE7_SEQUENTIAL_ESTIMATION.md
│   ├── PHASE8_UNSCENTED_KALMAN_FILTER.md
│   └── PHASE9_ORBIT_DETERMINATION_SMOOTHING.md
├── src/orbitops/             (src-layout package)
│   ├── __init__.py           (__version__ = "0.1.0", exports __version__ only)
│   ├── core/                 (Layer 1: deterministic astrodynamics core)
│   ├── estimation/           (Layer 2: batch OD, EKF, UKF, RTS smoothing)
│   ├── maneuver/             (Layer 2: transfers, Lambert, delta-v, propellant)
│   └── mission/              (Layer 2: ground track, access, eclipse, events)
└── tests/                    (811 tests across core, estimation, ukf, maneuver, mission, propagation, frames, time)
```

### 1.3 Package configuration (`pyproject.toml`)

| Setting | Value |
|---------|-------|
| Name | `orbitops` |
| Version | `0.1.0` |
| Requires-Python | `>=3.12` |
| Build backend | `uv_build>=0.11.29,<0.12.0` |
| Runtime dependencies | `astropy>=8.0.3`, `numpy>=2.5.5`, `scipy>=1.18.1`, `sgp4>=2.27` |
| Dev dependencies | `pytest>=9.2.0`, `ruff>=0.17.6` |
| Ruff target | `py312`, line-length 100, src-layout |
| Entry points / scripts | **None configured** (`[project.scripts]` absent) |

### 1.4 Public exports

`src/orbitops/__init__.py` exports only `__version__`. Each subpackage (`core`, `estimation`, `maneuver`, `mission`) has its own `__init__.py` with `__all__` lists. The public API is importable as `from orbitops.core import ...`, `from orbitops.estimation import ...`, `from orbitops.maneuver import ...`, `from orbitops.mission import ...`.

### 1.5 CLI / application entry points

| Capability | Status | Evidence |
|------------|--------|----------|
| CLI command | MISSING | No `[project.scripts]` in `pyproject.toml`; no `typer`/`click` in `uv.lock` (ADR-003 accepts Typer but defers implementation) |
| `orbitops` console script | MISSING | Not declared |
| `python -m orbitops` | MISSING | `__main__.py` absent |

### 1.6 MCP / AI orchestration

| Capability | Status | Evidence |
|------------|--------|----------|
| MCP server | MISSING | No `mcp` package in `uv.lock`; no MCP source files anywhere in `src/` |
| LLM orchestration layer | MISSING | No OpenAI/LiteLLM/Ollama dependencies; ADR-005 defers provider selection |
| FastAPI / HTTP API | MISSING | No `fastapi` dependency; ADR-004 defers FastAPI |
| AI guardrails / validation | MISSING | No request-validation or structured-output schemas exist |

### 1.7 CI configuration

| Item | Status | Evidence |
|------|--------|----------|
| `.github/workflows` | MISSING | Directory does not exist |
| `Makefile` | MISSING | Not present |
| `conftest.py` | MISSING | None in `tests/` root |
| Automated test trigger | MISSING | No CI workflow files |

---

## 2. Architecture Assessment

### Layer 1 — Deterministic astrodynamics core: COMPLETE

All modules exist under `src/orbitops/core/` with stable public exports:

| Module | File | Key symbols |
|--------|------|-------------|
| Constants | `core/constants.py` | `EARTH_MU_KM3_S2`, `EARTH_RADIUS_EQUATORIAL_KM`, `EARTH_FLATTENING`, `EARTH_ROTATION_RATE_RAD_S` |
| State vectors | `core/state_vectors.py` | `StateVector` |
| Framed state | `core/state.py` | `FramedState` (frame, epoch, model, provenance) |
| Orbital elements | `core/orbital_elements.py` | `OrbitalElements`, `orbital_period_seconds` |
| Orbital mechanics | `core/orbital_mechanics.py` | `state_vector_to_coe` |
| Coordinate transforms | `core/transformations.py` | `coe_to_state_vector`, `perifocal_to_inertial_matrix`, `specific_angular_momentum`, `specific_orbital_energy` |
| Reference frames | `core/frames/transformations.py` | `gcrs_to_itrs`, `teme_to_gcrs`, etc. (astropy-delegated) |
| Time systems | `core/time/time_systems.py` | UTC/TAI/TT/UT1 with IERS enforcement |
| Two-body propagation | `core/propagation/two_body.py` | `TwoBodyPropagator`, `propagate_two_body`, `parse_tle` |
| SGP4 propagation | `core/propagation/sgp4.py` | `sgp4_propagate` |
| Numerical propagation | `core/propagation/numerical.py` | `NumericalPropagator` (DOP853) |
| Perturbation analysis | `core/propagation/perturbation.py` | `compare_trajectories` |
| Force models | `core/dynamics/` | CentralGravity, J2, AtmosphericDrag, SolarRadiationPressure, ThirdBody, shadow_geometry |

Unit convention (ADR-007): km, km/s, s, km³/s², rad — documented and consistent.

### Layer 2 — Mission analysis services: COMPLETE

All services exist with stable public interfaces:

| Service | File | Key symbols |
|---------|------|-------------|
| Analysis input prep | `mission/analysis.py` | `AnalysisInput`, `prepare_state_analysis`, `prepare_tle_analysis`, `to_itrs` |
| Ground track | `mission/ground_track.py` | `ground_track`, `GroundTrack`, `itrs_to_geodetic` |
| Ground station | `mission/ground_station.py` | `GroundStation`, `topocentric_state`, `enu_unit_vectors` |
| Access windows | `mission/access_windows.py` | `AccessWindowCalculator`, `access_windows_from_input` |
| Eclipse | `mission/eclipse.py` | `EclipseCalculator`, `EclipseAnalysis` |
| Orbital events | `mission/orbital_events.py` | `OrbitalEventDetector`, `OrbitalEvents` |
| Result models | `mission/models.py` | `AccessWindow`, `OrbitalEvents`, `MissionProvenance`, `ShadowInterval` |

Orbit determination services under `src/orbitops/estimation/`:

| Service | File | Key symbols |
|---------|------|-------------|
| Batch least squares | `estimation/estimation.py` | `BatchLeastSquaresEstimator`, `compute_covariance` |
| EKF | `estimation/ekf/extended_kalman_filter.py` | `ExtendedKalmanFilter`, `EKFResult`, `EKFDiagnostics`, `process_noise`, `state_transition_matrix` |
| UKF | `estimation/ukf/unscented_kalman_filter.py` | `UnscentedKalmanFilter`, `sigma_points_from_covariance`, `wrap_angle`, `circular_mean_azimuth` |
| RTS smoothing | `estimation/smoothing/` | `EkfRtsSmoother`, `UkfRtsSmoother`, `SmoothingResult`, `SmoothingInputRecord`, `CrossCovarianceEntry` |
| Observations | `estimation/observations.py` | `Observation`, `validate_observations` |
| Measurement model | `estimation/measurement.py` | `predict_observation`, `topocentric_frame` |
| Propagation backends | `estimation/propagation.py` | `TwoBodyPropagation`, `NumericalPropagation`, `StatePropagator` |
| Results | `estimation/results.py` | `OrbitDeterminationResult`, `ObservabilityDiagnostics` |

Maneuver services under `src/orbitops/maneuver/`:

| Service | File | Key symbols |
|---------|------|-------------|
| Transfers | `maneuver/transfers.py` | `hohmann_transfer`, `bi_elliptic_transfer`, `plane_change_transfer`, `combined_plane_change_transfer` |
| Lambert | `maneuver/lambert.py` | `lambert` |
| Delta-v | `maneuver/delta_v.py` | `delta_v_budget`, `total_delta_v` |
| Propellant | `maneuver/propellant.py` | `propellant_consumed`, `final_mass`, `burn_budget` |
| Impulses | `maneuver/impulses.py` | `apply_impulsive_maneuver` |
| RTN frames | `maneuver/frames.py` | `build_rtn_frame`, `gcrs_to_rtn_delta_v` |
| Sequences | `maneuver/sequences.py` | `execute_sequence` |
| Models | `maneuver/models.py` | `ImpulsiveManeuver`, `OrbitalTransferSolution`, `PropellantBudget` |

All modules carry full provenance (frame, epoch, model, sampling, Earth model, IERS quality, assumptions, warnings) and use `FramedState` consistently. No cross-package circular dependencies: `core` has zero dependency on `mission`/`estimation`/`maneuver`.

### Layer 3 — AI orchestration: MISSING

No MCP server, no LLM provider adapter, no FastAPI service, no request-validation layer, no structured tool-calling interface exists anywhere in `src/`. The architecture documents (SYSTEM_ARCHITECTURE.md, ADR-003 through ADR-005) designate these as deferred. The deterministic core is importable and stateless, so an orchestration layer can be added later without redesign.

### Layer 4 — Presentation (CLI): MISSING

No CLI entry point exists despite Typer being the accepted framework (ADR-003). No `[project.scripts]` in `pyproject.toml`, no `__main__.py`, no `typer`/`click` dependency. Users must write Python code to execute any workflow.

---

## 3. Workflow Readiness Assessments

### Workflow A — Satellite Mission Analysis: PARTIALLY COMPLETE

**Steps:** TLE/initial state → propagation → ground track → access windows → eclipse/orbital events → structured report

| Component | Status | File / symbol |
|-----------|--------|---------------|
| TLE parsing & SGP4 propagation | COMPLETE | `core/propagation/sgp4.py` — `sgp4_propagate`, `parse_tle` |
| Two-body propagation | COMPLETE | `core/propagation/two_body.py` — `propagate_two_body` |
| Numerical (DOP853) propagation | COMPLETE | `core/propagation/numerical.py` — `NumericalPropagator` |
| Frame transforms (TEME/GCRS/ITRS) | COMPLETE | `core/frames/transformations.py` |
| Ground track generation | COMPLETE | `mission/ground_track.py` — `ground_track` |
| Access windows (AOS/LOS) | COMPLETE | `mission/access_windows.py` — `AccessWindowCalculator` |
| Eclipse prediction | COMPLETE | `mission/eclipse.py` — `EclipseCalculator` |
| Orbital events (node, perigee, apogee) | COMPLETE | `mission/orbital_events.py` — `OrbitalEventDetector` |
| Structured result models | COMPLETE | `mission/models.py` — `AccessWindow`, `OrbitalEvents`, `ShadowInterval`, `MissionProvenance` |
| Analysis input preparation | COMPLETE | `mission/analysis.py` — `prepare_tle_analysis`, `prepare_state_analysis` |
| End-to-end CLI | MISSING | No entry point (see Layer 4) |
| End-to-end test (Python) | PARTIAL | Individual service tests exist in `tests/mission/`; no single end-to-end test exercises TLE→report |

**Missing integration:** No orchestration script or CLI chains these services. A user must write Python code calling multiple modules manually.

**Input requirements:** TLE text lines or a `FramedState` + epoch; ground station (`GroundStation`); elevation mask; time window.

**Output format:** JSON-compatible dicts via `to_dict()` on result models; units km/km/s/s/rad/deg per ADR-007; degrees at public interface.

**Existing tests:** `tests/mission/test_ground_track.py`, `test_access_windows.py`, `test_eclipse.py`, `test_eclipse_geometry.py`, `test_orbital_events.py`, `test_ground_station.py` — all passing.

**Remaining defects:** None in computational code; missing CLI/integration is a packaging/interface gap, not a defect.

---

### Workflow B — Maneuver Design: PARTIALLY COMPLETE

**Steps:** Initial orbit → target orbit → transfer computation → delta-v → propellant → trajectory report

| Component | Status | File / symbol |
|-----------|--------|---------------|
| Hohmann transfer | COMPLETE | `maneuver/transfers.py` — `hohmann_transfer` |
| Bi-elliptic transfer | COMPLETE | `maneuver/transfers.py` — `bi_elliptic_transfer` |
| Plane change | COMPLETE | `maneuver/transfers.py` — `plane_change_transfer`, `combined_plane_change_transfer` |
| Lambert BVP solver | COMPLETE | `maneuver/lambert.py` — `lambert` (zero-revolution, branch-controlled) |
| Delta-v budgeting | COMPLETE | `maneuver/delta_v.py` — `delta_v_budget`, `total_delta_v` |
| Propellant budgeting | COMPLETE | `maneuver/propellant.py` — `propellant_consumed`, `final_mass`, `burn_budget` |
| Impulsive maneuver engine | COMPLETE | `maneuver/impulses.py` — `apply_impulsive_maneuver` |
| RTN frame transforms | COMPLETE | `maneuver/frames.py` — `build_rtn_frame`, `gcrs_to_rtn_delta_v` |
| Maneuver sequence execution | COMPLETE | `maneuver/sequences.py` — `execute_sequence` (coast + burn + mass depletion) |
| Data models | COMPLETE | `maneuver/models.py` — `ImpulsiveManeuver`, `OrbitalTransferSolution`, `PropellantBudget` |
| End-to-end CLI | MISSING | No entry point |

**Missing integration:** No CLI chains transfer → delta-v → propellant → report.

**Input requirements:** Initial `FramedState` (GCRS), target orbit parameters or `r1`→`r2` + time-of-flight, Isp, dry mass.

**Output format:** `OrbitalTransferSolution`, `DeltaV`, `PropellantBudget`, `ManeuverExecutionResult` — all JSON-serializable via `to_dict()`.

**Existing tests:** `tests/maneuver/test_transfers.py`, `test_lambert.py`, `test_lambert_independent.py`, `test_delta_v.py`, `test_propellant.py`, `test_sequences.py`, `test_impulses.py`, `test_frames.py` — all passing.

**Remaining defects:** None computational; CLI gap only.

---

### Workflow C — Orbit Determination: PARTIALLY COMPLETE

**Steps:** Observations → batch estimation or EKF/UKF → RTS smoothing → covariance/diagnostics

| Component | Status | File / symbol |
|-----------|--------|---------------|
| Observation model | COMPLETE | `estimation/observations.py` — `Observation`, `validate_observations` |
| Measurement geometry (range, range-rate, az, el) | COMPLETE | `estimation/measurement.py` — `predict_observation`, `topocentric_frame` |
| Batch weighted least squares | COMPLETE | `estimation/estimation.py` — `BatchLeastSquaresEstimator`, `compute_covariance` |
| SVD covariance & observability | COMPLETE | `estimation/results.py` — `ObservabilityDiagnostics` |
| EKF sequential filter | COMPLETE | `estimation/ekf/extended_kalman_filter.py` — `ExtendedKalmanFilter` |
| UKF sequential filter | COMPLETE | `estimation/ukf/unscented_kalman_filter.py` — `UnscentedKalmanFilter` |
| EKF RTS smoother | COMPLETE | `estimation/smoothing/ekf_smoother.py` — `EkfRtsSmoother` |
| UKF RTS smoother | COMPLETE | `estimation/smoothing/ukf_smoother.py` — `UkfRtsSmoother` |
| Smoothing data structures | COMPLETE | `estimation/smoothing/smoothing.py` — `SmoothingResult`, `SmoothingInputRecord`, `CrossCovarianceEntry` |
| Propagation backends | COMPLETE | `estimation/propagation.py` — `TwoBodyPropagation`, `NumericalPropagation` |
| End-to-end CLI | MISSING | No entry point |

**Missing integration:** No CLI chains observations → estimator → smoother → report.

**Input requirements:** `Observation` records (station, epoch, type, value, sigma), initial state + covariance, reference epoch, propagation backend.

**Output format:** `OrbitDeterminationResult`, `EKFResult`, `SmoothingResult` — all `to_dict()` serializable; covariance, residuals, NIS/NEES diagnostics, IERS quality per epoch.

**Existing tests:** `tests/estimation/` (98 Phase 6 tests), `tests/ukf/` (76 Phase 8/9 tests), `tests/ukf/test_ekf_smoother.py`, `test_ukf_smoother.py`, `test_linear_rts_reference.py` — all passing.

**Remaining defects:** None computational; CLI gap only.

---

## 4. Existing CLI and MCP Capabilities

**CLI:** MISSING. No command is installed. ADR-003 accepts Typer as the framework but implementation is deferred. Users must write Python.

**MCP server:** MISSING. No `mcp` dependency, no MCP source. No agent interface exists.

**HTTP API (FastAPI):** MISSING. ADR-004 defers it.

**Web dashboard:** MISSING. Not required for v1.0 per constraints.

**Python API:** COMPLETE. All modules importable, stateless, deterministic, with full `__all__` exports and docstrings.

---

## 5. Missing Functionality

| Capability | Classification | Evidence |
|------------|---------------|----------|
| CLI entry point (`orbitops` command) | MISSING | No `[project.scripts]`; no `__main__.py`; no typer/click dependency |
| MCP server / agent interface | MISSING | No `mcp` package; no MCP source files |
| FastAPI / HTTP API | MISSING | No `fastapi` dependency; no route definitions |
| End-to-end workflow orchestration | MISSING | No script chains propagation→ground track→access→report |
| CI configuration | MISSING | No `.github/workflows`; no `Makefile` |
| Packaging docs (install, build, release) | MISSING | `pyproject.toml` exists but no `INSTALL.md`, `RELEASE.md`, or `BUILD.md` |
| README coverage of Phases 7–9 | PARTIAL | README status table stops at Phase 6; EKF/UKF/smoothing not documented in README |
| `conftest.py` / test fixtures | PARTIAL | None in `tests/` root; tests are self-contained |

---

## 6. Critical Integration Defects

None found in computational code. All 811 tests pass. The gaps are exclusively at the integration/presentation boundary:

1. **No executable interface** — Users cannot run any workflow without writing Python. This is the single most significant blocker for v1.0 as a "usable engineering application."
2. **No agent/MCP interface** — The architecture designates AI orchestration as a core principle but nothing is implemented.
3. **No CI** — No automated regression gate; tests must be run manually.
4. **Packaging docs absent** — `pyproject.toml` and `uv.lock` exist, but no documented install/build/release procedure.

None of these require modifying existing source code or adding astrodynamics algorithms.

---

## 7. Release Blockers Ranked by Priority

| Priority | Blocker | Classification | Remediation |
|----------|---------|---------------|-------------|
| 1 | No CLI entry point | MISSING | Implement Typer CLI (ADR-003) wrapping existing services for workflows A, B, C |
| 2 | No MCP / agent interface | MISSING | Add MCP server exposing deterministic tool calls (validation → invoke → structured return) |
| 3 | No CI configuration | MISSING | Add GitHub Actions workflow running `pytest` + `ruff check` + `ruff format --check` |
| 4 | No packaging/release docs | MISSING | Add `docs/INSTALL.md`, `docs/BUILD.md`, `docs/RELEASE.md` documenting `uv sync` / `uv build` |
| 5 | README out of date (Phases 7–9) | PARTIAL | Update README status table and intended capabilities to include EKF/UKF/smoothing |

---

## 8. Minimal Implementation Plan for OrbitOps v1.0

This plan integrates existing modules without adding astrodynamics algorithms or redesigning architecture.

### Phase v1.0a — Packaging & CI (foundation)

1. Add `[project.scripts]` entry point to `pyproject.toml` mapping `orbitops = "orbitops.cli:main"` (Typer-based CLI module to be created).
2. Add GitHub Actions workflow: `pytest tests/ -ra -q`, `ruff check .`, `ruff format --check .`.
3. Add `docs/INSTALL.md` (`uv sync`), `docs/BUILD.md` (`uv build`), `docs/RELEASE.md` (version bump + tag).

### Phase v1.0b — CLI (presentation layer)

Create `src/orbitops/cli/` with Typer commands:

- `orbitops propagate` — two-body / SGP4 / DOP853 propagation from state or TLE
- `orbitops ground-track` — sub-satellite track with WGS-84 geodetic output
- `orbitops access` — station access windows (AOS/LOS, max elevation, duration)
- `orbitops eclipse` — sunlight/penumbra/umbra intervals
- `orbitops events` — node/perigee/apogee detection
- `orbitops maneuver` — Hohmann/bi-elliptic/Lambert transfer + delta-v + propellant
- `orbitops determine` — batch OD from observations; optional EKF/UKF + RTS smoothing
- `orbitops report` — emit JSON/CSV structured output with provenance

Each command reuses existing `mission`, `maneuver`, `estimation` modules directly. No new math.

### Phase v1.0c — MCP server (agent interface)

Create `src/orbitops/mcp_server/` exposing validated tool calls:

- Input validation layer (Pydantic schemas mirroring existing dataclasses)
- Tool router invoking `orbitops.core`, `mission`, `estimation`, `maneuver` functions
- Structured JSON results preserving units, frames, epochs, provenance
- Guardrail: never delegate orbital physics to an LLM; LLM only translates intent → tool calls

No LLM provider dependency (ADR-005); provider-agnostic interface.

### Phase v1.0d — End-to-end testing & docs

1. Add `tests/cli/` end-to-end tests exercising each CLI command against known fixtures.
2. Add `tests/mcp/` tests validating request validation, structured output, provenance preservation.
3. Update `README.md` status table to include Phases 7–9 (EKF, UKF, RTS smoothing).
4. Verify `uv sync` clean install on Python 3.12; verify `ruff check` and `ruff format --check` pass.

---

## 9. Features to Defer (Explicitly Out of v1.0 Scope)

| Feature | Reason |
|---------|--------|
| Web dashboard / CesiumJS frontend | Not required for v1.0 per constraints |
| Cloud infrastructure / SaaS deployment | Out of scope |
| Additional astrodynamics algorithms (J3+, NRLMSIS, finite-burn, low-thrust) | Constraints prohibit new algorithms |
| Real-time satellite commanding / telemetry ingestion | Safety disclaimer; not flight-qualified |
| Constellation / multi-satellite analysis | Post-MVP per PROJECT_SCOPE.md |
| LLM provider selection / AI copilot | ADR-005 deferred; no LLM dependencies |
| FastAPI HTTP API (beyond MCP) | ADR-004 deferred |
| Optical / GNSS / inter-satellite measurements | Out of Phase 6 scope |
| CCSDS/XTCE parsing | Out of data scope |

---

## 10. Summary Classification

| Layer / Workflow | Classification |
|------------------|----------------|
| Layer 1 — Deterministic astrodynamics core | COMPLETE |
| Layer 2 — Mission analysis services | COMPLETE |
| Layer 3 — AI orchestration (MCP) | MISSING |
| Layer 4 — Presentation (CLI) | MISSING |
| Workflow A — Mission analysis | PARTIALLY COMPLETE |
| Workflow B — Maneuver design | PARTIALLY COMPLETE |
| Workflow C — Orbit determination | PARTIALLY COMPLETE |
| CI / packaging / release docs | MISSING |
| Test suite (811 tests) | COMPLETE (0 failures) |

**Overall:** OrbitOps v1.0 is computationally complete through Phase 9 but is not yet a usable, installable engineering application. The remaining work is entirely at the integration and presentation boundary: CLI, MCP server, CI, packaging documentation, and end-to-end tests. No source-code modifications, new algorithms, or architectural changes are required.
