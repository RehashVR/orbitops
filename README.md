# OrbitOps

**OrbitOps** is a deterministic astrodynamics and satellite mission operations platform designed for mission analysis, trajectory planning, and operations support. It provides a command-line interface (CLI) and a Model Context Protocol (MCP) server for AI-agent workflows.

> **Disclaimer:** OrbitOps is an educational and engineering analysis platform. It is **not** flight-qualified, certified for operational satellite command-and-control, or intended for safety-critical spacecraft operations.

## Vision

Provide aerospace engineers and students with a modular, reproducible mission-analysis environment built on deterministic astrodynamics computation, with structured CLI and MCP interfaces for tool-based workflows.

## Core Principles

1. **Deterministic Physics First:** All orbital propagation, maneuver calculations, visibility/access analysis, and coordinate transformations are performed by deterministic, testable numerical engines—never by an LLM.
2. **CLI and MCP Interfaces:** A command-line interface and a four-tool Model Context Protocol server provide structured, tool-based access to deterministic astrodynamics computations for AI-agent workflows.
3. **Reproducibility & Traceability:** Every simulation run records its inputs, epoch, propagator configuration, force models, and software version.
4. **Modularity & Testability:** Clear boundaries between the astrodynamics core, mission-analysis services, and user interface.
5. **Student-Achievable MVP:** Scoped so an aerospace engineering student can build, validate, and extend the core platform without enterprise infrastructure.

## Current Implementation Status

**Phases 1–9 — implemented and tested.**

| Capability | Status | Validation |
|------------|--------|------------|
| Classical Orbital Element ↔ Cartesian conversion | Implemented, tested | 79 Phase 1A tests |
| Two-body universal-variable propagation (elliptic, parabolic, hyperbolic) | Implemented, tested | Independent DOP853 integration + conservation invariants |
| SGP4/TLE propagation (WGS-72) | Implemented, tested | Vallado AIAA 2006-6753 verification vectors (666 records) |
| Time systems (UTC, TAI, TT, UT1) | Implemented, tested | Leap-second history, split Julian Date, IERS validity policy |
| Reference frames (TEME, GCRS, ITRS) | Implemented, tested | Round-trip + physical rotation checks |
| Framed state with frame/epoch provenance | Implemented, tested | Metadata enforcement tests |
| Ground track (geodetic lat/lon/alt) | Implemented, tested | Known analytical + orbit-geometry references |
| Topocentric geometry (azimuth, elevation, slant range, range rate) | Implemented, tested | Independent ENU construction |
| Access windows (AOS/LOS, max elevation, azimuths, duration) | Implemented, tested | Mask-crossing residual + boundary cases |
| Eclipse prediction (sunlight / penumbra / umbra) | Implemented, tested | Independent conical geometry |
| Orbital events (node, perigee, apogee) | Implemented, tested | Independent geometric references |
| Numerical propagation (DOP853) | Implemented, tested | Independent analytical references + two-body comparison |
| Central gravity, J2, drag, SRP, third-body force models | Implemented, tested | Independent analytical references |
| Impulsive maneuvers, Hohmann/bi-elliptic/plane change, Lambert, propellant budget | Implemented, tested | Independent transfer geometry + propagator-consistent Lambert polish |
| Batch orbit determination (range, range-rate, azimuth, elevation) | Implemented, tested | Independent measurement geometry + seeded Monte Carlo + SVD covariance checks |
| Sequential EKF orbit determination | Implemented, tested | NIS/NEES diagnostics, Joseph-form covariance, Monte Carlo |
| Sequential UKF orbit determination | Implemented, tested | Sigma-point validation, linear-KF reference gate |
| RTS fixed-interval smoothing (EKF + UKF) | Implemented, tested | Linear RTS reference, boundary conditions, determinism |
| MCP server with stdio transport (4 tools) | Implemented, tested | mission_analyze, maneuver_design, orbit_estimate, orbit_smooth |
| AI copilot, LLM orchestration, FastAPI | Not implemented | Deferred (no LLM dependencies) |

> **Disclaimer:** OrbitOps is an educational and engineering analysis platform. It is **not** flight-qualified, certified for operational satellite command-and-control, or intended for safety-critical spacecraft operations. TLE-derived predictions are mean-element fits, **not** precise operational ephemerides. UT1 conversion is rejected rather than extrapolated when an epoch lies outside the installed IERS table's coverage.

[![CI](https://github.com/RehashVR/orbitops/actions/workflows/ci.yml/badge.svg)](https://github.com/RehashVR/orbitops/actions/workflows/ci.yml)
[![Docs](https://img.shields.io/badge/docs-gh--pages-blue)](https://rehashvr.github.io/orbitops/)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

## Intended Capabilities

- **Orbit Propagation & State Conversion:** Two-body (Keplerian) and SGP4 propagation; conversions between Classical Orbital Elements (COE) and Cartesian state vectors in explicit reference frames.
- **Reference Frames:** TEME, GCRS and ITRS transformations with position and velocity.
- **Time Systems:** UTC, TAI, TT and UT1 handling with leap seconds and high-precision split Julian Dates.
- **Mission Geometry & Access Analysis:** Ground-station visibility passes (elevation/azimuth masks), eclipse/sunlight intervals, and ground-track generation.
- **Maneuver & Delta-V Planning:** Hohmann/bi-elliptic transfers, plane changes, Lambert targeting, and propellant budgeting.
- **Orbit Determination:** Deterministic batch weighted least squares from ground-station range, range-rate, azimuth and elevation, with covariance and observability diagnostics.
- **AI Mission Copilot:** Planned - natural-language query interface that invokes deterministic tools, cites exact numerical outputs, and explains orbital mechanics trade-offs (not yet implemented)

## Package Installation

OrbitOps is distributed on PyPI as `rehashvr-orbitops`. TestPyPI is available as a development channel.

### Install from PyPI (production)

```bash
uv pip install rehashvr-orbitops
```

Or with pip directly:

```bash
pip install rehashvr-orbitops
```

### Install from TestPyPI (development)

OrbitOps shares its Python import namespace (`orbitops`) and CLI command name (`orbitops`) with an unrelated distribution on PyPI. Always install in a **dedicated virtual environment** to avoid conflicts.

Install runtime dependencies from production PyPI, then install OrbitOps from TestPyPI without dependencies:

```bash
uv pip install 'astropy>=8.0.3' 'mcp>=2.3.0' 'numpy>=2.5.5' 'pydantic>=2.12.0' 'scipy>=1.18.1' 'sgp4>=2.27'
uv pip install --index-url https://test.pypi.org/simple/ --no-deps --only-binary=:all: rehashvr-orbitops
```

Do not combine the two indexes using `--extra-index-url`.

### Install from GitHub Release

```bash
pip install https://github.com/RehashVR/orbitops/releases/download/v1.0.0/orbitops-1.0.0-py3-none-any.whl
```

### Build from source

```bash
git clone https://github.com/RehashVR/orbitops.git
cd orbitops
uv venv --python 3.12 .venv
source .venv/bin/activate
uv sync --all-groups
```

Verify:

```bash
orbitops --help
orbitops --version
orbitops-mcp       # starts the MCP server on stdio; Ctrl-C to stop
```

Expected output: usage information and `orbitops 1.0.1`.

### Import verification

```bash
python -c "import orbitops; print(orbitops.__version__)"
```

Expected output: `1.0.1`.

## Documentation

- [Installation](docs/INSTALL.md) — Supported Python version, environment creation, dependency installation, package build, test suite, import verification.
- [Project Scope](docs/PROJECT_SCOPE.md) — Functional/non-functional requirements, MVP boundaries, and future capabilities.
- [System Architecture](docs/SYSTEM_ARCHITECTURE.md) — Modular architecture, component responsibilities, and data flow.
- [Architecture Decisions](docs/ARCHITECTURE_DECISIONS.md) — Accepted and deferred architecture decision records.
- [Tech Stack](docs/TECH_STACK.md) — Proposed technologies, rationale, and alternatives.
- [Development Roadmap](docs/DEVELOPMENT_ROADMAP.md) — Phased plan with measurable completion criteria.
- [Engineering Validation](docs/ENGINEERING_VALIDATION.md) — Mathematical validation strategy and reference tools.
- [Phase 6 Orbit Determination](docs/PHASE6_ORBIT_DETERMINATION.md) — Observation model, estimator, covariance and validation.
- [OrbitOps v1.0 Readiness Audit](docs/ORBITOPS_V1_READINESS_AUDIT.md) — Product integration and release readiness assessment.
- [CLI Guide](docs/CLI_GUIDE.md) — Command-line interface reference, configuration schemas, and example commands.
- [MCP Guide](docs/MCP_GUIDE.md) — Model Context Protocol server reference, tool schemas, and client configuration.

## Documentation Website

The official documentation website is deployed via GitHub Pages:

- **Site:** https://rehashvr.github.io/orbitops/
- **Repository:** https://github.com/RehashVR/orbitops
- **Releases:** https://github.com/RehashVR/orbitops/releases
- **Issues:** https://github.com/RehashVR/orbitops/issues

## License

OrbitOps is licensed under the [Apache License, Version 2.0](LICENSE).

Copyright 2026 RehashVR

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
