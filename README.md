# OrbitOps

**OrbitOps** is an AI-assisted orbital mechanics and satellite mission operations platform designed for mission analysis, trajectory planning, and operations support.

> **Disclaimer:** OrbitOps is an educational and engineering analysis platform. It is **not** flight-qualified, certified for operational satellite command-and-control, or intended for safety-critical spacecraft operations.

## Vision

Provide aerospace engineers and students with a modular, reproducible mission-analysis environment that pairs **deterministic astrodynamics computation** with **AI-assisted reasoning, explanation, and workflow orchestration**.

## Core Principles

1. **Deterministic Physics First:** All orbital propagation, maneuver calculations, visibility/access analysis, and coordinate transformations are performed by deterministic, testable numerical engines—never by an LLM.
2. **AI as an Engineering Assistant:** AI components translate natural-language mission questions into structured tool calls, interpret numerical outputs, summarize trade-offs, and flag anomalies.
3. **Reproducibility & Traceability:** Every simulation run records its inputs, epoch, propagator configuration, force models, and software version.
4. **Modularity & Testability:** Clear boundaries between the astrodynamics core, mission-analysis services, AI orchestration layer, and user interface.
5. **Student-Achievable MVP:** Scoped so an aerospace engineering student can build, validate, and extend the core platform without enterprise infrastructure.

## Intended Capabilities

- **Orbit Propagation & State Conversion:** Two-body (Keplerian) propagation; conversions between Classical Orbital Elements (COE) and Cartesian state vectors in an abstract inertial frame. (J2-perturbed and SGP4 propagation are deferred to Phase 1B.)
- **Mission Geometry & Access Analysis:** Ground-station visibility passes (elevation/azimuth masks), eclipse/sunlight intervals, and ground-track generation.
- **Maneuver & Delta-V Planning:** Hohmann/bi-elliptic transfers, plane changes, and station-keeping budget estimates.
- **AI Mission Copilot:** Natural-language query interface that invokes deterministic tools, cites exact numerical outputs, and explains orbital mechanics trade-offs.

## Documentation

- [Project Scope](docs/PROJECT_SCOPE.md) — Functional/non-functional requirements, MVP boundaries, and future capabilities.
- [System Architecture](docs/SYSTEM_ARCHITECTURE.md) — Modular architecture, component responsibilities, and data flow.
- [Architecture Decisions](docs/ARCHITECTURE_DECISIONS.md) — Accepted and deferred architecture decision records.
- [Tech Stack](docs/TECH_STACK.md) — Proposed technologies, rationale, and alternatives.
- [Development Roadmap](docs/DEVELOPMENT_ROADMAP.md) — Phased plan with measurable completion criteria.
- [Engineering Validation](docs/ENGINEERING_VALIDATION.md) — Mathematical validation strategy and reference tools.
