# Project Scope

## Functional Requirements (MVP)

- Classical Orbital Element ↔ Cartesian conversion
- Two-body, SGP4/TLE, and numerical propagation
- Time systems (UTC, TAI, TT, UT1)
- Reference frames (TEME, GCRS, ITRS)
- Mission analysis (ground track, access, eclipse, events)
- Maneuver design (Hohmann, bi-elliptic, plane change, Lambert)
- Delta-v budgeting and propellant estimation
- Batch orbit determination
- EKF and UKF sequential estimation
- RTS fixed-interval smoothing
- CLI and MCP interfaces

## Non-Functional Requirements

- **Determinism**: Identical inputs produce identical outputs
- **Modularity**: Astrodynamics core has zero dependency on AI/LLM libraries
- **Testability**: Core functions unit-tested with regression suites
- **Safety**: No claims of flight qualification or operational use

## MVP Boundaries

### In-Scope

- Single-satellite analysis
- Single/multi-station access
- Deterministic computation
- CLI and MCP interfaces

### Out-of-Scope

- Constellation scheduling
- Real-time satellite commanding
- Cloud infrastructure
- Web dashboard
- LLM provider integration
- Additional astrodynamics algorithms (J3+, finite-burn, low-thrust)
