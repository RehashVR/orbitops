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

## Phase 2: Orbit Propagation and Reference Frames — COMPLETE (100 tests)
- **Deliverables:**
  - Two-body universal-variable propagator (elliptic, parabolic, hyperbolic).
  - SGP4/TLE propagation (WGS-72) with validation against published vectors.
  - Time systems (UTC, TAI, TT, UT1) with split Julian Date handling.
  - Frame transformations (TEME, GCRS, ITRS) via astropy, position and velocity.
  - `FramedState` carrying frame, epoch, model and provenance.
- **Completion Criteria:**
  - Energy, angular-momentum and eccentricity-vector conservation to $< 10^{-9}$ relative.
  - SGP4 agreement with Vallado's published reference output to $< 10^{-6}$ km.
  - Frame round-trips to $< 10^{-8}$ km.
  - Full Phase 1A regression suite still passing.

## Phase 3: Mission Analysis Services & CLI
**Goal:** Turn core physics into practical mission-analysis workflows.

- **Deliverables:**
  - Ground-station access/visibility calculator (AOS/LOS, max elevation).
  - Impulsive $\Delta v$ calculator (Hohmann, bi-elliptic, plane change).
  - Ground-track generator and 2D/3D plot export.
  - `Typer` CLI with JSON/CSV export and run metadata.
- **Completion Criteria:**
  - CLI executes end-to-end pass prediction and $\Delta v$ budget from a config file or arguments.
  - Pass predictions match reference tool (GMAT/STK/Skyfield) within defined tolerances.

## Phase 3: AI Mission Copilot
**Goal:** Add natural-language orchestration on top of the validated services.

- **Deliverables:**
  - Pydantic tool-calling schemas for all Mission Analysis Services.
  - AI orchestration layer that translates queries into tool calls and synthesizes results.
  - Guardrail tests (verifying the AI refuses unsupported fidelity requests and never invents numbers).
- **Completion Criteria:**
  - End-to-end natural-language queries produce identical numerical results to direct CLI calls.
  - Automated tests confirm zero hallucinated numerical outputs in tool-backed responses.

## Phase 4: Web UI & Extended Fidelity (Post-MVP)
**Goal:** Interactive visualization and higher-fidelity force models.

- **Deliverables:**
  - FastAPI service + interactive web dashboard (ground tracks, pass timelines).
  - Numerical propagator with atmospheric drag and solar radiation pressure (SRP).
  - Basic conjunction screening / miss-distance analysis.
- **Completion Criteria:**
  - Web UI renders live simulation outputs from the FastAPI backend.
  - High-fidelity propagator validated against GMAT.
