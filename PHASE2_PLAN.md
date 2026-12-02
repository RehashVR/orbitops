# Phase 2 Implementation Plan

## Status: In Progress

## Steps
- [x] Repository audit (complete - read all docs, source, tests)
- [x] Add dependencies (astropy, sgp4) via uv
- [ ] State & data architecture: framed state with frame/epoch metadata
- [ ] Time systems module (UTC, TAI, TT, UT1) using astropy.time
- [ ] Two-body Keplerian propagator (universal variable formulation)
- [ ] SGP4/TLE propagation wrapper
- [ ] Reference frame transformations (GCRS, TEME, ITRS) via astropy
- [ ] Tests: two-body propagation, SGP4, frames, time, regression
- [ ] QA: pytest, ruff check, ruff format --check
- [ ] Documentation updates (README, SCOPE, ARCH, TECH_STACK, ADRs, ROADMAP, VALIDATION)
- [ ] Final acceptance report

## Directory structure (new)
src/orbitops/core/
    propagation/
        __init__.py
        two_body.py       # universal variable Keplerian propagator
        sgp4.py           # SGP4/TLE wrapper
    time/
        __init__.py
        time_systems.py   # astropy.time wrappers
    frames/
        __init__.py
        transformations.py # GCRS/TEME/ITRS via astropy
    state.py              # FramedState with frame/epoch metadata
    __init__.py (updated exports)

tests/
    propagation/
        test_two_body.py
        test_sgp4.py
    time/
        test_time_systems.py
    frames/
        test_transformations.py
    test_state.py
