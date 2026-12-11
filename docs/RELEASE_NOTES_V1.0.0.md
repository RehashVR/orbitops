# OrbitOps v1.0.0 Release Notes

## Project Purpose

OrbitOps is a deterministic astrodynamics and mission-analysis engine for
orbital mechanics and satellite mission operations. It provides a
reproducible, testable computational core for:

- Orbit propagation (two-body universal-variable, SGP4/TLE, numerical DOP853
  with composable force models)
- Coordinate transformations (TEME, GCRS, ITRS) and time systems (UTC, TAI,
  TT, UT1)
- Mission analysis (ground track, ground-station access, eclipse, orbital
  events)
- Maneuver design (Hohmann, bi-elliptic, plane change, Lambert,
  maneuver-sequence execution, delta-v and propellant budgeting)
- Orbit determination (batch weighted least squares, EKF, UKF, RTS
  fixed-interval smoothing)

OrbitOps pairs deterministic astrodynamics computation with structured
interfaces (CLI and local MCP server over stdio) so that AI agents and
engineering workflows can invoke verified numerical tools without performing
aerospace calculations themselves.

## Core Capabilities

### Deterministic Astrodynamics Core
- Classical Orbital Elements ↔ Cartesian state-vector conversion
- Two-body universal-variable propagation (elliptic, parabolic, hyperbolic)
- SGP4/TLE propagation (WGS-72)
- Numerical propagation (DOP853) with central gravity, J2, drag, SRP,
  Sun/Moon third-body force models
- TEME/GCRS/ITRS reference-frame transformations
- UTC/TAI/TT/UT1 time systems with leap seconds and IERS enforcement
- Framed state with explicit frame, epoch, model and provenance metadata

### Mission Analysis
- Sub-satellite ground tracks (geodetic latitude/longitude/altitude on
  WGS-84 ellipsoid)
- Ground-station access windows (AOS/LOS, max elevation, azimuths, slant
  range, duration)
- Eclipse prediction (sunlight / penumbra / umbra)
- Orbital-event detection (ascending/descending node, perigee, apogee)
- Full provenance per analysis (model, epoch, frame, time scale, sampling,
  Earth model, IERS quality, assumptions, warnings)

### Maneuver Design
- Hohmann, bi-elliptic, plane change and combined plane-change transfers
- Lambert boundary-value targeting (zero-revolution, branch-controlled)
- Maneuver-sequence execution (coast + burn + mass depletion)
- Delta-v budgeting and propellant estimation

### Orbit Determination
- Batch weighted least squares from ground-station range, range-rate,
  azimuth and elevation observations
- Covariance and observability diagnostics (SVD of weighted Jacobian)
- Sequential EKF orbit determination (NIS/NEES diagnostics, Joseph-form
  covariance)
- Sequential UKF orbit determination (sigma-point validation)
- RTS fixed-interval smoothing for EKF and UKF (smoothed states,
  covariances, cross-covariances)

## Interfaces

### Command-Line Interface (`orbitops`)

```
orbitops --help
orbitops --version
orbitops mission analyze --config <file> [--output <file>] [--indent <n>]
orbitops maneuver design --config <file> [--output <file>] [--indent <n>]
orbitops orbit estimate --config <file> [--output <file>] [--indent <n>]
orbitops orbit smooth --config <file> [--output <file>] [--indent <n>]
```

All commands read a JSON configuration file via `--config` and write
structured JSON results to stdout or to `--output`. `--indent` controls
JSON pretty-printing (default: 2 spaces). Non-zero exit codes indicate
failure.

### Model Context Protocol (`orbitops-mcp`)

A local MCP server over stdio transport exposing four tools:

- `mission_analyze` — mission analysis from TLE or initial state
- `maneuver_design` — impulsive transfer design and delta-v/propellant
  budgeting
- `orbit_estimate` — orbit determination (batch, EKF, UKF)
- `orbit_smooth` — RTS smoothing (EKF, UKF)

Each tool has an explicit, documented JSON input schema and returns a
structured result preserving units (km, km/s), reference frames, epochs,
and provenance. No HTTP, FastAPI, or network transport is used.

## Installation

Requires Python 3.12+ and [`uv`](https://docs.astral.sh/uv/).

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate        # Bash/Zsh
# or: .venv\Scripts\Activate.ps1  # PowerShell

uv sync --all-groups
```

Install from the built wheel:

```bash
uv pip install dist/orbitops-1.0.0-py3-none-any.whl
```

Verify:

```bash
orbitops --help
orbitops --version
orbitops-mcp        # starts stdio MCP server; Ctrl-C to stop
```

## Usage Examples

### Mission Analysis (CLI)

`config.json`:

```json
{
  "tle": {
    "line1": "1 00005U 58002B   00179.78495062  .00000023  00000-0  28098-4 0  4753",
    "line2": "2 00005  34.2682 348.7242 1859667 331.7664  19.3264 10.82419157413667     0.00      4320.0        360.00"
  },
  "start_epoch": "2000-06-27T18:50:15",
  "end_epoch": "2000-06-28T00:00:00",
  "sample_interval_seconds": 300.0,
  "analyses": ["ground_track", "access", "eclipse", "events"],
  "station": {
    "name": "MADRID",
    "latitude_deg": 40.4168,
    "longitude_deg": -3.7038,
    "altitude_km": 0.65,
    "min_elevation_deg": 10.0
  }
}
```

```bash
orbitops mission analyze --config config.json --output mission_output.json
```

### Maneuver Design (CLI)

```json
{
  "transfer_type": "hohmann",
  "radius_initial_km": 7000.0,
  "radius_final_km": 42164.0
}
```

```bash
orbitops maneuver design --config config.json --output maneuver_output.json
```

## Units and Reference-Frame Conventions

- Positions: km
- Velocities: km/s
- Time: seconds, ISO 8601 UTC epochs
- Angles: radians (internal), degrees at public interface where documented
- Reference frames: TEME, GCRS, ITRS (explicitly labelled on every state)
- Covariance: km², km²/s, km²/s²

All results carry provenance: frame, epoch, model, software version, and
assumptions.

## Known Limitations

- OrbitOps is an educational and engineering analysis platform. It is **not**
  flight-qualified, certified for operational satellite command-and-control,
  or intended for safety-critical spacecraft operations.
- TLE-derived predictions are mean-element fits, not precise operational
  ephemerides.
- UT1 conversion is rejected rather than extrapolated when an epoch lies
  outside the installed IERS table's coverage.
- MCP server uses stdio transport only; no HTTP, FastAPI, or network
  transport.
- No LLM provider integration; MCP is provider-agnostic.
- Single-satellite analysis only; no constellation scheduling.

## Verification

- Full regression suite: 871 tests passed, 0 failed (commit `68167f9`).
- CLI tests: 33 passed, 0 failed.
- MCP tests: 27 passed, 0 failed.
- Ruff lint and format checks pass.
- Wheel and source distribution build successfully and install cleanly.
