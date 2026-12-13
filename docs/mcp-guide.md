# MCP Guide

OrbitOps provides a Model Context Protocol (MCP) server (`orbitops-mcp`)
that exposes the four major engineering workflows as MCP tools over stdio
transport. The server delegates all computational logic to the shared
service layer used by the CLI — no aerospace calculations are performed
inside the MCP adapter.

## Installation

Install OrbitOps per [Installation](INSTALL.md). The `orbitops-mcp`
console script is installed automatically:

```bash
orbitops-mcp
```

The server starts on stdio transport and waits for MCP client connections.
Use Ctrl-C to stop.

## Transport

The server uses **stdio transport** only. No HTTP, WebSocket, or network
transport is supported or planned.

## Tool Reference

Four tools are available:

### 1. `mission_analyze`

Satellite mission analysis from a TLE or initial orbital state. Supports
orbital propagation, ground-track generation, ground-station access
analysis, eclipse prediction, and orbital-event detection. Only analyses
listed in `analyses` are executed.

**Input:**

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `tle` | object | No* | TLE element set: `{"line1": "...", "line2": "..."}` |
| `state` | object | No* | Initial orbital state (see State object below) |
| `start_epoch` | string | Yes | Analysis start epoch (ISO 8601 UTC) |
| `end_epoch` | string | Yes | Analysis end epoch (ISO 8601 UTC) |
| `sample_interval_seconds` | number | No | Sampling cadence in seconds (default: 60.0) |
| `analyses` | array | No | Subset of `["ground_track", "access", "eclipse", "events"]` |
| `station` | object | No | Ground station (required if `access` is in `analyses`) |

\* Either `tle` or `state` must be provided.

**State object:**

| Field | Type | Description |
|-------|------|-------------|
| `state` | object | Cartesian state: `{"x": ..., "y": ..., "z": ..., "vx": ..., "vy": ..., "vz": ...}` (km, km/s) |
| `frame` | string | Reference frame: `"GCRS"` or `"TEME"` (default: `"GCRS"`) |
| `epoch` | string | State epoch (ISO 8601 UTC) |
| `model` | string | Propagation model label (default: `"two-body"`) |
| `provenance` | string | Provenance string (default: `"mcp"`) |

**Output:** Structured result with `mission_analysis` (containing requested
analyses) and `config_echo`. Positions in km, velocities in km/s, epochs in
ISO 8601 UTC.

### 2. `maneuver_design`

Impulsive orbital transfer design and delta-v/propellant budgeting.
Supports Hohmann, bi-elliptic, plane change, combined plane change,
Lambert targeting, and maneuver-sequence execution.

**Input:**

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `transfer_type` | string | No | `"hohmann"`, `"bi_elliptic"`, `"plane_change"`, `"combined"`, `"lambert"`, `"sequence"` (default: `"hohmann"`) |
| `radius_initial_km` | number | No | Initial orbit radius [km] (hohmann, bi_elliptic) |
| `radius_final_km` | number | No | Final orbit radius [km] (hohmann, bi_elliptic) |
| `radius_intermediate_km` | number | No | Intermediate radius [km] (bi_elliptic) |
| `radius_km` | number | No | Orbit radius [km] (plane_change) |
| `inclination_change_rad` | number | No | Inclination change [rad] (plane_change, combined) |
| `r1` | array[number] | No | Departure position [km] (lambert) |
| `r2` | array[number] | No | Arrival position [km] (lambert) |
| `tof_seconds` | number | No | Time of flight [s] (lambert) |
| `short` | boolean | No | Short-way Lambert solution (default: true) |
| `initial_state` | object | No | Initial state (sequence) |
| `maneuvers` | array | No | Maneuver list (sequence) |
| `initial_epoch` | string | No | Initial epoch for sequence (ISO 8601) |
| `final_epoch` | string | No | Final epoch for sequence (ISO 8601) |
| `mu_km3_s2` | number | No | Earth gravitational parameter (default: 398600.4418) |

**Output:** Structured result with `maneuver_design` (containing transfer or
sequence details) and `config_echo`. Delta-v in km/s, time in seconds.

### 3. `orbit_estimate`

Orbit determination from ground-station observations. Supports batch
weighted least squares, sequential EKF, and sequential UKF estimation.

**Input:**

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `method` | string | No | `"batch"`, `"ekf"`, or `"ukf"` (default: `"batch"`) |
| `observations` | array | Yes | List of observation objects |
| `initial_state` | object | Yes | Initial state estimate |
| `reference_epoch` | string | No | Required for `batch` method (ISO 8601) |
| `initial_epoch` | string | No | Required for `ekf`/`ukf` methods (ISO 8601) |
| `initial_covariance` | object | Yes | 6x6 covariance: `{"matrix": [[...], ...]}` |
| `propagator` | string | No | `"two_body"` or `"dop853"` (default: `"two_body"`) |
| `measurement_noise` | object | No | Measurement noise configuration |
| `process_noise` | object | No | Process noise: `{"Qa": ...}` |
| `alpha`, `beta`, `kappa` | number | No | UKF parameters (defaults: 1.0, 2.0, 0.0) |

**Observation object:**

| Field | Type | Description |
|-------|------|-------------|
| `observation_id` | string | Unique identifier |
| `station` | string or object | Station name (`"MADRID"`, `"CANBERRA"`, `"NAIROBI"`) or full definition |
| `epoch` | string | Observation epoch (ISO 8601 UTC) |
| `measurement_type` | string | `"range"`, `"range_rate"`, `"azimuth"`, or `"elevation"` |
| `value` | number | Observed value |
| `sigma` | number | Measurement standard deviation (> 0) |

**Output:** Structured result with `orbit_estimate` containing method-specific
results (`batch`, `ekf`, or `ukf`), estimated state, covariance, residuals,
diagnostics, and provenance.

### 4. `orbit_smooth`

Rauch-Tung-Striebel fixed-interval smoothing on EKF or UKF filter history.

**Input:** Same as `orbit_estimate` but with `estimator_type` (`"ekf"` or
`"ukf"`, default: `"ekf"`) instead of `method`.

**Output:** Structured result with `orbit_smoothing` containing smoothed
states, covariances, cross-covariances, and diagnostics.

## Output Contracts

All tool outputs are JSON-serializable and follow this structure:

```json
{
  "ok": true,
  "result": {
    "<workflow_key>": { ... },
    "config_echo": { ... }
  }
}
```

On error:

```json
{
  "ok": false,
  "error": "<error message>"
}
```

Units are preserved: positions in km, velocities in km/s, epochs in ISO 8601
UTC, covariance in [km², km²/s, km²/s²]. Reference frames and provenance
are included in every result.

## Error Handling

Invalid inputs produce appropriate MCP errors:

- Schema validation errors (missing required fields, wrong types) are
  caught by the MCP input validator and returned as `ToolError`.
- Computational failures (propagation failures, non-convergence) are
  caught by the tool wrapper and returned as `{"ok": false, "error": "..."}`.
- Computational failures are never reported as successful responses.

## Security Restrictions

- Stdio transport only — no network access.
- No arbitrary shell command execution.
- No arbitrary filesystem access.
- No arbitrary Python code execution from tool arguments.
- No API keys or external model-provider dependencies.
- No remote network calls during tool execution.
- Local-first and deterministic.

## Client Configuration Example

### OpenCode MCP Configuration

Add to your OpenCode MCP client configuration:

```json
{
  "mcpServers": {
    "orbitops": {
      "command": "orbitops-mcp",
      "args": []
    }
  }
}
```

The server communicates over stdio. No environment variables or API keys
are required.

## Testing

MCP tests are located in `tests/mcp/`. Run them with:

```bash
uv run pytest tests/mcp/ -ra -q
```

Tests verify server startup, tool discovery, all four tool invocations,
error handling, output serialization, determinism, and CLI compatibility.

## Relationship to CLI

The MCP server and CLI share the same service layer in
`orbitops.cli.services`. Both interfaces call into the same functions,
so results are identical for equivalent inputs. No engineering workflow
is implemented twice.
