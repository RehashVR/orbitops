# CLI Guide

OrbitOps provides a command-line interface (`orbitops`) for running the major
engineering workflows without writing Python scripts. The CLI wraps the
existing deterministic computation modules and produces structured JSON output.

## Installation

Install OrbitOps per [Installation](INSTALL.md). The `orbitops` console script
is installed automatically:

```bash
orbitops --help
orbitops --version
```

## Command hierarchy

```
orbitops
├── --help
├── --version
├── mission analyze --config <file> [--output <file>] [--indent <n>]
├── maneuver design --config <file> [--output <file>] [--indent <n>]
├── orbit estimate --config <file> [--output <file>] [--indent <n>]
└── orbit smooth --config <file> [--output <file>] [--indent <n>]
```

All commands read a JSON configuration file via `--config` and write results
as JSON to stdout or to `--output`. `--indent` controls JSON pretty-printing
(default: 2 spaces).

Diagnostic messages go to stderr; machine-readable JSON goes to stdout.
Non-zero exit codes indicate failure.

## Configuration schemas

### Mission analysis: `orbitops mission analyze`

Run mission analysis from a TLE or an explicit initial orbital state.

**Required:** Either `tle` or `state`.

| Key | Type | Description |
|-----|------|-------------|
| `tle` | object or string | TLE element set. Object form: `{"line1": "...", "line2": "..."}`. List form: `["line1", "line2"]`. String form: two-line TLE text. |
| `state` | object | Initial orbital state. See "State object" below. |
| `start_epoch` | string | Analysis start epoch (ISO 8601, UTC). |
| `end_epoch` | string | Analysis end epoch (ISO 8601, UTC). |
| `sample_interval_seconds` | number | Sampling cadence in seconds (default: 60.0). |
| `event_tolerance_seconds` | number | Event refinement tolerance (default: 1e-3). |
| `detection_resolution_seconds` | number | Shortest guaranteed detectable pass (default: sample interval). |
| `analyses` | array | Subset of `["ground_track", "access", "eclipse", "events"]` (default: all). |
| `station` | object | Ground station for access analysis. Required if `"access"` is in `analyses`. See "Station object" below. |

**State object:**

| Key | Type | Description |
|-----|------|-------------|
| `state` | object | Cartesian state with `x`, `y`, `z`, `vx`, `vy`, `vz` (km, km/s). |
| `frame` | string | Reference frame: `"GCRS"` or `"TEME"` (default: `"GCRS"`). |
| `epoch` | string | State epoch (ISO 8601, UTC). |
| `model` | string | Propagation model label (default: `"two-body"`). |
| `provenance` | string | Provenance string (default: `"cli"`). |

**Station object:**

| Key | Type | Description |
|-----|------|-------------|
| `name` | string | Station identifier (default: `"STATION"`). |
| `latitude_deg` | number | Geodetic latitude (degrees, north positive). |
| `longitude_deg` | number | Geodetic longitude (degrees, east positive). |
| `altitude_km` | number | Height above WGS-84 ellipsoid (default: 0.0). |
| `min_elevation_deg` | number | Elevation mask (default: 10.0). |

**Example:**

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

### Maneuver design: `orbitops maneuver design`

Design impulsive transfers and compute delta-v/propellant budgets.

**Required:** `transfer_type` and the parameters for that type.

| Key | Type | Description |
|-----|------|-------------|
| `transfer_type` | string | One of: `"hohmann"`, `"bi_elliptic"`, `"plane_change"`, `"combined"`, `"lambert"`, `"sequence"`. |
| `mu_km3_s2` | number | Gravitational parameter (default: 398600.4418). |

**Hohmann:**

| Key | Type | Description |
|-----|------|-------------|
| `radius_initial_km` | number | Initial circular orbit radius (km). |
| `radius_final_km` | number | Final circular orbit radius (km). |

**Bi-elliptic:**

| Key | Type | Description |
|-----|------|-------------|
| `radius_initial_km` | number | Initial circular orbit radius (km). |
| `radius_final_km` | number | Final circular orbit radius (km). |
| `radius_intermediate_km` | number | Intermediate apsis radius (km). |

**Plane change / Combined:**

| Key | Type | Description |
|-----|------|-------------|
| `radius_km` | number | Orbit radius (km) — plane change only. |
| `radius_initial_km` | number | Initial radius (km) — combined only. |
| `radius_final_km` | number | Final radius (km) — combined only. |
| `inclination_change_rad` | number | Plane-change angle (radians). |

**Lambert:**

| Key | Type | Description |
|-----|------|-------------|
| `r1` | array | Departure position `[x, y, z]` (km). |
| `r2` | array | Arrival position `[x, y, z]` (km). |
| `tof_seconds` | number | Time of flight (seconds). |
| `short` | boolean | Short-way transfer (default: `true`). |

**Sequence:**

| Key | Type | Description |
|-----|------|-------------|
| `initial_state` | object | Initial state (see "State object" above). |
| `initial_epoch` | string | Sequence start epoch (ISO 8601, UTC). |
| `final_epoch` | string | Final analysis epoch (ISO 8601, UTC). |
| `maneuvers` | array | Ordered list of impulsive maneuvers. See "Maneuver object" below. |
| `coast_model` | string | `"two_body"` or `"dop853"` (default: `"two_body"`). |
| `isp_seconds` | number | Specific impulse (seconds) for propellant budgeting. |
| `dry_mass_kg` | number | Dry mass (kg). |
| `initial_mass_kg` | number | Initial mass (kg). |
| `force_models` | array | Force model list (DOP853 coast only). |

**Maneuver object:**

| Key | Type | Description |
|-----|------|-------------|
| `epoch` | string | Maneuver epoch (ISO 8601, UTC). |
| `delta_v_km_s` | array | Delta-v vector `[vx, vy, vz]` (km/s). |
| `frame` | string | Delta-v frame: `"GCRS"` or `"RTN"` (default: `"GCRS"`). |

### Orbit determination: `orbitops orbit estimate`

Run batch weighted least-squares, sequential EKF, or sequential UKF estimation.

**Method selection:** `method` — `"batch"` (default), `"ekf"`, or `"ukf"`.

| Key | Type | Description |
|-----|------|-------------|
| `method` | string | Estimation method. |
| `initial_state` | object | Initial state (see "State object" above). |
| `initial_covariance` | array | 6×6 covariance matrix (km², km²/s, km²/s²). |
| `observations` | array | List of observation objects. See "Observation object" below. |
| `propagator` | string | `"two_body"` or `"dop853"` (default: `"two_body"`). |
| `reference_epoch` | string | Reference epoch for batch (ISO 8601, UTC). |
| `initial_epoch` | string | Initial epoch for sequential filters (ISO 8601, UTC). |
| `measurement_noise` | object | Measurement-type → sigma mapping. |
| `process_noise` | object | Process-noise config: `{"Qa": [[qa11, qa12, qa13], ...]}`. |
| `position_scale_km` | number | Batch position scale (default: 1.0). |
| `velocity_scale_km_s` | number | Batch velocity scale (default: 1e-3). |
| `ftol`, `xtol`, `gtol` | number | Batch solver tolerances (default: 1e-10). |
| `max_nfev` | integer | Batch max function evaluations (default: 200). |
| `alpha`, `beta`, `kappa` | number | UKF sigma-point parameters (defaults: 1.0, 2.0, 0.0). |

**Observation object:**

| Key | Type | Description |
|-----|------|-------------|
| `observation_id` | string | Unique observation identifier. |
| `station` | string | Station identifier (must match a known station). |
| `epoch` | string | Observation epoch (ISO 8601, UTC). |
| `measurement_type` | string | `"range"`, `"range_rate"`, `"azimuth"`, or `"elevation"`. |
| `value` | number | Observed value (km, km/s, or rad). |
| `sigma` | number | Standard deviation (same units as value). |

### Orbit smoothing: `orbitops orbit smooth`

Run RTS fixed-interval smoothing on EKF or UKF filter results.

**Required:** `estimator_type` — `"ekf"` or `"ukf"`.

Uses the same configuration keys as `orbit estimate` plus `estimator_type`.
Smoothing runs the filter first, then applies the backward RTS recursion.
Smoothed results use compatible filter history — incomplete or incompatible
histories are rejected by the underlying smoother with a clear error.

## Output structure

All commands produce JSON with a top-level object containing:

- A domain-specific result key (e.g. `"mission_analysis"`,
  `"maneuver_design"`, `"orbit_estimate"`, `"orbit_smoothing"`).
- `"config_echo"`: the key configuration values used.

All epochs are ISO 8601 strings. Positions are in km, velocities in km/s,
angles in radians (internal) or degrees (user-facing). Covariances are in
km² / km²/s / km²/s². Provenance records frame, epoch, model, and
computation details.

## Error handling

- Invalid JSON config → exit code 1, error message on stderr.
- Missing config file → exit code 1, error message on stderr.
- Missing or invalid required keys → exit code 1, error message on stderr.
- Computational failures → exit code 1, error message on stderr.
- JSON output is written to stdout only on success (exit code 0).

## Units and reference-frame conventions

- Position: kilometres (km)
- Velocity: kilometres per second (km/s)
- Time: seconds (s), ISO 8601 epochs (UTC)
- Gravitational parameter: km³/s²
- Angles: radians internally; degrees at the user interface
- Frames: GCRS, TEME, ITRS — explicitly labelled on every state
- Range rate: closing rate, positive when range decreases
- Azimuth: degrees east of true north (0=N, 90=E, 180=S, 270=W)
- Elevation: degrees above the local geometric horizon

## Limitations

- The CLI is a thin wrapper over the existing Python API; no new
  astrodynamics algorithms are introduced.
- MCP server, FastAPI HTTP API, and web dashboard are not implemented.
- Station identifiers in observations must match stations known to the
  estimation layer; the CLI does not maintain a station registry.
- No LLM or AI copilot functionality is available.
