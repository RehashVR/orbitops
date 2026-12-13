# Quick Start

Get started with OrbitOps in minutes.

## 1. Install

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv sync --all-groups
```

## 2. Run the CLI

```bash
orbitops --help
orbitops --version
orbitops mission analyze --help
orbitops maneuver design --help
orbitops orbit estimate --help
orbitops orbit smooth --help
```

## 3. Run mission analysis

Create a configuration file (`config.json`):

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

Run:

```bash
orbitops mission analyze --config config.json --output mission_output.json
```

## 4. Run maneuver design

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

## 5. Run orbit estimation

```json
{
  "method": "batch",
  "initial_state": {
    "state": {"x": 7000.0, "y": 0.0, "z": 0.0, "vx": 0.0, "vy": 7.546, "vz": 0.0},
    "frame": "GCRS",
    "epoch": "2026-06-01T00:00:00",
    "model": "two-body",
    "provenance": "quickstart"
  },
  "reference_epoch": "2026-06-01T00:00:00",
  "initial_covariance": {
    "matrix": [
      [100.0, 0.0, 0.0, 0.0, 0.0, 0.0],
      [0.0, 100.0, 0.0, 0.0, 0.0, 0.0],
      [0.0, 0.0, 100.0, 0.0, 0.0, 0.0],
      [0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
      [0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
      [0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
    ]
  },
  "observations": [
    {
      "observation_id": "madrid_1",
      "station": "MADRID",
      "epoch": "2026-06-01T01:00:00",
      "measurement_type": "range",
      "value": 7001.0,
      "sigma": 0.01
    }
  ]
}
```

```bash
orbitops orbit estimate --config config.json --output estimate_output.json
```

## 6. Run orbit smoothing

```json
{
  "estimator_type": "ekf",
  "initial_state": {
    "state": {"x": 7000.0, "y": 0.0, "z": 0.0, "vx": 0.0, "vy": 7.546, "vz": 0.0},
    "frame": "GCRS",
    "epoch": "2026-06-01T00:00:00",
    "model": "two-body",
    "provenance": "quickstart"
  },
  "initial_epoch": "2026-06-01T00:00:00",
  "initial_covariance": {
    "matrix": [
      [100.0, 0.0, 0.0, 0.0, 0.0, 0.0],
      [0.0, 100.0, 0.0, 0.0, 0.0, 0.0],
      [0.0, 0.0, 100.0, 0.0, 0.0, 0.0],
      [0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
      [0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
      [0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
    ]
  },
  "observations": [
    {
      "observation_id": "madrid_1",
      "station": "MADRID",
      "epoch": "2026-06-01T01:00:00",
      "measurement_type": "range",
      "value": 7001.0,
      "sigma": 0.01
    }
  ]
}
```

```bash
orbitops orbit smooth --config config.json --output smooth_output.json
```

## Next steps

- Read the [CLI Guide](cli-guide.md) for complete command reference.
- Read the [MCP Integration Guide](mcp-guide.md) for AI agent integration.
- Explore the [System Architecture](system/architecture.md) for design details.
