# Orbital Events

Detect orbital events including node crossings, perigee, and apogee with direction-aware classification.

## Input

- Spacecraft states or TLE
- Analysis start/end epochs
- Sample interval

## Output

Orbital events with:
- Epoch
- Event kind (node crossing, perigee, apogee)
- Position and velocity at event
- Direction-aware classification
- Full provenance

## CLI

```bash
orbitops mission analyze --config config.json --analyses events
```
