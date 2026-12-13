# Eclipse Prediction

Compute Earth-shadow intervals (sunlight, penumbra, umbra) with ingress/egress event times and regime durations.

## Input

- Spacecraft states or TLE
- Analysis start/end epochs
- Sample interval

## Output

Eclipse intervals with:
- Start and end epochs
- Regime (sunlit, penumbra, umbra)
- Duration
- Full provenance

## CLI

```bash
orbitops mission analyze --config config.json --analyses eclipse
```
