# Access Windows

Compute ground-station visibility passes (AOS/LOS, maximum elevation, azimuths, slant range, duration).

## Input

- Ground station definition (latitude, longitude, altitude, elevation mask)
- Spacecraft states or TLE
- Analysis start/end epochs
- Sampling interval

## Output

Access windows with:
- AOS (Acquisition of Signal) epoch
- LOS (Loss of Signal) epoch
- Maximum elevation angle and epoch
- Slant range at maximum elevation
- Azimuth at AOS and LOS
- Pass duration
- Full provenance

## CLI

```bash
orbitops mission analyze --config config.json --analyses access
```
