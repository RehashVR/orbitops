# Ground Track

Generate sub-satellite ground tracks with geodetic latitude, longitude, and altitude on the WGS-84 ellipsoid.

## Input

- ITRS states sampled at a specified interval
- Matching epochs
- Earth model (WGS-84)

## Output

Ground track points with:
- Latitude, longitude, altitude (geodetic)
- ITRS Cartesian coordinates (x, y, z)
- Epoch
- Full provenance

## CLI

```bash
orbitops mission analyze --config config.json --analyses ground_track
```
