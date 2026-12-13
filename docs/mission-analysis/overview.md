# Mission Analysis Overview

OrbitOps mission analysis provides ground-referenced analysis capabilities:

| Analysis | Description | Status |
|----------|-------------|--------|
| Ground track | Sub-satellite ground tracks on WGS-84 ellipsoid | Implemented |
| Access windows | Ground-station visibility passes (AOS/LOS, max elevation) | Implemented |
| Eclipse prediction | Sunlight / penumbra / umbra intervals | Implemented |
| Orbital events | Node crossings, perigee, apogee detection | Implemented |

## Input

Mission analysis accepts either a TLE element set or an explicit initial orbital state, plus analysis start/end epochs and sampling interval.

## Output

All results carry full provenance: frame, epoch, model, sampling interval, Earth model, IERS quality, assumptions, and warnings.
