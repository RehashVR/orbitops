# Coordinate Transformations

Transform between TEME, GCRS, and ITRS reference frames using the frames API.

## Available Transformations

| Transformation | Description |
|----------------|-------------|
| TEME → GCRS | TLE frame to modern celestial frame |
| TEME → ITRS | TLE frame to Earth-fixed frame |
| GCRS → ITRS | Celestial frame to Earth-fixed frame |
| ITRS → GCRS | Earth-fixed to celestial frame |
| ITRS → TEME | Earth-fixed to TLE frame |
| GCRS → TEME | Celestial to TLE frame |

## Usage

```python
from orbitops.core import FramedState

# Transform between frames
state_gcrs = state_teme.transform_to("GCRS", epoch)
state_itrs = state_gcrs.transform_to("ITRS", epoch)
```

## Frame Validation

Frame transformations require explicit epochs and validate that the source frame matches the expected input frame.
