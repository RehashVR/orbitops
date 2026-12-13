# Reference Frames

OrbitOps supports three Earth-centered reference frames:

| Frame | Description | Use Case |
|-------|-------------|----------|
| **TEME** | True Equator Mean Equinox | SGP4/TLE propagation, NORAD catalog data |
| **GCRS** | Geocentric Celestial Reference System | Modern orbit determination, ICRF-aligned |
| **ITRS** | International Terrestrial Reference System | Ground-referenced analysis, ground tracks, access windows |

## Frame Transformations

Transform between frames using the frames API. Transformations require explicit epochs and are deterministic.

```python
from orbitops.core import FramedState

state_teme = FramedState(...)
state_gcrs = state_teme.with_frame("GCRS")  # Relabel only - no coordinate transform
```

## Frame Rules

- **FramedState** carries explicit frame, epoch, model, and provenance metadata
- States cannot be mixed between incompatible frames without explicit transformation
- Frame transforms reject states whose frame label does not match the expected source frame
