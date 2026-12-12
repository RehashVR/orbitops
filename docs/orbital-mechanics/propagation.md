# Orbital Propagation

OrbitOps provides deterministic orbital propagation with three backends:

## Two-Body Propagation

Universal-variable two-body propagation supports elliptic, parabolic, and hyperbolic orbits. Positions and velocities are propagated deterministically from an initial state vector.

## SGP4/TLE Propagation

SGP4 propagation using Two-Line Element (TLE) sets from sources like CelesTrak. Supports both traditional 5-digit NORAD catalog numbers and newer catalog numbers beyond the legacy TLE limit.

## Numerical Propagation (DOP853)

Numerical propagation using DOP853 integration with composable force models:

- **Central gravity** — Earth's gravitational parameter (μ = 398600.4418 km³/s²)
- **J2 oblateness** — Earth's second zonal harmonic
- **Atmospheric drag** — Exponential atmospheric model
- **Solar radiation pressure** — Solar photon pressure effects
- **Third-body gravity** — Sun and Moon gravitational perturbations

## Usage

```python
from orbitops.core import FramedState, TwoBodyPropagator
from orbitops.core.state_vectors import StateVector

state = FramedState(
    state=StateVector(x=7000.0, y=0.0, z=0.0, vx=0.0, vy=7.546, vz=0.0),
    frame="GCRS",
    epoch="2026-06-01T00:00:00",
    model="two-body",
)
propagator = TwoBodyPropagator()
result = propagator.propagate(state, epoch)
```

## Reference Frames

States are propagated in their declared reference frame. Transform between TEME, GCRS, and ITRS using the frames API with explicit epochs.
