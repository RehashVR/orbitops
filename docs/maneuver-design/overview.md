# Maneuver Design Overview

OrbitOps provides impulsive orbital transfer design and delta-v/propellant budgeting:

| Transfer Type | Description | Status |
|---------------|-------------|--------|
| Hohmann | Two-impulse circular-to-circular transfer | Implemented |
| Bi-elliptic | Three-impulse transfer via intermediate orbit | Implemented |
| Plane change | Inclination change at circular orbit | Implemented |
| Combined | Combined plane change and radius change | Implemented |
| Lambert | Boundary-value targeting (r1 → r2 in time-of-flight) | Implemented |
| Maneuver sequence | Coast + burn + mass depletion execution | Implemented |

## Delta-V Budgeting

All maneuvers produce delta-v budgets with total delta-v, transfer time, and provenance.

## Propellant Estimation

Propellant consumption is computed using the rocket equation with configurable specific impulse and dry mass.
