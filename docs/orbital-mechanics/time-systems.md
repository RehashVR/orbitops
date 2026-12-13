# Time Systems

OrbitOps supports four Earth-centered time systems:

| Time System | Description | Use Case |
|-------------|-------------|----------|
| **UTC** | Coordinated Universal Time | Civil time, leap seconds |
| **TAI** | International Atomic Time | Continuous atomic time, no leap seconds |
| **TT** | Terrestrial Time | Dynamical time, orbital calculations |
| **UT1** | Universal Time 1 | Earth rotation angle, sidereal time |

## Leap Seconds

Leap seconds are applied according to the IERS table. UT1 conversion is rejected rather than extrapolated when an epoch lies outside the installed IERS table's coverage.

## Split Julian Dates

High-precision split Julian Dates are used internally to avoid floating-point precision loss at high epochs.
