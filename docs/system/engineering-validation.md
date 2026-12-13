# Engineering Validation

OrbitOps validation strategy:

| Validation | Method | Reference |
|------------|--------|-----------|
| Two-body propagation | DOP853 comparison | Conservation invariants |
| SGP4/TLE propagation | Vallado AIAA 2006-6753 | 666 verification vectors |
| Time systems | Leap-second history | IERS validity policy |
| Reference frames | Round-trip rotation | Physical rotation checks |
| Ground track | Analytical reference | Orbit geometry |
| Access windows | Mask-crossing residual | Boundary cases |
| Eclipse | Conical geometry | Independent verification |
| Orbital events | Geometric references | Independent verification |
| Maneuvers | Transfer geometry | Propagator-consistent Lambert |
| Batch OD | Monte Carlo | SVD covariance checks |
| EKF | NIS/NEES diagnostics | Joseph-form covariance |
| UKF | Sigma-point validation | Linear-KF reference |
| RTS smoothing | Linear RTS reference | Boundary conditions |

## Determinism

Identical inputs produce identical outputs. All computations are deterministic with fixed seeds where applicable.
