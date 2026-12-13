# Orbit Determination Overview

OrbitOps provides deterministic orbit determination from ground-station observations:

| Method | Description | Status |
|--------|-------------|--------|
| Batch weighted least squares | Deterministic fit from range, range-rate, azimuth, elevation | Implemented |
| Sequential EKF | Extended Kalman Filter with NIS/NEES diagnostics | Implemented |
| Sequential UKF | Unscented Kalman Filter with sigma-point validation | Implemented |
| RTS smoothing | EKF and UKF fixed-interval smoothing | Implemented |

## Input

- Ground-station observations (station, epoch, measurement type, value, sigma)
- Initial state estimate (position, velocity, frame, epoch)
- Initial 6×6 covariance matrix
- Reference epoch (batch) or initial epoch (EKF/UKF)
- Propagation backend (two-body or DOP853)

## Output

- Estimated state [km, km/s]
- Covariance matrix [km², km²/s, km²/s²]
- Residuals and diagnostics
- Observability diagnostics (batch)
- Solver provenance
