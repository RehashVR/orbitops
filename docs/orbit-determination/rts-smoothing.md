# RTS Fixed-Interval Smoothing

Rauch-Tung-Striebel (RTS) fixed-interval smoothing refines historical spacecraft states using measurements across the complete observation interval.

## Input

- Filter history (EKF or UKF)
- Observations
- Initial state and covariance

## Output

- Smoothed states at each epoch
- Smoothed covariances at each epoch
- Cross-covariances between consecutive epochs
- Smoothing diagnostics

## Supported Estimators

- EKF RTS smoother
- UKF RTS smoother

## CLI

```bash
orbitops orbit smooth --config config.json --estimator_type ekf
orbitops orbit smooth --config config.json --estimator_type ukf
```
