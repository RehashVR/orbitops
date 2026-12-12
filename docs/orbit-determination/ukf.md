# Sequential UKF

Unscented Kalman Filter orbit determination with sigma-point propagation.

## Input

- Initial state and covariance
- Observations
- Initial epoch
- Propagation backend
- Optional process noise and measurement noise
- UKF parameters (alpha, beta, kappa)

## Output

- Corrected state at each epoch
- Corrected covariance at each epoch
- Sigma-point validation
- Linear Kalman filter reference comparison

## CLI

```bash
orbitops orbit estimate --config config.json --method ukf
```
