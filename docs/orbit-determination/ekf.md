# Sequential EKF

Extended Kalman Filter orbit determination with sequential measurement processing.

## Input

- Initial state and covariance
- Observations
- Initial epoch
- Propagation backend
- Optional process noise and measurement noise

## Output

- Corrected state at each epoch
- Corrected covariance at each epoch
- Innovation, innovation covariance, Kalman gain per epoch
- Normalized innovation squared (NIS) diagnostics
- Filter convergence status

## CLI

```bash
orbitops orbit estimate --config config.json --method ekf
```
