# Batch Weighted Least Squares

Deterministic batch orbit determination from ground-station observations using weighted least squares with SVD covariance and observability diagnostics.

## Input

- Observations (range, range-rate, azimuth, elevation)
- Initial state estimate
- Initial 6×6 covariance matrix
- Reference epoch
- Propagation backend

## Output

- Estimated GCRS state at reference epoch
- 6×6 covariance matrix
- Convergence status and iterations
- Weighted residual RMS, chi-square, reduced chi-square
- Observability diagnostics (rank, singular values, condition number)
- Warnings and provenance

## CLI

```bash
orbitops orbit estimate --config config.json --method batch
```
