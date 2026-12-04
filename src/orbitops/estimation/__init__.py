"""Deterministic batch orbit determination from ground-station observations.

Public API:
    from orbitops.estimation import (
        Observation, BatchLeastSquaresEstimator,
        compute_covariance,
    )

Scope: batch weighted least squares for range, range rate, azimuth and
elevation.
"""

from .ekf.__init__ import (
    EKFDiagnostics,
    EKFResult,
    ExtendedKalmanFilter,
    process_noise,
    state_transition_matrix,
)
from .estimation import (
    BatchLeastSquaresEstimator,
    CovarianceEstimate,
    EstimationError,
    ResidualEvaluator,
    compute_covariance,
)
from .measurement import (
    MEASUREMENT_MODEL_ASSUMPTIONS,
    TopocentricFrame,
    predict_from_frame,
    predict_observation,
    topocentric_frame,
    topocentric_measurements,
)
from .observations import (
    MEASUREMENT_TYPES,
    MEASUREMENT_UNITS,
    Observation,
    ObservationError,
    azimuth_difference,
    measurement_residual,
    validate_observations,
)
from .propagation import (
    NumericalPropagation,
    PropagationError,
    StatePropagator,
    TwoBodyPropagation,
    epoch_key,
)
from .results import ObservabilityDiagnostics, OrbitDeterminationResult, ResidualRecord

__all__ = [
    # Observations
    "MEASUREMENT_TYPES",
    "MEASUREMENT_UNITS",
    "Observation",
    "ObservationError",
    "azimuth_difference",
    "measurement_residual",
    "validate_observations",
    # Measurement model
    "MEASUREMENT_MODEL_ASSUMPTIONS",
    "TopocentricFrame",
    "predict_from_frame",
    "predict_observation",
    "topocentric_frame",
    "topocentric_measurements",
    # Propagation backends
    "NumericalPropagation",
    "PropagationError",
    "StatePropagator",
    "TwoBodyPropagation",
    "epoch_key",
    # Estimation
    "BatchLeastSquaresEstimator",
    "ExtendedKalmanFilter",
    "CovarianceEstimate",
    "EstimationError",
    "ResidualEvaluator",
    "compute_covariance",
    "EKFDiagnostics",
    "EKFResult",
    "process_noise",
    "state_transition_matrix",
    # Results
    "ObservabilityDiagnostics",
    "OrbitDeterminationResult",
    "ResidualRecord",
]
