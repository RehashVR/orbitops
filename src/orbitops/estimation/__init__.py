"""Deterministic batch orbit determination from ground-station observations.

Public API:
    from orbitops.estimation import (
        Observation, BatchLeastSquaresEstimator,
        TwoBodyPropagation, NumericalPropagation, compute_covariance,
    )

Scope: batch weighted least squares for range, range rate, azimuth and
elevation. Sequential filters, angles-only initial orbit determination and
measurement-bias estimation are deliberately absent.
"""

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
    "CovarianceEstimate",
    "EstimationError",
    "ResidualEvaluator",
    "compute_covariance",
    # Results
    "ObservabilityDiagnostics",
    "OrbitDeterminationResult",
    "ResidualRecord",
]
