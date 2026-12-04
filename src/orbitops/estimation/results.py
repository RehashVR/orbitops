"""Result models for deterministic batch orbit determination.

Every result records the estimated GCRS state, its covariance, the residuals,
the solver outcome and the assumptions needed to reproduce the calculation.
Covariance is conditional on the stated dynamics, measurement noise and fixed
station coordinates; it is not an accuracy claim against an unmodelled truth.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from astropy.time import Time

from ..core.state import FramedState

__all__ = [
    "ObservabilityDiagnostics",
    "OrbitDeterminationResult",
    "ResidualRecord",
]


def _jsonable(value: object) -> object:
    """Recursively convert result payloads to JSON-compatible primitives."""
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (str, bool, int, float)) or value is None:
        return value
    return str(value)


def _state_dict(state: FramedState) -> dict[str, object]:
    return {
        "frame": state.frame,
        "epoch": state.epoch.isot,
        "model": state.model,
        "x_km": float(state.x),
        "y_km": float(state.y),
        "z_km": float(state.z),
        "vx_km_s": float(state.vx),
        "vy_km_s": float(state.vy),
        "vz_km_s": float(state.vz),
        "provenance": state.provenance,
    }


@dataclass(frozen=True)
class ResidualRecord:
    """One observation's predicted value and residual.

    Attributes:
        observation_id: Identifier of the originating observation.
        epoch: Observation epoch.
        station_id: Ground-station identifier.
        measurement_type: Measurement type.
        observed: Observed value in canonical units.
        predicted: Predicted value in canonical units.
        residual: Predicted minus observed (azimuth wrapped).
        sigma: Measurement standard deviation.
        standardized_residual: ``residual / sigma``.
    """

    observation_id: str
    epoch: Time
    station_id: str
    measurement_type: str
    observed: float
    predicted: float
    residual: float
    sigma: float
    standardized_residual: float

    def to_dict(self) -> dict[str, object]:
        return {
            "observation_id": self.observation_id,
            "epoch": self.epoch.isot,
            "station_id": self.station_id,
            "measurement_type": self.measurement_type,
            "observed": float(self.observed),
            "predicted": float(self.predicted),
            "residual": float(self.residual),
            "sigma": float(self.sigma),
            "standardized_residual": float(self.standardized_residual),
        }


@dataclass(frozen=True)
class ObservabilityDiagnostics:
    """SVD-based observability summary for the final weighted Jacobian."""

    jacobian_rank: int
    singular_values: tuple[float, ...]
    condition_number: float
    covariance_available: bool
    parameter_count: int
    scalar_measurement_count: int
    distinct_epoch_count: int
    arc_seconds: float
    measurement_types: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "jacobian_rank": self.jacobian_rank,
            "singular_values": [float(value) for value in self.singular_values],
            "condition_number": (
                float(self.condition_number) if math.isfinite(self.condition_number) else None
            ),
            "covariance_available": self.covariance_available,
            "parameter_count": self.parameter_count,
            "scalar_measurement_count": self.scalar_measurement_count,
            "distinct_epoch_count": self.distinct_epoch_count,
            "arc_seconds": float(self.arc_seconds),
            "measurement_types": list(self.measurement_types),
        }


@dataclass(frozen=True)
class OrbitDeterminationResult:
    """Outcome of one deterministic batch weighted least-squares fit.

    Attributes:
        estimated_state: Estimated GCRS state at ``reference_epoch``.
        reference_epoch: Epoch of the estimated state.
        covariance: 6x6 covariance [km^2, km^2/s, km^2/s^2] in the parameter
            order ``[x, y, z, vx, vy, vz]``, or ``None`` when it cannot be
            computed from the final Jacobian.
        residuals: One record per scalar observation, in input order.
        initial_state: State the estimator started from, at the reference epoch.
        final_state: State at the final accepted parameter vector (same as
            ``estimated_state``).
        solver_status: Human-readable solver termination status.
        converged: Whether the nonlinear solver terminated on a convergence
            criterion.
        iterations: Number of nonlinear iterations reported by the solver.
        nfev: Number of residual-vector evaluations reported by the solver.
        njev: Number of Jacobian evaluations reported by the solver.
        weighted_residual_norm: Euclidean norm of the weighted residual vector.
        chi_square: Sum of squared standardized residuals.
        dof: Degrees of freedom, ``n_scalar - 6``.
        reduced_chi_square: ``chi_square / dof``, or ``None`` when dof <= 0.
        rms_residual_by_type: Root-mean-square residual per measurement type.
        max_abs_standardized_residual: Largest absolute standardized residual.
        large_standardized_residual_ids: IDs with ``|standardized| > 5``.
        diagnostics: Observability diagnostics.
        propagation_model: Propagation backend name.
        force_model_config: Full force-model and numerical configuration.
        noise_assumptions: Measurement-noise assumptions.
        stations: Station definitions used by the fit.
        iers_quality: Earth-orientation quality per epoch (ISO string key).
        iers_status: Current IERS data availability description.
        numerical_tolerances: Estimator and propagation tolerances.
        warnings: All warnings raised for this result.
        assumptions: Physical and numerical assumptions.
        observation_count: Number of observation records.
        scalar_measurement_count: Number of scalar measurements.
        parameter_count: Number of estimated parameters (six).
    """

    estimated_state: FramedState
    reference_epoch: Time
    covariance: tuple[tuple[float, ...], ...] | None
    residuals: tuple[ResidualRecord, ...]
    initial_state: FramedState
    final_state: FramedState
    solver_status: str
    converged: bool
    iterations: int
    nfev: int
    njev: int
    weighted_residual_norm: float
    chi_square: float
    dof: int
    reduced_chi_square: float | None
    rms_residual_by_type: dict[str, float]
    max_abs_standardized_residual: float
    large_standardized_residual_ids: tuple[str, ...]
    diagnostics: ObservabilityDiagnostics
    propagation_model: str
    force_model_config: dict[str, object]
    noise_assumptions: tuple[str, ...]
    stations: tuple[dict[str, object], ...]
    iers_quality: dict[str, str]
    iers_status: str
    numerical_tolerances: dict[str, object]
    warnings: tuple[str, ...]
    assumptions: tuple[str, ...]
    observation_count: int
    scalar_measurement_count: int
    parameter_count: int

    def to_dict(self) -> dict[str, object]:
        """Convert the result to a JSON-compatible dictionary."""
        return {
            "estimated_state": _state_dict(self.estimated_state),
            "reference_epoch": self.reference_epoch.isot,
            "covariance": (
                None
                if self.covariance is None
                else [[float(value) for value in row] for row in self.covariance]
            ),
            "residuals": [record.to_dict() for record in self.residuals],
            "initial_state": _state_dict(self.initial_state),
            "final_state": _state_dict(self.final_state),
            "solver_status": self.solver_status,
            "converged": self.converged,
            "iterations": self.iterations,
            "nfev": self.nfev,
            "njev": self.njev,
            "weighted_residual_norm": float(self.weighted_residual_norm),
            "chi_square": float(self.chi_square),
            "dof": self.dof,
            "reduced_chi_square": (
                None if self.reduced_chi_square is None else float(self.reduced_chi_square)
            ),
            "rms_residual_by_type": {
                key: float(value) for key, value in self.rms_residual_by_type.items()
            },
            "max_abs_standardized_residual": float(self.max_abs_standardized_residual),
            "large_standardized_residual_ids": list(self.large_standardized_residual_ids),
            "diagnostics": self.diagnostics.to_dict(),
            "propagation_model": self.propagation_model,
            "force_model_config": _jsonable(self.force_model_config),
            "noise_assumptions": list(self.noise_assumptions),
            "stations": _jsonable(self.stations),
            "iers_quality": dict(self.iers_quality),
            "iers_status": self.iers_status,
            "numerical_tolerances": _jsonable(self.numerical_tolerances),
            "warnings": list(self.warnings),
            "assumptions": list(self.assumptions),
            "observation_count": self.observation_count,
            "scalar_measurement_count": self.scalar_measurement_count,
            "parameter_count": self.parameter_count,
            "units": {
                "position": "km",
                "velocity": "km/s",
                "range": "km",
                "range_rate": "km/s",
                "angle": "rad",
                "covariance": "km^2, km^2/s, km^2/s^2",
            },
        }
