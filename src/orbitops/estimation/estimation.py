"""Deterministic batch weighted least-squares orbit determination.

The estimated parameters are the six Cartesian GCRS components
``[x, y, z, vx, vy, vz]`` at a caller-supplied reference epoch. Every
observation enters an ordinary weighted least-squares cost:

    minimize sum_i ((predicted_i - observed_i) / sigma_i)**2

Prediction propagates the candidate state to each exact observation epoch with
the configured backend, transforms to ITRS once per epoch, and evaluates the
mission topocentric geometry. A single propagation per distinct epoch is
shared by all observations at that epoch.

The nonlinear solve uses :func:`scipy.optimize.least_squares` (trust-region
reflective) with a scale-aware central-difference Jacobian. Position and
velocity use separate physical step sizes through a common dimensionless
parameter scaling, so one increment is never shared across quantities with
different units.

Covariance comes from the SVD of the final weighted Jacobian; normal equations
are never inverted. If the Jacobian is rank deficient, no covariance is
reported rather than a fabricated one.

Scope: no EKF/UKF, no sequential or smoother estimation, no angles-only
initial orbit determination, no measurement-bias or station-coordinate
estimation, no drag/SRP parameter estimation, no cross-channel measurement
correlation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np
from astropy.time import Time
from scipy.optimize import least_squares

from ..core.dynamics import ForceModel
from ..core.frames import FrameStateError
from ..core.state import FramedState
from ..core.state_vectors import StateVector
from ..core.time.time_systems import eop_quality, iers_status
from .measurement import (
    MEASUREMENT_MODEL_ASSUMPTIONS,
    predict_from_frame,
    topocentric_frame,
)
from .observations import Observation, measurement_residual, validate_observations
from .propagation import (
    NumericalPropagation,
    PropagationError,
    StatePropagator,
    TwoBodyPropagation,
    epoch_key,
)
from .results import ObservabilityDiagnostics, OrbitDeterminationResult, ResidualRecord

__all__ = [
    "BatchLeastSquaresEstimator",
    "CovarianceEstimate",
    "EstimationError",
    "ResidualEvaluator",
    "compute_covariance",
]

#: Scale of one position parameter [km]. The optimizer works in units of this
#: scale so position and velocity are numerically comparable.
DEFAULT_POSITION_SCALE_KM = 1.0

#: Scale of one velocity parameter [km/s]. Chosen so a 7 km/s LEO velocity has
#: a similar dimensionless magnitude to a 7000 km position.
DEFAULT_VELOCITY_SCALE_KM_S = 1.0e-3

#: Relative central-difference step in scaled parameter space.
DEFAULT_FD_REL_STEP = 1.0e-6

#: Absolute epoch match tolerance between the reference epoch and initial state [s].
_EPOCH_MATCH_TOLERANCE_SECONDS = 1.0e-9

#: Jacobian condition number above which the geometry is reported as poor.
CONDITION_NUMBER_WARNING = 1.0e10

#: Arcs shorter than this are reported as short [s].
SHORT_ARC_SECONDS = 120.0

#: Reduced chi-square above which residuals are reported as inconsistent.
INCONSISTENT_REDUCED_CHI_SQUARE = 10.0

#: Standardized-residual magnitude above which a measurement is reported.
LARGE_STANDARDIZED_RESIDUAL = 5.0

_NOISE_ASSUMPTIONS: tuple[str, ...] = (
    "Measurement errors are independent and zero-mean.",
    "Each measurement has a known Gaussian standard deviation supplied by the caller.",
    "Cross-channel and cross-epoch correlations are not modelled.",
    "No measurement biases, clock errors, or atmospheric delays are estimated.",
)


class EstimationError(RuntimeError):
    """Raised when an orbit-determination fit cannot be performed."""


@dataclass(frozen=True)
class CovarianceEstimate:
    """SVD-based covariance and observability summary."""

    covariance: tuple[tuple[float, ...], ...] | None
    jacobian_rank: int
    singular_values: tuple[float, ...]
    condition_number: float
    positive_semidefinite: bool


@dataclass(frozen=True)
class _Evaluation:
    predicted: tuple[float, ...]
    residuals: tuple[float, ...]
    weighted_residuals: tuple[float, ...]


class ResidualEvaluator:
    """Evaluate residuals for one candidate state at the reference epoch."""

    def __init__(
        self,
        observations: tuple[Observation, ...],
        propagator: StatePropagator,
        reference_epoch: Time,
    ) -> None:
        self.observations = observations
        self.propagator = propagator
        self.reference_epoch = reference_epoch

        unique: dict[tuple[float, float, str], Time] = {}
        for observation in observations:
            unique.setdefault(epoch_key(observation.epoch), observation.epoch)
        self.epochs = tuple(
            sorted(unique.values(), key=lambda epoch: (epoch.tdb.jd1, epoch.tdb.jd2))
        )

        # Station geometry is fixed for the whole fit: build it once per
        # station and epoch, then reuse it for every candidate state.
        self._frames = {}
        for epoch in self.epochs:
            key = epoch_key(epoch)
            stations = {obs.station for obs in observations if epoch_key(obs.epoch) == key}
            for station in stations:
                self._frames[(key, station)] = topocentric_frame(station, epoch)

    def evaluate(self, parameters: Sequence[float]) -> _Evaluation:
        """Return predictions and residuals for a physical parameter vector."""
        physical = tuple(float(value) for value in parameters)
        if len(physical) != 6:
            raise EstimationError("the parameter vector must contain six components.")
        if not all(math.isfinite(value) for value in physical):
            raise EstimationError("the parameter vector contains non-finite values.")

        initial = FramedState(
            state=StateVector(*physical),
            frame="GCRS",
            epoch=self.reference_epoch,
            model=self.propagator.model_name,
            provenance="least-squares parameter vector",
        )
        states = self.propagator.propagate(initial, self.epochs)
        state_by_epoch = {epoch_key(state.epoch): state for state in states}

        predictions: dict[tuple[tuple[float, float, str], object], dict[str, float]] = {}
        predicted_values: list[float] = []
        residuals: list[float] = []
        weighted: list[float] = []

        for observation in self.observations:
            key = epoch_key(observation.epoch)
            cache_key = (key, observation.station)
            if cache_key not in predictions:
                predictions[cache_key] = predict_from_frame(
                    state_by_epoch[key], self._frames[cache_key]
                )
            predicted = predictions[cache_key][observation.measurement_type]
            residual = measurement_residual(
                observation.measurement_type, predicted, observation.value
            )
            predicted_values.append(predicted)
            residuals.append(residual)
            weighted.append(residual / observation.sigma)

        return _Evaluation(
            predicted=tuple(predicted_values),
            residuals=tuple(residuals),
            weighted_residuals=tuple(weighted),
        )


def compute_covariance(
    weighted_jacobian: np.ndarray,
    parameter_scales: Sequence[float],
) -> CovarianceEstimate:
    """Estimate covariance from the SVD of the final weighted Jacobian.

    Args:
        weighted_jacobian: ``(m, 6)`` Jacobian of weighted residuals with
            respect to the scaled parameters.
        parameter_scales: Physical size of one scaled parameter, six entries
            ``[km, km, km, km/s, km/s, km/s]``.

    Returns:
        A :class:`CovarianceEstimate`. The covariance is ``None`` when the
        Jacobian is rank deficient or the result is not positive semidefinite.
    """
    jacobian = np.asarray(weighted_jacobian, dtype=float)
    scales = np.asarray(parameter_scales, dtype=float)
    if jacobian.ndim != 2 or jacobian.shape[1] != 6:
        raise EstimationError("weighted_jacobian must have shape (m, 6).")
    if scales.shape != (6,) or not np.all(np.isfinite(scales)) or np.any(scales <= 0.0):
        raise EstimationError("parameter_scales must be six positive finite values.")
    if not np.all(np.isfinite(jacobian)):
        raise EstimationError("weighted_jacobian contains non-finite values.")

    _u, singular_values, vt = np.linalg.svd(jacobian, full_matrices=False)
    largest = float(singular_values[0]) if singular_values.size else 0.0
    tolerance = max(jacobian.shape) * np.finfo(float).eps * largest
    rank = int(np.count_nonzero(singular_values > tolerance))
    smallest = float(singular_values[-1]) if singular_values.size else 0.0
    condition_number = math.inf if smallest <= 0.0 else largest / smallest

    if rank < 6 or largest <= 0.0:
        return CovarianceEstimate(
            covariance=None,
            jacobian_rank=rank,
            singular_values=tuple(float(value) for value in singular_values),
            condition_number=condition_number,
            positive_semidefinite=False,
        )

    covariance_scaled = (vt.T * (1.0 / singular_values**2)) @ vt
    covariance = covariance_scaled * np.outer(scales, scales)
    covariance = 0.5 * (covariance + covariance.T)
    eigenvalues = np.linalg.eigvalsh(covariance)
    psd = bool(eigenvalues[0] >= -1.0e-8 * max(1.0, float(eigenvalues[-1])))
    if not psd:
        return CovarianceEstimate(
            covariance=None,
            jacobian_rank=rank,
            singular_values=tuple(float(value) for value in singular_values),
            condition_number=condition_number,
            positive_semidefinite=False,
        )

    return CovarianceEstimate(
        covariance=tuple(tuple(float(value) for value in row) for row in covariance),
        jacobian_rank=rank,
        singular_values=tuple(float(value) for value in singular_values),
        condition_number=condition_number,
        positive_semidefinite=True,
    )


class BatchLeastSquaresEstimator:
    """Deterministic batch weighted least-squares orbit determination."""

    def __init__(
        self,
        observations: Sequence[Observation],
        *,
        reference_epoch: Time,
        initial_state: FramedState,
        force_models: list[ForceModel] | None = None,
        numerical_settings: dict[str, object] | None = None,
        max_iterations: int = 200,
        ftol: float = 1.0e-10,
        xtol: float = 1.0e-10,
        gtol: float = 1.0e-10,
        position_scale_km: float = DEFAULT_POSITION_SCALE_KM,
        velocity_scale_km_s: float = DEFAULT_VELOCITY_SCALE_KM_S,
        fd_rel_step: float = DEFAULT_FD_REL_STEP,
    ) -> None:
        self.observations = validate_observations(observations)
        if not isinstance(reference_epoch, Time) or not reference_epoch.isscalar:
            raise EstimationError("reference_epoch must be a scalar astropy Time.")
        if not math.isfinite(float(reference_epoch.jd)):
            raise EstimationError("reference_epoch must be finite.")
        if not isinstance(initial_state, FramedState):
            raise EstimationError("initial_state must be a FramedState.")
        if initial_state.frame != "GCRS":
            raise EstimationError(f"initial_state must be in GCRS, got '{initial_state.frame}'.")
        offset = abs((initial_state.epoch - reference_epoch).sec)
        if offset > _EPOCH_MATCH_TOLERANCE_SECONDS:
            raise EstimationError(
                "initial_state epoch does not match reference_epoch "
                f"({initial_state.epoch.isot} vs {reference_epoch.isot})."
            )
        if max_iterations <= 0:
            raise EstimationError("max_iterations must be positive.")
        for name, value in (
            ("ftol", ftol),
            ("xtol", xtol),
            ("gtol", gtol),
            ("position_scale_km", position_scale_km),
            ("velocity_scale_km_s", velocity_scale_km_s),
            ("fd_rel_step", fd_rel_step),
        ):
            if not math.isfinite(value) or value <= 0.0:
                raise EstimationError(f"{name} must be finite and strictly positive.")

        self.reference_epoch = reference_epoch
        self.initial_state = initial_state
        self.max_iterations = int(max_iterations)
        self.ftol = float(ftol)
        self.xtol = float(xtol)
        self.gtol = float(gtol)
        self.fd_rel_step = float(fd_rel_step)
        self.parameter_scales = np.array(
            [position_scale_km] * 3 + [velocity_scale_km_s] * 3, dtype=float
        )

        if len(self.observations) < 6:
            raise EstimationError(
                "at least six scalar measurements are required to estimate six parameters."
            )

        if force_models is None:
            self.propagator: StatePropagator = TwoBodyPropagation()
        else:
            self.propagator = NumericalPropagation(force_models, numerical_settings)

        self._iers_quality, self._iers_warnings = self._check_earth_orientation()
        self._stations = self._station_summaries()
        self._evaluator = ResidualEvaluator(self.observations, self.propagator, reference_epoch)

    def _check_earth_orientation(self) -> tuple[dict[str, str], list[str]]:
        quality: dict[str, str] = {}
        warnings: list[str] = []
        for observation in self.observations:
            epoch_quality = eop_quality(observation.epoch)
            quality[observation.epoch.isot] = epoch_quality
            if epoch_quality == "unavailable":
                raise EstimationError(
                    f"Earth-orientation data are unavailable at observation epoch "
                    f"{observation.epoch.isot}; the GCRS -> ITRS geometry cannot be "
                    f"computed. {iers_status()}"
                )
        if "predicted" in quality.values():
            warnings.append(
                "iers_predicted: Earth-orientation data are predicted for at least "
                "one observation epoch; station geometry inherits that uncertainty."
            )
        quality["reference_epoch"] = eop_quality(self.reference_epoch)
        if quality["reference_epoch"] == "unavailable":
            warnings.append(
                "iers_unavailable_reference_epoch: Earth-orientation data are "
                "unavailable at the reference epoch; observation epochs are used for "
                "GCRS -> ITRS geometry."
            )
        return quality, warnings

    def _physical(self, scaled: np.ndarray) -> tuple[float, ...]:
        return tuple(float(value) for value in scaled * self.parameter_scales)

    def _residual_vector(self, scaled: np.ndarray) -> np.ndarray:
        evaluation = self._evaluator.evaluate(self._physical(scaled))
        return np.asarray(evaluation.weighted_residuals, dtype=float)

    def _jacobian(self, scaled: np.ndarray) -> np.ndarray:
        jacobian = np.empty((len(self.observations), 6), dtype=float)
        for index in range(6):
            # Relative step in scaled units; the physical step therefore differs
            # between position [km] and velocity [km/s].
            step = self.fd_rel_step * max(abs(scaled[index]), 1.0)
            plus = scaled.copy()
            minus = scaled.copy()
            plus[index] += step
            minus[index] -= step
            jacobian[:, index] = (self._residual_vector(plus) - self._residual_vector(minus)) / (
                2.0 * step
            )
        return jacobian

    def estimate(self) -> OrbitDeterminationResult:
        """Run the fit and return the result, including diagnostics and warnings."""
        physical_initial = np.array(
            [
                self.initial_state.x,
                self.initial_state.y,
                self.initial_state.z,
                self.initial_state.vx,
                self.initial_state.vy,
                self.initial_state.vz,
            ],
            dtype=float,
        )
        scaled_initial = physical_initial / self.parameter_scales

        try:
            solver = least_squares(
                fun=self._residual_vector,
                x0=scaled_initial,
                jac=self._jacobian,
                method="trf",
                x_scale=1.0,
                ftol=self.ftol,
                xtol=self.xtol,
                gtol=self.gtol,
                max_nfev=self.max_iterations,
                verbose=0,
            )
        except PropagationError as exc:
            raise EstimationError(f"propagation failed during estimation: {exc}") from exc
        except FrameStateError as exc:
            raise EstimationError(f"frame transformation failed during estimation: {exc}") from exc

        physical_final = self._physical(solver.x)
        evaluation = self._evaluator.evaluate(physical_final)
        jacobian = self._jacobian(solver.x)
        covariance = compute_covariance(jacobian, self.parameter_scales)

        converged = bool(solver.success)
        covariance_value = covariance.covariance if converged else None

        residuals = evaluation.residuals
        weighted = np.asarray(evaluation.weighted_residuals, dtype=float)
        chi_square = float(np.dot(weighted, weighted))
        dof = len(self.observations) - 6
        reduced_chi_square = chi_square / dof if dof > 0 else None
        standardized = np.asarray(
            [
                residual / obs.sigma
                for residual, obs in zip(residuals, self.observations, strict=True)
            ]
        )
        max_abs_standardized = float(np.max(np.abs(standardized)))

        rms_by_type: dict[str, float] = {}
        for measurement_type in sorted({obs.measurement_type for obs in self.observations}):
            values = [
                residual
                for residual, obs in zip(residuals, self.observations, strict=True)
                if obs.measurement_type == measurement_type
            ]
            rms_by_type[measurement_type] = float(
                math.sqrt(sum(value * value for value in values) / len(values))
            )

        large_ids = tuple(
            obs.observation_id
            for obs, value in zip(self.observations, standardized, strict=True)
            if abs(float(value)) > LARGE_STANDARDIZED_RESIDUAL
        )

        residuals_records = tuple(
            ResidualRecord(
                observation_id=obs.observation_id,
                epoch=obs.epoch,
                station_id=obs.station.station_id,
                measurement_type=obs.measurement_type,
                observed=obs.value,
                predicted=predicted,
                residual=residual,
                sigma=obs.sigma,
                standardized_residual=float(value),
            )
            for obs, predicted, residual, value in zip(
                self.observations, evaluation.predicted, residuals, standardized, strict=True
            )
        )

        distinct_epochs = len({epoch_key(obs.epoch) for obs in self.observations})
        arc_seconds = float(
            (
                max(obs.epoch for obs in self.observations)
                - min(obs.epoch for obs in self.observations)
            ).sec
        )
        measurement_types = tuple(sorted({obs.measurement_type for obs in self.observations}))

        diagnostics = ObservabilityDiagnostics(
            jacobian_rank=covariance.jacobian_rank,
            singular_values=covariance.singular_values,
            condition_number=covariance.condition_number,
            covariance_available=covariance_value is not None,
            parameter_count=6,
            scalar_measurement_count=len(self.observations),
            distinct_epoch_count=distinct_epochs,
            arc_seconds=arc_seconds,
            measurement_types=measurement_types,
        )

        warnings = list(self._iers_warnings)
        warnings.extend(
            self._diagnostic_warnings(
                converged=converged,
                solver_message=str(solver.message),
                covariance=covariance,
                covariance_value=covariance_value,
                reduced_chi_square=reduced_chi_square,
                large_ids=large_ids,
                distinct_epochs=distinct_epochs,
                arc_seconds=arc_seconds,
                measurement_types=measurement_types,
            )
        )

        estimated_state = FramedState(
            state=StateVector(*physical_final),
            frame="GCRS",
            epoch=self.reference_epoch,
            model=self.propagator.model_name,
            provenance=f"batch weighted least squares ({self.propagator.model_name})",
        )

        assumptions = (
            *MEASUREMENT_MODEL_ASSUMPTIONS,
            "Estimated state is osculating Cartesian GCRS at the reference epoch.",
            "Dynamics and force-model parameters are fixed for the whole fit.",
            "Station coordinates are fixed and are not estimated.",
            "Covariance is conditional on the stated dynamics, noise and fixed "
            "station coordinates; it is not an independent accuracy claim.",
        )

        return OrbitDeterminationResult(
            estimated_state=estimated_state,
            reference_epoch=self.reference_epoch,
            covariance=covariance_value,
            residuals=residuals_records,
            initial_state=self.initial_state,
            final_state=estimated_state,
            solver_status=f"{solver.message} (status={solver.status})",
            converged=converged,
            iterations=int(solver.njev or 0),
            nfev=int(solver.nfev),
            njev=int(solver.njev or 0),
            weighted_residual_norm=math.sqrt(chi_square),
            chi_square=chi_square,
            dof=dof,
            reduced_chi_square=reduced_chi_square,
            rms_residual_by_type=rms_by_type,
            max_abs_standardized_residual=max_abs_standardized,
            large_standardized_residual_ids=large_ids,
            diagnostics=diagnostics,
            propagation_model=self.propagator.model_name,
            force_model_config=self.propagator.metadata(),
            noise_assumptions=_NOISE_ASSUMPTIONS,
            stations=self._stations,
            iers_quality=dict(self._iers_quality),
            iers_status=iers_status(),
            numerical_tolerances={
                "optimizer": "scipy.optimize.least_squares",
                "method": "trf",
                "ftol": self.ftol,
                "xtol": self.xtol,
                "gtol": self.gtol,
                "max_iterations": self.max_iterations,
                "max_nfev": self.max_iterations,
                "finite_difference": "central",
                "fd_rel_step_scaled": self.fd_rel_step,
                "position_scale_km": float(self.parameter_scales[0]),
                "velocity_scale_km_s": float(self.parameter_scales[3]),
                "propagation": self.propagator.metadata().get("settings", {}),
            },
            warnings=tuple(warnings),
            assumptions=assumptions,
            observation_count=len(self.observations),
            scalar_measurement_count=len(self.observations),
            parameter_count=6,
        )

    def _station_summaries(self) -> tuple[dict[str, object], ...]:
        stations: dict[str, object] = {}
        for observation in self.observations:
            station = observation.station
            previous = stations.get(station.station_id)
            if previous is not None and previous != station:
                raise EstimationError(
                    f"station_id {station.station_id!r} is used for two different "
                    "station definitions."
                )
            stations[station.station_id] = station
        return tuple(
            {
                "station_id": station.station_id,
                "latitude_deg": station.latitude_deg,
                "longitude_deg": station.longitude_deg,
                "altitude_km": station.altitude_km,
                "min_elevation_deg": station.min_elevation_deg,
            }
            for station in stations.values()
        )

    def _diagnostic_warnings(
        self,
        *,
        converged: bool,
        solver_message: str,
        covariance: CovarianceEstimate,
        covariance_value: tuple[tuple[float, ...], ...] | None,
        reduced_chi_square: float | None,
        large_ids: tuple[str, ...],
        distinct_epochs: int,
        arc_seconds: float,
        measurement_types: tuple[str, ...],
    ) -> list[str]:
        warnings: list[str] = []
        if not converged:
            warnings.append(
                f"nonconvergent: solver stopped without convergence ({solver_message})."
            )
        if covariance.jacobian_rank < 6:
            warnings.append(
                f"rank_deficient: weighted Jacobian rank {covariance.jacobian_rank} < 6; "
                "the requested state is not observable from these measurements."
            )
        if math.isfinite(covariance.condition_number) and (
            covariance.condition_number > CONDITION_NUMBER_WARNING
        ):
            warnings.append(
                f"poor_conditioning: scaled-Jacobian condition number "
                f"{covariance.condition_number:.3e} exceeds {CONDITION_NUMBER_WARNING:.0e}."
            )
        if covariance_value is None:
            warnings.append(
                "covariance_unavailable: no covariance is reported from the final "
                "Jacobian; do not treat the estimate as having a quantified uncertainty."
            )
        if distinct_epochs < 3:
            warnings.append(
                f"insufficient_time_diversity: only {distinct_epochs} distinct "
                "observation epoch(s)."
            )
        if len(measurement_types) < 2:
            warnings.append(
                "insufficient_measurement_diversity: only one measurement type "
                f"({measurement_types[0] if measurement_types else 'none'}) is present."
            )
        if arc_seconds < SHORT_ARC_SECONDS:
            warnings.append(
                f"short_arc: observation arc {arc_seconds:.1f} s is shorter than "
                f"{SHORT_ARC_SECONDS:.0f} s."
            )
        if reduced_chi_square is not None and reduced_chi_square > INCONSISTENT_REDUCED_CHI_SQUARE:
            warnings.append(
                f"inconsistent_residuals: reduced chi-square {reduced_chi_square:.3f} "
                "exceeds the stated measurement noise."
            )
        if large_ids:
            warnings.append(
                "large_standardized_residual: "
                f"{len(large_ids)} observation(s) exceed "
                f"{LARGE_STANDARDIZED_RESIDUAL:.0f} sigma: {', '.join(large_ids)}."
            )
        return warnings
