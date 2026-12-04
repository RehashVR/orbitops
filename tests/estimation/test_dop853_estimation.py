"""DOP853 estimation and the two-body / perturbed-physics distinction.

This module validates that the estimator honours a configured numerical force
model. A small deterministic radial perturbation is used instead of J2 because
the Earth-orientation transformation inside the J2 model costs tens of
milliseconds per force evaluation, which makes a full J2 batch fit a
multi-minute test. J2 itself is validated in the Phase 4 force-model suite; the
estimator only needs to show that it propagates and fits with the model it was
given.
"""

from __future__ import annotations

import math

import pytest
from astropy.time import TimeDelta

from orbitops.core.dynamics import CentralGravity, ForceEvaluation
from orbitops.core.state import FramedState
from orbitops.core.state_vectors import StateVector
from orbitops.estimation import (
    BatchLeastSquaresEstimator,
    NumericalPropagation,
    Observation,
    TwoBodyPropagation,
)
from tests.estimation.synthetic import (
    REFERENCE_EPOCH,
    STATIONS,
    circular_state,
    independent_measurement,
    initial_guess,
)

OFFSETS = (-300.0, -150.0, 0.0, 150.0, 300.0)
SIGMA = {"range": 0.01, "range_rate": 0.001}
SETTINGS = {
    "rtol": 1e-10,
    "atol_position_km": 1e-9,
    "atol_velocity_km_s": 1e-12,
    "max_step_s": 60.0,
}


class RadialPerturbation:
    """Deterministic outward radial acceleration, evaluated entirely in GCRS."""

    name = "radial_perturbation"

    def __init__(self, acceleration_km_s2: float = 1.0e-7) -> None:
        self.acceleration_km_s2 = float(acceleration_km_s2)
        self.metadata = {
            "model": self.name,
            "acceleration_km_s2": self.acceleration_km_s2,
            "description": "Synthetic radial perturbation used to distinguish dynamics.",
        }

    def evaluate(self, epoch_utc, position_gcrs_km, velocity_gcrs_km_s):
        del epoch_utc, velocity_gcrs_km_s
        magnitude = math.sqrt(sum(value * value for value in position_gcrs_km))
        scale = self.acceleration_km_s2 / magnitude
        return tuple(scale * value for value in position_gcrs_km)

    def force_evaluation(self, epoch_utc, position_gcrs_km, velocity_gcrs_km_s):
        acceleration = self.evaluate(epoch_utc, position_gcrs_km, velocity_gcrs_km_s)
        magnitude = math.sqrt(sum(value * value for value in acceleration))
        return ForceEvaluation(
            model_name=self.name,
            acceleration_gcrs_km_s2=acceleration,
            magnitude_km_s2=magnitude,
            metadata=dict(self.metadata),
        )


def perturbed_models():
    return [CentralGravity(), RadialPerturbation()]


def observations_from_backend(backend, position, velocity):
    initial = FramedState(
        state=StateVector(*position, *velocity),
        frame="GCRS",
        epoch=REFERENCE_EPOCH,
        model=backend.model_name,
    )
    epochs = tuple(REFERENCE_EPOCH + TimeDelta(offset, format="sec") for offset in OFFSETS)
    states = backend.propagate(initial, epochs)
    observations = []
    for state in states:
        for station in STATIONS:
            values = independent_measurement(state, station)
            for kind in ("range", "range_rate"):
                observations.append(
                    Observation(
                        observation_id=f"{station.station_id}-{state.epoch.isot}-{kind}",
                        epoch=state.epoch,
                        station=station,
                        measurement_type=kind,
                        value=values[kind],
                        sigma=SIGMA[kind],
                    )
                )
    return observations


def estimate(observations, position, velocity, force_models=None):
    return BatchLeastSquaresEstimator(
        observations,
        reference_epoch=REFERENCE_EPOCH,
        initial_state=initial_guess(position, velocity),
        force_models=force_models,
        numerical_settings=None if force_models is None else SETTINGS,
    ).estimate()


def test_two_body_and_dop853_central_gravity_give_compatible_estimates():
    """With identical physics the estimates must agree, not merely both converge."""
    position, velocity = circular_state()
    observations = observations_from_backend(TwoBodyPropagation(), position, velocity)

    two_body = estimate(observations, position, velocity)
    numerical = estimate(observations, position, velocity, force_models=[CentralGravity()])

    assert two_body.converged and numerical.converged
    assert math.dist(two_body.estimated_state.position, numerical.estimated_state.position) < 1e-2
    assert math.dist(two_body.estimated_state.velocity, numerical.estimated_state.velocity) < 1e-5
    assert numerical.propagation_model == "dop853"
    assert "central_gravity" in numerical.force_model_config["force_models"]


def test_perturbed_data_fitted_with_the_same_model_recovers_truth():
    position, velocity = circular_state()
    backend = NumericalPropagation(perturbed_models(), SETTINGS)
    observations = observations_from_backend(backend, position, velocity)
    result = estimate(observations, position, velocity, force_models=perturbed_models())

    assert result.converged
    assert result.propagation_model == "dop853"
    assert set(result.force_model_config["force_models"]) == {
        "central_gravity",
        "radial_perturbation",
    }
    assert math.dist(result.estimated_state.position, position) < 1e-2
    assert math.dist(result.estimated_state.velocity, velocity) < 1e-5


def test_two_body_fit_of_perturbed_data_differs_because_the_physics_differs():
    """Never require identical estimates from different dynamical models."""
    position, velocity = circular_state()
    backend = NumericalPropagation(perturbed_models(), SETTINGS)
    observations = observations_from_backend(backend, position, velocity)

    perturbed = estimate(observations, position, velocity, force_models=perturbed_models())
    two_body = estimate(observations, position, velocity)

    assert perturbed.covariance is not None
    assert two_body.covariance is not None
    # The configured model matches the data; the two-body model cannot and
    # leaves a much larger weighted residual and a displaced estimated state.
    assert perturbed.chi_square < 1e-6
    assert two_body.chi_square > 1.0e3 * max(perturbed.chi_square, 1e-12)
    assert math.dist(perturbed.estimated_state.position, two_body.estimated_state.position) > 1.0e-4


def test_force_model_configuration_is_recorded():
    position, velocity = circular_state()
    backend = NumericalPropagation(perturbed_models(), SETTINGS)
    observations = observations_from_backend(backend, position, velocity)
    result = estimate(observations, position, velocity, force_models=perturbed_models())
    config = result.force_model_config
    assert config["method"] == "DOP853"
    names = [entry["name"] for entry in config["force_model_metadata"]]
    assert names == ["central_gravity", "radial_perturbation"]
    assert result.numerical_tolerances["propagation"]["rtol"] == pytest.approx(1e-10)
