"""End-to-end batch weighted least-squares estimation."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
from astropy.time import Time, TimeDelta

from orbitops.core.state import FramedState
from orbitops.core.state_vectors import StateVector
from orbitops.estimation import (
    BatchLeastSquaresEstimator,
    EstimationError,
    Observation,
)
from tests.estimation.synthetic import (
    ALL_TYPES,
    REFERENCE_EPOCH,
    STATIONS,
    circular_state,
    eccentric_state,
    inclined_state,
    initial_guess,
    make_observations,
)


def fit(
    position,
    velocity,
    observations,
    *,
    delta_position_km=(5.0, -3.0, 2.0),
    delta_velocity_km_s=(0.002, -0.001, 0.001),
    reference_epoch=REFERENCE_EPOCH,
    **settings,
):
    guess = initial_guess(
        position,
        velocity,
        delta_position_km=delta_position_km,
        delta_velocity_km_s=delta_velocity_km_s,
        reference_epoch=reference_epoch,
    )
    estimator = BatchLeastSquaresEstimator(
        observations,
        reference_epoch=reference_epoch,
        initial_state=guess,
        **settings,
    )
    return estimator.estimate()


def assert_recovers_truth(result, position, velocity, *, position_km, velocity_km_s):
    assert result.converged, result.solver_status
    assert result.diagnostics.jacobian_rank == 6
    assert result.covariance is not None
    position_error = math.dist(result.estimated_state.position, position)
    velocity_error = math.dist(result.estimated_state.velocity, velocity)
    assert position_error < position_km
    assert velocity_error < velocity_km_s


@pytest.mark.parametrize(
    "state_factory",
    [circular_state, eccentric_state, inclined_state],
    ids=["circular", "eccentric", "inclined"],
)
@pytest.mark.parametrize(
    "measurement_types",
    [("range",), ("range_rate",), ("azimuth", "elevation"), ALL_TYPES],
    ids=["range", "range-rate", "angles", "combined"],
)
def test_noise_free_recovery_for_orbit_and_channel_combinations(state_factory, measurement_types):
    position, velocity = state_factory()
    observations = make_observations(
        position,
        velocity,
        measurement_types=measurement_types,
    )
    result = fit(position, velocity, observations)

    # Angular-only solutions are more weakly conditioned than radio data.
    tolerance_km = 1e-2 if measurement_types == ("azimuth", "elevation") else 1e-3
    tolerance_km_s = 1e-6 if measurement_types != ("range_rate",) else 1e-5
    assert_recovers_truth(
        result, position, velocity, position_km=tolerance_km, velocity_km_s=tolerance_km_s
    )
    assert result.chi_square < 1e-6
    assert result.dof == len(observations) - 6


def test_reference_epoch_with_observations_before_and_after():
    position, velocity = circular_state()
    observations = make_observations(position, velocity, offsets=(-240.0, -60.0, 120.0, 300.0))
    result = fit(position, velocity, observations)
    assert_recovers_truth(result, position, velocity, position_km=1e-3, velocity_km_s=1e-6)
    assert result.diagnostics.arc_seconds == pytest.approx(540.0)


def test_backward_only_arc():
    position, velocity = circular_state()
    observations = make_observations(position, velocity, offsets=(-300.0, -200.0, -100.0, -50.0))
    result = fit(position, velocity, observations)
    assert_recovers_truth(result, position, velocity, position_km=1e-3, velocity_km_s=1e-6)
    assert all((record.epoch - REFERENCE_EPOCH).sec < 0.0 for record in result.residuals)


def test_forward_only_arc_with_reference_at_start():
    position, velocity = circular_state()
    observations = make_observations(position, velocity, offsets=(0.0, 60.0, 120.0, 240.0))
    result = fit(position, velocity, observations)
    assert_recovers_truth(result, position, velocity, position_km=1e-3, velocity_km_s=1e-6)


@pytest.mark.parametrize(
    "delta_position, delta_velocity",
    [
        ((1.0, -1.0, 0.5), (0.001, -0.0005, 0.0002)),
        ((100.0, -80.0, 60.0), (0.1, -0.08, 0.06)),
    ],
    ids=["small-error", "large-error"],
)
def test_convergence_from_small_and_large_initial_errors(delta_position, delta_velocity):
    position, velocity = inclined_state()
    observations = make_observations(position, velocity)
    result = fit(
        position,
        velocity,
        observations,
        delta_position_km=delta_position,
        delta_velocity_km_s=delta_velocity,
    )
    assert_recovers_truth(result, position, velocity, position_km=1e-2, velocity_km_s=1e-5)


def test_seeded_noise_recovers_within_expected_uncertainty():
    position, velocity = circular_state()
    rng = np.random.default_rng(20260601)
    observations = make_observations(position, velocity, noise_rng=rng)
    result = fit(position, velocity, observations)

    assert result.converged
    assert result.covariance is not None
    error = np.array(
        [
            result.estimated_state.x - position[0],
            result.estimated_state.y - position[1],
            result.estimated_state.z - position[2],
            result.estimated_state.vx - velocity[0],
            result.estimated_state.vy - velocity[1],
            result.estimated_state.vz - velocity[2],
        ]
    )
    covariance = np.asarray(result.covariance)
    mahalanobis_squared = float(error @ np.linalg.solve(covariance, error))
    # Six degrees of freedom; 30 is a deliberately generous statistical gate.
    assert mahalanobis_squared < 30.0
    assert 0.2 < result.reduced_chi_square < 5.0
    assert result.max_abs_standardized_residual < 6.0
    assert not result.large_standardized_residual_ids


def test_estimate_is_deterministic():
    position, velocity = circular_state()
    rng = np.random.default_rng(7)
    observations = make_observations(position, velocity, noise_rng=rng)
    first = fit(position, velocity, observations)
    second = fit(position, velocity, observations)
    assert first.estimated_state.to_state_vector() == second.estimated_state.to_state_vector()
    assert first.chi_square == second.chi_square
    assert first.iterations == second.iterations
    assert first.residuals == second.residuals


def test_residuals_and_observations_keep_input_order():
    position, velocity = circular_state()
    observations = make_observations(position, velocity, offsets=(-120.0, 0.0, 120.0))
    result = fit(position, velocity, observations)
    assert result.observation_count == len(observations)
    assert result.scalar_measurement_count == len(observations)
    assert [record.observation_id for record in result.residuals] == [
        observation.observation_id for observation in observations
    ]
    assert [record.epoch for record in result.residuals] == [
        observation.epoch for observation in observations
    ]


def test_observation_types_are_reported_in_residual_records():
    position, velocity = circular_state()
    observations = make_observations(position, velocity, offsets=(-60.0, 0.0, 60.0))
    result = fit(position, velocity, observations)
    assert set(result.rms_residual_by_type) == set(ALL_TYPES)
    assert all(value >= 0.0 for value in result.rms_residual_by_type.values())


def test_result_serialises_to_json():
    position, velocity = circular_state()
    observations = make_observations(position, velocity, offsets=(-60.0, 0.0, 60.0))
    result = fit(position, velocity, observations)
    payload = result.to_dict()
    encoded = json.dumps(payload)
    decoded = json.loads(encoded)
    assert decoded["estimated_state"]["frame"] == "GCRS"
    assert decoded["reference_epoch"] == REFERENCE_EPOCH.isot
    assert decoded["parameter_count"] == 6
    assert decoded["diagnostics"]["covariance_available"] is True
    assert len(decoded["residuals"]) == len(observations)
    assert decoded["propagation_model"] == "two-body"
    assert decoded["force_model_config"]["model"] == "two-body"
    assert decoded["iers_status"]
    assert "independent" in " ".join(decoded["noise_assumptions"])


def test_an_outlier_is_reported_but_never_removed():
    position, velocity = circular_state()
    observations = make_observations(position, velocity, offsets=(-120.0, 0.0, 120.0))
    outlier = observations[0]
    observations[0] = Observation(
        observation_id=outlier.observation_id,
        epoch=outlier.epoch,
        station=outlier.station,
        measurement_type=outlier.measurement_type,
        value=outlier.value + 50.0 * outlier.sigma,
        sigma=outlier.sigma,
        provenance="deliberate outlier",
    )
    result = fit(position, velocity, observations)
    assert len(result.residuals) == len(observations)
    assert outlier.observation_id in result.large_standardized_residual_ids
    assert "large_standardized_residual" in " ".join(result.warnings)
    assert result.covariance is not None


def test_too_few_measurements_are_rejected():
    observations = make_observations(
        *circular_state(), offsets=(0.0,), measurement_types=("range",)
    )
    with pytest.raises(EstimationError, match="six"):
        BatchLeastSquaresEstimator(
            observations,
            reference_epoch=REFERENCE_EPOCH,
            initial_state=initial_guess(*circular_state()),
        )


def test_initial_state_must_be_gcrs():
    observations = make_observations(*circular_state(), offsets=(0.0, 60.0))
    with pytest.raises(EstimationError, match="GCRS"):
        BatchLeastSquaresEstimator(
            observations,
            reference_epoch=REFERENCE_EPOCH,
            initial_state=initial_guess(*circular_state()).with_frame("TEME"),
        )


def test_observation_epoch_outside_iers_coverage_is_rejected():
    from orbitops.core.time.time_systems import iers_coverage

    coverage = iers_coverage()
    assert coverage is not None
    epoch = Time(coverage.mjd_max + 1.0, format="mjd", scale="utc")
    position, velocity = circular_state()
    observations = [
        Observation(
            observation_id=f"OBS-{index}",
            epoch=epoch,
            station=STATIONS[0],
            measurement_type="range",
            value=1000.0 + index,
            sigma=0.01,
        )
        for index in range(6)
    ]
    initial = FramedState(
        state=StateVector(*position, *velocity),
        frame="GCRS",
        epoch=epoch,
        model="initial-guess",
    )
    with pytest.raises(EstimationError, match="Earth-orientation"):
        BatchLeastSquaresEstimator(
            observations,
            reference_epoch=epoch,
            initial_state=initial,
        )


def test_reference_epoch_must_match_initial_state_epoch():
    observations = make_observations(*circular_state(), offsets=(0.0, 60.0))
    with pytest.raises(EstimationError, match="reference_epoch"):
        BatchLeastSquaresEstimator(
            observations,
            reference_epoch=REFERENCE_EPOCH + TimeDelta(1.0, format="sec"),
            initial_state=initial_guess(*circular_state()),
        )


def test_invalid_optimizer_settings_are_rejected():
    observations = make_observations(*circular_state(), offsets=(0.0, 60.0))
    with pytest.raises(EstimationError, match="max_iterations"):
        BatchLeastSquaresEstimator(
            observations,
            reference_epoch=REFERENCE_EPOCH,
            initial_state=initial_guess(*circular_state()),
            max_iterations=0,
        )
    with pytest.raises(EstimationError, match="fd_rel_step"):
        BatchLeastSquaresEstimator(
            observations,
            reference_epoch=REFERENCE_EPOCH,
            initial_state=initial_guess(*circular_state()),
            fd_rel_step=0.0,
        )


def test_multiple_stations_are_recorded_without_duplication():
    position, velocity = circular_state()
    observations = make_observations(position, velocity, offsets=(0.0, 120.0))
    result = fit(position, velocity, observations)
    assert {entry["station_id"] for entry in result.stations} == {
        station.station_id for station in STATIONS
    }
    assert len(result.stations) == len(STATIONS)


def test_no_observations_from_one_station_are_silently_dropped():
    position, velocity = circular_state()
    observations = make_observations(position, velocity, offsets=(0.0, 120.0))
    result = fit(position, velocity, observations)
    per_station = {
        station.station_id: sum(1 for obs in observations if obs.station == station)
        for station in STATIONS
    }
    for station_id, count in per_station.items():
        assert sum(1 for record in result.residuals if record.station_id == station_id) == count
