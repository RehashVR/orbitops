"""Covariance estimation, rank detection and observability warnings."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from orbitops.estimation import (
    BatchLeastSquaresEstimator,
    EstimationError,
    ObservabilityDiagnostics,
    compute_covariance,
)
from orbitops.mission.ground_station import GroundStation
from tests.estimation.synthetic import (
    REFERENCE_EPOCH,
    circular_state,
    initial_guess,
    make_observations,
)

SCALES = (1.0, 1.0, 1.0, 1.0e-3, 1.0e-3, 1.0e-3)


def fit(position, velocity, observations, **settings):
    return BatchLeastSquaresEstimator(
        observations,
        reference_epoch=REFERENCE_EPOCH,
        initial_state=initial_guess(position, velocity),
        **settings,
    ).estimate()


def test_identity_jacobian_yields_scaled_diagonal_covariance():
    estimate = compute_covariance(np.eye(6), [2.0] * 3 + [0.5] * 3)
    assert estimate.jacobian_rank == 6
    assert estimate.condition_number == pytest.approx(1.0)
    assert estimate.positive_semidefinite
    assert estimate.covariance is not None
    diagonal = np.diag(np.asarray(estimate.covariance))
    assert np.allclose(diagonal, [4.0, 4.0, 4.0, 0.25, 0.25, 0.25])


def test_jacobian_rank_deficiency_returns_no_covariance():
    jacobian = np.diag([1.0, 1.0, 1.0, 1.0, 1.0, 0.0])
    estimate = compute_covariance(jacobian, SCALES)
    assert estimate.jacobian_rank == 5
    assert estimate.covariance is None
    assert not estimate.positive_semidefinite
    assert len(estimate.singular_values) == 6


def test_condition_number_is_reported():
    jacobian = np.diag([1.0, 1.0, 1.0, 1.0, 1.0, 1.0e-8])
    estimate = compute_covariance(jacobian, SCALES)
    assert estimate.condition_number == pytest.approx(1.0e8)
    assert estimate.covariance is not None


def test_covariance_preserves_position_velocity_cross_terms():
    jacobian = np.array(
        [
            [1.0, 0.2, 0.0, 0.1, 0.0, 0.0],
            [0.0, 1.0, 0.1, 0.0, 0.2, 0.0],
            [0.0, 0.0, 1.0, 0.0, 0.0, 0.1],
            [0.1, 0.0, 0.0, 1.0, 0.0, 0.0],
            [0.0, 0.1, 0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.1, 0.0, 0.0, 1.0],
        ]
    )
    estimate = compute_covariance(jacobian, SCALES)
    covariance = np.asarray(estimate.covariance)
    assert covariance.shape == (6, 6)
    assert np.allclose(covariance, covariance.T)
    assert np.any(np.abs(covariance[:3, 3:]) > 0.0)
    assert np.all(np.linalg.eigvalsh(covariance) > 0.0)


def test_invalid_jacobian_inputs_are_rejected():
    with pytest.raises(EstimationError, match="shape"):
        compute_covariance(np.ones((10, 5)), SCALES)
    with pytest.raises(EstimationError, match="non-finite"):
        compute_covariance(np.full((10, 6), np.nan), SCALES)
    with pytest.raises(EstimationError, match="parameter_scales"):
        compute_covariance(np.eye(6), (1.0, 1.0, 1.0, 1.0e-3, 1.0e-3, 0.0))


def test_noise_free_fit_reports_symmetric_positive_covariance():
    position, velocity = circular_state()
    result = fit(position, velocity, make_observations(position, velocity))
    covariance = np.asarray(result.covariance)
    assert covariance.shape == (6, 6)
    assert np.allclose(covariance, covariance.T, atol=1e-15)
    assert np.all(np.linalg.eigvalsh(covariance) > 0.0)
    assert result.diagnostics.covariance_available
    assert result.diagnostics.condition_number < 1.0e6


def test_single_epoch_range_only_is_rank_deficient():
    position, velocity = circular_state()
    stations = [
        GroundStation(f"ST{index}", latitude, longitude, 0.5)
        for index, (latitude, longitude) in enumerate(
            [
                (50.0, 0.0),
                (0.0, 60.0),
                (-40.0, 120.0),
                (20.0, -90.0),
                (60.0, 150.0),
                (-20.0, -30.0),
            ]
        )
    ]
    observations = make_observations(
        position,
        velocity,
        offsets=(0.0,),
        stations=stations,
        measurement_types=("range",),
    )
    result = fit(position, velocity, observations)
    assert result.diagnostics.jacobian_rank < 6
    assert result.covariance is None
    assert not result.diagnostics.covariance_available
    joined = " ".join(result.warnings)
    assert "rank_deficient" in joined
    assert "covariance_unavailable" in joined


def test_short_arc_and_single_channel_warnings_are_emitted():
    position, velocity = circular_state()
    observations = make_observations(
        position,
        velocity,
        offsets=(-5.0, 5.0),
        measurement_types=("range",),
    )
    result = fit(position, velocity, observations)
    joined = " ".join(result.warnings)
    assert "short_arc" in joined
    assert "insufficient_time_diversity" in joined
    assert "insufficient_measurement_diversity" in joined


def test_poor_conditioning_warning_threshold_is_documented():
    from orbitops.estimation.estimation import CONDITION_NUMBER_WARNING

    assert CONDITION_NUMBER_WARNING == pytest.approx(1.0e10)


def test_diagnostics_serialise_to_primitives():
    position, velocity = circular_state()
    result = fit(position, velocity, make_observations(position, velocity))
    payload = result.diagnostics.to_dict()
    assert payload["parameter_count"] == 6
    assert payload["scalar_measurement_count"] == result.scalar_measurement_count
    assert isinstance(payload["singular_values"], list)
    assert isinstance(payload["measurement_types"], list)
    assert isinstance(payload["condition_number"], float)


def test_non_finite_condition_number_serialises_as_null():
    diagnostics = ObservabilityDiagnostics(
        jacobian_rank=0,
        singular_values=(0.0,) * 6,
        condition_number=math.inf,
        covariance_available=False,
        parameter_count=6,
        scalar_measurement_count=6,
        distinct_epoch_count=1,
        arc_seconds=0.0,
        measurement_types=("range",),
    )
    payload = diagnostics.to_dict()
    assert payload["condition_number"] is None
    assert json.dumps(payload, allow_nan=False)


def test_station_definition_conflict_is_rejected():
    position, velocity = circular_state()
    observations = make_observations(position, velocity, offsets=(-60.0, 60.0))
    conflicting = observations[1]
    observations[1] = type(conflicting)(
        observation_id="CONFLICT",
        epoch=conflicting.epoch,
        station=GroundStation(conflicting.station.station_id, 0.0, 0.0, 0.0),
        measurement_type=conflicting.measurement_type,
        value=conflicting.value,
        sigma=conflicting.sigma,
    )
    with pytest.raises(EstimationError, match="different station definitions"):
        fit(position, velocity, observations)
