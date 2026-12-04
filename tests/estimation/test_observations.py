"""Observation-record validation and azimuth branch-cut residuals."""

from __future__ import annotations

import math

import numpy as np
import pytest
from astropy.time import Time

from orbitops.estimation import (
    MEASUREMENT_TYPES,
    MEASUREMENT_UNITS,
    Observation,
    ObservationError,
    azimuth_difference,
    measurement_residual,
    validate_observations,
)
from orbitops.mission.ground_station import GroundStation

STATION = GroundStation("MADRID", 40.4168, -3.7038, 0.65)
EPOCH = Time("2026-06-01T00:00:00", scale="utc")


def observation(**overrides) -> Observation:
    values = {
        "observation_id": "OBS-1",
        "epoch": EPOCH,
        "station": STATION,
        "measurement_type": "range",
        "value": 1000.0,
        "sigma": 0.01,
        "provenance": "test",
    }
    values.update(overrides)
    return Observation(**values)


def test_observation_preserves_metadata_and_units():
    record = observation(measurement_type="range_rate", value=-1.5, sigma=0.002)
    assert record.observation_id == "OBS-1"
    assert record.epoch is EPOCH
    assert record.time_scale == "utc"
    assert record.station == STATION
    assert record.measurement_type == "range_rate"
    assert record.value == -1.5
    assert record.sigma == 0.002
    assert record.units == "km/s"
    assert record.provenance == "test"
    payload = record.to_dict()
    assert payload["units"] == "km/s"
    assert payload["time_scale"] == "utc"


def test_supported_types_and_units_are_consistent():
    assert MEASUREMENT_TYPES == ("range", "range_rate", "azimuth", "elevation")
    assert MEASUREMENT_UNITS == {
        "range": "km",
        "range_rate": "km/s",
        "azimuth": "rad",
        "elevation": "rad",
    }


@pytest.mark.parametrize(
    "overrides, match",
    [
        ({"observation_id": ""}, "observation_id"),
        ({"observation_id": "  "}, "observation_id"),
        ({"epoch": "2026-06-01T00:00:00"}, "astropy"),
        ({"epoch": Time(["2026-06-01", "2026-06-02"])}, "scalar"),
        ({"station": "MADRID"}, "GroundStation"),
        ({"measurement_type": "doppler"}, "measurement_type"),
        ({"value": float("nan")}, "finite"),
        ({"value": float("inf")}, "finite"),
        ({"sigma": 0.0}, "sigma"),
        ({"sigma": -1.0}, "sigma"),
        ({"sigma": float("nan")}, "sigma"),
        ({"measurement_type": "range", "value": -5.0}, "positive"),
        ({"measurement_type": "azimuth", "value": -0.1}, "azimuth"),
        ({"measurement_type": "azimuth", "value": 2.0 * math.pi}, "azimuth"),
        ({"measurement_type": "elevation", "value": 2.0}, "elevation"),
        ({"measurement_type": "elevation", "value": -2.0}, "elevation"),
    ],
)
def test_invalid_observations_are_rejected(overrides, match):
    with pytest.raises(ObservationError, match=match):
        observation(**overrides)


def test_valid_boundary_values_are_accepted():
    assert observation(measurement_type="azimuth", value=0.0).value == 0.0
    assert observation(measurement_type="elevation", value=math.pi / 2).value == math.pi / 2
    assert observation(measurement_type="range_rate", value=-2.0).value == -2.0


def test_empty_observation_set_is_rejected():
    with pytest.raises(ObservationError, match="at least one"):
        validate_observations([])


def test_duplicate_identifiers_are_rejected():
    with pytest.raises(ObservationError, match="unique"):
        validate_observations([observation(), observation(measurement_type="range_rate")])


def test_validate_returns_immutable_tuple():
    records = validate_observations([observation()])
    assert isinstance(records, tuple)
    assert records[0].observation_id == "OBS-1"


def test_azimuth_residual_wraps_across_zero():
    assert azimuth_difference(0.01, 2.0 * math.pi - 0.01) == pytest.approx(0.02)
    assert azimuth_difference(2.0 * math.pi - 0.01, 0.01) == pytest.approx(-0.02)
    assert azimuth_difference(0.0, math.pi) == pytest.approx(-math.pi)
    assert azimuth_difference(0.5, 0.5) == pytest.approx(0.0)


def test_non_azimuth_residuals_are_plain_differences():
    assert measurement_residual("range", 100.0, 99.5) == pytest.approx(0.5)
    assert measurement_residual("range_rate", -1.0, -2.0) == pytest.approx(1.0)
    assert measurement_residual("elevation", 0.2, 0.1) == pytest.approx(0.1)


def test_residual_sign_is_predicted_minus_observed():
    records = [observation(measurement_type="range", value=1000.0)]
    predicted = 1000.5
    residual = measurement_residual("range", predicted, records[0].value)
    assert residual == pytest.approx(0.5)
    assert residual / records[0].sigma == pytest.approx(50.0)


def test_observation_is_hashable_and_frozen():
    from dataclasses import FrozenInstanceError

    record = observation()
    assert hash(record) == hash(observation())
    with pytest.raises(FrozenInstanceError):
        record.value = 1.0  # type: ignore[misc]


def test_azimuth_normalisation_used_by_test_data():
    angle = np.mod(-0.1, 2.0 * math.pi)
    assert 0.0 <= angle < 2.0 * math.pi
