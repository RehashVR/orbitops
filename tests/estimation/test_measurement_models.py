"""Measurement-model geometry: range, range rate, azimuth and elevation."""

from __future__ import annotations

import math
from dataclasses import replace

import pytest
from astropy.time import Time

from orbitops.core.frames import FrameStateError, itrs_to_gcrs
from orbitops.core.state import FramedState
from orbitops.core.state_vectors import StateVector
from orbitops.estimation import (
    Observation,
    predict_from_frame,
    predict_observation,
    topocentric_frame,
    topocentric_measurements,
)
from orbitops.mission.ground_station import (
    GroundStation,
    enu_unit_vectors,
    topocentric_state,
)
from tests.estimation.synthetic import (
    MADRID,
    STATIONS,
    circular_state,
    inclined_state,
    independent_measurement,
    truth_state,
)

EPOCH = Time("2026-06-01T00:00:00", scale="utc")
EARTH_FIXED_VELOCITY = (0.0, 0.0, 0.0)


def state_from_itrs(
    position: tuple[float, float, float],
    epoch: Time = EPOCH,
    velocity: tuple[float, float, float] = EARTH_FIXED_VELOCITY,
) -> FramedState:
    """Build a GCRS state from an ITRS Cartesian position/velocity."""
    return itrs_to_gcrs(
        FramedState(
            state=StateVector(*position, *velocity),
            frame="ITRS",
            epoch=epoch,
            model="geometry",
        )
    )


def offset_state(
    station: GroundStation,
    east_km: float = 0.0,
    north_km: float = 0.0,
    up_km: float = 0.0,
) -> FramedState:
    east, north, up = enu_unit_vectors(station)
    position = tuple(
        station.itrs_position_km()[index]
        + east[index] * east_km
        + north[index] * north_km
        + up[index] * up_km
        for index in range(3)
    )
    return state_from_itrs(position)


# ---------------------------------------------------------------------------
# Range and range rate
# ---------------------------------------------------------------------------


def test_range_matches_independent_geometry():
    position, velocity = circular_state()
    state = truth_state(position, velocity, 0.0)
    predicted = topocentric_measurements(state, MADRID)
    expected = independent_measurement(state, MADRID)
    assert predicted["range"] == pytest.approx(expected["range"], abs=1e-9)
    assert 500.0 < predicted["range"] < 20000.0


def test_range_rate_matches_independent_geometry_for_all_stations():
    position, velocity = circular_state()
    for offset in (-240.0, 0.0, 240.0):
        state = truth_state(position, velocity, offset)
        for station in STATIONS:
            predicted = topocentric_measurements(state, station)
            expected = independent_measurement(state, station)
            assert predicted["range_rate"] == pytest.approx(expected["range_rate"], abs=1e-8)


def test_range_rate_closing_is_positive_and_receding_is_negative():
    frame = topocentric_frame(MADRID, EPOCH)
    base = offset_state(MADRID, up_km=1000.0)
    toward = tuple(value - frame.up[index] * 2.0 for index, value in enumerate(base.velocity))
    away = tuple(value + frame.up[index] * 1.5 for index, value in enumerate(base.velocity))
    closing = FramedState(
        state=StateVector(*base.position, *toward),
        frame="GCRS",
        epoch=EPOCH,
        model="test",
    )
    receding = FramedState(
        state=StateVector(*base.position, *away),
        frame="GCRS",
        epoch=EPOCH,
        model="test",
    )
    assert topocentric_measurements(closing, MADRID)["range_rate"] == pytest.approx(2.0, abs=1e-9)
    assert topocentric_measurements(receding, MADRID)["range_rate"] == pytest.approx(-1.5, abs=1e-9)


def test_range_rate_zero_for_co_rotating_spacecraft():
    state = offset_state(MADRID, east_km=500.0, up_km=2000.0)
    predicted = topocentric_measurements(state, MADRID)
    assert predicted["range_rate"] == pytest.approx(0.0, abs=1e-9)


def test_range_rate_includes_station_inertial_velocity():
    """Ignoring the station's Earth-rotation velocity changes the rate sharply."""
    position, velocity = circular_state()
    state = truth_state(position, velocity, 0.0)
    predicted = topocentric_measurements(state, MADRID)
    frame = topocentric_frame(MADRID, state.epoch)
    no_station_velocity = predict_from_frame(
        state, replace(frame, velocity_gcrs_km_s=(0.0, 0.0, 0.0))
    )
    # A LEO spacecraft moves at ~7.5 km/s; the station term is hundreds of m/s.
    assert abs(predicted["range_rate"] - no_station_velocity["range_rate"]) > 0.1
    assert predicted["range_rate"] == pytest.approx(
        independent_measurement(state, MADRID)["range_rate"], abs=1e-8
    )


def test_station_frame_has_inertial_velocity_and_orthonormal_axes():
    frame = topocentric_frame(MADRID, EPOCH)
    speed = math.sqrt(sum(value * value for value in frame.velocity_gcrs_km_s))
    # Earth rotation at Madrid's latitude is about 0.36 km/s.
    assert 0.3 < speed < 0.5
    for first, second in (
        (frame.east, frame.north),
        (frame.east, frame.up),
        (frame.north, frame.up),
    ):
        assert sum(a * b for a, b in zip(first, second, strict=True)) == pytest.approx(
            0.0, abs=1e-9
        )
        assert sum(value * value for value in first) == pytest.approx(1.0, abs=1e-9)
        assert sum(value * value for value in second) == pytest.approx(1.0, abs=1e-9)


# ---------------------------------------------------------------------------
# Azimuth and elevation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "offsets, expected_deg",
    [
        ((0.0, 1000.0, 0.0), 0.0),
        ((1000.0, 0.0, 0.0), 90.0),
        ((0.0, -1000.0, 0.0), 180.0),
        ((-1000.0, 0.0, 0.0), 270.0),
    ],
)
def test_azimuth_quadrants_follow_east_of_north(offsets, expected_deg):
    state = offset_state(MADRID, *offsets)
    predicted = topocentric_measurements(state, MADRID)
    difference_deg = (math.degrees(predicted["azimuth"]) - expected_deg + 180.0) % 360.0 - 180.0
    assert difference_deg == pytest.approx(0.0, abs=1e-6)


def test_elevation_is_geometry_above_local_horizon():
    overhead = offset_state(MADRID, up_km=1000.0)
    assert topocentric_measurements(overhead, MADRID)["elevation"] == pytest.approx(
        math.pi / 2, abs=1e-6
    )
    horizontal = offset_state(MADRID, east_km=1000.0)
    assert topocentric_measurements(horizontal, MADRID)["elevation"] == pytest.approx(0.0, abs=1e-6)
    below = offset_state(MADRID, up_km=-1000.0)
    assert topocentric_measurements(below, MADRID)["elevation"] == pytest.approx(
        -math.pi / 2, abs=1e-6
    )


def test_azimuth_and_elevation_match_independent_geometry():
    position, velocity = inclined_state()
    for offset in (-120.0, 0.0, 120.0):
        state = truth_state(position, velocity, offset)
        for station in STATIONS:
            predicted = topocentric_measurements(state, station)
            expected = independent_measurement(state, station)
            assert predicted["azimuth"] == pytest.approx(expected["azimuth"], abs=1e-9)
            assert predicted["elevation"] == pytest.approx(expected["elevation"], abs=1e-9)


# ---------------------------------------------------------------------------
# Multiple stations, observation prediction, invalid geometry
# ---------------------------------------------------------------------------


def test_multiple_stations_at_one_epoch_give_distinct_geometry():
    position, velocity = circular_state()
    state = truth_state(position, velocity, 0.0)
    predictions = [topocentric_measurements(state, station) for station in STATIONS]
    ranges = [value["range"] for value in predictions]
    azimuths = [value["azimuth"] for value in predictions]
    assert len({round(value, 6) for value in ranges}) == len(ranges)
    assert len({round(value, 6) for value in azimuths}) == len(azimuths)


def test_predict_observation_selects_the_requested_channel():
    position, velocity = circular_state()
    state = truth_state(position, velocity, 0.0)
    all_values = topocentric_measurements(state, MADRID)
    for kind, expected in all_values.items():
        observation = Observation(
            observation_id=kind,
            epoch=state.epoch,
            station=MADRID,
            measurement_type=kind,
            value=expected,
            sigma=0.01,
        )
        assert predict_observation(state, observation) == pytest.approx(expected)


def test_measurement_model_rejects_non_gcrs_state():
    state = offset_state(MADRID, up_km=1000.0).with_frame("ITRS")
    with pytest.raises(FrameStateError, match="GCRS"):
        topocentric_measurements(state, MADRID)


def test_spacecraft_at_station_is_invalid_geometry():
    coincident = FramedState(
        state=StateVector(*MADRID.itrs_position_km(), 0.0, 0.0, 0.0),
        frame="ITRS",
        epoch=EPOCH,
    )
    with pytest.raises(ValueError, match="coincides"):
        topocentric_state(MADRID, coincident)
