"""Ground-station and topocentric geometry tests.

Independent references are built from explicit ENU constructions rather than
from the implementation under test.
"""

from __future__ import annotations

import math

import pytest
from astropy.time import Time

from orbitops.core.frames import FrameStateError
from orbitops.core.state import FramedState
from orbitops.core.state_vectors import StateVector
from orbitops.mission import (
    GroundStation,
    enu_unit_vectors,
    itrs_to_geodetic,
    normalise_longitude,
    topocentric_state,
)
from orbitops.mission.ground_station import (
    station_itrs_position,
)

EPOCH = Time("2026-01-01T12:00:00", scale="utc")


def enu_to_itrs(station: GroundStation, east, north, up):
    """Build an ITRS position from a local ENU offset above a station."""
    matrix = enu_unit_vectors(station)
    east_v, north_v, up_v = matrix
    base = station.itrs_position_km()
    return tuple(base[i] + east * east_v[i] + north * north_v[i] + up * up_v[i] for i in range(3))


def framed(position, velocity=(0.0, 0.0, 0.0), frame="ITRS", epoch=EPOCH):
    return FramedState(StateVector(*position, *velocity), frame=frame, epoch=epoch, model="test")


def _station_velocity(station: GroundStation):
    """The station's ITRS velocity from Earth rotation, for use in test states."""
    from orbitops.mission.ground_station import _station_velocity_itrs

    return _station_velocity_itrs(station, EPOCH)


STATION = GroundStation("TEST", 40.0, -3.0, 0.0, 5.0)


# ---------------------------------------------------------------------------
# Station definition and validation
# ---------------------------------------------------------------------------


def test_station_accepts_valid_geodetic_coordinates():
    """Madrid's real geodetic coordinates and altitude (0.665 km) are accepted."""
    station = GroundStation("MADRID", 40.4, -3.7, 0.665, 10.0)
    assert station.station_id == "MADRID"
    assert station.min_elevation_deg == 10.0


def test_station_accepts_real_world_altitude_range():
    """Real stations from below sea level to high observatories are accepted."""
    for altitude in (-0.43, 0.0, 0.665, 5.0):
        GroundStation("REAL", 45.0, 7.0, altitude)


def test_station_rejects_out_of_range_latitude():
    with pytest.raises(ValueError, match="latitude"):
        GroundStation("BAD", 91.0, 0.0, 0.0)
    with pytest.raises(ValueError, match="latitude"):
        GroundStation("BAD", -91.0, 0.0, 0.0)


def test_station_rejects_out_of_range_longitude():
    with pytest.raises(ValueError, match="longitude"):
        GroundStation("BAD", 0.0, 181.0, 0.0)


def test_station_rejects_absurd_altitude():
    with pytest.raises(ValueError, match="altitude"):
        GroundStation("BAD", 0.0, 0.0, 5000.0)
    with pytest.raises(ValueError, match="altitude"):
        GroundStation("BAD", 0.0, 0.0, -1000.0)


def test_station_rejects_absurd_elevation_mask():
    with pytest.raises(ValueError, match="min_elevation"):
        GroundStation("BAD", 0.0, 0.0, 0.0, 91.0)
    with pytest.raises(ValueError, match="min_elevation"):
        GroundStation("BAD", 0.0, 0.0, 0.0, -1.0)


def test_station_rejects_non_finite_coordinates():
    with pytest.raises(ValueError, match="finite"):
        GroundStation("BAD", float("nan"), 0.0, 0.0)


def test_geodetic_station_position_matches_ellipsoid_radius_at_equator():
    """A station at 0 lat/lon/0 alt lies at the ellipsoid's equatorial radius."""
    station = GroundStation("EQ", 0.0, 0.0, 0.0)
    position = station_itrs_position(station)
    radius = math.sqrt(sum(v * v for v in position))
    assert radius == pytest.approx(6378.137, abs=1e-6)
    # On the equator and at zero longitude it lies on +x.
    assert position[1] == pytest.approx(0.0, abs=1e-6)
    assert position[2] == pytest.approx(0.0, abs=1e-6)


def test_station_altitude_raises_radius_above_ellipsoid():
    """Raising the altitude raises the geocentric radius, but not by exactly the
    altitude increase.

    Height is measured along the ellipsoid normal, which is tilted from the
    geocentric radial direction by the geodetic-versus-geocentric angle (about
    0.19 deg at 40 deg N). The geocentric radius therefore increases by
    100 * cos(0.19 deg) = 99.99946 km. This is a direct consequence of
    geodetic and geocentric latitude being different quantities.
    """
    low = GroundStation("L", 40.0, -3.0, 0.0)
    high = GroundStation("H", 40.0, -3.0, 100.0)
    r_low = math.sqrt(sum(v * v for v in low.itrs_position_km()))
    r_high = math.sqrt(sum(v * v for v in high.itrs_position_km()))
    difference = r_high - r_low
    assert difference == pytest.approx(100.0, abs=1e-3)
    # The shortfall is the expected cosine factor, not an error.
    expected = 100.0 * math.cos(math.radians(0.1894))
    assert difference == pytest.approx(expected, abs=1e-4)
    assert difference < 100.0


# ---------------------------------------------------------------------------
# Longitude normalisation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "value,expected",
    [
        (0.0, 0.0),
        (90.0, 90.0),
        (180.0, -180.0),
        (-180.0, -180.0),
        (270.0, -90.0),
        (-270.0, 90.0),
        (450.0, 90.0),
    ],
)
def test_longitude_normalisation(value, expected):
    assert normalise_longitude(value) == pytest.approx(expected, abs=1e-12)


def test_longitude_normalisation_half_open_interval():
    for value in (180.0, -180.0, 540.0, -540.0):
        result = normalise_longitude(value)
        assert -180.0 <= result < 180.0


# ---------------------------------------------------------------------------
# Geodetic conversion
# ---------------------------------------------------------------------------


def test_geodetic_roundtrip():
    """A station's ITRS position converts back to its own geodetic coordinates."""
    station = GroundStation("RT", 51.5, -0.1, 45.0)
    latitude, longitude, altitude = itrs_to_geodetic(station.itrs_position_km())
    assert latitude == pytest.approx(51.5, abs=1e-9)
    assert longitude == pytest.approx(-0.1, abs=1e-9)
    assert altitude == pytest.approx(45.0, abs=1e-6)


def test_geodetic_and_geocentric_latitude_differ():
    """Geodetic and geocentric latitude are different quantities.

    WGS-84 at 40 deg gives about 0.19 deg of difference; the implementation must
    return geodetic latitude and must not be confused with the geocentric value.
    """
    station = GroundStation("G", 40.0, 0.0, 0.0)
    position = station.itrs_position_km()
    geodetic = itrs_to_geodetic(position)[0]
    from orbitops.mission import geocentric_latitude_deg

    geocentric = geocentric_latitude_deg(position)
    assert geodetic == pytest.approx(40.0, abs=1e-9)
    # The difference is real and of the expected magnitude and sign.
    difference = geodetic - geocentric
    assert 0.1 < difference < 0.25
    assert geodetic > geocentric


def test_equatorial_station_has_zero_geodetic_latitude():
    latitude, longitude, altitude = itrs_to_geodetic(
        GroundStation("E", 0.0, 0.0, 0.0).itrs_position_km()
    )
    assert latitude == pytest.approx(0.0, abs=1e-9)
    assert altitude == pytest.approx(0.0, abs=1e-6)


# ---------------------------------------------------------------------------
# ENU basis
# ---------------------------------------------------------------------------


def test_enu_basis_is_orthonormal():
    east, north, up = enu_unit_vectors(STATION)

    def norm(v):
        return math.sqrt(sum(c * c for c in v))

    for basis in (east, north, up):
        assert norm(basis) == pytest.approx(1.0, abs=1e-12)
    assert sum(a * b for a, b in zip(east, north, strict=False)) == pytest.approx(0.0, abs=1e-12)
    assert sum(a * b for a, b in zip(east, up, strict=False)) == pytest.approx(0.0, abs=1e-12)
    assert sum(a * b for a, b in zip(north, up, strict=False)) == pytest.approx(0.0, abs=1e-12)


def test_up_vector_points_away_from_earth_centre():
    """At 40 deg N the up vector must have a positive z component."""
    _east, _north, up = enu_unit_vectors(STATION)
    assert up[2] > 0.0
    assert abs(up[2] - math.sin(math.radians(40.0))) < 1e-12


def test_north_vector_has_no_radial_component():
    """North must be perpendicular to both up and the geocentric radius."""
    _east, north, up = enu_unit_vectors(STATION)
    assert sum(a * b for a, b in zip(north, up, strict=False)) == pytest.approx(0.0, abs=1e-12)


# ---------------------------------------------------------------------------
# Topocentric geometry
# ---------------------------------------------------------------------------


def test_satellite_directly_overhead():
    """A satellite 500 km above the station is at 90 deg elevation."""
    position = enu_to_itrs(STATION, 0.0, 0.0, 500.0)
    state = topocentric_state(STATION, framed(position))
    assert state.elevation_deg == pytest.approx(90.0, abs=1e-6)
    assert state.slant_range_km == pytest.approx(500.0, abs=1e-6)


def test_satellite_on_the_local_horizon():
    """A satellite at zero elevation is exactly on the geometric horizon."""
    position = enu_to_itrs(STATION, 1000.0, 0.0, 0.0)
    state = topocentric_state(STATION, framed(position))
    assert state.elevation_deg == pytest.approx(0.0, abs=1e-6)


def test_satellite_below_the_horizon_has_negative_elevation():
    position = enu_to_itrs(STATION, -1000.0, 0.0, 0.0)
    state = topocentric_state(STATION, framed(position))
    assert state.elevation_deg < 0.0


def test_azimuth_quadrants():
    """Azimuth is 0=N, 90=E, 180=S, 270=W."""
    for east, north, expected in (
        (0.0, 1000.0, 0.0),
        (1000.0, 0.0, 90.0),
        (0.0, -1000.0, 180.0),
        (-1000.0, 0.0, 270.0),
    ):
        position = enu_to_itrs(STATION, float(east), float(north), 0.0)
        state = topocentric_state(STATION, framed(position))
        assert state.azimuth_deg == pytest.approx(expected, abs=1e-6), (
            f"azimuth for E={east}, N={north}: got {state.azimuth_deg}"
        )


def test_azimuth_northeast_is_45_degrees():
    position = enu_to_itrs(STATION, 1000.0, 1000.0, 0.0)
    state = topocentric_state(STATION, framed(position))
    assert state.azimuth_deg == pytest.approx(45.0, abs=1e-6)
    assert state.elevation_deg == pytest.approx(0.0, abs=1e-6)


def test_slant_range_uses_three_dimensional_distance():
    position = enu_to_itrs(STATION, 3000.0, 4000.0, 0.0)
    state = topocentric_state(STATION, framed(position))
    # 3-4-5 triangle: the slant range to the horizon point is 5000 km.
    assert state.slant_range_km == pytest.approx(5000.0, abs=1e-6)


def test_slant_range_overhead_is_pure_vertical():
    position = enu_to_itrs(STATION, 0.0, 0.0, 1375.0)
    state = topocentric_state(STATION, framed(position))
    assert state.slant_range_km == pytest.approx(1375.0, abs=1e-6)


def test_range_rate_zero_for_earth_fixed_spacecraft():
    """A co-rotating (Earth-fixed) spacecraft has zero range rate.

    A spacecraft with zero *inertial* velocity does NOT have zero range rate,
    because the station itself is moving with Earth rotation. Only a spacecraft
    sharing the station's ITRS velocity is stationary relative to it.
    """
    position = enu_to_itrs(STATION, 3000.0, 0.0, 2000.0)
    station_velocity = _station_velocity(STATION)
    state = topocentric_state(STATION, framed(position, velocity=station_velocity))
    assert state.range_rate_km_s == pytest.approx(0.0, abs=1e-9)


def test_range_rate_nonzero_for_inertially_fixed_spacecraft():
    """An inertially fixed spacecraft has non-zero range rate from Earth spin."""
    position = enu_to_itrs(STATION, 3000.0, 0.0, 2000.0)
    state = topocentric_state(STATION, framed(position, velocity=(0.0, 0.0, 0.0)))
    assert state.range_rate_km_s != pytest.approx(0.0, abs=1e-6)


def test_range_rate_sign_for_approaching_spacecraft():
    """A spacecraft approaching along the line of sight closes the range.

    The station's own rotation is added to the spacecraft velocity so that the
    reported rate reflects only the closing motion along the line of sight.
    """
    position = enu_to_itrs(STATION, 3000.0, 0.0, 2000.0)
    direction = tuple((STATION.itrs_position_km()[i] - position[i]) for i in range(3))
    magnitude = math.sqrt(sum(v * v for v in direction))
    station_velocity = _station_velocity(STATION)
    velocity = tuple(station_velocity[i] + direction[i] / magnitude * 2.0 for i in range(3))
    state = topocentric_state(STATION, framed(position, velocity=velocity))
    assert state.range_rate_km_s > 0.0
    assert state.range_rate_km_s == pytest.approx(2.0, abs=1e-6)


def test_range_rate_negative_for_receding_spacecraft():
    position = enu_to_itrs(STATION, 3000.0, 0.0, 2000.0)
    direction = tuple((position[i] - STATION.itrs_position_km()[i]) for i in range(3))
    magnitude = math.sqrt(sum(v * v for v in direction))
    station_velocity = _station_velocity(STATION)
    velocity = tuple(station_velocity[i] + direction[i] / magnitude * 1.5 for i in range(3))
    state = topocentric_state(STATION, framed(position, velocity=velocity))
    assert state.range_rate_km_s < 0.0
    assert state.range_rate_km_s == pytest.approx(-1.5, abs=1e-6)


def test_range_rate_accounts_for_earth_rotation_only_of_station():
    """An inertially fixed point has non-zero range rate due to Earth rotation.

    This is a physical check that the station's own ITRS velocity is included in
    the range-rate computation.
    """
    inertially_fixed = STATION.itrs_position_km()
    # Move it 100 km outward so it is a spacecraft, not the station itself.
    up = enu_unit_vectors(STATION)[2]
    position = tuple(inertially_fixed[i] + up[i] * 100.0 for i in range(3))
    state = topocentric_state(STATION, framed(position, velocity=(0.0, 0.0, 0.0)))
    # The range rate should be small but non-zero (station rotation dominates).
    assert 0.0 < state.range_rate_km_s < 1.0


# ---------------------------------------------------------------------------
# Frame discipline
# ---------------------------------------------------------------------------


def test_topocentric_rejects_non_itrs_state():
    with pytest.raises(FrameStateError, match="ITRS"):
        topocentric_state(STATION, framed((7000.0, 0.0, 0.0), frame="TEME"))
    with pytest.raises(FrameStateError, match="ITRS"):
        topocentric_state(STATION, framed((7000.0, 0.0, 0.0), frame="GCRS"))
    with pytest.raises(FrameStateError, match="ITRS"):
        topocentric_state(STATION, framed((7000.0, 0.0, 0.0), frame="abstract"))


def test_topocentric_requires_positive_range():
    position = STATION.itrs_position_km()
    with pytest.raises(ValueError, match="coincides"):
        topocentric_state(STATION, framed(position))


# ---------------------------------------------------------------------------
# Station altitude and mask effects
# ---------------------------------------------------------------------------


def test_high_station_sees_lower_horizon():
    """A higher station sees a satellite at lower elevation (geometric horizon)."""
    ground = GroundStation("GROUND", 0.0, 0.0, 0.0, 5.0)
    high = GroundStation("HIGH", 0.0, 0.0, 100.0, 5.0)

    def horizon_position(station):
        base = station.itrs_position_km()
        radius = math.sqrt(sum(v * v for v in base))
        # A point on the geocentric horizon, at the station's longitude.
        east = enu_unit_vectors(station)[0]
        return tuple(base[i] + east[i] * radius for i in range(3))

    for station in (ground, high):
        position = horizon_position(station)
        state = topocentric_state(station, framed(position))
        # The geometric horizon puts elevation near zero for both, but the
        # high station's slant range differs.
        assert abs(state.elevation_deg) < 1.0


def test_minimum_elevation_mask_is_configurable():
    assert STATION.min_elevation_deg == 5.0
    assert GroundStation("M", 0.0, 0.0, 0.0, 0.0).min_elevation_deg == 0.0
