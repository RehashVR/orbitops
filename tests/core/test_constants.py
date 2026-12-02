"""Tests for Earth physical constants."""

import math

from orbitops.core.constants import (
    EARTH_FLATTENING,
    EARTH_MU_KM3_S2,
    EARTH_RADIUS_EQUATORIAL_KM,
    EARTH_RADIUS_POLAR_KM,
    EARTH_ROTATION_RATE_RAD_S,
)


def test_earth_mu_positive_and_finite() -> None:
    assert math.isfinite(EARTH_MU_KM3_S2)
    assert EARTH_MU_KM3_S2 > 0.0


def test_earth_mu_matches_iers_value() -> None:
    # IERS Conventions (2010) / NASA GSFC standard value
    assert abs(EARTH_MU_KM3_S2 - 398600.4418) < 1e-9


def test_equatorial_radius_matches_wgs84() -> None:
    assert abs(EARTH_RADIUS_EQUATORIAL_KM - 6378.1370) < 1e-9


def test_flattening_matches_wgs84() -> None:
    expected = 1.0 / 298.257223563
    assert abs(EARTH_FLATTENING - expected) < 1e-15


def test_polar_radius_derived_consistently() -> None:
    expected = EARTH_RADIUS_EQUATORIAL_KM * (1.0 - EARTH_FLATTENING)
    assert abs(EARTH_RADIUS_POLAR_KM - expected) < 1e-9


def test_polar_radius_less_than_equatorial() -> None:
    assert EARTH_RADIUS_POLAR_KM < EARTH_RADIUS_EQUATORIAL_KM


def test_rotation_rate_positive() -> None:
    assert math.isfinite(EARTH_ROTATION_RATE_RAD_S)
    assert EARTH_ROTATION_RATE_RAD_S > 0.0
