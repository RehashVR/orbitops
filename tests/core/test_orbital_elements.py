"""Tests for the OrbitalElements data model and validation."""

import math

import pytest

from orbitops.core.constants import EARTH_MU_KM3_S2
from orbitops.core.orbital_elements import OrbitalElements, orbital_period_seconds


def test_valid_elements_construct() -> None:
    coe = OrbitalElements(
        a=7000.0,
        e=0.1,
        i=math.radians(28.5),
        raan=math.radians(40.0),
        argp=math.radians(30.0),
        nu=math.radians(45.0),
    )
    assert coe.a == 7000.0
    assert coe.e == 0.1
    assert coe.is_circular is False


def test_circular_orbit_flag() -> None:
    coe = OrbitalElements(a=7000.0, e=0.0, i=math.radians(28.5), raan=None, argp=None, nu=None)
    assert coe.is_circular is True


def test_negative_semi_major_axis_rejected() -> None:
    with pytest.raises(ValueError, match="positive"):
        OrbitalElements(
            a=-7000.0,
            e=0.1,
            i=math.radians(28.5),
            raan=None,
            argp=None,
            nu=None,
        )


def test_zero_semi_major_axis_rejected() -> None:
    with pytest.raises(ValueError, match="positive"):
        OrbitalElements(
            a=0.0,
            e=0.1,
            i=math.radians(28.5),
            raan=None,
            argp=None,
            nu=None,
        )


def test_eccentricity_too_large_rejected() -> None:
    with pytest.raises(ValueError, match="0 <= e < 1"):
        OrbitalElements(
            a=7000.0,
            e=1.0,
            i=math.radians(28.5),
            raan=None,
            argp=None,
            nu=None,
        )


def test_eccentricity_negative_rejected() -> None:
    with pytest.raises(ValueError, match="0 <= e < 1"):
        OrbitalElements(
            a=7000.0,
            e=-0.1,
            i=math.radians(28.5),
            raan=None,
            argp=None,
            nu=None,
        )


def test_inclination_out_of_range_rejected() -> None:
    with pytest.raises(ValueError, match="0 <= i <= pi"):
        OrbitalElements(
            a=7000.0,
            e=0.1,
            i=math.radians(200.0),
            raan=None,
            argp=None,
            nu=None,
        )


def test_angles_normalized_to_two_pi() -> None:
    coe = OrbitalElements(
        a=7000.0,
        e=0.1,
        i=math.radians(28.5),
        raan=math.radians(400.0),  # 400 deg -> 40 deg
        argp=math.radians(-30.0),  # -30 deg -> 330 deg
        nu=math.radians(45.0),
    )
    assert math.isclose(coe.raan, math.radians(40.0), rel_tol=1e-12)
    assert math.isclose(coe.argp, math.radians(330.0), rel_tol=1e-12)


def test_none_angles_remain_none() -> None:
    coe = OrbitalElements(
        a=7000.0,
        e=0.0,
        i=math.radians(0.0),
        raan=None,
        argp=None,
        nu=None,
    )
    assert coe.raan is None
    assert coe.argp is None
    assert coe.nu is None


def test_orbital_period_positive() -> None:
    period = orbital_period_seconds(7000.0)
    assert period > 0.0


def test_orbital_period_keplers_third_law() -> None:
    # T = 2*pi*sqrt(a^3/mu)
    a = 7000.0
    expected = 2.0 * math.pi * math.sqrt(a**3 / EARTH_MU_KM3_S2)
    assert math.isclose(orbital_period_seconds(a), expected, rel_tol=1e-12)


def test_orbital_period_non_positive_rejected() -> None:
    with pytest.raises(ValueError, match="positive"):
        orbital_period_seconds(-7000.0)
