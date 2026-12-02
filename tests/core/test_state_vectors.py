"""Tests for Cartesian state vectors and vector utilities."""

import pytest

from orbitops.core.state_vectors import (
    StateVector,
    cross_product,
    dot_product,
    state_vector_magnitude,
)


def test_state_vector_construct() -> None:
    sv = StateVector(1000.0, 2000.0, 3000.0, 1.0, 2.0, 3.0)
    assert sv.position == (1000.0, 2000.0, 3000.0)
    assert sv.velocity == (1.0, 2.0, 3.0)


def test_state_vector_nan_rejected() -> None:
    with pytest.raises(ValueError, match="finite"):
        StateVector(float("nan"), 0.0, 0.0, 0.0, 0.0, 0.0)


def test_state_vector_inf_rejected() -> None:
    with pytest.raises(ValueError, match="finite"):
        StateVector(1.0, 2.0, 3.0, float("inf"), 0.0, 0.0)


def test_magnitude_unit_vector() -> None:
    assert state_vector_magnitude((3.0, 4.0, 0.0)) == 5.0


def test_magnitude_zero() -> None:
    assert state_vector_magnitude((0.0, 0.0, 0.0)) == 0.0


def test_dot_product() -> None:
    assert dot_product((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)) == 0.0
    assert dot_product((1.0, 2.0, 3.0), (1.0, 2.0, 3.0)) == 14.0


def test_cross_product_orthogonal() -> None:
    result = cross_product((1.0, 0.0, 0.0), (0.0, 1.0, 0.0))
    assert result == (0.0, 0.0, 1.0)
    # Cross product is orthogonal to both inputs
    assert dot_product(result, (1.0, 0.0, 0.0)) == 0.0
    assert dot_product(result, (0.0, 1.0, 0.0)) == 0.0


def test_cross_product_anticommutative() -> None:
    a = cross_product((1.0, 0.0, 0.0), (0.0, 1.0, 0.0))
    b = cross_product((0.0, 1.0, 0.0), (1.0, 0.0, 0.0))
    assert a[0] == -b[0] and a[1] == -b[1] and a[2] == -b[2]


def test_altitude_above_surface() -> None:
    sv = StateVector(7000.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    assert sv.altitude_km() > 0.0
