"""Tests for the central gravity force model.

Independent reference: the plain two-body point-mass acceleration
    a = -mu * r / |r|**3
evaluated directly with the same mu.  These tests confirm the model returns
the expected vector in GCRS and handles the singular centre.
"""

from __future__ import annotations

import pytest

from orbitops.core.constants import EARTH_MU_KM3_S2
from orbitops.core.dynamics import CentralGravity, central_gravity_acceleration

MU = EARTH_MU_KM3_S2


def test_central_gravity_magnitude_matches_mu_over_r_squared():
    """At radius r the acceleration magnitude is mu / r^2, directed inward."""
    model = CentralGravity(mu_km3_s2=MU)
    position = (7000.0, 0.0, 0.0)
    ax, ay, az = model.evaluate(None, position, (0.0, 0.0, 0.0))
    expected = -MU / 7000.0**2
    assert ax == pytest.approx(expected, abs=1e-9)
    assert ay == pytest.approx(0.0, abs=1e-12)
    assert az == pytest.approx(0.0, abs=1e-12)


def test_central_gravity_points_inward_toward_origin():
    """The acceleration vector is anti-parallel to the position vector."""
    model = CentralGravity(mu_km3_s2=MU)
    position = (3.0, 4.0, 12.0)  # |r| = 13
    ax, ay, az = model.evaluate(None, position, (0.0, 0.0, 0.0))
    expected_factor = -MU / 13.0**3
    assert ax == pytest.approx(expected_factor * 3.0, abs=1e-9)
    assert ay == pytest.approx(expected_factor * 4.0, abs=1e-9)
    assert az == pytest.approx(expected_factor * 12.0, abs=1e-9)


def test_central_gravity_convenience_function():
    """The module-level function matches the class method."""
    ax, ay, az = central_gravity_acceleration((7000.0, 0.0, 0.0), MU)
    expected = -MU / 7000.0**2
    assert ax == pytest.approx(expected, abs=1e-9)
    assert ay == pytest.approx(0.0, abs=1e-12)
    assert az == pytest.approx(0.0, abs=1e-12)


def test_central_gravity_singular_at_origin():
    """Central gravity raises at the Earth centre."""
    model = CentralGravity(mu_km3_s2=MU)
    with pytest.raises(ValueError, match="singular at the Earth centre"):
        model.evaluate(None, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))


def test_central_gravity_metadata():
    """Model metadata identifies the gravitational parameter and frame."""
    model = CentralGravity(mu_km3_s2=MU)
    assert model.name == "central_gravity"
    assert model.metadata["model"] == "central_gravity"
    assert model.metadata["gravitational_parameter_km3_s2"] == MU
    assert model.metadata["frame"] == "GCRS"
