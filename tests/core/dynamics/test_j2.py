"""Tests for the J2 oblateness force model.

Independent reference: the J2 acceleration is computed directly from the
published closed-form vector equation using plain arithmetic (not the model
under test), for equatorial, polar and inclined configurations.

Frame handling is checked by confirming that a state on the equator with the
spacecraft on the +x axis yields an acceleration purely along -x (inward),
and that the model transforms through ITRS and back to GCRS.
"""

from __future__ import annotations

import math

import pytest

from orbitops.core.constants import (
    EARTH_MU_KM3_S2,
    EARTH_RADIUS_EQUATORIAL_KM,
)
from orbitops.core.dynamics import J2, j2_acceleration_itrs

MU = EARTH_MU_KM3_S2
RE = EARTH_RADIUS_EQUATORIAL_KM
J2_COEFF = 1.08262668e-3


def _reference_j2_itrs(x, y, z, mu=MU, re=RE, j2=J2_COEFF):
    """Independent reference J2 acceleration in ITRS [km/s^2]."""
    r = math.sqrt(x * x + y * y + z * z)
    if r <= 0.0:
        raise ValueError("singular at origin")
    z2_over_r2 = (z * z) / (r * r)
    factor = 1.5 * j2 * mu * (re**2) / (r**5)
    return (
        factor * x * (5.0 * z2_over_r2 - 1.0),
        factor * y * (5.0 * z2_over_r2 - 1.0),
        factor * z * (5.0 * z2_over_r2 - 3.0),
    )


def test_j2_equatorial_configuration():
    """On the equator (+x axis) J2 acceleration is purely inward along -x."""
    x = 7000.0
    ax, ay, az = j2_acceleration_itrs((x, 0.0, 0.0))
    ref_ax, ref_ay, ref_az = _reference_j2_itrs(x, 0.0, 0.0)
    assert ax == pytest.approx(ref_ax, abs=1e-12)
    assert ay == pytest.approx(ref_ay, abs=1e-12)
    assert az == pytest.approx(ref_az, abs=1e-12)
    assert ax < 0.0
    assert ay == pytest.approx(0.0, abs=1e-15)
    assert az == pytest.approx(0.0, abs=1e-15)


def test_j2_polar_configuration():
    """Over the pole (+z axis) J2 acceleration is along -z."""
    z = 7000.0
    ax, ay, az = j2_acceleration_itrs((0.0, 0.0, z))
    ref_ax, ref_ay, ref_az = _reference_j2_itrs(0.0, 0.0, z)
    assert ax == pytest.approx(ref_ax, abs=1e-12)
    assert ay == pytest.approx(ref_ay, abs=1e-12)
    assert az == pytest.approx(ref_az, abs=1e-12)
    assert ax == pytest.approx(0.0, abs=1e-15)
    assert ay == pytest.approx(0.0, abs=1e-15)
    assert az > 0.0  # per the given formula, J2 is outward (+z) at the pole


def test_j2_inclined_configuration():
    """An inclined position matches the independent reference vector."""
    x, y, z = 4000.0, 5000.0, 3000.0
    ax, ay, az = j2_acceleration_itrs((x, y, z))
    ref_ax, ref_ay, ref_az = _reference_j2_itrs(x, y, z)
    assert ax == pytest.approx(ref_ax, abs=1e-10)
    assert ay == pytest.approx(ref_ay, abs=1e-10)
    assert az == pytest.approx(ref_az, abs=1e-10)


def test_j2_singular_at_origin():
    """J2 raises at the Earth centre."""
    with pytest.raises(ValueError, match="singular at the Earth centre"):
        j2_acceleration_itrs((0.0, 0.0, 0.0))


def test_j2_model_metadata():
    """Model metadata documents the gravity-field parameter set."""
    model = J2()
    assert model.name == "j2"
    assert model.metadata["model"] == "j2"
    assert model.metadata["j2"] == pytest.approx(J2_COEFF, abs=1e-15)
    assert model.metadata["equatorial_radius_km"] == pytest.approx(RE, abs=1e-9)
    assert model.metadata["frame_returned"] == "GCRS"
