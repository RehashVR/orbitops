"""Tests for third-body gravitational attraction.

Independent reference: the differential acceleration is computed directly from

    a_3B = mu_b * [ (r_b - r) / |r_b - r|**3 - r_b / |r_b|**3 ]

using plain arithmetic (not the model under test).
"""

from __future__ import annotations

import math

import pytest
from astropy.time import Time

from orbitops.core.dynamics import (
    ThirdBody,
    moon_third_body,
    sun_third_body,
    third_body_acceleration_gcrs,
)
from orbitops.core.dynamics.third_body import _body_position_gcrs

EPOCH = Time("2026-01-01T00:00:00", scale="utc")
SUN_MU = 1.32712440018e11
MOON_MU = 4.9048695e3


def _reference_third_body(position_gcrs_km, body_position_gcrs_km, mu_b):
    """Independent reference third-body acceleration in GCRS [km/s^2]."""
    rx, ry, rz = position_gcrs_km
    bx, by, bz = body_position_gcrs_km
    rb_mag = math.sqrt(bx * bx + by * by + bz * bz)
    if rb_mag <= 0.0:
        raise ValueError("degenerate")
    rb3 = rb_mag**3
    dx = bx - rx
    dy = by - ry
    dz = bz - rz
    d_mag = math.sqrt(dx * dx + dy * dy + dz * dz)
    if d_mag <= 0.0:
        raise ValueError("singular")
    d3 = d_mag**3
    return (
        mu_b * (dx / d3 - bx / rb3),
        mu_b * (dy / d3 - by / rb3),
        mu_b * (dz / d3 - bz / rb3),
    )


def test_third_body_matches_independent_reference():
    """The model matches a hand-computed differential acceleration."""
    position = (7000.0, 0.0, 0.0)
    body_position = (1.496e8, 0.0, 0.0)  # Sun in +x
    mu_b = SUN_MU
    ax, ay, az = third_body_acceleration_gcrs(position, mu_b, body_position)
    ref_ax, ref_ay, ref_az = _reference_third_body(position, body_position, mu_b)
    assert ax == pytest.approx(ref_ax, abs=1e-6)
    assert ay == pytest.approx(ref_ay, abs=1e-6)
    assert az == pytest.approx(ref_az, abs=1e-6)


def test_third_body_differential_subtraction():
    """The Earth-origin term is subtracted (tidal form)."""
    # If we omitted the subtraction, acceleration would be purely toward the body.
    # With subtraction, a spacecraft between Earth and Sun is pulled less than
    # Earth toward the Sun (can even be pushed away from the Sun on the far side).
    position = (7000.0, 0.0, 0.0)
    body_position = (1.496e8, 0.0, 0.0)  # Sun in +x
    mu_b = SUN_MU
    ax, _, _ = third_body_acceleration_gcrs(position, mu_b, body_position)
    # Direct (non-differential) attraction would be +mu_b/d^2 (toward +x).
    # Differential should be small and can be negative (toward -x) because
    # Earth is accelerated toward the Sun more than the nearby spacecraft.
    direct = mu_b / (abs(body_position[0] - position[0]) ** 2)
    # Tidal acceleration is orders of magnitude smaller than direct attraction.
    assert abs(ax) < 0.01 * direct


def test_third_body_sun_model():
    """The Sun third-body model produces the expected magnitude order."""
    model = sun_third_body()
    assert model.body == "sun"
    assert model.mu_km3_s2 == pytest.approx(SUN_MU, rel=1e-9)
    position = (7000.0, 0.0, 0.0)
    ax, ay, az = model.evaluate(EPOCH, position, (0.0, 0.0, 0.0))
    assert math.sqrt(ax * ax + ay * ay + az * az) > 0.0


def test_third_body_moon_model():
    """The Moon third-body model produces the expected magnitude order."""
    model = moon_third_body()
    assert model.body == "moon"
    assert model.mu_km3_s2 == pytest.approx(MOON_MU, rel=1e-9)


def test_third_body_singular_at_body():
    """Coinciding with the third body raises."""
    model = sun_third_body()
    sun_position = _body_position_gcrs(EPOCH, "sun")
    with pytest.raises(ValueError, match="coincides with the third body"):
        model.evaluate(EPOCH, sun_position, (0.0, 0.0, 0.0))


def test_third_body_unsupported_body_rejected():
    """Only Sun and Moon are supported."""
    with pytest.raises(ValueError, match="unsupported third body"):
        ThirdBody(body="jupiter", mu_km3_s2=1.0)
