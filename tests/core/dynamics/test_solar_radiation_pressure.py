"""Tests for the solar radiation pressure force model.

Independent reference: the SRP acceleration magnitude and direction are
computed directly from the published cannonball equation using plain
arithmetic (not the model under test).

    a = P * Cr * (A/m) * (AU/d)**2 * eta   (away from the Sun)
"""

from __future__ import annotations

import math

import pytest
from astropy.time import Time

from orbitops.core.dynamics import srp_acceleration_gcrs

P = 4.56e-6  # N/m^2 at 1 AU
AU_KM = 149597870.7
EPOCH = Time("2026-01-01T00:00:00", scale="utc")


def _reference_srp(position_gcrs_km, sun_position_gcrs_km, cr, area_over_mass, eta):
    """Independent reference SRP acceleration in GCRS [km/s^2]."""
    dx = position_gcrs_km[0] - sun_position_gcrs_km[0]
    dy = position_gcrs_km[1] - sun_position_gcrs_km[1]
    dz = position_gcrs_km[2] - sun_position_gcrs_km[2]
    d_sc_sun = math.sqrt(dx * dx + dy * dy + dz * dz)
    if d_sc_sun <= 0.0:
        raise ValueError("singular")
    inv_sq = (AU_KM / d_sc_sun) ** 2
    factor_m_s2 = P * cr * area_over_mass * inv_sq * eta
    factor_km_s2 = factor_m_s2 / 1000.0
    ux = dx / d_sc_sun
    uy = dy / d_sc_sun
    uz = dz / d_sc_sun
    return (factor_km_s2 * ux, factor_km_s2 * uy, factor_km_s2 * uz)


def test_srp_full_sunlight_matches_reference():
    """Full sunlight (sun-facing side) gives eta = 1 and the expected vector."""
    # Spacecraft on the Sun-facing side of Earth (depth <= 0) is full sunlight.
    sun = (1.496e8, 0.0, 0.0)  # Sun in +x
    sc = (1000.0, 0.0, 0.0)  # between Earth and Sun
    cr, aom, returned_eta = 1.3, 0.02, 1.0
    ax, ay, az, illumination = srp_acceleration_gcrs(
        sc, EPOCH, cr, aom, earth_sun_km=1.496e8, sun_position_gcrs_km=sun
    )
    assert illumination == pytest.approx(returned_eta, abs=1e-12)
    ref = _reference_srp(sc, sun, cr, aom, returned_eta)
    assert ax == pytest.approx(ref[0], abs=1e-18)
    assert ay == pytest.approx(ref[1], abs=1e-18)
    assert az == pytest.approx(ref[2], abs=1e-18)
    # Direction away from Sun: Sun is at +x, so away is -x.
    assert ax < 0.0


def test_srp_full_umbra_is_zero():
    """A spacecraft directly behind Earth (umbra) gets zero SRP."""
    sun = (1.496e8, 0.0, 0.0)  # Sun in +x
    sc = (-1000.0, 0.0, 0.0)  # behind Earth on the anti-Sun side
    ax, ay, az, eta = srp_acceleration_gcrs(
        sc, EPOCH, 1.3, 0.02, earth_sun_km=1.496e8, sun_position_gcrs_km=sun
    )
    assert eta == pytest.approx(0.0, abs=1e-12)
    assert ax == pytest.approx(0.0, abs=1e-15)
    assert ay == pytest.approx(0.0, abs=1e-15)
    assert az == pytest.approx(0.0, abs=1e-15)


def test_srp_inverse_square_scaling():
    """SRP scales as (AU/d)^2 with Sun-spacecraft distance."""
    sun = (1.496e8, 0.0, 0.0)
    cr, aom = 1.3, 0.02
    sc_near = (1000.0, 0.0, 0.0)
    sc_far = (2000.0, 0.0, 0.0)
    ax1, _, _, _ = srp_acceleration_gcrs(
        sc_near, EPOCH, cr, aom, earth_sun_km=1.496e8, sun_position_gcrs_km=sun
    )
    ax2, _, _, _ = srp_acceleration_gcrs(
        sc_far, EPOCH, cr, aom, earth_sun_km=1.496e8, sun_position_gcrs_km=sun
    )
    d_near = abs(sc_near[0] - sun[0])
    d_far = abs(sc_far[0] - sun[0])
    ratio_expected = (d_far / d_near) ** -2
    assert abs(ax2) == pytest.approx(abs(ax1) * ratio_expected, rel=1e-9)


def test_srp_scales_with_area_over_mass():
    """SRP scales linearly with area-to-mass ratio."""
    sun = (1.496e8, 0.0, 0.0)
    sc = (1000.0, 0.0, 0.0)
    ax1, _, _, _ = srp_acceleration_gcrs(
        sc, EPOCH, 1.3, 0.02, earth_sun_km=1.496e8, sun_position_gcrs_km=sun
    )
    ax2, _, _, _ = srp_acceleration_gcrs(
        sc, EPOCH, 1.3, 0.04, earth_sun_km=1.496e8, sun_position_gcrs_km=sun
    )
    assert ax2 == pytest.approx(2.0 * ax1, rel=1e-9)


def test_srp_zero_coefficient_is_zero():
    """Zero radiation-pressure coefficient gives zero SRP."""
    sun = (1.496e8, 0.0, 0.0)
    sc = (1000.0, 0.0, 0.0)
    ax, ay, az, eta = srp_acceleration_gcrs(
        sc, EPOCH, 0.0, 0.02, earth_sun_km=1.496e8, sun_position_gcrs_km=sun
    )
    assert ax == pytest.approx(0.0, abs=1e-18)
    assert ay == pytest.approx(0.0, abs=1e-18)
    assert az == pytest.approx(0.0, abs=1e-18)
    assert eta == pytest.approx(1.0)


def test_srp_direction_away_from_sun():
    """The acceleration vector points away from the Sun."""
    sun = (1.496e8, 0.0, 0.0)
    sc = (1000.0, 500.0, 0.0)
    ax, ay, az, _ = srp_acceleration_gcrs(
        sc, EPOCH, 1.3, 0.02, earth_sun_km=1.496e8, sun_position_gcrs_km=sun
    )
    dx = sc[0] - sun[0]
    dy = sc[1] - sun[1]
    # acceleration should be parallel to (dx, dy), pointing away from the Sun.
    assert ax <= 0.0  # Sun at +x, away has non-positive x
    cross = ax * dy - ay * dx
    assert cross == pytest.approx(0.0, abs=1e-12)


def test_srp_model_metadata():
    """Model metadata documents the cannonball assumption."""
    from orbitops.core.dynamics import SolarRadiationPressure

    model = SolarRadiationPressure(cr=1.3, area_over_mass_m2_kg=0.02)
    assert model.name == "solar_radiation_pressure"
    assert model.metadata["radiation_pressure_coefficient"] == pytest.approx(1.3)
    assert model.metadata["area_over_mass_m2_kg"] == pytest.approx(0.02)
    assert model.metadata["ephemeris_source"].startswith("astropy")
