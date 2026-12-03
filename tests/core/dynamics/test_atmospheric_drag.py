"""Tests for the atmospheric drag force model.

Independent reference: the drag acceleration is computed directly from the
published equation using plain arithmetic (not the model under test).

    a_drag = -0.5 * rho * Cd * (A/m) * |v_rel| * v_rel
"""

from __future__ import annotations

import math

import pytest

from orbitops.core.dynamics import (
    ExponentialAtmosphere,
    SpacecraftProperties,
    drag_acceleration_itrs,
)

#: A representative LEO valid altitude range [km].
VALID_MIN_KM = 100.0
VALID_MAX_KM = 1000.0


def _make_atmosphere(rho_ref_kg_m3=1.0e-12, h_ref_km=200.0, scale_height_km=50.0):
    return ExponentialAtmosphere(
        rho_ref_kg_m3=rho_ref_kg_m3,
        h_ref_km=h_ref_km,
        scale_height_km=scale_height_km,
        valid_min_km=VALID_MIN_KM,
        valid_max_km=VALID_MAX_KM,
    )


def _make_properties(mass_kg=100.0, drag_area_m2=2.0, drag_coefficient=2.2):
    return SpacecraftProperties(
        mass_kg=mass_kg,
        drag_area_m2=drag_area_m2,
        drag_coefficient=drag_coefficient,
        srp_area_m2=1.0,
        radiation_pressure_coefficient=1.0,
    )


def _reference_drag_itrs(
    position_itrs_km,
    velocity_itrs_km_s,
    properties,
    atmosphere,
    omega=7.2921150e-5,
):
    """Independent reference drag acceleration in ITRS [km/s^2]."""
    x, y, z = position_itrs_km
    # Co-rotating atmospheric velocity: omega x r.
    v_atm_x = -omega * y
    v_atm_y = omega * x
    v_atm_z = 0.0
    vx_rel = velocity_itrs_km_s[0] - v_atm_x
    vy_rel = velocity_itrs_km_s[1] - v_atm_y
    vz_rel = velocity_itrs_km_s[2] - v_atm_z
    v_rel_sq = vx_rel * vx_rel + vy_rel * vy_rel + vz_rel * vz_rel
    if v_rel_sq <= 0.0:
        return (0.0, 0.0, 0.0)
    v_rel = math.sqrt(v_rel_sq)
    # Altitude from position magnitude (spherical approximation for reference).
    altitude_km = math.sqrt(x * x + y * y + z * z) - 6378.137
    rho = atmosphere.density_kg_m3(altitude_km)
    factor_m_s2 = (
        -0.5
        * rho
        * properties.drag_coefficient
        * (properties.drag_area_m2 / properties.mass_kg)
        * v_rel
    )
    factor_km_s2 = factor_m_s2 / 1000.0
    return (
        factor_km_s2 * vx_rel,
        factor_km_s2 * vy_rel,
        factor_km_s2 * vz_rel,
    )


def test_drag_zero_for_zero_area():
    """Zero effective drag area gives zero acceleration."""
    properties = _make_properties(drag_area_m2=0.0)
    atmosphere = _make_atmosphere()
    ax, ay, az = drag_acceleration_itrs(
        (7000.0, 0.0, 0.0), (0.0, 7.5, 0.0), properties, atmosphere, None
    )
    assert ax == pytest.approx(0.0, abs=1e-15)
    assert ay == pytest.approx(0.0, abs=1e-15)
    assert az == pytest.approx(0.0, abs=1e-15)


def test_drag_opposes_relative_velocity():
    """Drag acceleration is anti-parallel to the relative velocity."""
    properties = _make_properties()
    atmosphere = _make_atmosphere()
    # Spacecraft at rest in ITRS while the atmosphere rotates underneath it.
    # At (7000, 0, 0), atmosphere velocity is (0, omega*7000, 0) = (0, 0.51, 0).
    position = (7000.0, 0.0, 0.0)
    velocity = (0.0, 0.0, 0.0)
    ax, ay, az = drag_acceleration_itrs(position, velocity, properties, atmosphere, None)
    # Relative velocity is (0, -0.51, 0), so drag is (0, +something, 0).
    assert ax == pytest.approx(0.0, abs=1e-15)
    assert ay > 0.0  # drag opposes the negative relative velocity
    assert az == pytest.approx(0.0, abs=1e-15)


def test_drag_matches_independent_reference():
    """The model matches a hand-computed reference in ITRS."""
    properties = _make_properties()
    atmosphere = _make_atmosphere()
    position = (7000.0, 0.0, 0.0)
    velocity = (0.0, 0.0, 0.0)
    ax, ay, az = drag_acceleration_itrs(position, velocity, properties, atmosphere, None)
    ref_ax, ref_ay, ref_az = _reference_drag_itrs(position, velocity, properties, atmosphere)
    assert ax == pytest.approx(ref_ax, abs=1e-15)
    assert ay == pytest.approx(ref_ay, abs=1e-15)
    assert az == pytest.approx(ref_az, abs=1e-15)


def test_drag_scales_with_density():
    """Increasing configured density increases drag acceleration magnitude."""
    properties = _make_properties()
    pos = (7000.0, 0.0, 0.0)
    vel = (0.0, 0.0, 0.0)
    low = _make_atmosphere(rho_ref_kg_m3=1.0e-12)
    high = _make_atmosphere(rho_ref_kg_m3=2.0e-12)
    ax1, ay1, _ = drag_acceleration_itrs(pos, vel, properties, low, None)
    ax2, ay2, _ = drag_acceleration_itrs(pos, vel, properties, high, None)
    m1 = math.sqrt(ax1 * ax1 + ay1 * ay1)
    m2 = math.sqrt(ax2 * ax2 + ay2 * ay2)
    assert m2 == pytest.approx(2.0 * m1, rel=1e-9)


def test_drag_scales_with_area_over_mass():
    """Drag scales linearly with area-to-mass ratio."""
    pos = (7000.0, 0.0, 0.0)
    vel = (0.0, 0.0, 0.0)
    atmosphere = _make_atmosphere()
    light = _make_properties(mass_kg=100.0, drag_area_m2=2.0)
    heavy = _make_properties(mass_kg=200.0, drag_area_m2=2.0)
    ax1, ay1, _ = drag_acceleration_itrs(pos, vel, light, atmosphere, None)
    ax2, ay2, _ = drag_acceleration_itrs(pos, vel, heavy, atmosphere, None)
    m1 = math.sqrt(ax1 * ax1 + ay1 * ay1)
    m2 = math.sqrt(ax2 * ax2 + ay2 * ay2)
    assert m2 == pytest.approx(0.5 * m1, rel=1e-9)


def test_drag_scales_with_drag_coefficient():
    """Drag scales linearly with the drag coefficient."""
    pos = (7000.0, 0.0, 0.0)
    vel = (0.0, 0.0, 0.0)
    atmosphere = _make_atmosphere()
    low_cd = _make_properties(drag_coefficient=1.0)
    high_cd = _make_properties(drag_coefficient=2.0)
    ax1, ay1, _ = drag_acceleration_itrs(pos, vel, low_cd, atmosphere, None)
    ax2, ay2, _ = drag_acceleration_itrs(pos, vel, high_cd, atmosphere, None)
    m1 = math.sqrt(ax1 * ax1 + ay1 * ay1)
    m2 = math.sqrt(ax2 * ax2 + ay2 * ay2)
    assert m2 == pytest.approx(2.0 * m1, rel=1e-9)


def test_drag_rejects_out_of_range_altitude():
    """Out-of-range atmospheric queries are rejected, not extrapolated."""
    properties = _make_properties()
    atmosphere = _make_atmosphere()
    # 2000 km altitude is above the valid max of 1000 km.
    with pytest.raises(ValueError, match="outside the valid range"):
        drag_acceleration_itrs(
            (0.0, 0.0, 6378.137 + 2000.0), (0.0, 0.0, 0.0), properties, atmosphere, None
        )


def test_atmosphere_rejects_negative_scale_height():
    """Scale height must be positive."""
    with pytest.raises(ValueError, match="scale_height_km must be finite and positive"):
        ExponentialAtmosphere(
            rho_ref_kg_m3=1.0e-12,
            h_ref_km=200.0,
            scale_height_km=-10.0,
            valid_min_km=100.0,
            valid_max_km=1000.0,
        )
