"""Tests for the shared conical shadow-illumination geometry.

Independent reference: the cone radii and illumination fraction are computed
directly from the published conical equations using plain arithmetic.
"""

from __future__ import annotations

import pytest

from orbitops.core.dynamics.shadow_geometry import (
    EARTH_SPHERE_RADIUS_KM,
    PENUMBRA,
    SOLAR_RADIUS_KM,
    SUNLIT,
    UMBRA,
    cone_radii,
    illumination_fraction,
    shadow_regime,
    umbra_apex_km,
)

RE = EARTH_SPHERE_RADIUS_KM
RS = SOLAR_RADIUS_KM
D = 1.496e8  # approximate Earth-Sun distance [km]


def _reference_cone_radii(depth, earth_sun=D):
    re = RE
    rs = RS
    umbra = re - depth * (rs - re) / earth_sun
    penumbra = re + depth * (rs + re) / earth_sun
    return max(0.0, umbra), penumbra


def test_cone_radii_at_earth_surface():
    """At zero depth both cones equal the Earth radius."""
    ru, rp = cone_radii(0.0, D)
    assert ru == pytest.approx(RE, abs=1e-6)
    assert rp == pytest.approx(RE, abs=1e-6)


def test_cone_radii_match_reference():
    """Cone radii match the independent conical equations at depth."""
    depth = 7000.0
    ru, rp = cone_radii(depth, D)
    ref_ru, ref_rp = _reference_cone_radii(depth, D)
    assert ru == pytest.approx(ref_ru, abs=1e-6)
    assert rp == pytest.approx(ref_rp, abs=1e-6)
    # The umbra has narrowed relative to the Earth radius at depth.
    assert ru < RE


def test_cone_radii_umbra_clamped_at_zero_beyond_apex():
    """Beyond the umbra apex the umbra radius is clamped at zero."""
    apex = umbra_apex_km(D)
    ru, _rp = cone_radii(apex * 2.0, D)
    assert ru == pytest.approx(0.0, abs=1e-6)


def test_umbra_apex_magnitude():
    """The umbra apex is about 1.4 million km (>30x GEO)."""
    apex = umbra_apex_km(D)
    assert 1.3e6 < apex < 1.5e6
    assert apex > 30.0 * 42164.0  # >30x geostationary radius


def test_shadow_regime_sunlit_outside_penumbra():
    """Far from the shadow axis is sunlight."""
    assert shadow_regime(2.0 * RE, 0.0, D) == SUNLIT


def test_shadow_regime_umbra_inside_umbra_radius():
    """Behind Earth, within the umbra radius is umbra."""
    depth = 7000.0
    ru, _rp = cone_radii(depth, D)
    assert shadow_regime(0.0, depth, D) == UMBRA
    assert shadow_regime(ru * 0.5, depth, D) == UMBRA


def test_shadow_regime_penumbra_between_cones():
    """Between the umbra and penumbra radii is penumbra."""
    ru, rp = cone_radii(7000.0, D)
    mid = 0.5 * (ru + rp)
    assert shadow_regime(mid, 7000.0, D) == PENUMBRA


def test_illumination_full_sunlight_is_one():
    """Outside the penumbra the illumination fraction is 1.0."""
    assert illumination_fraction(2.0 * RE, 0.0, D) == pytest.approx(1.0)


def test_illumination_full_umbra_is_zero():
    """Behind Earth, inside the umbra the illumination fraction is 0.0."""
    depth = 7000.0
    assert illumination_fraction(0.0, depth, D) == pytest.approx(0.0)


def test_illumination_penumbra_linear_interpolation():
    """In the penumbra the fraction is the linear conical estimate."""
    depth = 7000.0
    ru, rp = cone_radii(depth, D)
    mid = 0.5 * (ru + rp)
    eta = illumination_fraction(mid, depth, D)
    assert eta == pytest.approx(0.5, abs=1e-12)
    # Moving toward the penumbra edge raises the fraction toward 1.
    near_penumbra_edge = rp - 1.0
    assert illumination_fraction(near_penumbra_edge, depth, D) > eta
    # Moving toward the umbra lowers the fraction toward 0.
    near_umbra_edge = ru + 1.0
    assert illumination_fraction(near_umbra_edge, depth, D) < eta


def test_illumination_fraction_clamped_to_unit_interval():
    """The illumination fraction always lies in [0, 1]."""
    for depth in (0.0, 7000.0, 100000.0):
        for perp in (0.0, RE, 2.0 * RE):
            eta = illumination_fraction(perp, depth, D)
            assert 0.0 <= eta <= 1.0
