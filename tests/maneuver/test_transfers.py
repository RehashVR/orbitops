"""Tests for the classical impulsive transfer planners.

Independent references are computed from first principles (vis-viva and the
plane-change identity ``dv = 2 v sin(delta_i/2)``), not from the functions
under test.

Covers:
- Hohmann transfer (raise and lower).
- Bi-elliptic transfer.
- Pure plane change.
- Combined plane change (Hohmann + plane change folded into the burn).
"""

from __future__ import annotations

import math

import pytest

from orbitops.core.constants import EARTH_MU_KM3_S2
from orbitops.maneuver.transfers import (
    bi_elliptic_transfer,
    combined_plane_change_transfer,
    hohmann_transfer,
    plane_change_transfer,
)

MU = EARTH_MU_KM3_S2


def _v_circ(r, mu=MU):
    return math.sqrt(mu / r)


def _v_transfer(r, a, mu=MU):
    """Vis-viva speed on the transfer ellipse at radius r."""
    return math.sqrt(mu * (2.0 / r - 1.0 / a))


class TestHohmann:
    """Two-impulse Hohmann transfer."""

    def test_raise_delta_v_matches_analytic(self):
        r1, r2 = 10000.0, 20000.0
        a = 0.5 * (r1 + r2)
        v_circ1 = _v_circ(r1)
        v_circ2 = _v_circ(r2)
        v_peri = _v_transfer(r1, a)
        v_apo = _v_transfer(r2, a)
        expected = (v_peri - v_circ1) + (v_circ2 - v_apo)

        solution = hohmann_transfer(radius_initial_km=r1, radius_final_km=r2)
        assert solution.total_delta_v_km_s == pytest.approx(expected, rel=1e-9)
        assert len(solution.impulses) == 2

    def test_lower_delta_v_matches_analytic(self):
        r1, r2 = 20000.0, 10000.0
        a = 0.5 * (r1 + r2)
        v_circ1 = _v_circ(r1)
        v_circ2 = _v_circ(r2)
        v_peri = _v_transfer(min(r1, r2), a)
        v_apo = _v_transfer(max(r1, r2), a)
        expected = (v_circ1 - v_apo) + (v_peri - v_circ2)

        solution = hohmann_transfer(radius_initial_km=r1, radius_final_km=r2)
        assert solution.total_delta_v_km_s == pytest.approx(expected, rel=1e-9)

    def test_impulse_magnitudes_match_analytic(self):
        r1, r2 = 7000.0, 14000.0
        a = 0.5 * (r1 + r2)
        dv1 = abs(_v_transfer(r1, a) - _v_circ(r1))
        dv2 = abs(_v_circ(r2) - _v_transfer(r2, a))

        solution = hohmann_transfer(radius_initial_km=r1, radius_final_km=r2)
        magnitudes = sorted(imp.magnitude_km_s for imp in solution.impulses)
        expected = sorted([dv1, dv2])
        for got, want in zip(magnitudes, expected, strict=False):
            assert got == pytest.approx(want, rel=1e-9)

    def test_transfer_time_matches_analytic(self):
        r1, r2 = 10000.0, 20000.0
        a = 0.5 * (r1 + r2)
        expected_time = math.pi * math.sqrt(a**3 / MU)
        solution = hohmann_transfer(radius_initial_km=r1, radius_final_km=r2)
        assert solution.transfer_time_seconds == pytest.approx(expected_time, rel=1e-9)

    def test_identical_orbits_rejected(self):
        with pytest.raises(ValueError):
            hohmann_transfer(radius_initial_km=10000.0, radius_final_km=10000.0)


class TestBiElliptic:
    """Three-impulse bi-elliptic transfer."""

    def test_delta_v_matches_analytic(self):
        r1, r2, rb = 10000.0, 20000.0, 60000.0
        a1 = 0.5 * (r1 + rb)
        a2 = 0.5 * (rb + r2)
        v_circ1 = _v_circ(r1)
        v_circ2 = _v_circ(r2)
        dv1 = abs(_v_transfer(r1, a1) - v_circ1)
        dv2 = abs(_v_transfer(rb, a2) - _v_transfer(rb, a1))
        dv3 = abs(v_circ2 - _v_transfer(r2, a2))
        expected = dv1 + dv2 + dv3

        solution = bi_elliptic_transfer(
            radius_initial_km=r1, radius_final_km=r2, radius_intermediate_km=rb
        )
        assert solution.total_delta_v_km_s == pytest.approx(expected, rel=1e-9)
        assert len(solution.impulses) == 3

    def test_intermediate_below_orbits_rejected(self):
        with pytest.raises(ValueError):
            bi_elliptic_transfer(
                radius_initial_km=10000.0,
                radius_final_km=20000.0,
                radius_intermediate_km=5000.0,
            )


class TestPlaneChange:
    """Pure plane change: dv = 2 v sin(delta/2)."""

    @pytest.mark.parametrize(
        "delta_deg",
        [5.0, 30.0, 90.0, 180.0],
    )
    def test_delta_v_matches_analytic(self, delta_deg):
        radius = 10000.0
        delta = math.radians(delta_deg)
        expected = 2.0 * _v_circ(radius) * math.sin(delta / 2.0)

        solution = plane_change_transfer(radius_initial_km=radius, inclination_change_rad=delta)
        assert solution.total_delta_v_km_s == pytest.approx(expected, rel=1e-9)
        assert len(solution.impulses) == 1

    def test_180_degree_is_twice_circular_speed(self):
        radius = 10000.0
        expected = 2.0 * _v_circ(radius)
        solution = plane_change_transfer(radius_initial_km=radius, inclination_change_rad=math.pi)
        assert solution.total_delta_v_km_s == pytest.approx(expected, rel=1e-9)

    def test_angle_out_of_range_rejected(self):
        with pytest.raises(ValueError):
            plane_change_transfer(radius_initial_km=10000.0, inclination_change_rad=math.pi * 1.5)
        with pytest.raises(ValueError):
            plane_change_transfer(radius_initial_km=10000.0, inclination_change_rad=0.0)


class TestCombinedPlaneChange:
    """Combined Hohmann plane change folded into the departure burn."""

    def test_delta_v_matches_analytic(self):
        r1, r2 = 10000.0, 20000.0
        delta_i = math.radians(30.0)
        a = 0.5 * (r1 + r2)
        v_circ1 = _v_circ(r1)
        v_circ2 = _v_circ(r2)
        v_peri = _v_transfer(r1, a)
        v_apo = _v_transfer(r2, a)

        dv1 = math.sqrt(v_circ1**2 + v_peri**2 - 2.0 * v_circ1 * v_peri * math.cos(delta_i))
        dv2 = abs(v_circ2 - v_apo)
        expected = dv1 + dv2

        solution = combined_plane_change_transfer(
            radius_initial_km=r1,
            radius_final_km=r2,
            inclination_change_rad=delta_i,
        )
        assert solution.total_delta_v_km_s == pytest.approx(expected, rel=1e-9)
        assert len(solution.impulses) == 2

    def test_combined_more_expensive_than_plain_hohmann(self):
        r1, r2 = 10000.0, 20000.0
        delta_i = math.radians(30.0)
        plain = hohmann_transfer(radius_initial_km=r1, radius_final_km=r2)
        combined = combined_plane_change_transfer(
            radius_initial_km=r1, radius_final_km=r2, inclination_change_rad=delta_i
        )
        assert combined.total_delta_v_km_s > plain.total_delta_v_km_s

    def test_zero_plane_change_degrades_to_hohmann(self):
        """With an infinitesimal plane change the combined cost approaches
        the plain Hohmann cost (checked at a very small angle)."""
        r1, r2 = 10000.0, 20000.0
        small = math.radians(1e-4)
        plain = hohmann_transfer(radius_initial_km=r1, radius_final_km=r2)
        combined = combined_plane_change_transfer(
            radius_initial_km=r1, radius_final_km=r2, inclination_change_rad=small
        )
        assert combined.total_delta_v_km_s == pytest.approx(plain.total_delta_v_km_s, rel=1e-3)
