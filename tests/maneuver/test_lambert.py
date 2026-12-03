"""Tests for the Lambert boundary-value solver.

Validation strategy:

- Analytic references from known geometry (circular orbit, known ellipse).
- Endpoint closure: the returned departure state is re-propagated with
  ``orbitops.core.propagation.propagate_two_body`` and compared to ``r2`` and
  the returned ``v2``.  This reuses the project's propagation engine, so it is
  a mutual-consistency/closure check, *not* an independent validation of the
  solver.
- Independent validation against conic geometry is in
  ``test_lambert_independent.py`` / ``lambert_reference.py``.

Tolerances are recorded explicitly and asserted against these references.
"""

from __future__ import annotations

import math

import pytest

from orbitops.core.constants import EARTH_MU_KM3_S2
from orbitops.core.propagation import propagate_two_body
from orbitops.maneuver.lambert import lambert

MU = EARTH_MU_KM3_S2

#: Independent-propagation position tolerance [km].
POS_TOL_KM = 1e-6

#: Independent-propagation velocity tolerance [km/s].
VEL_TOL_KM_S = 1e-6


def _magnitude(vec):
    return math.sqrt(sum(c * c for c in vec))


def _validate_by_propagation(r1, r2, tof, result, short=True):
    """Re-propagate departure state; assert it reaches r2 at ``tof``.

    Closure/consistency check: it uses the project's two-body propagator,
    which is the same engine the solver polishes against.
    """
    prop = propagate_two_body(r1, result["v1_km_s"], tof, MU)
    pos_err = _magnitude((prop.state.position[i] - r2[i]) for i in range(3))
    vel_err = _magnitude((prop.state.velocity[i] - result["v2_km_s"][i]) for i in range(3))
    return pos_err, vel_err


class TestLambertCircular:
    """Circular transfer cases with known analytic references."""

    def test_half_period_circular_transfer(self):
        """A half-period transfer between antipodal points on a circular
        orbit must reproduce the circular orbit itself: |v| = v_circ,
        a = r, e ≈ 0.

        Reference is computed analytically, not from the Lambert solver.
        """
        radius = 10000.0
        v_circ = math.sqrt(MU / radius)
        period = 2.0 * math.pi * math.sqrt(radius**3 / MU)
        tof = period / 2.0

        r1 = (radius, 0.0, 0.0)
        r2 = (-radius, 0.0, 0.0)
        result = lambert(r1, r2, tof)

        v1_mag = _magnitude(result["v1_km_s"])
        assert v1_mag == pytest.approx(v_circ, rel=1e-4)
        assert result["a_km"] == pytest.approx(radius, rel=1e-4)
        assert result["e"] == pytest.approx(0.0, abs=1e-3)

        pos_err, vel_err = _validate_by_propagation(r1, r2, tof, result)
        assert pos_err < POS_TOL_KM
        assert vel_err < VEL_TOL_KM_S

    def test_quarter_period_is_faster_than_circular_higher_speed(self):
        """A 90-degree transfer faster than a quarter circular period must
        have a departure speed greater than circular (higher-energy orbit).
        """
        radius = 10000.0
        v_circ = math.sqrt(MU / radius)
        quarter_period = math.pi * math.sqrt(radius**3 / MU) / 2.0
        tof = quarter_period / 2.0  # half of the circular quarter-period

        r1 = (radius, 0.0, 0.0)
        r2 = (0.0, radius, 0.0)
        result = lambert(r1, r2, tof)

        v1_mag = _magnitude(result["v1_km_s"])
        assert v1_mag > v_circ

        pos_err, vel_err = _validate_by_propagation(r1, r2, tof, result)
        assert pos_err < POS_TOL_KM
        assert vel_err < VEL_TOL_KM_S


class TestLambertElliptical:
    """Elliptical transfer validated by round-trip propagation."""

    def test_known_ellipse_half_orbit_recovered(self):
        """Given an ellipse a=12000, e=0.3, a half-orbit transfer between
        periapsis and apoapsis must recover exactly that orbit.
        """
        a_e, e_e = 12000.0, 0.3
        rp = a_e * (1 - e_e)
        ra = a_e * (1 + e_e)
        r1 = (rp, 0.0, 0.0)
        r2 = (-ra, 0.0, 0.0)
        # Time of flight for half an ellipse (periapsis->apoapsis):
        tof = math.pi * math.sqrt(a_e**3 / MU)

        result = lambert(r1, r2, tof)

        assert result["a_km"] == pytest.approx(a_e, rel=1e-4)
        assert result["e"] == pytest.approx(e_e, rel=1e-3)

        pos_err, vel_err = _validate_by_propagation(r1, r2, tof, result)
        assert pos_err < POS_TOL_KM
        assert vel_err < VEL_TOL_KM_S


class TestLambertHyperbolic:
    """Hyperbolic transfers (short TOF, high energy)."""

    def test_short_time_of_flight_hyperbolic_departure(self):
        """A very short transfer between two points at the same radius gives
        a hyperbolic departure (a < 0, e > 1) on the short-way arc.

        Note: at 60 degrees and 1500 s the short-way solution is elliptic
        (a > 0); 300 s lies in the hyperbolic regime for this geometry.
        """
        radius = 10000.0
        tof = 300.0
        r1 = (radius, 0.0, 0.0)
        r2 = (
            radius * math.cos(math.radians(60)),
            radius * math.sin(math.radians(60)),
            0.0,
        )
        result = lambert(r1, r2, tof)

        assert result["a_km"] < 0.0
        assert result["e"] > 1.0

        pos_err, vel_err = _validate_by_propagation(r1, r2, tof, result)
        assert pos_err < POS_TOL_KM
        assert vel_err < VEL_TOL_KM_S


class TestLambertShortVsLongWay:
    """Short-way and long-way geometry."""

    def test_short_way_and_long_way_differ(self):
        """For the same endpoints, short-way and long-way transfers have
        different departure velocities and both reach r2."""
        r1 = (7000.0, 0.0, 0.0)
        r2 = (0.0, 7000.0, 0.0)

        result_short = lambert(r1, r2, 2400.0, short=True)
        result_long = lambert(r1, r2, 30000.0, short=False)

        assert result_short["transfer_type"] == "short_way"
        assert result_long["transfer_type"] == "long_way"
        # The long-way request must be the 3*pi/2 arc, not a multi-revolution
        # short-direction orbit (the defect in the original shooting solver).
        assert result_short["swept_angle_rad"] == pytest.approx(math.pi / 2.0, abs=1e-6)
        assert result_long["swept_angle_rad"] == pytest.approx(-1.5 * math.pi, abs=1e-6)

        pos_s, vel_s = _validate_by_propagation(r1, r2, 2400.0, result_short)
        pos_l, vel_l = _validate_by_propagation(r1, r2, 30000.0, result_long)
        assert pos_s < POS_TOL_KM
        assert vel_s < VEL_TOL_KM_S
        assert pos_l < POS_TOL_KM
        assert vel_l < VEL_TOL_KM_S


class TestLambertTransferPlane:
    """Different transfer-plane orientations, including 3-D."""

    def test_inclined_transfer_plane(self):
        """A transfer in a plane inclined 30 degrees from the xy-plane."""
        r1 = (7000.0, 0.0, 0.0)
        theta = math.radians(30)
        r2 = (0.0, 7000.0 * math.cos(theta), 7000.0 * math.sin(theta))
        tof = 2400.0

        result = lambert(r1, r2, tof)

        pos_err, vel_err = _validate_by_propagation(r1, r2, tof, result)
        assert pos_err < POS_TOL_KM
        assert vel_err < VEL_TOL_KM_S

    def test_large_radius_change(self):
        """Transfer between very different radii (LEO to MEO scale)."""
        r1 = (7000.0, 0.0, 0.0)
        r2 = (
            40000.0 * math.cos(math.radians(45)),
            40000.0 * math.sin(math.radians(45)),
            0.0,
        )
        tof = 20000.0

        result = lambert(r1, r2, tof)

        pos_err, vel_err = _validate_by_propagation(r1, r2, tof, result)
        assert pos_err < POS_TOL_KM
        assert vel_err < VEL_TOL_KM_S


class TestLambertDurations:
    """Multiple flight durations over the same geometry."""

    @pytest.mark.parametrize("tof", [1800.0, 2400.0, 3600.0, 5000.0, 8000.0])
    def test_various_flight_durations(self, tof):
        """For a fixed 90-degrees geometry, a range of flight durations must
        all converge and reach the target."""
        r1 = (9000.0, 0.0, 0.0)
        r2 = (0.0, 9000.0, 0.0)

        result = lambert(r1, r2, tof)
        pos_err, vel_err = _validate_by_propagation(r1, r2, tof, result)
        assert pos_err < POS_TOL_KM
        assert vel_err < VEL_TOL_KM_S


class TestLambertErrors:
    """Singular / unsupported configurations must raise, not fabricate."""

    def test_collinear_endpoints_rejected(self):
        r1 = (10000.0, 0.0, 0.0)
        r2 = (5000.0, 0.0, 0.0)  # same direction
        with pytest.raises(ValueError):
            lambert(r1, r2, 3600.0)

    def test_zero_tof_rejected(self):
        with pytest.raises(ValueError):
            lambert((10000.0, 0.0, 0.0), (0.0, 10000.0, 0.0), 0.0)

    def test_negative_tof_rejected(self):
        with pytest.raises(ValueError):
            lambert((10000.0, 0.0, 0.0), (0.0, 10000.0, 0.0), -100.0)

    def test_zero_position_rejected(self):
        with pytest.raises(ValueError):
            lambert((0.0, 0.0, 0.0), (0.0, 10000.0, 0.0), 3600.0)

    def test_impossible_time_of_flight_rejected(self):
        """A TOF far too short to transfer between opposite radii must raise
        a RuntimeError, not return fabricated velocities."""
        with pytest.raises(RuntimeError):
            lambert((10000.0, 0.0, 0.0), (-9000.0, 0.0, 0.0), 1.0)


class TestLambertConsistency:
    """Time-of-flight, root-solving and Lagrange consistency checks."""

    def test_arrival_velocity_is_consistent_with_departure(self):
        """Round-trip: propagating the departure state forward by ``tof`` must
        reproduce the arrival velocity exactly (consistency of returned v2)."""
        r1 = (10000.0, 0.0, 0.0)
        r2 = (0.0, 10000.0, 0.0)
        tof = 3600.0

        result = lambert(r1, r2, tof)
        prop = propagate_two_body(r1, result["v1_km_s"], tof, MU)

        vel_err = _magnitude((prop.state.velocity[i] - result["v2_km_s"][i]) for i in range(3))
        assert vel_err < 1e-9

    def test_position_error_reported(self):
        r1 = (10000.0, 0.0, 0.0)
        r2 = (0.0, 10000.0, 0.0)
        result = lambert(r1, r2, 3600.0)
        # Reported miss distance must be tiny and match the independent check.
        assert result["position_error_km"] < 1e-6

    def test_semi_major_axis_and_eccentricity_consistent(self):
        """For an elliptical transfer, energy and angular momentum must yield
        a consistent e = sqrt(1 + 2*eps*h^2/mu^2)."""
        r1 = (10000.0, 0.0, 0.0)
        r2 = (0.0, 10000.0, 0.0)
        tof = 3600.0
        mu = MU

        result = lambert(r1, r2, tof)
        v1 = result["v1_km_s"]
        v1_mag = _magnitude(v1)
        r1_mag = _magnitude(r1)

        h = (
            r1[1] * v1[2] - r1[2] * v1[1],
            r1[2] * v1[0] - r1[0] * v1[2],
            r1[0] * v1[1] - r1[1] * v1[0],
        )
        h_sq = sum(c * c for c in h)

        eps = 0.5 * v1_mag * v1_mag - mu / r1_mag
        e_expected = math.sqrt(1.0 + 2.0 * eps * h_sq / (mu * mu))

        if eps < 0:
            a_expected = -mu / (2.0 * eps)
            assert result["a_km"] == pytest.approx(a_expected, rel=1e-6)

        assert result["e"] == pytest.approx(e_expected, rel=1e-6)
