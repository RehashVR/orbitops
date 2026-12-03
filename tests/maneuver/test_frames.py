"""Tests for the local orbital (RTN) frame transformations.

Validation strategy:
- Orthonormality is checked directly from the returned basis vectors
  (unit magnitudes and mutual zero dot products).
- Right-handedness is checked via the cross product ``R x T == N``.
- The Cartesian round-trip conversion is checked for exactness.
- Degenerate states (zero velocity, near-rectilinear angular momentum) are
  checked to raise rather than fabricate a frame.
"""

from __future__ import annotations

import math

import pytest

from orbitops.maneuver.frames import (
    build_rtn_frame,
    gcrs_to_rtn_delta_v,
    rtn_to_gcrs_delta_v,
)


def _dot(a, b):
    return sum(a[i] * b[i] for i in range(3))


def _mag(a):
    return math.sqrt(sum(c * c for c in a))


def _cross(a, b):
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


class TestRtnOrthonormal:
    """The RTN basis must be orthonormal."""

    @pytest.mark.parametrize(
        "position,velocity",
        [
            ((7000.0, 0.0, 0.0), (0.0, 7.546, 0.0)),
            ((5000.0, 1500.0, -2000.0), (1.0, 6.0, 2.0)),
            ((-8000.0, 3000.0, 6000.0), (-2.0, -5.0, 3.0)),
        ],
    )
    def test_unit_length_and_mutual_orthogonality(self, position, velocity):
        frame = build_rtn_frame(position, velocity)
        r, t, n = frame.radial, frame.transverse, frame.normal

        assert _mag(r) == pytest.approx(1.0, abs=1e-12)
        assert _mag(t) == pytest.approx(1.0, abs=1e-12)
        assert _mag(n) == pytest.approx(1.0, abs=1e-12)

        assert _dot(r, t) == pytest.approx(0.0, abs=1e-12)
        assert _dot(r, n) == pytest.approx(0.0, abs=1e-12)
        assert _dot(t, n) == pytest.approx(0.0, abs=1e-12)


class TestRtnRightHanded:
    """The RTN basis must be right-handed."""

    @pytest.mark.parametrize(
        "position,velocity",
        [
            ((7000.0, 0.0, 0.0), (0.0, 7.546, 0.0)),
            ((5000.0, 1500.0, -2000.0), (1.0, 6.0, 2.0)),
        ],
    )
    def test_radial_cross_transverse_equals_normal(self, position, velocity):
        frame = build_rtn_frame(position, velocity)
        rxt = _cross(frame.radial, frame.transverse)
        for i in range(3):
            assert rxt[i] == pytest.approx(frame.normal[i], abs=1e-12)

    def test_normal_follows_angular_momentum(self):
        """N must point along r x v (angular momentum direction)."""
        position = (7000.0, 0.0, 0.0)
        velocity = (0.0, 7.546, 0.0)
        frame = build_rtn_frame(position, velocity)
        h_dir = _cross(position, velocity)
        h_mag = _mag(h_dir)
        h_hat = tuple(c / h_mag for c in h_dir)
        for i in range(3):
            assert frame.normal[i] == pytest.approx(h_hat[i], abs=1e-12)

    def test_radial_follows_position(self):
        position = (3000.0, 4000.0, 0.0)
        velocity = (-4.0, 3.0, 0.0)
        frame = build_rtn_frame(position, velocity)
        r_mag = _mag(position)
        r_hat = tuple(c / r_mag for c in position)
        for i in range(3):
            assert frame.radial[i] == pytest.approx(r_hat[i], abs=1e-12)


class TestRtnConversion:
    """RTN <-> GCRS conversion round trip."""

    @pytest.mark.parametrize(
        "position,velocity,dv_rtn",
        [
            ((7000.0, 0.0, 0.0), (0.0, 7.546, 0.0), (0.1, -0.2, 0.05)),
            ((5000.0, 1500.0, -2000.0), (1.0, 6.0, 2.0), (0.3, 0.0, -0.1)),
        ],
    )
    def test_round_trip_preserves_vector(self, position, velocity, dv_rtn):
        frame = build_rtn_frame(position, velocity)
        gcrs = rtn_to_gcrs_delta_v(frame, dv_rtn)
        back = gcrs_to_rtn_delta_v(frame, gcrs)
        for i in range(3):
            assert back[i] == pytest.approx(dv_rtn[i], abs=1e-9)

    def test_radial_component_maps_along_position(self):
        """A purely radial RTN delta-v maps onto the radial direction."""
        position = (7000.0, 0.0, 0.0)
        velocity = (0.0, 7.546, 0.0)
        frame = build_rtn_frame(position, velocity)
        gcrs = rtn_to_gcrs_delta_v(frame, (0.5, 0.0, 0.0))
        r_mag = _mag(position)
        r_hat = tuple(c / r_mag for c in position)
        for i in range(3):
            assert gcrs[i] == pytest.approx(0.5 * r_hat[i], abs=1e-9)

    def test_transverse_component_perpendicular_to_position(self):
        position = (7000.0, 0.0, 0.0)
        velocity = (0.0, 7.546, 0.0)
        frame = build_rtn_frame(position, velocity)
        gcrs = rtn_to_gcrs_delta_v(frame, (0.0, 0.4, 0.0))
        assert _dot(gcrs, position) == pytest.approx(0.0, abs=1e-9)


class TestRtnDegenerate:
    """Degenerate states must raise, not fabricate a frame."""

    def test_zero_position_rejected(self):
        with pytest.raises(ValueError):
            build_rtn_frame((0.0, 0.0, 0.0), (1.0, 0.0, 0.0))

    def test_zero_velocity_rejected(self):
        with pytest.raises(ValueError):
            build_rtn_frame((7000.0, 0.0, 0.0), (0.0, 0.0, 0.0))

    def test_rectilinear_orbit_rejected(self):
        """Zero angular momentum (velocity parallel to position) is rejected."""
        with pytest.raises(ValueError):
            build_rtn_frame((7000.0, 0.0, 0.0), (5.0, 0.0, 0.0))
