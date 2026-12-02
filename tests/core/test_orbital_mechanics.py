"""Tests for COE <-> Cartesian state vector conversion.

Covered categories:
1. Circular inclined orbit.
2. Eccentric inclined orbit.
3. Different inclination angles.
4. Different orbital orientations.
5. Forward and inverse conversion consistency.
6. Conservation of specific orbital energy.
7. Conservation of specific angular momentum.
8. Invalid eccentricity and semi-major-axis inputs.
9. Degenerate orbital configurations (circular / equatorial singularities).
10. Numerical edge cases.
Plus deterministic randomized tests for broad coverage.

Validation approach:
- Round-trip consistency is checked but never used as the sole validation.
- Independent invariant checks (specific orbital energy, specific angular
  momentum, semi-major axis from energy, eccentricity from eccentricity
  vector) verify the conversion against first principles.
"""

import math

import numpy as np
import pytest

from orbitops.core import (
    EARTH_MU_KM3_S2,
    OrbitalElements,
    StateVector,
    coe_to_state_vector,
    specific_angular_momentum,
    specific_orbital_energy,
    state_vector_to_coe,
)
from orbitops.core.state_vectors import dot_product, state_vector_magnitude

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _elements_equal(actual: OrbitalElements, expected: OrbitalElements, tol: float = 1e-8) -> None:
    """Compare two element sets, treating None consistently.

    Uses a combined relative + absolute tolerance so comparisons against
    exactly zero are well behaved (rel_tol alone collapses to zero
    tolerance when the expected value is 0).
    """
    assert math.isclose(actual.a, expected.a, rel_tol=tol, abs_tol=tol), (
        f"a: {actual.a} vs {expected.a}"
    )
    assert math.isclose(actual.e, expected.e, rel_tol=tol, abs_tol=tol), (
        f"e: {actual.e} vs {expected.e}"
    )
    assert math.isclose(actual.i, expected.i, rel_tol=tol, abs_tol=tol), (
        f"i: {actual.i} vs {expected.i}"
    )
    if expected.raan is None:
        assert actual.raan is None, f"raan should be None, got {actual.raan}"
    else:
        assert actual.raan is not None
        assert math.isclose(actual.raan, expected.raan, rel_tol=tol, abs_tol=tol), (
            f"raan: {actual.raan} vs {expected.raan}"
        )
    if expected.argp is None:
        assert actual.argp is None, f"argp should be None, got {actual.argp}"
    else:
        assert actual.argp is not None
        assert math.isclose(actual.argp, expected.argp, rel_tol=tol, abs_tol=tol), (
            f"argp: {actual.argp} vs {expected.argp}"
        )
    if expected.nu is None:
        assert actual.nu is None, f"nu should be None, got {actual.nu}"
    else:
        assert actual.nu is not None
        assert math.isclose(actual.nu, expected.nu, rel_tol=tol, abs_tol=tol), (
            f"nu: {actual.nu} vs {expected.nu}"
        )


def _energy_from_elements(a_km: float) -> float:
    """Specific orbital energy from semi-major axis: epsilon = -mu/(2a)."""
    return -EARTH_MU_KM3_S2 / (2.0 * a_km)


def _eccentricity_from_energy_and_h(state: StateVector, mu: float = EARTH_MU_KM3_S2) -> float:
    """Independent eccentricity from energy and angular momentum: e = sqrt(1 + 2 eps h^2 / mu^2)."""
    r_vec = state.position
    v_vec = state.velocity
    r = math.sqrt(sum(c * c for c in r_vec))
    v2 = sum(c * c for c in v_vec)
    h_vec = (
        r_vec[1] * v_vec[2] - r_vec[2] * v_vec[1],
        r_vec[2] * v_vec[0] - r_vec[0] * v_vec[2],
        r_vec[0] * v_vec[1] - r_vec[1] * v_vec[0],
    )
    h2 = sum(c * c for c in h_vec)
    eps = 0.5 * v2 - mu / r
    return math.sqrt(max(0.0, 1.0 + 2.0 * eps * h2 / (mu * mu)))


# ---------------------------------------------------------------------------
# 1. Circular inclined orbit
# ---------------------------------------------------------------------------


def test_circular_inclined_orbit_forward_inverse() -> None:
    sv = coe_to_state_vector(
        7000.0,
        0.0,
        math.radians(28.5),
        math.radians(40.0),
        math.radians(30.0),
        math.radians(45.0),
    )
    result = state_vector_to_coe(sv)

    # For a circular orbit argp/nu are undefined (None); verify invariants
    # and the defined elements instead.
    assert math.isclose(result.a, 7000.0, rel_tol=1e-7)
    assert math.isclose(result.e, 0.0, abs_tol=1e-9)
    assert math.isclose(result.i, math.radians(28.5), rel_tol=1e-7)
    assert result.argp is None
    assert result.nu is None


# ---------------------------------------------------------------------------
# 2. Eccentric inclined orbit
# ---------------------------------------------------------------------------


def test_eccentric_inclined_orbit_round_trip() -> None:
    expected = OrbitalElements(
        a=8000.0,
        e=0.3,
        i=math.radians(45.0),
        raan=math.radians(120.0),
        argp=math.radians(60.0),
        nu=math.radians(100.0),
    )
    sv = coe_to_state_vector(
        expected.a,
        expected.e,
        expected.i,
        expected.raan,
        expected.argp,
        expected.nu,
    )
    result = state_vector_to_coe(sv)
    _elements_equal(result, expected, tol=1e-7)


# ---------------------------------------------------------------------------
# 3. Different inclination angles
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("deg_inc", [0.0, 1.0, 28.5, 63.4, 90.0, 120.0, 179.0])
def test_various_inclinations(deg_inc: float) -> None:
    expected = OrbitalElements(
        a=7500.0,
        e=0.1,
        i=math.radians(deg_inc),
        raan=math.radians(50.0),
        argp=math.radians(70.0),
        nu=math.radians(110.0),
    )
    sv = coe_to_state_vector(
        expected.a,
        expected.e,
        expected.i,
        expected.raan,
        expected.argp,
        expected.nu,
    )
    result = state_vector_to_coe(sv)
    assert math.isclose(result.i, expected.i, rel_tol=1e-7), f"inclination {deg_inc} deg"
    assert math.isclose(result.a, expected.a, rel_tol=1e-7)
    assert math.isclose(result.e, expected.e, rel_tol=1e-7)


# ---------------------------------------------------------------------------
# 4. Different orbital orientations
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raan_deg,argp_deg,nu_deg",
    [
        (0.0, 0.0, 0.0),
        (90.0, 0.0, 0.0),
        (0.0, 90.0, 0.0),
        (0.0, 0.0, 90.0),
        (180.0, 180.0, 180.0),
        (350.0, 10.0, 200.0),
    ],
)
def test_various_orientations(raan_deg: float, argp_deg: float, nu_deg: float) -> None:
    expected = OrbitalElements(
        a=9000.0,
        e=0.25,
        i=math.radians(51.6),
        raan=math.radians(raan_deg),
        argp=math.radians(argp_deg),
        nu=math.radians(nu_deg),
    )
    sv = coe_to_state_vector(
        expected.a,
        expected.e,
        expected.i,
        expected.raan,
        expected.argp,
        expected.nu,
    )
    result = state_vector_to_coe(sv)
    _elements_equal(result, expected, tol=1e-7)


# ---------------------------------------------------------------------------
# 5. Forward and inverse consistency (independent invariant checks)
# ---------------------------------------------------------------------------


def test_round_trip_recovers_semi_major_axis() -> None:
    expected = OrbitalElements(
        a=12000.0,
        e=0.4,
        i=math.radians(33.0),
        raan=math.radians(200.0),
        argp=math.radians(150.0),
        nu=math.radians(220.0),
    )
    sv = coe_to_state_vector(
        expected.a,
        expected.e,
        expected.i,
        expected.raan,
        expected.argp,
        expected.nu,
    )
    result = state_vector_to_coe(sv)
    assert math.isclose(result.a, expected.a, rel_tol=1e-8)


def test_round_trip_recovers_eccentricity() -> None:
    expected = OrbitalElements(
        a=12000.0,
        e=0.4,
        i=math.radians(33.0),
        raan=math.radians(200.0),
        argp=math.radians(150.0),
        nu=math.radians(220.0),
    )
    sv = coe_to_state_vector(
        expected.a,
        expected.e,
        expected.i,
        expected.raan,
        expected.argp,
        expected.nu,
    )
    result = state_vector_to_coe(sv)
    assert math.isclose(result.e, expected.e, rel_tol=1e-8)


def test_inverse_matches_independent_eccentricity() -> None:
    # Eccentricity from the state vector via energy & h must match e_vec result
    expected = OrbitalElements(
        a=10000.0,
        e=0.3,
        i=math.radians(40.0),
        raan=math.radians(80.0),
        argp=math.radians(100.0),
        nu=math.radians(130.0),
    )
    sv = coe_to_state_vector(
        expected.a,
        expected.e,
        expected.i,
        expected.raan,
        expected.argp,
        expected.nu,
    )
    result = state_vector_to_coe(sv)
    e_independent = _eccentricity_from_energy_and_h(sv)
    assert math.isclose(result.e, e_independent, rel_tol=1e-7)


# ---------------------------------------------------------------------------
# 6. Conservation of specific orbital energy
# ---------------------------------------------------------------------------


def test_energy_matches_elements_energy() -> None:
    a_km = 8500.0
    expected = OrbitalElements(
        a=a_km,
        e=0.2,
        i=math.radians(45.0),
        raan=math.radians(60.0),
        argp=math.radians(80.0),
        nu=math.radians(120.0),
    )
    sv = coe_to_state_vector(
        expected.a,
        expected.e,
        expected.i,
        expected.raan,
        expected.argp,
        expected.nu,
    )
    eps_computed = specific_orbital_energy(sv.position, sv.velocity)
    eps_expected = _energy_from_elements(a_km)
    assert math.isclose(eps_computed, eps_expected, rel_tol=1e-9)


def test_energy_negative_for_bound_orbit() -> None:
    expected = OrbitalElements(
        a=7000.0,
        e=0.1,
        i=math.radians(28.5),
        raan=math.radians(40.0),
        argp=math.radians(30.0),
        nu=math.radians(45.0),
    )
    sv = coe_to_state_vector(
        expected.a,
        expected.e,
        expected.i,
        expected.raan,
        expected.argp,
        expected.nu,
    )
    eps = specific_orbital_energy(sv.position, sv.velocity)
    assert eps < 0.0


# ---------------------------------------------------------------------------
# 7. Conservation of specific angular momentum
# ---------------------------------------------------------------------------


def test_angular_momentum_magnitude_consistent() -> None:
    expected = OrbitalElements(
        a=9000.0,
        e=0.2,
        i=math.radians(51.6),
        raan=math.radians(100.0),
        argp=math.radians(130.0),
        nu=math.radians(170.0),
    )
    sv = coe_to_state_vector(
        expected.a,
        expected.e,
        expected.i,
        expected.raan,
        expected.argp,
        expected.nu,
    )
    h_vec = specific_angular_momentum(sv.position, sv.velocity)
    h_mag = math.sqrt(sum(c * c for c in h_vec))
    # h = sqrt(mu * a * (1 - e^2))
    h_expected = math.sqrt(EARTH_MU_KM3_S2 * expected.a * (1.0 - expected.e**2))
    assert math.isclose(h_mag, h_expected, rel_tol=1e-9)


def test_angular_momentum_perpendicular_to_state() -> None:
    expected = OrbitalElements(
        a=8000.0,
        e=0.1,
        i=math.radians(30.0),
        raan=math.radians(20.0),
        argp=math.radians(40.0),
        nu=math.radians(60.0),
    )
    sv = coe_to_state_vector(
        expected.a,
        expected.e,
        expected.i,
        expected.raan,
        expected.argp,
        expected.nu,
    )
    h_vec = specific_angular_momentum(sv.position, sv.velocity)
    # h . r = 0 and h . v = 0 (within machine precision, relative to magnitudes)
    h_mag = math.sqrt(sum(c * c for c in h_vec))
    r_mag = state_vector_magnitude(sv.position)
    v_mag = state_vector_magnitude(sv.velocity)
    assert abs(h_vec[0] * sv.x + h_vec[1] * sv.y + h_vec[2] * sv.z) < 1e-6 * h_mag * r_mag
    assert abs(h_vec[0] * sv.vx + h_vec[1] * sv.vy + h_vec[2] * sv.vz) < 1e-6 * h_mag * v_mag


# ---------------------------------------------------------------------------
# 8. Invalid eccentricity and semi-major-axis inputs
# ---------------------------------------------------------------------------


def test_invalid_eccentricity_rejected_forward() -> None:
    with pytest.raises(ValueError, match="0 <= e < 1"):
        coe_to_state_vector(7000.0, 1.2, math.radians(28.5), 0.0, 0.0, 0.0)


def test_negative_eccentricity_rejected_forward() -> None:
    with pytest.raises(ValueError, match="0 <= e < 1"):
        coe_to_state_vector(7000.0, -0.1, math.radians(28.5), 0.0, 0.0, 0.0)


def test_non_positive_semi_major_axis_rejected_forward() -> None:
    with pytest.raises(ValueError, match="positive"):
        coe_to_state_vector(0.0, 0.1, math.radians(28.5), 0.0, 0.0, 0.0)


def test_inclination_out_of_range_rejected_forward() -> None:
    with pytest.raises(ValueError, match="0 <= i <= pi"):
        coe_to_state_vector(7000.0, 0.1, math.radians(200.0), 0.0, 0.0, 0.0)


def test_unbound_trajectory_rejected_inverse() -> None:
    # Positive specific energy (hyperbolic): r=7000 km, v=12 km/s
    sv = StateVector(7000.0, 0.0, 0.0, 0.0, 12.0, 0.0)
    with pytest.raises(ValueError, match="not bound"):
        state_vector_to_coe(sv)


def test_zero_position_rejected() -> None:
    sv = StateVector(0.0, 0.0, 0.0, 1.0, 0.0, 0.0)
    with pytest.raises(ValueError, match="positive"):
        state_vector_to_coe(sv)


# ---------------------------------------------------------------------------
# 9. Degenerate orbital configurations (singularities)
# ---------------------------------------------------------------------------


def test_equatorial_orbit_raan_none() -> None:
    # Equatorial inclined orbit: i = 0 -> ascending node undefined
    sv = coe_to_state_vector(
        7000.0,
        0.1,
        0.0,
        math.radians(40.0),
        math.radians(30.0),
        math.radians(45.0),
    )
    result = state_vector_to_coe(sv)
    assert result.raan is None, f"Equatorial raan should be None, got {result.raan}"
    assert math.isclose(result.i, 0.0, abs_tol=1e-12)
    assert math.isclose(result.e, 0.1, rel_tol=1e-8)


def test_polar_equatorial_edge_i_pi() -> None:
    # i = pi is also equatorial (retrograde equatorial), raan undefined
    sv = coe_to_state_vector(
        7000.0,
        0.1,
        math.pi,
        math.radians(40.0),
        math.radians(30.0),
        math.radians(45.0),
    )
    result = state_vector_to_coe(sv)
    assert result.raan is None
    assert math.isclose(result.i, math.pi, abs_tol=1e-12)


def test_circular_orbit_argp_nu_none() -> None:
    # Circular orbit: argp and nu undefined
    sv = coe_to_state_vector(
        7000.0,
        0.0,
        math.radians(28.5),
        math.radians(40.0),
        math.radians(30.0),
        math.radians(45.0),
    )
    result = state_vector_to_coe(sv)
    assert result.argp is None, f"Circular argp should be None, got {result.argp}"
    assert result.nu is None, f"Circular nu should be None, got {result.nu}"
    assert math.isclose(result.e, 0.0, abs_tol=1e-12)


def test_circular_equatorial_all_angles_none() -> None:
    sv = coe_to_state_vector(
        7000.0,
        0.0,
        0.0,
        math.radians(40.0),
        math.radians(30.0),
        math.radians(45.0),
    )
    result = state_vector_to_coe(sv)
    assert result.raan is None
    assert result.argp is None
    assert result.nu is None
    assert math.isclose(result.a, 7000.0, rel_tol=1e-8)


# ---------------------------------------------------------------------------
# 10. Numerical edge cases
# ---------------------------------------------------------------------------


def test_near_zero_semi_major_axis() -> None:
    sv = coe_to_state_vector(
        100.0,
        0.0,
        math.radians(28.5),
        math.radians(40.0),
        math.radians(30.0),
        math.radians(45.0),
    )
    result = state_vector_to_coe(sv)
    assert math.isclose(result.a, 100.0, rel_tol=1e-6)


def test_near_parabolic_eccentricity() -> None:
    sv = coe_to_state_vector(
        7000.0,
        0.9999,
        math.radians(28.5),
        math.radians(40.0),
        math.radians(30.0),
        math.radians(45.0),
    )
    result = state_vector_to_coe(sv)
    assert math.isclose(result.e, 0.9999, rel_tol=1e-6)


def test_extreme_inclination_near_polar() -> None:
    sv = coe_to_state_vector(
        7000.0,
        0.1,
        math.radians(89.999),
        math.radians(40.0),
        math.radians(30.0),
        math.radians(45.0),
    )
    result = state_vector_to_coe(sv)
    assert math.isclose(result.i, math.radians(89.999), rel_tol=1e-7)


def test_extreme_inclination_near_equatorial() -> None:
    sv = coe_to_state_vector(
        7000.0,
        0.1,
        math.radians(0.001),
        math.radians(40.0),
        math.radians(30.0),
        math.radians(45.0),
    )
    result = state_vector_to_coe(sv)
    assert math.isclose(result.i, math.radians(0.001), rel_tol=1e-7)


# ---------------------------------------------------------------------------
# Deterministic randomized tests
# ---------------------------------------------------------------------------


def test_deterministic_random_round_trips() -> None:
    rng = np.random.default_rng(20261202)
    for _ in range(50):
        a = float(rng.uniform(6578.0, 42000.0))  # LEO to GEO-ish
        e = float(rng.uniform(0.0, 0.7))
        i = float(rng.uniform(0.0, math.pi))
        raan = float(rng.uniform(0.0, 2.0 * math.pi))
        argp = float(rng.uniform(0.0, 2.0 * math.pi))
        nu = float(rng.uniform(0.0, 2.0 * math.pi))

        sv = coe_to_state_vector(a, e, i, raan, argp, nu)
        result = state_vector_to_coe(sv)

        # Independent invariants (never round-trip alone)
        assert math.isclose(result.a, a, rel_tol=1e-6), f"a mismatch: {result.a} vs {a}"
        assert math.isclose(result.e, e, rel_tol=1e-6), f"e mismatch: {result.e} vs {e}"
        assert math.isclose(result.i, i, rel_tol=1e-6), f"i mismatch: {result.i} vs {i}"
        eps = specific_orbital_energy(sv.position, sv.velocity)
        assert math.isclose(eps, -EARTH_MU_KM3_S2 / (2.0 * a), rel_tol=1e-7), "energy mismatch"
        h_vec = specific_angular_momentum(sv.position, sv.velocity)
        h_mag = math.sqrt(sum(c * c for c in h_vec))
        h_expected = math.sqrt(EARTH_MU_KM3_S2 * a * (1.0 - e**2))
        assert math.isclose(h_mag, h_expected, rel_tol=1e-7), "angular momentum mismatch"


def test_deterministic_random_inclination_edge_cases() -> None:
    rng = np.random.default_rng(20261203)
    for _ in range(20):
        # Near-equatorial and near-polar to stress singularity boundaries.
        # Inclinations below ~1e-8 rad round to 0 in double precision, so use
        # values safely above that threshold.
        i = float(rng.choice([0.0, 1e-6, math.pi - 1e-6, math.pi]))
        e = float(rng.uniform(0.0, 0.5))
        sv = coe_to_state_vector(
            7000.0,
            e,
            i,
            math.radians(40.0),
            math.radians(30.0),
            math.radians(45.0),
        )
        result = state_vector_to_coe(sv)
        assert math.isclose(result.a, 7000.0, rel_tol=1e-6)
        assert math.isclose(result.e, e, rel_tol=1e-6)
        # Inclination near 0 is subject to acos roundoff; use a combined
        # absolute + relative tolerance.
        assert math.isclose(result.i, i, rel_tol=1e-6, abs_tol=1e-8)


# ---------------------------------------------------------------------------
# Issue 1: Numerical stability near the inclination singularities
# ---------------------------------------------------------------------------


def test_very_small_positive_inclination() -> None:
    # Inclination of 1e-6 rad is safely above the ~1e-8 rad roundoff floor.
    i = 1e-6
    sv = coe_to_state_vector(
        7000.0, 0.1, i, math.radians(40.0), math.radians(30.0), math.radians(45.0)
    )
    result = state_vector_to_coe(sv)
    assert math.isclose(result.i, i, rel_tol=1e-4, abs_tol=1e-9)
    assert result.raan is not None  # non-equatorial -> node defined


def test_inclination_just_below_180_degrees() -> None:
    # Retrograde near-equatorial: i = pi - 1e-6 rad.
    i = math.pi - 1e-6
    sv = coe_to_state_vector(
        7000.0, 0.1, i, math.radians(40.0), math.radians(30.0), math.radians(45.0)
    )
    result = state_vector_to_coe(sv)
    assert math.isclose(result.i, i, rel_tol=1e-4, abs_tol=1e-9)
    assert result.raan is not None  # non-equatorial -> node defined


def test_exactly_equatorial_prograde() -> None:
    # i = 0 exactly: ascending node undefined (raan = None).
    sv = coe_to_state_vector(
        7000.0, 0.1, 0.0, math.radians(40.0), math.radians(30.0), math.radians(45.0)
    )
    result = state_vector_to_coe(sv)
    assert result.raan is None
    assert math.isclose(result.i, 0.0, abs_tol=1e-12)
    assert math.isclose(result.e, 0.1, rel_tol=1e-8)


def test_exactly_equatorial_retrograde() -> None:
    # i = pi exactly: ascending node undefined (raan = None).
    sv = coe_to_state_vector(
        7000.0, 0.1, math.pi, math.radians(40.0), math.radians(30.0), math.radians(45.0)
    )
    result = state_vector_to_coe(sv)
    assert result.raan is None
    assert math.isclose(result.i, math.pi, abs_tol=1e-12)
    assert math.isclose(result.e, 0.1, rel_tol=1e-8)


def test_near_equatorial_inclined_orbit() -> None:
    # Small but nonzero inclination: node vector small but nonzero.
    for i_deg in (1e-4, 1e-2, 0.5):
        sv = coe_to_state_vector(
            7000.0,
            0.1,
            math.radians(i_deg),
            math.radians(40.0),
            math.radians(30.0),
            math.radians(45.0),
        )
        result = state_vector_to_coe(sv)
        assert math.isclose(result.i, math.radians(i_deg), rel_tol=1e-6, abs_tol=1e-10)
        assert result.raan is not None


# ---------------------------------------------------------------------------
# Issue 2: Auxiliary angular quantities preserved across singularities
# ---------------------------------------------------------------------------


def test_circular_inclined_preserves_argument_of_latitude() -> None:
    # Circular inclined: argp and nu undefined; argument of latitude preserved.
    sv = coe_to_state_vector(
        7000.0,
        0.0,
        math.radians(28.5),
        math.radians(40.0),
        math.radians(30.0),
        math.radians(45.0),
    )
    result = state_vector_to_coe(sv)
    assert result.argp is None
    assert result.nu is None
    assert result.raan is not None
    assert result.arg_lat is not None
    # u = omega + nu = 30 + 45 = 75 deg
    assert math.isclose(result.arg_lat, math.radians(75.0), rel_tol=1e-7)
    # Reconstruct: argp=0, nu=arg_lat reproduces the same state.
    recon = coe_to_state_vector(
        7000.0,
        0.0,
        math.radians(28.5),
        math.radians(40.0),
        0.0,
        result.arg_lat,
    )
    recon_back = state_vector_to_coe(recon)
    assert math.isclose(recon_back.arg_lat, result.arg_lat, rel_tol=1e-7)


def test_eccentric_equatorial_preserves_longitude_of_periapsis() -> None:
    # Eccentric equatorial prograde: raan and argp undefined;
    # longitude of periapsis preserved.
    sv = coe_to_state_vector(
        7000.0,
        0.1,
        0.0,
        math.radians(40.0),
        math.radians(30.0),
        math.radians(45.0),
    )
    result = state_vector_to_coe(sv)
    assert result.raan is None
    assert result.argp is None
    assert result.nu is not None
    assert result.lon_periapsis is not None
    # varpi = Omega + omega = 40 + 30 = 70 deg
    assert math.isclose(result.lon_periapsis, math.radians(70.0), rel_tol=1e-7)


def test_eccentric_equatorial_retrograde_preserves_longitude_of_periapsis() -> None:
    # Eccentric equatorial retrograde (i = pi): convention is the angle of
    # the eccentricity vector from +x, counterclockwise about +z.
    sv = coe_to_state_vector(
        7000.0,
        0.1,
        math.pi,
        math.radians(40.0),
        math.radians(30.0),
        math.radians(45.0),
    )
    result = state_vector_to_coe(sv)
    assert result.raan is None
    assert result.argp is None
    assert result.lon_periapsis is not None
    # Well-defined value in [0, 2*pi) for both prograde and retrograde.
    assert 0.0 <= result.lon_periapsis < 2.0 * math.pi


def test_circular_equatorial_preserves_true_longitude() -> None:
    # Circular equatorial: raan, argp, nu all undefined; true longitude preserved.
    sv = coe_to_state_vector(
        7000.0,
        0.0,
        0.0,
        math.radians(40.0),
        math.radians(30.0),
        math.radians(45.0),
    )
    result = state_vector_to_coe(sv)
    assert result.raan is None
    assert result.argp is None
    assert result.nu is None
    assert result.true_lon is not None
    # ell = Omega + omega + nu = 40 + 30 + 45 = 115 deg
    assert math.isclose(result.true_lon, math.radians(115.0), rel_tol=1e-7)


def test_auxiliaries_are_mutually_exclusive() -> None:
    # Only the auxiliary appropriate to the singular case is populated.
    # Circular inclined
    sv = coe_to_state_vector(7000.0, 0.0, math.radians(28.5), 0.4, 0.3, 0.45)
    r = state_vector_to_coe(sv)
    assert r.arg_lat is not None
    assert r.lon_periapsis is None
    assert r.true_lon is None
    # Eccentric equatorial
    sv = coe_to_state_vector(7000.0, 0.1, 0.0, 0.4, 0.3, 0.45)
    r = state_vector_to_coe(sv)
    assert r.arg_lat is None
    assert r.lon_periapsis is not None
    assert r.true_lon is None
    # Circular equatorial
    sv = coe_to_state_vector(7000.0, 0.0, 0.0, 0.4, 0.3, 0.45)
    r = state_vector_to_coe(sv)
    assert r.arg_lat is None
    assert r.lon_periapsis is None
    assert r.true_lon is not None


# ---------------------------------------------------------------------------
# Issue 5: Independent validation reference cases (not round-trip)
# ---------------------------------------------------------------------------


def test_circular_equatorial_analytical_reference() -> None:
    # Reference: circular equatorial orbit, a = 7000 km, e = 0, i = 0.
    # At true longitude 0: r = (7000, 0, 0), v = (0, sqrt(mu/a), 0).
    # Independent analytical values (Vallado two-body circular orbit).
    a = 7000.0
    v_circ = math.sqrt(EARTH_MU_KM3_S2 / a)
    sv = StateVector(a, 0.0, 0.0, 0.0, v_circ, 0.0)
    result = state_vector_to_coe(sv)
    assert math.isclose(result.a, a, rel_tol=1e-9)
    assert math.isclose(result.e, 0.0, abs_tol=1e-12)
    assert math.isclose(result.i, 0.0, abs_tol=1e-12)
    assert result.true_lon is not None
    assert math.isclose(result.true_lon, 0.0, abs_tol=1e-12)
    # Independent energy check: epsilon = -mu/(2a)
    eps = specific_orbital_energy(sv.position, sv.velocity)
    assert math.isclose(eps, -EARTH_MU_KM3_S2 / (2.0 * a), rel_tol=1e-12)


def test_eccentric_orbit_independent_invariants() -> None:
    # Independent validation of an eccentric inclined orbit using
    # first-principles relationships rather than round-trip conversion.
    expected = OrbitalElements(
        a=12000.0,
        e=0.4,
        i=math.radians(33.0),
        raan=math.radians(200.0),
        argp=math.radians(150.0),
        nu=math.radians(220.0),
    )
    sv = coe_to_state_vector(
        expected.a,
        expected.e,
        expected.i,
        expected.raan,
        expected.argp,
        expected.nu,
    )
    result = state_vector_to_coe(sv)

    # Semi-major axis from energy (independent of conversion)
    eps = specific_orbital_energy(sv.position, sv.velocity)
    assert math.isclose(eps, -EARTH_MU_KM3_S2 / (2.0 * expected.a), rel_tol=1e-9)

    # Angular momentum magnitude h = sqrt(mu * a * (1 - e^2))
    h_vec = specific_angular_momentum(sv.position, sv.velocity)
    h_mag = math.sqrt(sum(c * c for c in h_vec))
    assert math.isclose(
        h_mag, math.sqrt(EARTH_MU_KM3_S2 * expected.a * (1.0 - expected.e**2)), rel_tol=1e-9
    )

    # Eccentricity from energy and angular momentum:
    # e = sqrt(1 + 2 * epsilon * h^2 / mu^2)
    e_indep = math.sqrt(max(0.0, 1.0 + 2.0 * eps * h_mag**2 / EARTH_MU_KM3_S2**2))
    assert math.isclose(result.e, e_indep, rel_tol=1e-7)

    # Orbit equation: r = a(1-e^2)/(1+e cos nu)
    r_mag = math.sqrt(sum(c * c for c in sv.position))
    r_orbit = expected.a * (1.0 - expected.e**2) / (1.0 + expected.e * math.cos(expected.nu))
    assert math.isclose(r_mag, r_orbit, rel_tol=1e-7)


def test_position_perpendicular_to_angular_momentum() -> None:
    # h = r x v is always perpendicular to r and v (independent invariant).
    expected = OrbitalElements(
        a=10000.0,
        e=0.3,
        i=math.radians(40.0),
        raan=math.radians(80.0),
        argp=math.radians(100.0),
        nu=math.radians(130.0),
    )
    sv = coe_to_state_vector(
        expected.a,
        expected.e,
        expected.i,
        expected.raan,
        expected.argp,
        expected.nu,
    )
    h_vec = specific_angular_momentum(sv.position, sv.velocity)
    assert abs(dot_product(h_vec, sv.position)) < 1e-6
    assert abs(dot_product(h_vec, sv.velocity)) < 1e-6
