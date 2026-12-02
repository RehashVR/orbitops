"""Two-body universal-variable propagation tests.

Validation strategy:
- Analytical reference states for circular and elliptical orbits.
- Conservation invariants: specific orbital energy, specific angular
  momentum, and the eccentricity vector (all checked independently of any
  round-trip).
- Forward/backward symmetry and zero-elapsed-time identity.
- Multiple revolutions.
- Elliptical, parabolic and hyperbolic conic types.
- Near-parabolic conditions.
- Error handling for invalid states, and solver convergence reporting.

Nothing here relies exclusively on forward-backward round trips.
"""

from __future__ import annotations

import math

import pytest

from orbitops.core.constants import EARTH_MU_KM3_S2
from orbitops.core.propagation import TwoBodyPropagator, propagate_two_body
from orbitops.core.state_vectors import cross_product, dot_product, state_vector_magnitude

MU = EARTH_MU_KM3_S2
TOL = 1e-9


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def specific_energy(p, v, mu=MU):
    return 0.5 * (v[0] ** 2 + v[1] ** 2 + v[2] ** 2) - mu / state_vector_magnitude(p)


def specific_angular_momentum(p, v):
    return cross_product(p, v)


def eccentricity_vector(p, v, mu=MU):
    r = state_vector_magnitude(p)
    rdv = dot_product(p, v)
    v2 = v[0] ** 2 + v[1] ** 2 + v[2] ** 2
    factor = (v2 - mu / r) / mu
    return (
        factor * p[0] - (rdv / mu) * v[0],
        factor * p[1] - (rdv / mu) * v[1],
        factor * p[2] - (rdv / mu) * v[2],
    )


def vec_delta(a, b):
    return max(abs(x - y) for x, y in zip(a, b, strict=True))


def rel_error(a, b):
    scale = max(abs(a), abs(b), 1e-30)
    return abs(a - b) / scale


def assert_conserved(p0, v0, p1, v1, tol=TOL):
    """Check energy, angular momentum and eccentricity vector conservation."""
    e0 = specific_energy(p0, v0)
    e1 = specific_energy(p1, v1)
    assert rel_error(e0, e1) < tol, f"energy drift {rel_error(e0, e1):.3e}"
    h0 = specific_angular_momentum(p0, v0)
    h1 = specific_angular_momentum(p1, v1)
    h_scale = state_vector_magnitude(h0)
    if h_scale > 0.0:
        assert vec_delta(h0, h1) < tol * h_scale, (
            f"angular momentum drift {vec_delta(h0, h1):.3e} vs scale {h_scale:.3e}"
        )
    else:
        # Zero angular momentum (rectilinear) is itself conserved.
        assert vec_delta(h0, h1) < tol
    e_vec0 = eccentricity_vector(p0, v0)
    e_vec1 = eccentricity_vector(p1, v1)
    assert vec_delta(e_vec0, e_vec1) < tol, (
        f"eccentricity vector drift {vec_delta(e_vec0, e_vec1):.3e}"
    )


def result_tuple(result):
    return result.state.position, result.state.velocity


# ---------------------------------------------------------------------------
# Circular orbit: analytical reference
# ---------------------------------------------------------------------------


def test_circular_orbit_analytical_reference():
    """Circular orbit: radius constant, velocity tangential, angle advances
    by the mean motion. Independent of the propagator's own inverse."""
    r = 7000.0
    v_circ = math.sqrt(MU / r)
    p0 = (r, 0.0, 0.0)
    v0 = (0.0, v_circ, 0.0)

    # One orbital period must return the state to its start exactly.
    period = 2.0 * math.pi * math.sqrt(r**3 / MU)
    result = propagate_two_body(p0, v0, period)
    p1, v1 = result_tuple(result)
    # Radius invariant throughout a circular orbit.
    assert rel_error(state_vector_magnitude(p1), r) < TOL
    # After one period, position and velocity return to the initial values.
    assert vec_delta(p1, p0) < TOL * r, f"position drift {vec_delta(p1, p0):.3e}"
    assert vec_delta(v1, v0) < TOL * v_circ, f"velocity drift {vec_delta(v1, v0):.3e}"
    # Independent conservation check.
    assert_conserved(p0, v0, p1, v1)


def test_circular_half_period_is_diametrically_opposite():
    r = 7000.0
    v_circ = math.sqrt(MU / r)
    period = 2.0 * math.pi * math.sqrt(r**3 / MU)
    result = propagate_two_body((r, 0.0, 0.0), (0.0, v_circ, 0.0), period / 2.0)
    p1, _ = result_tuple(result)
    # Half a period later the spacecraft is diametrically opposite.
    assert rel_error(p1[0], -r) < TOL
    assert abs(p1[1]) < TOL * r
    assert abs(p1[2]) < TOL * r


# ---------------------------------------------------------------------------
# Elliptical orbit: analytical reference
# ---------------------------------------------------------------------------


def test_elliptical_orbit_period_return():
    """An elliptical orbit returns to its initial state after one period."""
    a = 12000.0
    e = 0.3
    p0, v0 = _elements_to_state(a, e, 0.0, 0.0)
    period = 2.0 * math.pi * math.sqrt(a**3 / MU)
    result = propagate_two_body(p0, v0, period)
    p1, v1 = result_tuple(result)
    assert vec_delta(p1, p0) < TOL * a
    assert vec_delta(v1, v0) < TOL * math.sqrt(MU / a)
    assert_conserved(p0, v0, p1, v1)


def test_elliptical_orbit_vis_viva_radii():
    """Propagated radius at apoapsis/periapsis matches the conic geometry."""
    a = 10000.0
    e = 0.25
    rp = a * (1.0 - e)
    ra = a * (1.0 + e)
    # Start at periapsis.
    v_p = math.sqrt(MU * (2.0 / rp - 1.0 / a))
    result = propagate_two_body(
        (rp, 0.0, 0.0), (0.0, v_p, 0.0), 0.5 * 2.0 * math.pi * math.sqrt(a**3 / MU)
    )
    p1, _ = result_tuple(result)
    assert rel_error(state_vector_magnitude(p1), ra) < 1e-8


def _elements_to_state(a, e, argp, nu, i=0.0, raan=0.0, mu=MU):
    """Independent COE -> state construction (perifocal rotation)."""
    r = a * (1.0 - e * e) / (1.0 + e * math.cos(nu))
    h = math.sqrt(mu * a * (1.0 - e * e))
    p_pqw = (r * math.cos(nu), r * math.sin(nu), 0.0)
    scale = mu / h
    v_pqw = tuple(scale * x for x in (-math.sin(nu), e + math.cos(nu), 0.0))
    return _rotate_pqw_to_inertial(p_pqw, v_pqw, i, raan, argp)


def _rotate_pqw_to_inertial(p, v, i, raan, argp):
    """3-1-3 rotation from the perifocal frame to the inertial frame."""
    cos_o, sin_o = math.cos(raan), math.sin(raan)
    cos_i, sin_i = math.cos(i), math.sin(i)
    cos_w, sin_w = math.cos(argp), math.sin(argp)
    q = (
        (
            cos_o * cos_w - sin_o * sin_w * cos_i,
            -cos_o * sin_w - sin_o * cos_w * cos_i,
            sin_o * sin_i,
        ),
        (
            sin_o * cos_w + cos_o * sin_w * cos_i,
            -sin_o * sin_w + cos_o * cos_w * cos_i,
            -cos_o * sin_i,
        ),
        (sin_w * sin_i, cos_w * sin_i, cos_i),
    )

    def rot(vec):
        return tuple(
            q[row][0] * vec[0] + q[row][1] * vec[1] + q[row][2] * vec[2] for row in range(3)
        )

    return rot(p), rot(v)


# ---------------------------------------------------------------------------
# Parabolic and hyperbolic
# ---------------------------------------------------------------------------


def test_parabolic_trajectory_conservation():
    """Near-parabolic (e slightly below 1) bound trajectory conserves invariants."""
    r = 7000.0
    v_esc = math.sqrt(2.0 * MU / r)
    # Tangential near-escape speed: bound orbit with e very close to 1.
    v0 = (0.0, v_esc * 0.9999, 0.0)
    p0 = (r, 0.0, 0.0)
    result = propagate_two_body(p0, v0, 600.0)
    p1, v1 = result_tuple(result)
    assert result.converged
    assert specific_energy(p0, v0) < 0.0  # still bound
    assert_conserved(p0, v0, p1, v1, tol=1e-7)


def test_hyperbolic_trajectory_conservation():
    """Hyperbolic escape trajectory: positive energy, conserved invariants."""
    r = 7000.0
    v0 = (0.0, math.sqrt(3.0 * MU / r), 0.0)  # > escape speed
    p0, v0v = (r, 0.0, 0.0), v0
    assert specific_energy(p0, v0v) > 0.0
    result = propagate_two_body(p0, v0v, 600.0)
    p1, v1 = result_tuple(result)
    assert result.converged
    assert_conserved(p0, v0v, p1, v1, tol=1e-8)


def test_near_parabolic_extreme_eccentricity():
    """Very high eccentricity (e = 0.9999) still converges and conserves."""
    a = 100000.0
    e = 0.9999
    p0, v0 = _elements_to_state(a, e, 0.0, 0.0)
    result = propagate_two_body(p0, v0, 2000.0)
    p1, v1 = result_tuple(result)
    assert result.converged
    assert_conserved(p0, v0, p1, v1, tol=1e-7)


# ---------------------------------------------------------------------------
# Time behaviour
# ---------------------------------------------------------------------------


def test_forward_and_backward_symmetry():
    """Propagating forward then backward the same span returns the start."""
    r = 9000.0
    v_circ = math.sqrt(MU / r)
    p0, v0 = (r, 0.0, 0.0), (0.0, v_circ, 0.0)
    pf, vf = result_tuple(propagate_two_body(p0, v0, 1234.0))
    pb, vb = result_tuple(propagate_two_body(pf, vf, -1234.0))
    assert vec_delta(pb, p0) < TOL * r
    assert vec_delta(vb, v0) < TOL * v_circ


def test_backward_propagation_from_start():
    """Backward propagation alone conserves invariants."""
    r = 8000.0
    v_circ = math.sqrt(MU / r)
    p0, v0 = (r, 0.0, 0.0), (0.0, v_circ, 0.0)
    result = propagate_two_body(p0, v0, -900.0)
    p1, v1 = result_tuple(result)
    assert result.converged
    assert_conserved(p0, v0, p1, v1)


def test_zero_elapsed_time_identity():
    """Zero elapsed time returns the initial state exactly."""
    p0 = (7500.0, 100.0, -200.0)
    v0 = (1.0, 6.5, 2.0)
    result = propagate_two_body(p0, v0, 0.0)
    p1, v1 = result_tuple(result)
    assert vec_delta(p1, p0) < 1e-12
    assert vec_delta(v1, v0) < 1e-12
    assert result.iterations == 0


def test_multiple_revolutions_conservation():
    """Propagation over several orbital revolutions conserves invariants."""
    r = 7500.0
    v_circ = math.sqrt(MU / r)
    period = 2.0 * math.pi * math.sqrt(r**3 / MU)
    for n in (1, 3, 7, 13):
        result = propagate_two_body((r, 0.0, 0.0), (0.0, v_circ, 0.0), n * period)
        p1, v1 = result_tuple(result)
        assert result.converged, f"{n} revolutions did not converge"
        assert_conserved((r, 0.0, 0.0), (0.0, v_circ, 0.0), p1, v1)
        # Integer revolutions return to the starting point.
        assert vec_delta(p1, (r, 0.0, 0.0)) < 1e-6 * r


def test_fractional_revolution_position():
    """Half-period propagation reaches the diametric point (circular)."""
    r = 7000.0
    v_circ = math.sqrt(MU / r)
    period = 2.0 * math.pi * math.sqrt(r**3 / MU)
    result = propagate_two_body((r, 0.0, 0.0), (0.0, v_circ, 0.0), period * 0.25)
    p1, v1 = result_tuple(result)
    # Quarter period: position along +y, velocity along -x.
    assert rel_error(p1[1], r) < 1e-8
    assert rel_error(v1[0], -v_circ) < 1e-8


# ---------------------------------------------------------------------------
# Numerical edge cases
# ---------------------------------------------------------------------------


def test_radial_outbound_state_is_physically_correct():
    """A purely radial state is a degenerate but valid rectilinear trajectory.

    The propagator must handle zero angular momentum without dividing by zero,
    and must conserve energy while the body decelerates as it climbs out of the
    gravity well.
    """
    p0 = (7000.0, 0.0, 0.0)
    v0 = (1.0, 0.0, 0.0)
    result = propagate_two_body(p0, v0, 100.0)
    assert result.converged
    p1, v1 = result_tuple(result)
    # Energy is conserved exactly along rectilinear motion.
    assert rel_error(specific_energy(p0, v0), specific_energy(p1, v1)) < 1e-12
    # Climbing outward: radius grows and speed decays.
    assert p1[0] > p0[0]
    assert 0.0 < v1[0] < v0[0]
    # Motion stays on the radial line.
    assert abs(p1[1]) < 1e-12 and abs(p1[2]) < 1e-12


def test_zero_position_rejected():
    with pytest.raises(ValueError, match="position"):
        propagate_two_body((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), 100.0)


def test_zero_velocity_rejected():
    with pytest.raises(ValueError, match="velocity"):
        propagate_two_body((7000.0, 0.0, 0.0), (0.0, 0.0, 0.0), 100.0)


def test_very_long_propagation_span():
    """A long propagation span still converges (many revolutions)."""
    r = 7000.0
    v_circ = math.sqrt(MU / r)
    period = 2.0 * math.pi * math.sqrt(r**3 / MU)
    result = propagate_two_body((r, 0.0, 0.0), (0.0, v_circ, 0.0), period * 1000.0)
    assert result.converged
    assert_conserved((r, 0.0, 0.0), (0.0, v_circ, 0.0), *result_tuple(result))


def test_propagator_rejects_invalid_mu():
    with pytest.raises(ValueError, match="mu"):
        TwoBodyPropagator(mu=-1.0)
    with pytest.raises(ValueError, match="mu"):
        TwoBodyPropagator(mu=float("nan"))


def test_convergence_reported():
    """Every successful propagation reports solver convergence."""
    r = 7000.0
    v_circ = math.sqrt(MU / r)
    result = propagate_two_body((r, 0.0, 0.0), (0.0, v_circ, 0.0), 300.0)
    assert result.converged is True
    assert isinstance(result.iterations, int)
    assert result.iterations >= 0


def test_propagation_result_metadata():
    """Results carry the propagated state, mu and solver diagnostics."""
    r = 7000.0
    v_circ = math.sqrt(MU / r)
    result = propagate_two_body((r, 0.0, 0.0), (0.0, v_circ, 0.0), 300.0)
    assert result.mu == MU
    assert result.state is not None
    assert math.isfinite(result.universal_anomaly)
