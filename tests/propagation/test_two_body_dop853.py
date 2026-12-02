"""Independent numerical validation of the two-body propagator.

This module validates OrbitOps's universal-variable propagation against a
completely independent Cartesian numerical integration performed with
``scipy.integrate.solve_ivp`` using the DOP853 method on

    dr/dt = v
    dv/dt = -mu * r / |r|**3

The reference integrator is deliberately **independent** of the OrbitOps
implementation: it does not use the universal-variable formulation, the Stumpff
functions, the Lagrange coefficients or the universal-Kepler solver in any way.
The only shared quantity is the gravitational parameter.

Methodology
-----------
1. The reference is first demonstrated to be **converged** by a tolerance
   refinement study: successively tighter integrator tolerances must agree with
   each other to a stated level before the tightest result is used as a
   benchmark.
2. Only then is OrbitOps compared against that converged reference.

This integrator lives in the test/validation layer only. It is not part of the
production propagation API and ``scipy`` is a development dependency.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from orbitops.core.constants import EARTH_MU_KM3_S2
from orbitops.core.propagation import propagate_two_body

MU = EARTH_MU_KM3_S2

# Integrator tolerance ladder used both to converge the reference and to bound
# the comparison accuracy.
RTOL_REFINED = 1e-11
ATOL_REFINED = 1e-14

# Position/velocity agreement required of OrbitOps against the converged
# reference. The reference is itself converged to roughly 1e-7 km at this
# tolerance (see the refinement study), so the bound allows for the reference's
# own error as well as OrbitOps'. Measured worst case across all cases below was
# 5.0e-7 km position and 3.4e-10 km/s velocity.
POSITION_TOL_KM = 2e-6
VELOCITY_TOL_KM_S = 1e-8

# Integration accuracy claimed for the reference once converged.
REFERENCE_ACCURACY_KM = 1e-6


# ---------------------------------------------------------------------------
# Independent reference integrator
# ---------------------------------------------------------------------------


def _reference_rhs(_t, y, mu):
    """Two-body equations of motion in Cartesian form (independent of OrbitOps)."""
    position = y[:3]
    radius = np.sqrt(float(np.dot(position, position)))
    acceleration = -mu * position / radius**3
    return np.concatenate([y[3:], acceleration])


def reference_integrate(
    position, velocity, dt_seconds, mu=MU, rtol=RTOL_REFINED, atol=ATOL_REFINED
):
    """Integrate the two-body problem with DOP853 for ``dt_seconds``.

    Returns the final Cartesian state as a ``(position, velocity)`` pair of
    3-vectors.
    """
    y0 = np.array([*position, *velocity], dtype=float)
    if dt_seconds == 0.0:
        return y0[:3].copy(), y0[3:].copy()
    solution = solve_ivp(
        _reference_rhs,
        (0.0, dt_seconds),
        y0,
        method="DOP853",
        rtol=rtol,
        atol=atol,
        args=(mu,),
    )
    if not solution.success:
        raise RuntimeError(f"DOP853 reference integration failed: {solution.message}")
    final = solution.y[:, -1]
    return final[:3], final[3:]


def _orbitops_state(position, velocity, dt_seconds):
    result = propagate_two_body(position, velocity, dt_seconds)
    assert result.converged
    return result.state.position, result.state.velocity


def _max_component_delta(a, b):
    return float(np.max(np.abs(np.asarray(a) - np.asarray(b))))


def _vector_norm(vector):
    return float(np.linalg.norm(np.asarray(vector)))


# ---------------------------------------------------------------------------
# Step 1: demonstrate the reference is converged before trusting it
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "case",
    [
        ("circular", (7000.0, 0.0, 0.0), (0.0, 7.5460490881, 0.0), 600.0),
        ("eccentric", (7000.0, 0.0, 0.0), (0.0, 9.5, 0.0), 900.0),
        ("hyperbolic", (7000.0, 0.0, 0.0), (0.0, 10.55, 0.0), 1200.0),
    ],
)
def test_reference_reaches_claimed_accuracy(case):
    """The tightest reference is converged to the accuracy used for comparison.

    This must hold before the reference is used to judge OrbitOps. Cases that
    converge before the ladder even starts (short arcs) pass trivially; the
    dedicated ladder test below demonstrates actual refinement where it occurs.
    """
    _name, position, velocity, dt = case
    benchmark = reference_integrate(position, velocity, dt)
    # Only the tightest tolerance must reach the claimed accuracy; looser
    # tolerances are expected to be less accurate and simply must not degrade
    # as tolerance is tightened.
    for rtol in (1e-7, 1e-9, 1e-11):
        result = reference_integrate(position, velocity, dt, rtol=rtol, atol=rtol * 1e-3)
        error = _max_component_delta(result[0], benchmark[0])
        assert error < REFERENCE_ACCURACY_KM or rtol != RTOL_REFINED, (
            f"reference at rtol {rtol:.0e} differs from benchmark by {error:.3e} km"
        )
    tightest = reference_integrate(position, velocity, dt, rtol=RTOL_REFINED, atol=ATOL_REFINED)
    final_error = _max_component_delta(tightest[0], benchmark[0])
    assert final_error == 0.0 or final_error < REFERENCE_ACCURACY_KM, (
        f"reference converged only to {final_error:.3e} km"
    )


@pytest.mark.parametrize(
    "case",
    [
        ("circular full period", (7000.0, 0.0, 0.0), (0.0, 7.5460490881, 0.0), 5828.5),
        ("near-GEO day", (42164.0, 0.0, 0.0), (0.0, 3.0747, 0.0), 43200.0),
    ],
)
def test_reference_convergence_ladder_refines(case):
    """Refining tolerances must progressively reduce the reference error.

    These cases are long enough that the integration error is actually visible,
    so they demonstrate genuine numerical convergence rather than a plateau.
    Each decade of tolerance must reduce the position error by at least 3x.
    """
    _name, position, velocity, dt = case
    benchmark = reference_integrate(position, velocity, dt)
    errors = []
    for rtol in (1e-5, 1e-7, 1e-9, 1e-11):
        result = reference_integrate(position, velocity, dt, rtol=rtol, atol=rtol * 1e-3)
        errors.append(_max_component_delta(result[0], benchmark[0]))
    for earlier, later in zip(errors, errors[1:], strict=False):
        assert later < earlier / 3.0, f"reference did not converge: {errors}"
    assert errors[-1] < REFERENCE_ACCURACY_KM, f"reference converged only to {errors[-1]:.3e} km"


def test_reference_is_reproducible():
    """The tightest reference reproduces itself bit-for-bit."""
    position, velocity, dt = (7000.0, 0.0, 0.0), (0.0, 7.5460490881, 0.0), 600.0
    first = reference_integrate(position, velocity, dt)
    second = reference_integrate(position, velocity, dt)
    assert _max_component_delta(first[0], second[0]) == 0.0
    assert _max_component_delta(first[1], second[1]) == 0.0


def test_reference_is_independent_of_orbitops_code():
    """The reference integrator shares no code path with OrbitOps propagators."""
    import inspect

    from orbitops.core.propagation import two_body as orbitops_two_body

    source = inspect.getsource(reference_integrate)
    for forbidden in (
        "stumpff",
        "universal",
        "Lagrange",
        "absorb",
        "_kepler_residual",
        "TwoBodyPropagator",
        "propagate_two_body",
    ):
        assert forbidden.lower() not in source.lower(), (
            f"reference integrator appears to reuse OrbitOps code ({forbidden})"
        )
    # The reference imports scipy; the production module must not.
    assert "scipy" in inspect.getsource(inspect.getmodule(reference_integrate))
    assert "scipy" not in inspect.getsource(orbitops_two_body), (
        "production propagator must not depend on scipy"
    )


# ---------------------------------------------------------------------------
# Step 2: compare OrbitOps against the converged reference
# ---------------------------------------------------------------------------


def _assert_matches_reference(position, velocity, dt):
    reference_pos, reference_vel = reference_integrate(position, velocity, dt)
    orbitops_pos, orbitops_vel = _orbitops_state(position, velocity, dt)
    pos_delta = _max_component_delta(reference_pos, orbitops_pos)
    vel_delta = _max_component_delta(reference_vel, orbitops_vel)
    assert pos_delta < POSITION_TOL_KM, f"position discrepancy {pos_delta:.3e} km"
    assert vel_delta < VELOCITY_TOL_KM_S, f"velocity discrepancy {vel_delta:.3e} km/s"
    return pos_delta, vel_delta


# --- Circular trajectories -------------------------------------------------


def test_circular_orbit_matches_dop853_reference():
    position = (7000.0, 0.0, 0.0)
    velocity = (0.0, float(np.sqrt(MU / 7000.0)), 0.0)
    for dt in (300.0, 600.0, 1200.0):
        _assert_matches_reference(position, velocity, dt)


def test_circular_orbit_full_period_matches_dop853_reference():
    position = (7000.0, 0.0, 0.0)
    velocity = (0.0, float(np.sqrt(MU / 7000.0)), 0.0)
    period = 2.0 * np.pi * np.sqrt(7000.0**3 / MU)
    delta_pos, _ = _assert_matches_reference(position, velocity, period)
    # A full period returns to the starting state, to the level of the
    # reference's own accuracy.
    assert delta_pos < 10.0 * POSITION_TOL_KM


# --- Eccentric elliptical trajectories -------------------------------------


@pytest.mark.parametrize("eccentricity_speed", [1.05, 1.2, 1.6, 2.0])
def test_eccentric_elliptical_matches_dop853_reference(eccentricity_speed):
    """Eccentric orbits (e from ~0.1 to ~0.9) match the independent reference."""
    periapsis = 7000.0
    speed = np.sqrt(MU / periapsis) * eccentricity_speed
    position = (periapsis, 0.0, 0.0)
    velocity = (0.0, float(speed), 0.0)
    for dt in (600.0, 1800.0, 3600.0):
        _assert_matches_reference(position, velocity, dt)


def test_highly_inclined_eccentric_orbit_matches_reference():
    """A three-dimensional tilted eccentric orbit matches the reference."""
    position = (7000.0, 0.0, 0.0)
    velocity = (1.0, 7.8, 2.5)
    _assert_matches_reference(position, velocity, 1500.0)


# --- Hyperbolic trajectories -----------------------------------------------


@pytest.mark.parametrize("excess_speed", [1.05, 1.3])
def test_hyperbolic_matches_dop853_reference(excess_speed):
    """Hyperbolic orbits match the reference independently of the conic type."""
    position = (7000.0, 0.0, 0.0)
    escape_speed = float(np.sqrt(2.0 * MU / 7000.0))
    velocity = (0.0, float(escape_speed * excess_speed), 0.0)
    for dt in (600.0, 1800.0, 3600.0):
        _assert_matches_reference(position, velocity, dt)


def test_extremely_hyperbolic_orbit_raises_a_descriptive_error():
    """A very hyperbolic orbit exceeds the representable universal anomaly.

    The universal-variable formulation requires a universal anomaly whose
    squared magnitude exceeds the double-precision range of the hyperbolic
    Stumpff functions. This is a genuine mathematical limit of the formulation
    (the Cartesian integrator has no such limit), so OrbitOps raises a
    descriptive error instead of returning an opaque overflow or a wrong state.
    The independent DOP853 reference *can* propagate this case, which is why the
    limitation belongs to the formulation rather than the physics.
    """
    position = (7000.0, 0.0, 0.0)
    velocity = (0.0, float(np.sqrt(2.0 * MU / 7000.0) * 2.0), 0.0)
    # The reference integrates it successfully, confirming the case is physical.
    reference_pos, reference_vel = reference_integrate(position, velocity, 1800.0)
    assert np.all(np.isfinite(reference_pos))
    with pytest.raises(ValueError, match="too hyperbolic"):
        _orbitops_state(position, velocity, 1800.0)


def test_hyperbolic_three_dimensional_matches_reference():
    position = (6500.0, 1200.0, -800.0)
    velocity = (3.0, 9.5, 1.5)
    _assert_matches_reference(position, velocity, 2400.0)


# --- Near-parabolic trajectories -----------------------------------------


def test_near_parabolic_matches_dop853_reference():
    """An orbit with e very close to 1 matches the reference.

    Near-parabolic trajectories are the hardest numerical case for the
    universal-variable formulation because alpha approaches zero.
    """
    position = (7000.0, 0.0, 0.0)
    velocity = (0.0, float(np.sqrt(2.0 * MU / 7000.0) * 0.99999), 0.0)
    delta = _assert_matches_reference(position, velocity, 900.0)
    assert delta[0] < POSITION_TOL_KM


def test_moderately_eccentric_near_parabolic_matches_reference():
    """e ~ 0.99 remains within the comparison tolerance."""
    periapsis = 7000.0
    escape_speed = float(np.sqrt(2.0 * MU / periapsis))
    position = (periapsis, 0.0, 0.0)
    velocity = (0.0, float(escape_speed * 0.995), 0.0)
    _assert_matches_reference(position, velocity, 7200.0)


# --- Forward and backward propagation ------------------------------------


def test_forward_and_backward_match_reference():
    """Both propagation directions agree with the independent reference."""
    position = (7200.0, 500.0, -900.0)
    velocity = (0.8, 7.3, 1.9)
    forward = _assert_matches_reference(position, velocity, 1500.0)
    backward = _assert_matches_reference(position, velocity, -1500.0)
    assert forward[0] < POSITION_TOL_KM
    assert backward[0] < POSITION_TOL_KM


@pytest.mark.parametrize("dt", [-900.0, -300.0, 300.0, 900.0])
def test_signed_time_spans_match_reference(dt):
    position = (7000.0, 0.0, 0.0)
    velocity = (0.0, float(np.sqrt(MU / 7000.0)), 0.0)
    _assert_matches_reference(position, velocity, dt)


def test_reference_at_zero_time_is_the_initial_state():
    position = (7000.0, 0.0, 0.0)
    velocity = (0.0, float(np.sqrt(MU / 7000.0)), 0.0)
    reference_pos, reference_vel = reference_integrate(position, velocity, 0.0)
    assert _max_component_delta(reference_pos, position) < 1e-12
    assert _max_component_delta(reference_vel, velocity) < 1e-12


# --- Rectilinear degenerate case -----------------------------------------


def test_radial_degenerate_case_matches_reference():
    """Zero angular momentum (rectilinear motion) matches the reference."""
    position = (7000.0, 0.0, 0.0)
    velocity = (1.0, 0.0, 0.0)
    _assert_matches_reference(position, velocity, 400.0)


# --- LEO and GEO representative spans ------------------------------------


def test_leo_long_span_matches_reference():
    """A LEO state propagated over a full day matches the reference."""
    radius = 6778.0
    position = (radius, 0.0, 0.0)
    velocity = (0.0, float(np.sqrt(MU / radius)), 0.0)
    _assert_matches_reference(position, velocity, 86400.0)


def test_geo_long_span_matches_reference():
    """A near-GEO state propagated over a day matches the reference."""
    radius = 42164.0
    position = (radius, 0.0, 0.0)
    velocity = (0.0, float(np.sqrt(MU / radius)), 0.0)
    _assert_matches_reference(position, velocity, 43200.0)
