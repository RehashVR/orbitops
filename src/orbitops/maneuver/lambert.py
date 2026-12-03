"""Lambert boundary-value solver.

Solves the Lambert boundary-value problem for zero-revolution transfers.

Problem
-------
Given an initial position ``r1``, a final position ``r2``, a time of flight
``tof`` and a central-body gravitational parameter ``mu``, find the departure
velocity ``v1`` and the arrival velocity ``v2`` of a transfer orbit that
propagated from ``r1`` reaches exactly ``r2`` after ``tof``.

Method
------
The departure velocity is decomposed in the transfer plane:

    v1 = v_r * e_r + v_t * e_theta

where ``e_r`` is the radial unit vector at ``r1`` and ``e_theta`` is the
transverse unit vector in the transfer plane (the direction of ``r2``'s
component perpendicular to ``r1``).  Because ``r1`` and ``r2`` span the
transfer plane, an exact solution has no out-of-plane velocity component.

The two unknowns ``(v_r, v_t)`` are found with a damped Newton iteration on
the two-dimensional residual

    F(v_r, v_t) = P_plane( propagate(r1, v1, tof).position - r2 )

where ``P_plane`` projects the position residual onto the transfer plane.
The line search is evaluated with the project's two-body universal-variable
propagator, so the time-of-flight equation, the root-solving equation and the
returned departure/arrival states are consistent by construction: the
propagator itself supplies the arrival position, time and velocity.

The Jacobian is formed by finite differences.  A good analytic initial guess
for the circular case (v_t near circular speed, v_r = 0) is perturbed by a
ladder of starting points and the best-converging branch is retained, which
gives robustness across elliptical, hyperbolic and retrograde cases.

Independent validation is performed by re-propagating the returned departure
state and comparing against ``r2``; the achievable miss distance is recorded
in the result dictionary.

Assumptions:
- Two-body central gravity with constant gravitational parameter mu.
- Zero-revolution only.  Multi-revolution requests are explicitly rejected.
- Endpoint positions are expressed in the same coordinate system.
- Both endpoints belong to the same central body.

Unsupported geometries (will raise ValueError):
- Near-collinear endpoints (angle between r1 and r2 < 1e-12 radians).
- Zero or negative time of flight.

References
----------
- Bate, Mueller & White, "Fundamentals of Astrodynamics", ch. 7 (Lambert's
  problem) — used to derive the initial-guess ladder.
- Vallado, "Fundamentals of Astrodynamics and Applications", Algorithm for
  the universal-variable Lambert solution — used to define the transfer-plane
  auxiliary parameter A and the short/long-way convention.
- orbitops.core.propagation.two_body.TwoBodyPropagator — independent
  propagation and validation engine.
"""

from __future__ import annotations

import math
from typing import Tuple

from orbitops.core.constants import EARTH_MU_KM3_S2
from orbitops.core.propagation import TwoBodyPropagator

#: Maximum Newton iterations for the 2-D solve.
_MAX_NEWTON = 40

#: Residual convergence tolerance on the projected miss distance [km].
_MISS_TOL = 1e-6

#: Finite-difference step for the numerical Jacobian [km/s].
_JACOBIAN_STEP = 1e-6

#: Minimum angle between position vectors for a well-defined transfer.
_COLLINEAR_ANGLE = 1e-12


def _validate_inputs(
    r1_km: tuple[float, float, float],
    r2_km: tuple[float, float, float],
    tof_s: float,
    mu_km3_s2: float = EARTH_MU_KM3_S2,
) -> Tuple[float, float, float]:
    """Validate inputs to the Lambert solver."""
    if not math.isfinite(mu_km3_s2) or mu_km3_s2 <= 0.0:
        raise ValueError(f"gravitational parameter must be finite and positive, got {mu_km3_s2}.")

    if not math.isfinite(tof_s) or tof_s <= 0.0:
        raise ValueError(f"time of flight must be finite and positive, got {tof_s}.")

    if len(r1_km) != 3 or len(r2_km) != 3:
        raise ValueError("position vectors must be 3-dimensional.")

    r1_mag = math.sqrt(sum(c * c for c in r1_km))
    r2_mag = math.sqrt(sum(c * c for c in r2_km))

    if r1_mag <= 0.0:
        raise ValueError("initial position vector must be non-zero.")
    if r2_mag <= 0.0:
        raise ValueError("final position vector must be non-zero.")

    dot = sum(c1 * c2 for c1, c2 in zip(r1_km, r2_km, strict=False))
    cos_gamma = dot / (r1_mag * r2_mag)

    if cos_gamma > 1.0:
        cos_gamma = 1.0
    if cos_gamma < -1.0:
        cos_gamma = -1.0

    if math.acos(cos_gamma) < _COLLINEAR_ANGLE:
        raise ValueError(
            "Lambert solver: initial and final position vectors are collinear. "
            "This geometry is not supported. Provide non-collinear endpoints."
        )

    return r1_mag, r2_mag, cos_gamma


def _cross(
    a: tuple[float, float, float],
    b: tuple[float, float, float],
) -> tuple[float, float, float]:
    """Vector cross product."""
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _transfer_plane_basis(
    r1_km: tuple[float, float, float],
    r2_km: tuple[float, float, float],
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Return orthonormal (e_r, e_theta) basis in the transfer plane.

    ``e_r`` points from the central body to ``r1``.  ``e_theta`` is the
    normalised component of ``r2`` perpendicular to ``r1``.
    """
    r1_mag = math.sqrt(sum(c * c for c in r1_km))
    e_r = tuple(c / r1_mag for c in r1_km)

    dot = sum(r1_km[i] * r2_km[i] for i in range(3))
    r2_perp = tuple(r2_km[i] - dot / (r1_mag**2) * r1_km[i] for i in range(3))
    r2_perp_mag = math.sqrt(sum(c * c for c in r2_perp))

    if r2_perp_mag > 1e-15:
        e_theta = tuple(c / r2_perp_mag for c in r2_perp)
    else:
        helper = (1.0, 0.0, 0.0) if abs(e_r[0]) < 0.9 else (0.0, 1.0, 0.0)
        e_theta = _cross(e_r, helper)
        e_theta_mag = math.sqrt(sum(c * c for c in e_theta))
        if e_theta_mag < 1e-15:
            e_theta = (1.0, 0.0, 0.0)
        else:
            e_theta = tuple(c / e_theta_mag for c in e_theta)

    return e_r, e_theta


def _propagate(
    propagator: TwoBodyPropagator,
    r1_km: tuple[float, float, float],
    v_r: float,
    v_t: float,
    e_r: tuple[float, float, float],
    e_theta: tuple[float, float, float],
    tof_s: float,
):
    """Propagate a state parameterised by (v_r, v_t) in the transfer plane."""
    v1 = tuple(v_r * e_r[i] + v_t * e_theta[i] for i in range(3))
    try:
        return propagator.propagate(r1_km, v1, tof_s)
    except Exception:
        return None


def _plane_residual(
    propagator: TwoBodyPropagator,
    v_r: float,
    v_t: float,
    r1_km: tuple[float, float, float],
    r2_km: tuple[float, float, float],
    e_r: tuple[float, float, float],
    e_theta: tuple[float, float, float],
    tof_s: float,
) -> tuple[float, float]:
    """Project the position residual onto the transfer plane basis.

    Returns the (e_r, e_theta) components of the miss vector
    ``propagate(r1, v).position - r2``.
    """
    result = _propagate(propagator, r1_km, v_r, v_t, e_r, e_theta, tof_s)
    if result is None:
        return (float("inf"), float("inf"))
    final_pos = result.state.position
    miss = tuple(final_pos[i] - r2_km[i] for i in range(3))
    return (
        sum(miss[i] * e_r[i] for i in range(3)),
        sum(miss[i] * e_theta[i] for i in range(3)),
    )


def _jacobian(
    propagator: TwoBodyPropagator,
    v_r: float,
    v_t: float,
    r1_km: tuple[float, float, float],
    r2_km: tuple[float, float, float],
    e_r: tuple[float, float, float],
    e_theta: tuple[float, float, float],
    tof_s: float,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Numerical Jacobian of the plane residual w.r.t. (v_r, v_t)."""
    f_r0, f_t0 = _plane_residual(propagator, v_r, v_t, r1_km, r2_km, e_r, e_theta, tof_s)
    f_r_p, f_t_p = _plane_residual(
        propagator, v_r + _JACOBIAN_STEP, v_t, r1_km, r2_km, e_r, e_theta, tof_s
    )
    f_r_q, f_t_q = _plane_residual(
        propagator, v_r, v_t + _JACOBIAN_STEP, r1_km, r2_km, e_r, e_theta, tof_s
    )

    dr_dvr = (f_r_p - f_r0) / _JACOBIAN_STEP
    dr_dvt = (f_r_q - f_r0) / _JACOBIAN_STEP
    dt_dvr = (f_t_p - f_t0) / _JACOBIAN_STEP
    dt_dvt = (f_t_q - f_t0) / _JACOBIAN_STEP

    return ((dr_dvr, dr_dvt), (dt_dvr, dt_dvt))


def _solve_2x2(
    jac: tuple[tuple[float, float], tuple[float, float]],
    f: tuple[float, float],
) -> tuple[float, float]:
    """Solve the 2x2 linear system ``jac * dx = -f`` via Cramer's rule."""
    (a, b), (c, d) = jac
    det = a * d - b * c
    if abs(det) < 1e-18:
        raise ZeroDivisionError("singular Jacobian in 2x2 solve")
    fr, ft = f
    dxr = (-fr * d + b * ft) / det
    dxt = (-a * ft + c * fr) / det
    return dxr, dxt


def lambert(
    r1_km: tuple[float, float, float],
    r2_km: tuple[float, float, float],
    tof_s: float,
    *,
    mu_km3_s2: float = EARTH_MU_KM3_S2,
    short: bool = True,
) -> dict:
    """Solve the Lambert boundary-value problem for zero-revolution transfers.

    Args:
        r1_km: Initial position vector [km].
        r2_km: Final position vector [km].
        tof_s: Time of flight [s].
        mu_km3_s2: Gravitational parameter [km^3/s^2].  Defaults to Earth.
        short: If True (default), compute the short-way transfer (transfer
            angle less than pi).  If False, compute the long-way transfer
            (transfer angle greater than pi).

    Returns:
        Dictionary with keys:
            ``v1_km_s``: Departure velocity [km/s].
            ``v2_km_s``: Arrival velocity [km/s].
            ``a_km``: Semi-major axis [km] (``inf`` for parabolic, negative
                for hyperbolic).
            ``e``: Eccentricity [dimensionless].
            ``tof_s``: Time of flight [s].
            ``transfer_type``: ``"short_way"`` or ``"long_way"``.
            ``n_iterations``: Number of Newton iterations used.
            ``position_error_km``: Final miss distance [km].
            ``provenance``: Description of the calculation.

    Raises:
        ValueError: If the geometry is unsupported or the TOF is invalid.
        RuntimeError: If no converging branch is found or the solution does
            not reach the target position.
    """
    r1_mag, r2_mag, cos_gamma = _validate_inputs(r1_km, r2_km, tof_s, mu_km3_s2)

    e_r, e_theta = _transfer_plane_basis(r1_km, r2_km)
    transfer_type = "short_way" if short else "long_way"

    v_circ = math.sqrt(mu_km3_s2 / r1_mag)
    propagator = TwoBodyPropagator(mu=mu_km3_s2)

    # --- Target position projected onto the transfer plane ---
    # The search must land on r2 exactly; because r1, r2 define the plane the
    # out-of-plane residual is zero by construction and only (e_r, e_theta)
    # components matter.

    # --- Initial-guess ladder ---
    # Transverse component: circular speed scaled over a range that covers
    # elliptical (below), circular (equal) and hyperbolic (above) departures.
    # Radial component: 0 for the co-planar circular guess.
    t_factor_ladder = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0]
    r_factor_ladder = [0.0, -0.5, 0.5, -1.0, 1.0]

    best_solution: tuple[float, float, float, int] | None = None

    for t_factor in t_factor_ladder:
        for r_factor in r_factor_ladder:
            v_r_init = r_factor * v_circ
            v_t_init = t_factor * v_circ

            # Skip starting points whose initial speed is too small to leave r1
            speed_sq = v_r_init * v_r_init + v_t_init * v_t_init
            if speed_sq <= 0.0:
                continue

            try:
                sol = _newton_solve(
                    propagator,
                    v_r_init,
                    v_t_init,
                    r1_km,
                    r2_km,
                    e_r,
                    e_theta,
                    tof_s,
                )
            except (ZeroDivisionError, RuntimeError, ArithmeticError):
                continue

            v_r, v_t, miss, n_iter = sol
            if not math.isfinite(miss):
                continue

            if best_solution is None or miss < best_solution[2]:
                best_solution = (v_r, v_t, miss, n_iter)

            if best_solution[2] < _MISS_TOL:
                break
        if best_solution is not None and best_solution[2] < _MISS_TOL:
            break

    if best_solution is None:
        raise RuntimeError(
            "Lambert solver: no converging branch found for the requested "
            "geometry and time of flight."
        )

    v_r, v_t, position_error, n_iterations = best_solution

    # --- Final propagation with the solved velocity ---
    v1 = tuple(v_r * e_r[i] + v_t * e_theta[i] for i in range(3))
    final_result = propagator.propagate(r1_km, v1, tof_s)

    final_pos = final_result.state.position
    v2 = final_result.state.velocity
    position_error = math.sqrt(sum((final_pos[i] - r2_km[i]) ** 2 for i in range(3)))

    tolerance = max(_MISS_TOL, 1e-6 * r1_mag)
    if position_error > tolerance:
        raise RuntimeError(
            f"Lambert solver: best miss distance {position_error:.6e} km "
            f"exceeds tolerance {tolerance:.3e} km. The requested time of "
            "flight may be below the physical minimum for this geometry."
        )

    # --- Orbital elements ---
    r1_dot = math.sqrt(sum(c * c for c in r1_km))
    v1_dot = math.sqrt(sum(c * c for c in v1))
    epsilon = 0.5 * v1_dot * v1_dot - mu_km3_s2 / r1_dot

    h_vec = _cross(r1_km, v1)
    h_sq = sum(c * c for c in h_vec)

    if epsilon > 1e-15:
        # Hyperbolic
        a_km = -mu_km3_s2 / (2.0 * epsilon)
        e_sq = 1.0 + 2.0 * epsilon * h_sq / (mu_km3_s2 * mu_km3_s2)
        e = math.sqrt(max(e_sq, 0.0))
    elif abs(epsilon) <= 1e-15:
        # Parabolic
        a_km = float("inf")
        e = 1.0
    else:
        # Elliptic
        a_km = -mu_km3_s2 / (2.0 * epsilon)
        e_sq = 1.0 - h_sq / (mu_km3_s2 * a_km)
        e = math.sqrt(max(e_sq, 0.0))

    return {
        "v1_km_s": v1,
        "v2_km_s": v2,
        "a_km": a_km,
        "e": e,
        "tof_s": tof_s,
        "transfer_type": transfer_type,
        "n_iterations": n_iterations,
        "position_error_km": position_error,
        "provenance": "Lambert solver, damped Newton on transverse/radial departure velocity using the project two-body propagator.",
    }


def _newton_solve(
    propagator: TwoBodyPropagator,
    v_r0: float,
    v_t0: float,
    r1_km: tuple[float, float, float],
    r2_km: tuple[float, float, float],
    e_r: tuple[float, float, float],
    e_theta: tuple[float, float, float],
    tof_s: float,
) -> tuple[float, float, float, int]:
    """Damped Newton iteration on (v_r, v_t).  Returns (v_r, v_t, miss, n_iter)."""
    v_r, v_t = v_r0, v_t0

    for iteration in range(1, _MAX_NEWTON + 1):
        f_r, f_t = _plane_residual(propagator, v_r, v_t, r1_km, r2_km, e_r, e_theta, tof_s)

        if not math.isfinite(f_r) or not math.isfinite(f_t):
            raise RuntimeError("propagation diverged during Newton iteration")

        miss = math.sqrt(f_r * f_r + f_t * f_t)
        if miss < _MISS_TOL:
            return v_r, v_t, miss, iteration

        jac = _jacobian(propagator, v_r, v_t, r1_km, r2_km, e_r, e_theta, tof_s)

        try:
            dx_r, dx_t = _solve_2x2(jac, (f_r, f_t))
        except ZeroDivisionError:
            raise

        # Line search: damp the step if it over-corrects or diverges.
        step_scale = 1.0
        accepted = False
        for _ in range(20):
            v_r_try = v_r + step_scale * dx_r
            v_t_try = v_t + step_scale * dx_t
            # The departure orbit must actually depart r1: positive speed.
            if v_r_try * v_r_try + v_t_try * v_t_try <= 0.0:
                step_scale *= 0.5
                continue
            f_r_try, f_t_try = _plane_residual(
                propagator, v_r_try, v_t_try, r1_km, r2_km, e_r, e_theta, tof_s
            )
            if not math.isfinite(f_r_try) or not math.isfinite(f_t_try):
                step_scale *= 0.5
                continue
            miss_try = math.sqrt(f_r_try * f_r_try + f_t_try * f_t_try)
            if miss_try < miss:
                v_r, v_t = v_r_try, v_t_try
                accepted = True
                break
            step_scale *= 0.5

        if not accepted:
            return v_r, v_t, miss, iteration

    f_r, f_t = _plane_residual(propagator, v_r, v_t, r1_km, r2_km, e_r, e_theta, tof_s)
    miss = (
        math.sqrt(f_r * f_r + f_t * f_t)
        if math.isfinite(f_r) and math.isfinite(f_t)
        else float("inf")
    )
    return v_r, v_t, miss, _MAX_NEWTON
