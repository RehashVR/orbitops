"""Lambert boundary-value solver.

Solves the zero-revolution Lambert boundary-value problem:

    given r1, r2, time of flight ``tof`` and gravitational parameter ``mu``,
    find the departure velocity ``v1`` and arrival velocity ``v2`` of the
    conic that starts at ``r1`` and reaches ``r2`` after ``tof``.

Method
------
The problem is solved in two stages.

1. **Branch-controlled seed (universal variables).**  The transfer angle is
   fixed to ``dnu`` for the short way and ``2*pi - dnu`` for the long way,
   where ``dnu`` is the unsigned angle between ``r1`` and ``r2``.  The
   classical universal-variable (Battin/Vallado) formulation is solved for
   the dimensionless Stumpff argument ``z``.  Restricting the root to
   ``z < 4*pi**2`` selects the zero-revolution solution: multi-revolution
   solutions live at ``z > 4*pi**2`` and are therefore unreachable.  This is
   what gives explicit short/long-way and prograde/retrograde branch control.

2. **Propagator-consistent polish.**  The seed velocity is refined with a
   damped Newton iteration on the two-body position residual evaluated with
   the project universal-variable propagator.  The returned arrival velocity
   and closure error are taken from that same propagation, so the reported
   states are mutually consistent by construction.  The polish also recovers
   full precision in the (ill-conditioned) near-180-degree regime.

Unsupported geometries (raise ``ValueError``):
- Collinear endpoints (angle between ``r1`` and ``r2`` < 1e-12 rad).
- Zero or negative time of flight, non-positive ``mu``, zero positions.

Degenerate geometry (exact 180-degree transfer):
- The transfer plane is undefined; a deterministic plane is chosen and the
  problem is solved by the Newton stage directly.  A long-way request is
  geometrically identical to a short-way request at 180 degrees.

Multi-revolution requests are not offered.  A returned trajectory is checked
by sampling the propagated arc and comparing the swept angle with the
requested transfer angle; a candidate whose arc is longer than one revolution
or sweeps the wrong way is rejected instead of being returned.

References
----------
- R. H. Battin, "An Introduction to the Mathematics and Methods of
  Astrodynamics", universal-variable Lambert formulation.
- D. A. Vallado, "Fundamentals of Astrodynamics and Applications",
  universal-variable Lambert algorithm and short/long-way convention.
- orbitops.core.propagation.TwoBodyPropagator — seed polish and endpoint
  closure.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

from orbitops.core.constants import EARTH_MU_KM3_S2
from orbitops.core.propagation import TwoBodyPropagator

#: Maximum Newton iterations for the propagator polish.
_MAX_NEWTON = 30

#: Newton convergence tolerance on the projected miss distance [km].
_MISS_TOL = 1e-9

#: Endpoint-closure acceptance tolerance [km] (1 mm).
_CLOSURE_TOL_KM = 1e-6

#: Finite-difference step for the numerical Jacobian [km/s].
_JACOBIAN_STEP = 1e-6

#: Minimum angle between position vectors for a well-defined transfer [rad].
_COLLINEAR_ANGLE = 1e-12

#: Distance from 180 degrees below which the transfer is treated as degenerate.
_DEGENERATE_ANGLE = 1e-9

#: Tolerance on the sampled swept angle [rad].
_SWEEP_TOL = 1e-6

#: Samples used to measure the swept angle.
_SWEEP_SAMPLES = 360


def _dot(a, b) -> float:
    return sum(a[i] * b[i] for i in range(3))


def _norm(a) -> float:
    return math.sqrt(sum(c * c for c in a))


def _cross(a, b):
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _stumpff_c(z: float) -> float:
    if z > 1e-8:
        s = math.sqrt(z)
        return (1.0 - math.cos(s)) / z
    if z < -1e-8:
        s = math.sqrt(-z)
        return (math.cosh(s) - 1.0) / (-z)
    return 0.5 - z / 24.0 + z * z / 720.0 - z**3 / 40320.0


def _stumpff_s(z: float) -> float:
    if z > 1e-8:
        s = math.sqrt(z)
        return (s - math.sin(s)) / (s**3)
    if z < -1e-8:
        s = math.sqrt(-z)
        return (math.sinh(s) - s) / (s**3)
    return 1.0 / 6.0 - z / 120.0 + z * z / 5040.0 - z**3 / 362880.0


def _validate_inputs(
    r1_km: tuple[float, float, float],
    r2_km: tuple[float, float, float],
    tof_s: float,
    mu_km3_s2: float = EARTH_MU_KM3_S2,
) -> Tuple[float, float, float]:
    """Validate inputs and return (|r1|, |r2|, cos(angle))."""
    if not math.isfinite(mu_km3_s2) or mu_km3_s2 <= 0.0:
        raise ValueError(f"gravitational parameter must be finite and positive, got {mu_km3_s2}.")
    if not math.isfinite(tof_s) or tof_s <= 0.0:
        raise ValueError(f"time of flight must be finite and positive, got {tof_s}.")
    if len(r1_km) != 3 or len(r2_km) != 3:
        raise ValueError("position vectors must be 3-dimensional.")

    r1_mag = _norm(r1_km)
    r2_mag = _norm(r2_km)
    if r1_mag <= 0.0:
        raise ValueError("initial position vector must be non-zero.")
    if r2_mag <= 0.0:
        raise ValueError("final position vector must be non-zero.")

    cos_gamma = _dot(r1_km, r2_km) / (r1_mag * r2_mag)
    cos_gamma = max(-1.0, min(1.0, cos_gamma))
    if math.acos(cos_gamma) < _COLLINEAR_ANGLE:
        raise ValueError(
            "Lambert solver: initial and final position vectors are collinear. "
            "This geometry is not supported. Provide non-collinear endpoints."
        )
    return r1_mag, r2_mag, cos_gamma


def _transfer_plane_basis(
    r1_km: tuple[float, float, float],
    r2_km: tuple[float, float, float],
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Return orthonormal (e_r, e_theta) in the transfer plane.

    ``e_r`` points from the central body to ``r1``.  ``e_theta`` is the
    normalised component of ``r2`` perpendicular to ``r1``; motion with a
    positive transverse component follows the short way.
    """
    r1_mag = _norm(r1_km)
    e_r = tuple(c / r1_mag for c in r1_km)

    r2_perp = tuple(r2_km[i] - _dot(r1_km, r2_km) / (r1_mag**2) * r1_km[i] for i in range(3))
    r2_perp_mag = _norm(r2_perp)
    if r2_perp_mag > 1e-15:
        e_theta = tuple(c / r2_perp_mag for c in r2_perp)
    else:
        # Antipodal (180-degree) geometry: the plane is undefined.  Choose a
        # deterministic transverse direction so the problem is well-posed.
        helper = (1.0, 0.0, 0.0) if abs(e_r[0]) < 0.9 else (0.0, 1.0, 0.0)
        e_theta = _cross(e_r, helper)
        e_theta_mag = _norm(e_theta)
        e_theta = (
            tuple(c / e_theta_mag for c in e_theta) if e_theta_mag > 1e-15 else (1.0, 0.0, 0.0)
        )

    return e_r, e_theta


def _uv_seed(
    r1_km: tuple[float, float, float],
    r2_km: tuple[float, float, float],
    tof_s: float,
    mu_km3_s2: float,
    short: bool,
) -> Optional[tuple[float, float, float]]:
    """Universal-variable zero-revolution seed velocity.

    Solves the classical Stumpff-argument equation for the requested branch
    and returns the departure velocity, or ``None`` if the geometry is
    degenerate.
    """
    r1_mag = _norm(r1_km)
    r2_mag = _norm(r2_km)
    cos_dnu = _dot(r1_km, r2_km) / (r1_mag * r2_mag)
    cos_dnu = max(-1.0, min(1.0, cos_dnu))
    dnu = math.acos(cos_dnu)
    if not short:
        dnu = 2.0 * math.pi - dnu

    denom = 1.0 - math.cos(dnu)
    if denom < 1e-15:
        return None
    A = math.sin(dnu) * math.sqrt(r1_mag * r2_mag / denom)
    if A == 0.0:
        return None

    def y_of_z(z: float) -> float:
        return r1_mag + r2_mag + A * (z * _stumpff_s(z) - 1.0) / math.sqrt(_stumpff_c(z))

    def tof_of_z(z: float) -> float:
        y = y_of_z(z)
        c = _stumpff_c(z)
        if y <= 0.0 or c <= 0.0:
            return float("nan")
        return ((y / c) ** 1.5 * _stumpff_s(z) + A * math.sqrt(y)) / math.sqrt(mu_km3_s2)

    hi = 4.0 * math.pi**2 * (1.0 - 1e-12)

    if A > 0.0:
        # Lower limit is where y -> 0+ (parabolic boundary for the short way).
        if y_of_z(0.0) > 0.0:
            edge = -4.0 * math.pi**2
            while y_of_z(edge) > 0.0:
                edge *= 2.0
            a, b = edge, 0.0
        else:
            a, b = 0.0, hi
        for _ in range(200):
            m = 0.5 * (a + b)
            if y_of_z(m) > 0.0:
                b = m
            else:
                a = m
        lo = b
        a, b = lo, hi
        for _ in range(200):
            m = 0.5 * (a + b)
            fm = tof_of_z(m)
            if math.isnan(fm) or fm > tof_s:
                b = m
            else:
                a = m
        z = 0.5 * (a + b)
    else:
        b = hi
        a = -4.0 * math.pi**2
        while tof_of_z(a) > tof_s:
            a *= 2.0
        for _ in range(200):
            m = 0.5 * (a + b)
            if tof_of_z(m) < tof_s:
                a = m
            else:
                b = m
        z = 0.5 * (a + b)

    y = y_of_z(z)
    f = 1.0 - y / r1_mag
    g = A * math.sqrt(y / mu_km3_s2)
    if not math.isfinite(g) or abs(g) < 1e-15:
        return None
    return tuple((r2_km[i] - f * r1_km[i]) / g for i in range(3))


def _propagate(
    propagator: TwoBodyPropagator,
    r1_km: tuple[float, float, float],
    v1_km_s: tuple[float, float, float],
    tof_s: float,
):
    try:
        return propagator.propagate(r1_km, v1_km_s, tof_s)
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
    v1 = tuple(v_r * e_r[i] + v_t * e_theta[i] for i in range(3))
    result = _propagate(propagator, r1_km, v1, tof_s)
    if result is None:
        return (float("inf"), float("inf"))
    miss = tuple(result.state.position[i] - r2_km[i] for i in range(3))
    return (_dot(miss, e_r), _dot(miss, e_theta))


def _jacobian(propagator, v_r, v_t, r1_km, r2_km, e_r, e_theta, tof_s):
    f_r0, f_t0 = _plane_residual(propagator, v_r, v_t, r1_km, r2_km, e_r, e_theta, tof_s)
    f_r_p, f_t_p = _plane_residual(
        propagator, v_r + _JACOBIAN_STEP, v_t, r1_km, r2_km, e_r, e_theta, tof_s
    )
    f_r_q, f_t_q = _plane_residual(
        propagator, v_r, v_t + _JACOBIAN_STEP, r1_km, r2_km, e_r, e_theta, tof_s
    )
    return (
        ((f_r_p - f_r0) / _JACOBIAN_STEP, (f_r_q - f_r0) / _JACOBIAN_STEP),
        ((f_t_p - f_t0) / _JACOBIAN_STEP, (f_t_q - f_t0) / _JACOBIAN_STEP),
    )


def _solve_2x2(jac, f) -> tuple[float, float]:
    (a, b), (c, d) = jac
    det = a * d - b * c
    if abs(det) < 1e-18:
        raise ZeroDivisionError("singular Jacobian in 2x2 solve")
    fr, ft = f
    return ((-fr * d + b * ft) / det, (-a * ft + c * fr) / det)


def _newton_polish(
    propagator: TwoBodyPropagator,
    v_r0: float,
    v_t0: float,
    r1_km,
    r2_km,
    e_r,
    e_theta,
    tof_s,
) -> tuple[float, float, float, int]:
    """Damped Newton on (v_r, v_t). Returns (v_r, v_t, miss, iterations)."""
    v_r, v_t = v_r0, v_t0
    miss = float("inf")

    for iteration in range(1, _MAX_NEWTON + 1):
        f_r, f_t = _plane_residual(propagator, v_r, v_t, r1_km, r2_km, e_r, e_theta, tof_s)
        if not (math.isfinite(f_r) and math.isfinite(f_t)):
            raise RuntimeError("propagation diverged during Newton iteration")
        miss = math.hypot(f_r, f_t)
        if miss < _MISS_TOL:
            return v_r, v_t, miss, iteration

        dx_r, dx_t = _solve_2x2(
            _jacobian(propagator, v_r, v_t, r1_km, r2_km, e_r, e_theta, tof_s), (f_r, f_t)
        )

        step_scale = 1.0
        accepted = False
        for _ in range(20):
            v_r_try = v_r + step_scale * dx_r
            v_t_try = v_t + step_scale * dx_t
            if v_r_try * v_r_try + v_t_try * v_t_try <= 0.0:
                step_scale *= 0.5
                continue
            f_r_try, f_t_try = _plane_residual(
                propagator, v_r_try, v_t_try, r1_km, r2_km, e_r, e_theta, tof_s
            )
            if not (math.isfinite(f_r_try) and math.isfinite(f_t_try)):
                step_scale *= 0.5
                continue
            if math.hypot(f_r_try, f_t_try) < miss:
                v_r, v_t = v_r_try, v_t_try
                accepted = True
                break
            step_scale *= 0.5

        if not accepted:
            return v_r, v_t, miss, iteration

    f_r, f_t = _plane_residual(propagator, v_r, v_t, r1_km, r2_km, e_r, e_theta, tof_s)
    miss = math.hypot(f_r, f_t) if math.isfinite(f_r) and math.isfinite(f_t) else float("inf")
    return v_r, v_t, miss, _MAX_NEWTON


def _swept_angle(
    propagator: TwoBodyPropagator,
    r1_km: tuple[float, float, float],
    v1_km_s: tuple[float, float, float],
    tof_s: float,
    reference_normal: tuple[float, float, float],
) -> Optional[float]:
    """Signed angle swept by the propagated trajectory about ``reference_normal``.

    Samples the propagated arc and sums the signed angular increments.  For a
    zero-revolution transfer the magnitude is below ``2*pi``; extra
    revolutions and reversed arcs are visible immediately.
    """
    previous = r1_km
    total = 0.0
    for k in range(1, _SWEEP_SAMPLES + 1):
        result = _propagate(propagator, r1_km, v1_km_s, tof_s * k / _SWEEP_SAMPLES)
        if result is None:
            return None
        position = result.state.position
        total += math.atan2(
            _dot(_cross(previous, position), reference_normal), _dot(previous, position)
        )
        previous = position
    return total


def _orbital_elements(r1_km, v1_km_s, mu_km3_s2) -> tuple[float, float]:
    """Return (a_km, e) from the departure state."""
    r1_mag = _norm(r1_km)
    v1_sq = _dot(v1_km_s, v1_km_s)
    energy = 0.5 * v1_sq - mu_km3_s2 / r1_mag
    h_sq = _dot(_cross(r1_km, v1_km_s), _cross(r1_km, v1_km_s))

    if energy > 1e-15:  # hyperbolic
        a_km = -mu_km3_s2 / (2.0 * energy)
        e = math.sqrt(max(0.0, 1.0 + 2.0 * energy * h_sq / (mu_km3_s2 * mu_km3_s2)))
    elif abs(energy) <= 1e-15:  # parabolic
        a_km = float("inf")
        e = 1.0
    else:  # elliptic
        a_km = -mu_km3_s2 / (2.0 * energy)
        e = math.sqrt(max(0.0, 1.0 - h_sq / (mu_km3_s2 * a_km)))
    return a_km, e


def lambert(
    r1_km: tuple[float, float, float],
    r2_km: tuple[float, float, float],
    tof_s: float,
    *,
    mu_km3_s2: float = EARTH_MU_KM3_S2,
    short: bool = True,
) -> dict:
    """Solve the zero-revolution Lambert boundary-value problem.

    Args:
        r1_km: Initial position vector [km].
        r2_km: Final position vector [km].
        tof_s: Time of flight [s].
        mu_km3_s2: Gravitational parameter [km^3/s^2]. Defaults to Earth.
        short: If True, follow the short way (transfer angle < pi). If False,
            follow the long way (transfer angle > pi).

    Returns:
        Dictionary with keys:
            ``v1_km_s``: Departure velocity [km/s].
            ``v2_km_s``: Arrival velocity [km/s].
            ``a_km``: Semi-major axis [km] (``inf`` parabolic, negative
                hyperbolic).
            ``e``: Eccentricity [dimensionless].
            ``tof_s``: Time of flight [s].
            ``transfer_type``: ``"short_way"`` or ``"long_way"``.
            ``swept_angle_rad``: Signed arc swept about the short-way normal
                (positive short way, negative long way).
            ``n_iterations``: Newton polish iterations used.
            ``position_error_km``: Endpoint closure error [km].
            ``provenance``: Description of the calculation.

    Raises:
        ValueError: Invalid inputs or unsupported geometry.
        RuntimeError: No zero-revolution branch satisfying the requested arc
            and time of flight could be found.
    """
    r1_mag, r2_mag, cos_gamma = _validate_inputs(r1_km, r2_km, tof_s, mu_km3_s2)

    transfer_type = "short_way" if short else "long_way"
    dnu = math.acos(cos_gamma)
    e_r, e_theta = _transfer_plane_basis(r1_km, r2_km)
    reference_normal = _cross(e_r, e_theta)

    # Expected signed sweep about the short-way normal.
    expected_sweep = dnu if short else -(2.0 * math.pi - dnu)
    # At 180 degrees the short and long arcs coincide; accept either sign.
    degenerate = (math.pi - dnu) < _DEGENERATE_ANGLE

    propagator = TwoBodyPropagator(mu=mu_km3_s2)

    # --- Candidate departure velocities, best (smallest closure) first ---
    candidates: list[tuple[float, tuple[float, float, float], int]] = []

    seed = None
    if not degenerate:
        try:
            seed = _uv_seed(r1_km, r2_km, tof_s, mu_km3_s2, short)
        except (ArithmeticError, ValueError):
            seed = None
    if seed is not None:
        v_r0 = _dot(seed, e_r)
        v_t0 = _dot(seed, e_theta)
        try:
            v_r, v_t, miss, iterations = _newton_polish(
                propagator, v_r0, v_t0, r1_km, r2_km, e_r, e_theta, tof_s
            )
            if math.isfinite(miss) and miss < _CLOSURE_TOL_KM:
                candidates.append(
                    (miss, tuple(v_r * e_r[i] + v_t * e_theta[i] for i in range(3)), iterations)
                )
        except (ZeroDivisionError, RuntimeError, ArithmeticError):
            pass

    # --- Fallback ladder (also the primary path for the 180-degree case) ---
    if not candidates:
        v_circ = math.sqrt(mu_km3_s2 / r1_mag)
        for t_sign in (1.0,) if short else (-1.0,):
            for t_factor in [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0]:
                for r_factor in [0.0, -0.5, 0.5, -1.0, 1.0]:
                    v_r0 = r_factor * v_circ
                    v_t0 = t_sign * t_factor * v_circ
                    try:
                        v_r, v_t, miss, iterations = _newton_polish(
                            propagator, v_r0, v_t0, r1_km, r2_km, e_r, e_theta, tof_s
                        )
                    except (ZeroDivisionError, RuntimeError, ArithmeticError):
                        continue
                    if math.isfinite(miss):
                        candidates.append(
                            (
                                miss,
                                tuple(v_r * e_r[i] + v_t * e_theta[i] for i in range(3)),
                                iterations,
                            )
                        )

    if not candidates:
        raise RuntimeError(
            "Lambert solver: no converging branch found for the requested "
            "geometry and time of flight."
        )

    # --- Accept the first candidate whose arc matches the requested branch ---
    candidates.sort(key=lambda item: item[0])
    chosen = None
    best_closure = candidates[0][0]
    for _closure, v1, iterations in candidates:
        result = _propagate(propagator, r1_km, v1, tof_s)
        if result is None:
            continue
        position_error = _norm(tuple(result.state.position[i] - r2_km[i] for i in range(3)))
        if position_error > _CLOSURE_TOL_KM:
            continue
        sweep = _swept_angle(propagator, r1_km, v1, tof_s, reference_normal)
        if sweep is None:
            continue
        if abs(sweep) >= 2.0 * math.pi + _SWEEP_TOL:
            continue
        if degenerate:
            if abs(abs(sweep) - math.pi) > _SWEEP_TOL:
                continue
        elif abs(sweep - expected_sweep) > _SWEEP_TOL:
            continue
        chosen = (v1, result, position_error, iterations, sweep)
        break

    if chosen is None:
        raise RuntimeError(
            "Lambert solver: the converged solution does not follow the "
            f"requested {transfer_type} zero-revolution arc (best closure "
            f"{best_closure:.3e} km). The requested geometry/time of flight "
            "may admit only a multi-revolution transfer."
        )

    v1, result, position_error, n_iterations, sweep = chosen
    v2 = result.state.velocity
    a_km, e = _orbital_elements(r1_km, v1, mu_km3_s2)

    return {
        "v1_km_s": v1,
        "v2_km_s": v2,
        "a_km": a_km,
        "e": e,
        "tof_s": tof_s,
        "transfer_type": transfer_type,
        "swept_angle_rad": sweep,
        "n_iterations": n_iterations,
        "position_error_km": position_error,
        "provenance": (
            "Zero-revolution Lambert: universal-variable seed "
            "(short/long-way branch fixed by transfer angle) refined with a "
            "damped Newton iteration on the project two-body propagator; "
            "transfer arc verified by sampled sweep."
        ),
    }
