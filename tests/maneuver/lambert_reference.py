"""Independent Lambert reference from closed-form conic geometry.

This module is test-only.  It builds a two-body conic from its orbital
elements, evaluates the Cartesian position and velocity at a true anomaly,
and computes the time of flight between two true anomalies with Kepler's
equation.  It uses neither the OrbitOps Lambert solver nor the OrbitOps
propagator, so it is a genuinely independent reference for the interaction
between position, velocity and flight time.

Conventions:
- Angles in radians; lengths in km; speeds in km/s.
- The rotation from the perifocal frame to the inertial frame is
  ``Rz(raan) Rx(inc) Rz(argp)``.
- For elliptic orbits the flight time is the forward (prograde) Kepler time
  between the two true anomalies, wrapped forward through at most one
  revolution.  For hyperbolic orbits the branch is the single forward arc.
"""

from __future__ import annotations

import math


def _rotate(vec, inc, raan, argp):
    """Rotate a perifocal vector into the inertial frame: Rz(raan)Rx(inc)Rz(argp)."""
    ci, si = math.cos(inc), math.sin(inc)
    cO, sO = math.cos(raan), math.sin(raan)
    cw, sw = math.cos(argp), math.sin(argp)
    # Rz(argp)
    x1 = cw * vec[0] - sw * vec[1]
    y1 = sw * vec[0] + cw * vec[1]
    z1 = vec[2]
    # Rx(inc)
    x2, y2, z2 = x1, ci * y1 - si * z1, si * y1 + ci * z1
    # Rz(raan)
    return (cO * x2 - sO * y2, sO * x2 + cO * y2, z2)


def conic_state(a, e, inc, raan, argp, nu, mu):
    """Return (r_vec, v_vec) on a conic at true anomaly ``nu``.

    ``a`` is the semi-major axis (negative for hyperbolic), ``e`` the
    eccentricity, ``mu`` the gravitational parameter.
    """
    p = a * (1.0 - e * e)
    denom = 1.0 + e * math.cos(nu)
    if denom <= 0.0:
        raise ValueError("true anomaly is outside the conic's physical range.")
    r = p / denom
    r_pf = (r * math.cos(nu), r * math.sin(nu), 0.0)
    scale = math.sqrt(mu / p)
    v_pf = (-scale * math.sin(nu), scale * (e + math.cos(nu)), 0.0)
    return (
        _rotate(r_pf, inc, raan, argp),
        _rotate(v_pf, inc, raan, argp),
    )


def time_of_flight(a, e, nu1, nu2, mu):
    """Forward flight time between true anomalies ``nu1`` and ``nu2``.

    Supports elliptic (``e < 1``) and hyperbolic (``e > 1``) conics.  The arc
    must be a zero-revolution forward arc (``0 < nu2 - nu1 < 2*pi``).
    """
    if e < 1.0:
        n = math.sqrt(mu / a**3)

        def mean(nu):
            E = 2.0 * math.atan2(
                math.sqrt(1.0 - e) * math.sin(nu / 2.0),
                math.sqrt(1.0 + e) * math.cos(nu / 2.0),
            )
            return E - e * math.sin(E)

        dm = mean(nu2) - mean(nu1)
        if dm < 0.0:
            dm += 2.0 * math.pi
        return dm / n

    if e > 1.0:
        n = math.sqrt(mu / (-a) ** 3)

        def mean(nu):
            H = 2.0 * math.atanh(math.sqrt((e - 1.0) / (e + 1.0)) * math.tan(nu / 2.0))
            return e * math.sinh(H) - H

        return (mean(nu2) - mean(nu1)) / n

    raise ValueError("parabolic conics are not supported by this reference.")


def reference_case(a, e, inc, raan, argp, nu1, nu2, mu):
    """Return a complete independent Lambert case.

    Returns a dict with ``r1``, ``r2``, ``tof``, ``v1``, ``v2`` and the
    forward true-anomaly sweep (``dnu``).  ``short`` is True when the sweep is
    below 180 degrees.
    """
    r1, v1 = conic_state(a, e, inc, raan, argp, nu1, mu)
    r2, v2 = conic_state(a, e, inc, raan, argp, nu2, mu)
    tof = time_of_flight(a, e, nu1, nu2, mu)
    dnu = nu2 - nu1
    return {
        "r1": r1,
        "r2": r2,
        "v1": v1,
        "v2": v2,
        "tof": tof,
        "dnu": dnu,
        "short": dnu < math.pi,
    }
