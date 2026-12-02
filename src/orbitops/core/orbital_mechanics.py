"""Classical Orbital Elements from Cartesian state vectors.

Implements the inverse transformation: abstract inertial state vector -> COE.

Conventions:
- All angles in radians, normalized to [0, 2*pi) when defined.
- Undefined classical elements (circular / equatorial singularities) are
  represented as None rather than assigned an arbitrary angle.
- Auxiliary angular quantities are preserved across singularities so the
  original Cartesian state can be reconstructed:
    * circular inclined   -> argument of latitude  (arg_lat)
    * eccentric equatorial -> longitude of periapsis (lon_periapsis)
    * circular equatorial  -> true longitude        (true_lon)
- Unit convention: position [km], velocity [km/s], time [s],
  gravitational parameter [km^3/s^2], angles [rad].
- The Cartesian frame is an abstract right-handed inertial frame; binding
  to GCRS/J2000 or TEME is deferred to Phase 1B.

A bound elliptic orbit is required: specific mechanical energy < 0 and
resulting semi-major axis > 0, eccentricity 0 <= e < 1.
"""

from __future__ import annotations

import math

from .constants import EARTH_MU_KM3_S2
from .orbital_elements import OrbitalElements, _is_zero, _normalize_angle
from .state_vectors import StateVector, cross_product, dot_product, state_vector_magnitude

__all__ = ["state_vector_to_coe"]

# Numerical tolerances for detecting orbital-element singularities.
# Values below these thresholds are treated as the corresponding singular case
# (circular / equatorial) rather than computing a numerically meaningless angle.
_ECC_CIRCULAR_TOL: float = 1e-10
_NODE_EQUATORIAL_TOL: float = 1e-10


def _atan2_0_2pi(y: float, x: float) -> float:
    """Return atan2(y, x) normalized to the interval [0, 2*pi)."""
    return _normalize_angle(math.atan2(y, x))


def state_vector_to_coe(
    state: StateVector,
    mu: float = EARTH_MU_KM3_S2,
) -> OrbitalElements:
    """Convert a state vector in the abstract inertial frame to Classical Orbital Elements.

    Handles the standard orbital-element singularities:
    - Circular orbits (e = 0): argument of periapsis and true anomaly are
      undefined (None); argument of latitude is preserved.
    - Equatorial orbits (i = 0 or pi): right ascension of the ascending node
      is undefined (None); longitude of periapsis (eccentric) or true
      longitude (circular) is preserved.
    - Circular equatorial orbits: raan, argp, and nu are all undefined;
      true longitude is preserved.

    Args:
        state: StateVector (position [km], velocity [km/s]) in the abstract
            right-handed inertial frame.
        mu: Earth gravitational parameter [km^3/s^2].

    Returns:
        OrbitalElements with undefined classical elements set to None and
        the applicable auxiliary angular quantity populated.

    Raises:
        ValueError: If the state is invalid (zero position, zero velocity,
            unbound trajectory, or eccentricity outside [0, 1)).
    """
    r_vec = state.position
    v_vec = state.velocity

    r_mag = state_vector_magnitude(r_vec)
    v_mag = state_vector_magnitude(v_vec)

    if r_mag <= 0.0:
        raise ValueError("Position magnitude must be positive.")
    if v_mag <= 0.0:
        raise ValueError("Velocity magnitude must be positive.")

    # Specific angular momentum vector h = r x v
    h_vec = cross_product(r_vec, v_vec)
    h_mag = state_vector_magnitude(h_vec)
    if h_mag <= 0.0:
        raise ValueError("Angular momentum magnitude must be positive (non-degenerate orbit).")
    h_hat = (h_vec[0] / h_mag, h_vec[1] / h_mag, h_vec[2] / h_mag)

    # Eccentricity vector
    # e_vec = (1/mu) * ((v^2 - mu/r) * r - (r . v) * v)
    r_dot_v = dot_product(r_vec, v_vec)
    v_sq = v_mag * v_mag
    factor = (v_sq - mu / r_mag) / mu
    e_vec = (
        factor * r_vec[0] - (r_dot_v / mu) * v_vec[0],
        factor * r_vec[1] - (r_dot_v / mu) * v_vec[1],
        factor * r_vec[2] - (r_dot_v / mu) * v_vec[2],
    )
    e_mag = state_vector_magnitude(e_vec)

    # Semi-major axis from specific orbital energy
    # epsilon = 0.5 v^2 - mu/r ; a = -mu / (2 epsilon)
    energy = 0.5 * v_sq - mu / r_mag
    if energy >= 0.0:
        raise ValueError(
            f"Trajectory is not bound (specific energy {energy} >= 0). "
            "Bound elliptic orbits require energy < 0."
        )
    a_km = -mu / (2.0 * energy)
    if a_km <= 0.0:
        raise ValueError("Computed semi-major axis is not positive.")

    if not (0.0 <= e_mag < 1.0):
        raise ValueError(f"Computed eccentricity {e_mag} is outside [0, 1) for a bound orbit.")

    # ------------------------------------------------------------------
    # Inclination: numerically stable atan2 form.
    # i = atan2(sqrt(h_x^2 + h_y^2), h_z)  ->  [0, pi]
    # This avoids the loss of relative precision of acos(h_z/h) near
    # i = 0 and i = pi.
    # ------------------------------------------------------------------
    h_xy = math.sqrt(h_vec[0] ** 2 + h_vec[1] ** 2)
    inc = math.atan2(h_xy, h_vec[2])

    # Node vector N = k x h ; N points toward the ascending node.
    n_vec = (-h_vec[1], h_vec[0], 0.0)
    n_mag = state_vector_magnitude(n_vec)

    is_circular = _is_zero(e_mag, _ECC_CIRCULAR_TOL)
    is_equatorial = _is_zero(n_mag, _NODE_EQUATORIAL_TOL)

    # ------------------------------------------------------------------
    # Right ascension of ascending node (undefined for equatorial orbits).
    # raan = atan2(n_y, n_x) normalized to [0, 2*pi).
    # ------------------------------------------------------------------
    raan: float | None = None
    if not is_equatorial:
        n_hat = (n_vec[0] / n_mag, n_vec[1] / n_mag, 0.0)
        raan = _atan2_0_2pi(n_hat[1], n_hat[0])

    # ------------------------------------------------------------------
    # Argument of periapsis, true anomaly (undefined for circular orbits).
    # Use atan2 formulations for correct quadrant handling.
    # ------------------------------------------------------------------
    argp: float | None = None
    nu: float | None = None
    if not is_circular:
        e_hat = (e_vec[0] / e_mag, e_vec[1] / e_mag, e_vec[2] / e_mag)

        # True anomaly: angle from periapsis to position vector.
        # cos(nu) = e_hat . r_hat ; sin(nu) = ((e x r) . h_hat) / (|e||r|)
        r_hat = (r_vec[0] / r_mag, r_vec[1] / r_mag, r_vec[2] / r_mag)
        cos_nu = dot_product(e_hat, r_hat)
        sin_nu = dot_product(cross_product(e_vec, r_vec), h_hat) / (e_mag * r_mag)
        nu = _atan2_0_2pi(sin_nu, cos_nu)

        if not is_equatorial:
            # Argument of periapsis: angle from ascending node to periapsis.
            # cos(argp) = n_hat . e_hat ;
            # sin(argp) = ((n x e) . h_hat) / (|n||e|)
            cos_argp = dot_product(n_hat, e_hat)
            sin_argp = dot_product(cross_product(n_vec, e_vec), h_hat) / (n_mag * e_mag)
            argp = _atan2_0_2pi(sin_argp, cos_argp)

    # ------------------------------------------------------------------
    # Auxiliary angular quantities preserved across singularities.
    # These let the original Cartesian state be reconstructed together with
    # the defined classical elements.
    # ------------------------------------------------------------------
    arg_lat: float | None = None
    lon_periapsis: float | None = None
    true_lon: float | None = None

    if is_circular and not is_equatorial:
        # Circular inclined: argument of latitude u = omega + nu.
        # Angle from ascending node to position vector in the orbital plane.
        r_hat = (r_vec[0] / r_mag, r_vec[1] / r_mag, r_vec[2] / r_mag)
        n_hat = (n_vec[0] / n_mag, n_vec[1] / n_mag, 0.0)
        cos_u = dot_product(n_hat, r_hat)
        sin_u = dot_product(cross_product(n_vec, r_vec), h_hat) / (n_mag * r_mag)
        arg_lat = _atan2_0_2pi(sin_u, cos_u)

    if not is_circular and is_equatorial:
        # Eccentric equatorial: longitude of periapsis varpi.
        # Convention: angle of the eccentricity vector (periapsis direction)
        # from the +x reference axis, measured counterclockwise about +z,
        # normalised to [0, 2*pi). Applies to both prograde (i = 0) and
        # retrograde (i = pi) equatorial orbits.
        lon_periapsis = _atan2_0_2pi(e_vec[1], e_vec[0])

    if is_circular and is_equatorial:
        # Circular equatorial: true longitude ell.
        # Angle of the position vector from the +x reference axis,
        # measured counterclockwise about +z, normalised to [0, 2*pi).
        true_lon = _atan2_0_2pi(r_vec[1], r_vec[0])

    return OrbitalElements(
        a=a_km,
        e=e_mag,
        i=inc,
        raan=raan,
        argp=argp,
        nu=nu,
        arg_lat=arg_lat,
        lon_periapsis=lon_periapsis,
        true_lon=true_lon,
    )
