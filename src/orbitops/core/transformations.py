"""Coordinate transformations between perifocal and inertial frames.

Conventions:
- All angles in radians.
- The perifocal (PQW) frame has its P-axis toward periapsis, Q-axis 90 deg
  ahead of periapsis in the orbital plane, and W-axis normal to the orbital
  plane completing a right-handed triad.
- The rotation from perifocal to inertial (abstract right-handed inertial
  frame) uses the standard 3-1-3 Euler sequence: RAAN (Omega) about Z,
  inclination (i) about the new X, argument of periapsis (omega) about the
  new Z.
"""

from __future__ import annotations

import math

import numpy as np

from .constants import EARTH_MU_KM3_S2
from .state_vectors import StateVector, cross_product

__all__ = [
    "perifocal_to_inertial_matrix",
    "coe_to_state_vector",
    "specific_angular_momentum",
    "specific_orbital_energy",
]


def perifocal_to_inertial_matrix(
    raan: float, inc: float, argp: float
) -> tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]:
    """Rotation matrix from perifocal (PQW) to the abstract right-handed
    inertial frame.

    Uses the 3-1-3 Euler sequence (Omega, i, omega). Returns a 3x3 matrix
    as a tuple of rows.

    Args:
        raan: Right ascension of ascending node [rad].
        inc: Inclination [rad].
        argp: Argument of periapsis [rad].

    Returns:
        3x3 rotation matrix Q such that r_inertial = Q @ r_PQW, expressed in
        the abstract right-handed inertial frame.
    """
    cos_o, sin_o = math.cos(raan), math.sin(raan)
    cos_i, sin_i = math.cos(inc), math.sin(inc)
    cos_w, sin_w = math.cos(argp), math.sin(argp)

    return (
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
        (
            sin_w * sin_i,
            cos_w * sin_i,
            cos_i,
        ),
    )


def _rotate(
    matrix: tuple[
        tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]
    ],
    vector: tuple[float, float, float],
) -> tuple[float, float, float]:
    """Multiply a 3x3 matrix (tuple of rows) by a 3-vector."""
    return (
        matrix[0][0] * vector[0] + matrix[0][1] * vector[1] + matrix[0][2] * vector[2],
        matrix[1][0] * vector[0] + matrix[1][1] * vector[1] + matrix[1][2] * vector[2],
        matrix[2][0] * vector[0] + matrix[2][1] * vector[1] + matrix[2][2] * vector[2],
    )


def coe_to_state_vector(
    a_km: float,
    e: float,
    i_rad: float,
    raan_rad: float,
    argp_rad: float,
    nu_rad: float,
) -> StateVector:
    """Convert Classical Orbital Elements to a state vector in the abstract right-handed inertial frame.

    Supports bound elliptic orbits only (0 <= e < 1). Circular (e = 0) and
    equatorial (i = 0 or pi) orbits are mathematically convertible in the
    forward direction because the perifocal frame can still be defined given
    explicit omega and nu; however, per the project convention undefined
    elements are rejected by the caller when they cannot be determined
    uniquely.

    The perifocal position and velocity are:

        r_pqw = r * [cos(nu), sin(nu), 0]
        v_pqw = (mu / h) * [-sin(nu), e + cos(nu), 0]

    where r = a(1 - e^2) / (1 + e cos(nu)) and h = sqrt(mu * a * (1 - e^2)).

    The inertial state is obtained by the perifocal-to-inertial rotation
    Q(Omega, i, omega).

    Args:
        a_km: Semi-major axis [km], must be positive.
        e: Eccentricity [-], 0 <= e < 1.
        i_rad: Inclination [rad], 0 <= i <= pi.
        raan_rad: Right ascension of ascending node [rad].
        argp_rad: Argument of periapsis [rad].
        nu_rad: True anomaly [rad].

    Returns:
        StateVector in the abstract right-handed inertial frame.

    Raises:
        ValueError: If the elements do not describe a bound elliptic orbit.
    """
    if not (0.0 <= e < 1.0):
        raise ValueError(f"Eccentricity must satisfy 0 <= e < 1 for a bound orbit, got {e}.")
    if a_km <= 0.0:
        raise ValueError("Semi-major axis must be positive.")
    if not (0.0 <= i_rad <= math.pi):
        raise ValueError(f"Inclination must satisfy 0 <= i <= pi, got {i_rad}.")

    mu = EARTH_MU_KM3_S2

    # Orbit radius and angular momentum
    r = a_km * (1.0 - e * e) / (1.0 + e * math.cos(nu_rad))
    h = math.sqrt(mu * a_km * (1.0 - e * e))

    # Perifocal position and velocity
    cos_nu = math.cos(nu_rad)
    sin_nu = math.sin(nu_rad)
    r_pqw = np.array([r * cos_nu, r * sin_nu, 0.0], dtype=float)
    v_pqw = (mu / h) * np.array([-sin_nu, e + cos_nu, 0.0], dtype=float)

    # Rotate to inertial frame
    q_matrix = perifocal_to_inertial_matrix(raan_rad, i_rad, argp_rad)
    r_eci = _rotate(q_matrix, tuple(r_pqw.tolist()))
    v_eci = _rotate(q_matrix, tuple(v_pqw.tolist()))

    return StateVector(
        x=r_eci[0],
        y=r_eci[1],
        z=r_eci[2],
        vx=v_eci[0],
        vy=v_eci[1],
        vz=v_eci[2],
    )


def specific_angular_momentum(
    position: tuple[float, float, float],
    velocity: tuple[float, float, float],
) -> tuple[float, float, float]:
    """Specific angular momentum vector h = r x v [km^2/s]."""
    return cross_product(position, velocity)


def specific_orbital_energy(
    position: tuple[float, float, float],
    velocity: tuple[float, float, float],
    mu: float = EARTH_MU_KM3_S2,
) -> float:
    """Specific mechanical energy epsilon = 0.5 * v^2 - mu / r [km^2/s^2]."""
    r = math.sqrt(position[0] ** 2 + position[1] ** 2 + position[2] ** 2)
    v2 = velocity[0] ** 2 + velocity[1] ** 2 + velocity[2] ** 2
    if r <= 0.0:
        raise ValueError("Position magnitude must be positive.")
    return 0.5 * v2 - mu / r
