"""Cartesian state vectors in an abstract right-handed inertial frame.

Conventions:
- Position ``r`` and velocity ``v`` are 3-component vectors in kilometres
  (km) and kilometres per second (km/s), respectively.
- The frame is an abstract right-handed inertial frame. Binding to a
  specific realization (GCRS/J2000, TEME, etc.) is deferred to Phase 1B;
  Phase 1A does not implement GCRS, ECEF, ITRS, or geodetic transformations.
- All components are stored as floats; NaN or infinite values are invalid.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .constants import EARTH_RADIUS_EQUATORIAL_KM

__all__ = ["StateVector", "state_vector_magnitude"]


@dataclass(frozen=True)
class StateVector:
    """Cartesian state vector in an abstract right-handed inertial frame.

    Attributes:
        x, y, z: Position components [km].
        vx, vy, vz: Velocity components [km/s].
    """

    x: float
    y: float
    z: float
    vx: float
    vy: float
    vz: float

    def __post_init__(self) -> None:
        for name, value in (
            ("x", self.x),
            ("y", self.y),
            ("z", self.z),
            ("vx", self.vx),
            ("vy", self.vy),
            ("vz", self.vz),
        ):
            if not math.isfinite(value):
                raise ValueError(f"State vector component '{name}' must be finite, got {value}.")

    @property
    def position(self) -> tuple[float, float, float]:
        return (self.x, self.y, self.z)

    @property
    def velocity(self) -> tuple[float, float, float]:
        return (self.vx, self.vy, self.vz)

    def altitude_km(self) -> float:
        """Altitude above the Earth equatorial radius, in km."""
        r = state_vector_magnitude(self.position)
        return r - EARTH_RADIUS_EQUATORIAL_KM


def state_vector_magnitude(vector: tuple[float, float, float]) -> float:
    """Euclidean norm of a 3-component vector."""
    x, y, z = vector
    return math.sqrt(x * x + y * y + z * z)


def dot_product(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    """Dot product of two 3-component vectors."""
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def cross_product(
    a: tuple[float, float, float], b: tuple[float, float, float]
) -> tuple[float, float, float]:
    """Cross product of two 3-component vectors."""
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )
