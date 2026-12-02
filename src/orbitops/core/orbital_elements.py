"""Classical Orbital Elements (COE) data model and validation.

Conventions:
- Angles are stored and returned in **radians** internally, normalized to
  [0, 2*pi) when defined.
- Semi-major axis ``a`` in kilometres (km).
- Eccentricity ``e`` dimensionless, ``0 <= e < 1`` for bound elliptic orbits.
- Inclination ``i`` in radians, ``0 <= i <= pi``.
- Right ascension of ascending node ``Omega`` in radians, ``[0, 2*pi)``.
- Argument of periapsis ``omega`` in radians, ``[0, 2*pi)``.
- True anomaly ``nu`` in radians, ``[0, 2*pi)``.

Unit convention (project-wide):
- Position: kilometres (km)
- Velocity: kilometres per second (km/s)
- Time: seconds (s)
- Gravitational parameter: kilometres cubed per second squared (km^3/s^2)
- Angles: radians (rad)

Explicit conversions are required when interfacing with SI-based
engineering modules or external tools.

Undefined classical elements:
- For circular orbits (e = 0), argument of periapsis ``omega`` and true
  anomaly ``nu`` are undefined. The ascending node is also undefined for
  equatorial orbits (i = 0 or pi), which makes ``Omega`` undefined.
- Undefined elements are represented explicitly as ``None`` rather than
  being assigned an arbitrary angle, to avoid silently producing
  physically meaningless results.

Auxiliary angular quantities (preserved across singularities):
- ``arg_lat``: argument of latitude u = omega + nu [rad], [0, 2*pi).
    Defined for circular, non-equatorial orbits (e = 0, i notin {0, pi}).
- ``lon_periapsis``: longitude of periapsis varpi [rad], [0, 2*pi).
    Defined for eccentric equatorial orbits (e > 0, i in {0, pi}).
- ``true_lon``: true longitude ell [rad], [0, 2*pi).
    Defined for circular equatorial orbits (e = 0, i in {0, pi}).

Classical elements that are mathematically undefined remain ``None``.
The auxiliary fields carry just enough information to reconstruct the
original Cartesian state together with the defined classical elements.
No arbitrary angles are silently substituted for undefined elements.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .constants import EARTH_MU_KM3_S2 as EARTH_MU

TWO_PI: float = 2.0 * math.pi

# Tolerance for treating a value as zero (circular / equatorial singularities)
_ZERO_TOL: float = 1e-12


def _normalize_angle(value: float) -> float:
    """Normalize an angle in radians to the interval [0, 2*pi).

    Values within machine epsilon of 2*pi are snapped back to 0.0 so that
    the branch cut at 0 / 2*pi does not produce a spurious 2*pi result.
    """
    normalized = value % TWO_PI
    if abs(normalized - TWO_PI) <= 1e-12 * max(1.0, abs(TWO_PI)):
        return 0.0
    return normalized


def _is_zero(value: float, tol: float = _ZERO_TOL) -> bool:
    return abs(value) <= tol


@dataclass(frozen=True)
class OrbitalElements:
    """Classical Orbital Elements with singularity-safe auxiliaries.

    Attributes:
        a: Semi-major axis [km], must be positive for bound orbits.
        e: Eccentricity [-], 0 <= e < 1 for bound elliptic orbits.
        i: Inclination [rad], 0 <= i <= pi.
        raan: Right ascension of ascending node [rad], [0, 2*pi).
              None for equatorial orbits (undefined).
        argp: Argument of periapsis [rad], [0, 2*pi).
              None for circular orbits (undefined).
        nu: True anomaly [rad], [0, 2*pi).
            None for circular orbits (undefined).
        arg_lat: Argument of latitude u = omega + nu [rad], [0, 2*pi).
                 None unless the orbit is circular and non-equatorial.
        lon_periapsis: Longitude of periapsis varpi [rad], [0, 2*pi).
                       None unless the orbit is eccentric and equatorial.
        true_lon: True longitude ell [rad], [0, 2*pi).
                  None unless the orbit is circular and equatorial.
    """

    a: float
    e: float
    i: float
    raan: float | None
    argp: float | None
    nu: float | None
    arg_lat: float | None = None
    lon_periapsis: float | None = None
    true_lon: float | None = None

    def __post_init__(self) -> None:
        if not math.isfinite(self.a):
            raise ValueError("Semi-major axis 'a' must be finite.")
        if self.a <= 0.0:
            raise ValueError(
                f"Semi-major axis 'a' must be positive for a bound orbit, got {self.a}."
            )
        if not math.isfinite(self.e):
            raise ValueError("Eccentricity 'e' must be finite.")
        if not (0.0 <= self.e < 1.0):
            raise ValueError(
                f"Eccentricity 'e' must satisfy 0 <= e < 1 for a bound orbit, got {self.e}."
            )
        if not math.isfinite(self.i):
            raise ValueError("Inclination 'i' must be finite.")
        if not (0.0 <= self.i <= math.pi):
            raise ValueError(f"Inclination 'i' must satisfy 0 <= i <= pi, got {self.i}.")

        # Normalize any provided angles to [0, 2*pi)
        if self.raan is not None:
            object.__setattr__(self, "raan", _normalize_angle(self.raan))
        if self.argp is not None:
            object.__setattr__(self, "argp", _normalize_angle(self.argp))
        if self.nu is not None:
            object.__setattr__(self, "nu", _normalize_angle(self.nu))
        if self.arg_lat is not None:
            object.__setattr__(self, "arg_lat", _normalize_angle(self.arg_lat))
        if self.lon_periapsis is not None:
            object.__setattr__(self, "lon_periapsis", _normalize_angle(self.lon_periapsis))
        if self.true_lon is not None:
            object.__setattr__(self, "true_lon", _normalize_angle(self.true_lon))

    @property
    def is_circular(self) -> bool:
        return _is_zero(self.e)

    @property
    def is_equatorial(self) -> bool:
        return _is_zero(self.i) or _is_zero(self.i - math.pi)


def orbital_period_seconds(a_km: float) -> float:
    """Orbital period from Kepler's third law, in seconds.

    Args:
        a_km: Semi-major axis in kilometres.

    Returns:
        Period in seconds.
    """
    if not math.isfinite(a_km):
        raise ValueError("Semi-major axis must be finite.")
    if a_km <= 0.0:
        raise ValueError("Semi-major axis must be positive.")
    return 2.0 * math.pi * math.sqrt(a_km**3 / EARTH_MU)


__all__ = [
    "OrbitalElements",
    "orbital_period_seconds",
    "TWO_PI",
]
