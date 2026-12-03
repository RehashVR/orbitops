"""Shared low-level shadow-illumination geometry.

This module provides the conical Earth-shadow geometry used by the solar
radiation-pressure force model (and available to any other consumer).  It is
intentionally independent of the mission layer so that ``orbitops.core`` never
depends on ``orbitops.mission``.

Geometry
--------
The Earth is modelled as a sphere of radius ``Re`` and the Sun as a disc of
radius ``Rs`` at Earth-Sun distance ``D``.  Let ``x`` be the spacecraft depth
behind the Earth centre along the shadow axis (positive on the anti-Sun side)
and ``rho`` the perpendicular distance from the shadow axis.  The conical
shadow radii are

    Ru(x) = Re - x * (Rs - Re) / D     (umbra cone, converging to the apex)
    Rp(x) = Re + x * (Rs + Re) / D     (penumbra cone, diverging)

Regimes
-------
- Sunlight:      rho >= Rp(x)     -> illumination fraction 1.0
- Penumbra:      Ru(x) <= rho < Rp(x)  -> partial illumination
- Umbra:         rho < Ru(x)      -> illumination fraction 0.0

The umbra radius is clamped at zero at and beyond the umbra apex.  The
antumbral (annular) region beyond the apex is not represented as a distinct
regime; it is unreachable for Earth-orbiting spacecraft.

In the penumbra the illumination fraction is the linear conical estimate

    eta = (Rp(x) - rho) / (Rp(x) - Ru(x))

clamped to [0, 1].  This is consistent with the Phase 3 conical eclipse
classification: the same cone radii delimit umbra and penumbra.
"""

from __future__ import annotations

__all__ = [
    "cone_radii",
    "umbra_apex_km",
    "shadow_regime",
    "illumination_fraction",
    "SUNLIT",
    "PENUMBRA",
    "UMBRA",
    "EARTH_SPHERE_RADIUS_KM",
    "SOLAR_RADIUS_KM",
]

SUNLIT = "sunlit"
PENUMBRA = "penumbra"
UMBRA = "umbra"
VALID_SHADOW_REGIMES: tuple[str, ...] = (SUNLIT, PENUMBRA, UMBRA)

# Earth and solar radii used in shadow geometry.  These values match the
# Phase 3 eclipse service (EARTH_SPHERE_RADIUS_KM = 6378.137 km,
# SOLAR_RADIUS_KM = 695700.0 km) so that core shadow geometry and mission
# eclipse classification remain consistent, but they are defined here in the
# core layer so that orbitops.core never depends on orbitops.mission.
EARTH_SPHERE_RADIUS_KM = 6378.137
SOLAR_RADIUS_KM = 695700.0


def cone_radii(depth_km: float, earth_sun_km: float) -> tuple[float, float]:
    """Umbral and penumbral cone radii at a depth behind the Earth centre.

    Args:
        depth_km: Depth behind the Earth centre along the shadow axis [km].
            Non-positive means Sun-facing side.
        earth_sun_km: Earth-Sun distance [km].

    Returns:
        ``(umbra_radius_km, penumbra_radius_km)``.  The umbra radius is
        clamped at zero at and beyond the umbra apex.
    """
    re = EARTH_SPHERE_RADIUS_KM
    rs = SOLAR_RADIUS_KM
    umbra = re - depth_km * (rs - re) / earth_sun_km
    penumbra = re + depth_km * (rs + re) / earth_sun_km
    return max(0.0, umbra), penumbra


def umbra_apex_km(earth_sun_km: float) -> float:
    """Distance behind the Earth centre at which the umbra cone converges."""
    re = EARTH_SPHERE_RADIUS_KM
    rs = SOLAR_RADIUS_KM
    return re * earth_sun_km / (rs - re)


def shadow_regime(
    perpendicular_km: float,
    depth_km: float,
    earth_sun_km: float,
) -> str:
    """Classify a point as sunlit, penumbra or umbra.

    A point on the Sun-facing side of the Earth (depth <= 0) is always
    sunlight, regardless of its distance from the shadow axis.

    Args:
        perpendicular_km: Distance from the shadow axis [km].
        depth_km: Depth behind the Earth centre [km].
        earth_sun_km: Earth-Sun distance [km].

    Returns:
        One of ``"sunlit"``, ``"penumbra"``, ``"umbra"``.
    """
    if depth_km <= 0.0:
        return SUNLIT
    umbra_radius, penumbra_radius = cone_radii(depth_km, earth_sun_km)
    if perpendicular_km < umbra_radius:
        return UMBRA
    if perpendicular_km < penumbra_radius:
        return PENUMBRA
    return SUNLIT


def illumination_fraction(
    perpendicular_km: float,
    depth_km: float,
    earth_sun_km: float,
) -> float:
    """Fraction of the solar disc visible [0, 1].

    1.0 = full sunlight, 0.0 = full umbra.  A point on the Sun-facing side
    (depth <= 0) is full sunlight.  Linear conical interpolation in the
    penumbra, consistent with :func:`shadow_regime`.
    """
    if depth_km <= 0.0:
        return 1.0
    umbra_radius, penumbra_radius = cone_radii(depth_km, earth_sun_km)
    if perpendicular_km >= penumbra_radius:
        return 1.0
    if perpendicular_km <= umbra_radius:
        return 0.0
    span = penumbra_radius - umbra_radius
    if span <= 0.0:
        return 0.0
    # Illumination grows from 0 at the umbra edge to 1 at the penumbra edge.
    return min(1.0, max(0.0, (perpendicular_km - umbra_radius) / span))
