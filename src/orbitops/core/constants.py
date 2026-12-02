"""Earth physical constants and gravitational parameters.

All constants use SI-derived units consistent with astrodynamics practice:
- distances in kilometres (km)
- time in seconds (s)
- angles in radians (rad) internally, degrees (deg) at interfaces

Sources:
- GM (Earth gravitational parameter): NASA Goddard Space Flight Center
  GEODYN / IERS Conventions (2010), GM_earth = 398600.4418 km^3/s^2
- Equatorial radius (WGS-84): 6378.1370 km
- Flattening (WGS-84): 1 / 298.257223563

References:
    - IERS Conventions (2010), Chapter 7: Earth's figure and gravity field.
    - Vallado, D. A., "Fundamentals of Astrodynamics and Applications", 4th ed.
"""

from __future__ import annotations

# Earth gravitational parameter, mu = G * M_earth, in km^3 / s^2
# Source: IERS Conventions (2010) / NASA GSFC GEODYN standard value
EARTH_MU_KM3_S2: float = 398600.4418

# Earth equatorial radius, WGS-84, in km
EARTH_RADIUS_EQUATORIAL_KM: float = 6378.1370

# Earth flattening, WGS-84 (dimensionless)
EARTH_FLATTENING: float = 1.0 / 298.257223563

# Earth polar radius derived from equatorial radius and flattening, in km
EARTH_RADIUS_POLAR_KM: float = EARTH_RADIUS_EQUATORIAL_KM * (1.0 - EARTH_FLATTENING)

# Standard Earth rotation rate (sidereal), in rad / s
EARTH_ROTATION_RATE_RAD_S: float = 7.2921150e-5

# Seconds per day (SI)
SECONDS_PER_DAY: float = 86400.0

__all__ = [
    "EARTH_MU_KM3_S2",
    "EARTH_RADIUS_EQUATORIAL_KM",
    "EARTH_FLATTENING",
    "EARTH_RADIUS_POLAR_KM",
    "EARTH_ROTATION_RATE_RAD_S",
    "SECONDS_PER_DAY",
]
