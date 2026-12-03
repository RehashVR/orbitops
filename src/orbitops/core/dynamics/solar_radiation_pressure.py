"""Solar radiation pressure (SRP) force model - cannonball approximation.

Implements

    a_SRP = P * Cr * (A/m) * (AU / d)**2 * eta

directed away from the Sun, in GCRS [km/s^2], where:

- P = 4.56e-6 N/m^2 is the nominal solar radiation pressure at 1 AU,
- Cr is the radiation-pressure coefficient,
- A/m is the effective solar-facing area-to-mass ratio [m^2/kg],
- d is the Sun-to-spacecraft distance,
- eta is the solar illumination fraction (1 = full sunlight, 0 = full umbra).

Frame handling
--------------
The Sun position is obtained from the built-in astropy solar ephemeris
(``get_sun``) at the propagation epoch and expressed in GCRS.  The
Sun-spacecraft vector and acceleration are computed in GCRS, so no frame
conversion of the acceleration is required.

Shadow handling
---------------
Uses the shared conical shadow geometry in :mod:`orbitops.core.dynamics.shadow_geometry`.
The illumination fraction ``eta`` attenuates SRP: full umbra gives zero direct
SRP, full sunlight gives full SRP, and penumbra gives a linear partial value.
This is consistent with the Phase 3 eclipse classification.

Assumptions
-----------
- Cannonball (spherical) spacecraft: no attitude-dependent projected area.
- No specular/diffuse surface properties, Earth albedo or thermal radiation.
- No relativistic corrections.
"""

from __future__ import annotations

import math
from typing import Any

import astropy.units as u
from astropy.coordinates import get_sun

from ..state_vectors import state_vector_magnitude
from .force_models import ForceEvaluation
from .shadow_geometry import illumination_fraction, shadow_regime

__all__ = ["SolarRadiationPressure", "srp_acceleration_gcrs"]

#: Nominal solar radiation pressure at 1 AU [N/m^2].
SOLAR_RADIATION_PRESSURE_N_M2 = 4.56e-6
#: Astronomical unit [km].
AU_KM = 149597870.7

METADATA: dict[str, object] = {
    "model": "solar_radiation_pressure",
    "description": "Cannonball spherical spacecraft SRP model.",
    "equation": "a = P * Cr * (A/m) * (AU/d)^2 * eta, away from the Sun",
    "frame": "GCRS",
    "units": "km/s^2",
    "solar_radiation_pressure_n_m2": SOLAR_RADIATION_PRESSURE_N_M2,
    "au_km": AU_KM,
    "ephemeris_source": "astropy.coordinates.get_sun (built-in, no network)",
    "assumptions": (
        "Cannonball spacecraft; no attitude-dependent projected area.",
        "No Earth albedo, infrared or thermal radiation.",
        "Direct SRP only; no relativistic corrections.",
        "Illumination fraction from the conical shadow geometry.",
    ),
}


def srp_acceleration_gcrs(
    position_gcrs_km: tuple[float, float, float],
    epoch,
    cr: float,
    area_over_mass_m2_kg: float,
    earth_sun_km: float | None = None,
    sun_position_gcrs_km: tuple[float, float, float] | None = None,
) -> tuple[float, float, float, float]:
    """SRP acceleration in GCRS [km/s^2] with illumination fraction.

    Args:
        position_gcrs_km: Spacecraft geocentric position in GCRS [km].
        epoch: Epoch for the solar ephemeris.
        cr: Radiation-pressure coefficient (dimensionless).
        area_over_mass_m2_kg: Effective solar-facing area/mass [m^2/kg].
        earth_sun_km: Optional Earth-Sun distance [km] for shadow geometry.
            If not provided, it is derived from the Sun ephemeris.
        sun_position_gcrs_km: Optional pre-computed Sun position in GCRS [km].

    Returns:
        ``(ax, ay, az, eta)`` acceleration in GCRS [km/s^2] and illumination
        fraction.

    Raises:
        ValueError: If the spacecraft coincides with the Sun or the Sun vector
            is degenerate.
    """
    # Sun position in GCRS at the epoch.
    if sun_position_gcrs_km is None:
        sun = get_sun(epoch)
        cart = sun.cartesian
        sx, sy, sz = (
            float(cart.x.to_value(u.km)),
            float(cart.y.to_value(u.km)),
            float(cart.z.to_value(u.km)),
        )
    else:
        sx, sy, sz = sun_position_gcrs_km

    # Earth-Sun distance for shadow geometry.
    if earth_sun_km is None:
        earth_sun_km = state_vector_magnitude((sx, sy, sz))

    # Spacecraft relative to the Sun; acceleration points away from the Sun.
    dx = position_gcrs_km[0] - sx
    dy = position_gcrs_km[1] - sy
    dz = position_gcrs_km[2] - sz
    d_sc_sun = state_vector_magnitude((dx, dy, dz))
    if d_sc_sun <= 0.0:
        raise ValueError("SRP is singular when the spacecraft coincides with the Sun.")

    # Shadow geometry is measured relative to the Earth centre.  The shadow
    # axis runs from Earth centre toward the Sun; depth behind Earth is the
    # projection of the spacecraft position onto the anti-Sun direction, and
    # perpendicular is the offset from that axis.
    axis_x, axis_y, axis_z = sx / earth_sun_km, sy / earth_sun_km, sz / earth_sun_km
    sc_dot_axis = (
        position_gcrs_km[0] * axis_x + position_gcrs_km[1] * axis_y + position_gcrs_km[2] * axis_z
    )
    # Depth behind the Earth centre (positive on the anti-Sun side).
    along = -sc_dot_axis
    # Perpendicular distance from the shadow axis.
    px = position_gcrs_km[0] - sc_dot_axis * axis_x
    py = position_gcrs_km[1] - sc_dot_axis * axis_y
    pz = position_gcrs_km[2] - sc_dot_axis * axis_z
    perpendicular = state_vector_magnitude((px, py, pz))

    eta = illumination_fraction(perpendicular, along, earth_sun_km)
    _regime = shadow_regime(perpendicular, along, earth_sun_km)
    del _regime  # regime computed for consistency; eta carries the attenuation

    # Inverse-square scaling relative to 1 AU.
    inv_sq = (AU_KM / d_sc_sun) ** 2

    # Acceleration magnitude [m/s^2], then convert to km/s^2.
    factor_m_s2 = SOLAR_RADIATION_PRESSURE_N_M2 * cr * area_over_mass_m2_kg * inv_sq * eta
    factor_km_s2 = factor_m_s2 / 1000.0

    # Direction: away from the Sun (unit vector from Sun to spacecraft).
    ux = dx / d_sc_sun
    uy = dy / d_sc_sun
    uz = dz / d_sc_sun
    return (factor_km_s2 * ux, factor_km_s2 * uy, factor_km_s2 * uz, eta)


class SolarRadiationPressure:
    """Cannonball SRP force model returning GCRS acceleration [km/s^2]."""

    name = "solar_radiation_pressure"
    metadata = dict(METADATA)

    def __init__(
        self,
        cr: float,
        area_over_mass_m2_kg: float,
    ) -> None:
        if not math.isfinite(cr) or cr < 0.0:
            raise ValueError("radiation_pressure_coefficient must be finite and non-negative.")
        if not math.isfinite(area_over_mass_m2_kg) or area_over_mass_m2_kg < 0.0:
            raise ValueError("area_over_mass_m2_kg must be finite and non-negative.")
        self.cr = float(cr)
        self.area_over_mass_m2_kg = float(area_over_mass_m2_kg)
        self.metadata = dict(METADATA)
        self.metadata["radiation_pressure_coefficient"] = self.cr
        self.metadata["area_over_mass_m2_kg"] = self.area_over_mass_m2_kg

    def evaluate(
        self,
        epoch_utc: Any,
        position_gcrs_km: tuple[float, float, float],
        velocity_gcrs_km_s: tuple[float, float, float],
    ) -> tuple[float, float, float]:
        del velocity_gcrs_km_s  # SRP depends on position and epoch only
        ax, ay, az, _eta = srp_acceleration_gcrs(
            position_gcrs_km, epoch_utc, self.cr, self.area_over_mass_m2_kg
        )
        return (ax, ay, az)

    def force_evaluation(
        self,
        epoch_utc: Any,
        position_gcrs_km: tuple[float, float, float],
        velocity_gcrs_km_s: tuple[float, float, float],
    ) -> ForceEvaluation:
        """Return the SRP contribution as a ForceEvaluation, with eta in metadata."""
        ax, ay, az, eta = srp_acceleration_gcrs(
            position_gcrs_km, epoch_utc, self.cr, self.area_over_mass_m2_kg
        )
        magnitude = math.sqrt(ax * ax + ay * ay + az * az)
        metadata = dict(self.metadata)
        metadata["illumination_fraction"] = float(eta)
        return ForceEvaluation(
            model_name=self.name,
            acceleration_gcrs_km_s2=(ax, ay, az),
            magnitude_km_s2=magnitude,
            metadata=metadata,
        )
