"""Third-body gravitational attraction force models.

Implements the differential acceleration from a third body (Sun or Moon)

    a_3B = mu_b * [ (r_b - r) / |r_b - r|**3 - r_b / |r_b|**3 ]

where the second term subtracts the acceleration of the Earth-centred origin,
so this is the *tidal* acceleration relative to Earth-centred motion.

Ephemeris
---------
Sun and Moon positions are taken from astropy's built-in solar-system
ephemeris (``get_sun`` / ``get_moon``) at the propagation epoch, expressed in
GCRS.  No external JPL kernels are required and nothing is downloaded
automatically.  The geometric (non-light-time-corrected) GCRS positions are
used, appropriate for Newtonian gravity.

Frame handling
--------------
The spacecraft position and the third-body position are both expressed in GCRS
at the same epoch, so the differential acceleration is computed directly in
GCRS with no frame conversion.
"""

from __future__ import annotations

import math
from typing import Any

import astropy.units as u
from astropy.coordinates import EarthLocation, get_body

from ..state_vectors import state_vector_magnitude
from .force_models import ForceEvaluation

__all__ = [
    "ThirdBody",
    "third_body_acceleration_gcrs",
    "sun_third_body",
    "moon_third_body",
]

#: Nominal solar gravitational parameter [km^3/s^2] (astropy/IAU).
SUN_MU_KM3_S2 = 1.32712440018e11
#: Lunar gravitational parameter [km^3/s^2].
MOON_MU_KM3_S2 = 4.9048695e3

METADATA_BASE: dict[str, object] = {
    "model": "third_body",
    "description": "Differential third-body gravitational attraction (tidal).",
    "equation": "a = mu_b * [ (r_b - r)/|r_b - r|^3 - r_b/|r_b|^3 ]",
    "frame": "GCRS",
    "units": "km/s^2",
    "ephemeris_source": "astropy built-in solar-system ephemeris (no network)",
    "assumptions": (
        "Point-mass third body.",
        "Geometric (non-light-time-corrected) positions used for gravity.",
        "Earth-centred origin acceleration subtracted (tidal form).",
    ),
}


def third_body_acceleration_gcrs(
    position_gcrs_km: tuple[float, float, float],
    third_body_mu_km3_s2: float,
    third_body_position_gcrs_km: tuple[float, float, float],
) -> tuple[float, float, float]:
    """Differential third-body acceleration in GCRS [km/s^2].

    Args:
        position_gcrs_km: Spacecraft geocentric position in GCRS [km].
        third_body_mu_km3_s2: Third-body gravitational parameter [km^3/s^2].
        third_body_position_gcrs_km: Third-body geocentric position in GCRS
            [km], at the same epoch as the spacecraft state.

    Returns:
        Acceleration vector in GCRS [km/s^2].

    Raises:
        ValueError: If the spacecraft coincides with the third body or the
            third body coincides with Earth (singular geometry).
    """
    rx, ry, rz = position_gcrs_km
    bx, by, bz = third_body_position_gcrs_km

    # r_b / |r_b|^3 : acceleration of the Earth-centred origin.
    rb_mag = state_vector_magnitude((bx, by, bz))
    if rb_mag <= 0.0:
        raise ValueError("third-body position is degenerate (at Earth centre).")
    rb3 = rb_mag**3

    # (r_b - r) / |r_b - r|^3
    dx = bx - rx
    dy = by - ry
    dz = bz - rz
    d_mag = state_vector_magnitude((dx, dy, dz))
    if d_mag <= 0.0:
        raise ValueError(
            "third-body acceleration is singular when the spacecraft coincides with the third body."
        )
    d3 = d_mag**3

    ax = third_body_mu_km3_s2 * (dx / d3 - bx / rb3)
    ay = third_body_mu_km3_s2 * (dy / d3 - by / rb3)
    az = third_body_mu_km3_s2 * (dz / d3 - bz / rb3)
    return (ax, ay, az)


def _body_position_gcrs(epoch, body: str) -> tuple[float, float, float]:
    """Return the geometric GCRS position of a built-in ephemeris body [km]."""
    if body not in ("sun", "moon"):
        raise ValueError(f"unsupported third body '{body}'; use 'sun' or 'moon'.")
    # Geocentric observer location so positions are geocentric (not topocentric).
    observer = EarthLocation.of_site("greenwich")
    astro = get_body(body, epoch, location=observer)
    cart = astro.cartesian
    return (
        float(cart.x.to_value(u.km)),
        float(cart.y.to_value(u.km)),
        float(cart.z.to_value(u.km)),
    )


class ThirdBody:
    """Third-body gravitational force model returning GCRS acceleration [km/s^2].

    Metadata identifies the body, its gravitational parameter, and the
    ephemeris source.
    """

    name = "third_body"
    metadata = dict(METADATA_BASE)

    def __init__(
        self,
        *,
        body: str,
        mu_km3_s2: float,
    ) -> None:
        if body not in ("sun", "moon"):
            raise ValueError(f"unsupported third body '{body}'; use 'sun' or 'moon'.")
        if not math.isfinite(mu_km3_s2) or mu_km3_s2 <= 0.0:
            raise ValueError(
                f"third-body gravitational parameter must be finite and positive, "
                f"got {mu_km3_s2} km^3/s^2."
            )
        self.body = body
        self.mu_km3_s2 = float(mu_km3_s2)
        self.metadata = dict(METADATA_BASE)
        self.metadata["body"] = self.body
        self.metadata["gravitational_parameter_km3_s2"] = self.mu_km3_s2

    def evaluate(
        self,
        epoch_utc: Any,
        position_gcrs_km: tuple[float, float, float],
        velocity_gcrs_km_s: tuple[float, float, float],
    ) -> tuple[float, float, float]:
        del velocity_gcrs_km_s  # third-body gravity depends on position and epoch
        body_position = _body_position_gcrs(epoch_utc, self.body)
        return third_body_acceleration_gcrs(position_gcrs_km, self.mu_km3_s2, body_position)

    def force_evaluation(
        self,
        epoch_utc: Any,
        position_gcrs_km: tuple[float, float, float],
        velocity_gcrs_km_s: tuple[float, float, float],
    ) -> ForceEvaluation:
        """Return the third-body contribution as a ForceEvaluation."""
        body_position = _body_position_gcrs(epoch_utc, self.body)
        accel = third_body_acceleration_gcrs(position_gcrs_km, self.mu_km3_s2, body_position)
        magnitude = math.sqrt(accel[0] ** 2 + accel[1] ** 2 + accel[2] ** 2)
        metadata = dict(self.metadata)
        metadata["third_body_position_gcrs_km"] = body_position
        return ForceEvaluation(
            model_name=f"third_body_{self.body}",
            acceleration_gcrs_km_s2=accel,
            magnitude_km_s2=magnitude,
            metadata=metadata,
        )


def sun_third_body(mu_km3_s2: float = SUN_MU_KM3_S2) -> ThirdBody:
    """Build a Sun third-body force model."""
    return ThirdBody(body="sun", mu_km3_s2=mu_km3_s2)


def moon_third_body(mu_km3_s2: float = MOON_MU_KM3_S2) -> ThirdBody:
    """Build a Moon third-body force model."""
    return ThirdBody(body="moon", mu_km3_s2=mu_km3_s2)
