"""Central (point-mass) gravity force model.

Implements the dominant two-body acceleration

    a = -mu * r / |r|**3

in GCRS [km/s^2].  This is the only model that contributes central gravity,
and it is included exactly once in any composed propagator.
"""

from __future__ import annotations

from typing import Any

from ..constants import EARTH_MU_KM3_S2
from ..state_vectors import state_vector_magnitude
from .force_models import ForceEvaluation

__all__ = ["CentralGravity", "central_gravity_acceleration"]

METADATA: dict[str, object] = {
    "model": "central_gravity",
    "description": "Point-mass (two-body) central gravity.",
    "equation": "a = -mu * r / |r|^3",
    "frame": "GCRS",
    "units": "km/s^2",
    "gravitational_parameter_km3_s2": EARTH_MU_KM3_S2,
    "assumptions": (
        "Earth modelled as a point mass at the GCRS origin.",
        "No oblateness, atmospheric drag, SRP or third-body effects.",
    ),
}


def central_gravity_acceleration(
    position_gcrs_km: tuple[float, float, float],
    mu_km3_s2: float = EARTH_MU_KM3_S2,
) -> tuple[float, float, float]:
    """Central gravity acceleration in GCRS [km/s^2].

    Args:
        position_gcrs_km: Geocentric position in GCRS [km].
        mu_km3_s2: Gravitational parameter [km^3/s^2]. Defaults to the
            project Earth value (IERS Conventions 2010 / NASA GEODYN).

    Returns:
        Acceleration vector in GCRS [km/s^2].

    Raises:
        ValueError: If the position is the origin (singular acceleration).
    """
    r = state_vector_magnitude(position_gcrs_km)
    if r <= 0.0:
        raise ValueError("central gravity is singular at the Earth centre.")
    ax = -mu_km3_s2 * position_gcrs_km[0] / (r**3)
    ay = -mu_km3_s2 * position_gcrs_km[1] / (r**3)
    az = -mu_km3_s2 * position_gcrs_km[2] / (r**3)
    return (ax, ay, az)


class CentralGravity:
    """Point-mass central gravity force model (GCRS).

    Metadata:
        model: "central_gravity"
        gravitational_parameter_km3_s2: Earth mu [km^3/s^2]
    """

    name = "central_gravity"
    metadata = dict(METADATA)

    def __init__(self, mu_km3_s2: float = EARTH_MU_KM3_S2) -> None:
        self.mu_km3_s2 = float(mu_km3_s2)
        self.metadata = dict(METADATA)
        self.metadata["gravitational_parameter_km3_s2"] = self.mu_km3_s2

    def evaluate(
        self,
        epoch_utc: Any,
        position_gcrs_km: tuple[float, float, float],
        velocity_gcrs_km_s: tuple[float, float, float],
    ) -> tuple[float, float, float]:
        del epoch_utc, velocity_gcrs_km_s  # central gravity is time-independent
        return central_gravity_acceleration(position_gcrs_km, self.mu_km3_s2)

    def force_evaluation(
        self,
        epoch_utc: Any,
        position_gcrs_km: tuple[float, float, float],
        velocity_gcrs_km_s: tuple[float, float, float],
    ) -> ForceEvaluation:
        """Return the central-gravity contribution as a ForceEvaluation."""
        accel = self.evaluate(epoch_utc, position_gcrs_km, velocity_gcrs_km_s)
        magnitude = (accel[0] * accel[0] + accel[1] * accel[1] + accel[2] * accel[2]) ** 0.5
        return ForceEvaluation(
            model_name=self.name,
            acceleration_gcrs_km_s2=accel,
            magnitude_km_s2=magnitude,
            metadata=dict(self.metadata),
        )
