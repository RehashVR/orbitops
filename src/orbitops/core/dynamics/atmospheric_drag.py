"""Atmospheric drag force model.

Implements

    a_drag = -0.5 * rho * Cd * (A/m) * |v_rel| * v_rel

in GCRS [km/s^2], where the drag acts opposite to the spacecraft velocity
relative to the co-rotating atmosphere.

Frame handling
--------------
1. The spacecraft state is transformed GCRS -> ITRS (Earth-fixed).
2. Geodetic altitude is evaluated from the ITRS position on the WGS-84
   ellipsoid.
3. The atmosphere is modelled as co-rotating with Earth, so the atmospheric
   velocity at the spacecraft is ``v_atm = omega x r`` in ITRS.
4. The relative velocity is evaluated in the Earth-fixed atmospheric frame.
5. Drag acceleration is computed in ITRS and rotated back to GCRS as a free
   vector (no manually implemented Earth-rotation mathematics).

Density model
-------------
A configurable exponential model is provided:

    rho(h) = rho_ref * exp(-(h - h_ref) / H)

All atmospheric parameters (reference density, reference altitude, scale
height) must be explicitly configured; no hidden defaults are supplied and
out-of-range altitude queries are rejected rather than extrapolated.
"""

from __future__ import annotations

from typing import Any, Protocol

import astropy.coordinates as coord
import astropy.units as u
from astropy.coordinates import EarthLocation

from ..constants import EARTH_ROTATION_RATE_RAD_S
from ..frames import FrameStateError, gcrs_to_itrs
from ..state import FramedState
from ..state_vectors import StateVector
from .force_models import ForceEvaluation
from .properties import SpacecraftProperties

__all__ = [
    "AtmosphericDensity",
    "ExponentialAtmosphere",
    "AtmosphericDrag",
    "drag_acceleration_itrs",
]


class AtmosphericDensity(Protocol):
    """Provider of atmospheric mass density as a function of altitude.

    Implementations must define a valid altitude range and reject queries
    outside it rather than extrapolating.
    """

    name: str
    metadata: dict[str, object]

    def density_kg_m3(self, altitude_km: float) -> float:
        """Return atmospheric mass density [kg/m^3] at altitude [km]."""


class ExponentialAtmosphere:
    """Configurable exponential atmosphere model.

    rho(h) = rho_ref * exp(-(h - h_ref) / H)

    All parameters are explicitly configured; there are no hidden defaults.
    """

    def __init__(
        self,
        *,
        rho_ref_kg_m3: float,
        h_ref_km: float,
        scale_height_km: float,
        valid_min_km: float,
        valid_max_km: float,
    ) -> None:
        import math

        if not math.isfinite(rho_ref_kg_m3) or rho_ref_kg_m3 <= 0.0:
            raise ValueError("rho_ref_kg_m3 must be finite and positive.")
        if not math.isfinite(h_ref_km):
            raise ValueError("h_ref_km must be finite.")
        if not math.isfinite(scale_height_km) or scale_height_km <= 0.0:
            raise ValueError("scale_height_km must be finite and positive.")
        if not math.isfinite(valid_min_km) or not math.isfinite(valid_max_km):
            raise ValueError("valid altitude bounds must be finite.")
        if valid_min_km >= valid_max_km:
            raise ValueError("valid_min_km must be less than valid_max_km.")
        self.rho_ref_kg_m3 = float(rho_ref_kg_m3)
        self.h_ref_km = float(h_ref_km)
        self.scale_height_km = float(scale_height_km)
        self.valid_min_km = float(valid_min_km)
        self.valid_max_km = float(valid_max_km)
        self.name = "exponential_atmosphere"
        self.metadata = {
            "model": "exponential_atmosphere",
            "equation": "rho(h) = rho_ref * exp(-(h - h_ref) / H)",
            "units": "kg/m^3",
            "rho_ref_kg_m3": self.rho_ref_kg_m3,
            "h_ref_km": self.h_ref_km,
            "scale_height_km": self.scale_height_km,
            "valid_min_km": self.valid_min_km,
            "valid_max_km": self.valid_max_km,
            "assumptions": (
                "Isothermal, spherically symmetric exponential atmosphere.",
                "No space-weather dependence, winds, or diurnal variation.",
                "Parametric educational model, not an operational density prediction.",
            ),
        }

    def density_kg_m3(self, altitude_km: float) -> float:
        """Return density [kg/m^3] at altitude [km], rejecting out-of-range."""
        import math

        if not math.isfinite(altitude_km):
            raise ValueError("altitude_km must be finite.")
        if altitude_km < self.valid_min_km or altitude_km > self.valid_max_km:
            raise ValueError(
                f"altitude {altitude_km} km is outside the valid range "
                f"[{self.valid_min_km}, {self.valid_max_km}] km; refusing to "
                "extrapolate the exponential atmosphere."
            )
        return self.rho_ref_kg_m3 * math.exp(-(altitude_km - self.h_ref_km) / self.scale_height_km)


def _itrs_to_geodetic(
    position_itrs_km: tuple[float, float, float],
) -> tuple[float, float, float]:
    """Return (lat_deg, lon_deg, alt_km) geodetic WGS-84 from ITRS [km]."""
    location = EarthLocation.from_geocentric(
        position_itrs_km[0] * u.km,
        position_itrs_km[1] * u.km,
        position_itrs_km[2] * u.km,
    )
    lat, lon, height = location.to_geodetic()
    return (
        float(lat.to_value(u.deg)),
        float(lon.to_value(u.deg)),
        float(height.to_value(u.km)),
    )


def drag_acceleration_itrs(
    position_itrs_km: tuple[float, float, float],
    velocity_itrs_km_s: tuple[float, float, float],
    properties: SpacecraftProperties,
    density: AtmosphericDensity,
    epoch,
) -> tuple[float, float, float]:
    """Drag acceleration in ITRS [km/s^2].

    The relative velocity is against the co-rotating atmosphere:
        v_rel = v_sc - omega x r
    """
    # Geodetic altitude from the ITRS position.
    _lat, _lon, altitude_km = _itrs_to_geodetic(position_itrs_km)
    rho = density.density_kg_m3(altitude_km)

    # Co-rotating atmospheric velocity at the spacecraft: omega x r [km/s].
    omega = EARTH_ROTATION_RATE_RAD_S
    x, y, z = position_itrs_km
    v_atm = (
        -omega * y,
        omega * x,
        0.0,
    )

    # Relative velocity [km/s].
    vx_rel = velocity_itrs_km_s[0] - v_atm[0]
    vy_rel = velocity_itrs_km_s[1] - v_atm[1]
    vz_rel = velocity_itrs_km_s[2] - v_atm[2]
    v_rel_sq = vx_rel * vx_rel + vy_rel * vy_rel + vz_rel * vz_rel
    if v_rel_sq <= 0.0:
        return (0.0, 0.0, 0.0)
    v_rel = v_rel_sq**0.5

    # Drag: -0.5 * rho * Cd * (A/m) * |v_rel| * v_rel.
    # rho [kg/m^3], area [m^2], mass [kg] => acceleration [m/s^2]; convert to
    # km/s^2 by dividing by 1000.
    area_over_mass = properties.drag_area_m2 / properties.mass_kg
    factor_m_s2 = -0.5 * rho * properties.drag_coefficient * area_over_mass * v_rel
    factor_km_s2 = factor_m_s2 / 1000.0
    return (
        factor_km_s2 * vx_rel,
        factor_km_s2 * vy_rel,
        factor_km_s2 * vz_rel,
    )


def _rotate_vector_itrs_to_gcrs(
    epoch,
    vector_itrs: tuple[float, float, float],
) -> tuple[float, float, float]:
    """Rotate a free vector from ITRS to GCRS at the given epoch."""
    from ..frames.transformations import _build, _extract

    zero_state = FramedState(
        state=StateVector(0.0, 0.0, 0.0, *vector_itrs),
        frame="ITRS",
        epoch=epoch,
        model="drag",
    )
    result = _build(zero_state, coord.ITRS)
    gcrs_result = result.transform_to(coord.GCRS(obstime=epoch))
    return _extract(gcrs_result, zero_state).velocity


class AtmosphericDrag:
    """Atmospheric drag force model returning GCRS acceleration [km/s^2]."""

    name = "atmospheric_drag"
    metadata = {
        "model": "atmospheric_drag",
        "equation": "a = -0.5 * rho * Cd * (A/m) * |v_rel| * v_rel",
        "frame_evaluated": "ITRS (Earth-fixed, atmosphere co-rotating)",
        "frame_returned": "GCRS",
        "units": "km/s^2",
        "assumptions": (
            "Atmosphere co-rotates with Earth; winds neglected.",
            "Exponential density model; no space-weather dependence.",
            "Drag area, mass and coefficient are constant.",
        ),
    }

    def __init__(
        self,
        properties: SpacecraftProperties,
        density: AtmosphericDensity,
    ) -> None:
        self.properties = properties
        self.density = density
        self.metadata = dict(self.metadata)
        self.metadata.update(
            {
                "mass_kg": properties.mass_kg,
                "drag_area_m2": properties.drag_area_m2,
                "drag_coefficient": properties.drag_coefficient,
                "density_model": density.name,
                "density_metadata": density.metadata,
            }
        )

    def evaluate(
        self,
        epoch_utc: Any,
        position_gcrs_km: tuple[float, float, float],
        velocity_gcrs_km_s: tuple[float, float, float],
    ) -> tuple[float, float, float]:
        try:
            state_itrs = gcrs_to_itrs(
                FramedState(
                    state=StateVector(*position_gcrs_km, *velocity_gcrs_km_s),
                    frame="GCRS",
                    epoch=epoch_utc,
                    model="drag",
                )
            )
        except FrameStateError as exc:
            raise FrameStateError(
                f"Drag requires a GCRS->ITRS frame transformation at "
                f"{getattr(epoch_utc, 'isot', epoch_utc)!r}: {exc}"
            ) from exc
        accel_itrs = drag_acceleration_itrs(
            state_itrs.position,
            state_itrs.velocity,
            self.properties,
            self.density,
            epoch_utc,
        )
        return _rotate_vector_itrs_to_gcrs(epoch_utc, accel_itrs)

    def force_evaluation(
        self,
        epoch_utc: Any,
        position_gcrs_km: tuple[float, float, float],
        velocity_gcrs_km_s: tuple[float, float, float],
    ) -> ForceEvaluation:
        """Return the drag contribution as a ForceEvaluation."""
        accel = self.evaluate(epoch_utc, position_gcrs_km, velocity_gcrs_km_s)
        magnitude = (accel[0] * accel[0] + accel[1] * accel[1] + accel[2] * accel[2]) ** 0.5
        return ForceEvaluation(
            model_name=self.name,
            acceleration_gcrs_km_s2=accel,
            magnitude_km_s2=magnitude,
            metadata=dict(self.metadata),
        )
