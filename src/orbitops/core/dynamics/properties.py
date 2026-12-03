"""Spacecraft physical properties used by force models.

Compact, validated model of the physical parameters needed by atmospheric drag
and solar-radiation-pressure evaluation.  No hidden defaults are supplied: a
caller must explicitly configure every parameter, so that no implicit
spacecraft configuration leaks into propagation results.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

__all__ = ["SpacecraftProperties"]


@dataclass(frozen=True)
class SpacecraftProperties:
    """Physical properties of a spacecraft for force-model evaluation.

    Attributes:
        mass_kg: Spacecraft mass [kg]. Must be finite and positive.
        drag_area_m2: Effective drag area [m^2]. Non-negative.
        drag_coefficient: Dimensionless drag coefficient. Non-negative.
        srp_area_m2: Effective solar-radiation-pressure area [m^2].
            Non-negative.
        radiation_pressure_coefficient: Dimensionless radiation-pressure
            coefficient (``Cr``). Non-negative.
    """

    mass_kg: float
    drag_area_m2: float
    drag_coefficient: float
    srp_area_m2: float
    radiation_pressure_coefficient: float

    def __post_init__(self) -> None:
        if not math.isfinite(self.mass_kg) or self.mass_kg <= 0.0:
            raise ValueError(f"spacecraft mass must be finite and positive, got {self.mass_kg} kg")
        for name, value in (
            ("drag_area_m2", self.drag_area_m2),
            ("srp_area_m2", self.srp_area_m2),
        ):
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative, got {value} m^2")
        for name, value in (
            ("drag_coefficient", self.drag_coefficient),
            ("radiation_pressure_coefficient", self.radiation_pressure_coefficient),
        ):
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative, got {value}")
