"""Composable physical force models for numerical orbital propagation.

Force models are stateless and return a GCRS acceleration [km/s^2] for a
spacecraft state at an epoch.  Models are composed by summing their
contributions; central gravity is included exactly once.

Public API:
    from orbitops.core.dynamics import (
        CentralGravity, J2, AtmosphericDrag, ExponentialAtmosphere,
        SolarRadiationPressure, ThirdBody, sun_third_body, moon_third_body,
        SpacecraftProperties,
        compose_accelerations, assert_central_gravity_once,
        ForceEvaluation,
    )
    from orbitops.core.dynamics.shadow_geometry import (
        cone_radii, shadow_regime, illumination_fraction,
    )
"""

from .atmospheric_drag import (
    AtmosphericDensity,
    AtmosphericDrag,
    ExponentialAtmosphere,
    drag_acceleration_itrs,
)
from .central_gravity import CentralGravity, central_gravity_acceleration
from .force_models import (
    CentralGravityIncluded,
    ForceEvaluation,
    ForceModel,
    assert_central_gravity_once,
    compose_accelerations,
)
from .j2 import J2, j2_acceleration_itrs
from .properties import SpacecraftProperties
from .shadow_geometry import (
    EARTH_SPHERE_RADIUS_KM,
    PENUMBRA,
    SOLAR_RADIUS_KM,
    SUNLIT,
    UMBRA,
    VALID_SHADOW_REGIMES,
    cone_radii,
    illumination_fraction,
    shadow_regime,
    umbra_apex_km,
)
from .solar_radiation_pressure import (
    AU_KM,
    SOLAR_RADIATION_PRESSURE_N_M2,
    SolarRadiationPressure,
    srp_acceleration_gcrs,
)
from .third_body import (
    MOON_MU_KM3_S2,
    SUN_MU_KM3_S2,
    ThirdBody,
    moon_third_body,
    sun_third_body,
    third_body_acceleration_gcrs,
)

__all__ = [
    "AtmosphericDensity",
    "AtmosphericDrag",
    "CentralGravity",
    "CentralGravityIncluded",
    "ExponentialAtmosphere",
    "ForceEvaluation",
    "ForceModel",
    "J2",
    "SUN_MU_KM3_S2",
    "MOON_MU_KM3_S2",
    "SOLAR_RADIATION_PRESSURE_N_M2",
    "AU_KM",
    "SpacecraftProperties",
    "SolarRadiationPressure",
    "ThirdBody",
    "assert_central_gravity_once",
    "central_gravity_acceleration",
    "compose_accelerations",
    "drag_acceleration_itrs",
    "j2_acceleration_itrs",
    "srp_acceleration_gcrs",
    "third_body_acceleration_gcrs",
    "sun_third_body",
    "moon_third_body",
    "cone_radii",
    "illumination_fraction",
    "shadow_regime",
    "umbra_apex_km",
    "EARTH_SPHERE_RADIUS_KM",
    "SOLAR_RADIUS_KM",
    "SUNLIT",
    "PENUMBRA",
    "UMBRA",
    "VALID_SHADOW_REGIMES",
]
