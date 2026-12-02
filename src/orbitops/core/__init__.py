"""OrbitOps Astrodynamics Core Engine.

Public API:
    from orbitops.core import OrbitalElements, StateVector
    from orbitops.core import coe_to_state_vector, state_vector_to_coe
    from orbitops.core import orbital_period_seconds
    from orbitops.core import specific_angular_momentum, specific_orbital_energy
"""

from .constants import (
    EARTH_FLATTENING,
    EARTH_MU_KM3_S2,
    EARTH_RADIUS_EQUATORIAL_KM,
    EARTH_RADIUS_POLAR_KM,
    EARTH_ROTATION_RATE_RAD_S,
    SECONDS_PER_DAY,
)
from .orbital_elements import OrbitalElements, orbital_period_seconds
from .orbital_mechanics import state_vector_to_coe
from .state_vectors import StateVector
from .transformations import (
    coe_to_state_vector,
    perifocal_to_inertial_matrix,
    specific_angular_momentum,
    specific_orbital_energy,
)

__all__ = [
    # Constants
    "EARTH_MU_KM3_S2",
    "EARTH_RADIUS_EQUATORIAL_KM",
    "EARTH_RADIUS_POLAR_KM",
    "EARTH_FLATTENING",
    "EARTH_ROTATION_RATE_RAD_S",
    "SECONDS_PER_DAY",
    # Data models
    "OrbitalElements",
    "StateVector",
    # Conversions
    "coe_to_state_vector",
    "state_vector_to_coe",
    "orbital_period_seconds",
    # Mechanics
    "specific_angular_momentum",
    "specific_orbital_energy",
    # Transformations
    "perifocal_to_inertial_matrix",
]
