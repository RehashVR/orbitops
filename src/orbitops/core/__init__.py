"""OrbitOps Astrodynamics Core Engine.

Public API:
    from orbitops.core import OrbitalElements, StateVector, FramedState
    from orbitops.core import coe_to_state_vector, state_vector_to_coe
    from orbitops.core import orbital_period_seconds
    from orbitops.core import specific_angular_momentum, specific_orbital_energy
    from orbitops.core import TwoBodyPropagator, propagate_two_body
    from orbitops.core import parse_tle, sgp4_propagate
    from orbitops.core import (
        gcrs_to_itrs, gcrs_to_teme, itrs_to_gcrs, itrs_to_teme,
        teme_to_gcrs, teme_to_itrs,
    )
"""

from .constants import (
    EARTH_FLATTENING,
    EARTH_MU_KM3_S2,
    EARTH_RADIUS_EQUATORIAL_KM,
    EARTH_RADIUS_POLAR_KM,
    EARTH_ROTATION_RATE_RAD_S,
    SECONDS_PER_DAY,
)
from .frames import (
    FrameStateError,
    gcrs_to_itrs,
    gcrs_to_teme,
    itrs_to_gcrs,
    itrs_to_teme,
    teme_to_gcrs,
    teme_to_itrs,
)
from .orbital_elements import OrbitalElements, orbital_period_seconds
from .orbital_mechanics import state_vector_to_coe
from .propagation import (
    PropagationResult,
    TwoBodyPropagator,
    parse_tle,
    propagate_two_body,
    sgp4_propagate,
)
from .state import FramedState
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
    "FramedState",
    # Conversions
    "coe_to_state_vector",
    "state_vector_to_coe",
    "orbital_period_seconds",
    # Mechanics
    "specific_angular_momentum",
    "specific_orbital_energy",
    # Transformations
    "perifocal_to_inertial_matrix",
    # Two-body propagation
    "PropagationResult",
    "TwoBodyPropagator",
    "propagate_two_body",
    # SGP4 / TLE
    "parse_tle",
    "sgp4_propagate",
    # Reference frames
    "FrameStateError",
    "gcrs_to_itrs",
    "gcrs_to_teme",
    "itrs_to_gcrs",
    "itrs_to_teme",
    "teme_to_gcrs",
    "teme_to_itrs",
]
