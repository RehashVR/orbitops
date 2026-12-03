"""OrbitOps orbital maneuver and trajectory design layer.

Public API for impulsive maneuvers, RTN-frame transformations, classical
impulsive transfers, the Lambert boundary-value solver, delta-v and propellant
budgeting, and maneuver-sequence execution.
"""

from .delta_v import (
    cumulative_delta_v,
    delta_v_budget,
    delta_v_magnitude,
    per_maneuver_delta_v,
    total_delta_v,
)
from .frames import (
    RtnFrame,
    build_rtn_frame,
    gcrs_to_rtn_delta_v,
    rtn_to_gcrs_delta_v,
)
from .impulses import (
    apply_impulsive_maneuver,
    delta_v_gcrs,
    delta_v_rtn,
    maneuver_angular_momentum_change,
    maneuver_energy_change,
)
from .lambert import lambert
from .models import (
    STANDARD_GRAVITY_M_S2,
    DeltaV,
    ImpulsiveManeuver,
    ManeuverDeltaVBudget,
    ManeuverExecutionResult,
    ManeuverFrame,
    ManeuverSequence,
    ManeuverType,
    OrbitalTransferSolution,
    PropellantBudget,
)
from .propellant import (
    burn_budget,
    final_mass,
    propellant_consumed,
    sequence_budget,
)
from .sequences import execute_sequence
from .transfers import (
    bi_elliptic_transfer,
    combined_plane_change_transfer,
    hohmann_transfer,
    plane_change_transfer,
)

__all__ = [
    # Data models
    "DeltaV",
    "ImpulsiveManeuver",
    "ManeuverDeltaVBudget",
    "ManeuverExecutionResult",
    "ManeuverFrame",
    "ManeuverSequence",
    "ManeuverType",
    "OrbitalTransferSolution",
    "PropellantBudget",
    "STANDARD_GRAVITY_M_S2",
    # RTN frames
    "RtnFrame",
    "build_rtn_frame",
    "gcrs_to_rtn_delta_v",
    "rtn_to_gcrs_delta_v",
    # Impulsive maneuvers
    "apply_impulsive_maneuver",
    "delta_v_gcrs",
    "delta_v_rtn",
    "maneuver_angular_momentum_change",
    "maneuver_energy_change",
    # Transfers
    "hohmann_transfer",
    "bi_elliptic_transfer",
    "plane_change_transfer",
    "combined_plane_change_transfer",
    # Lambert
    "lambert",
    # Delta-v budgeting
    "delta_v_magnitude",
    "total_delta_v",
    "cumulative_delta_v",
    "per_maneuver_delta_v",
    "delta_v_budget",
    # Propellant
    "final_mass",
    "propellant_consumed",
    "burn_budget",
    "sequence_budget",
    # Sequences
    "execute_sequence",
]
