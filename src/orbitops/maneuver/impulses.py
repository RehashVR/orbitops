"""Impulsive maneuver engine.

Applies instantaneous Cartesian velocity changes to a framed spacecraft state:

    r_after = r_before
    v_after = v_before + delta_v

Supports both inertial (GCRS) delta-v vectors and local orbital (RTN) delta-v
components.  The RTN frame is built from the pre-maneuver state, so the
transformation uses the spacecraft state immediately before the maneuver.

Every maneuver preserves its epoch, reference frame, pre-maneuver state,
delta-v vector and magnitude, post-maneuver state, maneuver type and
calculation provenance.
"""

from __future__ import annotations

import math

from ..core.state import FramedState
from ..core.state_vectors import StateVector, state_vector_magnitude
from ..core.transformations import specific_angular_momentum, specific_orbital_energy
from .frames import build_rtn_frame, rtn_to_gcrs_delta_v
from .models import (
    DeltaV,
    ImpulsiveManeuver,
    ManeuverExecutionResult,
    ManeuverFrame,
    ManeuverType,
)

__all__ = [
    "apply_impulsive_maneuver",
    "delta_v_gcrs",
    "delta_v_rtn",
    "maneuver_energy_change",
    "maneuver_angular_momentum_change",
]


def delta_v_gcrs(
    vector_gcrs_km_s: tuple[float, float, float],
) -> DeltaV:
    """Build a GCRS-frame delta-v.

    Args:
        vector_gcrs_km_s: Delta-v vector in GCRS [km/s].

    Returns:
        A :class:`DeltaV` with frame "GCRS".
    """
    return DeltaV(
        vector_gcrs_km_s=tuple(float(c) for c in vector_gcrs_km_s),
        magnitude_km_s=state_vector_magnitude(vector_gcrs_km_s),
        frame=ManeuverFrame.GCRS,
        vector_rtn_km_s=None,
    )


def delta_v_rtn(
    radial_km_s: float,
    transverse_km_s: float,
    normal_km_s: float,
) -> DeltaV:
    """Build an RTN-frame delta-v.

    The GCRS vector is left unset until the maneuver is applied to a specific
    pre-maneuver state (the RTN frame depends on that state).

    Args:
        radial_km_s: Radial component [km/s].
        transverse_km_s: Transverse component [km/s].
        normal_km_s: Normal component [km/s].

    Returns:
        A :class:`DeltaV` with frame "RTN" and ``vector_rtn_km_s`` populated.
    """
    vector_rtn = (float(radial_km_s), float(transverse_km_s), float(normal_km_s))
    return DeltaV(
        vector_gcrs_km_s=(0.0, 0.0, 0.0),
        magnitude_km_s=state_vector_magnitude(vector_rtn),
        frame=ManeuverFrame.RTN,
        vector_rtn_km_s=vector_rtn,
    )


def _resolve_gcrs_delta_v(
    delta_v: DeltaV,
    pre_state: FramedState,
) -> tuple[float, float, float]:
    """Resolve a delta-v to a GCRS vector using the pre-maneuver state.

    For an RTN delta-v, the RTN frame is built from the pre-maneuver state and
    the components are rotated into GCRS.
    """
    if delta_v.frame == ManeuverFrame.GCRS:
        return delta_v.vector_gcrs_km_s
    if delta_v.frame == ManeuverFrame.RTN:
        if delta_v.vector_rtn_km_s is None:
            raise ValueError("RTN delta-v is missing its RTN components.")
        frame = build_rtn_frame(pre_state.position, pre_state.velocity)
        return rtn_to_gcrs_delta_v(frame, delta_v.vector_rtn_km_s)
    raise ValueError(f"unknown delta-v frame {delta_v.frame!r}.")


def maneuver_energy_change(
    pre_state: FramedState,
    post_state: FramedState,
    mu_km3_s2: float,
) -> float:
    """Change in specific orbital energy [km^2/s^2] across a maneuver.

    ``Delta epsilon = epsilon_post - epsilon_pre``.
    """
    return specific_orbital_energy(
        post_state.position, post_state.velocity, mu_km3_s2
    ) - specific_orbital_energy(pre_state.position, pre_state.velocity, mu_km3_s2)


def maneuver_angular_momentum_change(
    pre_state: FramedState,
    post_state: FramedState,
) -> float:
    """Change in angular momentum magnitude [km^2/s] across a maneuver.

    ``Delta |h| = |h_post| - |h_pre|``.
    """
    h_pre = state_vector_magnitude(
        specific_angular_momentum(pre_state.position, pre_state.velocity)
    )
    h_post = state_vector_magnitude(
        specific_angular_momentum(post_state.position, post_state.velocity)
    )
    return h_post - h_pre


def apply_impulsive_maneuver(
    pre_state: FramedState,
    delta_v: DeltaV,
    *,
    epoch=None,
    mu_km3_s2: float = 398600.4418,
    provenance: str = "",
) -> ManeuverExecutionResult:
    """Apply an impulsive maneuver to a spacecraft state.

    Args:
        pre_state: Spacecraft state immediately before the maneuver. Must be
            framed in GCRS or RTN-consistent frame.
        delta_v: The delta-v to apply (GCRS vector or RTN components).
        epoch: Maneuver epoch. Defaults to the pre-state epoch.
        mu_km3_s2: Central-body gravitational parameter [km^3/s^2].
        provenance: Human-readable description of how the maneuver was
            calculated.

    Returns:
        A :class:`ManeuverExecutionResult` containing the maneuver and the
        resulting post-maneuver state.

    Raises:
        ValueError: If the frames are incompatible, the epoch is missing, or
            the delta-v is invalid or non-finite.
    """
    if not math.isfinite(mu_km3_s2) or mu_km3_s2 <= 0.0:
        raise ValueError(f"gravitational parameter must be finite and positive, got {mu_km3_s2}.")

    if epoch is None:
        epoch = pre_state.epoch

    # Resolve the delta-v to a GCRS vector (RTN needs the pre-maneuver state).
    dv_gcrs = _resolve_gcrs_delta_v(delta_v, pre_state)

    # Validate the resolved delta-v.
    if not all(math.isfinite(c) for c in dv_gcrs):
        raise ValueError("delta-v vector components must be finite.")
    dv_magnitude = state_vector_magnitude(dv_gcrs)

    # Frame consistency: a delta-v expressed in GCRS must be applied to a GCRS
    # state.  An RTN delta-v is built from the inertial pre-state, so it is
    # resolved against that state and does not require matching frame labels.
    if delta_v.frame == ManeuverFrame.GCRS and pre_state.frame != "GCRS":
        raise ValueError(
            f"a GCRS delta-v cannot be applied to a '{pre_state.frame}' state. "
            "Transform the state into GCRS first."
        )

    # Apply the impulse: position preserved, velocity changed.
    post_velocity = (
        pre_state.velocity[0] + dv_gcrs[0],
        pre_state.velocity[1] + dv_gcrs[1],
        pre_state.velocity[2] + dv_gcrs[2],
    )
    post_state = FramedState(
        state=StateVector(
            x=pre_state.position[0],
            y=pre_state.position[1],
            z=pre_state.position[2],
            vx=post_velocity[0],
            vy=post_velocity[1],
            vz=post_velocity[2],
        ),
        frame=pre_state.frame,
        epoch=epoch,
        model=pre_state.model,
        provenance=pre_state.provenance,
    )

    # Resolved delta-v (rebuild with correct GCRS vector and magnitude).
    resolved_dv = DeltaV(
        vector_gcrs_km_s=dv_gcrs,
        magnitude_km_s=dv_magnitude,
        frame=delta_v.frame,
        vector_rtn_km_s=delta_v.vector_rtn_km_s,
    )

    maneuver = ImpulsiveManeuver(
        maneuver_type=ManeuverType.CUSTOM,
        epoch=epoch,
        frame=delta_v.frame,
        delta_v=resolved_dv,
        pre_state=pre_state,
        post_state=post_state,
        delta_specific_energy_km2_s2=maneuver_energy_change(pre_state, post_state, mu_km3_s2),
        delta_angular_momentum_km2_s=maneuver_angular_momentum_change(pre_state, post_state),
        provenance=provenance,
    )
    return ManeuverExecutionResult(maneuver=maneuver, post_state=post_state)
