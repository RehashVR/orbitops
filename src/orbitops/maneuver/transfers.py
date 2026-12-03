"""Classical impulsive orbital transfer design.

Implements analytical impulsive transfer planners for circular, coplanar
orbits around the same central body:

- Hohmann transfer (two impulses).
- Bi-elliptic transfer (three impulses via an intermediate apsis).
- Pure plane change (single impulse rotating the velocity in place).
- Combined plane change (Hohmann orbit change with the plane change folded
  into the departure impulse).

All calculations assume the two-body problem with the project's Earth
gravitational parameter.  Ideal transfer costs are clearly distinguished from
perturbed trajectory costs.

Unit convention (project-wide):
- Position: kilometres (km)
- Velocity: kilometres per second (km/s)
- Time: seconds (s)
- Gravitational parameter: kilometres cubed per second squared (km^3/s^2)
- Angles: radians (rad)
"""

from __future__ import annotations

import math

from orbitops.core.constants import EARTH_MU_KM3_S2

from .models import (
    DeltaV,
    ManeuverFrame,
    OrbitalTransferSolution,
)

__all__ = [
    "hohmann_transfer",
    "bi_elliptic_transfer",
    "plane_change_transfer",
    "combined_plane_change_transfer",
]


def _circular_velocity(radius_km: float, mu_km3_s2: float) -> float:
    """Circular orbit speed at the given radius [km/s]."""
    return math.sqrt(mu_km3_s2 / radius_km)


def _transfer_velocity(radius_km: float, a_transfer_km: float, mu_km3_s2: float) -> float:
    """Vis-viva speed on the transfer ellipse at the given radius [km/s]."""
    return math.sqrt(mu_km3_s2 * (2.0 / radius_km - 1.0 / a_transfer_km))


def _validate_positive_finite(value: float, name: str) -> float:
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be finite and positive, got {value}.")
    return float(value)


def hohmann_transfer(
    *,
    radius_initial_km: float,
    radius_final_km: float,
    mu_km3_s2: float = EARTH_MU_KM3_S2,
    departure_epoch=None,
    provenance: str = "",
) -> OrbitalTransferSolution:
    """Design a two-impulse Hohmann transfer between circular coplanar orbits.

    Args:
        radius_initial_km: Radius of the initial circular orbit [km].
        radius_final_km: Radius of the final circular orbit [km].
        mu_km3_s2: Central-body gravitational parameter [km^3/s^2].
        departure_epoch: Epoch of the departure impulse.
        provenance: Calculation provenance.

    Returns:
        An :class:`OrbitalTransferSolution` with the two Hohmann impulses.

    Raises:
        ValueError: If either radius is invalid or the orbits are identical
            (no transfer required).
    """
    r1 = _validate_positive_finite(radius_initial_km, "radius_initial_km")
    r2 = _validate_positive_finite(radius_final_km, "radius_final_km")
    if not math.isfinite(mu_km3_s2) or mu_km3_s2 <= 0.0:
        raise ValueError(f"gravitational parameter must be finite and positive, got {mu_km3_s2}.")
    if abs(r2 - r1) <= 1e-9 * max(r1, r2):
        raise ValueError("initial and final orbits are identical; no Hohmann transfer required.")

    # Transfer ellipse: periapsis and apoapsis are the two orbit radii.
    r_peri = min(r1, r2)
    r_apo = max(r1, r2)
    a_transfer = 0.5 * (r1 + r2)

    v_circ1 = _circular_velocity(r1, mu_km3_s2)
    v_circ2 = _circular_velocity(r2, mu_km3_s2)
    v_peri_transfer = _transfer_velocity(r_peri, a_transfer, mu_km3_s2)
    v_apo_transfer = _transfer_velocity(r_apo, a_transfer, mu_km3_s2)

    # Departure at r1, arrival at r2.  Sign depends on raising vs lowering.
    if r2 > r1:
        # Orbit raising: departure at r1 (transfer periapsis), arrival at r2
        # (transfer apoapsis).  Accelerate at both burns.
        dv1 = v_peri_transfer - v_circ1
        dv2 = v_circ2 - v_apo_transfer
    else:
        # Orbit lowering: departure at r1 (transfer apoapsis), arrival at r2
        # (transfer periapsis).  Decelerate at both burns.
        dv1 = v_circ1 - v_apo_transfer
        dv2 = v_peri_transfer - v_circ2

    total_delta_v = abs(dv1) + abs(dv2)
    # Transfer time is half the period of the transfer ellipse.
    transfer_time = math.pi * math.sqrt(a_transfer**3 / mu_km3_s2)

    impulse1 = DeltaV(
        vector_gcrs_km_s=(dv1, 0.0, 0.0),
        magnitude_km_s=abs(dv1),
        frame=ManeuverFrame.GCRS,
    )
    impulse2 = DeltaV(
        vector_gcrs_km_s=(dv2, 0.0, 0.0),
        magnitude_km_s=abs(dv2),
        frame=ManeuverFrame.GCRS,
    )

    assumptions = (
        "Two-body central gravity; circular, coplanar initial and final orbits.",
        "Impulsive (instantaneous) velocity changes.",
        "Impulse vectors expressed in GCRS along the transfer direction.",
        f"Gravitational parameter mu = {mu_km3_s2} km^3/s^2.",
        "Ideal transfer cost; perturbed trajectory costs may differ.",
    )

    return OrbitalTransferSolution(
        transfer_type="hohmann",
        departure_epoch=departure_epoch,
        arrival_epoch=None,
        total_delta_v_km_s=total_delta_v,
        impulses=(impulse1, impulse2),
        transfer_time_seconds=transfer_time,
        assumptions=assumptions,
        provenance=provenance or "Hohmann transfer, analytical two-body solution.",
    )


def bi_elliptic_transfer(
    *,
    radius_initial_km: float,
    radius_final_km: float,
    radius_intermediate_km: float,
    mu_km3_s2: float = EARTH_MU_KM3_S2,
    departure_epoch=None,
    provenance: str = "",
) -> OrbitalTransferSolution:
    """Design a three-impulse bi-elliptic transfer between circular coplanar orbits.

    The transfer uses an intermediate apsis radius ``rb``:

    1. Impulse at r1: enter first transfer ellipse (r1 -> rb).
    2. Impulse at rb: enter second transfer ellipse (rb -> r2).
    3. Impulse at r2: circularise into the final orbit.

    Args:
        radius_initial_km: Radius of the initial circular orbit [km].
        radius_final_km: Radius of the final circular orbit [km].
        radius_intermediate_km: Intermediate apsis radius [km]. Must exceed
            both r1 and r2.
        mu_km3_s2: Central-body gravitational parameter [km^3/s^2].
        departure_epoch: Epoch of the departure impulse.
        provenance: Calculation provenance.

    Returns:
        An :class:`OrbitalTransferSolution` with the three bi-elliptic impulses.

    Raises:
        ValueError: If any radius is invalid or the intermediate radius does
            not exceed both orbit radii.
    """
    r1 = _validate_positive_finite(radius_initial_km, "radius_initial_km")
    r2 = _validate_positive_finite(radius_final_km, "radius_final_km")
    rb = _validate_positive_finite(radius_intermediate_km, "radius_intermediate_km")
    if not math.isfinite(mu_km3_s2) or mu_km3_s2 <= 0.0:
        raise ValueError(f"gravitational parameter must be finite and positive, got {mu_km3_s2}.")
    if rb <= max(r1, r2):
        raise ValueError(
            "intermediate apsis radius must exceed both orbit radii for a bi-elliptic transfer."
        )
    if abs(r2 - r1) <= 1e-9 * max(r1, r2):
        raise ValueError(
            "initial and final orbits are identical; no bi-elliptic transfer required."
        )

    # First transfer ellipse: r1 -> rb.
    a1 = 0.5 * (r1 + rb)
    # Second transfer ellipse: rb -> r2.
    a2 = 0.5 * (rb + r2)

    v_circ1 = _circular_velocity(r1, mu_km3_s2)
    v_circ2 = _circular_velocity(r2, mu_km3_s2)

    # Impulse 1 at r1: enter first ellipse.
    if rb > r1:
        dv1 = _transfer_velocity(r1, a1, mu_km3_s2) - v_circ1  # raise apoapsis
    else:
        dv1 = v_circ1 - _transfer_velocity(r1, a1, mu_km3_s2)  # lower apoapsis

    # Impulse 2 at rb: transfer from first ellipse to second.
    v1_at_rb = _transfer_velocity(rb, a1, mu_km3_s2)
    v2_at_rb = _transfer_velocity(rb, a2, mu_km3_s2)
    dv2 = abs(v2_at_rb - v1_at_rb)

    # Impulse 3 at r2: circularise.
    if rb > r2:
        dv3 = v_circ2 - _transfer_velocity(r2, a2, mu_km3_s2)  # lower periapsis
    else:
        dv3 = _transfer_velocity(r2, a2, mu_km3_s2) - v_circ2  # raise periapsis

    total_delta_v = abs(dv1) + abs(dv2) + abs(dv3)
    # Total time: half-period of each transfer ellipse.
    transfer_time = math.pi * (math.sqrt(a1**3 / mu_km3_s2) + math.sqrt(a2**3 / mu_km3_s2))

    impulse1 = DeltaV(
        vector_gcrs_km_s=(dv1, 0.0, 0.0),
        magnitude_km_s=abs(dv1),
        frame=ManeuverFrame.GCRS,
    )
    impulse2 = DeltaV(
        vector_gcrs_km_s=(dv2, 0.0, 0.0),
        magnitude_km_s=abs(dv2),
        frame=ManeuverFrame.GCRS,
    )
    impulse3 = DeltaV(
        vector_gcrs_km_s=(dv3, 0.0, 0.0),
        magnitude_km_s=abs(dv3),
        frame=ManeuverFrame.GCRS,
    )

    assumptions = (
        "Two-body central gravity; circular, coplanar initial and final orbits.",
        "Impulsive (instantaneous) velocity changes.",
        "Three impulses at r1, intermediate apsis rb, and r2.",
        f"Intermediate apsis radius rb = {radius_intermediate_km} km.",
        f"Gravitational parameter mu = {mu_km3_s2} km^3/s^2.",
        "Ideal transfer cost; perturbed trajectory costs may differ.  A "
        "bi-elliptic transfer is not always more efficient than Hohmann.",
    )

    return OrbitalTransferSolution(
        transfer_type="bi_elliptic",
        departure_epoch=departure_epoch,
        arrival_epoch=None,
        total_delta_v_km_s=total_delta_v,
        impulses=(impulse1, impulse2, impulse3),
        transfer_time_seconds=transfer_time,
        assumptions=assumptions,
        provenance=provenance or "Bi-elliptic transfer, analytical two-body solution.",
    )


def plane_change_transfer(
    *,
    radius_initial_km: float,
    inclination_change_rad: float,
    mu_km3_s2: float = EARTH_MU_KM3_S2,
    departure_epoch=None,
    provenance: str = "",
) -> OrbitalTransferSolution:
    """Design a pure plane-change impulse for a circular orbit.

    The impulse rotates the velocity vector through the plane-change angle at
    (approximately) constant speed, so the delta-v magnitude is

        dv = 2 * v * sin(delta_i / 2)

    where ``v`` is the circular speed and ``delta_i`` the total plane-change
    angle.  A 180-degree plane change is the most expensive and requires
    ``dv = 2 * v``.

    Args:
        radius_initial_km: Radius of the circular orbit [km].
        inclination_change_rad: Total plane-change angle [rad], 0 < delta <= pi.
        mu_km3_s2: Central-body gravitational parameter [km^3/s^2].
        departure_epoch: Epoch of the plane-change impulse.
        provenance: Calculation provenance.

    Returns:
        An :class:`OrbitalTransferSolution` with a single plane-change impulse.

    Raises:
        ValueError: If the radius is invalid or the plane-change angle is
            outside the supported range.
    """
    r = _validate_positive_finite(radius_initial_km, "radius_initial_km")
    delta_i = float(inclination_change_rad)
    if not math.isfinite(mu_km3_s2) or mu_km3_s2 <= 0.0:
        raise ValueError(f"gravitational parameter must be finite and positive, got {mu_km3_s2}.")
    if not math.isfinite(delta_i) or delta_i <= 0.0 or delta_i > math.pi:
        raise ValueError(f"plane-change angle must be in (0, pi] radians, got {delta_i}.")

    v_circ = _circular_velocity(r, mu_km3_s2)
    dv = 2.0 * v_circ * math.sin(delta_i / 2.0)

    impulse = DeltaV(
        vector_gcrs_km_s=(0.0, dv, 0.0),
        magnitude_km_s=dv,
        frame=ManeuverFrame.GCRS,
    )

    assumptions = (
        "Two-body central gravity; circular orbit.",
        "Impulsive (instantaneous) velocity change.",
        "Plane change at constant orbital speed (no radius change at the burn).",
        "Impulse vector expressed in GCRS, perpendicular to the velocity.",
        f"Plane-change angle = {delta_i:.6f} rad.",
        f"Gravitational parameter mu = {mu_km3_s2} km^3/s^2.",
    )

    return OrbitalTransferSolution(
        transfer_type="plane_change",
        departure_epoch=departure_epoch,
        arrival_epoch=None,
        total_delta_v_km_s=dv,
        impulses=(impulse,),
        transfer_time_seconds=None,
        assumptions=assumptions,
        provenance=provenance or "Pure plane change, analytical two-body solution.",
    )


def combined_plane_change_transfer(
    *,
    radius_initial_km: float,
    radius_final_km: float,
    inclination_change_rad: float,
    mu_km3_s2: float = EARTH_MU_KM3_S2,
    departure_epoch=None,
    provenance: str = "",
) -> OrbitalTransferSolution:
    """Design a combined Hohmann plane-change transfer.

    Performs the Hohmann orbit change and folds the entire plane change into
    the departure impulse, the classic combined plane-change maneuver: doing
    the plane change with the apogee-raising burn avoids a separate impulse.

    The departure impulse is the vector difference between the circular
    velocity and the transfer-ellipse perihelion velocity with the plane
    change angle ``delta_i`` between them::

        dv1 = sqrt(v_circ1**2 + v_peri**2
                   - 2 * v_circ1 * v_peri * cos(delta_i))

    The arrival impulse is the plain Hohmann circularisation in the new plane
    (no additional plane change)::

        dv2 = |v_circ2 - v_apo|

    Args:
        radius_initial_km: Radius of the initial circular orbit [km].
        radius_final_km: Radius of the final circular orbit [km].
        inclination_change_rad: Total plane-change angle [rad], 0 < delta <= pi.
        mu_km3_s2: Central-body gravitational parameter [km^3/s^2].
        departure_epoch: Epoch of the departure impulse.
        provenance: Calculation provenance.

    Returns:
        An :class:`OrbitalTransferSolution` with two impulses.

    Raises:
        ValueError: If any radius is invalid, the orbits are identical, or the
            plane-change angle is outside the supported range.
    """
    r1 = _validate_positive_finite(radius_initial_km, "radius_initial_km")
    r2 = _validate_positive_finite(radius_final_km, "radius_final_km")
    delta_i = float(inclination_change_rad)
    if not math.isfinite(mu_km3_s2) or mu_km3_s2 <= 0.0:
        raise ValueError(f"gravitational parameter must be finite and positive, got {mu_km3_s2}.")
    if abs(r2 - r1) <= 1e-9 * max(r1, r2):
        raise ValueError("initial and final orbits are identical; no transfer required.")
    if not math.isfinite(delta_i) or delta_i <= 0.0 or delta_i > math.pi:
        raise ValueError(f"plane-change angle must be in (0, pi] radians, got {delta_i}.")

    r_peri = min(r1, r2)
    r_apo = max(r1, r2)
    a_transfer = 0.5 * (r1 + r2)

    v_circ1 = _circular_velocity(r1, mu_km3_s2)
    v_circ2 = _circular_velocity(r2, mu_km3_s2)
    v_peri_transfer = _transfer_velocity(r_peri, a_transfer, mu_km3_s2)
    v_apo_transfer = _transfer_velocity(r_apo, a_transfer, mu_km3_s2)

    cos_delta = math.cos(delta_i)

    # Combined departure impulse (orbit change + plane change), vector magnitude.
    dv1 = math.sqrt(v_circ1**2 + v_peri_transfer**2 - 2.0 * v_circ1 * v_peri_transfer * cos_delta)

    # Arrival impulse: plain circularisation in the new plane.
    dv2 = abs(v_circ2 - v_apo_transfer)

    total_delta_v = dv1 + dv2
    transfer_time = math.pi * math.sqrt(a_transfer**3 / mu_km3_s2)

    impulse1 = DeltaV(
        vector_gcrs_km_s=(0.0, dv1, 0.0),
        magnitude_km_s=dv1,
        frame=ManeuverFrame.GCRS,
    )
    impulse2 = DeltaV(
        vector_gcrs_km_s=(0.0, dv2, 0.0),
        magnitude_km_s=dv2,
        frame=ManeuverFrame.GCRS,
    )

    assumptions = (
        "Two-body central gravity; circular initial and final orbits.",
        "Impulsive (instantaneous) velocity changes.",
        "Plane change folded entirely into the departure impulse (combined maneuver).",
        "Arrival impulse is a plain circularisation in the new plane.",
        f"Plane-change angle = {delta_i:.6f} rad.",
        f"Gravitational parameter mu = {mu_km3_s2} km^3/s^2.",
    )

    return OrbitalTransferSolution(
        transfer_type="combined_plane_change",
        departure_epoch=departure_epoch,
        arrival_epoch=None,
        total_delta_v_km_s=total_delta_v,
        impulses=(impulse1, impulse2),
        transfer_time_seconds=transfer_time,
        assumptions=assumptions,
        provenance=provenance
        or "Combined Hohmann plane-change transfer, analytical two-body solution.",
    )
