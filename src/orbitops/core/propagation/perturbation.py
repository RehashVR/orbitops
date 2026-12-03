"""Perturbation analysis: comparing trajectories under different force models.

Provides reusable functionality for comparing orbital trajectories propagated
under different force configurations (e.g. two-body analytic vs numerical
central gravity, central+J2, central+J2+drag, etc.).

The comparison is performed at the final epoch of each trajectory, assuming
both cover the same propagation interval.  Metrics include position and
velocity differences, classical orbital element variations (where defined),
specific orbital energy and angular momentum differences.

Classical orbital elements that are undefined (circular/equatorial
singularities) are reported as ``None`` rather than manufactured values.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from ..constants import EARTH_MU_KM3_S2
from ..orbital_elements import OrbitalElements
from ..orbital_mechanics import state_vector_to_coe
from ..state_vectors import StateVector, state_vector_magnitude
from .numerical import NumericalPropagationResult

__all__ = [
    "TrajectoryComparison",
    "compare_trajectories",
]


@dataclass(frozen=True)
class TrajectoryComparison:
    """Comparison metrics between two trajectories.

    Attributes:
        label_a: Label for the first trajectory.
        label_b: Label for the second trajectory.
        position_difference_km: Difference in final position [km].
        velocity_difference_km_s: Difference in final velocity [km/s].
        semi_major_axis_difference_km: Difference in semi-major axis [km].
        eccentricity_difference: Difference in eccentricity.
        inclination_difference_deg: Difference in inclination [deg].
        raan_difference_deg: Difference in RAAN [deg] (None if undefined).
        arg_of_perigee_difference_deg: Difference in argument of perigee [deg]
            (None if undefined).
        specific_energy_difference_km2_s2: Difference in specific orbital
            energy [km^2/s^2].
        angular_momentum_difference_km2_s: Difference in angular momentum
            magnitude [km^2/s].
    """

    label_a: str
    label_b: str
    position_difference_km: float
    velocity_difference_km_s: float
    semi_major_axis_difference_km: float
    eccentricity_difference: float
    inclination_difference_deg: float
    raan_difference_deg: float | None
    arg_of_perigee_difference_deg: float | None
    specific_energy_difference_km2_s2: float
    angular_momentum_difference_km2_s: float


def _coe_from_state(
    position_km: tuple[float, float, float],
    velocity_km_s: tuple[float, float, float],
) -> OrbitalElements:
    return state_vector_to_coe(StateVector(*position_km, *velocity_km_s))


def _specific_energy(
    position_km: tuple[float, float, float],
    velocity_km_s: tuple[float, float, float],
    mu: float = EARTH_MU_KM3_S2,
) -> float:
    r = state_vector_magnitude(position_km)
    v2 = sum(c * c for c in velocity_km_s)
    return 0.5 * v2 - mu / r


def _angular_momentum(
    position_km: tuple[float, float, float],
    velocity_km_s: tuple[float, float, float],
) -> float:
    x, y, z = position_km
    vx, vy, vz = velocity_km_s
    hx = y * vz - z * vy
    hy = z * vx - x * vz
    hz = x * vy - y * vx
    return math.sqrt(hx * hx + hy * hy + hz * hz)


def _safe_float_difference(a: float | None, b: float | None) -> float | None:
    if a is None or b is None:
        return None
    return b - a


def compare_trajectories(
    result_a: NumericalPropagationResult,
    result_b: NumericalPropagationResult,
    label_a: str = "A",
    label_b: str = "B",
) -> TrajectoryComparison:
    """Compare two numerical propagation results.

    Args:
        result_a: First trajectory result.
        result_b: Second trajectory result.
        label_a: Label for the first trajectory.
        label_b: Label for the second trajectory.

    Returns:
        A :class:`TrajectoryComparison` with the difference metrics.
        Undefined classical elements (circular/equatorial singularities) are
        reported as ``None``.
    """
    pa = result_a.positions_gcrs_km[-1]
    va = result_a.velocities_gcrs_km_s[-1]
    pb = result_b.positions_gcrs_km[-1]
    vb = result_b.velocities_gcrs_km_s[-1]

    position_difference_km = max(abs(pa[i] - pb[i]) for i in range(3))
    velocity_difference_km_s = max(abs(va[i] - vb[i]) for i in range(3))

    coa = _coe_from_state(pa, va)
    cob = _coe_from_state(pb, vb)

    semi_major_axis_difference_km = cob.a - coa.a
    eccentricity_difference = cob.e - coa.e
    inclination_difference_deg = math.degrees(cob.i - coa.i)

    raan_difference_deg = _safe_float_difference(coa.raan, cob.raan)
    if raan_difference_deg is not None:
        raan_difference_deg = math.degrees(raan_difference_deg)
    argp_difference_deg = _safe_float_difference(coa.argp, cob.argp)
    if argp_difference_deg is not None:
        argp_difference_deg = math.degrees(argp_difference_deg)

    energy_a = _specific_energy(pa, va)
    energy_b = _specific_energy(pb, vb)
    specific_energy_difference_km2_s2 = energy_b - energy_a

    h_a = _angular_momentum(pa, va)
    h_b = _angular_momentum(pb, vb)
    angular_momentum_difference_km2_s = h_b - h_a

    return TrajectoryComparison(
        label_a=label_a,
        label_b=label_b,
        position_difference_km=position_difference_km,
        velocity_difference_km_s=velocity_difference_km_s,
        semi_major_axis_difference_km=semi_major_axis_difference_km,
        eccentricity_difference=eccentricity_difference,
        inclination_difference_deg=inclination_difference_deg,
        raan_difference_deg=raan_difference_deg,
        arg_of_perigee_difference_deg=argp_difference_deg,
        specific_energy_difference_km2_s2=specific_energy_difference_km2_s2,
        angular_momentum_difference_km2_s=angular_momentum_difference_km2_s,
    )
