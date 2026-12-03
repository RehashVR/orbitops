"""Maneuver data models.

Strongly typed, immutable models for impulsive maneuver analysis.  Every
maneuver preserves its epoch, reference frame, pre-maneuver state, delta-v
vector and magnitude, post-maneuver state, maneuver type and calculation
provenance.

Unit convention (project-wide):
- Position: kilometres (km)
- Velocity: kilometres per second (km/s)
- Time: seconds (s)
- Gravitational parameter: kilometres cubed per second squared (km^3/s^2)
- Mass: kilograms (kg)
- Delta-v: kilometres per second (km/s)
- Angles: radians (rad) internally
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from orbitops.core.state import FramedState

__all__ = [
    "STANDARD_GRAVITY_M_S2",
    "ManeuverType",
    "ManeuverFrame",
    "DeltaV",
    "ImpulsiveManeuver",
    "ManeuverExecutionResult",
    "OrbitalTransferSolution",
    "PropellantBudget",
    "ManeuverSequence",
    "ManeuverDeltaVBudget",
]

#: Standard gravity [m/s^2], used by the rocket equation.
STANDARD_GRAVITY_M_S2 = 9.80665


class ManeuverType:
    """Classification of an impulsive maneuver."""

    PROGRADE = "prograde"
    RETROGRADE = "retrograde"
    RADIAL = "radial"
    NORMAL = "normal"
    PLANE_CHANGE = "plane_change"
    HOHMANN_DEPARTURE = "hohmann_departure"
    HOHMANN_ARRIVAL = "hohmann_arrival"
    BI_ELLIPTIC_FIRST = "bi_elliptic_first"
    BI_ELLIPTIC_SECOND = "bi_elliptic_second"
    BI_ELLIPTIC_THIRD = "bi_elliptic_third"
    LAMBERT_DEPARTURE = "lambert_departure"
    LAMBERT_ARRIVAL = "lambert_arrival"
    CUSTOM = "custom"


class ManeuverFrame:
    """Reference frame in which a delta-v is expressed."""

    GCRS = "GCRS"
    RTN = "RTN"


@dataclass(frozen=True)
class DeltaV:
    """A delta-v vector with magnitude and frame.

    Attributes:
        vector_gcrs_km_s: Delta-v vector in GCRS [km/s].
        magnitude_km_s: Magnitude of the delta-v [km/s].
        frame: Frame in which the delta-v was originally specified
            ("GCRS" or "RTN").
        vector_rtn_km_s: Delta-v in RTN components, if the maneuver was
            specified in RTN; otherwise None.
    """

    vector_gcrs_km_s: tuple[float, float, float]
    magnitude_km_s: float
    frame: str
    vector_rtn_km_s: tuple[float, float, float] | None = None

    def __post_init__(self) -> None:
        if not all(math.isfinite(c) for c in self.vector_gcrs_km_s):
            raise ValueError("delta-v vector components must be finite.")
        if not math.isfinite(self.magnitude_km_s) or self.magnitude_km_s < 0.0:
            raise ValueError(
                f"delta-v magnitude must be finite and non-negative, got {self.magnitude_km_s}."
            )
        if self.frame not in (ManeuverFrame.GCRS, ManeuverFrame.RTN):
            raise ValueError(f"delta-v frame must be 'GCRS' or 'RTN', got {self.frame!r}.")
        # The magnitude is checked against the vector in the frame it was
        # specified in.  For an RTN delta-v the GCRS vector is a zero
        # placeholder until the maneuver is applied to a specific pre-state,
        # so the RTN components define the magnitude instead.
        if self.frame == ManeuverFrame.RTN and self.vector_rtn_km_s is not None:
            reference = self.vector_rtn_km_s
        else:
            reference = self.vector_gcrs_km_s
        expected = math.sqrt(reference[0] ** 2 + reference[1] ** 2 + reference[2] ** 2)
        if abs(expected - self.magnitude_km_s) > 1e-9 * max(1.0, expected):
            raise ValueError(
                f"delta-v magnitude {self.magnitude_km_s} does not match the "
                f"vector norm {expected}."
            )


@dataclass(frozen=True)
class ImpulsiveManeuver:
    """An impulsive (instantaneous) velocity change.

    Attributes:
        maneuver_type: Classification of the maneuver.
        epoch: Maneuver epoch as an astropy ``Time``.
        frame: Reference frame of the delta-v ("GCRS" or "RTN").
        delta_v: The applied delta-v (vector, magnitude, frame).
        pre_state: Spacecraft state immediately before the maneuver.
        post_state: Spacecraft state immediately after the maneuver.
        delta_specific_energy_km2_s2: Change in specific orbital energy
            [km^2/s^2].
        delta_angular_momentum_km2_s: Change in angular momentum magnitude
            [km^2/s].
        provenance: Human-readable description of how the maneuver was
            calculated.
    """

    maneuver_type: str
    epoch: object
    frame: str
    delta_v: DeltaV
    pre_state: FramedState
    post_state: FramedState
    delta_specific_energy_km2_s2: float
    delta_angular_momentum_km2_s: float
    provenance: str

    def __post_init__(self) -> None:
        if self.frame not in (ManeuverFrame.GCRS, ManeuverFrame.RTN):
            raise ValueError(f"maneuver frame must be 'GCRS' or 'RTN', got {self.frame!r}.")
        if self.pre_state.frame != self.post_state.frame:
            raise ValueError("pre- and post-maneuver states must share a reference frame.")
        # ``frame`` records how the delta-v was *expressed* ("GCRS" or "RTN"),
        # which is a different concept from the pre/post state reference frame
        # ("GCRS", "TEME", "ITRS").  An RTN-expressed delta-v applied to a GCRS
        # state is valid, so the two are intentionally not required to match;
        # the pre/post reference-frame invariant above is the frame guarantee.


@dataclass(frozen=True)
class ManeuverExecutionResult:
    """Result of applying a single impulsive maneuver.

    Attributes:
        maneuver: The maneuver that was applied.
        post_state: Resulting spacecraft state after the maneuver.
    """

    maneuver: ImpulsiveManeuver
    post_state: FramedState


@dataclass(frozen=True)
class OrbitalTransferSolution:
    """A classical impulsive orbital transfer solution.

    Attributes:
        transfer_type: "hohmann", "bi_elliptic", "plane_change", "lambert".
        departure_epoch: Epoch of the departure impulse as an astropy ``Time``.
        arrival_epoch: Epoch of the arrival impulse (None for plane change).
        total_delta_v_km_s: Total scalar delta-v budget [km/s].
        impulses: Ordered list of impulses (DeltaV each).
        transfer_time_seconds: Time of flight [s].
        assumptions: Physical and mathematical assumptions applied.
        provenance: Calculation provenance.
    """

    transfer_type: str
    departure_epoch: object
    arrival_epoch: object | None
    total_delta_v_km_s: float
    impulses: tuple[DeltaV, ...]
    transfer_time_seconds: float | None
    assumptions: tuple[str, ...]
    provenance: str

    def __post_init__(self) -> None:
        if not math.isfinite(self.total_delta_v_km_s) or self.total_delta_v_km_s < 0.0:
            raise ValueError(
                f"total delta-v must be finite and non-negative, got {self.total_delta_v_km_s}."
            )


@dataclass(frozen=True)
class PropellantBudget:
    """Rocket-equation propellant mass budget for a maneuver or sequence.

    Uses the ideal rocket equation:

        Delta-v = Isp * g0 * ln(m_initial / m_final)

    so that

        m_final = m_initial * exp(-Delta-v / (Isp * g0))
        m_propellant = m_initial - m_final

    Attributes:
        initial_mass_kg: Spacecraft mass before the burn [kg].
        final_mass_kg: Spacecraft mass after the burn [kg].
        propellant_consumed_kg: Propellant consumed by the burn [kg].
        propellant_remaining_kg: Propellant remaining after the burn [kg].
        specific_impulse_s: Specific impulse used [s].
        delta_v_km_s: Delta-v of the burn [km/s].
        dry_mass_limit_kg: Optional dry-mass lower bound [kg].
        within_dry_mass_limit: Whether final mass >= dry mass limit.
    """

    initial_mass_kg: float
    final_mass_kg: float
    propellant_consumed_kg: float
    propellant_remaining_kg: float
    specific_impulse_s: float
    delta_v_km_s: float
    dry_mass_limit_kg: float | None
    within_dry_mass_limit: bool

    def __post_init__(self) -> None:
        for name, value in (
            ("initial_mass_kg", self.initial_mass_kg),
            ("final_mass_kg", self.final_mass_kg),
            ("propellant_consumed_kg", self.propellant_consumed_kg),
            ("propellant_remaining_kg", self.propellant_remaining_kg),
            ("specific_impulse_s", self.specific_impulse_s),
            ("delta_v_km_s", self.delta_v_km_s),
        ):
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative, got {value}.")
        if self.dry_mass_limit_kg is not None and (
            not math.isfinite(self.dry_mass_limit_kg) or self.dry_mass_limit_kg < 0.0
        ):
            raise ValueError("dry_mass_limit_kg must be finite and non-negative.")


@dataclass(frozen=True)
class ManeuverDeltaVBudget:
    """Scalar delta-v budget for a maneuver or sequence.

    The total budget is the sum of individual maneuver magnitudes unless an
    explicitly defined alternative metric is requested.  Velocity changes from
    different epochs are never vector-summed directly.

    Attributes:
        total_delta_v_km_s: Total scalar delta-v budget [km/s].
        per_maneuver_delta_v_km_s: Delta-v magnitude of each maneuver [km/s].
        cumulative_delta_v_km_s: Cumulative delta-v after each maneuver [km/s].
        maneuver_types: Classification of each maneuver.
    """

    total_delta_v_km_s: float
    per_maneuver_delta_v_km_s: tuple[float, ...]
    cumulative_delta_v_km_s: tuple[float, ...]
    maneuver_types: tuple[str, ...]

    def __post_init__(self) -> None:
        if not math.isfinite(self.total_delta_v_km_s) or self.total_delta_v_km_s < 0.0:
            raise ValueError(
                f"total delta-v must be finite and non-negative, got {self.total_delta_v_km_s}."
            )
        if len(self.per_maneuver_delta_v_km_s) != len(self.cumulative_delta_v_km_s):
            raise ValueError("per-maneuver and cumulative delta-v lists differ in length.")
        if len(self.per_maneuver_delta_v_km_s) != len(self.maneuver_types):
            raise ValueError("per-maneuver delta-v and maneuver-types differ in length.")
        for value in self.per_maneuver_delta_v_km_s:
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(
                    f"per-maneuver delta-v must be finite and non-negative, got {value}."
                )


@dataclass(frozen=True)
class ManeuverSequence:
    """An ordered sequence of impulsive maneuvers.

    Attributes:
        maneuvers: Maneuvers in chronological execution order.
        total_delta_v_km_s: Total scalar delta-v of the sequence [km/s].
        total_transfer_time_seconds: Total time of flight [s].
        final_state: Spacecraft state after the final maneuver (and any final
            coast to the analysis epoch).
        assumptions: Physical and mathematical assumptions applied.
        provenance: Calculation provenance.
    """

    maneuvers: tuple[ImpulsiveManeuver, ...]
    total_delta_v_km_s: float
    total_transfer_time_seconds: float
    final_state: FramedState
    assumptions: tuple[str, ...]
    provenance: str

    def __post_init__(self) -> None:
        if not math.isfinite(self.total_delta_v_km_s) or self.total_delta_v_km_s < 0.0:
            raise ValueError(
                f"total delta-v must be finite and non-negative, got {self.total_delta_v_km_s}."
            )
