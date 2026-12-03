"""Propellant and spacecraft mass budgeting using the ideal rocket equation.

Implements the ideal rocket equation for impulsive maneuver sequences:

    Delta-v = Isp * g0 * ln(m_initial / m_final)

Therefore:

    m_final = m_initial * exp(-Delta-v / (Isp * g0))
    m_propellant = m_initial - m_final

where g0 = 9.80665 m/s^2 is the standard gravity.

Unit convention (project-wide):
- Mass: kilograms (kg).
- Specific impulse: seconds (s).
- Delta-v: kilometres per second (km/s) internally; converted to m/s for
  the rocket equation.
- g0 = 9.80665 m/s^2 (standard gravity).

For maneuver sequences:
1. Calculate the propellant requirement for each burn.
2. Update spacecraft mass after each burn.
3. Use the updated mass for subsequent burns.
4. Reject sequences that violate the specified dry-mass limit.
5. Preserve each maneuver's specific impulse assumption.
"""

from __future__ import annotations

import math
from typing import Optional, Sequence

#: Standard gravity [m/s^2], used by the rocket equation.
STANDARD_GRAVITY_M_S2 = 9.80665


def final_mass(
    initial_mass_kg: float,
    delta_v_km_s: float,
    specific_impulse_s: float,
    g0_m_s2: float = STANDARD_GRAVITY_M_S2,
) -> float:
    """Compute the final spacecraft mass after a single burn.

    Uses the ideal rocket equation:

        Delta-v = Isp * g0 * ln(m_initial / m_final)

    so that

        m_final = m_initial * exp(-Delta-v / (Isp * g0))

    The delta-v is converted from km/s to m/s internally.

    Args:
        initial_mass_kg: Spacecraft mass before the burn [kg].
        delta_v_km_s: Delta-v of the burn [km/s].
        specific_impulse_s: Specific impulse of the engine [s].
        g0_m_s2: Standard gravity [m/s^2].  Defaults to 9.80665.

    Returns:
        Final spacecraft mass after the burn [kg].

    Raises:
        ValueError: If any input is non-finite or negative where required.
    """
    if not math.isfinite(initial_mass_kg) or initial_mass_kg <= 0.0:
        raise ValueError(f"initial mass must be finite and positive, got {initial_mass_kg}.")
    if not math.isfinite(delta_v_km_s):
        raise ValueError(f"delta-v must be finite, got {delta_v_km_s}.")
    if delta_v_km_s < 0.0:
        raise ValueError(f"delta-v must be non-negative, got {delta_v_km_s}.")
    if not math.isfinite(specific_impulse_s) or specific_impulse_s <= 0.0:
        raise ValueError(f"specific impulse must be finite and positive, got {specific_impulse_s}.")
    if not math.isfinite(g0_m_s2) or g0_m_s2 <= 0.0:
        raise ValueError(f"standard gravity must be finite and positive, got {g0_m_s2}.")

    # Convert delta-v from km/s to m/s for the rocket equation
    delta_v_m_s = delta_v_km_s * 1000.0

    # m_final = m_initial * exp(-Delta-v / (Isp * g0))
    exponent = -delta_v_m_s / (specific_impulse_s * g0_m_s2)
    final_mass_kg = initial_mass_kg * math.exp(exponent)

    return final_mass_kg


def propellant_consumed(
    initial_mass_kg: float,
    delta_v_km_s: float,
    specific_impulse_s: float,
    g0_m_s2: float = STANDARD_GRAVITY_M_S2,
) -> float:
    """Compute the propellant consumed by a single burn.

    Args:
        initial_mass_kg: Spacecraft mass before the burn [kg].
        delta_v_km_s: Delta-v of the burn [km/s].
        specific_impulse_s: Specific impulse of the engine [s].
        g0_m_s2: Standard gravity [m/s^2].  Defaults to 9.80665.

    Returns:
        Propellant consumed [kg] = initial_mass - final_mass.

    Raises:
        ValueError: If any input is non-finite or negative where required.
    """
    final = final_mass(initial_mass_kg, delta_v_km_s, specific_impulse_s, g0_m_s2)
    return initial_mass_kg - final


def burn_budget(
    initial_mass_kg: float,
    delta_v_km_s: float,
    specific_impulse_s: float,
    *,
    g0_m_s2: float = STANDARD_GRAVITY_M_S2,
    dry_mass_limit_kg: Optional[float] = None,
) -> dict:
    """Compute a complete propellant budget for a single burn.

    Args:
        initial_mass_kg: Spacecraft mass before the burn [kg].
        delta_v_km_s: Delta-v of the burn [km/s].
        specific_impulse_s: Specific impulse of the engine [s].
        g0_m_s2: Standard gravity [m/s^2].  Defaults to 9.80665.
        dry_mass_limit_kg: Optional dry-mass lower bound [kg].

    Returns:
        Dictionary with keys:
            "initial_mass_kg": Initial spacecraft mass [kg].
            "final_mass_kg": Final spacecraft mass after the burn [kg].
            "propellant_consumed_kg": Propellant consumed by the burn [kg].
            "propellant_remaining_kg": Propellant remaining after the burn [kg].
            "specific_impulse_s": Specific impulse used [s].
            "delta_v_km_s": Delta-v of the burn [km/s].
            "dry_mass_limit_kg": Specified dry-mass limit [kg], or None.
            "within_dry_mass_limit": Whether final mass >= dry mass limit.

    Raises:
        ValueError: If any input is non-finite or negative where required.
    """
    if dry_mass_limit_kg is not None:
        if not math.isfinite(dry_mass_limit_kg) or dry_mass_limit_kg < 0.0:
            raise ValueError(
                f"dry mass limit must be finite and non-negative, got {dry_mass_limit_kg}."
            )
        if dry_mass_limit_kg > initial_mass_kg:
            raise ValueError(
                f"dry mass limit ({dry_mass_limit_kg} kg) exceeds "
                f"initial mass ({initial_mass_kg} kg)."
            )

    final_m = final_mass(initial_mass_kg, delta_v_km_s, specific_impulse_s, g0_m_s2)
    propellant_used = initial_mass_kg - final_m
    remaining = initial_mass_kg - propellant_used  # final_m by another name
    within_limit = (dry_mass_limit_kg is None) or (final_m >= dry_mass_limit_kg)

    return {
        "initial_mass_kg": initial_mass_kg,
        "final_mass_kg": final_m,
        "propellant_consumed_kg": propellant_used,
        "propellant_remaining_kg": remaining,
        "specific_impulse_s": specific_impulse_s,
        "delta_v_km_s": delta_v_km_s,
        "dry_mass_limit_kg": dry_mass_limit_kg,
        "within_dry_mass_limit": within_limit,
    }


def sequence_budget(
    initial_mass_kg: float,
    maneuvers: Sequence[dict],
    *,
    g0_m_s2: float = STANDARD_GRAVITY_M_S2,
    dry_mass_limit_kg: Optional[float] = None,
) -> dict:
    """Compute the propellant budget for a maneuver sequence.

    For each burn in sequence:
    1. Calculate the propellant requirement using the current spacecraft mass.
    2. Update the spacecraft mass after the burn.
    3. Use the updated mass for subsequent burns.
    4. Reject the sequence if the final mass falls below the dry-mass limit.

    Args:
        initial_mass_kg: Initial spacecraft mass before the first burn [kg].
        maneuvers: Sequence of maneuver dicts, each containing at least
            "delta_v_km_s" and "specific_impulse_s" keys.
        g0_m_s2: Standard gravity [m/s^2].  Defaults to 9.80665.
        dry_mass_limit_kg: Optional dry-mass lower bound [kg].

    Returns:
        Dictionary with keys:
            "initial_mass_kg": Initial spacecraft mass [kg].
            "final_mass_kg": Final spacecraft mass after all burns [kg].
            "total_propellant_consumed_kg": Total propellant consumed [kg].
            "per_burn": List of burn budget dicts.
            "within_dry_mass_limit": Whether final mass >= dry mass limit.

    Raises:
        ValueError: If any maneuver has invalid inputs or the sequence
                    violates the dry-mass limit.
    """
    mass = initial_mass_kg
    total_propellant = 0.0
    per_burn = []

    for i, maneuver in enumerate(maneuvers):
        delta_v = maneuver.get("delta_v_km_s")
        isp = maneuver.get("specific_impulse_s")

        if delta_v is None:
            raise ValueError(f"Maneuver at index {i} missing 'delta_v_km_s'.")
        if isp is None:
            raise ValueError(f"Maneuver at index {i} missing 'specific_impulse_s'.")

        # Compute the burn budget
        budget = burn_budget(
            mass,
            delta_v,
            isp,
            g0_m_s2=g0_m_s2,
            dry_mass_limit_kg=dry_mass_limit_kg if i == 0 else None,
        )

        # Check dry-mass limit after each burn
        if dry_mass_limit_kg is not None and not budget["within_dry_mass_limit"]:
            raise ValueError(
                f"Sequence violates dry-mass limit after burn {i + 1}: "
                f"final mass {budget['final_mass_kg']:.2f} kg < "
                f"dry mass limit {dry_mass_limit_kg} kg."
            )

        mass = budget["final_mass_kg"]
        total_propellant += budget["propellant_consumed_kg"]
        per_burn.append(budget)

    return {
        "initial_mass_kg": initial_mass_kg,
        "final_mass_kg": mass,
        "total_propellant_consumed_kg": total_propellant,
        "per_burn": per_burn,
        "within_dry_mass_limit": mass >= (dry_mass_limit_kg or 0.0),
    }
