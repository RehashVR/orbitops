"""Delta-v budgeting for maneuver sequences.

Implements scalar delta-v budgeting where the total mission delta-v budget
is the sum of individual maneuver magnitudes.  Velocity changes from different
epochs are never vector-summed directly.

Unit convention (project-wide):
- Delta-v: kilometres per second (km/s) internally.
- All magnitudes are non-negative.
"""

from __future__ import annotations

import math
from typing import Sequence, Tuple


def delta_v_magnitude(dv: tuple[float, float, float]) -> float:
    """Compute the magnitude of a delta-v vector.

    Args:
        dv: Delta-v vector [km/s].

    Returns:
        The scalar magnitude of the delta-v [km/s].
    """
    return math.sqrt(sum(c * c for c in dv))


def total_delta_v(maneuvers: Sequence[tuple[float, float, float]]) -> float:
    """Compute the total scalar delta-v budget from a list of delta-v vectors.

    The total is the sum of individual magnitudes.  Vector directions are
    ignored; only magnitudes are summed.  This ensures that delta-v changes
    from different epochs are not incorrectly cancelled.

    Args:
        maneuvers: Sequence of delta-v vectors [km/s].

    Returns:
        Total scalar delta-v budget [km/s].

    Raises:
        ValueError: If any delta-v vector contains non-finite components.
    """
    total = 0.0
    for i, dv in enumerate(maneuvers):
        if not all(math.isfinite(c) for c in dv):
            raise ValueError(f"delta-v vector at index {i} contains non-finite components.")
        total += delta_v_magnitude(dv)
    return total


def cumulative_delta_v(maneuvers: Sequence[tuple[float, float, float]]) -> Tuple[float, ...]:
    """Compute the cumulative delta-v after each maneuver.

    Args:
        maneuvers: Sequence of delta-v vectors [km/s].

    Returns:
        Cumulative delta-v after each maneuver [km/s], as a tuple.

    Raises:
        ValueError: If any delta-v vector contains non-finite components.
    """
    cumulative = []
    running_total = 0.0
    for i, dv in enumerate(maneuvers):
        if not all(math.isfinite(c) for c in dv):
            raise ValueError(f"delta-v vector at index {i} contains non-finite components.")
        running_total += delta_v_magnitude(dv)
        cumulative.append(running_total)
    return tuple(cumulative)


def per_maneuver_delta_v(maneuvers: Sequence[tuple[float, float, float]]) -> Tuple[float, ...]:
    """Compute the delta-v magnitude of each individual maneuver.

    Args:
        maneuvers: Sequence of delta-v vectors [km/s].

    Returns:
        Delta-v magnitude of each maneuver [km/s], as a tuple.

    Raises:
        ValueError: If any delta-v vector contains non-finite components.
    """
    magnitudes = []
    for i, dv in enumerate(maneuvers):
        if not all(math.isfinite(c) for c in dv):
            raise ValueError(f"delta-v vector at index {i} contains non-finite components.")
        magnitudes.append(delta_v_magnitude(dv))
    return tuple(magnitudes)


def delta_v_budget(
    maneuvers: Sequence[tuple[float, float, float]],
) -> dict:
    """Generate a complete delta-v budget dictionary for a sequence of maneuvers.

    Args:
        maneuvers: Sequence of delta-v vectors [km/s].

    Returns:
        Dictionary with keys:
            "total_delta_v_km_s": Total scalar delta-v budget [km/s].
            "per_maneuver_delta_v_km_s": Per-maneuver delta-v magnitudes [km/s].
            "cumulative_delta_v_km_s": Cumulative delta-v after each maneuver [km/s].
    """
    return {
        "total_delta_v_km_s": total_delta_v(maneuvers),
        "per_maneuver_delta_v_km_s": per_maneuver_delta_v(maneuvers),
        "cumulative_delta_v_km_s": cumulative_delta_v(maneuvers),
    }
