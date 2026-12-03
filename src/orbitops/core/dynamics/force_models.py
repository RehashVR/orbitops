"""Force model interface and composition utilities.

Force models are stateless, pure functions of the spacecraft state and
environment at a single epoch.  Each model returns an acceleration vector in
GCRS [km/s^2] and carries metadata describing its parameters and assumptions.

Design notes
------------
- Force models never mutate their inputs and never read mutable global
  configuration.
- Models are independently testable: each exposes an ``evaluate`` method
  that takes an epoch, a GCRS position and a GCRS velocity.
- Composed accelerations sum the individual contributions exactly, and a
  force breakdown is always available so each contribution can be inspected.
- Central gravity is included exactly once through a dedicated model;
  composition guards against accidental double-counting.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

__all__ = [
    "ForceModel",
    "ForceEvaluation",
    "CentralGravityIncluded",
    "compose_accelerations",
]


class ForceModel(Protocol):
    """Protocol for a force model.

    Implementations must provide a name, metadata describing the parameters
    and assumptions, and an ``evaluate`` method that returns a GCRS
    acceleration [km/s^2] for a spacecraft state at an epoch.
    """

    name: str
    metadata: dict[str, object]

    def evaluate(
        self,
        epoch_utc,
        position_gcrs_km: tuple[float, float, float],
        velocity_gcrs_km_s: tuple[float, float, float],
    ) -> tuple[float, float, float]:
        """Return the GCRS acceleration [km/s^2] at the given epoch/state."""


@dataclass(frozen=True)
class ForceEvaluation:
    """A single force model's contribution to the total acceleration.

    Attributes:
        model_name: Name of the force model.
        acceleration_gcrs_km_s2: Acceleration contribution in GCRS [km/s^2].
        magnitude_km_s2: Magnitude of the contribution [km/s^2].
        metadata: Model-specific parameters and assumptions.
    """

    model_name: str
    acceleration_gcrs_km_s2: tuple[float, float, float]
    magnitude_km_s2: float
    metadata: dict[str, object]


@dataclass(frozen=True)
class CentralGravityIncluded:
    """Marker: central gravity is already included in a composed model set."""

    model_name: str = "central_gravity"


def compose_accelerations(
    evaluations: list[ForceEvaluation],
) -> tuple[tuple[float, float, float], list[ForceEvaluation]]:
    """Sum force-model evaluations into a total GCRS acceleration.

    Args:
        evaluations: Per-model force contributions.

    Returns:
        ``(total_acceleration_gcrs_km_s2, evaluations)`` where the second
        element is the same breakdown list, suitable for recording in
        propagation provenance.
    """
    ax = ay = az = 0.0
    for evaluation in evaluations:
        ax += evaluation.acceleration_gcrs_km_s2[0]
        ay += evaluation.acceleration_gcrs_km_s2[1]
        az += evaluation.acceleration_gcrs_km_s2[2]
    return (ax, ay, az), evaluations


def assert_central_gravity_once(models: list[ForceModel]) -> None:
    """Raise if more than one central-gravity model is present.

    Central gravity must be included exactly once; composing two central
    gravity models would double-count the dominant acceleration.
    """
    gravity_models = [model for model in models if getattr(model, "name", "") == "central_gravity"]
    if len(gravity_models) > 1:
        raise ValueError(
            f"central gravity included more than once: {[m.name for m in gravity_models]}"
        )
