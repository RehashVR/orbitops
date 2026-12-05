"""Propagation backends used by the batch orbit-determination estimator.

The estimator must not carry its own dynamics. Two backends are provided,
both wrapping the existing propagation layer:

- :class:`TwoBodyPropagation` uses the universal-variable two-body propagator.
- :class:`NumericalPropagation` uses DOP853 with an explicitly configured,
  fixed set of force models.

SGP4 is deliberately not a backend: a TLE mean-element state is not an
osculating Cartesian state and must never be relabelled as one.

Within one residual evaluation a state is propagated once per distinct
observation epoch. Propagation always targets the exact requested epoch; no
nearest-sample interpolation is used.
"""

from __future__ import annotations

from typing import Protocol

from astropy.time import Time

from ..core.dynamics import CentralGravity, ForceModel
from ..core.propagation import NumericalPropagator, TwoBodyPropagator
from ..core.state import FramedState
from ..core.state_vectors import StateVector

__all__ = [
    "NumericalPropagation",
    "PropagationError",
    "StatePropagator",
    "TwoBodyPropagation",
    "epoch_key",
]


class PropagationError(RuntimeError):
    """Raised when a requested propagation cannot produce a valid state."""


def epoch_key(epoch: Time) -> tuple[float, float, str]:
    """Stable key for an exact epoch, preserving the two-part Julian date."""
    return (float(epoch.jd1), float(epoch.jd2), epoch.scale)


class StatePropagator(Protocol):
    """Protocol shared by the estimator's propagation backends."""

    model_name: str

    def metadata(self) -> dict[str, object]:
        """Return the model configuration recorded in results."""

    def propagate(
        self,
        initial_state: FramedState,
        epochs: tuple[Time, ...],
    ) -> tuple[FramedState, ...]:
        """Propagate ``initial_state`` to each epoch, in the given order."""


def _require_gcrs(state: FramedState) -> None:
    if state.frame != "GCRS":
        raise PropagationError(
            f"orbit determination requires a GCRS initial state, got '{state.frame}'."
        )


def _states_from_batch(
    initial_state: FramedState,
    ordered_epochs: list[Time],
    positions: tuple[tuple[float, float, float], ...],
    velocities: tuple[tuple[float, float, float], ...],
    model_name: str,
) -> dict[tuple[float, float, str], FramedState]:
    if len(positions) != len(ordered_epochs):
        raise PropagationError(
            "propagator returned "
            f"{len(positions)} states for {len(ordered_epochs)} requested epochs."
        )
    states: dict[tuple[float, float, str], FramedState] = {}
    for epoch, position, velocity in zip(ordered_epochs, positions, velocities, strict=True):
        states[epoch_key(epoch)] = FramedState(
            state=StateVector(*position, *velocity),
            frame="GCRS",
            epoch=epoch,
            model=model_name,
            provenance=f"{initial_state.provenance}; propagated with {model_name}",
        )
    return states


class TwoBodyPropagation:
    """Two-body universal-variable propagation backend."""

    model_name = "two-body"

    def __init__(self, mu_km3_s2: float | None = None) -> None:
        self._propagator = (
            TwoBodyPropagator() if mu_km3_s2 is None else TwoBodyPropagator(mu_km3_s2)
        )
        self._force_models = (CentralGravity(),)

    @property
    def force_models(self) -> tuple:
        """Force models used by this propagator."""
        return self._force_models

    def metadata(self) -> dict[str, object]:
        return {
            "model": self.model_name,
            "method": "universal variables",
            "gravitational_parameter_km3_s2": self._propagator.mu,
            "force_models": (),
            "assumptions": (
                "Point-mass central gravity only; no J2, drag, SRP or third-body effects.",
                "Forces are fixed for the whole estimation run.",
            ),
        }

    def propagate(
        self,
        initial_state: FramedState,
        epochs: tuple[Time, ...],
    ) -> tuple[FramedState, ...]:
        _require_gcrs(initial_state)
        states: list[FramedState] = []
        for epoch in epochs:
            dt_seconds = (epoch - initial_state.epoch).sec
            try:
                result = self._propagator.propagate(
                    initial_state.position, initial_state.velocity, dt_seconds
                )
            except ValueError as exc:
                raise PropagationError(
                    f"two-body propagation to {epoch.isot} failed: {exc}"
                ) from exc
            states.append(
                FramedState(
                    state=result.state,
                    frame="GCRS",
                    epoch=epoch,
                    model=self.model_name,
                    provenance=f"{initial_state.provenance}; propagated with two-body",
                )
            )
        return tuple(states)


class NumericalPropagation:
    """DOP853 numerical propagation with fixed, explicitly configured forces."""

    model_name = "dop853"

    def __init__(
        self,
        force_models: list[ForceModel],
        numerical_settings: dict[str, object] | None = None,
    ) -> None:
        settings = dict(numerical_settings or {})
        try:
            self._propagator = NumericalPropagator(force_models, **settings)
        except (TypeError, ValueError) as exc:
            raise PropagationError(f"invalid numerical propagation configuration: {exc}") from exc
        self._force_models = tuple(force_models)

    @property
    def force_models(self) -> tuple:
        """Force models used by this propagator."""
        return self._force_models

    def metadata(self) -> dict[str, object]:
        return {
            "model": self.model_name,
            "method": "DOP853",
            "force_models": self._propagator.model_names,
            "settings": {
                "rtol": self._propagator.rtol,
                "atol_position_km": self._propagator.atol_position_km,
                "atol_velocity_km_s": self._propagator.atol_velocity_km_s,
                "max_step_s": self._propagator.max_step_s,
            },
            "force_model_metadata": tuple(
                {"name": model.name, "metadata": dict(model.metadata)}
                for model in self._force_models
            ),
            "assumptions": (
                "Cartesian equations of motion integrated in GCRS with DOP853.",
                "Force models are fixed for the whole estimation run.",
                "Drag, solar-radiation-pressure and other model parameters are not estimated.",
            ),
        }

    def propagate(
        self,
        initial_state: FramedState,
        epochs: tuple[Time, ...],
    ) -> tuple[FramedState, ...]:
        _require_gcrs(initial_state)
        forward = [epoch for epoch in epochs if (epoch - initial_state.epoch).sec >= 0.0]
        backward = [epoch for epoch in epochs if (epoch - initial_state.epoch).sec < 0.0]
        states: dict[tuple[float, float, str], FramedState] = {}

        for group, reverse in ((forward, False), (backward, True)):
            if not group:
                continue
            end = min(group) if reverse else max(group)
            result = self._propagator.propagate(
                initial_state,
                start=initial_state.epoch,
                end=end,
                output_epochs=tuple(group),
            )
            if not result.success:
                raise PropagationError(f"DOP853 propagation failed: {result.solver_status}")
            ordered = sorted(group, reverse=reverse)
            states.update(
                _states_from_batch(
                    initial_state,
                    ordered,
                    result.positions_gcrs_km,
                    result.velocities_gcrs_km_s,
                    self.model_name,
                )
            )

        try:
            return tuple(states[epoch_key(epoch)] for epoch in epochs)
        except KeyError as exc:  # pragma: no cover - defensive
            raise PropagationError(f"no propagated state for epoch {exc.args[0]!r}.") from exc
