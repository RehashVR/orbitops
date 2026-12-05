"""Deterministic numerical orbital propagation with composable force models.

Integrates the Cartesian equations of motion

    dr/dt = v
    dv/dt = a_total

with ``scipy.integrate.solve_ivp`` using the DOP853 Runge-Kutta method.  The
total acceleration is the sum of independently evaluated force-model
contributions (central gravity, J2, atmospheric drag, solar radiation
pressure, third-body gravity).

The integration frame is explicitly GCRS.  Callers must transform TEME or ITRS
states into GCRS before propagation; abstract Phase 1A states and incorrectly
framed states are rejected.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from astropy.time import Time, TimeDelta
from scipy.integrate import solve_ivp

from ..dynamics import (
    ForceModel,
    assert_central_gravity_once,
    compose_accelerations,
)
from ..frames import FrameStateError
from ..state import FramedState

__all__ = [
    "NumericalPropagator",
    "NumericalPropagationResult",
    "propagate_numerical",
]

# Default numerical settings.
DEFAULT_RTOL = 1e-10
DEFAULT_ATOL_POSITION_KM = 1e-9
DEFAULT_ATOL_VELOCITY_KM_S = 1e-12
DEFAULT_MAX_STEP_S = 60.0

_ASSUMPTIONS: tuple[str, ...] = (
    "Integration performed in the GCRS reference frame.",
    "Cartesian state integration with dr/dt = v and dv/dt = sum of force models.",
    "Force models are summed exactly; central gravity is included once.",
    "DOP853 is an explicit Runge-Kutta method; stiff or very long propagations "
    "may require tighter tolerances or smaller maximum steps.",
    "No relativistic, Earth-albedo, or thermal-radiation effects are included.",
)


@dataclass(frozen=True)
class NumericalPropagationResult:
    """Result of a numerical propagation.

    Attributes:
        epochs: Propagation epochs (astropy ``Time``), in integration order.
        positions_gcrs_km: Position history in GCRS [km].
        velocities_gcrs_km_s: Velocity history in GCRS [km/s].
        reference_frame: Reference frame of the integration ("GCRS").
        force_models: Names of the force models that were active.
        settings: Numerical integration settings (rtol, atols, max step,
            method, initial step).
        solver_status: "success" if the integration reached the end, otherwise
            a descriptive failure message.
        nfev: Number of right-hand-side function evaluations performed.
        success: Whether the integration completed successfully.
        initial_state_provenance: Provenance of the initial state.
        assumptions: Physical and numerical assumptions applied.
        message: Solver message (success or failure reason).
    """

    epochs: tuple[Time, ...]
    positions_gcrs_km: tuple[tuple[float, float, float], ...]
    velocities_gcrs_km_s: tuple[tuple[float, float, float], ...]
    reference_frame: str
    force_models: tuple[str, ...]
    settings: dict[str, object]
    solver_status: str
    nfev: int
    success: bool
    initial_state_provenance: str
    assumptions: tuple[str, ...]
    message: str


class NumericalPropagator:
    """Deterministic numerical propagator with composable force models.

    The propagator integrates in GCRS and requires an initial state already
    expressed in GCRS.  TEME and ITRS states must be transformed explicitly
    with the frames API before propagation.
    """

    def __init__(
        self,
        force_models: list[ForceModel],
        *,
        rtol: float = DEFAULT_RTOL,
        atol_position_km: float = DEFAULT_ATOL_POSITION_KM,
        atol_velocity_km_s: float = DEFAULT_ATOL_VELOCITY_KM_S,
        max_step_s: float | None = DEFAULT_MAX_STEP_S,
    ) -> None:
        if not force_models:
            raise ValueError("at least one force model must be provided.")
        assert_central_gravity_once(force_models)
        self.force_models = list(force_models)
        self.model_names = tuple(model.name for model in force_models)
        self.rtol = float(rtol)
        self.atol_position_km = float(atol_position_km)
        self.atol_velocity_km_s = float(atol_velocity_km_s)
        self.max_step_s = None if max_step_s is None else float(max_step_s)

        # Separate absolute tolerances for position and velocity components.
        self.atol = np.array(
            [
                self.atol_position_km,
                self.atol_position_km,
                self.atol_position_km,
                self.atol_velocity_km_s,
                self.atol_velocity_km_s,
                self.atol_velocity_km_s,
            ],
            dtype=float,
        )

    def _acceleration(
        self,
        epoch: Time,
        position_gcrs_km: tuple[float, float, float],
        velocity_gcrs_km_s: tuple[float, float, float],
    ) -> tuple[float, float, float]:
        evaluations = [
            model.force_evaluation(epoch, position_gcrs_km, velocity_gcrs_km_s)
            for model in self.force_models
        ]
        total, _breakdown = compose_accelerations(evaluations)
        return total

    def propagate(
        self,
        initial_state: FramedState,
        *,
        start: Time,
        end: Time,
        output_epochs: tuple[Time, ...] | None = None,
    ) -> NumericalPropagationResult:
        """Propagate from ``start`` to ``end`` in GCRS.

        Args:
            initial_state: Spacecraft state at ``start``. Must be framed in
                "GCRS".
            start: Propagation start epoch.
            end: Propagation end epoch (may precede start for backward
                propagation).
            output_epochs: Optional epochs at which to report the state.
                Must lie between start and end (inclusive) in the direction of
                integration.

        Returns:
            A :class:`NumericalPropagationResult`.

        Raises:
            FrameStateError: If the initial state is not in GCRS.
            RuntimeError: If the integration does not reach the end.
        """
        if initial_state.frame != "GCRS":
            raise FrameStateError(
                f"numerical propagation requires a GCRS state, got "
                f"'{initial_state.frame}'. Transform the state to GCRS first."
            )
        span_s = (end - start).sec
        direction = 1.0 if span_s >= 0.0 else -1.0

        # Output epochs, sorted in integration order for solve_ivp's t_eval.
        t_eval_s: list[float] = []
        if output_epochs is not None:
            for epoch in output_epochs:
                t = (epoch - start).sec
                if direction == 1.0:
                    if not (0.0 <= t <= span_s):
                        raise ValueError(
                            f"output epoch {epoch.isot} is outside the propagation interval."
                        )
                else:
                    if not (span_s <= t <= 0.0):
                        raise ValueError(
                            f"output epoch {epoch.isot} is outside the propagation interval."
                        )
                t_eval_s.append(t)
            t_eval_s.sort(reverse=(direction < 0.0))

        def rhs(t_s: float, y: np.ndarray) -> list[float]:
            position = (float(y[0]), float(y[1]), float(y[2]))
            velocity = (float(y[3]), float(y[4]), float(y[5]))
            epoch = start + TimeDelta(t_s, format="sec")
            ax, ay, az = self._acceleration(epoch, position, velocity)
            return [float(y[3]), float(y[4]), float(y[5]), ax, ay, az]

        y0 = np.array(
            [
                initial_state.x,
                initial_state.y,
                initial_state.z,
                initial_state.vx,
                initial_state.vy,
                initial_state.vz,
            ],
            dtype=float,
        )

        solution = solve_ivp(
            rhs,
            (0.0, span_s),
            y0,
            method="DOP853",
            rtol=self.rtol,
            atol=self.atol,
            max_step=self.max_step_s,
            t_eval=t_eval_s if t_eval_s else None,
        )

        epochs: list[Time] = []
        positions: list[tuple[float, float, float]] = []
        velocities: list[tuple[float, float, float]] = []

        if solution.t is not None:
            y = np.atleast_2d(solution.y)
            # solve_ivp returns y with shape (n_states, n_times) when t_eval is given,
            # but can return shape (n_states,) for a single final point otherwise.
            if y.shape[0] != 6:
                y = y.T
            for t_s, y_col in zip(solution.t, y.T, strict=False):
                epochs.append(start + TimeDelta(float(t_s), format="sec"))
                positions.append((float(y_col[0]), float(y_col[1]), float(y_col[2])))
                velocities.append((float(y_col[3]), float(y_col[4]), float(y_col[5])))

        success = bool(solution.success)
        return NumericalPropagationResult(
            epochs=tuple(epochs),
            positions_gcrs_km=tuple(positions),
            velocities_gcrs_km_s=tuple(velocities),
            reference_frame="GCRS",
            force_models=self.model_names,
            settings={
                "method": "DOP853",
                "rtol": self.rtol,
                "atol_position_km": self.atol_position_km,
                "atol_velocity_km_s": self.atol_velocity_km_s,
                "max_step_s": self.max_step_s,
                "initial_step_s": None,
            },
            solver_status=(
                "success" if success else f"integration did not reach the end: {solution.message}"
            ),
            nfev=int(solution.nfev) if solution.nfev is not None else 0,
            success=success,
            initial_state_provenance=initial_state.provenance or "",
            assumptions=_ASSUMPTIONS,
            message=solution.message,
        )


def propagate_numerical(
    initial_state: FramedState,
    *,
    start: Time,
    end: Time,
    force_models: list[ForceModel],
    output_epochs: tuple[Time, ...] | None = None,
    **settings,
) -> NumericalPropagationResult:
    """Convenience function for a single numerical propagation."""
    propagator = NumericalPropagator(force_models, **settings)
    return propagator.propagate(
        initial_state=initial_state, start=start, end=end, output_epochs=output_epochs
    )
