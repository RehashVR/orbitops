"""Maneuver sequence execution service.

Implements a deterministic maneuver-sequence analysis service that executes an
ordered list of impulsive maneuvers on a spacecraft, propagating the arc
between burns and updating spacecraft mass when a propellant model is
requested.

The input must include:
- Initial framed spacecraft state.
- Initial epoch.
- Ordered maneuver list.
- Final analysis epoch.
- Coast propagation model ("two_body" or "dop853").
- Relevant spacecraft and propulsion properties.

Execution order:
1. Validate the initial state.
2. Validate that maneuver epochs are strictly chronological.
3. Propagate the spacecraft to the next maneuver epoch (coast).
4. Apply the specified instantaneous velocity change.
5. Update spacecraft mass when a propellant model is provided.
6. Continue until all maneuvers have been executed.
7. Propagate to the requested final epoch.
8. Generate a complete maneuver and mass-budget report.

Supported coast arcs:
- ``two_body``: the project's universal-variable two-body propagator.
- ``dop853``: the project's DOP853 numerical propagator with central
  gravity, integrated in GCRS.

Frame handling: the sequence preserves the initial state's frame.  Astropy
``Time``/``TimeDelta`` epochs are advanced exactly; coast arcs are integrated
for the exact epoch difference and no nearest-sample approximation is used.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

from orbitops.core.dynamics.central_gravity import CentralGravity
from orbitops.core.propagation import propagate_numerical, propagate_two_body
from orbitops.core.state import FramedState
from orbitops.core.state_vectors import StateVector
from orbitops.maneuver.impulses import apply_impulsive_maneuver
from orbitops.maneuver.propellant import burn_budget

#: Default gravitational parameter for Earth [km^3/s^2].
DEFAULT_MU_KM3_S2 = 398600.4418

#: Default standard gravity for the rocket equation [m/s^2].
DEFAULT_G0_M_S2 = 9.80665

#: Supported coast propagation models.
_COAST_MODELS = ("two_body", "dop853")


def _epoch_delta_seconds(from_epoch, to_epoch) -> float:
    """Return the signed time difference between two astropy epochs [s]."""
    return float((to_epoch - from_epoch).to_value("s"))


def _coast(
    state: FramedState,
    from_epoch,
    to_epoch,
    mu_km3_s2: float,
    coast_model: str,
    force_models=None,
) -> FramedState:
    """Propagate a framed state from ``from_epoch`` to ``to_epoch``.

    The coast model may be the project's two-body universal-variable
    propagator or the DOP853 numerical propagator (central gravity only).
    The frame, model label and provenance of the input state are preserved.
    """
    dt_seconds = _epoch_delta_seconds(from_epoch, to_epoch)
    if dt_seconds == 0.0:
        # No coast arc required; return a state relabelled at the new epoch.
        return FramedState(
            state=state.state,
            frame=state.frame,
            epoch=to_epoch,
            model=state.model,
            provenance=state.provenance,
        )

    if coast_model == "two_body":
        result = propagate_two_body(state.position, state.velocity, dt_seconds, mu_km3_s2)
        new_state = StateVector(
            x=result.state.x,
            y=result.state.y,
            z=result.state.z,
            vx=result.state.vx,
            vy=result.state.vy,
            vz=result.state.vz,
        )
    elif coast_model == "dop853":
        if force_models is None:
            force_models = [CentralGravity(mu_km3_s2)]
        outcome = propagate_numerical(
            state,
            start=from_epoch,
            end=to_epoch,
            force_models=force_models,
        )
        if not outcome.success:
            raise ValueError(f"DOP853 coast propagation failed: {outcome.message}")
        # The final output epoch is the requested end epoch.
        new_state = StateVector(
            x=outcome.positions_gcrs_km[-1][0],
            y=outcome.positions_gcrs_km[-1][1],
            z=outcome.positions_gcrs_km[-1][2],
            vx=outcome.velocities_gcrs_km_s[-1][0],
            vy=outcome.velocities_gcrs_km_s[-1][1],
            vz=outcome.velocities_gcrs_km_s[-1][2],
        )
    else:
        raise ValueError(f"unknown coast model '{coast_model}'; expected one of {_COAST_MODELS}.")

    return FramedState(
        state=new_state,
        frame=state.frame,
        epoch=to_epoch,
        model=state.model,
        provenance=state.provenance,
    )


def execute_sequence(
    initial_state: FramedState,
    initial_epoch,
    maneuvers: Tuple[dict, ...],
    final_epoch,
    *,
    mu_km3_s2: float = DEFAULT_MU_KM3_S2,
    g0_m_s2: float = DEFAULT_G0_M_S2,
    propellant_model: bool = False,
    dry_mass_limit_kg: Optional[float] = None,
    initial_mass_kg: float = 1000.0,
    coast_model: str = "two_body",
    force_models=None,
) -> dict:
    """Execute an ordered sequence of impulsive maneuvers.

    The sequence is executed chronologically, starting from the initial state
    and applying each maneuver at its specified epoch.  Between maneuvers the
    spacecraft is coast-propagated using the selected coast model.  When a
    propellant model is requested, spacecraft mass is carried and updated
    after each burn (sequential mass depletion) using the ideal rocket
    equation.

    Args:
        initial_state: Spacecraft state immediately before the first maneuver.
            Must be framed in GCRS.
        initial_epoch: Epoch of the initial state (astropy ``Time``).
        maneuvers: Ordered tuple of maneuver dicts, each containing at least:
            - ``"epoch"``: Maneuver epoch (astropy ``Time``).
            - ``"delta_v"``: DeltaV object (GCRS vector).
            - ``"provenance"`` (optional): Human-readable description.
            - ``"specific_impulse_s"`` (required when ``propellant_model`` is
              True): Engine specific impulse [s].
        final_epoch: Epoch at which to stop propagation, after the last
            maneuver and any final coast arc (astropy ``Time``).
        mu_km3_s2: Central-body gravitational parameter [km^3/s^2].
        g0_m_s2: Standard gravity [m/s^2] for the rocket equation.
        propellant_model: If True, calculate and update spacecraft mass after
            each burn; each maneuver dict must carry ``"specific_impulse_s"``.
        dry_mass_limit_kg: Optional dry-mass lower bound [kg].  If the mass
            after any burn falls below this limit, a ValueError is raised.
        initial_mass_kg: Initial spacecraft mass before the first burn [kg].
            Only used when ``propellant_model`` is True.
        coast_model: Coast propagation model, ``"two_body"`` or ``"dop853"``.
        force_models: Optional force-model list for the DOP853 coast (e.g.
            ``[CentralGravity(mu), J2()]``).  Defaults to central gravity only.
            Only valid with ``coast_model="dop853"``; the two-body propagator is
            unperturbed.

    Returns:
        A dictionary with keys:
            ``"final_state"``: Spacecraft state after the final maneuver and
                final coast propagation to ``final_epoch``.
            ``"maneuvers"``: Tuple of :class:`ImpulsiveManeuver` objects
                executed in chronological order.
            ``"total_delta_v_km_s"``: Total scalar delta-v budget [km/s]
                (sum of maneuver magnitudes, never a vector sum across epochs).
            ``"total_propellant_consumed_kg"``: Total propellant consumed [kg]
                (only when ``propellant_model`` is True).
            ``"final_mass_kg"``: Spacecraft mass after the final burn [kg]
                (only when ``propellant_model`` is True).
            ``"per_burn_budgets"``: Per-burn propellant budgets (only when
                ``propellant_model`` is True).
            ``"coast_model"``: Coast propagation model used.
            ``"transfer_time_seconds"``: Total time from the initial epoch to
                the final epoch [s].
            ``"provenance"``: Human-readable description of the calculation.

    Raises:
        ValueError: If the initial state is invalid, maneuver epochs are out
            of order, the propagator fails, the coast model is unknown, a
            propellant-specific-impulse is missing, or the dry-mass limit is
            violated.
    """
    if not isinstance(initial_state, FramedState):
        raise TypeError(f"initial_state must be a FramedState, got {type(initial_state)}.")
    if not math.isfinite(mu_km3_s2) or mu_km3_s2 <= 0.0:
        raise ValueError(f"gravitational parameter must be finite and positive, got {mu_km3_s2}.")
    if coast_model not in _COAST_MODELS:
        raise ValueError(f"unknown coast model '{coast_model}'; expected one of {_COAST_MODELS}.")
    if force_models is not None and coast_model != "dop853":
        raise ValueError("force_models are only supported with coast_model='dop853'.")
    if propellant_model and (not math.isfinite(initial_mass_kg) or initial_mass_kg <= 0.0):
        raise ValueError(
            "initial_mass_kg must be finite and positive when using a propellant model."
        )
    if initial_state.frame not in ("GCRS",):
        raise ValueError(
            f"initial_state frame must be 'GCRS' for the sequence propagator, got '{initial_state.frame}'."
        )

    current_state = initial_state
    current_epoch = initial_epoch if initial_epoch is not None else initial_state.epoch

    # --- Validate chronological ordering of maneuver epochs ---
    last_epoch = current_epoch
    ordered = []
    for i, maneuver in enumerate(maneuvers):
        epoch = maneuver.get("epoch")
        if epoch is None:
            raise ValueError(f"Maneuver at index {i} has no epoch specified.")
        if not (epoch >= last_epoch):
            raise ValueError(
                f"Maneuver at index {i} epoch {epoch} is before the previous "
                f"epoch {last_epoch}; maneuver epochs must be chronological."
            )
        ordered.append(maneuver)
        last_epoch = epoch

    # --- Execute each maneuver ---
    total_dv = 0.0
    mass = initial_mass_kg
    total_propellant: Optional[float] = 0.0 if propellant_model else None
    per_burn_budgets = []
    maneuver_objects = []

    for i, maneuver in enumerate(ordered):
        epoch = maneuver["epoch"]
        delta_v = maneuver["delta_v"]

        # Coast to the maneuver epoch (exact event-time handling).
        current_state = _coast(
            current_state, current_epoch, epoch, mu_km3_s2, coast_model, force_models
        )
        current_epoch = epoch

        # Validate the delta-v before applying.
        if not all(math.isfinite(c) for c in delta_v.vector_gcrs_km_s):
            raise ValueError(f"Maneuver {i + 1} delta-v contains non-finite components.")

        # Apply the impulsive maneuver.
        try:
            result = apply_impulsive_maneuver(
                pre_state=current_state,
                delta_v=delta_v,
                epoch=epoch,
                mu_km3_s2=mu_km3_s2,
                provenance=maneuver.get("provenance", ""),
            )
        except Exception as exc:
            raise ValueError(f"Impulsive maneuver {i + 1} at epoch {epoch} failed: {exc}.") from exc

        current_state = result.post_state
        current_epoch = epoch
        maneuver_objects.append(result.maneuver)
        total_dv += delta_v.magnitude_km_s

        # --- Update spacecraft mass (sequential depletion) ---
        if propellant_model:
            isp = maneuver.get("specific_impulse_s")
            if isp is None:
                raise ValueError(
                    f"Maneuver {i + 1}: 'specific_impulse_s' is required when "
                    "propellant_model is True."
                )
            budget = burn_budget(
                mass,
                delta_v.magnitude_km_s,
                isp,
                g0_m_s2=g0_m_s2,
                dry_mass_limit_kg=dry_mass_limit_kg,
            )
            if dry_mass_limit_kg is not None and not budget["within_dry_mass_limit"]:
                raise ValueError(
                    f"Sequence violates dry-mass limit after burn {i + 1}: "
                    f"final mass {budget['final_mass_kg']:.2f} kg < dry-mass "
                    f"limit {dry_mass_limit_kg} kg."
                )
            mass = budget["final_mass_kg"]
            total_propellant = (total_propellant or 0.0) + budget["propellant_consumed_kg"]
            per_burn_budgets.append(budget)

    # --- Final coast to the analysis epoch ---
    current_state = _coast(
        current_state, current_epoch, final_epoch, mu_km3_s2, coast_model, force_models
    )

    transfer_time = _epoch_delta_seconds(
        initial_epoch if initial_epoch is not None else initial_state.epoch,
        final_epoch,
    )

    report = {
        "final_state": current_state,
        "maneuvers": tuple(maneuver_objects),
        "total_delta_v_km_s": total_dv,
        "coast_model": coast_model,
        "transfer_time_seconds": transfer_time,
        "provenance": "Maneuver sequence execution service.",
    }

    if propellant_model:
        report["total_propellant_consumed_kg"] = total_propellant
        report["final_mass_kg"] = mass
        report["per_burn_budgets"] = tuple(per_burn_budgets)
        report["within_dry_mass_limit"] = (
            mass >= dry_mass_limit_kg if dry_mass_limit_kg is not None else True
        )

    return report
