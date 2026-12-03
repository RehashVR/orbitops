"""Tests for the numerical propagator.

Independent reference: the existing universal-variable two-body propagator
(``orbitops.core.propagation.propagate_two_body``), which shares no code with
the DOP853 integrator.
"""

from __future__ import annotations

import math

import pytest
from astropy.time import Time, TimeDelta

from orbitops.core.dynamics import CentralGravity
from orbitops.core.frames import FrameStateError
from orbitops.core.propagation import NumericalPropagator, propagate_two_body
from orbitops.core.state import FramedState
from orbitops.core.state_vectors import StateVector

MU = 398600.4418
START = Time("2026-01-01T00:00:00", scale="utc")


def _gcrs_state(position=(7000.0, 0.0, 0.0), velocity=None):
    if velocity is None:
        velocity = (0.0, math.sqrt(MU / 7000.0), 0.0)
    return FramedState(
        StateVector(*position, *velocity),
        frame="GCRS",
        epoch=START,
        model="two-body",
    )


def test_central_only_matches_two_body_forward():
    """Central-gravity-only numerical propagation matches two-body analytic."""
    state = _gcrs_state()
    end = START + TimeDelta(1800.0, format="sec")
    propagator = NumericalPropagator([CentralGravity(mu_km3_s2=MU)])
    result = propagator.propagate(initial_state=state, start=START, end=end)
    assert result.success
    assert result.reference_frame == "GCRS"
    assert result.force_models == ("central_gravity",)

    reference = propagate_two_body(state.position, state.velocity, 1800.0, mu=MU)
    pos_delta = max(
        abs(result.positions_gcrs_km[-1][i] - reference.state.position[i]) for i in range(3)
    )
    vel_delta = max(
        abs(result.velocities_gcrs_km_s[-1][i] - reference.state.velocity[i]) for i in range(3)
    )
    assert pos_delta < 1e-4, f"position delta {pos_delta:.3e} km"
    assert vel_delta < 1e-7, f"velocity delta {vel_delta:.3e} km/s"


def test_forward_and_backward_round_trip():
    """Propagating forward then backward returns to the initial state."""
    state = _gcrs_state()
    end = START + TimeDelta(1800.0, format="sec")
    propagator = NumericalPropagator([CentralGravity(mu_km3_s2=MU)])
    forward = propagator.propagate(initial_state=state, start=START, end=end)
    backward = propagator.propagate(
        initial_state=FramedState(
            StateVector(*forward.positions_gcrs_km[-1], *forward.velocities_gcrs_km_s[-1]),
            frame="GCRS",
            epoch=end,
            model="two-body",
        ),
        start=end,
        end=START,
    )
    assert backward.success
    pos_delta = max(abs(backward.positions_gcrs_km[-1][i] - state.position[i]) for i in range(3))
    vel_delta = max(abs(backward.velocities_gcrs_km_s[-1][i] - state.velocity[i]) for i in range(3))
    assert pos_delta < 1e-3, f"round-trip position delta {pos_delta:.3e} km"
    assert vel_delta < 1e-6, f"round-trip velocity delta {vel_delta:.3e} km/s"


def test_gcrs_required():
    """Non-GCRS states are rejected."""
    teme_state = FramedState(
        StateVector(7000.0, 0.0, 0.0, 0.0, math.sqrt(MU / 7000.0), 0.0),
        frame="TEME",
        epoch=START,
        model="sgp4",
    )
    propagator = NumericalPropagator([CentralGravity()])
    with pytest.raises(FrameStateError, match="requires a GCRS state"):
        propagator.propagate(
            initial_state=teme_state, start=START, end=START + TimeDelta(100.0, format="sec")
        )


def test_output_epochs_are_reported():
    """Requested output epochs appear in the result."""
    state = _gcrs_state()
    end = START + TimeDelta(600.0, format="sec")
    output = (
        START + TimeDelta(100.0, format="sec"),
        START + TimeDelta(300.0, format="sec"),
        START + TimeDelta(600.0, format="sec"),
    )
    propagator = NumericalPropagator([CentralGravity(mu_km3_s2=MU)])
    result = propagator.propagate(initial_state=state, start=START, end=end, output_epochs=output)
    assert result.success
    assert len(result.epochs) == 3
    assert result.epochs[0] == output[0]
    assert result.epochs[-1] == output[2]


def test_output_epoch_outside_interval_rejected():
    """Output epochs outside the propagation interval raise."""
    state = _gcrs_state()
    end = START + TimeDelta(600.0, format="sec")
    propagator = NumericalPropagator([CentralGravity()])
    bad = (START + TimeDelta(900.0, format="sec"),)
    with pytest.raises(ValueError, match="outside the propagation interval"):
        propagator.propagate(initial_state=state, start=START, end=end, output_epochs=bad)


def test_result_records_provenance_and_settings():
    """The result records force models, settings, solver status and nfev."""
    state = _gcrs_state()
    end = START + TimeDelta(100.0, format="sec")
    propagator = NumericalPropagator([CentralGravity(mu_km3_s2=MU)], rtol=1e-9, max_step_s=10.0)
    result = propagator.propagate(initial_state=state, start=START, end=end)
    assert result.success
    assert result.solver_status == "success"
    assert result.nfev > 0
    assert result.settings["method"] == "DOP853"
    assert result.settings["rtol"] == 1e-9
    assert result.settings["max_step_s"] == 10.0
    assert result.initial_state_provenance == ""
    assert len(result.assumptions) > 0
    assert "GCRS" in result.assumptions[0]


def test_multiple_force_models_composed():
    """Central gravity plus J2 runs without error and reports both models."""
    from orbitops.core.dynamics import J2

    state = _gcrs_state()
    end = START + TimeDelta(100.0, format="sec")
    propagator = NumericalPropagator([CentralGravity(mu_km3_s2=MU), J2()])
    result = propagator.propagate(initial_state=state, start=START, end=end)
    assert result.success
    assert set(result.force_models) == {"central_gravity", "j2"}


def test_duplicate_central_gravity_rejected():
    """Two central-gravity models are rejected at construction."""
    with pytest.raises(ValueError, match="central gravity included more than once"):
        NumericalPropagator([CentralGravity(), CentralGravity()])
