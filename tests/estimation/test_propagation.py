"""Propagation backends used by the estimator."""

from __future__ import annotations

import math

import pytest
from astropy.time import Time, TimeDelta

from orbitops.core.dynamics import CentralGravity
from orbitops.core.propagation import propagate_two_body
from orbitops.core.state import FramedState
from orbitops.core.state_vectors import StateVector
from orbitops.estimation import (
    NumericalPropagation,
    PropagationError,
    ResidualEvaluator,
    TwoBodyPropagation,
    epoch_key,
)
from tests.estimation.synthetic import (
    REFERENCE_EPOCH,
    circular_state,
    make_observations,
)


def initial_state(offset_seconds: float = 0.0) -> FramedState:
    position, velocity = circular_state()
    return FramedState(
        state=StateVector(*position, *velocity),
        frame="GCRS",
        epoch=REFERENCE_EPOCH + TimeDelta(offset_seconds, format="sec"),
        model="truth",
    )


class CountingPropagator:
    model_name = "counting"

    def __init__(self) -> None:
        self._delegate = TwoBodyPropagation()
        self.calls: list[tuple[Time, ...]] = []

    def metadata(self) -> dict[str, object]:
        return {"model": self.model_name}

    def propagate(self, state, epochs):
        self.calls.append(tuple(epochs))
        return self._delegate.propagate(state, epochs)


class FailingPropagator:
    model_name = "failing"

    def metadata(self) -> dict[str, object]:
        return {"model": self.model_name}

    def propagate(self, state, epochs):
        raise PropagationError("deliberate propagation failure")


def test_epoch_key_preserves_two_part_julian_date():
    epoch = Time("2026-06-01T12:34:56.789", scale="utc")
    key = epoch_key(epoch)
    assert key == (float(epoch.jd1), float(epoch.jd2), "utc")
    assert epoch_key(epoch) == epoch_key(epoch.copy())


def test_two_body_backend_propagates_forward_and_backward():
    state = initial_state()
    epochs = (
        REFERENCE_EPOCH + TimeDelta(-300.0, format="sec"),
        REFERENCE_EPOCH,
        REFERENCE_EPOCH + TimeDelta(300.0, format="sec"),
    )
    propagated = TwoBodyPropagation().propagate(state, epochs)
    assert [item.epoch for item in propagated] == list(epochs)
    for item, epoch in zip(propagated, epochs, strict=True):
        expected = propagate_two_body(state.position, state.velocity, (epoch - REFERENCE_EPOCH).sec)
        assert item.x == pytest.approx(expected.state.x, abs=1e-10)
        assert item.y == pytest.approx(expected.state.y, abs=1e-10)
        assert item.z == pytest.approx(expected.state.z, abs=1e-10)


def test_two_body_backend_rejects_non_gcrs_state():
    with pytest.raises(PropagationError, match="GCRS"):
        TwoBodyPropagation().propagate(initial_state().with_frame("ITRS"), (REFERENCE_EPOCH,))


def test_dop853_central_gravity_matches_two_body():
    state = initial_state()
    epochs = tuple(
        REFERENCE_EPOCH + TimeDelta(offset, format="sec") for offset in (-300.0, -60.0, 0.0, 240.0)
    )
    backend = NumericalPropagation(
        [CentralGravity()],
        {"rtol": 1e-12, "atol_position_km": 1e-11, "atol_velocity_km_s": 1e-14, "max_step_s": 30.0},
    )
    numerical = backend.propagate(state, epochs)
    analytic = TwoBodyPropagation().propagate(state, epochs)
    for num, exact in zip(numerical, analytic, strict=True):
        assert num.epoch is not None
        assert (num.epoch - exact.epoch).sec == pytest.approx(0.0, abs=1e-9)
        assert math.dist(num.position, exact.position) < 1e-5
        assert math.dist(num.velocity, exact.velocity) < 1e-8


def test_dop853_output_epochs_are_the_requested_epochs():
    state = initial_state()
    epochs = (
        REFERENCE_EPOCH + TimeDelta(120.5, format="sec"),
        REFERENCE_EPOCH + TimeDelta(-90.25, format="sec"),
    )
    propagated = NumericalPropagation([CentralGravity()]).propagate(state, epochs)
    for item, requested in zip(propagated, epochs, strict=True):
        assert (item.epoch - requested).sec == pytest.approx(0.0, abs=1e-9)


def test_numerical_backend_requires_a_valid_force_model_set():
    with pytest.raises(PropagationError, match="force model"):
        NumericalPropagation([])


def test_residual_evaluation_propagates_once_per_distinct_epoch():
    observations = make_observations(
        *circular_state(),
        offsets=(-120.0, 0.0, 120.0),
        measurement_types=("range", "range_rate"),
    )
    counting = CountingPropagator()
    evaluator = ResidualEvaluator(tuple(observations), counting, REFERENCE_EPOCH)
    position, velocity = circular_state()
    evaluator.evaluate((*position, *velocity))

    assert len(counting.calls) == 1
    assert len(counting.calls[0]) == len(evaluator.epochs) == 3
    assert len(observations) == 18


def test_propagation_failure_is_not_silently_absorbed():
    observations = make_observations(*circular_state(), offsets=(0.0,))
    evaluator = ResidualEvaluator(tuple(observations), FailingPropagator(), REFERENCE_EPOCH)
    position, velocity = circular_state()
    with pytest.raises(PropagationError, match="deliberate"):
        evaluator.evaluate((*position, *velocity))
