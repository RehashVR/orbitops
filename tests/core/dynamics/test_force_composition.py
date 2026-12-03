"""Tests for force-model composition and the central-gravity-once guard."""

from __future__ import annotations

import pytest

from orbitops.core.dynamics import (
    CentralGravity,
    ForceEvaluation,
    assert_central_gravity_once,
    compose_accelerations,
)


class _ConstantModel:
    """A test force model returning a fixed acceleration."""

    def __init__(self, name, acceleration):
        self.name = name
        self.metadata = {"model": name}
        self._acceleration = tuple(acceleration)

    def evaluate(self, epoch, position_gcrs_km, velocity_gcrs_km_s):
        return self._acceleration


def test_compose_accelerations_sums_contributions():
    """Composed acceleration is the vector sum of the contributions."""
    evaluations = [
        ForceEvaluation("m1", (1.0, 2.0, 3.0), 3.7416573867739413, {}),
        ForceEvaluation("m2", (-1.0, 0.0, 4.0), 4.123105625617661, {}),
    ]
    total, breakdown = compose_accelerations(evaluations)
    assert total == pytest.approx((0.0, 2.0, 7.0), abs=1e-12)
    assert breakdown == evaluations


def test_assert_central_gravity_once_allows_single():
    """A single central gravity model is allowed."""
    assert_central_gravity_once([CentralGravity()])


def test_assert_central_gravity_once_rejects_duplicate():
    """Two central gravity models raise."""
    with pytest.raises(ValueError, match="central gravity included more than once"):
        assert_central_gravity_once([CentralGravity(), CentralGravity()])


def test_assert_central_gravity_once_rejects_mixed():
    """Central gravity plus another model named central_gravity raises."""
    with pytest.raises(ValueError):
        assert_central_gravity_once(
            [CentralGravity(), _ConstantModel("central_gravity", (0.0, 0.0, 0.0))]
        )
