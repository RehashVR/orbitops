"""Perturbation analysis tests comparing force-model configurations.

These tests compare trajectories propagated under different force
configurations and check physically meaningful behaviour:

- central-only numerical vs two-body analytic: small difference
- central+J2 vs central-only: secular RAAN drift for an inclined orbit
- central+J2+drag vs central+J2: specific orbital energy decreases (drag)
- force component summation: total equals sum of parts
- Sun third-body gravity produces a nonzero trajectory difference

The atmospheric density is configured artificially high so that drag effects
are measurable over a short arc; this is a synthetic test, not an operational
decay prediction.
"""

from __future__ import annotations

import math

import pytest
from astropy.time import Time, TimeDelta

from orbitops.core.dynamics import (
    J2,
    AtmosphericDrag,
    CentralGravity,
    ExponentialAtmosphere,
    SpacecraftProperties,
    compose_accelerations,
    sun_third_body,
)
from orbitops.core.propagation import (
    NumericalPropagator,
    compare_trajectories,
    propagate_two_body,
)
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


def _propagate(force_models, end_seconds=600.0):
    state = _gcrs_state()
    end = START + TimeDelta(end_seconds, format="sec")
    propagator = NumericalPropagator(list(force_models))
    return propagator.propagate(initial_state=state, start=START, end=end)


def test_central_numerical_matches_two_body():
    """Central-only numerical propagation stays close to two-body analytic."""
    result = _propagate([CentralGravity(mu_km3_s2=MU)], end_seconds=1800.0)
    assert result.success
    reference = propagate_two_body(_gcrs_state().position, _gcrs_state().velocity, 1800.0, mu=MU)
    pos_delta = max(
        abs(result.positions_gcrs_km[-1][i] - reference.state.position[i]) for i in range(3)
    )
    assert pos_delta < 1e-3, f"central-vs-two-body delta {pos_delta:.3e} km"


def test_j2_produces_raan_drift_for_inclined_orbit():
    """J2 causes the RAAN of an inclined orbit to drift."""
    state = _gcrs_state(position=(7000.0, 0.0, 0.0), velocity=(1.0, 7.5, 2.5))
    end = START + TimeDelta(3600.0, format="sec")
    base = NumericalPropagator([CentralGravity(mu_km3_s2=MU)]).propagate(
        initial_state=state, start=START, end=end
    )
    perturbed = NumericalPropagator([CentralGravity(mu_km3_s2=MU), J2()]).propagate(
        initial_state=state, start=START, end=end
    )
    comparison = compare_trajectories(base, perturbed, "central", "central+J2")
    # Inclined orbit: RAAN should drift (nonzero and defined) under J2.
    assert comparison.raan_difference_deg is not None
    assert abs(comparison.raan_difference_deg) > 1e-6


def test_drag_decreases_specific_orbital_energy():
    """Atmospheric drag causes specific orbital energy to decrease."""
    atmosphere = ExponentialAtmosphere(
        rho_ref_kg_m3=1.0e-9,
        h_ref_km=200.0,
        scale_height_km=50.0,
        valid_min_km=100.0,
        valid_max_km=2000.0,
    )
    properties = SpacecraftProperties(
        mass_kg=100.0,
        drag_area_m2=10.0,
        drag_coefficient=2.2,
        srp_area_m2=1.0,
        radiation_pressure_coefficient=1.0,
    )
    state = _gcrs_state()
    end = START + TimeDelta(3600.0, format="sec")
    base = NumericalPropagator([CentralGravity(mu_km3_s2=MU), J2()]).propagate(
        initial_state=state, start=START, end=end
    )
    with_drag = NumericalPropagator(
        [CentralGravity(mu_km3_s2=MU), J2(), AtmosphericDrag(properties, atmosphere)]
    ).propagate(initial_state=state, start=START, end=end)
    comparison = compare_trajectories(base, with_drag, "central+J2", "central+J2+drag")
    # Drag removes orbital energy.
    assert comparison.specific_energy_difference_km2_s2 < 0.0


def test_force_components_sum_to_total():
    """The total acceleration equals the sum of individual contributions."""
    epoch = START
    position = (7000.0, 0.0, 0.0)
    velocity = (0.0, math.sqrt(MU / 7000.0), 0.0)
    models = [CentralGravity(mu_km3_s2=MU), J2()]
    evaluations = [model.force_evaluation(epoch, position, velocity) for model in models]
    total, breakdown = compose_accelerations(evaluations)
    assert len(breakdown) == 2
    expected = tuple(sum(b.acceleration_gcrs_km_s2[i] for b in breakdown) for i in range(3))
    assert total == pytest.approx(expected, abs=1e-15)


def test_third_body_sun_changes_trajectory():
    """Adding Sun third-body gravity produces a nonzero trajectory difference."""
    state = _gcrs_state()
    end = START + TimeDelta(3600.0, format="sec")
    base = NumericalPropagator([CentralGravity(mu_km3_s2=MU), J2()]).propagate(
        initial_state=state, start=START, end=end
    )
    perturbed = NumericalPropagator(
        [CentralGravity(mu_km3_s2=MU), J2(), sun_third_body()]
    ).propagate(initial_state=state, start=START, end=end)
    comparison = compare_trajectories(base, perturbed, "central+J2", "central+J2+Sun")
    assert comparison.position_difference_km > 0.0
