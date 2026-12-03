"""Tests for the impulsive maneuver engine.

Validation strategy:
- Position continuity: an impulse changes only velocity, never position.
- Velocity discontinuity: the post-burn velocity equals pre-burn plus dv.
- Epoch and frame preservation: the epoch defaults to the pre-state epoch
  and the frame is preserved on the post-state.
- Energy and angular-momentum changes are checked against independently
  computed specific-energy / angular-momentum differences.
- Both GCRS and RTN delta-v specifications are exercised (RTN is resolved
  against the pre-state).
"""

from __future__ import annotations

import math

import pytest
from astropy.time import Time

from orbitops.core.state import FramedState
from orbitops.core.state_vectors import StateVector
from orbitops.core.transformations import specific_orbital_energy
from orbitops.maneuver.frames import build_rtn_frame, rtn_to_gcrs_delta_v
from orbitops.maneuver.impulses import (
    apply_impulsive_maneuver,
    delta_v_gcrs,
    delta_v_rtn,
    maneuver_angular_momentum_change,
    maneuver_energy_change,
)

MU = 398600.4418


def _make_state():
    return FramedState(
        state=StateVector(
            x=7000.0,
            y=0.0,
            z=0.0,
            vx=0.0,
            vy=math.sqrt(MU / 7000.0),
            vz=0.0,
        ),
        frame="GCRS",
        epoch=Time("2026-01-01T00:00:00"),
        model="two-body",
    )


class TestPositionContinuity:
    """An impulsive maneuver must preserve position exactly."""

    def test_position_unchanged_gcrs_burn(self):
        state = _make_state()
        result = apply_impulsive_maneuver(state, delta_v_gcrs((0.01, 0.0, 0.0)), mu_km3_s2=MU)
        assert result.post_state.position == state.position

    def test_position_unchanged_rtn_burn(self):
        state = _make_state()
        result = apply_impulsive_maneuver(state, delta_v_rtn(0.0, 0.01, 0.0), mu_km3_s2=MU)
        assert result.post_state.position == state.position


class TestVelocityDiscontinuity:
    """The velocity jump must equal the applied delta-v."""

    def test_gcrs_velocity_jump(self):
        state = _make_state()
        dv = (0.01, -0.02, 0.005)
        result = apply_impulsive_maneuver(state, delta_v_gcrs(dv), mu_km3_s2=MU)
        for i in range(3):
            assert result.post_state.velocity[i] == pytest.approx(
                state.velocity[i] + dv[i], abs=1e-12
            )

    def test_rtn_velocity_jump_matches_resolved_vector(self):
        state = _make_state()
        dv_rtn = (0.01, 0.02, 0.0)
        frame = build_rtn_frame(state.position, state.velocity)
        expected_dv = rtn_to_gcrs_delta_v(frame, dv_rtn)

        result = apply_impulsive_maneuver(state, delta_v_rtn(*dv_rtn), mu_km3_s2=MU)
        for i in range(3):
            assert result.post_state.velocity[i] == pytest.approx(
                state.velocity[i] + expected_dv[i], abs=1e-12
            )

    def test_velocity_is_actually_discontinuous(self):
        state = _make_state()
        result = apply_impulsive_maneuver(state, delta_v_gcrs((0.0, 0.01, 0.0)), mu_km3_s2=MU)
        assert result.post_state.velocity != state.velocity


class TestEpochAndFrame:
    """Epoch and frame must be preserved / handled explicitly."""

    def test_epoch_defaults_to_pre_state(self):
        state = _make_state()
        result = apply_impulsive_maneuver(state, delta_v_gcrs((0.0, 0.01, 0.0)), mu_km3_s2=MU)
        assert result.post_state.epoch == state.epoch
        assert result.maneuver.epoch == state.epoch

    def test_explicit_epoch_honoured(self):
        state = _make_state()
        burn_epoch = Time("2026-06-01T00:00:00")
        result = apply_impulsive_maneuver(
            state, delta_v_gcrs((0.0, 0.01, 0.0)), epoch=burn_epoch, mu_km3_s2=MU
        )
        assert result.post_state.epoch == burn_epoch

    def test_frame_preserved(self):
        state = _make_state()
        result = apply_impulsive_maneuver(state, delta_v_gcrs((0.0, 0.01, 0.0)), mu_km3_s2=MU)
        assert result.post_state.frame == "GCRS"


class TestEnergyAndMomentum:
    """Energy and angular-momentum changes computed independently."""

    def test_energy_change(self):
        state = _make_state()
        result = apply_impulsive_maneuver(state, delta_v_gcrs((0.0, 0.01, 0.0)), mu_km3_s2=MU)
        expected = specific_orbital_energy(
            result.post_state.position, result.post_state.velocity, MU
        ) - specific_orbital_energy(state.position, state.velocity, MU)
        assert result.maneuver.delta_specific_energy_km2_s2 == pytest.approx(expected, abs=1e-9)
        # Prograde burn raises specific orbital energy.
        assert result.maneuver.delta_specific_energy_km2_s2 > 0.0

    def test_angular_momentum_change_zero_for_radial_burn(self):
        state = _make_state()
        # A purely radial burn changes speed (energy) but not |h|, since a
        # radial velocity component does not contribute to r x v.
        result = apply_impulsive_maneuver(state, delta_v_rtn(0.01, 0.0, 0.0), mu_km3_s2=MU)
        assert result.maneuver.delta_angular_momentum_km2_s == pytest.approx(0.0, abs=1e-9)
        # Energy does change (speed increased).
        assert abs(result.maneuver.delta_specific_energy_km2_s2) > 0.0

    def test_energy_and_momentum_helpers_consistent(self):
        state = _make_state()
        result = apply_impulsive_maneuver(state, delta_v_rtn(0.01, 0.01, 0.0), mu_km3_s2=MU)
        d_energy = maneuver_energy_change(state, result.post_state, MU)
        d_h = maneuver_angular_momentum_change(state, result.post_state)
        assert d_energy == pytest.approx(result.maneuver.delta_specific_energy_km2_s2, abs=1e-12)
        assert d_h == pytest.approx(result.maneuver.delta_angular_momentum_km2_s, abs=1e-12)


class TestImpulseErrors:
    """Invalid inputs must raise."""

    def test_invalid_mu_rejected(self):
        state = _make_state()
        with pytest.raises(ValueError):
            apply_impulsive_maneuver(state, delta_v_gcrs((0.0, 0.01, 0.0)), mu_km3_s2=0.0)

    def test_rtn_without_components_rejected(self):
        from orbitops.maneuver.models import DeltaV, ManeuverFrame

        state = _make_state()
        bad = DeltaV(
            vector_gcrs_km_s=(0.0, 0.0, 0.0),
            magnitude_km_s=0.0,
            frame=ManeuverFrame.RTN,
            vector_rtn_km_s=None,
        )
        with pytest.raises(ValueError):
            apply_impulsive_maneuver(state, bad, mu_km3_s2=MU)
