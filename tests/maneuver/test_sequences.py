"""Tests for the maneuver sequence execution service.

Independent validation:
- The reference final state is produced by manually propagating each arc with
  ``orbitops.core.propagation.propagate_two_body`` and applying the impulses
  step by step — the sequence service is never used to build its own
  reference.
- Mass depletion is validated against the ideal rocket equation applied
  sequentially (per-burn ``final_mass``), matching ``propellant.sequence_budget``.
- Both ``two_body`` and ``dop853`` coast arcs are exercised and must agree.
"""

from __future__ import annotations

import math

import pytest
from astropy.time import Time, TimeDelta

from orbitops.core.dynamics import CentralGravity
from orbitops.core.dynamics.j2 import J2
from orbitops.core.propagation import propagate_numerical, propagate_two_body
from orbitops.core.state import FramedState
from orbitops.core.state_vectors import StateVector
from orbitops.maneuver.models import DeltaV, ManeuverFrame
from orbitops.maneuver.propellant import final_mass
from orbitops.maneuver.sequences import execute_sequence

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


def _dv(dx, dy, dz):
    mag = math.sqrt(dx * dx + dy * dy + dz * dz)
    return DeltaV(vector_gcrs_km_s=(dx, dy, dz), magnitude_km_s=mag, frame=ManeuverFrame.GCRS)


def _benchmark_two_body(state, initial_epoch, maneuvers, final_epoch, mu=MU):
    """Independently propagate the same sequence with the two-body propagator."""
    pos = state.position
    vel = state.velocity
    epoch = initial_epoch
    total_dv = 0.0
    for m in maneuvers:
        target = m["epoch"]
        dt = (target - epoch).to_value("s")
        if dt != 0.0:
            r = propagate_two_body(pos, vel, dt, mu)
            pos = (r.state.x, r.state.y, r.state.z)
            vel = (r.state.vx, r.state.vy, r.state.vz)
        dv = m["delta_v"].vector_gcrs_km_s
        vel = (vel[0] + dv[0], vel[1] + dv[1], vel[2] + dv[2])
        total_dv += m["delta_v"].magnitude_km_s
        epoch = target
    dt = (final_epoch - epoch).to_value("s")
    if dt != 0.0:
        r = propagate_two_body(pos, vel, dt, mu)
        pos = (r.state.x, r.state.y, r.state.z)
        vel = (r.state.vx, r.state.vy, r.state.vz)
    return pos, vel, total_dv


class TestSequenceExecution:
    """Two-burn sequence, validated against an independent benchmark."""

    def _build(self):
        state = _make_state()
        t0 = state.epoch
        m1 = t0 + TimeDelta(300.0, format="sec")
        m2 = t0 + TimeDelta(1200.0, format="sec")
        end = t0 + TimeDelta(1800.0, format="sec")
        maneuvers = (
            {"epoch": m1, "delta_v": _dv(0.0, 0.01, 0.0), "provenance": "burn 1"},
            {"epoch": m2, "delta_v": _dv(0.0, -0.005, 0.0), "provenance": "burn 2"},
        )
        return state, t0, maneuvers, end

    def test_final_state_matches_independent_benchmark(self):
        state, t0, maneuvers, end = self._build()
        report = execute_sequence(state, t0, maneuvers, end, mu_km3_s2=MU)
        ref_pos, ref_vel, ref_dv = _benchmark_two_body(state, t0, maneuvers, end)

        for i in range(3):
            assert report["final_state"].position[i] == pytest.approx(ref_pos[i], abs=1e-6)
            assert report["final_state"].velocity[i] == pytest.approx(ref_vel[i], abs=1e-9)
        assert report["total_delta_v_km_s"] == pytest.approx(ref_dv, rel=1e-12)

    def test_total_delta_v_is_scalar_sum(self):
        state, t0, maneuvers, end = self._build()
        report = execute_sequence(state, t0, maneuvers, end, mu_km3_s2=MU)
        # 0.01 + 0.005, summed as magnitudes (not vector difference).
        assert report["total_delta_v_km_s"] == pytest.approx(0.015, rel=1e-12)

    def test_number_of_burns(self):
        state, t0, maneuvers, end = self._build()
        report = execute_sequence(state, t0, maneuvers, end, mu_km3_s2=MU)
        assert len(report["maneuvers"]) == 2

    def test_exact_burn_epochs_preserved(self):
        state, t0, maneuvers, end = self._build()
        report = execute_sequence(state, t0, maneuvers, end, mu_km3_s2=MU)
        burned_epochs = [m.epoch for m in report["maneuvers"]]
        assert burned_epochs[0] == maneuvers[0]["epoch"]
        assert burned_epochs[1] == maneuvers[1]["epoch"]

    def test_frame_preserved(self):
        state, t0, maneuvers, end = self._build()
        report = execute_sequence(state, t0, maneuvers, end, mu_km3_s2=MU)
        assert report["final_state"].frame == "GCRS"


class TestSequencePropellant:
    """Sequential propellant depletion."""

    def _build(self, isp=220.0):
        state = _make_state()
        t0 = state.epoch
        m1 = t0 + TimeDelta(300.0, format="sec")
        m2 = t0 + TimeDelta(1200.0, format="sec")
        end = t0 + TimeDelta(1800.0, format="sec")
        maneuvers = (
            {
                "epoch": m1,
                "delta_v": _dv(0.0, 0.05, 0.0),
                "specific_impulse_s": isp,
            },
            {
                "epoch": m2,
                "delta_v": _dv(0.0, 0.03, 0.0),
                "specific_impulse_s": isp,
            },
        )
        return state, t0, maneuvers, end, isp

    def test_final_mass_matches_sequential_rocket_equation(self):
        state, t0, maneuvers, end, isp = self._build()
        report = execute_sequence(
            state, t0, maneuvers, end, mu_km3_s2=MU, propellant_model=True, initial_mass_kg=1000.0
        )
        # Sequential depletion reference: burn2 starts at burn1's final mass.
        m1 = final_mass(1000.0, 0.05, isp)
        m2 = final_mass(m1, 0.03, isp)
        assert report["final_mass_kg"] == pytest.approx(m2, rel=1e-9)

    def test_per_burn_mass_chaining(self):
        state, t0, maneuvers, end, isp = self._build()
        report = execute_sequence(
            state, t0, maneuvers, end, mu_km3_s2=MU, propellant_model=True, initial_mass_kg=1000.0
        )
        budgets = report["per_burn_budgets"]
        assert budgets[0]["initial_mass_kg"] == pytest.approx(1000.0)
        assert budgets[1]["initial_mass_kg"] == pytest.approx(budgets[0]["final_mass_kg"])
        assert report["final_mass_kg"] == pytest.approx(budgets[-1]["final_mass_kg"])

    def test_dry_mass_limit_enforced(self):
        state, t0, maneuvers, end, isp = self._build()
        with pytest.raises(ValueError):
            execute_sequence(
                state,
                t0,
                maneuvers,
                end,
                mu_km3_s2=MU,
                propellant_model=True,
                initial_mass_kg=1000.0,
                dry_mass_limit_kg=999.0,
            )

    def test_missing_specific_impulse_rejected(self):
        state, t0, maneuvers, end, isp = self._build()
        bad = ({"epoch": maneuvers[0]["epoch"], "delta_v": _dv(0.0, 0.05, 0.0)},)
        with pytest.raises(ValueError):
            execute_sequence(state, t0, bad, end, mu_km3_s2=MU, propellant_model=True)


class TestSequenceCoastModels:
    """Two-body and DOP853 coast arcs must agree for central gravity."""

    def test_two_body_and_dop853_agree(self):
        state = _make_state()
        t0 = state.epoch
        m1 = t0 + TimeDelta(400.0, format="sec")
        end = t0 + TimeDelta(1500.0, format="sec")
        maneuvers = ({"epoch": m1, "delta_v": _dv(0.0, 0.01, 0.0)},)

        two = execute_sequence(state, t0, maneuvers, end, mu_km3_s2=MU, coast_model="two_body")
        dop = execute_sequence(state, t0, maneuvers, end, mu_km3_s2=MU, coast_model="dop853")

        for i in range(3):
            assert dop["final_state"].position[i] == pytest.approx(
                two["final_state"].position[i], abs=1e-3
            )
            assert dop["final_state"].velocity[i] == pytest.approx(
                two["final_state"].velocity[i], abs=1e-6
            )

    def test_dop853_perturbed_coast_applies_j2(self):
        """The DOP853 coast accepts force models; the result matches a manual
        step-by-step numerical propagation and differs from central gravity."""
        state = _make_state()
        t0 = state.epoch
        m1 = t0 + TimeDelta(400.0, format="sec")
        end = t0 + TimeDelta(1500.0, format="sec")
        maneuvers = ({"epoch": m1, "delta_v": _dv(0.0, 0.01, 0.0)},)
        models = [CentralGravity(MU), J2(mu_km3_s2=MU)]

        perturbed = execute_sequence(
            state,
            t0,
            maneuvers,
            end,
            mu_km3_s2=MU,
            coast_model="dop853",
            force_models=models,
        )
        central = execute_sequence(state, t0, maneuvers, end, mu_km3_s2=MU, coast_model="dop853")

        # Manual reference: coast, burn, coast, all with the same force models.
        first = propagate_numerical(state, start=t0, end=m1, force_models=models)
        pre = StateVector(
            x=first.positions_gcrs_km[-1][0],
            y=first.positions_gcrs_km[-1][1],
            z=first.positions_gcrs_km[-1][2],
            vx=first.velocities_gcrs_km_s[-1][0],
            vy=first.velocities_gcrs_km_s[-1][1] + 0.01,
            vz=first.velocities_gcrs_km_s[-1][2],
        )
        after_burn = FramedState(state=pre, frame="GCRS", epoch=m1, model="two-body")
        second = propagate_numerical(after_burn, start=m1, end=end, force_models=models)

        for i in range(3):
            assert perturbed["final_state"].position[i] == pytest.approx(
                second.positions_gcrs_km[-1][i], abs=1e-6
            )
            assert perturbed["final_state"].velocity[i] == pytest.approx(
                second.velocities_gcrs_km_s[-1][i], abs=1e-9
            )

        # J2 must actually change the trajectory (metres to kilometres, not noise).
        drift = math.sqrt(
            sum(
                (perturbed["final_state"].position[i] - central["final_state"].position[i]) ** 2
                for i in range(3)
            )
        )
        assert drift > 1e-3

    def test_force_models_require_dop853(self):
        state = _make_state()
        with pytest.raises(ValueError):
            execute_sequence(
                state,
                state.epoch,
                (),
                state.epoch,
                coast_model="two_body",
                force_models=[CentralGravity(MU)],
            )

    def test_unknown_coast_model_rejected(self):
        state = _make_state()
        with pytest.raises(ValueError):
            execute_sequence(
                state,
                state.epoch,
                (),
                state.epoch,
                coast_model="magic",
            )


class TestSequenceErrors:
    """Ordering and validation errors."""

    def test_out_of_order_rejected(self):
        state = _make_state()
        t0 = state.epoch
        m_late = t0 + TimeDelta(1200.0, format="sec")
        m_early = t0 + TimeDelta(300.0, format="sec")
        with pytest.raises(ValueError):
            execute_sequence(
                state,
                t0,
                (
                    {"epoch": m_late, "delta_v": _dv(0.0, 0.01, 0.0)},
                    {"epoch": m_early, "delta_v": _dv(0.0, 0.01, 0.0)},
                ),
                t0 + TimeDelta(1800.0, format="sec"),
                mu_km3_s2=MU,
            )

    def test_missing_epoch_rejected(self):
        state = _make_state()
        with pytest.raises(ValueError):
            execute_sequence(
                state,
                state.epoch,
                ({"delta_v": _dv(0.0, 0.01, 0.0)},),
                state.epoch,
                mu_km3_s2=MU,
            )
