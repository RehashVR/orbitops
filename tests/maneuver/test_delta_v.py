"""Tests for Phase 5: Orbital Maneuver and Trajectory Design.

Tests for delta-v budgeting, propellant calculations, maneuver sequences,
and the Lambert solver framework.
"""

from __future__ import annotations

import math

import pytest
from astropy.time import Time

from orbitops.maneuver.delta_v import (
    cumulative_delta_v,
    delta_v_budget,
    per_maneuver_delta_v,
    total_delta_v,
)
from orbitops.maneuver.models import (
    DeltaV,
    ImpulsiveManeuver,
    ManeuverFrame,
    ManeuverSequence,
    ManeuverType,
    PropellantBudget,
)
from orbitops.maneuver.propellant import (
    burn_budget,
    final_mass,
    propellant_consumed,
    sequence_budget,
)


class TestDeltaVBudget:
    """Tests for delta-v budgeting functions."""

    def test_total_delta_v(self):
        """Test total scalar delta-v budget computation."""
        vectors = [(0.5, 0.0, 0.0), (0.3, 0.0, 0.0), (0.2, 0.0, 0.0)]
        total = total_delta_v(vectors)
        assert abs(total - 1.0) < 1e-10

    def test_per_maneuver_delta_v(self):
        """Test per-maneuver delta-v magnitude computation."""
        vectors = [(0.5, 0.0, 0.0), (0.3, 0.0, 0.0)]
        magnitudes = per_maneuver_delta_v(vectors)
        assert len(magnitudes) == 2
        assert abs(magnitudes[0] - 0.5) < 1e-10
        assert abs(magnitudes[1] - 0.3) < 1e-10

    def test_cumulative_delta_v(self):
        """Test cumulative delta-v computation."""
        vectors = [(0.5, 0.0, 0.0), (0.3, 0.0, 0.0), (0.2, 0.0, 0.0)]
        cum = cumulative_delta_v(vectors)
        assert abs(cum[0] - 0.5) < 1e-10
        assert abs(cum[1] - 0.8) < 1e-10
        assert abs(cum[2] - 1.0) < 1e-10

    def test_delta_v_budget(self):
        """Test complete delta-v budget dictionary."""
        vectors = [(1.0, 0.0, 0.0), (0.5, 0.0, 0.0)]
        budget = delta_v_budget(vectors)
        assert budget["total_delta_v_km_s"] == 1.5
        assert budget["per_maneuver_delta_v_km_s"] == (1.0, 0.5)
        assert budget["cumulative_delta_v_km_s"] == (1.0, 1.5)


class TestPropellant:
    """Tests for propellant mass budgeting functions."""

    def test_final_mass(self):
        """Test final mass computation via rocket equation."""
        fm = final_mass(
            initial_mass_kg=1000.0,
            delta_v_km_s=1.0,
            specific_impulse_s=300.0,
        )
        # m_final = 1000 * exp(-1000 / (300 * 9.80665))
        expected = 1000.0 * math.exp(-1000.0 / (300.0 * 9.80665))
        assert abs(fm - expected) < 1e-6

    def test_propellant_consumed(self):
        """Test propellant consumed computation."""
        pc = propellant_consumed(
            initial_mass_kg=1000.0,
            delta_v_km_s=1.0,
            specific_impulse_s=300.0,
        )
        fm = final_mass(1000.0, 1.0, 300.0)
        assert abs(pc - (1000.0 - fm)) < 1e-6

    def test_burn_budget(self):
        """Test complete burn budget dictionary."""
        budget = burn_budget(
            initial_mass_kg=1000.0,
            delta_v_km_s=1.0,
            specific_impulse_s=300.0,
        )
        assert budget["initial_mass_kg"] == 1000.0
        assert budget["final_mass_kg"] > 0.0
        assert budget["propellant_consumed_kg"] > 0.0
        assert budget["within_dry_mass_limit"] is True

    def test_burn_budget_dry_mass_limit(self):
        """Test burn budget with dry-mass limit violation."""
        budget = burn_budget(
            initial_mass_kg=1000.0,
            delta_v_km_s=20.0,  # Large delta-v will reduce mass significantly
            specific_impulse_s=300.0,
            dry_mass_limit_kg=900.0,
        )
        assert budget["within_dry_mass_limit"] is False

    def test_sequence_budget(self):
        """Test propellant budget for a maneuver sequence."""
        maneuvers = [
            {"delta_v_km_s": 1.0, "specific_impulse_s": 300.0},
            {"delta_v_km_s": 0.5, "specific_impulse_s": 300.0},
        ]
        budget = sequence_budget(
            initial_mass_kg=1000.0,
            maneuvers=maneuvers,
        )
        assert budget["initial_mass_kg"] == 1000.0
        assert budget["final_mass_kg"] > 0.0
        assert budget["total_propellant_consumed_kg"] > 0.0
        assert "per_burn" in budget
        assert len(budget["per_burn"]) == 2


class TestModels:
    """Tests for existing maneuver data models."""

    def test_maneuver_types(self):
        """Test ManeuverType values."""
        assert ManeuverType.PROGRADE == "prograde"
        assert ManeuverType.RETROGRADE == "retrograde"

    def test_maneuver_frames(self):
        """Test ManeuverFrame values."""
        assert ManeuverFrame.GCRS == "GCRS"
        assert ManeuverFrame.RTN == "RTN"

    def test_delta_v_creation(self):
        """Test DeltaV vector creation and validation."""
        dv = DeltaV(
            vector_gcrs_km_s=(1.0, 0.0, 0.0),
            magnitude_km_s=1.0,
            frame="GCRS",
        )
        assert dv.magnitude_km_s == 1.0
        assert dv.frame == "GCRS"

    def test_delta_v_mismatch_rejected(self):
        """Test DeltaV magnitude-vector mismatch rejection."""
        with pytest.raises(ValueError):
            DeltaV(
                vector_gcrs_km_s=(1.0, 0.0, 0.0),
                magnitude_km_s=0.5,  # Mismatched magnitude
                frame="GCRS",
            )

    def test_impulsive_maneuver_creation(self):
        """Test ImpulsiveManeuver creation."""
        from orbitops.core.state import FramedState
        from orbitops.core.state_vectors import StateVector

        pre_state = FramedState(
            state=StateVector(
                x=10000.0,
                y=0.0,
                z=0.0,
                vx=1.0,
                vy=0.0,
                vz=0.0,
            ),
            frame="GCRS",
            epoch=Time("2026-01-01T00:00:00"),
            model="two-body",
        )

        dv = DeltaV(
            vector_gcrs_km_s=(0.5, 0.0, 0.0),
            magnitude_km_s=0.5,
            frame="GCRS",
        )

        result = ImpulsiveManeuver(
            maneuver_type=ManeuverType.CUSTOM,
            epoch=0.0,
            frame="GCRS",
            delta_v=dv,
            pre_state=pre_state,
            post_state=pre_state,
            delta_specific_energy_km2_s2=0.0,
            delta_angular_momentum_km2_s=0.0,
            provenance="test",
        )
        assert result.maneuver_type == "custom"
        assert result.epoch == 0.0


class TestPropellantBudgetModel:
    """Tests for PropellantBudget data model."""

    def test_propellant_budget_creation(self):
        """Test PropellantBudget dataclass creation."""
        budget = PropellantBudget(
            initial_mass_kg=1000.0,
            final_mass_kg=500.0,
            propellant_consumed_kg=500.0,
            propellant_remaining_kg=0.0,
            specific_impulse_s=300.0,
            delta_v_km_s=1.0,
            dry_mass_limit_kg=None,
            within_dry_mass_limit=True,
        )
        assert budget.initial_mass_kg == 1000.0
        assert budget.final_mass_kg == 500.0
        assert budget.propellant_consumed_kg == 500.0
        assert budget.specific_impulse_s == 300.0
        assert budget.delta_v_km_s == 1.0


class TestManeuverSequenceModel:
    """Tests for ManeuverSequence data model."""

    def test_maneuver_sequence_creation(self):
        """Test ManeuverSequence dataclass creation."""
        from orbitops.core.state import FramedState
        from orbitops.core.state_vectors import StateVector
        from orbitops.maneuver.models import ImpulsiveManeuver

        pre_state = FramedState(
            state=StateVector(x=10000, y=0, z=0, vx=1, vy=0, vz=0),
            frame="GCRS",
            epoch=Time("2026-01-01T00:00:00"),
            model="two-body",
        )

        dv = DeltaV(
            vector_gcrs_km_s=(0.5, 0.0, 0.0),
            magnitude_km_s=0.5,
            frame="GCRS",
        )

        maneuver = ImpulsiveManeuver(
            maneuver_type=ManeuverType.CUSTOM,
            epoch=0.0,
            frame="GCRS",
            delta_v=dv,
            pre_state=pre_state,
            post_state=pre_state,
            delta_specific_energy_km2_s2=0.0,
            delta_angular_momentum_km2_s=0.0,
            provenance="test",
        )

        sequence = ManeuverSequence(
            maneuvers=(maneuver,),
            total_delta_v_km_s=0.5,
            total_transfer_time_seconds=0.0,
            final_state=pre_state,
            assumptions=("two-body",),
            provenance="test",
        )
        assert len(sequence.maneuvers) == 1
        assert sequence.total_delta_v_km_s == 0.5
