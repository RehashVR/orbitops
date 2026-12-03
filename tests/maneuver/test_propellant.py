"""Tests for Phase 5: Propellant and mass budgeting."""

from __future__ import annotations

import math

import pytest

from orbitops.maneuver.propellant import (
    burn_budget,
    final_mass,
    propellant_consumed,
    sequence_budget,
)


class TestFinalMass:
    """Tests for final mass computation."""

    def test_basic_final_mass(self):
        """Test basic final mass computation."""
        fm = final_mass(
            initial_mass_kg=1000.0,
            delta_v_km_s=1.0,
            specific_impulse_s=300.0,
        )
        expected = 1000.0 * math.exp(-1000.0 / (300.0 * 9.80665))
        assert abs(fm - expected) < 1e-6

    def test_zero_delta_v(self):
        """Test that zero delta-v gives same final mass."""
        fm = final_mass(
            initial_mass_kg=1000.0,
            delta_v_km_s=0.0,
            specific_impulse_s=300.0,
        )
        assert fm == 1000.0

    def test_very_large_specific_impulse(self):
        """Test that very large Isp gives final mass close to initial mass."""
        # Use a very large but finite Isp
        fm = final_mass(
            initial_mass_kg=1000.0,
            delta_v_km_s=1.0,
            specific_impulse_s=1e6,
        )
        # With Isp = 1e6 s, the exponent is -1000/(1e6*9.80665) ≈ -0.000102
        # So m_final ≈ 1000 * exp(-0.000102) ≈ 999.898
        assert abs(fm - 1000.0) < 0.15

    def test_negative_delta_v_rejected(self):
        """Test that negative delta-v is rejected."""
        with pytest.raises(ValueError):
            final_mass(
                initial_mass_kg=1000.0,
                delta_v_km_s=-0.1,
                specific_impulse_s=300.0,
            )

    def test_zero_initial_mass_rejected(self):
        """Test that zero initial mass is rejected."""
        with pytest.raises(ValueError):
            final_mass(
                initial_mass_kg=0.0,
                delta_v_km_s=1.0,
                specific_impulse_s=300.0,
            )


class TestPropellantConsumed:
    """Tests for propellant consumed computation."""

    def test_basic_propellant_consumed(self):
        """Test basic propellant consumed computation."""
        pc = propellant_consumed(
            initial_mass_kg=1000.0,
            delta_v_km_s=1.0,
            specific_impulse_s=300.0,
        )
        fm = final_mass(1000.0, 1.0, 300.0)
        assert abs(pc - (1000.0 - fm)) < 1e-6


class TestBurnBudget:
    """Tests for burn budget computation."""

    def test_burn_budget_basic(self):
        """Test basic burn budget."""
        budget = burn_budget(
            initial_mass_kg=1000.0,
            delta_v_km_s=1.0,
            specific_impulse_s=300.0,
        )
        assert budget["initial_mass_kg"] == 1000.0
        assert budget["final_mass_kg"] > 0.0
        assert budget["propellant_consumed_kg"] > 0.0
        assert budget["within_dry_mass_limit"] is True

    def test_burn_budget_dry_mass_violation(self):
        """Test burn budget with dry-mass limit violation."""
        budget = burn_budget(
            initial_mass_kg=1000.0,
            delta_v_km_s=20.0,
            specific_impulse_s=300.0,
            dry_mass_limit_kg=900.0,
        )
        assert budget["within_dry_mass_limit"] is False


class TestSequenceBudget:
    """Tests for sequence propellant budget."""

    def test_sequence_budget_basic(self):
        """Test basic sequence budget."""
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

    def test_sequence_budget_dry_mass_violation(self):
        """Test sequence budget with dry-mass limit violation."""
        maneuvers = [
            {"delta_v_km_s": 15.0, "specific_impulse_s": 300.0},
        ]
        with pytest.raises(ValueError, match="violates dry-mass limit"):
            sequence_budget(
                initial_mass_kg=1000.0,
                maneuvers=maneuvers,
                dry_mass_limit_kg=900.0,
            )

    def test_sequence_budget_dry_mass_violated_on_later_burn(self):
        """The dry-mass limit is enforced after every burn, not only the first."""
        maneuvers = [
            {"delta_v_km_s": 0.25, "specific_impulse_s": 300.0},
            {"delta_v_km_s": 0.25, "specific_impulse_s": 300.0},
        ]
        with pytest.raises(ValueError, match="violates dry-mass limit after burn 2"):
            sequence_budget(
                initial_mass_kg=1000.0,
                maneuvers=maneuvers,
                dry_mass_limit_kg=900.0,
            )
