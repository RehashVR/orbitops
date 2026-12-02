"""FramedState tests: metadata, unit conventions and provenance."""

from __future__ import annotations

import math

import pytest
from astropy.time import Time

from orbitops.core.state import VALID_FRAMES, FramedState
from orbitops.core.state_vectors import StateVector


def sample(frame="TEME", epoch=None):
    return FramedState(
        StateVector(7000.0, 100.0, -2000.0, 1.0, 6.5, 2.0),
        frame=frame,
        epoch=epoch or Time("2026-01-01T12:00:00", scale="utc"),
        model="sgp4",
        provenance="TLE",
    )


def test_supported_frames():
    assert set(VALID_FRAMES) == {"abstract", "TEME", "GCRS", "ITRS"}


def test_position_and_velocity_accessors():
    state = sample()
    assert state.position == (7000.0, 100.0, -2000.0)
    assert state.velocity == (1.0, 6.5, 2.0)
    assert (state.x, state.y, state.z) == state.position
    assert (state.vx, state.vy, state.vz) == state.velocity


def test_magnitudes():
    state = sample()
    assert math.isclose(state.r_magnitude(), math.sqrt(7000**2 + 100**2 + 2000**2))
    assert math.isclose(state.v_magnitude(), math.sqrt(1**2 + 6.5**2 + 2**2))


def test_phase1a_abstract_frame_is_supported():
    """Phase 1A states remain valid and are never assumed to be GCRS/TEME."""
    state = FramedState(
        StateVector(7000.0, 0.0, 0.0, 0.0, 7.5, 0.0),
        frame="abstract",
        epoch=Time("2026-01-01T12:00:00"),
    )
    assert state.frame == "abstract"


def test_abstract_state_cannot_be_used_for_a_physical_transformation():
    """An abstract Phase 1A state must not be transformed implicitly."""
    from orbitops.core.frames import FrameStateError, teme_to_gcrs

    state = FramedState(
        StateVector(7000.0, 0.0, 0.0, 0.0, 7.5, 0.0),
        frame="abstract",
        epoch=Time("2026-01-01T12:00:00"),
    )
    with pytest.raises(FrameStateError):
        teme_to_gcrs(state)


def test_nan_state_components_are_rejected():
    with pytest.raises(ValueError, match="finite"):
        StateVector(float("nan"), 0.0, 0.0, 0.0, 0.0, 0.0)


def test_epoch_scale_is_reported():
    state = sample()
    assert state.epoch.scale == "utc"


def test_with_frame_creates_a_new_object():
    state = sample()
    relabelled = state.with_frame("GCRS")
    assert relabelled is not state
    assert state.frame == "TEME"
    assert relabelled.frame == "GCRS"


def test_repr_contains_frame_and_epoch():
    text = repr(sample())
    assert "TEME" in text
    assert "2026-01-01" in text


def test_defaults_when_metadata_is_omitted():
    state = FramedState(
        StateVector(7000.0, 0.0, 0.0, 0.0, 7.5, 0.0),
        frame="abstract",
        epoch=Time("2026-01-01T12:00:00"),
    )
    assert state.model == "conversion"
    assert state.provenance == ""
