"""Reference-frame transformation tests (GCRS, TEME, ITRS).

Validation strategy:
- Forward/reverse round-trip consistency for every supported frame pair.
- A physically independent check that a fixed inertial direction rotates with
  the Earth in ITRS, and that GCRS and TEME are NOT interchangeable.
- Position and velocity are both validated.
- Epoch consistency and explicit frame/epoch metadata enforcement.
- Error handling when a state lacks the required frame metadata.

The transformations are performed by astropy's native TEME / GCRS / ITRS
implementations; these tests validate the OrbitOps wrapper's frame selection,
epoch propagation, differential handling and error paths.
"""

from __future__ import annotations

import math

import pytest
from astropy.time import Time, TimeDelta

from orbitops.core.frames import (
    FrameStateError,
    gcrs_to_itrs,
    gcrs_to_teme,
    itrs_to_gcrs,
    itrs_to_teme,
    teme_to_gcrs,
    teme_to_itrs,
)
from orbitops.core.state import FramedState
from orbitops.core.state_vectors import StateVector

EPOCH = Time("2026-01-01T12:00:00", scale="utc")


def make_state(frame, position, velocity, epoch=EPOCH, model="conversion"):
    return FramedState(StateVector(*position, *velocity), frame=frame, epoch=epoch, model=model)


def vec_delta(a, b):
    return max(abs(x - y) for x, y in zip(a, b, strict=True))


# A representative LEO-like Cartesian state used throughout.
POSITION = (7000.0, 1000.0, -2000.0)
VELOCITY = (1.0, 6.5, 2.0)


# ---------------------------------------------------------------------------
# Metadata enforcement
# ---------------------------------------------------------------------------


def test_unknown_frame_is_rejected():
    with pytest.raises(ValueError, match="Unknown reference frame"):
        make_state("GALACTIC", POSITION, VELOCITY)


def test_transformation_requires_matching_source_frame():
    """Transforming a state whose frame label does not match raises."""
    state = make_state("ITRS", POSITION, VELOCITY)
    with pytest.raises(FrameStateError, match="expected 'GCRS'"):
        gcrs_to_itrs(state)


def test_missing_epoch_metadata_is_rejected():
    with pytest.raises(TypeError, match="astropy"):
        FramedState(
            StateVector(*POSITION, *VELOCITY),
            frame="TEME",
            epoch="2026-01-01T00:00:00",  # not a Time object
        )


def test_state_preserves_epoch_through_transformation():
    state = make_state("TEME", POSITION, VELOCITY)
    converted = teme_to_gcrs(state)
    assert converted.epoch == state.epoch
    assert math.isclose((converted.epoch - state.epoch).sec, 0.0, abs_tol=1e-9)


def test_with_frame_only_relabels():
    """with_frame() changes the label without transforming coordinates."""
    state = make_state("TEME", POSITION, VELOCITY)
    relabelled = state.with_frame("GCRS")
    assert relabelled.frame == "GCRS"
    assert relabelled.position == state.position


# ---------------------------------------------------------------------------
# Round-trip consistency
# ---------------------------------------------------------------------------


ROUND_TRIPS = [
    ("TEME", "GCRS", teme_to_gcrs, gcrs_to_teme),
    ("GCRS", "ITRS", gcrs_to_itrs, itrs_to_gcrs),
    ("TEME", "ITRS", teme_to_itrs, itrs_to_teme),
]


@pytest.mark.parametrize("source,target,forward,reverse", ROUND_TRIPS)
def test_round_trip_position_and_velocity(source, target, forward, reverse):
    """Forward then reverse transformation recovers the original state."""
    state = make_state(source, POSITION, VELOCITY)
    converted = forward(state)
    recovered = reverse(converted)
    assert recovered.frame == source
    assert vec_delta(recovered.position, state.position) < 1e-8, (
        f"{source}->{target} position round-trip error {vec_delta(recovered.position, state.position):.3e} km"
    )
    assert vec_delta(recovered.velocity, state.velocity) < 1e-10


@pytest.mark.parametrize("source,target,forward,reverse", ROUND_TRIPS)
def test_round_trip_independent_of_epoch_metadata(source, target, forward, reverse):
    """Round-trip agreement holds at a second, independent epoch."""
    other = Time("2026-07-04T03:15:00", scale="utc")
    state = make_state(source, POSITION, VELOCITY, epoch=other)
    converted = forward(state)
    recovered = reverse(converted)
    assert vec_delta(recovered.position, state.position) < 1e-8


# ---------------------------------------------------------------------------
# Physical semantics: the frames are not interchangeable
# ---------------------------------------------------------------------------


def test_gcrs_and_teme_are_not_the_same_frame():
    """GCRS -> TEME is a real transformation, not an identity."""
    state = make_state("GCRS", POSITION, VELOCITY)
    converted = gcrs_to_teme(state)
    # The two frames differ by the equation of the equinoxes, which moves the
    # axes by a small but non-zero amount.
    delta = vec_delta(converted.position, state.position)
    assert delta > 1e-6, f"GCRS and TEME appear identical (delta {delta:.3e} km)"
    assert delta < 1e3, f"unexpectedly large frame difference {delta:.3e} km"


def test_itrs_rotation_differs_substantially_from_inertial_frames():
    """ITRS is Earth-fixed, so it differs far more from TEME/GCRS."""
    teme = make_state("TEME", POSITION, VELOCITY)
    gcrs = make_state("GCRS", POSITION, VELOCITY)
    itrs_from_teme = teme_to_itrs(teme)
    itrs_from_gcrs = gcrs_to_itrs(gcrs)
    # Earth-fixed coordinates differ by kilometres from inertial ones.
    assert vec_delta(itrs_from_teme.position, teme.position) > 100.0
    assert vec_delta(itrs_from_gcrs.position, gcrs.position) > 100.0


def test_earth_rotation_rate_is_recovered_from_velocity_transformation():
    """The ITRS velocity of a stationary-in-TEME point matches Earth's spin.

    An inertial point at rest in TEME appears to move in ITRS at the Earth's
    rotation rate. This validates that the transformation includes the correct
    velocity differential, not just the position rotation.
    """
    stationary = make_state("TEME", (7000.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    itrs = teme_to_itrs(stationary)
    speed = math.sqrt(itrs.vx**2 + itrs.vy**2 + itrs.vz**2)
    expected = 7.2921150e-5 * 7000.0  # Earth rotation rate * radius
    assert math.isclose(speed, expected, rel_tol=1e-6), (
        f"ITRS speed {speed:.6f} km/s vs expected {expected:.6f} km/s"
    )
    # The velocity is tangential (in the ITRS xy-plane) at this position.
    assert abs(itrs.vz) < 1e-6 * speed


def test_epoch_changes_the_earth_rotation_applied():
    """A later epoch rotates the Earth-fixed coordinates further."""
    early = make_state("TEME", POSITION, VELOCITY)
    later = make_state("TEME", POSITION, VELOCITY, epoch=EPOCH + TimeDelta(3600.0, format="sec"))
    itrs_early = teme_to_itrs(early)
    itrs_later = teme_to_itrs(later)
    assert vec_delta(itrs_early.position, itrs_later.position) > 1000.0, (
        "one hour of Earth rotation should move ITRS coordinates by > 1000 km"
    )


def test_sidereal_rotation_over_one_hour():
    """One hour of Earth rotation advances the Earth-fixed longitude."""
    start = Time("2026-01-01T12:00:00", scale="utc")
    one_hour = TimeDelta(3600.0, format="sec", scale="tai")
    a = make_state("TEME", (7000.0, 0.0, 0.0), (0.0, 0.0, 0.0), epoch=start)
    b = make_state("TEME", (7000.0, 0.0, 0.0), (0.0, 0.0, 0.0), epoch=start + one_hour)
    ia = teme_to_itrs(a)
    ib = teme_to_itrs(b)
    angle_a = math.atan2(ia.y, ia.x)
    angle_b = math.atan2(ib.y, ib.x)
    # Signed rotation, reduced to (-pi, pi].
    delta = (angle_b - angle_a + math.pi) % (2.0 * math.pi) - math.pi
    # One sidereal hour is about 15.041 degrees of Earth rotation.
    assert math.isclose(abs(math.degrees(delta)), 15.041, rel_tol=2e-3)


# ---------------------------------------------------------------------------
# Independent numerical checks
# ---------------------------------------------------------------------------


def test_inertial_direction_is_unchanged_by_inertial_transforms():
    """TEME -> GCRS -> TEME leaves a fixed unit direction unchanged."""
    direction = (0.6, -0.8, 0.0)
    magnitude = math.sqrt(sum(c * c for c in direction))
    for minutes in (0.0, 60.0, 360.0, 1440.0):
        state = make_state(
            "TEME",
            direction,
            (0.0, 0.0, 0.0),
            epoch=EPOCH + TimeDelta(minutes * 60.0, format="sec"),
        )
        back = gcrs_to_teme(teme_to_gcrs(state))
        assert vec_delta(back.position, direction) < 1e-9
        assert math.isclose(math.sqrt(sum(c * c for c in back.position)), magnitude, rel_tol=1e-12)


def test_positions_agree_between_itrs_paths():
    """TEME->ITRS and TEME->GCRS->ITRS give the same ITRS position."""
    state = make_state("TEME", POSITION, VELOCITY)
    direct = teme_to_itrs(state)
    via_gcrs = gcrs_to_itrs(teme_to_gcrs(state))
    assert vec_delta(direct.position, via_gcrs.position) < 1e-8
    assert vec_delta(direct.velocity, via_gcrs.velocity) < 1e-9


def test_transformed_states_have_finite_components():
    for source, forward in (("TEME", teme_to_gcrs), ("GCRS", gcrs_to_itrs), ("TEME", teme_to_itrs)):
        result = forward(make_state(source, POSITION, VELOCITY))
        assert all(math.isfinite(c) for c in result.position)
        assert all(math.isfinite(c) for c in result.velocity)


def test_propagation_model_flag_is_preserved():
    """Frame transformation does not silently change the propagation model."""
    state = FramedState(
        StateVector(*POSITION, *VELOCITY),
        frame="TEME",
        epoch=EPOCH,
        model="sgp4",
        provenance="TLE",
    )
    converted = teme_to_gcrs(state)
    assert converted.model == "sgp4"
    assert converted.provenance == "TLE"
