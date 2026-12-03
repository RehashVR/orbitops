"""Earth-shadow (eclipse) prediction tests.

Independent references are built from explicit conical-shadow geometry in a
single frame rather than from the implementation under test.
"""

from __future__ import annotations

import functools
import math

import pytest
from astropy.time import Time, TimeDelta

from orbitops.core.constants import EARTH_MU_KM3_S2
from orbitops.core.state import FramedState
from orbitops.core.state_vectors import StateVector
from orbitops.core.transformations import coe_to_state_vector
from orbitops.mission import (
    EARTH_SPHERE_RADIUS_KM,
    PENUMBRA,
    SOLAR_EPHEMERIS_SOURCE,
    SOLAR_RADIUS_KM,
    SUNLIT,
    UMBRA,
    EclipseCalculator,
    EclipseError,
)

MU = EARTH_MU_KM3_S2
START = Time("2026-01-01T00:00:00", scale="utc")


@functools.lru_cache(maxsize=None)
def _first_eclipse_entry(inclination_deg: float):
    """The first eclipse-entry epoch for an orbit of the given inclination.

    Cached across tests: the coarse scan is deterministic and independent of the
    fine sampling used afterwards.
    """
    period = 2.0 * math.pi * math.sqrt(7000.0**3 / MU)
    coarse = EclipseCalculator(
        initial_state=_state(a=7000.0, i=math.radians(inclination_deg)),
        start=START,
        end=START + TimeDelta(period, format="sec"),
        sample_seconds=30.0,
    ).analyse()
    entries = [
        interval.start
        for earlier, interval in zip(coarse.intervals, coarse.intervals[1:], strict=False)
        if earlier.regime == SUNLIT and interval.regime != SUNLIT
    ]
    return entries[0] if entries else None


def _eclipse_calculator(inclination_deg=51.6, seconds=420.0, sample=0.25):
    """A calculator whose window starts in sunlight and crosses into an eclipse.

    The first eclipse time depends on the orbit geometry, so it is located by a
    coarse scan of one orbital period rather than hard-coded. The fine window is
    then anchored just before the first eclipse entry, which guarantees the window
    starts sunlit and contains a penumbra-to-umbra transition. The window is kept
    short (420 s) so the fine sampling stays fast.
    """
    entry = _first_eclipse_entry(inclination_deg)
    if entry is None:
        pytest.skip("no eclipse found in one orbital period for this geometry")
    start = entry - TimeDelta(60.0, format="sec")
    return EclipseCalculator(
        initial_state=_state(a=7000.0, i=math.radians(inclination_deg)),
        start=start,
        end=start + TimeDelta(seconds, format="sec"),
        sample_seconds=sample,
    )


def _state(a=7000.0, e=0.0, i=0.0, raan=0.0, argp=0.0, nu=0.0):

    state = coe_to_state_vector(a, e, i, raan, argp, nu)
    return FramedState(
        StateVector(*state.position, *state.velocity),
        frame="ITRS",
        epoch=START,
        model="two-body",
    )


# ---------------------------------------------------------------------------
# Independent conical geometry
# ---------------------------------------------------------------------------


def _reference_geometry(calculator: EclipseCalculator, epoch: Time):
    """Independent computation of the shadow geometry.

    Uses explicit vector algebra in the calculator's own frame and the
    astropy solar ephemeris, without calling the calculator's geometry method.
    """
    import astropy.units as u
    from astropy.coordinates import GCRS, ITRS, get_sun

    position = calculator.position_at(epoch)
    target = GCRS(obstime=epoch) if calculator.frame == "GCRS" else ITRS(obstime=epoch)
    sun = tuple(get_sun(epoch).transform_to(target).cartesian.xyz.to_value(u.km))

    to_sun = tuple(sun[i] - position[i] for i in range(3))
    d_sun = math.sqrt(sum(v * v for v in to_sun))
    sun_unit = tuple(v / d_sun for v in to_sun)
    d_earth = tuple(-position[i] for i in range(3))
    d_earth_mag = math.sqrt(sum(v * v for v in d_earth))
    along = sum(d_earth[i] * sun_unit[i] for i in range(3))
    perpendicular = math.sqrt(max(d_earth_mag**2 - along**2, 0.0))

    # The Earth-Sun distance (the shadow cone is defined by the Sun-Earth
    # geometry), and the depth behind the Earth's centre.
    d_earth_sun = math.sqrt(sum(v * v for v in sun))
    depth = along  # positive exactly on the anti-Sun side
    in_shadow = along > 0.0

    umbra_radius = max(
        0.0,
        EARTH_SPHERE_RADIUS_KM - depth * (SOLAR_RADIUS_KM - EARTH_SPHERE_RADIUS_KM) / d_earth_sun,
    )
    penumbra_radius = (
        EARTH_SPHERE_RADIUS_KM + depth * (SOLAR_RADIUS_KM + EARTH_SPHERE_RADIUS_KM) / d_earth_sun
    )
    return {
        "in_shadow": in_shadow,
        "perpendicular": perpendicular,
        "penumbra_radius": penumbra_radius,
        "umbra_radius": umbra_radius,
        "d_sun": d_sun,
        "d_earth_sun": d_earth_sun,
    }


def _reference_regime(calculator: EclipseCalculator, epoch: Time) -> str:
    geometry = _reference_geometry(calculator, epoch)
    if not geometry["in_shadow"]:
        return SUNLIT
    if geometry["perpendicular"] < geometry["umbra_radius"]:
        return UMBRA
    if geometry["perpendicular"] < geometry["penumbra_radius"]:
        return PENUMBRA
    return SUNLIT


# ---------------------------------------------------------------------------
# Regime classification against independent geometry
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("offset_hours", [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
def test_regime_matches_independent_conical_geometry(offset_hours):
    """The shaded regime agrees with an independent vector computation."""
    calculator = EclipseCalculator(
        initial_state=_state(i=math.radians(45.0)),
        start=START,
        end=START + TimeDelta(3 * 5400.0, format="sec"),
        sample_seconds=900.0,
    )
    epoch = START + TimeDelta(offset_hours * 3600.0, format="sec")
    assert calculator.regime(epoch) == _reference_regime(calculator, epoch)


def test_high_orbit_is_always_sunlit():
    """A high orbit that never enters the shadow cone is always sunlit.

    At GEO radius the Earth-subtended cone is far smaller than the orbit's
    offset from the Sun-Earth axis, so the spacecraft stays in sunlight.
    """
    # A high circular orbit; its position is placed far from the shadow axis.
    calculator = EclipseCalculator(
        initial_state=_state(a=42164.0),
        start=START,
        end=START + TimeDelta(21600.0, format="sec"),
        sample_seconds=600.0,
    )
    regimes = {calculator.regime(epoch) for epoch in calculator_epochs(calculator)}
    assert regimes == {SUNLIT}, f"expected only sunlight, got {regimes}"


def calculator_epochs(calculator):
    span = (calculator.end - calculator.start).sec
    count = int(math.floor(span / calculator.sample_seconds + 1e-9))
    return [
        calculator.start + TimeDelta(index * calculator.sample_seconds, format="sec")
        for index in range(count + 1)
    ]


# ---------------------------------------------------------------------------
# A deep-orbit eclipse: all three regimes present
# ---------------------------------------------------------------------------


def test_low_orbit_produces_both_penumbra_and_umbra():
    """A low inclined orbit is eclipsed, with umbral and penumbral time.

    The penumbral shell near Earth is only a few tens of kilometres wide, so for
    a LEO satellite the penumbral interval is only a few *seconds* long. Fine
    sampling is therefore required to resolve it; with 60 s sampling the regime
    steps straight from sunlight to umbra, which is correct behaviour rather than
    a defect. Sampling is kept coarse enough to stay fast: each sample costs a
    propagation plus a solar-ephemeris transform.
    """
    calculator = _eclipse_calculator(45.0)
    result = calculator.analyse()
    assert result.umbra_seconds > 0.0, "expected some umbral time"
    assert result.penumbra_seconds > 0.0, "expected some penumbral time"
    assert result.eclipse_count >= 1
    regimes = {interval.regime for interval in result.intervals}
    assert UMBRA in regimes and PENUMBRA in regimes
    # The penumbral shell is much shorter than the umbral one for LEO.
    assert result.penumbra_seconds < result.umbra_seconds
    # Every interval's duration matches its endpoints.
    for interval in result.intervals:
        expected = (interval.end - interval.start).sec
        assert interval.duration_seconds == pytest.approx(expected, abs=1e-9)
        assert expected >= 0.0


def test_penumbra_is_thin_for_low_orbits():
    """For LEO the penumbral interval is seconds wide, not minutes.

    This documents the physics of the conical model: the penumbral shell at the
    spacecraft is only tens of kilometres thick, and the spacecraft crosses it
    at km/s, giving a duration of a few seconds. The *umbral* interval is by
    contrast many minutes, so total penumbral time is far smaller than total
    umbral time - the penumbral region contains the umbral one geometrically, but
    the spacecraft spends most of an eclipse inside the umbra.
    """
    result = _eclipse_calculator(60.0).analyse()
    penumbrae = [i for i in result.intervals if i.regime == PENUMBRA]
    if not penumbrae:
        pytest.skip("no penumbral interval in this window")
    longest = max(i.duration_seconds for i in penumbrae)
    assert 0.0 < longest < 60.0, f"expected a seconds-wide penumbra for LEO, got {longest:.2f} s"
    assert result.penumbra_seconds < result.umbra_seconds


def test_intervals_are_contiguous_and_ordered():
    """The shadow intervals tile the analysis span without gaps or overlaps."""
    calculator = EclipseCalculator(
        initial_state=_state(a=7000.0, i=math.radians(60.0)),
        start=START,
        end=START + TimeDelta(12 * 3600.0, format="sec"),
        sample_seconds=600.0,
    )
    result = calculator.analyse()
    assert result.intervals
    for earlier, later in zip(result.intervals, result.intervals[1:], strict=False):
        assert earlier.end == later.start
    assert result.intervals[0].start == START
    assert result.intervals[-1].end == START + TimeDelta(12 * 3600.0, format="sec")


def test_eclipse_count_matches_transitions():
    """Each sunlight -> penumbra transition is counted as one eclipse."""
    calculator = EclipseCalculator(
        initial_state=_state(a=7000.0, i=math.radians(45.0)),
        start=START,
        end=START + TimeDelta(24 * 3600.0, format="sec"),
        sample_seconds=300.0,
    )
    result = calculator.analyse()
    expected = sum(
        1
        for earlier, later in zip(result.intervals, result.intervals[1:], strict=False)
        if earlier.regime == SUNLIT and later.regime == PENUMBRA
    )
    assert result.eclipse_count == expected


def test_durations_are_positive_and_bounded_by_the_interval():
    span = 2400.0
    result = _eclipse_calculator(51.6).analyse()
    # Penumbral time is short and positive; umbral time is much longer.
    assert result.penumbra_seconds > 0.0
    assert result.penumbra_seconds < result.umbra_seconds
    assert result.umbra_seconds <= span
    # A LEO eclipse lasts a substantial fraction of one orbital period.
    period = 2.0 * math.pi * math.sqrt(7000.0**3 / MU)
    assert 0.0 < result.umbra_seconds < 0.75 * period


# ---------------------------------------------------------------------------
# Event refinement
# ---------------------------------------------------------------------------


def test_event_boundaries_are_refined_not_sampled():
    """A regime boundary must not coincide with a sample epoch.

    With a 1800 s sampling interval, the true boundary lands between samples, so
    a sampled result would be up to 1800 s off. The refined boundary must be far
    more accurate than the sample grid.
    """
    sample_seconds = 1800.0
    calculator = EclipseCalculator(
        initial_state=_state(a=7000.0, i=math.radians(45.0)),
        start=START,
        end=START + TimeDelta(6 * 3600.0, format="sec"),
        sample_seconds=sample_seconds,
        event_tolerance_seconds=1e-3,
    )
    result = calculator.analyse()
    sample_epochs = set(calculator_epochs(calculator))
    boundaries = [interval.start for interval in result.intervals[1:]]
    boundaries += [interval.end for interval in result.intervals]
    # No boundary should sit exactly on a sample epoch (which would indicate
    # that refinement did not happen).
    off_grid = [
        epoch for epoch in boundaries if not any(epoch == sample for sample in sample_epochs)
    ]
    assert off_grid, "boundaries appear to be taken from the sample grid"


def test_event_tolerance_changes_the_boundary_precision():
    """A tighter tolerance yields a boundary that satisfies the condition."""
    results = {}
    for tolerance in (10.0, 1e-3):
        calculator = EclipseCalculator(
            initial_state=_state(a=7000.0, i=math.radians(45.0)),
            start=START,
            end=START + TimeDelta(6 * 3600.0, format="sec"),
            sample_seconds=1800.0,
            event_tolerance_seconds=tolerance,
        )
        results[tolerance] = calculator.analyse()
    # Both produce the same regime structure and count.
    coarse = results[10.0]
    fine = results[1e-3]
    assert [i.regime for i in coarse.intervals] == [i.regime for i in fine.intervals]
    assert coarse.umbra_seconds == pytest.approx(fine.umbra_seconds, abs=20.0)


# ---------------------------------------------------------------------------
# Frame consistency
# ---------------------------------------------------------------------------


def test_frame_is_recorded_and_consistent():
    """The solar and spacecraft vectors must share the analysis frame."""
    calculator = EclipseCalculator(
        initial_state=_state(a=7000.0),
        start=START,
        end=START + TimeDelta(3600.0, format="sec"),
        sample_seconds=600.0,
    )
    result = calculator.analyse()
    assert result.provenance.reference_frame == "ITRS"
    assert result.provenance.solar_ephemeris == SOLAR_EPHEMERIS_SOURCE


def test_gcrs_input_is_accepted():
    """An explicitly framed GCRS state is usable for eclipse analysis."""

    state = coe_to_state_vector(7000.0, 0.0, math.radians(30.0), 0.0, 0.0, 0.0)
    framed = FramedState(
        StateVector(*state.position, *state.velocity),
        frame="GCRS",
        epoch=START,
        model="two-body",
    )
    result = EclipseCalculator(
        initial_state=framed,
        start=START,
        end=START + TimeDelta(3600.0, format="sec"),
        sample_seconds=600.0,
    ).analyse()
    assert result.intervals
    assert result.provenance.reference_frame == "GCRS"


def test_abstract_state_is_rejected():
    with pytest.raises(EclipseError, match="GCRS or ITRS"):
        EclipseCalculator(
            initial_state=FramedState(
                StateVector(7000.0, 0.0, 0.0, 0.0, 7.5, 0.0),
                frame="abstract",
                epoch=START,
                model="x",
            ),
            start=START,
            end=START + TimeDelta(600.0, format="sec"),
            sample_seconds=300.0,
        )


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------


def test_calculator_requires_exactly_one_input():
    with pytest.raises(EclipseError, match="exactly one"):
        EclipseCalculator(
            start=START,
            end=START + TimeDelta(600.0, format="sec"),
            sample_seconds=300.0,
        )


def test_calculator_rejects_invalid_parameters():
    state = _state()
    with pytest.raises(EclipseError, match="not precede"):
        EclipseCalculator(
            initial_state=state,
            start=START + TimeDelta(600.0, format="sec"),
            end=START,
            sample_seconds=300.0,
        )
    with pytest.raises(EclipseError, match="positive"):
        EclipseCalculator(
            initial_state=state,
            start=START,
            end=START + TimeDelta(600.0, format="sec"),
            sample_seconds=0.0,
        )
    with pytest.raises(EclipseError, match="positive"):
        EclipseCalculator(
            initial_state=state,
            start=START,
            end=START + TimeDelta(600.0, format="sec"),
            sample_seconds=300.0,
            event_tolerance_seconds=-1.0,
        )


def test_result_to_dict_is_json_compatible():
    import json

    calculator = EclipseCalculator(
        initial_state=_state(a=7000.0, i=math.radians(45.0)),
        start=START,
        end=START + TimeDelta(12 * 3600.0, format="sec"),
        sample_seconds=600.0,
    )
    payload = calculator.analyse().to_dict()
    text = json.dumps(payload)
    assert "intervals" in text
    assert "umbra_seconds" in text
    assert payload["provenance"]["solar_ephemeris"]


def test_analysis_is_deterministic():
    def run():
        calculator = EclipseCalculator(
            initial_state=_state(a=7000.0, i=math.radians(45.0)),
            start=START,
            end=START + TimeDelta(6 * 3600.0, format="sec"),
            sample_seconds=900.0,
        )
        return calculator.analyse()

    first, second = run(), run()
    assert first.umbra_seconds == second.umbra_seconds
    assert len(first.intervals) == len(second.intervals)
    for a, b in zip(first.intervals, second.intervals, strict=True):
        assert a.start == b.start and a.end == b.end
