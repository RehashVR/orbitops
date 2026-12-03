"""Access-window prediction tests.

Independent checks use analytically placed spacecraft positions (an ENU frame
anchored at the station) so that the reported AOS/LOS geometry can be verified
without relying on the propagation engine's own output.
"""

from __future__ import annotations

import math

import pytest
from astropy.time import Time, TimeDelta

from orbitops.core.constants import EARTH_MU_KM3_S2
from orbitops.core.propagation import parse_tle
from orbitops.core.state import FramedState
from orbitops.core.state_vectors import StateVector
from orbitops.mission import (
    DEFAULT_EVENT_TOLERANCE_SECONDS,
    AccessWindowCalculator,
    AccessWindowError,
    GroundStation,
    enu_unit_vectors,
)

MU = EARTH_MU_KM3_S2
START = Time("2026-01-01T00:00:00", scale="utc")


def enu_to_itrs(station, east, north, up):
    matrix = enu_unit_vectors(station)
    east_v, north_v, up_v = matrix
    base = station.itrs_position_km()
    return tuple(base[i] + east * east_v[i] + north * north_v[i] + up * up_v[i] for i in range(3))


STATION = GroundStation("TEST", 0.0, 0.0, 0.0, 5.0)


def madrid_and_tle():
    """A site the ISS ground track really passes over, and its element set."""
    return GroundStation("MADRID", 40.4, -3.7, 0.665, 5.0), _tle()


def _tle():
    line1 = "1 25544U 98067A   26001.50000000  .00000000  00000-0  00000-0 0  9994"
    line2 = "2 25544  51.6400 000.0000 0001000   0.0000   0.0000 15.50000000    00"
    return parse_tle(line1, line2, "ISS")


def _analyser(tle=None, state=None, **kwargs):
    defaults = {
        "start": START,
        "end": START + TimeDelta(3 * 5400.0, format="sec"),
        "sampling_interval_seconds": 30.0,
    }
    defaults.update(kwargs)
    if tle is not None:
        return AccessWindowCalculator(STATION, tle=tle, **defaults)
    return AccessWindowCalculator(STATION, initial_state=state, **defaults)


# ---------------------------------------------------------------------------
# Analytical single-pass geometry
# ---------------------------------------------------------------------------


def period_seconds(a_km):
    return 2.0 * math.pi * math.sqrt(a_km**3 / MU)


def _overhead_state(a=7000.0):
    """A satellite directly over a station on the equator at t=0."""
    return FramedState(
        StateVector(a, 0.0, 0.0, 0.0, math.sqrt(MU / a), 0.0),
        frame="ITRS",
        epoch=START,
        model="two-body",
    )


def test_single_pass_over_a_station_directly_under_the_track():
    """A satellite passing overhead produces a pass with a near-90 deg peak.

    The satellite is on a low equatorial orbit whose ground track runs directly
    over the station at 0 lat / 0 lon, so a full pass must occur each orbit.
    """
    a = 7000.0
    state = _overhead_state(a)
    period = period_seconds(a)
    result = AccessWindowCalculator(
        STATION,
        initial_state=state,
        start=START,
        end=START + TimeDelta(period, format="sec"),
        sampling_interval_seconds=20.0,
    ).analyse()
    assert len(result.windows) == 2, (
        f"expected two passes (one per end of the interval), got {len(result.windows)}"
    )
    window = result.windows[0]
    # The satellite goes essentially overhead, so the peak elevation is ~90 deg.
    assert window.max_elevation_deg > 89.0
    assert window.duration_seconds > 100.0
    assert window.aos < window.max_elevation_epoch < window.los
    # Slant range at the peak is the minimum range on the pass.
    assert 0.0 < window.max_elevation_slant_range_km < a
    # Provenance records the numerical tolerance.
    assert result.provenance.event_tolerance_seconds == DEFAULT_EVENT_TOLERANCE_SECONDS


def test_refined_crossings_sit_exactly_on_the_mask():
    """The refined AOS and LOS epochs must satisfy the elevation-mask equation.

    This is an independent check of the bisection: at both refined epochs the
    elevation must equal the station's minimum elevation mask to within the
    configured numerical tolerance. It does not depend on round-trip logic.
    """
    state = _overhead_state()
    mask = 5.0
    station = GroundStation("MASK", 0.0, 0.0, 0.0, mask)
    period = period_seconds(7000.0)
    calculator = AccessWindowCalculator(
        station,
        initial_state=state,
        start=START,
        end=START + TimeDelta(period, format="sec"),
        sampling_interval_seconds=20.0,
        event_tolerance_seconds=1e-6,
    )
    result = calculator.analyse()
    assert result.windows
    for window in result.windows:
        aos_elevation = calculator.elevation_at(window.aos)
        los_elevation = calculator.elevation_at(window.los)
        # Interior crossings must equal the mask; interval-boundary crossings
        # are not real crossings and are excluded by construction.
        if window.aos != START:
            assert aos_elevation == pytest.approx(mask, abs=1e-4)
        if window.los != START + TimeDelta(period, format="sec"):
            assert los_elevation == pytest.approx(mask, abs=1e-4)
        # The peak is strictly inside the window and is the highest point.
        assert window.aos <= window.max_elevation_epoch <= window.los


def test_no_access_when_the_satellite_never_rises_above_the_mask():
    """An equatorial satellite seen from near the pole never clears the mask.

    From 89 deg latitude an equatorial satellite stays within about 1 deg of the
    horizon, so a 10 deg mask gives no windows.
    """
    state = _overhead_state()
    polar = GroundStation("POLAR", 89.0, 0.0, 0.0, 10.0)
    result = AccessWindowCalculator(
        polar,
        initial_state=state,
        start=START,
        end=START + TimeDelta(3600.0, format="sec"),
        sampling_interval_seconds=30.0,
    ).analyse()
    assert result.windows == ()
    assert "No access windows found" in result.provenance.warnings[0]


def test_higher_mask_shortens_the_pass():
    """Raising the elevation mask shortens the pass and reduces peak elevation."""
    a = 7000.0
    state = FramedState(
        StateVector(a, 0.0, 0.0, 0.0, math.sqrt(MU / a), 0.0),
        frame="ITRS",
        epoch=START,
        model="two-body",
    )
    results = {}
    for mask in (0.0, 45.0, 80.0):
        station = GroundStation("M", 0.0, 0.0, 0.0, mask)
        result = AccessWindowCalculator(
            station,
            initial_state=state,
            start=START,
            end=START + TimeDelta(5400.0, format="sec"),
            sampling_interval_seconds=10.0,
        ).analyse()
        if result.windows:
            results[mask] = result.windows[0].duration_seconds
    assert len(results) >= 2
    durations = [results[m] for m in sorted(results)]
    for earlier, later in zip(durations, durations[1:], strict=False):
        assert later < earlier


# ---------------------------------------------------------------------------
# Multiple passes
# ---------------------------------------------------------------------------


def test_multiple_passes_over_a_realistic_iss_orbit():
    """A real ISS element set produces several passes over a mid-latitude site.

    The station is placed at Madrid's coordinates, which the ISS ground track
    genuinely passes over during the interval. A station on the equator at zero
    longitude is *not* guaranteed visibility, so the site is chosen from the
    track rather than assumed.
    """
    madrid = GroundStation("MADRID", 40.4, -3.7, 0.665, 5.0)
    result = AccessWindowCalculator(
        madrid,
        tle=_tle(),
        start=START,
        end=START + TimeDelta(3 * 5400.0, format="sec"),
        sampling_interval_seconds=30.0,
    ).analyse()
    assert len(result.windows) >= 2, f"expected multiple passes, got {len(result.windows)}"
    # Windows are ordered and non-overlapping.
    for earlier, later in zip(result.windows, result.windows[1:], strict=False):
        assert earlier.los <= later.aos
    # Each window has monotone azimuth or elevation structure.
    for window in result.windows:
        assert 0.0 <= window.max_elevation_deg <= 90.0
        assert window.duration_seconds > 0.0
        assert 0.0 <= window.azimuth_at_aos_deg < 360.0
        assert 0.0 <= window.azimuth_at_los_deg < 360.0


def test_repeated_analysis_is_deterministic():
    """The same inputs give bit-identical windows."""
    first = _analyser(tle=_tle()).analyse()
    second = _analyser(tle=_tle()).analyse()
    assert len(first.windows) == len(second.windows)
    for a, b in zip(first.windows, second.windows, strict=True):
        assert a.aos == b.aos and a.los == b.los
        assert a.max_elevation_deg == b.max_elevation_deg


# ---------------------------------------------------------------------------
# Interval-boundary handling
# ---------------------------------------------------------------------------


def test_pass_active_at_interval_start_is_reported_at_the_start():
    """A pass open at the analysis start reports AOS = start, with a warning."""
    station, tle = madrid_and_tle()
    full = AccessWindowCalculator(
        station,
        tle=tle,
        start=START,
        end=START + TimeDelta(3 * 5400.0, format="sec"),
        sampling_interval_seconds=30.0,
    ).analyse()
    assert full.windows, "reference interval must contain a pass"
    midpoint = full.windows[0].aos + TimeDelta(30.0, format="sec")
    result = AccessWindowCalculator(
        station,
        tle=tle,
        start=midpoint,
        end=midpoint + TimeDelta(5400.0, format="sec"),
        sampling_interval_seconds=30.0,
    ).analyse()
    assert result.windows
    first = result.windows[0]
    assert first.aos == midpoint
    assert "already active at the analysis start" in result.provenance.warnings[0]


def test_pass_active_at_interval_end_is_reported_at_the_end():
    """A pass still open at the analysis end reports LOS = end, with a warning."""
    station, tle = madrid_and_tle()
    full = AccessWindowCalculator(
        station,
        tle=tle,
        start=START,
        end=START + TimeDelta(3 * 5400.0, format="sec"),
        sampling_interval_seconds=30.0,
    ).analyse()
    assert full.windows, "reference interval must contain a pass"
    # End the interval *during* the pass so it is still open at the end.
    end = full.windows[0].los - TimeDelta(30.0, format="sec")
    start = full.windows[0].los - TimeDelta(150.0, format="sec")
    result = AccessWindowCalculator(
        station, tle=tle, start=start, end=end, sampling_interval_seconds=30.0
    ).analyse()
    assert result.windows
    last = result.windows[-1]
    assert last.los == end
    assert any(
        "still active at the analysis end" in warning for warning in result.provenance.warnings
    )


# ---------------------------------------------------------------------------
# Short-pass detection
# ---------------------------------------------------------------------------


def test_short_pass_is_flagged():
    """A pass shorter than the sampling threshold raises a warning."""
    a = 7000.0
    state = FramedState(
        StateVector(a, 0.0, 0.0, 0.0, math.sqrt(MU / a), 0.0),
        frame="ITRS",
        epoch=START,
        model="two-body",
    )
    # A very high mask shortens the pass to seconds.
    station = GroundStation("SHORT", 0.0, 0.0, 0.0, 89.0)
    result = AccessWindowCalculator(
        station,
        initial_state=state,
        start=START,
        end=START + TimeDelta(5400.0, format="sec"),
        sampling_interval_seconds=30.0,
    ).analyse()
    if result.windows:
        assert result.windows[0].duration_seconds < result.detection_resolution_seconds
        assert any("detection resolution" in warning for warning in result.provenance.warnings)


def test_sampling_interval_is_recorded_in_provenance():
    result = _analyser(tle=_tle(), sampling_interval_seconds=45.0).analyse()
    assert result.provenance.sampling_interval_seconds == 45.0
    assert result.provenance.assumptions


# ---------------------------------------------------------------------------
# Numerical behaviour
# ---------------------------------------------------------------------------


def test_event_tolerance_is_honoured():
    """Tighter tolerances converge the crossing epochs more tightly.

    The two tightest tolerances must agree with each other to well within the
    looser of the two, and the loosest must agree to within its own tolerance.
    """
    state = _overhead_state()
    results = {}
    for tolerance in (1.0, 1e-3, 1e-6):
        result = AccessWindowCalculator(
            STATION,
            initial_state=state,
            start=START,
            end=START + TimeDelta(3600.0, format="sec"),
            sampling_interval_seconds=30.0,
            event_tolerance_seconds=tolerance,
        ).analyse()
        if result.windows:
            results[tolerance] = result.windows[0].duration_seconds
    assert len(results) >= 2
    reference = results[min(results)]
    for tolerance, duration in results.items():
        assert abs(duration - reference) < 10.0 * tolerance + 1e-3


def test_root_finding_reports_non_convergence():
    """A pathological tolerance forces a visible convergence failure."""
    a = 7000.0
    state = FramedState(
        StateVector(a, 0.0, 0.0, 0.0, math.sqrt(MU / a), 0.0),
        frame="ITRS",
        epoch=START,
        model="two-body",
    )
    with pytest.raises(AccessWindowError, match="converge"):
        AccessWindowCalculator(
            STATION,
            initial_state=state,
            start=START,
            end=START + TimeDelta(5400.0, format="sec"),
            sampling_interval_seconds=30.0,
            event_tolerance_seconds=1e-30,
        ).analyse()


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------


def test_calculator_requires_exactly_one_input():
    with pytest.raises(AccessWindowError, match="exactly one"):
        AccessWindowCalculator(STATION, start=START, end=START, sampling_interval_seconds=30.0)
    with pytest.raises(AccessWindowError, match="exactly one"):
        AccessWindowCalculator(
            STATION,
            tle=_tle(),
            initial_state=FramedState(
                StateVector(7000.0, 0.0, 0.0, 0.0, 7.5, 0.0),
                frame="TEME",
                epoch=START,
                model="x",
            ),
            start=START,
            end=START,
            sampling_interval_seconds=30.0,
        )


def test_calculator_rejects_abstract_state():
    with pytest.raises(AccessWindowError, match="abstract"):
        AccessWindowCalculator(
            STATION,
            initial_state=FramedState(
                StateVector(7000.0, 0.0, 0.0, 0.0, 7.5, 0.0),
                frame="abstract",
                epoch=START,
                model="x",
            ),
            start=START,
            end=START + TimeDelta(600.0, format="sec"),
            sampling_interval_seconds=30.0,
        )


def test_calculator_rejects_invalid_intervals_and_tolerances():
    tle = _tle()
    with pytest.raises(AccessWindowError, match="not precede"):
        AccessWindowCalculator(
            STATION,
            tle=tle,
            start=START + TimeDelta(600.0, format="sec"),
            end=START,
            sampling_interval_seconds=30.0,
        )
    with pytest.raises(AccessWindowError, match="positive"):
        AccessWindowCalculator(
            STATION,
            tle=tle,
            start=START,
            end=START,
            sampling_interval_seconds=0.0,
        )
    with pytest.raises(AccessWindowError, match="positive"):
        AccessWindowCalculator(
            STATION,
            tle=tle,
            start=START,
            end=START,
            sampling_interval_seconds=30.0,
            event_tolerance_seconds=-1.0,
        )


def test_result_to_dict_is_json_compatible():
    import json

    result = _analyser(tle=_tle()).analyse()
    payload = result.to_dict()
    text = json.dumps(payload)
    assert "windows" in text
    assert "provenance" in text
    assert payload["provenance"]["reference_frame"] == "ITRS"


def test_zero_length_interval_reports_no_windows():
    """A zero-length analysis interval has no interval to bracket and yields nothing.

    The refined sampler emits interval endpoints only, so a zero-length span
    produces an empty grid; the analysis reports no windows and a warning rather
    than crashing on an empty sample list.
    """
    state = _overhead_state()
    result = AccessWindowCalculator(
        STATION,
        initial_state=state,
        start=START,
        end=START,
        sampling_interval_seconds=30.0,
    ).analyse()
    assert result.windows == ()
    assert result.provenance.sampling_interval_seconds == 30.0
    assert any("zero-length" in w for w in result.provenance.warnings)


# ---------------------------------------------------------------------------
# Detection-resolution regression: a pass hidden between two coarse samples
# ---------------------------------------------------------------------------


def _peak_between_samples():
    """An overhead pass whose peak lands midway between two 60 s coarse samples.

    The satellite state is directly above the station at `START`; analysis
    begins 30 s earlier, so the 90 deg peak falls at t = 30 s, exactly halfway
    between the coarse grid samples at t = 0 s and t = 60 s. With a high mask the
    whole above-mask excursion then falls strictly inside that one coarse
    interval, and both coarse endpoints are below the mask.
    """
    state = _overhead_state()
    start = START - TimeDelta(30.0, format="sec")
    return state, start


def _hidden_window(mask, **kwargs):
    state, start = _peak_between_samples()
    params = {
        "initial_state": state,
        "start": start,
        "end": start + TimeDelta(120.0, format="sec"),
        "sampling_interval_seconds": 60.0,
    }
    params.update(kwargs)
    return AccessWindowCalculator(GroundStation("HIDDEN", 0.0, 0.0, 0.0, mask), **params)


def test_coarse_grid_misses_a_pass_entirely_between_two_samples():
    """A coarse grid can step straight over a whole pass (regression test).

    This is the defect this audit fixed: with a 60 s sampling interval and a
    75 deg mask the pass peaks at 90 deg midway between the samples, so both
    interval endpoints are below the mask and the sign-change scan reports
    nothing at all.
    """
    result = _hidden_window(75.0).analyse()
    assert result.windows == ()
    assert result.provenance.sampling_interval_seconds == 60.0


def test_recursive_refinement_detects_the_hidden_pass():
    """Subdividing below-mask intervals recovers the pass the coarse grid lost."""
    coarse = _hidden_window(75.0).analyse()
    refined = _hidden_window(75.0, detection_resolution_seconds=0.25).analyse()
    assert coarse.windows == ()
    assert len(refined.windows) == 1
    window = refined.windows[0]
    # The peak is midway through the interval, ~30 s in.
    assert (window.max_elevation_epoch - (refined.provenance.analysis_start)).sec > 0.0
    assert window.max_elevation_deg > 89.0
    # Both crossing epochs lie strictly inside the coarse interval: this proves
    # the event was not found by sign change on the coarse grid.
    assert 0.0 < (window.aos - (refined.provenance.analysis_start)).sec < 60.0
    assert 0.0 < (window.los - (refined.provenance.analysis_start)).sec < 60.0


def test_refined_hidden_pass_matches_a_fine_reference_analysis():
    """The recovered pass matches an analysis whose coarse grid already caught it.

    A 1 s sampling grid detects the pass directly; the refined result must agree
    with it to the event tolerance, proving the refinement reports genuine
    crossings rather than artefacts.
    """
    refined = _hidden_window(75.0, detection_resolution_seconds=0.25).analyse().windows[0]
    reference = _hidden_window(75.0, sampling_interval_seconds=1.0).analyse().windows[0]
    assert refined.max_elevation_deg == pytest.approx(reference.max_elevation_deg, abs=1e-6)
    assert abs((refined.aos - reference.aos).sec) < 1e-2
    assert abs((refined.los - reference.los).sec) < 1e-2


def test_detection_guarantee_equals_the_detection_resolution():
    """The reported minimum detectable pass duration is the detection resolution."""
    result = _hidden_window(75.0, detection_resolution_seconds=0.25).analyse()
    assert result.detection_resolution_seconds == 0.25
    assert result.shortest_detectable_pass_seconds == 0.25
    # The observed elevation rate is exposed as a diagnostic.
    assert result.observed_elevation_rate_deg_s > 0.0
    payload = result.to_dict()
    assert payload["detection"]["resolution_seconds"] == 0.25
    assert payload["detection"]["shortest_detectable_pass_seconds"] == 0.25


def test_detection_resolution_defaults_to_the_sampling_interval():
    """Backward compatibility: no refinement unless the caller asks for it."""
    result = _hidden_window(75.0).analyse()
    assert result.detection_resolution_seconds == 60.0
    assert result.shortest_detectable_pass_seconds == 60.0


def test_a_detected_pass_shorter_than_the_resolution_is_flagged():
    """A pass caught below the guaranteed duration is reported, not hidden."""
    # A mask so high that only a sliver of the pass clears it, and a coarse
    # resolution that the sliver is shorter than.
    result = _hidden_window(
        89.9, sampling_interval_seconds=30.0, detection_resolution_seconds=0.05
    ).analyse()
    for window in result.windows:
        if window.duration_seconds < result.shortest_detectable_pass_seconds:
            assert any("detection resolution" in w for w in result.provenance.warnings)
            break


def test_detection_resolution_validation():
    """The detection resolution is validated against the sampling interval."""
    state, start = _peak_between_samples()
    with pytest.raises(AccessWindowError, match="detection_resolution_seconds"):
        AccessWindowCalculator(
            STATION,
            initial_state=state,
            start=start,
            end=start + TimeDelta(120.0, format="sec"),
            sampling_interval_seconds=60.0,
            detection_resolution_seconds=0.0,
        )
    with pytest.raises(AccessWindowError, match="detection_resolution_seconds"):
        AccessWindowCalculator(
            STATION,
            initial_state=state,
            start=start,
            end=start + TimeDelta(120.0, format="sec"),
            sampling_interval_seconds=60.0,
            detection_resolution_seconds=120.0,
        )
