"""Orbital event detection tests.

Independent references are derived from the orbit geometry (period, node
spacing, periapsis/apapsis timing) rather than from the detector under test.
"""

from __future__ import annotations

import math

import pytest
from astropy.time import Time, TimeDelta

from orbitops.core.constants import EARTH_MU_KM3_S2
from orbitops.core.state import FramedState
from orbitops.core.state_vectors import StateVector, dot_product
from orbitops.core.transformations import coe_to_state_vector
from orbitops.mission import (
    EVENT_KINDS,
    OrbitalEventDetector,
    OrbitalEventError,
)

MU = EARTH_MU_KM3_S2
START = Time("2026-01-01T00:00:00", scale="utc")


def _state(a=7000.0, e=0.0, i=0.0, raan=0.0, argp=0.0, nu=0.0):

    state = coe_to_state_vector(a, e, i, raan, argp, nu)
    return FramedState(
        StateVector(*state.position, *state.velocity),
        frame="ITRS",
        epoch=START,
        model="two-body",
    )


def _detector(state=None, tle=None, hours=3.0, sample=60.0, tolerance=1e-3, **kwargs):
    defaults = {
        "start": START,
        "end": START + TimeDelta(hours * 3600.0, format="sec"),
        "sample_seconds": sample,
        "event_tolerance_seconds": tolerance,
    }
    defaults.update(kwargs)
    if tle is not None:
        return OrbitalEventDetector(tle=tle, **defaults)
    return OrbitalEventDetector(initial_state=state, **defaults)


def _radial_detector(a=12000.0, e=0.3, sample=60.0, tolerance=1e-3):
    """A detector over a window containing both radial turning points.

    The reference state starts at periapsis, so the analysis window is placed to
    span a full period starting half a period later: that puts the apogee near
    the middle and the next perigee at the closing end, covering a complete
    perigee-apogee cycle in a single period.
    """
    period = period_seconds(a)
    start = START + TimeDelta(period * 0.5, format="sec")
    return OrbitalEventDetector(
        initial_state=_state(a=a, e=e),
        start=start,
        end=start + TimeDelta(period, format="sec"),
        sample_seconds=sample,
        event_tolerance_seconds=tolerance,
    )


def period_seconds(a_km):
    return 2.0 * math.pi * math.sqrt(a_km**3 / MU)


# ---------------------------------------------------------------------------
# Node crossings
# ---------------------------------------------------------------------------


def test_inclined_orbit_alternates_node_kinds():
    """An inclined orbit produces ascending and descending node crossings."""
    result = _detector(_state(a=7000.0, i=math.radians(45.0))).analyse()
    ascending = result.by_kind("ascending_node")
    descending = result.by_kind("descending_node")
    assert ascending, "expected ascending-node crossings"
    assert descending, "expected descending-node crossings"
    # Node crossings alternate and are spaced half a period apart.
    nodes = sorted(list(ascending) + list(descending), key=lambda event: event.epoch.jd)
    for earlier, later in zip(nodes, nodes[1:], strict=False):
        assert earlier.kind != later.kind
        spacing = (later.epoch - earlier.epoch).sec
        assert spacing == pytest.approx(period_seconds(7000.0) / 2.0, rel=0.05)


def test_node_events_satisfy_the_event_function():
    """At a node the z-component of position vanishes.

    The residual is bounded relative to the orbit radius and the event
    tolerance: z is zero to the accuracy the epoch was refined to, not to
    machine precision. With a 1 ms event tolerance and a ~7.5 km/s vertical
    rate the residual is about 1e-4 km.
    """
    state = _state(a=7000.0, i=math.radians(30.0))
    detector = _detector(state)
    result = detector.analyse()
    assert result.events
    for event in result.by_kind("ascending_node") + result.by_kind("descending_node"):
        z = abs(event.position[2])
        assert z / event.radius_km() < 1e-6, (
            f"node event z = {z:.3e} km is {z / event.radius_km():.2e} of the "
            "orbit radius, above the bound implied by the event tolerance"
        )
        assert z == pytest.approx(abs(event.event_value), rel=1e-9)
        # The detector's own scalar function must vanish at the event too.
        assert abs(detector._node_function(event.epoch)) == pytest.approx(z, rel=1e-9)


def test_node_classification_matches_velocity_direction():
    """Ascending crossings have vz > 0, descending have vz < 0."""
    detector = _detector(_state(a=7000.0, i=math.radians(60.0)))
    result = detector.analyse()
    assert result.events
    for event in result.events:
        assert detector.state_at(event.epoch).vz != 0.0
    ascending = result.by_kind("ascending_node")
    descending = result.by_kind("descending_node")
    if ascending:
        assert detector.state_at(ascending[0].epoch).vz > 0.0
    if descending:
        assert detector.state_at(descending[0].epoch).vz < 0.0


def test_equatorial_orbit_has_no_node_crossings():
    """A zero-inclination orbit never crosses the z = 0 plane transversely."""
    result = _detector(_state(a=7000.0, i=0.0)).analyse()
    assert result.events == (), "an equatorial orbit should produce no node crossings"


# ---------------------------------------------------------------------------
# Perigee and apogee
# ---------------------------------------------------------------------------


def test_eccentric_orbit_produces_perigee_and_apogee():
    """An eccentric orbit reaches both radial turning points each period."""
    a = 10000.0
    period_seconds(a)
    result = _radial_detector(a=a, e=0.3).analyse()
    assert result.by_kind("perigee"), "expected perigee events"
    assert result.by_kind("apogee"), "expected apogee events"


def test_radial_events_satisfy_the_event_function():
    """At a turning point the radial velocity r dot v vanishes.

    The residual is bounded *relative* to r*v rather than absolutely: the event
    epoch is refined only to the configured numerical tolerance, so the radial
    velocity is zero to that tolerance rather than to machine precision.
    """
    detector = _radial_detector(a=12000.0, e=0.4)
    result = detector.analyse()
    assert result.by_kind("perigee") or result.by_kind("apogee")
    for event in result.by_kind("perigee") + result.by_kind("apogee"):
        residual = abs(dot_product(event.position, event.velocity))
        scale = event.radius_km() * math.sqrt(sum(c * c for c in event.velocity))
        assert residual / scale < 1e-7, (
            f"radial velocity {residual:.3e} at {event.kind} is {residual / scale:.2e} "
            "of the r*v scale, above the 1e-7 bound implied by the event tolerance"
        )
        assert abs(event.event_value) == pytest.approx(residual, rel=1e-9)


def test_perigee_is_the_minimum_radius():
    """The classified perigee really is the local radius minimum."""
    detector = _radial_detector(a=12000.0, e=0.3)
    result = detector.analyse()
    periapsides = result.by_kind("perigee")
    assert periapsides, "expected at least one perigee"
    for event in periapsides:
        before = detector.radius(event.epoch - TimeDelta(30.0, format="sec"))
        after = detector.radius(event.epoch + TimeDelta(30.0, format="sec"))
        radius = event.radius_km()
        assert radius <= before + 1e-6
        assert radius <= after + 1e-6


def test_apogee_is_the_maximum_radius():
    detector = _radial_detector(a=12000.0, e=0.3)
    result = detector.analyse()
    apopsides = result.by_kind("apogee")
    assert apopsides, "expected at least one apogee"
    for event in apopsides:
        before = detector.radius(event.epoch - TimeDelta(30.0, format="sec"))
        after = detector.radius(event.epoch + TimeDelta(30.0, format="sec"))
        radius = event.radius_km()
        assert radius >= before - 1e-6
        assert radius >= after - 1e-6


def test_perigee_and_apogee_radii_match_the_conic():
    """Perigee and apogee radii equal a(1-e) and a(1+e)."""
    a, e = 12000.0, 0.35
    detector = _detector(_state(a=a, e=e), hours=5.0)
    result = detector.analyse()
    for event in result.by_kind("perigee"):
        assert event.radius_km() == pytest.approx(a * (1.0 - e), rel=1e-6)
    for event in result.by_kind("apogee"):
        assert event.radius_km() == pytest.approx(a * (1.0 + e), rel=1e-6)


def test_perigee_apogee_alternate_each_half_period():
    a = 12000.0
    period = period_seconds(a)
    detector = _radial_detector(a=a, e=0.3)
    result = detector.analyse()
    radial = result.by_kind("perigee") + result.by_kind("apogee")
    radial = sorted(radial, key=lambda event: event.epoch.jd)
    assert len(radial) >= 2
    for earlier, later in zip(radial, radial[1:], strict=False):
        assert earlier.kind != later.kind
        spacing = (later.epoch - earlier.epoch).sec
        assert spacing == pytest.approx(period / 2.0, rel=0.02)


# ---------------------------------------------------------------------------
# Circular and hyperbolic behaviour
# ---------------------------------------------------------------------------


def test_circular_orbit_manufactures_no_radial_events():
    """A circular orbit has no turning points; none are invented."""
    result = _detector(_state(a=7000.0, e=0.0), hours=4.0).analyse()
    assert result.by_kind("perigee") == ()
    assert result.by_kind("apogee") == ()


def test_hyperbolic_orbit_reports_perigee_but_no_apogee():
    """A hyperbolic trajectory has a single periapsis and no apogee.

    The reference state is at periapsis, so the analysis window must straddle
    the start to include it. The span is kept short: a long hyperbolic span
    drives the universal anomaly beyond the propagator's double-precision
    range, which is a limit of the formulation rather than of the detector.
    """
    escape_speed = math.sqrt(2.0 * MU / 7000.0)
    state = FramedState(
        StateVector(7000.0, 0.0, 0.0, 0.0, escape_speed * 1.3, 0.0),
        frame="ITRS",
        epoch=START,
        model="two-body",
    )
    # Start well before periapsis so the turning point is interior to the
    # window and can be refined rather than being the boundary epoch.
    result = OrbitalEventDetector(
        initial_state=state,
        start=START - TimeDelta(1200.0, format="sec"),
        end=START + TimeDelta(1200.0, format="sec"),
        sample_seconds=60.0,
    ).analyse()
    assert result.by_kind("perigee"), "expected one perigee on the hyperbolic arc"
    assert result.by_kind("apogee") == (), "a hyperbolic trajectory has no apogee"
    assert len(result.by_kind("perigee")) == 1


def test_near_circular_orbit_is_not_manufactured():
    """A very small but non-zero eccentricity still yields real turning points.

    The detector must not fabricate events when the radius is nearly constant,
    and must not silently suppress real ones either: with e = 1e-4 the perigee
    and apogee radii differ by about 2.4 km, which is well above the detection
    threshold, so events are expected.
    """
    result = _detector(_state(a=7000.0, e=1e-4), hours=4.0).analyse()
    radial = result.by_kind("perigee") + result.by_kind("apogee")
    assert radial, "real turning points should be detected for e = 1e-4"


# ---------------------------------------------------------------------------
# Numerical refinement
# ---------------------------------------------------------------------------


def test_event_tolerance_is_honoured():
    """A tighter tolerance yields a more precise event epoch."""
    results = {}
    for tolerance in (2.0, 1e-3, 1e-6):
        detector = _radial_detector(a=12000.0, e=0.3, tolerance=tolerance)
        result = detector.analyse()
        periapsides = result.by_kind("perigee")
        if periapsides:
            results[tolerance] = periapsides[0].epoch.jd
    assert len(results) >= 2
    reference = results[min(results)]
    for tolerance, jd in results.items():
        assert abs(jd - reference) < 10.0 * tolerance / 86400.0 + 1e-9


def test_root_finding_reports_non_convergence():
    with pytest.raises(OrbitalEventError, match="converge"):
        _detector(
            _state(a=12000.0, e=0.3),
            hours=3.0,
            sample=600.0,
            tolerance=1e-30,
        ).analyse()


def test_events_are_time_ordered():
    result = _detector(_state(a=10000.0, e=0.3), hours=6.0).analyse()
    epochs = [event.epoch.jd for event in result.events]
    assert epochs == sorted(epochs)


def test_events_carry_position_and_velocity():
    result = _detector(_state(a=10000.0, e=0.3, i=math.radians(30.0)), hours=4.0).analyse()
    assert result.events
    for event in result.events:
        assert len(event.position) == 3
        assert len(event.velocity) == 3
        assert all(math.isfinite(v) for v in event.position)
        assert all(math.isfinite(v) for v in event.velocity)


# ---------------------------------------------------------------------------
# Input validation and provenance
# ---------------------------------------------------------------------------


def test_detector_requires_exactly_one_input():
    with pytest.raises(OrbitalEventError, match="exactly one"):
        OrbitalEventDetector(start=START, end=START, sample_seconds=60.0)
    with pytest.raises(OrbitalEventError, match="exactly one"):
        OrbitalEventDetector(
            initial_state=_state(),
            tle=_tle(),
            start=START,
            end=START,
            sample_seconds=60.0,
        )


def test_detector_rejects_unknown_event_kinds():
    detector = _detector(_state(a=10000.0, e=0.3))
    with pytest.raises(OrbitalEventError, match="Unknown event kinds"):
        detector.analyse(kinds=("crossing",))


def test_detector_rejects_invalid_parameters():
    state = _state()
    with pytest.raises(OrbitalEventError, match="not precede"):
        OrbitalEventDetector(
            initial_state=state,
            start=START + TimeDelta(600.0, format="sec"),
            end=START,
            sample_seconds=60.0,
        )
    with pytest.raises(OrbitalEventError, match="positive"):
        OrbitalEventDetector(
            initial_state=state,
            start=START,
            end=START + TimeDelta(600.0, format="sec"),
            sample_seconds=0.0,
        )
    with pytest.raises(OrbitalEventError, match="positive"):
        OrbitalEventDetector(
            initial_state=state,
            start=START,
            end=START + TimeDelta(600.0, format="sec"),
            sample_seconds=60.0,
            event_tolerance_seconds=-1.0,
        )


def test_result_to_dict_is_json_compatible():
    import json

    result = _detector(_state(a=10000.0, e=0.3), hours=4.0).analyse()
    payload = result.to_dict()
    text = json.dumps(payload)
    assert "events" in text
    assert "provenance" in text
    for event in payload["events"]:
        assert event["kind"] in EVENT_KINDS


def test_analysis_is_deterministic():
    def run():
        return _detector(_state(a=10000.0, e=0.3, i=math.radians(30.0)), hours=4.0).analyse()

    first, second = run(), run()
    assert len(first.events) == len(second.events)
    for a, b in zip(first.events, second.events, strict=True):
        assert a.kind == b.kind
        assert a.epoch == b.epoch


def test_provenance_records_the_event_functions():
    result = _detector(_state(a=10000.0, e=0.3), hours=4.0).analyse()
    assumptions = " ".join(result.provenance.assumptions)
    assert "z = 0" in assumptions
    assert "r·v = 0" in assumptions
    assert "Circular orbits produce no perigee or apogee" in assumptions


def _tle():
    from orbitops.core.propagation import parse_tle

    line1 = "1 25544U 98067A   26001.50000000  .00000000  00000-0  00000-0 0  9994"
    line2 = "2 25544  51.6400 000.0000 0001000   0.0000   0.0000 15.50000000    00"
    return parse_tle(line1, line2, "ISS")


def test_sgp4_driven_events_are_produced():
    """A real element set produces node crossings in TEME."""
    result = _detector(tle=_tle(), hours=3.0).analyse()
    assert result.by_kind("ascending_node")
    assert result.by_kind("descending_node")
    assert result.provenance.propagation_model == "sgp4"
    assert result.provenance.reference_frame == "TEME"


# ---------------------------------------------------------------------------
# Reference-frame semantics of the node equator
# ---------------------------------------------------------------------------


# A node's z is zero only to the bisection tolerance times the along-track
# speed: the solver refines the *epoch*, not the residual, so |z| <=
# event_tolerance * |vz| remains. 10 ms at 10 km/s is 0.1 km, an easy bound.
NODE_Z_TOLERANCE_KM = 0.1


def test_node_position_has_zero_z_in_the_analysis_frame():
    """The node is defined on the analysis frame's equator, so z vanishes there."""
    result = _detector(_state(a=10000.0, e=0.3, i=0.6), hours=4.0).analyse()
    assert result.by_kind("ascending_node")
    for event in result.by_kind("ascending_node"):
        assert abs(event.position[2]) < NODE_Z_TOLERANCE_KM, (
            f"node at {event.epoch.isot} has z={event.position[2]} km"
        )
    assert result.provenance.reference_frame == "ITRS"


def test_node_frame_is_recorded_in_provenance_assumptions():
    """The provenance must state which equator was used, not just 'the analysis frame'."""
    result = _detector(_state(a=10000.0, e=0.3), hours=4.0).analyse()
    assumptions = " ".join(result.provenance.assumptions)
    assert "analysis-frame equator" in assumptions
    assert result.provenance.reference_frame in assumptions
    assert "right ascension is omitted" in assumptions


def test_a_teme_node_is_not_an_itrs_node():
    """Re-projecting a TEME node into ITRS must leave a nonzero z.

    This is the regression test for the frame semantics: a node found on the
    TEME equator is not a node on the ITRS equator, because the two equators are
    separated by polar motion. The detector must not claim otherwise.
    """
    from orbitops.core.frames import teme_to_itrs

    result = _detector(tle=_tle(), hours=3.0).analyse()
    nodes = result.by_kind("ascending_node")
    assert nodes
    assert result.provenance.reference_frame == "TEME"

    checked = 0
    for event in nodes:
        teme = FramedState(
            StateVector(*event.position, *event.velocity),
            frame="TEME",
            epoch=event.epoch,
            model="sgp4",
        )
        itrs = teme_to_itrs(teme)
        # The TEME node has z = 0 on the analysis frame, to the event tolerance.
        assert abs(event.position[2]) < NODE_Z_TOLERANCE_KM
        # Re-projecting into ITRS moves it off that equator by metres, not by
        # float noise: if the equators agreed, the difference would be ~1e-12 km.
        shift = abs(itrs.state.position[2] - event.position[2])
        assert shift > 1e-6, (
            f"TEME node at {event.epoch.isot} coincides with an ITRS node (shift {shift} km)"
        )
        checked += 1
    assert checked > 0


def test_node_event_documents_the_ascending_sense_by_vz_sign():
    """A node's vz sign must match its kind, in the analysis frame."""
    result = _detector(_state(a=10000.0, e=0.3, i=0.8), hours=4.0).analyse()
    for kind, expected_sign in (("ascending_node", 1.0), ("descending_node", -1.0)):
        events = result.by_kind(kind)
        assert events, f"no {kind} detected"
        for event in events:
            assert event.velocity[2] * expected_sign > 0.0, (
                f"{kind} at {event.epoch.isot} has vz={event.velocity[2]}"
            )
