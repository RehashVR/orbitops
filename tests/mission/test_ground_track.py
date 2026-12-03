"""Ground-track generation tests.

Independent references are constructed from the orbit geometry rather than from
the implementation under test.
"""

from __future__ import annotations

import math

import pytest
from astropy.time import Time, TimeDelta

from orbitops.core.constants import EARTH_MU_KM3_S2
from orbitops.core.frames import FrameStateError
from orbitops.core.propagation import parse_tle
from orbitops.core.state import FramedState
from orbitops.core.state_vectors import StateVector
from orbitops.core.transformations import coe_to_state_vector
from orbitops.mission import (
    MissionProvenance,
    geocentric_latitude_deg,
    ground_track,
    itrs_to_geodetic,
    normalise_longitude,
    prepare_state_analysis,
    prepare_tle_analysis,
)

MU = EARTH_MU_KM3_S2
START = Time("2026-01-01T00:00:00", scale="utc")


def provenance(**overrides):
    defaults = {
        "analysis_id": "ground_track",
        "propagation_model": "two-body",
        "input_reference": "test state",
        "initial_epoch": START,
        "analysis_start": START,
        "analysis_end": START,
        "time_scale": "utc",
        "reference_frame": "ITRS",
    }
    defaults.update(overrides)
    return MissionProvenance(**defaults)


def framed(position, velocity, frame="TEME", epoch=START):
    return FramedState(
        StateVector(*position, *velocity), frame=frame, epoch=epoch, model="two-body"
    )


def period_seconds(a_km):
    return 2.0 * math.pi * math.sqrt(a_km**3 / MU)


# ---------------------------------------------------------------------------
# Geodetic conversion
# ---------------------------------------------------------------------------


def test_geodetic_conversion_of_known_equatorial_point():
    """A point on the +x axis at the equatorial radius is at lat 0, lon 0."""
    latitude, longitude, altitude = itrs_to_geodetic((6378.137, 0.0, 0.0))
    assert latitude == pytest.approx(0.0, abs=1e-9)
    assert longitude == pytest.approx(0.0, abs=1e-9)
    assert altitude == pytest.approx(0.0, abs=1e-6)


def test_geodetic_conversion_at_north_pole():
    latitude, _longitude, altitude = itrs_to_geodetic((0.0, 0.0, 6356.7523142))
    assert latitude > 80.0
    assert altitude < 1000.0


@pytest.mark.parametrize(
    "position,expected_lat,expected_lon",
    [
        ((0.0, 6378.137, 0.0), 0.0, 90.0),
        # Exactly -180 deg normalises to -180.0: the interval is half-open.
        ((-6378.137, 0.0, 0.0), 0.0, -180.0),
        ((0.0, -6378.137, 0.0), 0.0, -90.0),
    ],
)
def test_geodetic_longitude_quadrants(position, expected_lat, expected_lon):
    latitude, longitude, _altitude = itrs_to_geodetic(position)
    assert latitude == pytest.approx(expected_lat, abs=1e-6)
    assert normalise_longitude(longitude) == pytest.approx(expected_lon, abs=1e-6)
    assert -180.0 <= normalise_longitude(longitude) < 180.0


def test_longitude_normalisation_wraps_at_the_date_line():
    """Longitude is confined to [-180, 180) and wraps, not saturates."""
    for longitude in (179.9, 180.0, 180.1, -179.9, -180.1, 360.0):
        result = normalise_longitude(longitude)
        assert -180.0 <= result < 180.0
    # Just past +180 becomes just past -180.
    assert normalise_longitude(180.5) == pytest.approx(-179.5, abs=1e-12)
    assert normalise_longitude(-180.5) == pytest.approx(179.5, abs=1e-12)


# ---------------------------------------------------------------------------
# Circular equatorial orbit
# ---------------------------------------------------------------------------


def test_equatorial_circular_ground_track_stays_on_the_equator():
    """An orbit with zero inclination has a ground track at zero latitude.

    The tolerance is ~1e-3 deg rather than machine zero because TEME's equator
    and ITRS's equator differ by Earth-orientation quantities (polar motion and
    the precession-nutation residuals, order 0.1-0.5 arcsec). An orbit that is
    exactly equatorial in TEME therefore shows a sub-arcsecond latitude in ITRS.
    This is a real physical effect, not a numerical defect.
    """
    a = 7000.0
    state = framed((a, 0.0, 0.0), (0.0, math.sqrt(MU / a), 0.0))
    duration = period_seconds(a)
    analysis = prepare_state_analysis(state, START, START + TimeDelta(duration, format="sec"), 60.0)
    track = ground_track(
        analysis.states, analysis.epochs, provenance(sampling_interval_seconds=60.0)
    )
    latitudes = [abs(p.latitude_deg) for p in track.points]
    assert max(latitudes) < 1e-3, f"max |latitude| {max(latitudes):.3e} deg"
    # Altitude is essentially constant for a circular orbit.
    altitudes = [p.altitude_km for p in track.points]
    assert max(altitudes) - min(altitudes) < 1e-3


def test_equatorial_ground_track_longitude_advances_eastward():
    a = 7000.0
    state = framed((a, 0.0, 0.0), (0.0, math.sqrt(MU / a), 0.0))
    duration = period_seconds(a) / 4.0
    analysis = prepare_state_analysis(state, START, START + TimeDelta(duration, format="sec"), 30.0)
    track = ground_track(analysis.states, analysis.epochs, provenance())
    # Longitude increases monotonically and stays inside the interval.
    longitudes = [p.longitude_deg for p in track.points]
    for earlier, later in zip(longitudes, longitudes[1:], strict=False):
        assert later > earlier
    assert all(-180.0 <= value < 180.0 for value in longitudes)


# ---------------------------------------------------------------------------
# Inclined orbits
# ---------------------------------------------------------------------------


def test_inclined_orbit_latitude_is_bounded_by_inclination():
    """Ground-track latitude is bounded by the inclination, in the right sense.

    The bound on *geodetic* latitude is looser than the inclination by up to
    about 0.2 deg, because the ellipsoid normal is tilted from the geocentric
    radial direction by the geodetic-versus-geocentric angle (which is largest
    near 45 deg latitude). The sharp bound - geocentric latitude not exceeding
    the inclination - therefore has to be checked against geocentric
    coordinates, while the geodetic bound is checked with the documented slack.
    """
    a = 7000.0
    i = math.radians(45.0)
    state = coe_to_state_vector(a, 0.0, i, 0.0, 0.0, 0.0)
    duration = period_seconds(a)
    analysis = prepare_state_analysis(
        FramedState(
            StateVector(*state.position, *state.velocity),
            frame="TEME",
            epoch=START,
            model="two-body",
        ),
        START,
        START + TimeDelta(duration, format="sec"),
        30.0,
    )
    track = ground_track(analysis.states, analysis.epochs, provenance())
    geodetic = [p.latitude_deg for p in track.points]
    geocentric = [
        geocentric_latitude_deg((p.x_itrs_km, p.y_itrs_km, p.z_itrs_km)) for p in track.points
    ]

    # Geodetic bound: inclination plus the documented geodetic slack.
    assert max(geodetic) <= math.degrees(i) + 0.25
    assert min(geodetic) >= -math.degrees(i) - 0.25
    # Both hemispheres are reached.
    assert max(geodetic) > 30.0 and min(geodetic) < -30.0

    # Sharp bound: geocentric latitude never exceeds the inclination.
    max_geocentric = max(abs(v) for v in geocentric)
    assert max_geocentric <= math.degrees(i) + 1e-3, (
        f"geocentric latitude {max_geocentric:.4f} deg exceeds inclination "
        f"{math.degrees(i):.4f} deg"
    )


def test_polar_orbit_reaches_high_latitudes():
    a = 7000.0
    i = math.radians(90.0)
    state = coe_to_state_vector(a, 0.0, i, 0.0, 0.0, 0.0)
    analysis = prepare_state_analysis(
        FramedState(
            StateVector(*state.position, *state.velocity),
            frame="TEME",
            epoch=START,
            model="two-body",
        ),
        START,
        START + TimeDelta(period_seconds(a), format="sec"),
        30.0,
    )
    track = ground_track(analysis.states, analysis.epochs, provenance())
    assert max(p.latitude_deg for p in track.points) > 60.0


# ---------------------------------------------------------------------------
# International date line and multiple revolutions
# ---------------------------------------------------------------------------


def test_date_line_crossing_is_a_sign_change():
    """Crossing the antimeridian changes the sign of longitude, not its value."""
    a = 7000.0
    state = framed((a, 0.0, 0.0), (0.0, math.sqrt(MU / a), 0.0))
    # Propagate long enough to cross the antimeridian several times.
    analysis = prepare_state_analysis(
        state, START, START + TimeDelta(3 * period_seconds(a), format="sec"), 20.0
    )
    track = ground_track(analysis.states, analysis.epochs, provenance())
    sign_changes = 0
    longitudes = [p.longitude_deg for p in track.points]
    for earlier, later in zip(longitudes, longitudes[1:], strict=False):
        if earlier * later < 0.0:
            sign_changes += 1
    assert sign_changes >= 1, "expected at least one date-line crossing"
    # No longitude ever leaves the half-open interval.
    assert all(-180.0 <= value < 180.0 for value in longitudes)


def test_multiple_revolutions_produce_many_samples():
    a = 7000.0
    state = framed((a, 0.0, 0.0), (0.0, math.sqrt(MU / a), 0.0))
    analysis = prepare_state_analysis(
        state, START, START + TimeDelta(5 * period_seconds(a), format="sec"), 120.0
    )
    track = ground_track(analysis.states, analysis.epochs, provenance())
    assert len(track.points) > 100
    # Every sample carries its own epoch and ITRS position.
    for point in track.points:
        assert point.epoch.scale == "utc"
        radius = math.sqrt(point.x_itrs_km**2 + point.y_itrs_km**2 + point.z_itrs_km**2)
        assert radius > 6000.0


def test_track_length_matches_sample_count():
    a = 8000.0
    state = framed((a, 0.0, 0.0), (0.0, math.sqrt(MU / a), 0.0))
    analysis = prepare_state_analysis(state, START, START + TimeDelta(1800.0, format="sec"), 60.0)
    track = ground_track(analysis.states, analysis.epochs, provenance())
    assert len(track.points) == len(analysis.epochs)
    assert len(track.to_list()) == len(track.points)


# ---------------------------------------------------------------------------
# Geodetic versus geocentric latitude
# ---------------------------------------------------------------------------


def test_ground_track_reports_geodetic_not_geocentric_latitude():
    """The track's latitude must be the geodetic value.

    The difference is up to about 0.2 deg, so the two are clearly separable and
    this guards against a conflation.
    """
    a = 7000.0
    i = math.radians(45.0)
    state = coe_to_state_vector(a, 0.1, i, 0.3, 0.2, 0.0)
    analysis = prepare_state_analysis(
        FramedState(
            StateVector(*state.position, *state.velocity),
            frame="TEME",
            epoch=START,
            model="two-body",
        ),
        START,
        START + TimeDelta(3600.0, format="sec"),
        30.0,
    )
    track = ground_track(analysis.states, analysis.epochs, provenance())
    worst_difference = 0.0
    for point in track.points:
        position = (point.x_itrs_km, point.y_itrs_km, point.z_itrs_km)
        geocentric = geocentric_latitude_deg(position)
        worst_difference = max(worst_difference, abs(point.latitude_deg - geocentric))
    assert worst_difference > 0.05, (
        "geodetic and geocentric latitude are indistinguishable in this sample"
    )


# ---------------------------------------------------------------------------
# Frame discipline
# ---------------------------------------------------------------------------


def test_ground_track_rejects_non_itrs_states():
    state = framed((7000.0, 0.0, 0.0), (0.0, 7.5, 0.0), frame="TEME")
    with pytest.raises(FrameStateError, match="ITRS"):
        ground_track((state,), (START,), provenance())


def test_prepare_state_analysis_rejects_abstract_states():
    abstract = FramedState(
        StateVector(7000.0, 0.0, 0.0, 0.0, 7.5, 0.0),
        frame="abstract",
        epoch=START,
        model="two-body",
    )
    with pytest.raises(ValueError, match="abstract|frame"):
        prepare_state_analysis(abstract, START, START + TimeDelta(600.0, format="sec"), 60.0)


def test_prepare_state_analysis_accepts_itrs_state_directly():
    a = 7000.0
    itrs_state = framed((a, 0.0, 0.0), (0.0, math.sqrt(MU / a), 0.0), frame="ITRS")
    analysis = prepare_state_analysis(
        itrs_state, START, START + TimeDelta(600.0, format="sec"), 60.0
    )
    assert analysis.model == "two-body"
    assert len(analysis.states) > 1


# ---------------------------------------------------------------------------
# SGP4-driven ground track
# ---------------------------------------------------------------------------


def test_sgp4_ground_track_is_produced():
    """A TLE drives a ground track with SGP4 metadata in the provenance."""
    line1 = "1 25544U 98067A   26001.50000000  .00000000  00000-0  00000-0 0  9994"
    line2 = "2 25544  51.6400 000.0000 0001000   0.0000   0.0000 15.50000000    00"
    tle = parse_tle(line1, line2, "ISS")
    analysis = prepare_tle_analysis(tle, START, START + TimeDelta(5400.0, format="sec"), 60.0)
    assert analysis.model == "sgp4"
    assert analysis.tle_offset_seconds is not None
    track = ground_track(
        analysis.states,
        analysis.epochs,
        provenance(
            propagation_model="sgp4",
            sampling_interval_seconds=60.0,
            tle_epoch=analysis.tle_epoch,
            tle_offset_seconds=analysis.tle_offset_seconds,
        ),
    )
    assert len(track.points) >= 90
    assert all(-90.0 <= p.latitude_deg <= 90.0 for p in track.points)


def test_analysis_input_rejects_zero_sampling_interval():
    a = 7000.0
    state = framed((a, 0.0, 0.0), (0.0, math.sqrt(MU / a), 0.0))
    with pytest.raises(ValueError, match="positive"):
        prepare_state_analysis(state, START, START + TimeDelta(600.0, format="sec"), 0.0)
    with pytest.raises(ValueError, match="positive"):
        prepare_state_analysis(state, START, START + TimeDelta(600.0, format="sec"), -30.0)


def test_analysis_input_rejects_inverted_interval():
    a = 7000.0
    state = framed((a, 0.0, 0.0), (0.0, math.sqrt(MU / a), 0.0))
    with pytest.raises(ValueError, match="precede"):
        prepare_state_analysis(
            state,
            START + TimeDelta(600.0, format="sec"),
            START,
            60.0,
        )


# ---------------------------------------------------------------------------
# Provenance
# ---------------------------------------------------------------------------


def test_provenance_rejects_unknown_time_scale():
    with pytest.raises(ValueError, match="time scale"):
        provenance(time_scale="mars_sol")


def test_provenance_rejects_unknown_earth_model():
    from orbitops.mission.models import EarthModel

    bad = EarthModel("MARS", 3396.2, 0.00589, "Mars")
    with pytest.raises(ValueError, match="Earth model"):
        provenance(earth_model=bad)


def test_provenance_records_tle_age():
    result = provenance(
        analysis_start=START + TimeDelta(86400.0 * 2.0, format="sec"),
        analysis_end=START + TimeDelta(86400.0 * 3.0, format="sec"),
        tle_offset_seconds=86400.0 * 0.5,
    )
    assert result.tle_age_days() == pytest.approx(0.5, abs=1e-9)


def test_provenance_to_dict_is_json_compatible():
    import json

    payload = provenance(
        assumptions=("a", "b"),
        warnings=("c",),
        sampling_interval_seconds=60.0,
    ).to_dict()
    text = json.dumps(payload)
    assert "analysis_id" in text
    assert payload["earth_model"] == "WGS84"
    assert payload["assumptions"] == ["a", "b"]
