"""Time-system tests (UTC, TAI, TT, UT1, leap seconds, split Julian Date).

All tests use the bundled IERS table. No network access is required, and the
module-under-test disables astropy's automatic IERS table download so results
are reproducible offline.
"""

from __future__ import annotations

import math

import pytest
from astropy.time import Time, TimeDelta

from orbitops.core.time import (
    IERS_DATA_AVAILABLE,
    TimeBundle,
    parse_utc,
    seconds_between,
    seconds_to_timedelta,
    split_julian_date,
    tai_to_utc,
    time_bundle,
    tt_to_utc,
    utc_to_tai,
    utc_to_tt,
    utc_to_ut1,
)
from orbitops.core.time.time_systems import iers_status

# ---------------------------------------------------------------------------
# IERS availability and error handling
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _scale_offset(utc: Time, scale: str) -> float:
    """Offset in seconds of ``scale`` relative to UTC at this instant.

    Two Time objects representing the same instant subtract to zero regardless
    of scale, so the offset is measured by re-reading the UTC clock reading in
    the target scale and differencing against the converted instant.
    """
    converted = getattr(utc, scale)
    utc_reading = Time(utc.isot, scale=scale)
    return (converted - utc_reading).sec


# ---------------------------------------------------------------------------
# IERS availability and error handling
# ---------------------------------------------------------------------------


def test_iers_data_available_offline():
    """The bundled IERS table is present without network access."""
    assert IERS_DATA_AVAILABLE is True
    assert "available" in iers_status().lower()


def test_ut1_without_iers_data_raises_rather_than_substituting_utc(monkeypatch):
    """With IERS data disabled, UT1 must raise, never silently return UTC.

    This is the critical safety property: the implementation must report the
    failure rather than substitute UTC for UT1 and present a plausible-looking
    but wrong result.
    """
    from orbitops.core.time import time_systems

    monkeypatch.setattr(time_systems, "IERS_DATA_AVAILABLE", False)
    with pytest.raises(RuntimeError, match="IERS"):
        utc_to_ut1(parse_utc("2026-01-01T00:00:00"))


@pytest.mark.filterwarnings("ignore::erfa.core.ErfaWarning")
def test_ut1_beyond_table_range_is_extrapolated_not_raised():
    """UT1 far beyond the IERS table range is extrapolated, not rejected.

    Known limitation: astropy extrapolates Earth-orientation parameters beyond
    the published prediction range instead of raising. The result therefore
    carries no accuracy guarantee at such epochs. This test documents the
    observed behaviour so a future change is visible.
    """
    far_future = Time(5_000_000.0, format="jd", scale="utc")
    result = utc_to_ut1(far_future)
    assert isinstance(result, Time)
    assert result.scale == "ut1"
    assert math.isfinite(result.utc.jd)


def test_ut1_within_table_range_is_finite_and_close_to_utc():
    """A normal in-range epoch gives a finite UT1 within 1 s of UTC."""
    utc = parse_utc("2026-01-01T00:00:00")
    ut1 = utc_to_ut1(utc)
    assert math.isfinite(ut1.utc.jd)
    assert abs(seconds_between(utc, ut1)) < 1.0


def test_iers_status_reports_unavailability_when_disabled(monkeypatch):
    """The status string changes with data availability."""
    from orbitops.core.time import time_systems

    monkeypatch.setattr(time_systems, "IERS_DATA_AVAILABLE", False)
    assert "NOT available" in iers_status()


# ---------------------------------------------------------------------------
# Time-scale conversions
# ---------------------------------------------------------------------------


def test_utc_to_tai_offset_is_positive_leap_seconds():
    """TAI runs ahead of UTC by the accumulated leap seconds (37 s since 2017)."""
    utc = parse_utc("2026-01-01T00:00:00")
    tai = utc_to_tai(utc)
    offset = _scale_offset(utc, "tai")
    assert math.isclose(offset, 37.0, rel_tol=1e-12), f"TAI-UTC offset {offset} s"
    assert tai.scale == "tai"


def test_scales_represent_the_same_instant():
    """UTC, TAI and TT of one instant subtract to zero, not to the offset."""
    utc = parse_utc("2026-01-01T00:00:00")
    tai = utc_to_tai(utc)
    tt = utc_to_tt(utc)
    assert seconds_between(utc, tai) == pytest.approx(0.0, abs=1e-9)
    assert seconds_between(utc, tt) == pytest.approx(0.0, abs=1e-9)


def test_tai_to_utc_is_the_inverse():
    utc = parse_utc("2026-01-01T00:00:00")
    tai = utc_to_tai(utc)
    back = tai_to_utc(tai)
    assert math.isclose(back.utc.jd, utc.jd, rel_tol=1e-12, abs_tol=1e-9)
    assert back.scale == "utc"


def test_utc_to_tt_offset_is_tt_equals_tai_plus_32_184():
    """TT = TAI + 32.184 s, so TT - UTC = (leap seconds) + 32.184 s."""
    utc = parse_utc("2026-01-01T00:00:00")
    offset = _scale_offset(utc, "tt")
    assert math.isclose(offset, 37.0 + 32.184, rel_tol=1e-12), f"TT-UTC offset {offset} s"


def test_tt_to_utc_is_the_inverse():
    utc = parse_utc("2026-01-01T00:00:00")
    tt = utc_to_tt(utc)
    back = tt_to_utc(tt)
    assert math.isclose(back.utc.jd, utc.jd, rel_tol=1e-12, abs_tol=1e-9)


def test_all_scales_agree_on_the_same_instant():
    """UTC, TAI, TT and UT1 represent one instant in different scalings."""
    utc = parse_utc("2026-01-01T00:00:00")
    ut1 = utc_to_ut1(utc)
    # UT1 differs from UTC by well under a second (Earth-rotation irregularity).
    assert abs(_scale_offset(utc, "ut1")) < 1.0
    assert _scale_offset(utc, "tai") == pytest.approx(37.0, abs=1e-9)
    assert _scale_offset(utc, "tt") == pytest.approx(69.184, abs=1e-9)
    # Same instant in every scale.
    assert seconds_between(utc, ut1) == pytest.approx(0.0, abs=1e-9)


def test_time_bundle_exposes_all_scales():
    utc = parse_utc("2026-01-01T00:00:00")
    bundle = time_bundle(utc)
    assert isinstance(bundle, TimeBundle)
    assert bundle.utc.scale == "utc"
    assert bundle.tai.scale == "tai"
    assert bundle.tt.scale == "tt"
    assert bundle.ut1 is not None and bundle.ut1.scale == "ut1"


# ---------------------------------------------------------------------------
# Leap-second boundaries
# ---------------------------------------------------------------------------


def test_leap_second_boundary_2016():
    """The 2016-12-31 leap second changes the TAI-UTC offset from 36 to 37 s."""
    before = parse_utc("2016-12-31T23:59:59")
    after = parse_utc("2017-01-01T00:00:00")
    assert math.isclose(_scale_offset(before, "tai"), 36.0, rel_tol=1e-12)
    assert math.isclose(_scale_offset(after, "tai"), 37.0, rel_tol=1e-12)


def test_leap_second_boundary_2015():
    """The 2015-07-01 leap second changes the TAI-UTC offset from 35 to 36 s."""
    before = parse_utc("2015-06-30T23:59:59")
    after = parse_utc("2015-07-01T00:00:00")
    assert math.isclose(_scale_offset(before, "tai"), 35.0, rel_tol=1e-12)
    assert math.isclose(_scale_offset(after, "tai"), 36.0, rel_tol=1e-12)


def test_leap_second_history_offsets():
    """TAI-UTC accumulates the documented leap-second history."""
    expected = {
        "1980-01-01T00:00:00": 19.0,
        "1990-01-01T00:00:00": 25.0,
        "2000-01-01T00:00:00": 32.0,
        "2010-01-01T00:00:00": 34.0,
        "2015-01-01T00:00:00": 35.0,
        "2016-01-01T00:00:00": 36.0,
        "2017-01-01T00:00:00": 37.0,
        "2026-01-01T00:00:00": 37.0,
    }
    for iso, offset in expected.items():
        assert math.isclose(_scale_offset(parse_utc(iso), "tai"), offset, abs_tol=1e-9), (
            f"TAI-UTC at {iso} is not {offset} s"
        )


def test_leap_second_span_is_exactly_one_second():
    """The UTC clock span across a leap second is handled without drift."""
    before = parse_utc("2017-01-01T00:00:00") - TimeDelta(1.0, format="sec")
    after = parse_utc("2017-01-01T00:00:00")
    span = seconds_between(before, after)
    assert math.isclose(span, 1.0, rel_tol=1e-10)


# ---------------------------------------------------------------------------
# Time arithmetic
# ---------------------------------------------------------------------------


def test_time_arithmetic_reversible():
    """Adding and subtracting an interval recovers the original epoch."""
    start = parse_utc("2026-03-15T08:30:00")
    delta = seconds_to_timedelta(12345.678)
    end = start + delta
    recovered = end - delta
    assert seconds_between(start, recovered) == pytest.approx(0.0, abs=1e-9)


def test_seconds_between_sign_convention():
    """seconds_between is later - earlier and can be negative."""
    earlier = parse_utc("2026-01-01T00:00:00")
    later = parse_utc("2026-01-01T01:00:00")
    assert seconds_between(earlier, later) == pytest.approx(3600.0, abs=1e-9)
    assert seconds_between(later, earlier) == pytest.approx(-3600.0, abs=1e-9)


def test_seconds_across_a_day_boundary():
    earlier = parse_utc("2026-06-30T23:00:00")
    later = parse_utc("2026-07-01T01:00:00")
    assert seconds_between(earlier, later) == pytest.approx(7200.0, abs=1e-9)


def test_seconds_between_across_scales():
    """Time differences are computed between epochs, not raw scalings."""
    utc = parse_utc("2026-01-01T00:00:00")
    tt = utc_to_tt(utc)
    # The two epochs are the same instant, so their difference is zero even
    # though the TT clock reading is 69.184 s ahead of UTC.
    assert seconds_between(utc, tt) == pytest.approx(0.0, abs=1e-9)
    assert _scale_offset(utc, "tt") == pytest.approx(69.184, abs=1e-9)


# ---------------------------------------------------------------------------
# Split Julian Date precision
# ---------------------------------------------------------------------------


def test_split_jd_reconstructs_full_epoch():
    """jd1 + jd2 reconstructs the full Julian Date of the epoch."""
    utc = parse_utc("2026-01-01T12:00:00")
    jd1, jd2 = split_julian_date(utc)
    assert jd1 + jd2 == pytest.approx(utc.jd, rel=1e-15, abs=1e-9)


def test_split_jd_preserves_sub_second_epoch_precision():
    """The split pair retains precision that a single float would lose.

    Near JD 2.46e6 a double represents time to only about 1e-4 s, so a
    sub-second offset must remain resolvable in the pair for SGP4 to be
    trustworthy.
    """
    utc = parse_utc("2026-01-01T12:00:00")
    jd1, jd2 = split_julian_date(utc)
    # A one-millisecond offset must remain resolvable in the pair.
    shifted = utc + seconds_to_timedelta(1e-3)
    jd1_s, jd2_s = split_julian_date(shifted)
    difference = (jd1_s - jd1) + (jd2_s - jd2)
    assert difference == pytest.approx(1e-3 / 86400.0, rel=1e-9)


def test_split_jd_matches_astropy_internal_pair():
    """The split pair equals astropy's own high-precision jd1/jd2 values."""
    utc = parse_utc("2026-01-01T12:00:00")
    jd1, jd2 = split_julian_date(utc)
    assert jd1 == float(utc.jd1)
    assert jd2 == float(utc.jd2)


def test_parse_utc_round_trip():
    parsed = parse_utc("2026-01-01T12:00:00")
    assert parsed.scale == "utc"
    assert parsed.isot == "2026-01-01T12:00:00.000"
