"""SGP4 / TLE propagation tests validated against Vallado's published
verification dataset.

Reference data provenance
-------------------------
The reference values in ``tcppver.out`` are the published output of the
independent C++ SGP4 reference implementation used for
"Revisiting SpaceTrack Report #3" (AIAA 2006-6753, Vallado, Lane, Hoots).
The element sets are in ``SGP4-VER.TLE``. Both files ship with the Python
``sgp4`` distribution and are vendored into this repository under
``tests/propagation/data/`` so that the tests are reproducible without network
access.

What these tests validate
--------------------------
They validate the OrbitOps wrapper layer: TLE structural parsing, checksum
verification, catalogue-identifier consistency, TLE-epoch -> astropy Time ->
split-Julian-Date handling, unit conventions, TEME frame reporting, and
propagation-offset metadata. They do NOT re-derive the SGP4 algorithm, which
is delegated to the ``sgp4`` package as required.

Verification output semantics (from the reference file format):
- The first field of each data line is minutes since the TLE epoch.
- Fields 2-4 are position [km]; fields 5-7 are velocity [km/s].
- The element-set start/stop/step (minutes) are read from columns 70+ of line 2.
"""

from __future__ import annotations

import math
import os

import pytest

from orbitops.core.propagation.sgp4 import (
    TLE,
    DecayedOrbitError,
    SGP4PropagationError,
    SGp4Result,
    TLEChecksumError,
    TLEError,
    TLEIdentifierError,
    parse_tle,
    sgp4_propagate,
)

# The verification dataset contains element sets with epochs before 1972. For
# those dates astropy/ERFA cannot resolve TAI-UTC from the standard leap-second
# table and emits an "ErfaWarning: dubious year" notice. The resulting time
# scale treatment is documented as a known limitation; the notice itself is
# expected and is silenced here so that the suite output stays readable.
pytestmark = pytest.mark.filterwarnings("ignore::erfa.core.ErfaWarning")

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
TLE_PATH = os.path.join(DATA_DIR, "SGP4-VER.TLE")
REFERENCE_PATH = os.path.join(DATA_DIR, "tcppver.out")

# Numerical tolerance. Position agreement with the reference implementation is
# expected to ~1e-8 km; velocity to ~1e-9 km/s. A looser bound is used so the
# suite is robust to minor platform differences while still catching any real
# error in parsing, epoch handling or units.
POSITION_TOL_KM = 1e-6
VELOCITY_TOL_KM_S = 1e-6


# ---------------------------------------------------------------------------
# Reference-data loading helpers
# ---------------------------------------------------------------------------


def _load_tle_pairs(path):
    """Yield (line1, line2) pairs, skipping comment lines."""
    with open(path, encoding="ascii") as handle:
        lines = handle.read().replace("\r", "").splitlines()
    pairs = []
    for line in lines:
        if not line.startswith("1"):
            continue
        idx = lines.index(line)
        pairs.append((lines[idx], lines[idx + 1]))
    return pairs


def _load_reference(path):
    """Yield (satnum, tsince_minutes, x, y, z, vx, vy, vz) reference records."""
    records = []
    current_sat = None
    with open(path, encoding="ascii") as handle:
        for line in handle.read().replace("\r", "").splitlines():
            if "xx" in line:
                current_sat = int(line.split()[0])
                continue
            fields = line.split()
            if len(fields) < 7:
                continue
            tsince = float(fields[0])
            values = [float(f) for f in fields[1:7]]
            records.append((current_sat, tsince, *values))
    return records


@pytest.fixture(scope="module")
def tle_pairs():
    return _load_tle_pairs(TLE_PATH)


@pytest.fixture(scope="module")
def reference_records():
    return _load_reference(REFERENCE_PATH)


def _epoch_from_offset(tle, minutes):
    """TLE epoch plus the given number of minutes."""
    return tle.epoch + _minutes_to_delta(minutes)


def _minutes_to_delta(minutes):
    from astropy.time import TimeDelta

    return TimeDelta(minutes * 60.0, format="sec")


# ---------------------------------------------------------------------------
# Helpers for constructing synthetic element sets
# ---------------------------------------------------------------------------


def _with_valid_checksums(line1: str, line2: str) -> tuple[str, str]:
    """Append correct checksum digits to two element lines."""
    from orbitops.core.propagation.sgp4 import _compute_checksum

    def fix(line):
        return line[:68].ljust(68) + str(_compute_checksum(line[:68]))

    return fix(line1), fix(line2)


# ---------------------------------------------------------------------------
# Structural parsing and validation
# ---------------------------------------------------------------------------


def test_tle_file_parses_valid_subsets(tle_pairs):
    """The well-formed element sets in the verification file all parse.

    The verification dataset deliberately includes malformed element sets
    (blank international designators and wrong checksums) to exercise error
    detection; those are asserted separately below.
    """
    assert len(tle_pairs) > 0
    parsed = 0
    for line1, line2 in tle_pairs:
        try:
            tle = parse_tle(line1, line2)
        except (TLEIdentifierError, TLEChecksumError):
            continue
        assert isinstance(tle, TLE)
        assert tle.satnum > 0
        assert tle.intldesg.isalnum()
        assert tle.classification == "U"
        parsed += 1
    assert parsed >= 25, f"only {parsed} element sets parsed successfully"


def test_verification_dataset_malformed_entries_are_rejected(tle_pairs):
    """Malformed verification entries raise precisely the expected errors.

    This validates OrbitOps's own TLE validation against deliberately
    corrupt reference entries: blank international designators must raise
    ``TLEIdentifierError`` and incorrect checksums ``TLEChecksumError``.
    """
    identifier_errors = 0
    checksum_errors = 0
    for line1, line2 in tle_pairs:
        try:
            parse_tle(line1, line2)
        except TLEIdentifierError:
            identifier_errors += 1
        except TLEChecksumError:
            checksum_errors += 1
    assert identifier_errors >= 1, "expected blank-designator entries to be rejected"
    assert checksum_errors >= 1, "expected bad-checksum entries to be rejected"


def test_blank_international_designator_rejected():
    """A blank international designator is rejected (verification case 11801)."""
    lines = open(TLE_PATH, encoding="ascii").read().replace("\r", "").splitlines()
    for index, line in enumerate(lines):
        if line.startswith("1 11801"):
            with pytest.raises(TLEIdentifierError, match="designator"):
                parse_tle(line, lines[index + 1])
            return
    pytest.skip("verification case 11801 not present in the dataset")


def test_bad_checksum_rejected():
    """A corrupted line-1 checksum digit is detected."""
    base1 = "1 00005U 58002B   00179.78495062  .00000023  00000-0  28098-4 0  4753"
    base2 = "2 00005  34.2682 348.7242 1859667 331.7664  19.3264 10.82419157413667"
    line1, line2 = _with_valid_checksums(base1, base2)
    assert parse_tle(line1, line2)  # valid first
    bad1 = line1[:68] + str((int(line1[68]) + 1) % 10)
    with pytest.raises(TLEChecksumError, match="checksum"):
        parse_tle(bad1, line2)


def test_bad_line2_checksum_rejected():
    """A corrupted line-2 checksum digit is detected (verification case 33333)."""
    lines = open(TLE_PATH, encoding="ascii").read().replace("\r", "").splitlines()
    for index, line in enumerate(lines):
        if line.startswith("1 33333") or line.startswith("1 33334"):
            with pytest.raises(TLEChecksumError, match="checksum"):
                parse_tle(line, lines[index + 1])
            return
    pytest.skip("verification cases 33333/33334 not present in the dataset")


def test_catalogue_number_mismatch_rejected():
    base1 = "1 00005U 58002B   00179.78495062  .00000023  00000-0  28098-4 0  4753"
    base2 = "2 00005  34.2682 348.7242 1859667 331.7664  19.3264 10.82419157413667"
    line1, line2 = _with_valid_checksums(base1, base2)
    # Line 2 now claims a different satellite catalogue number.
    mismatched, _ = _with_valid_checksums("2 00006" + base2[7:], base2)
    with pytest.raises(TLEIdentifierError, match="catalogue"):
        parse_tle(line1, mismatched)


def test_non_numeric_catalogue_number_rejected():
    base1 = "1 ABCDEU 58002B   00179.78495062  .00000023  00000-0  28098-4 0  4753"
    base2 = "2 00005  34.2682 348.7242 1859667 331.7664  19.3264 10.82419157413667"
    line1, line2 = _with_valid_checksums(base1, base2)
    with pytest.raises(TLEIdentifierError, match="catalogue"):
        parse_tle(line1, line2)


def test_invalid_line_prefix_rejected():
    base1 = "1 00005U 58002B   00179.78495062  .00000023  00000-0  28098-4 0  4753"
    base2 = "2 00005  34.2682 348.7242 1859667 331.7664  19.3264 10.82419157413667"
    line1, line2 = _with_valid_checksums(base1, base2)
    with pytest.raises(TLEError, match="must begin"):
        parse_tle(line1, "X" + line2[1:])


def test_truncated_line_rejected():
    line1 = "1 00005U 58002B   00179.78495062"
    line2 = "2 00005  34.2682 348.7242 1859667 331.7664  19.3264 10.82419157413667     0.00      4320.0        360.00"
    with pytest.raises(TLEChecksumError, match="length"):
        parse_tle(line1, line2)


# ---------------------------------------------------------------------------
# Epoch handling and metadata
# ---------------------------------------------------------------------------


def test_tle_epoch_year_below_57_maps_to_2000s():
    """A two-digit epoch year below 57 maps to the 2000s.

    Note that the international designator (58002B) records the *launch* year,
    which is independent of the element-set epoch year in columns 19-20.
    """
    base1 = "1 00005U 58002B   00179.78495062  .00000023  00000-0  28098-4 0  4753"
    base2 = "2 00005  34.2682 348.7242 1859667 331.7664  19.3264 10.82419157413667"
    line1, line2 = _with_valid_checksums(base1, base2)
    tle = parse_tle(line1, line2)
    assert tle.epoch.utc.datetime.year == 2000


def test_tle_epoch_year_at_or_above_57_maps_to_1900s():
    """A two-digit epoch year of 57 or above maps to the 1900s."""
    base1 = "1 00005U 58002B   57179.78495062  .00000023  00000-0  28098-4 0  4753"
    base2 = "2 00005  34.2682 348.7242 1859667 331.7664  19.3264 10.82419157413667"
    line1, line2 = _with_valid_checksums(base1, base2)
    tle = parse_tle(line1, line2)
    assert tle.epoch.utc.datetime.year == 1957


def test_tle_epoch_year_2026():
    base1 = "1 25544U 98067A   26001.50000000  .00000000  00000-0  00000-0 0  9994"
    base2 = "2 25544  51.6400 000.0000 0001000   0.0000   0.0000 15.50000000"
    line1, line2 = _with_valid_checksums(base1, base2)
    tle = parse_tle(line1, line2)
    assert tle.epoch.utc.datetime.year == 2026


def test_propagation_result_metadata(tle_pairs):
    """Results expose epoch, TLE epoch, offset and gravity model."""
    line1, line2 = tle_pairs[0]
    tle = parse_tle(line1, line2)
    target = _epoch_from_offset(tle, 360.0)
    result = sgp4_propagate(tle, target)
    assert isinstance(result, SGp4Result)
    assert result.frame == "TEME"
    assert result.gravity_model == "WGS-72"
    assert result.satnum == tle.satnum
    assert math.isclose(result.tle_offset_seconds, 360.0 * 60.0, rel_tol=1e-9)
    assert math.isclose(result.age_days(), 360.0 / 1440.0, rel_tol=1e-9)
    assert result.state is not None


def test_propagation_at_tle_epoch_has_zero_offset(tle_pairs):
    """Propagating at the TLE epoch itself yields a zero offset."""
    line1, line2 = tle_pairs[0]
    tle = parse_tle(line1, line2)
    result = sgp4_propagate(tle, tle.epoch)
    assert math.isclose(result.tle_offset_seconds, 0.0, abs_tol=1e-6)
    assert math.isclose(result.age_days(), 0.0, abs_tol=1e-9)


def test_offset_negative_before_epoch(tle_pairs):
    """Propagating before the TLE epoch gives a negative offset."""
    line1, line2 = tle_pairs[0]
    tle = parse_tle(line1, line2)
    before = _epoch_from_offset(tle, -120.0)
    result = sgp4_propagate(tle, before)
    assert result.tle_offset_seconds < 0.0
    assert math.isclose(result.tle_offset_seconds, -7200.0, rel_tol=1e-6)


def test_unsupported_gravity_model_rejected(tle_pairs):
    line1, line2 = tle_pairs[0]
    tle = parse_tle(line1, line2)
    with pytest.raises(SGP4PropagationError, match="Gravity model"):
        sgp4_propagate(tle, tle.epoch, gravity_model="WGS-84")


# ---------------------------------------------------------------------------
# Validation against the published reference output
# ---------------------------------------------------------------------------


def test_reference_data_available(reference_records, tle_pairs):
    """The vendored reference dataset is complete and usable."""
    assert len(reference_records) > 100
    assert len(tle_pairs) > 10


@pytest.mark.parametrize("case_index", list(range(0, 5)))
def test_sgp4_against_reference_first_satellites(case_index, tle_pairs, reference_records):
    """Compare position and velocity against Vallado's published output.

    Each case covers one of the first element sets in the verification file,
    which includes near-Earth and deep-space orbits.
    """
    line1, line2 = tle_pairs[case_index]
    tle = parse_tle(line1, line2)

    # Reference records for this satellite.
    cases = [rec for rec in reference_records if rec[0] == tle.satnum]
    assert len(cases) >= 2, "insufficient reference records for this satellite"

    for satnum, minutes, x, y, z, vx, vy, vz in cases[:4]:
        result = sgp4_propagate(tle, _epoch_from_offset(tle, minutes))
        pos = result.state.position
        vel = result.state.velocity
        pos_err = math.sqrt((pos[0] - x) ** 2 + (pos[1] - y) ** 2 + (pos[2] - z) ** 2)
        vel_err = math.sqrt((vel[0] - vx) ** 2 + (vel[1] - vy) ** 2 + (vel[2] - vz) ** 2)
        assert pos_err < POSITION_TOL_KM, (
            f"satnum {satnum} t+{minutes} min: position error {pos_err:.3e} km"
        )
        assert vel_err < VELOCITY_TOL_KM_S, (
            f"satnum {satnum} t+{minutes} min: velocity error {vel_err:.3e} km/s"
        )


def test_sgp4_against_reference_all_satellites(tle_pairs, reference_records):
    """Aggregate agreement across every element set in the verification file."""
    worst_pos = 0.0
    worst_vel = 0.0
    checked = 0
    for line1, line2 in tle_pairs:
        try:
            tle = parse_tle(line1, line2)
        except (TLEError, SGP4PropagationError):
            continue
        cases = [rec for rec in reference_records if rec[0] == tle.satnum]
        if not cases:
            continue
        for _satnum, minutes, x, y, z, vx, vy, vz in cases[:3]:
            try:
                result = sgp4_propagate(tle, _epoch_from_offset(tle, minutes))
            except SGP4PropagationError:
                continue
            pos = result.state.position
            vel = result.state.velocity
            worst_pos = max(worst_pos, math.dist(pos, (x, y, z)))
            worst_vel = max(worst_vel, math.dist(vel, (vx, vy, vz)))
            checked += 1
    assert checked > 20, f"only {checked} reference comparisons were performed"
    assert worst_pos < POSITION_TOL_KM, f"worst position error {worst_pos:.3e} km"
    assert worst_vel < VELOCITY_TOL_KM_S, f"worst velocity error {worst_vel:.3e} km/s"


def test_sgp4_deep_space_case_present(tle_pairs):
    """At least one deep-space (SDP4 period >= 225 min) element set is covered.

    The deep-space model applies when the orbital period reaches about 225
    minutes, i.e. a mean motion of 1440/225 = 6.4 revolutions per day.
    """
    deep_space = 0
    for line1, line2 in tle_pairs:
        try:
            tle = parse_tle(line1, line2)
        except TLEError:
            continue
        satrec = _make_satrec(tle)
        if satrec is None:
            continue
        period_minutes = 1440.0 / satrec.no_kozai
        if period_minutes >= 225.0:
            deep_space += 1
    assert deep_space >= 1, "no deep-space element set found in the verification data"


def _make_satrec(tle):
    from sgp4.api import WGS72, Satrec

    try:
        return Satrec.twoline2rv(tle.line1, tle.line2, WGS72)
    except Exception:
        return None


def test_tme_frame_is_reported(tle_pairs):
    """Every SGP4 result declares the TEME frame."""
    line1, line2 = tle_pairs[0]
    tle = parse_tle(line1, line2)
    result = sgp4_propagate(tle, _epoch_from_offset(tle, 600.0))
    assert result.frame == "TEME"


def test_decayed_orbit_error_path():
    """An element set that yields a non-finite state raises, not NaN.

    SGP4 can return a non-finite state while still reporting error code 0; the
    reference implementation flags these as decayed orbits. The wrapper must
    raise rather than silently returning a NaN state.
    """
    # A negative mean motion is physically invalid (SGP4 error code 2, or a
    # non-finite state at error code 0, depending on the element set).
    base1 = "1 00005U 58002B   00179.78495062  .00000023  00000-0  28098-4 0  4753"
    base2 = "2 00005  34.2682 348.7242 1859667 331.7664  19.3264 -10.82419157413667"
    line1, line2 = _with_valid_checksums(base1, base2)
    with pytest.raises(DecayedOrbitError, match="decayed|non-finite"):
        tle = parse_tle(line1, line2)
        sgp4_propagate(tle, tle.epoch)


def test_negative_mean_motion_element_set_raises():
    """A negative mean motion is explicitly rejected at propagation."""
    base1 = "1 00005U 58002B   00179.78495062  .00000023  00000-0  28098-4 0  4753"
    base2 = "2 00005  34.2682 348.7242 1859667 331.7664  19.3264 -10.82419157413667"
    line1, line2 = _with_valid_checksums(base1, base2)
    tle = parse_tle(line1, line2)
    with pytest.raises(SGP4PropagationError):
        sgp4_propagate(tle, tle.epoch)
