"""SGP4 / two-line-element (TLE) propagation.

Wraps the established Python ``sgp4`` package (Vallado / Hoots SGP4/SDP4) and
adds strict TLE parsing, checksum and catalogue-identifier validation, explicit
epoch handling via split Julian Dates, and TEME-framed, epoch-tagged results.

SGP4 configuration and provenance:
- Gravity model: **WGS-72** (the model the SGP4/SDP4 theory was fitted to),
  used by default. ``sgp4.api.WGS72``.
- Propagation mode: the standard near-Earth / deep-space SGP4 selected
  internally by the ``sgp4`` package from the element set (SATREC ``ephtype``).
- Output frame: **TEME** (True Equator Mean Equinox of date). Positions in km,
  velocities in km/s.

TLE limitations (documented, not mitigated here):
- An element set is a fitted mean state valid near its epoch. Prediction
  accuracy degrades away from the epoch, so the element-set age and the
  propagation offset are exposed with every result.
- A decayed satellite is reported rather than silently propagated.
- TLE predictions are mean-element fits, **not** precise operational
  ephemerides, and must never be described as such.

Not implemented in this phase: OMM/XML ingestion, automatic TLE downloads or
any external satellite-data service. Element sets are supplied by the caller.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from astropy.time import Time
from sgp4.api import SGP4_ERRORS, WGS72, Satrec

from ..state_vectors import StateVector

__all__ = [
    "TLEError",
    "TLEChecksumError",
    "TLEIdentifierError",
    "SGP4PropagationError",
    "DecayedOrbitError",
    "TLE",
    "SGp4Result",
    "parse_tle",
    "validate_checksum",
    "sgp4_propagate",
]

# Length of a standard TLE data line, including its checksum digit.
_TLE_LINE_LENGTH = 69
# Number of columns covered by the checksum (the line minus its digit).
_CHECKSUM_FIELD_LENGTH = 68

# Canonical gravity constants exposed for callers that must override the
# default. WGS-72 is the SGP4-fitted model and the documented default.
_GRAVITY_CONSTANTS = {"WGS-72": WGS72}

# The default gravity model identifier used in provenance metadata.
_DEFAULT_GRAVITY_MODEL = "WGS-72"


class TLEError(ValueError):
    """Base class for TLE parsing and validation failures."""

    pass


class TLEChecksumError(TLEError):
    """Raised when a TLE line checksum does not match its computed value."""

    pass


class TLEIdentifierError(TLEError):
    """Raised when TLE satellite catalogue identifiers are inconsistent."""

    pass


class SGP4PropagationError(RuntimeError):
    """Raised when the SGP4 propagator returns a non-zero error code."""

    pass


class DecayedOrbitError(SGP4PropagationError):
    """Raised when SGP4 reports a decayed satellite (error code 6)."""

    pass


@dataclass(frozen=True)
class TLE:
    """A parsed two-line element set.

    Attributes:
        line1: First TLE data line.
        line2: Second TLE data line.
        satnum: NORAD satellite catalogue number.
        intldesg: International designator (column 3-7 of line 1).
        classification: Classification character (column 8 of line 1).
        epoch: TLE epoch as an astropy ``Time`` in UTC.
        object_name: Optional human-readable object name supplied by the
            caller alongside the element set.
    """

    line1: str
    line2: str
    satnum: int
    intldesg: str
    classification: str
    epoch: Time
    object_name: str = ""


@dataclass(frozen=True)
class SGp4Result:
    """Result of an SGP4 propagation.

    Attributes:
        state: TEME Cartesian state (position [km], velocity [km/s]).
        frame: Reference frame identifier; always "TEME" for SGP4 output.
        epoch: Propagation epoch (astropy ``Time``, UTC).
        tle_epoch: Epoch carried by the element set (astropy ``Time``, UTC).
        tle_offset_seconds: Seconds from ``tle_epoch`` to ``epoch``. Positive
            values are forward in time; negative values are backward.
        gravity_model: Gravity constant used, e.g. "WGS-72".
        satnum: NORAD catalogue number.
        error: Raw SGP4 error code (0 on success).
    """

    state: StateVector
    frame: str
    epoch: Time
    tle_epoch: Time
    tle_offset_seconds: float
    gravity_model: str
    satnum: int
    error: int = 0

    def age_days(self) -> float:
        """Age of the element set in days (positive after the TLE epoch)."""
        return self.tle_offset_seconds / 86400.0


def _compute_checksum(line: str) -> int:
    """Compute the modulo-10 checksum of a TLE data line.

    The checksum covers only the standard TLE data fields (columns 1-68).
    Any characters appended beyond column 69 - for example the verification
    vectors shipped with some test datasets - are deliberately excluded.

    Standard convention: digits '0'-'9' count face value, a '-' counts as 1,
    and every other character (letters, spaces, signs, decimal points) counts
    as 0.
    """
    field = line[:_CHECKSUM_FIELD_LENGTH]
    total = 0
    for ch in field:
        if ch.isdigit():
            total += int(ch)
        elif ch == "-":
            total += 1
    return total % 10


def validate_checksum(line: str, line_number: int = 1) -> int:
    """Validate a single TLE line checksum and return the computed value.

    Args:
        line: The TLE data line.
        line_number: 1 or 2, used in error messages.

    Returns:
        The computed checksum digit.

    Raises:
        TLEChecksumError: If the line is too short or the checksum digit does
            not match the computed value.
    """
    if len(line) < _TLE_LINE_LENGTH:
        raise TLEChecksumError(
            f"TLE line {line_number} has length {len(line)}; expected at least "
            f"{_TLE_LINE_LENGTH} characters."
        )
    # The checksum digit occupies column 69; extra columns may follow it in
    # verification datasets that append start/stop/step values.
    expected = int(line[_TLE_LINE_LENGTH - 1])
    computed = _compute_checksum(line)
    if expected != computed:
        raise TLEChecksumError(
            f"TLE line {line_number} checksum mismatch: expected {expected}, "
            f"computed {computed}. The element set may be corrupted."
        )
    return computed


def _column(line: str, start: int, end: int) -> str:
    """Extract a 1-based inclusive column range, trimmed."""
    return line[start - 1 : end].strip()


def parse_tle(line1: str, line2: str, object_name: str = "") -> TLE:
    """Parse and validate a standard two-line element set.

    Performs structural validation, checksum verification, and satellite
    catalogue identifier cross-checking between the two lines.

    Args:
        line1: First TLE line.
        line2: Second TLE line.
        object_name: Optional caller-supplied object name.

    Returns:
        A validated :class:`TLE`.

    Raises:
        TLEError: If either line has an invalid structure or prefix.
        TLEChecksumError: If either line's checksum is invalid.
        TLEIdentifierError: If the catalogue numbers on lines 1 and 2 differ.
    """
    line1 = line1.rstrip("\r\n")
    line2 = line2.rstrip("\r\n")
    if not line1.startswith("1 "):
        raise TLEError("First element line must begin with '1 '.")
    if not line2.startswith("2 "):
        raise TLEError("Second element line must begin with '2 '.")

    validate_checksum(line1, 1)
    validate_checksum(line2, 2)

    satnum1 = _column(line1, 3, 7)
    satnum2 = _column(line2, 3, 7)
    if satnum1 != satnum2:
        raise TLEIdentifierError(
            f"Satellite catalogue number mismatch between TLE lines: "
            f"line 1 has '{satnum1}', line 2 has '{satnum2}'."
        )
    if not satnum1.isdigit():
        raise TLEIdentifierError(
            f"Satellite catalogue number '{satnum1}' on line 1 is not numeric."
        )

    intldesg = _column(line1, 10, 17)
    if not (1 <= len(intldesg) <= 8) or not intldesg.isalnum():
        raise TLEIdentifierError(
            f"International designator '{intldesg}' on line 1 is invalid; "
            "expected 1-8 alphanumeric characters (e.g. 98067A)."
        )

    classification = _column(line1, 8, 8)
    if classification.upper() != "U":
        raise TLEIdentifierError(
            f"Classification character '{classification}' on line 1 is not "
            "the expected unclassified marker 'U'."
        )

    epoch_yr = int(_column(line1, 19, 20))
    epoch_day = float(_column(line1, 21, 32))
    # Standard TLE two-digit year convention: 57-99 -> 1900s, 00-56 -> 2000s.
    year = 1900 + epoch_yr if epoch_yr >= 57 else 2000 + epoch_yr
    # TLE epoch is expressed as day-of-year with a fractional part.
    epoch = _tle_year_day_to_time(year, epoch_day)

    return TLE(
        line1=line1,
        line2=line2,
        satnum=int(satnum1),
        intldesg=intldesg,
        classification=classification,
        epoch=epoch,
        object_name=object_name,
    )


def _tle_year_day_to_time(year: int, day_of_year: float) -> Time:
    """Convert a two-digit year and fractional day-of-year to an astropy Time."""
    from datetime import datetime, timedelta

    day_index = int(math.floor(day_of_year)) - 1
    fraction = day_of_year - math.floor(day_of_year)
    start = datetime(year, 1, 1) + timedelta(days=day_index)
    moment = start + timedelta(days=fraction)
    return Time(moment, scale="utc", format="datetime")


def _split_jd(time_obj: Time) -> tuple[float, float]:
    """Return the UTC Julian Date as an astropy high-precision ``(jd1, jd2)``.

    Astropy maintains the two-part Julian Date so that ``jd1 + jd2`` retains
    far more precision than a single floating-point ``jd``. Collapsing the
    value into one float first (for example ``floor(jd)`` / ``jd - floor(jd)``)
    destroys roughly three orders of magnitude of epoch precision, which shows
    up directly as a position error in the propagated state. The astropy pair is
    therefore used directly.
    """
    utc = time_obj.utc
    return float(utc.jd1), float(utc.jd2)


def sgp4_propagate(
    tle: TLE,
    epoch: Time,
    gravity_model: str = "WGS-72",
) -> SGp4Result:
    """Propagate a TLE element set to an explicit epoch.

    Args:
        tle: A validated :class:`TLE`.
        epoch: Target epoch (astropy ``Time``, any supported scale).
        gravity_model: Gravity constant identifier; only "WGS-72" is the
            documented default for SGP4 and the only value accepted here.

    Returns:
        An :class:`SGp4Result` carrying the TEME state, epochs and provenance.

    Raises:
        SGP4PropagationError: If the element set fails to initialise or the
            propagator returns a non-zero error code.
        DecayedOrbitError: If SGP4 reports a decayed satellite (code 6).
    """
    if gravity_model not in _GRAVITY_CONSTANTS:
        raise SGP4PropagationError(
            f"Gravity model '{gravity_model}' is not supported. Supported: "
            f"{', '.join(_GRAVITY_CONSTANTS)}. SGP4 was fitted to WGS-72."
        )

    satrec = Satrec.twoline2rv(tle.line1, tle.line2, _GRAVITY_CONSTANTS[gravity_model])
    if satrec.error != 0:
        raise SGP4PropagationError(
            f"SGP4 initialisation failed (error {satrec.error}): "
            f"{SGP4_ERRORS.get(satrec.error, 'unknown error')}."
        )

    epoch_utc = epoch.utc
    jd1, jd2 = _split_jd(epoch_utc)
    error, position, velocity = satrec.sgp4(jd1, jd2)

    if error == 6:
        raise DecayedOrbitError(f"SGP4 reports the satellite has decayed ({SGP4_ERRORS[6]}).")
    if error != 0:
        raise SGP4PropagationError(
            f"SGP4 propagation failed (error {error}): {SGP4_ERRORS.get(error, 'unknown error')}."
        )
    # SGP4 can return a non-finite state while still reporting error code 0,
    # which the standard reference implementation flags as a decayed orbit.
    # A non-finite state must never be returned silently.
    if not all(math.isfinite(value) for value in (*position, *velocity)):
        raise DecayedOrbitError(
            "SGP4 returned a non-finite state, which indicates a decayed or "
            "otherwise unphysical orbit for the requested epoch."
        )

    offset_seconds = float((epoch_utc - tle.epoch).sec)

    return SGp4Result(
        state=StateVector(
            x=float(position[0]),
            y=float(position[1]),
            z=float(position[2]),
            vx=float(velocity[0]),
            vy=float(velocity[1]),
            vz=float(velocity[2]),
        ),
        frame="TEME",
        epoch=epoch_utc,
        tle_epoch=tle.epoch,
        tle_offset_seconds=offset_seconds,
        gravity_model=gravity_model,
        satnum=tle.satnum,
        error=error,
    )
