"""Astronomical time systems for orbital propagation.

Phase 2 builds time handling on :mod:`astropy.time`, which provides authoritative
implementations of UTC, TAI, TT, and UT1 together with leap-second and
Earth-orientation (IERS) data handling.

Unit convention (project-wide, ADR-007):
- Time: seconds (s)
- Angles: radians (rad)

Design principles:
- No naive :mod:`datetime` calculations for precision-sensitive propagation.
- All epoch arithmetic goes through :class:`~astropy.time.Time` and
  :class:`~astropy.time.TimeDelta`.
- IERS Earth-orientation data is loaded explicitly; missing or degraded
  data is reported, never silently ignored.
- Test reproducibility does not depend on live internet access: the IERS
  table is preloaded from the bundled ``astropy-iers-data`` package, and
  auto-download is disabled.

References:
    - IERS Conventions (2010)
    - Vallado, D. A., "Fundamentals of Astrodynamics and Applications", 4th ed.
"""

from __future__ import annotations

from dataclasses import dataclass

from astropy.time import Time, TimeDelta
from astropy.utils.iers import IERS, Conf, IERSRangeError

__all__ = [
    "TimeScale",
    "TimeBundle",
    "utc_to_tai",
    "utc_to_tt",
    "utc_to_ut1",
    "tai_to_utc",
    "tt_to_utc",
    "seconds_between",
    "split_julian_date",
    "iers_status",
    "IERS_DATA_AVAILABLE",
]

# Time scales supported by OrbitOps.
TimeScale = str

VALID_TIME_SCALES: tuple[str, ...] = ("utc", "tai", "tt", "ut1")

# Disable astropy's automatic IERS table download so that tests and normal
# operation do not depend on live internet access. The bundled
# ``astropy-iers-data`` package provides the table.
Conf.auto_download = False

# Probe whether a usable IERS table is present. This is evaluated once at
# import time and reported via ``iers_status()`` / ``IERS_DATA_AVAILABLE``.
try:
    IERS.open()  # force load of the bundled table
    IERS_DATA_AVAILABLE: bool = True
except Exception:  # IERS table missing or unreadable
    IERS_DATA_AVAILABLE: bool = False


def iers_status() -> str:
    """Return a short description of IERS Earth-orientation data availability."""
    if IERS_DATA_AVAILABLE:
        return "IERS Earth-orientation data available (bundled astropy-iers-data)."
    return (
        "IERS Earth-orientation data NOT available. UT1 transformations "
        "and high-precision frame conversions may be degraded or unavailable."
    )


@dataclass(frozen=True)
class TimeBundle:
    """A moment in time expressed in multiple standard scales.

    Attributes:
        utc: UTC representation.
        tai: TAI representation (UTC + leap seconds).
        tt: Terrestrial Time representation (TAI + 32.184 s).
        ut1: UT1 representation (Earth rotation-based; requires IERS data).
    """

    utc: Time
    tai: Time
    tt: Time
    ut1: Time | None


def _require_time_scale(scale: TimeScale) -> None:
    if scale not in VALID_TIME_SCALES:
        raise ValueError(
            f"Unknown time scale '{scale}'. Valid scales: {', '.join(VALID_TIME_SCALES)}."
        )


def _to_utc(time_obj: Time) -> Time:
    """Normalize any supported time object to UTC."""
    _require_time_scale(str(time_obj.scale))
    return time_obj.utc


def utc_to_tai(utc_time: Time) -> Time:
    """Convert UTC to TAI (accounts for leap seconds)."""
    return _to_utc(utc_time).tai


def utc_to_tt(utc_time: Time) -> Time:
    """Convert UTC to Terrestrial Time (TT = TAI + 32.184 s)."""
    return _to_utc(utc_time).tt


def utc_to_ut1(utc_time: Time) -> Time:
    """Convert UTC to UT1.

    UT1 differs from UTC by Earth-orientation parameters (DUT1) sourced from
    IERS data. Raises :class:`~astropy.utils.iers.IERSRangeError` when the
    requested epoch is outside the available IERS table range.
    """
    utc = _to_utc(utc_time)
    if not IERS_DATA_AVAILABLE:
        raise RuntimeError(
            "UT1 conversion requires IERS Earth-orientation data, which is "
            "not available. Install the astropy-iers-data package or limit "
            "the epoch range to data bundled with astropy."
        )
    try:
        return utc.ut1
    except IERSRangeError as exc:
        raise IERSRangeError(
            f"Epoch {utc.isot} is outside the available IERS Earth-orientation "
            "data range. UT1 conversion is unavailable for this epoch."
        ) from exc


def tai_to_utc(tai_time: Time) -> Time:
    """Convert TAI to UTC."""
    return tai_time.utc


def tt_to_utc(tt_time: Time) -> Time:
    """Convert Terrestrial Time to UTC."""
    return tt_time.utc


def seconds_between(earlier: Time, later: Time) -> float:
    """Return the elapsed seconds between two epochs (later - earlier)."""
    return float((later - earlier).sec)


def split_julian_date(time_obj: Time) -> tuple[float, float]:
    """Return the Julian Date as astropy's high-precision ``(jd1, jd2)``.

    Astropy maintains the two-part Julian Date so that ``jd1 + jd2`` retains
    far more precision than a single floating-point ``jd``. Computing
    ``floor(jd)`` / ``jd - floor(jd)`` would first collapse the value into one
    float and destroy roughly three orders of magnitude of epoch precision,
    which propagates directly into propagated state error. The astropy pair is
    therefore returned directly.

    Note that ``jd1`` is astropy's epoch-aligned integer (J2000-based) and
    ``jd2`` may be negative; the pair is not an integer-day split.

    Args:
        time_obj: An astropy ``Time`` in any scale.

    Returns:
        A ``(jd1, jd2)`` pair such that ``jd1 + jd2`` is the Julian Date.
    """
    return float(time_obj.jd1), float(time_obj.jd2)


def time_bundle(utc_time: Time) -> TimeBundle:
    """Build a :class:`TimeBundle` for a UTC epoch.

    The UT1 component is ``None`` when IERS data is unavailable or the epoch
    is outside the IERS table range.
    """
    utc = _to_utc(utc_time)
    tai = utc.tai
    tt = utc.tt
    ut1: Time | None = None
    if IERS_DATA_AVAILABLE:
        try:
            ut1 = utc.ut1
        except IERSRangeError:
            ut1 = None
    return TimeBundle(utc=utc, tai=tai, tt=tt, ut1=ut1)


def parse_utc(iso_string: str) -> Time:
    """Parse an ISO-8601 string into a UTC :class:`~astropy.time.Time`."""
    return Time(iso_string, scale="utc", format="isot")


def seconds_to_timedelta(seconds: float) -> TimeDelta:
    """Convert a scalar number of seconds to an astropy :class:`TimeDelta`."""
    return TimeDelta(seconds, format="sec")
