"""Ground-station model and topocentric geometry.

A ground station is defined by geodetic WGS-84 coordinates and a minimum
elevation mask. Its Earth-fixed position is obtained through
``astropy.coordinates.EarthLocation`` (not by an independent Earth-fixed
transformation), and topocentric azimuth / elevation / slant range are computed
in an explicit local East-North-Up (ENU) basis.

Conventions
-----------
- Latitude/longitude are **geodetic** on the WGS-84 ellipsoid, in degrees
  north/east of the Greenwich meridian.
- Azimuth is measured **east of true north**: 0=N, 90=E, 180=S, 270=W.
- Elevation is measured above the **local geometric horizon** (no atmospheric
  refraction correction is applied - see ``ASSUMPTIONS``).
- Slant range is the station-to-spacecraft straight-line distance [km].
- Range rate is the closing rate [km/s], positive when the range decreases.

Both the station and the spacecraft are expressed in ITRS before topocentric
projection; TEME, GCRS and ITRS coordinates are never mixed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import astropy.units as u
from astropy.coordinates import EarthLocation
from astropy.time import Time

from ..core.state import FramedState
from ..core.state_vectors import dot_product, state_vector_magnitude
from ..core.time.time_systems import eop_quality
from .models import WGS84, TopocentricState

#: Minimum and maximum geodetic latitude/longitude accepted for a station.
LATITUDE_RANGE_DEG = 90.0
LONGITUDE_RANGE_DEG = 180.0

#: Plausible altitude range for a ground station [km]. Real stations span the
#: Dead Sea shore (about -0.43 km) to high-altitude observatories (about +5 km);
#: the bounds are set generously beyond that so that genuine stations are never
#: rejected, while altitudes that describe a spacecraft rather than a station are.
MIN_STATION_ALTITUDE_KM = -10.0
MAX_STATION_ALTITUDE_KM = 100.0

#: Assumptions recorded on every ground-station result.
ASSUMPTIONS: tuple[str, ...] = (
    "Azimuth measured east of true north (0=N, 90=E, 180=S, 270=W).",
    "Elevation measured above the local geometric horizon; no atmospheric "
    "refraction correction is applied.",
    "Station coordinates are geodetic WGS-84 (not geocentric).",
    "Range rate is the closing rate: positive when the spacecraft approaches "
    "the station (slant range decreasing), negative when receding.",
    "Both station and spacecraft are expressed in ITRS before topocentric "
    "projection; TEME, GCRS and ITRS are never mixed.",
)

__all__ = [
    "GroundStation",
    "station_itrs_position",
    "enu_unit_vectors",
    "topocentric_state",
    "ASSUMPTIONS",
]


def _validate_angle(name: str, value: float, limit_deg: float) -> float:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value}.")
    if abs(value) > limit_deg + 1e-12:
        raise ValueError(f"{name} {value} deg is outside the valid range ±{limit_deg} deg.")
    return value


def _normalise_longitude_deg(longitude_deg: float) -> float:
    """Normalise longitude to the half-open interval [-180, 180) degrees."""
    normalised = (longitude_deg + 180.0) % 360.0 - 180.0
    # Guard against a -180.0 result from floating-point modulo.
    if normalised == 180.0:
        return -180.0
    return normalised


def _normalise_azimuth_deg(azimuth_deg: float) -> float:
    """Normalise azimuth to the half-open interval [0, 360) degrees.

    Snap values within machine epsilon of 360 back to 0 so that a bearing of
    exactly due north is reported as 0 rather than 360.
    """
    normalised = azimuth_deg % 360.0
    if abs(normalised - 360.0) <= 1e-12 * max(1.0, abs(360.0)):
        return 0.0
    return normalised


@dataclass(frozen=True)
class GroundStation:
    """A ground station defined by geodetic WGS-84 coordinates.

    Attributes:
        station_id: Identifier, e.g. "MADRID".
        latitude_deg: Geodetic latitude [deg], north positive.
        longitude_deg: Geodetic longitude [deg], east positive.
        altitude_km: Height above the WGS-84 ellipsoid [km].
        min_elevation_deg: Minimum usable elevation [deg] (the elevation mask).
    """

    station_id: str
    latitude_deg: float
    longitude_deg: float
    altitude_km: float
    min_elevation_deg: float = 5.0

    def __post_init__(self) -> None:
        _validate_angle("latitude_deg", self.latitude_deg, LATITUDE_RANGE_DEG)
        _validate_angle("longitude_deg", self.longitude_deg, LONGITUDE_RANGE_DEG)
        if not math.isfinite(self.altitude_km):
            raise ValueError("altitude_km must be finite.")
        if self.altitude_km < MIN_STATION_ALTITUDE_KM:
            raise ValueError(
                f"altitude_km {self.altitude_km} km is below the minimum "
                f"supported station altitude of {MIN_STATION_ALTITUDE_KM} km."
            )
        if self.altitude_km > MAX_STATION_ALTITUDE_KM:
            raise ValueError(
                f"altitude_km {self.altitude_km} km exceeds the maximum "
                f"supported station altitude of {MAX_STATION_ALTITUDE_KM} km."
            )
        if not (0.0 <= self.min_elevation_deg <= 90.0):
            raise ValueError(f"min_elevation_deg {self.min_elevation_deg} must lie in [0, 90] deg.")

    @property
    def location(self) -> EarthLocation:
        """The station's astropy ``EarthLocation`` (geodetic WGS-84)."""
        return EarthLocation.from_geodetic(
            lon=self.longitude_deg * u.deg,
            lat=self.latitude_deg * u.deg,
            height=self.altitude_km * u.km,
            ellipsoid=WGS84.name,
        )

    def itrs_position_km(self) -> tuple[float, float, float]:
        """Station position in ITRS [km]."""
        # EarthLocation.to_geocentric() returns a 3-tuple of Quantities.
        x, y, z = self.location.to_geocentric()
        return (
            float(x.to_value(u.km)),
            float(y.to_value(u.km)),
            float(z.to_value(u.km)),
        )

    def normalised_longitude_deg(self) -> float:
        return _normalise_longitude_deg(self.longitude_deg)


def station_itrs_position(station: GroundStation) -> tuple[float, float, float]:
    """Return the station's ITRS position [km]."""
    return station.itrs_position_km()


def _enu_rotation(latitude_deg: float, longitude_deg: float):
    """Rotation matrix from ENU basis vectors expressed in ITRS.

    Returns a 3x3 tuple-of-rows matrix whose rows are the ITRS components of
    the East, North and Up unit vectors.
    """
    lat = math.radians(latitude_deg)
    lon = math.radians(longitude_deg)
    sin_lat, cos_lat = math.sin(lat), math.cos(lat)
    sin_lon, cos_lon = math.sin(lon), math.cos(lon)

    east = (-sin_lon, cos_lon, 0.0)
    north = (-sin_lat * cos_lon, -sin_lat * sin_lon, cos_lat)
    up = (cos_lat * cos_lon, cos_lat * sin_lon, sin_lat)
    return (east, north, up)


def enu_unit_vectors(
    station: GroundStation,
) -> tuple[tuple[float, float, float], ...]:
    """Geocentric ENU unit vectors for the station, expressed in ITRS.

    Returns a (east, north, up) tuple of 3-vectors.
    """
    return _enu_rotation(station.latitude_deg, station.longitude_deg)


def _subtract(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _rotate_to_enu(matrix, vector):
    """Project an ITRS vector onto the ENU basis (returns E, N, U)."""
    return tuple(
        matrix[row][0] * vector[0] + matrix[row][1] * vector[1] + matrix[row][2] * vector[2]
        for row in range(3)
    )


def topocentric_state(
    station: GroundStation,
    spacecraft_itrs: FramedState,
    epoch: Time | None = None,
) -> TopocentricState:
    """Compute the topocentric geometry of a spacecraft from a station.

    Args:
        station: The ground station.
        spacecraft_itrs: The spacecraft state **in ITRS**.
        epoch: Observation epoch; defaults to the state's epoch.

    Returns:
        A :class:`TopocentricState` with azimuth, elevation, slant range and
        range rate.

    Sign convention for range rate: **closing rate, positive when the
    spacecraft is approaching the station** (the range is decreasing). It is
    computed as ``-(los . relative_velocity) / range`` so that it is the exact
    negative time derivative of the slant range.

    Raises:
        FrameStateError: If the spacecraft state is not in ITRS.
    """
    from ..core.frames import FrameStateError

    if spacecraft_itrs.frame != "ITRS":
        raise FrameStateError(
            f"Topocentric geometry requires an ITRS state, got "
            f"'{spacecraft_itrs.frame}'. Transform the state to ITRS first."
        )
    observation_epoch = epoch if epoch is not None else spacecraft_itrs.epoch

    station_position = station.itrs_position_km()
    station_velocity = _station_velocity_itrs(station, observation_epoch)

    los = _subtract(spacecraft_itrs.position, station_position)
    range_km = state_vector_magnitude(los)
    if range_km <= 0.0:
        raise ValueError("Spacecraft coincides with the ground station.")

    # Station velocity accounts for Earth rotation; using it in the range-rate
    # computation gives the closing rate relative to the rotating station.
    relative_velocity = _subtract(spacecraft_itrs.velocity, station_velocity)
    range_rate = -dot_product(los, relative_velocity) / range_km

    matrix = _enu_rotation(station.latitude_deg, station.longitude_deg)
    east, north, up = _rotate_to_enu(matrix, los)

    azimuth_deg = _normalise_azimuth_deg(math.degrees(math.atan2(east, north)))
    horizontal = math.hypot(east, north)
    elevation_deg = math.degrees(math.atan2(up, horizontal))

    return TopocentricState(
        epoch=observation_epoch,
        azimuth_deg=azimuth_deg,
        elevation_deg=elevation_deg,
        slant_range_km=range_km,
        range_rate_km_s=range_rate,
    )


def _station_velocity_itrs(station: GroundStation, epoch: Time) -> tuple[float, float, float]:
    """Velocity of the station in ITRS due to Earth rotation [km/s].

    For an Earth-fixed point this is ``omega x r``. The rate is taken from the
    project's documented Earth rotation constant rather than from the IERS
    table so that the result does not depend on Earth-orientation data
    availability.
    """
    from ..core.constants import EARTH_ROTATION_RATE_RAD_S

    position = station.itrs_position_km()
    omega = (0.0, 0.0, EARTH_ROTATION_RATE_RAD_S)
    return (
        omega[1] * position[2] - omega[2] * position[1],
        omega[2] * position[0] - omega[0] * position[2],
        omega[0] * position[1] - omega[1] * position[0],
    )


def station_iers_quality(epoch: Time) -> str:
    """Earth-orientation data quality available at ``epoch``."""
    return eop_quality(epoch)
