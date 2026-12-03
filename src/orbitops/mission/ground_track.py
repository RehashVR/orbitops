"""Ground-track generation.

Propagates a spacecraft, transforms its position into ITRS, and converts ITRS
Cartesian coordinates to geodetic latitude, longitude and altitude on the WGS-84
ellipsoid. The ITRS-to-geodetic conversion is performed by
``astropy.coordinates.EarthLocation``, not by an independent implementation.

Conventions
-----------
- **Geodetic latitude** is measured relative to the WGS-84 ellipsoid normal.
  **Geocentric latitude** (relative to the Earth's centre) is a different
  quantity and is deliberately not returned; the two differ by up to about 0.2
  degrees. Tests verify both are computed and that they are not confused.
- **Longitude** is normalised to the half-open interval [-180, 180) degrees.
  Crossing the international date line therefore appears as a sign change from
  about -180 to about +180 between consecutive samples, not as a jump through
  zero. Callers that need continuous longitude must unwrap it.
- **Altitude** is height above the WGS-84 ellipsoid [km].

The reference frame of the analysis is ITRS and the time scale is the one the
caller supplied (UTC by default); both are recorded in the provenance.
"""

from __future__ import annotations

import math

import astropy.units as u
from astropy.coordinates import EarthLocation
from astropy.time import Time

from ..core.frames import FrameStateError
from ..core.state import FramedState
from .ground_station import _normalise_longitude_deg
from .models import GroundTrack, GroundTrackPoint, MissionProvenance

__all__ = [
    "LONGITUDE_RANGE_DEG",
    "normalise_longitude",
    "itrs_to_geodetic",
    "ground_track",
    "geocentric_latitude_deg",
]

#: Longitude is normalised to [-180, 180) degrees.
LONGITUDE_RANGE_DEG = 180.0


def normalise_longitude(longitude_deg: float) -> float:
    """Normalise longitude to the half-open interval [-180, 180) degrees."""
    return _normalise_longitude_deg(longitude_deg)


def itrs_to_geodetic(
    position: tuple[float, float, float],
) -> tuple[float, float, float]:
    """Convert an ITRS Cartesian position to geodetic latitude/longitude/height.

    Args:
        position: ITRS Cartesian position [km].

    Returns:
        ``(latitude_deg, longitude_deg, altitude_km)`` where latitude is
        *geodetic* on the WGS-84 ellipsoid, longitude is normalised to
        [-180, 180) degrees, and altitude is height above the ellipsoid.
    """
    location = EarthLocation.from_geocentric(
        position[0] * u.km, position[1] * u.km, position[2] * u.km
    )
    geodetic = location.geodetic
    return (
        float(geodetic.lat.to_value(u.deg)),
        normalise_longitude(float(geodetic.lon.to_value(u.deg))),
        float(geodetic.height.to_value(u.km)),
    )


def geocentric_latitude_deg(position: tuple[float, float, float]) -> float:
    """Geocentric latitude of an ITRS position [deg].

    Provided so that tests can demonstrate the difference between geodetic and
    geocentric latitude. It is not used by the ground track itself.
    """
    return math.degrees(math.atan2(position[2], math.hypot(position[0], position[1])))


def ground_track(
    states: tuple[FramedState, ...],
    epochs: tuple[Time, ...],
    provenance: MissionProvenance,
) -> GroundTrack:
    """Build a ground track from ITRS states.

    Args:
        states: States in ITRS, in time order.
        epochs: Epochs matching ``states``.
        provenance: Provenance to attach to the result.

    Returns:
        A :class:`GroundTrack` with one point per state.

    Raises:
        FrameStateError: If any state is not in ITRS.
    """
    if len(states) != len(epochs):
        raise ValueError(f"got {len(states)} states for {len(epochs)} epochs; they must match.")
    points: list[GroundTrackPoint] = []
    for state, epoch in zip(states, epochs, strict=True):
        if state.frame != "ITRS":
            raise FrameStateError(
                f"Ground-track generation requires ITRS states, got "
                f"'{state.frame}'. Transform to ITRS before calling this "
                "service."
            )
        position = state.position
        latitude, longitude, altitude = itrs_to_geodetic(position)
        points.append(
            GroundTrackPoint(
                epoch=epoch,
                latitude_deg=latitude,
                longitude_deg=longitude,
                altitude_km=altitude,
                x_itrs_km=position[0],
                y_itrs_km=position[1],
                z_itrs_km=position[2],
            )
        )
    if not points:
        raise ValueError("Ground track requires at least one state.")
    return GroundTrack(points=tuple(points), provenance=provenance)
