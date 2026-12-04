"""Measurement prediction for ground-station observations.

The station geometry is built once per station and epoch through the existing
astropy-backed frame API and then reused for every candidate state:

- the station ITRS position is transformed to GCRS with zero ITRS velocity,
  which yields the station's inertial position and velocity;
- the local East-North-Up axes are transformed to GCRS the same way;
- slant range, closing rate, azimuth and geometric elevation are projections
  of the spacecraft line of sight onto those vectors.

No precession, nutation, Earth-rotation or polar-motion equation is
implemented here, and no GCRS/ITRS frames are mixed. Building the frame once
is what makes a batch fit affordable: a residual evaluation then needs only
propagation and vector arithmetic, with no frame transformation per
candidate state.

Conventions match :mod:`orbitops.mission.ground_station`: geodetic WGS-84
station coordinates, azimuth east of true north, geometric elevation, and
closing range rate positive when the range decreases.

No atmospheric refraction, tropospheric delay, clock bias, or measurement bias
is modelled.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from astropy.time import Time

from ..core.frames import FrameStateError, itrs_to_gcrs
from ..core.state import FramedState
from ..core.state_vectors import StateVector
from ..mission.ground_station import GroundStation, enu_unit_vectors
from .observations import Observation

__all__ = [
    "MEASUREMENT_MODEL_ASSUMPTIONS",
    "TopocentricFrame",
    "predict_from_frame",
    "predict_observation",
    "topocentric_frame",
    "topocentric_measurements",
]

#: Assumptions recorded by results produced with this measurement model.
MEASUREMENT_MODEL_ASSUMPTIONS: tuple[str, ...] = (
    "Slant range is the straight-line station-to-spacecraft distance [km].",
    "Range rate is the closing rate, positive when the range decreases [km/s].",
    "Azimuth is measured east of true north: 0=N, 90=E, 180=S, 270=W.",
    "Elevation is geometric; no atmospheric refraction is applied.",
    "Station coordinates are geodetic WGS-84 and fixed in ITRS.",
    "Measurement errors are independent, zero-mean and Gaussian with the "
    "supplied standard deviations; cross-channel correlations are not modelled.",
)

_EPOCH_MATCH_TOLERANCE_SECONDS = 1.0e-9


@dataclass(frozen=True)
class TopocentricFrame:
    """Station position, inertial velocity and local ENU axes in GCRS.

    Attributes:
        station_id: Ground-station identifier.
        epoch: Epoch at which the frame was built.
        position_gcrs_km: Station inertial position in GCRS [km].
        velocity_gcrs_km_s: Station inertial velocity in GCRS [km/s], including
            Earth rotation.
        east, north, up: Unit vectors of the local ENU basis in GCRS.
    """

    station_id: str
    epoch: Time
    position_gcrs_km: tuple[float, float, float]
    velocity_gcrs_km_s: tuple[float, float, float]
    east: tuple[float, float, float]
    north: tuple[float, float, float]
    up: tuple[float, float, float]

    def __post_init__(self) -> None:
        if not isinstance(self.epoch, Time) or not self.epoch.isscalar:
            raise ValueError("TopocentricFrame epoch must be a scalar astropy Time.")


def _station_state_itrs(
    station: GroundStation, position_km: tuple[float, float, float], epoch: Time
) -> FramedState:
    return FramedState(
        state=StateVector(*position_km, 0.0, 0.0, 0.0),
        frame="ITRS",
        epoch=epoch,
        model="geometry",
        provenance=f"station {station.station_id}",
    )


def _unit(vector: tuple[float, float, float]) -> tuple[float, float, float]:
    magnitude = math.sqrt(sum(component * component for component in vector))
    if magnitude <= 0.0:
        raise ValueError("topocentric axis vector is degenerate.")
    return tuple(component / magnitude for component in vector)  # type: ignore[return-value]


def topocentric_frame(station: GroundStation, epoch: Time) -> TopocentricFrame:
    """Build the station's GCRS topocentric frame at one epoch.

    Raises:
        FrameStateError: If the ITRS -> GCRS transformation fails, for example
            when the epoch is outside the available IERS data range.
    """
    station_position = station.itrs_position_km()
    station_state = itrs_to_gcrs(_station_state_itrs(station, station_position, epoch))

    axes = []
    for axis in enu_unit_vectors(station):
        offset_point = tuple(station_position[index] + axis[index] for index in range(3))
        offset_state = itrs_to_gcrs(_station_state_itrs(station, offset_point, epoch))
        axes.append(
            _unit(
                tuple(
                    offset_state.position[index] - station_state.position[index]
                    for index in range(3)
                )
            )
        )

    return TopocentricFrame(
        station_id=station.station_id,
        epoch=epoch,
        position_gcrs_km=station_state.position,
        velocity_gcrs_km_s=station_state.velocity,
        east=axes[0],
        north=axes[1],
        up=axes[2],
    )


def predict_from_frame(state_gcrs: FramedState, frame: TopocentricFrame) -> dict[str, float]:
    """Predict all measurement types from a GCRS state and a prepared frame."""
    if state_gcrs.frame != "GCRS":
        raise FrameStateError(
            f"measurement prediction requires a GCRS state, got '{state_gcrs.frame}'."
        )
    if abs((state_gcrs.epoch - frame.epoch).sec) > _EPOCH_MATCH_TOLERANCE_SECONDS:
        raise FrameStateError(
            "spacecraft epoch does not match the topocentric frame epoch "
            f"({state_gcrs.epoch.isot} vs {frame.epoch.isot})."
        )

    los = tuple(state_gcrs.position[index] - frame.position_gcrs_km[index] for index in range(3))
    relative_velocity = tuple(
        state_gcrs.velocity[index] - frame.velocity_gcrs_km_s[index] for index in range(3)
    )
    slant_range = math.sqrt(sum(component * component for component in los))
    if slant_range <= 0.0:
        raise ValueError("Spacecraft coincides with the ground station.")
    range_rate = -sum(los[index] * relative_velocity[index] for index in range(3)) / slant_range

    east_component = sum(los[index] * frame.east[index] for index in range(3))
    north_component = sum(los[index] * frame.north[index] for index in range(3))
    up_component = sum(los[index] * frame.up[index] for index in range(3))
    azimuth = math.atan2(east_component, north_component) % (2.0 * math.pi)
    elevation = math.atan2(up_component, math.hypot(east_component, north_component))

    return {
        "range": slant_range,
        "range_rate": range_rate,
        "azimuth": azimuth,
        "elevation": elevation,
    }


def topocentric_measurements(
    state_gcrs: FramedState,
    station: GroundStation,
) -> dict[str, float]:
    """Predict every supported measurement type for one station and epoch.

    Args:
        state_gcrs: Spacecraft state in GCRS at the observation epoch.
        station: Ground station that observes the spacecraft.

    Returns:
        A mapping from measurement type to predicted value in canonical units
        (km, km/s, rad, rad).

    Raises:
        FrameStateError: If the state is not in GCRS or cannot be transformed,
            for example when the epoch is outside the IERS data range.
        ValueError: If the spacecraft coincides with the station.
    """
    return predict_from_frame(state_gcrs, topocentric_frame(station, state_gcrs.epoch))


def predict_observation(state_gcrs: FramedState, observation: Observation) -> float:
    """Predict the scalar value of one observation from a GCRS state."""
    frame = topocentric_frame(observation.station, observation.epoch)
    return predict_from_frame(state_gcrs, frame)[observation.measurement_type]
