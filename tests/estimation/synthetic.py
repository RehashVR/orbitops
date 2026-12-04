"""Synthetic observation data for orbit-determination tests.

Truth states are propagated with the existing two-body propagator. Measurements
are generated through an independent geometry path that does not call the
estimation measurement model:

- the station state in GCRS comes from transforming its ITRS position with zero
  ITRS velocity, which yields the station's inertial velocity;
- range and closing rate follow directly from the GCRS line-of-sight vector;
- azimuth and elevation come from projecting the ITRS line of sight onto the
  mission ENU basis.

This keeps the estimator tests from validating a model against itself.
"""

from __future__ import annotations

import math
from collections.abc import Iterable

import numpy as np
from astropy.time import Time, TimeDelta

from orbitops.core.constants import EARTH_MU_KM3_S2
from orbitops.core.frames import gcrs_to_itrs, itrs_to_gcrs
from orbitops.core.propagation import propagate_two_body
from orbitops.core.state import FramedState
from orbitops.core.state_vectors import StateVector
from orbitops.estimation import Observation
from orbitops.mission.ground_station import GroundStation, enu_unit_vectors

REFERENCE_EPOCH = Time("2026-06-01T00:00:00", scale="utc")

ALL_TYPES: tuple[str, ...] = ("range", "range_rate", "azimuth", "elevation")
RADIO_TYPES: tuple[str, ...] = ("range", "range_rate")
ANGLE_TYPES: tuple[str, ...] = ("azimuth", "elevation")

DEFAULT_OFFSETS: tuple[float, ...] = (-240.0, -120.0, 0.0, 120.0, 240.0)

DEFAULT_SIGMA: dict[str, float] = {
    "range": 0.01,
    "range_rate": 0.001,
    "azimuth": 1.0e-4,
    "elevation": 1.0e-4,
}

MADRID = GroundStation("MADRID", 40.4168, -3.7038, 0.65)
CANBERRA = GroundStation("CANBERRA", -35.28, 149.13, 0.58)
NAIROBI = GroundStation("NAIROBI", -1.29, 36.82, 1.6)
STATIONS: tuple[GroundStation, ...] = (MADRID, CANBERRA, NAIROBI)


def circular_state(radius_km: float = 7000.0) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Equatorial circular orbit at ``radius_km``."""
    return (radius_km, 0.0, 0.0), (0.0, math.sqrt(EARTH_MU_KM3_S2 / radius_km), 0.0)


def eccentric_state() -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Elliptical orbit with perigee at 7000 km and speed 8.5 km/s."""
    return (7000.0, 0.0, 0.0), (0.0, 8.5, 0.0)


def inclined_state(
    inclination_deg: float = 51.6, radius_km: float = 7000.0
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Circular orbit inclined about the x-axis."""
    angle = math.radians(inclination_deg)
    speed = math.sqrt(EARTH_MU_KM3_S2 / radius_km)
    return (radius_km, 0.0, 0.0), (0.0, speed * math.cos(angle), speed * math.sin(angle))


def truth_state(
    position: tuple[float, ...],
    velocity: tuple[float, ...],
    offset_seconds: float,
    reference_epoch: Time = REFERENCE_EPOCH,
) -> FramedState:
    """Propagate the truth state two-body to ``reference_epoch + offset``."""
    result = propagate_two_body(position, velocity, offset_seconds)
    return FramedState(
        state=StateVector(*result.state.position, *result.state.velocity),
        frame="GCRS",
        epoch=reference_epoch + TimeDelta(offset_seconds, format="sec"),
        model="two-body",
        provenance="synthetic truth",
    )


def station_state_gcrs(station: GroundStation, epoch: Time) -> FramedState:
    """Station inertial state in GCRS, from a zero-velocity ITRS state."""
    return itrs_to_gcrs(
        FramedState(
            state=StateVector(*station.itrs_position_km(), 0.0, 0.0, 0.0),
            frame="ITRS",
            epoch=epoch,
            model="geometry",
        )
    )


def independent_measurement(state: FramedState, station: GroundStation) -> dict[str, float]:
    """Geometry via GCRS line of sight and the mission ENU basis."""
    station_state = station_state_gcrs(station, state.epoch)
    los = np.asarray(state.position) - np.asarray(station_state.position)
    relative_velocity = np.asarray(state.velocity) - np.asarray(station_state.velocity)
    slant_range = float(np.linalg.norm(los))
    range_rate = float(-np.dot(los, relative_velocity) / slant_range)

    itrs = gcrs_to_itrs(state)
    los_itrs = np.asarray(itrs.position) - np.asarray(station.itrs_position_km())
    east, north, up = enu_unit_vectors(station)
    east_component = float(np.dot(east, los_itrs))
    north_component = float(np.dot(north, los_itrs))
    up_component = float(np.dot(up, los_itrs))
    azimuth = math.atan2(east_component, north_component) % (2.0 * math.pi)
    elevation = math.atan2(up_component, math.hypot(east_component, north_component))
    return {
        "range": slant_range,
        "range_rate": range_rate,
        "azimuth": azimuth,
        "elevation": elevation,
    }


def make_observations(
    position: tuple[float, ...],
    velocity: tuple[float, ...],
    *,
    offsets: Iterable[float] = DEFAULT_OFFSETS,
    stations: Iterable[GroundStation] = STATIONS,
    measurement_types: Iterable[str] = ALL_TYPES,
    sigma: dict[str, float] | None = None,
    noise_rng: np.random.Generator | None = None,
    reference_epoch: Time = REFERENCE_EPOCH,
) -> list[Observation]:
    """Build synthetic observations from a truth state."""
    deviations = DEFAULT_SIGMA if sigma is None else sigma
    observations: list[Observation] = []
    for offset in offsets:
        state = truth_state(position, velocity, offset, reference_epoch)
        values = {
            station.station_id: independent_measurement(state, station) for station in stations
        }
        for station in stations:
            for kind in measurement_types:
                value = values[station.station_id][kind]
                if noise_rng is not None:
                    value += float(noise_rng.normal(0.0, deviations[kind]))
                    if kind == "azimuth":
                        value %= 2.0 * math.pi
                observations.append(
                    Observation(
                        observation_id=f"{station.station_id}-{offset:+.0f}-{kind}",
                        epoch=state.epoch,
                        station=station,
                        measurement_type=kind,
                        value=value,
                        sigma=deviations[kind],
                        provenance="synthetic",
                    )
                )
    return observations


def initial_guess(
    position: tuple[float, ...],
    velocity: tuple[float, ...],
    *,
    delta_position_km: tuple[float, float, float] = (5.0, -3.0, 2.0),
    delta_velocity_km_s: tuple[float, float, float] = (0.002, -0.001, 0.001),
    reference_epoch: Time = REFERENCE_EPOCH,
) -> FramedState:
    """Perturbed initial state at the reference epoch."""
    return FramedState(
        state=StateVector(
            position[0] + delta_position_km[0],
            position[1] + delta_position_km[1],
            position[2] + delta_position_km[2],
            velocity[0] + delta_velocity_km_s[0],
            velocity[1] + delta_velocity_km_s[1],
            velocity[2] + delta_velocity_km_s[2],
        ),
        frame="GCRS",
        epoch=reference_epoch,
        model="initial-guess",
        provenance="perturbed synthetic initial guess",
    )
