"""Ground-station observations for batch orbit determination.

An observation binds one scalar measurement to the epoch at which it was
taken, the ground station that made it, and the measurement uncertainty. The
model is deliberately minimal: one record per scalar measurement, so several
measurement types may share an epoch and several stations may contribute to
the same pass.

Units follow ADR-007 and the mission layer:

- ``range``: slant range [km]
- ``range_rate``: closing range rate [km/s], positive when approaching
- ``azimuth``: east of true north [rad], 0=N, 90=E
- ``elevation``: above the geometric horizon [rad]

The epoch is an astropy ``Time``; its scale is preserved and reported rather
than restated, so a record can never claim a scale different from its epoch.

Only independent, zero-mean measurement errors are modelled. Cross-channel
correlation (for example range/range-rate covariance from a single tracking
solution) is not represented and must not be assumed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from astropy.time import Time

from ..mission.ground_station import GroundStation

__all__ = [
    "MEASUREMENT_TYPES",
    "MEASUREMENT_UNITS",
    "Observation",
    "ObservationError",
    "azimuth_difference",
    "measurement_residual",
]

#: Scalar measurement types supported by the batch estimator.
MEASUREMENT_TYPES: tuple[str, ...] = ("range", "range_rate", "azimuth", "elevation")

#: Canonical unit of each measurement type.
MEASUREMENT_UNITS: dict[str, str] = {
    "range": "km",
    "range_rate": "km/s",
    "azimuth": "rad",
    "elevation": "rad",
}

_TWO_PI = 2.0 * math.pi


class ObservationError(ValueError):
    """Raised when an observation record is invalid."""


@dataclass(frozen=True)
class Observation:
    """One scalar ground-station measurement.

    Attributes:
        observation_id: Caller-supplied identifier, unique within a data set.
        epoch: Observation epoch as an astropy ``Time`` (any supported scale).
        station: Ground station that made the measurement.
        measurement_type: One of :data:`MEASUREMENT_TYPES`.
        value: Observed value in the canonical unit of the type.
        sigma: Standard deviation of the measurement, strictly positive, in
            the same unit as ``value``.
        provenance: Optional description of the source of the measurement.
    """

    observation_id: str
    epoch: Time
    station: GroundStation
    measurement_type: str
    value: float
    sigma: float
    provenance: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.observation_id, str) or not self.observation_id.strip():
            raise ObservationError("observation_id must be a non-empty string.")
        if not isinstance(self.epoch, Time):
            raise ObservationError("epoch must be an astropy.time.Time instance.")
        if not self.epoch.isscalar:
            raise ObservationError("epoch must be a scalar astropy Time.")
        if not math.isfinite(float(self.epoch.jd)):
            raise ObservationError("epoch must be finite.")
        if not isinstance(self.station, GroundStation):
            raise ObservationError("station must be an orbitops GroundStation.")
        if self.measurement_type not in MEASUREMENT_TYPES:
            raise ObservationError(
                f"Unknown measurement_type {self.measurement_type!r}. "
                f"Valid types: {', '.join(MEASUREMENT_TYPES)}."
            )
        if not math.isfinite(self.value):
            raise ObservationError("value must be finite.")
        if not math.isfinite(self.sigma) or self.sigma <= 0.0:
            raise ObservationError("sigma must be finite and strictly positive.")

        if self.measurement_type == "range" and self.value <= 0.0:
            raise ObservationError("range observations must be strictly positive.")
        if self.measurement_type == "azimuth" and not (0.0 <= self.value < _TWO_PI):
            raise ObservationError(
                "azimuth observations must lie in [0, 2*pi) rad east of true north."
            )
        if self.measurement_type == "elevation" and not (
            -0.5 * math.pi <= self.value <= 0.5 * math.pi
        ):
            raise ObservationError("elevation observations must lie in [-pi/2, pi/2] rad.")

    @property
    def units(self) -> str:
        """Canonical unit of the measurement type."""
        return MEASUREMENT_UNITS[self.measurement_type]

    @property
    def time_scale(self) -> str:
        """Scale of the observation epoch, preserved from the ``Time`` record."""
        return self.epoch.scale

    def to_dict(self) -> dict[str, object]:
        """Convert to a JSON-compatible dictionary."""
        return {
            "observation_id": self.observation_id,
            "epoch": self.epoch.isot,
            "time_scale": self.time_scale,
            "station_id": self.station.station_id,
            "measurement_type": self.measurement_type,
            "value": float(self.value),
            "sigma": float(self.sigma),
            "units": self.units,
            "provenance": self.provenance,
        }


def azimuth_difference(predicted_rad: float, observed_rad: float) -> float:
    """Predicted minus observed azimuth, wrapped to ``[-pi, pi)``."""
    return (predicted_rad - observed_rad + math.pi) % _TWO_PI - math.pi


def measurement_residual(
    measurement_type: str,
    predicted: float,
    observed: float,
) -> float:
    """Residual in the sense predicted minus observed.

    Azimuth residuals are wrapped across the 0 / 2*pi branch cut; all other
    measurement types are a plain difference.
    """
    if measurement_type == "azimuth":
        return azimuth_difference(predicted, observed)
    return predicted - observed


def validate_observations(observations: object) -> tuple[Observation, ...]:
    """Validate and freeze a non-empty sequence of observations."""
    records = tuple(observations)  # type: ignore[arg-type]
    if not records:
        raise ObservationError("at least one observation is required.")
    for record in records:
        if not isinstance(record, Observation):
            raise ObservationError("observations must contain Observation instances.")
    identifiers = [record.observation_id for record in records]
    if len(set(identifiers)) != len(identifiers):
        raise ObservationError("observation_id values must be unique.")
    return records
