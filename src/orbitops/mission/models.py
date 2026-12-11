"""Result models and provenance for the Mission Analysis Services layer.

Every mission-analysis result carries the information required to reproduce the
calculation: the propagation model, the input reference and epochs, the analysis
interval, time scale and reference frame, sampling configuration, Earth model,
IERS data quality, TLE age, numerical tolerances, assumptions and warnings.

Design notes:
- Unit convention follows ADR-007: position [km], velocity [km/s], time [s],
  gravitational parameter [km^3/s^2], angles [rad] internally with degrees
  converted at the interface.
- No duplicate state representation: results reference `Time` epochs and plain
  tuples rather than introducing a second state vessel.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from astropy.time import Time

from ..core.state import FramedState

# Time scales considered valid for mission analysis.
VALID_TIME_SCALES: tuple[str, ...] = ("utc", "tai", "tt", "ut1")

# Earth models supported by the mission layer.
VALID_EARTH_MODELS: tuple[str, ...] = ("WGS84",)


@dataclass(frozen=True)
class EarthModel:
    """A documented Earth figure model.

    Attributes:
        name: Model identifier, e.g. "WGS84".
        equatorial_radius_km: Semi-major axis [km].
        flattening: Flattening (dimensionless).
        description: Human-readable provenance of the model.
    """

    name: str
    equatorial_radius_km: float
    flattening: float
    description: str

    @property
    def polar_radius_km(self) -> float:
        return self.equatorial_radius_km * (1.0 - self.flattening)


#: WGS-84 is the only Earth model implemented in this phase.
WGS84 = EarthModel(
    name="WGS84",
    equatorial_radius_km=6378.137,
    flattening=1.0 / 298.257223563,
    description="WGS-84 ellipsoid (NIMA TR8350.2): a=6378.137 km, 1/f=298.257223563.",
)


@dataclass(frozen=True)
class MissionProvenance:
    """Everything needed to reproduce a mission-analysis calculation.

    Attributes:
        analysis_id: Identifier of the analysis type (e.g. "ground_track").
        propagation_model: Model that produced the states, e.g. "two-body" or
            "sgp4".
        input_reference: Description of the input (TLE satnum, or a state
            description).
        initial_epoch: Epoch of the input state or TLE.
        tle_epoch: Epoch of the TLE element set when SGP4 is used, else None.
        tle_offset_seconds: Seconds from ``tle_epoch`` to the analysis start,
            or None when SGP4 is not used.
        analysis_start: Analysis interval start.
        analysis_end: Analysis interval end.
        time_scale: Time scale the epochs are expressed in.
        reference_frame: Frame of the geocentric coordinates used by the
            analysis (always "ITRS" for ground-referenced results).
        sampling_interval_seconds: Sampling cadence, or None for continuous
            solvers.
        earth_model: Earth figure model used.
        solar_ephemeris: Solar ephemeris source, or None when unused.
        iers_quality: Data quality of Earth-orientation data used.
        event_tolerance_seconds: Numerical tolerance used to refine event epochs.
        assumptions: Assumptions recorded with the result.
        warnings: Warnings recorded with the result.
        orbitops_version: OrbitOps version that produced the result.
    """

    analysis_id: str
    propagation_model: str
    input_reference: str
    initial_epoch: Time
    analysis_start: Time
    analysis_end: Time
    time_scale: str
    reference_frame: str
    sampling_interval_seconds: float | None = None
    tle_epoch: Time | None = None
    tle_offset_seconds: float | None = None
    earth_model: EarthModel = WGS84
    solar_ephemeris: str | None = None
    iers_quality: str = "unavailable"
    event_tolerance_seconds: float | None = None
    assumptions: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    orbitops_version: str = "1.0.0"

    def __post_init__(self) -> None:
        if self.time_scale not in VALID_TIME_SCALES:
            raise ValueError(
                f"Unknown time scale '{self.time_scale}'. Valid: {', '.join(VALID_TIME_SCALES)}."
            )
        if self.earth_model.name not in VALID_EARTH_MODELS:
            raise ValueError(
                f"Unknown Earth model '{self.earth_model.name}'. "
                f"Valid: {', '.join(VALID_EARTH_MODELS)}."
            )

    def tle_age_days(self) -> float | None:
        """Age of the TLE element set at the analysis start, in days."""
        if self.tle_offset_seconds is None:
            return None
        return self.tle_offset_seconds / 86400.0

    def to_dict(self) -> dict[str, object]:
        """Convert to a JSON-compatible dictionary."""
        return {
            "analysis_id": self.analysis_id,
            "propagation_model": self.propagation_model,
            "input_reference": self.input_reference,
            "initial_epoch": self.initial_epoch.isot,
            "tle_epoch": self.tle_epoch.isot if self.tle_epoch is not None else None,
            "tle_offset_seconds": self.tle_offset_seconds,
            "tle_age_days": self.tle_age_days(),
            "analysis_start": self.analysis_start.isot,
            "analysis_end": self.analysis_end.isot,
            "time_scale": self.time_scale,
            "reference_frame": self.reference_frame,
            "sampling_interval_seconds": self.sampling_interval_seconds,
            "earth_model": self.earth_model.name,
            "solar_ephemeris": self.solar_ephemeris,
            "iers_quality": self.iers_quality,
            "event_tolerance_seconds": self.event_tolerance_seconds,
            "assumptions": list(self.assumptions),
            "warnings": list(self.warnings),
            "orbitops_version": self.orbitops_version,
        }


@dataclass(frozen=True)
class GroundTrackPoint:
    """A single ground-track sample.

    Attributes:
        epoch: Epoch of the sample.
        latitude_deg: Geodetic latitude [deg], north positive.
        longitude_deg: Longitude [deg], normalised to [-180, 180).
        altitude_km: Height above the WGS-84 ellipsoid [km].
        x_itrs_km, y_itrs_km, z_itrs_km: ITRS Cartesian position [km].
    """

    epoch: Time
    latitude_deg: float
    longitude_deg: float
    altitude_km: float
    x_itrs_km: float
    y_itrs_km: float
    z_itrs_km: float


@dataclass(frozen=True)
class GroundTrack:
    """An ordered ground-track result.

    Attributes:
        points: Ground-track samples in time order.
        provenance: Provenance of the analysis.
    """

    points: tuple[GroundTrackPoint, ...]
    provenance: MissionProvenance

    def __post_init__(self) -> None:
        if not self.points:
            raise ValueError("GroundTrack requires at least one point.")

    def to_list(self) -> list[dict[str, object]]:
        """Convert the points to JSON-compatible dictionaries."""
        return [
            {
                "epoch": p.epoch.isot,
                "latitude_deg": p.latitude_deg,
                "longitude_deg": p.longitude_deg,
                "altitude_km": p.altitude_km,
                "x_itrs_km": p.x_itrs_km,
                "y_itrs_km": p.y_itrs_km,
                "z_itrs_km": p.z_itrs_km,
            }
            for p in self.points
        ]


@dataclass(frozen=True)
class TopocentricState:
    """Topocentric geometry of a spacecraft as seen from a ground station.

    Attributes:
        epoch: Epoch of the observation.
        azimuth_deg: Azimuth [deg] east of north, 0=N, 90=E, 180=S, 270=W.
        elevation_deg: Elevation [deg] above the local geometric horizon.
        slant_range_km: Station-to-spacecraft range [km].
        range_rate_km_s: Closing rate [km/s], positive when approaching.
    """

    epoch: Time
    azimuth_deg: float
    elevation_deg: float
    slant_range_km: float
    range_rate_km_s: float


@dataclass(frozen=True)
class AccessWindow:
    """One acquisition-to-loss pass over a ground station.

    Attributes:
        station_id: Identifier of the ground station.
        aos: Acquisition of Signal epoch.
        los: Loss of Signal epoch.
        max_elevation_epoch: Epoch of maximum elevation.
        max_elevation_deg: Maximum elevation angle [deg].
        max_elevation_slant_range_km: Slant range at maximum elevation [km].
        azimuth_at_aos_deg: Azimuth at acquisition [deg].
        azimuth_at_los_deg: Azimuth at loss [deg].
        duration_seconds: Pass duration [s].
    """

    station_id: str
    aos: Time
    los: Time
    max_elevation_epoch: Time
    max_elevation_deg: float
    max_elevation_slant_range_km: float
    azimuth_at_aos_deg: float
    azimuth_at_los_deg: float
    duration_seconds: float

    def to_dict(self) -> dict[str, object]:
        return {
            "station_id": self.station_id,
            "aos": self.aos.isot,
            "los": self.los.isot,
            "max_elevation_epoch": self.max_elevation_epoch.isot,
            "max_elevation_deg": self.max_elevation_deg,
            "max_elevation_slant_range_km": self.max_elevation_slant_range_km,
            "azimuth_at_aos_deg": self.azimuth_at_aos_deg,
            "azimuth_at_los_deg": self.azimuth_at_los_deg,
            "duration_seconds": self.duration_seconds,
        }


@dataclass(frozen=True)
class AccessWindows:
    """A complete access-window analysis for one station.

    Attributes:
        station_id: Station identifier.
        windows: Access windows in time order.
        provenance: Provenance of the analysis.
        detection_resolution_seconds: Temporal resolution used to decide that a
            pass is absent [s]. Intervals whose endpoints are both below the
            mask are subdivided to this width before being declared pass-free.
        observed_elevation_rate_deg_s: Largest |d(elevation)/dt| observed while
            scanning [deg/s]. Reported as a diagnostic only; the detection
            guarantee below does not depend on it.
        shortest_detectable_pass_seconds: Shortest pass duration the analysis
            guarantees to detect. By construction this equals the detection
            resolution [s], because after recursive refinement every leaf
            interval is at most that wide.
    """

    station_id: str
    windows: tuple[AccessWindow, ...]
    provenance: MissionProvenance
    detection_resolution_seconds: float = 0.0
    observed_elevation_rate_deg_s: float = 0.0
    shortest_detectable_pass_seconds: float = float("inf")

    def to_dict(self) -> dict[str, object]:
        shortest = self.shortest_detectable_pass_seconds
        return {
            "station_id": self.station_id,
            "windows": [w.to_dict() for w in self.windows],
            "provenance": self.provenance.to_dict(),
            "detection": {
                "resolution_seconds": self.detection_resolution_seconds,
                "observed_elevation_rate_deg_s": self.observed_elevation_rate_deg_s,
                "shortest_detectable_pass_seconds": (
                    None if not math.isfinite(shortest) else shortest
                ),
            },
        }


# Shadow regimes, ordered by increasing obstruction.
SUNLIT = "sunlit"
PENUMBRA = "penumbra"
UMBRA = "umbra"
VALID_SHADOW_REGIMES: tuple[str, ...] = (SUNLIT, PENUMBRA, UMBRA)


@dataclass(frozen=True)
class ShadowInterval:
    """A continuous interval in one shadow regime.

    Attributes:
        regime: One of "sunlit", "penumbra", "umbra".
        start: Interval start epoch (inclusive).
        end: Interval end epoch (exclusive).
        duration_seconds: Interval duration [s].
    """

    regime: str
    start: Time
    end: Time
    duration_seconds: float

    def to_dict(self) -> dict[str, object]:
        return {
            "regime": self.regime,
            "start": self.start.isot,
            "end": self.end.isot,
            "duration_seconds": self.duration_seconds,
        }


@dataclass(frozen=True)
class EclipseAnalysis:
    """A complete eclipse analysis.

    Attributes:
        intervals: Shadow intervals in time order.
        eclipse_count: Number of penumbra-ingress events (i.e. eclipses).
        penumbra_seconds: Total penumbral duration [s].
        umbra_seconds: Total umbral duration [s].
        provenance: Provenance of the analysis.
    """

    intervals: tuple[ShadowInterval, ...]
    eclipse_count: int
    penumbra_seconds: float
    umbra_seconds: float
    provenance: MissionProvenance

    def to_dict(self) -> dict[str, object]:
        return {
            "intervals": [i.to_dict() for i in self.intervals],
            "eclipse_count": self.eclipse_count,
            "penumbra_seconds": self.penumbra_seconds,
            "umbra_seconds": self.umbra_seconds,
            "provenance": self.provenance.to_dict(),
        }


@dataclass(frozen=True)
class OrbitalEvent:
    """A detected orbital event.

    Attributes:
        kind: Event kind: "ascending_node", "descending_node", "perigee" or
            "apogee".
        epoch: Epoch of the event.
        position: Position vector in the analysis frame [km]. For a node this
            vector has zero z by construction, because the node is defined on
            *that frame's* equator (TEME for TLE analyses, ITRS for typical
            state analyses). A node in one frame is not a node in another.
        velocity: Velocity vector in the analysis frame [km/s]. For a node,
            ``vz`` carries the ascending/descending sense.
        event_value: Value of the scalar event function at the event (should be
            ~0 for node crossings and radial turning points).

    The frame in which the vectors and the equator are expressed is recorded on
    the enclosing result's ``OrbitalEvents.provenance.reference_frame``.
    """

    kind: str
    epoch: Time
    position: tuple[float, float, float]
    velocity: tuple[float, float, float]
    event_value: float

    def radius_km(self) -> float:
        """Distance from the central body at the event [km]."""
        import math

        return math.sqrt(sum(c * c for c in self.position))

    def to_dict(self) -> dict[str, object]:
        return {
            "kind": self.kind,
            "epoch": self.epoch.isot,
            "position": list(self.position),
            "velocity": list(self.velocity),
            "event_value": self.event_value,
        }


@dataclass(frozen=True)
class OrbitalEvents:
    """A complete orbital-event detection result.

    Attributes:
        events: Detected events in time order.
        provenance: Provenance of the analysis.
    """

    events: tuple[OrbitalEvent, ...]
    provenance: MissionProvenance

    def by_kind(self, kind: str) -> tuple[OrbitalEvent, ...]:
        """Return the events of a given kind, in time order."""
        return tuple(e for e in self.events if e.kind == kind)

    def to_dict(self) -> dict[str, object]:
        return {
            "events": [e.to_dict() for e in self.events],
            "provenance": self.provenance.to_dict(),
        }


VALID_EVENT_KINDS: tuple[str, ...] = (
    "ascending_node",
    "descending_node",
    "perigee",
    "apogee",
)


@dataclass(frozen=True)
class _AnalysisInput:
    """Normalised analysis input shared by all mission services.

    Attributes:
        states: Sampled propagated states in the analysis frame, in time order.
        epochs: Epochs matching ``states``.
        model: Propagation model that produced the states.
        input_reference: Human-readable description of the input.
        initial_epoch: Epoch of the input state or TLE.
        tle_epoch: TLE epoch when SGP4 is used, else None.
        tle_offset_seconds: Seconds from TLE epoch to analysis start, else None.
        iers_quality: Data quality of Earth-orientation data used.
        provenance_notes: Notes accumulated while building the input.
    """

    states: tuple[FramedState, ...]
    epochs: tuple[Time, ...]
    model: str
    input_reference: str
    initial_epoch: Time
    tle_epoch: Time | None = None
    tle_offset_seconds: float | None = None
    iers_quality: str = "unavailable"
    provenance_notes: tuple[str, ...] = field(default_factory=tuple)
