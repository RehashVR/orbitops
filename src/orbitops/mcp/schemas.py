"""Input/output schemas for OrbitOps MCP tools.

Defines :class:`pydantic.BaseModel` subclasses that describe the exact
input contract for each MCP tool. These models are used by the MCP server
to generate JSON schemas and validate incoming arguments before delegating
to the shared service layer in :mod:`orbitops.cli.services`.

All models use explicit field types, required-field markers, and docstrings
so that an MCP client can render a useful input form for an AI agent.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

# ---------------------------------------------------------------------------
# Shared sub-models
# ---------------------------------------------------------------------------


class CartesianState(BaseModel):
    """Cartesian state vector in km and km/s."""

    model_config = ConfigDict(strict=True)

    x: float = Field(..., description="X position [km]")
    y: float = Field(..., description="Y position [km]")
    z: float = Field(..., description="Z position [km]")
    vx: float = Field(..., description="X velocity [km/s]")
    vy: float = Field(..., description="Y velocity [km/s]")
    vz: float = Field(..., description="Z velocity [km/s]")


class FramedStateInput(BaseModel):
    """Initial orbital state with frame and epoch metadata."""

    model_config = ConfigDict(strict=True)

    state: CartesianState = Field(..., description="Cartesian state vector")
    frame: str = Field(
        default="GCRS",
        description="Reference frame: 'GCRS' or 'TEME'",
    )
    epoch: str = Field(
        ...,
        description="State epoch (ISO 8601, e.g. '2026-06-01T00:00:00')",
    )
    model: str = Field(
        default="two-body",
        description="Propagation model label (e.g. 'two-body')",
    )
    provenance: str = Field(
        default="mcp",
        description="Provenance string for the input state",
    )


class GroundStationInput(BaseModel):
    """Ground station definition for access analysis."""

    model_config = ConfigDict(strict=True)

    name: str = Field(default="STATION", description="Station identifier")
    latitude_deg: float = Field(..., description="Geodetic latitude [deg, north positive]")
    longitude_deg: float = Field(..., description="Geodetic longitude [deg, east positive]")
    altitude_km: float = Field(default=0.0, description="Height above WGS-84 ellipsoid [km]")
    min_elevation_deg: float = Field(default=10.0, description="Elevation mask [deg]")


class TLEInput(BaseModel):
    """Two-line element set input."""

    model_config = ConfigDict(strict=True)

    line1: str = Field(..., description="TLE line 1")
    line2: str = Field(..., description="TLE line 2")


class ObservationInput(BaseModel):
    """A single ground-station observation."""

    model_config = ConfigDict(strict=True)

    observation_id: str = Field(..., description="Unique observation identifier")
    station: str | GroundStationInput = Field(
        ...,
        description="Station name ('MADRID', 'CANBERRA', 'NAIROBI') or full station definition",
    )
    epoch: str = Field(..., description="Observation epoch (ISO 8601, e.g. '2026-06-01T00:00:00')")
    measurement_type: str = Field(
        ...,
        description="Measurement type: 'range', 'range_rate', 'azimuth', or 'elevation'",
    )
    value: float = Field(..., description="Observed value")
    sigma: float = Field(
        ...,
        description="Measurement standard deviation",
        gt=0,
    )


class CovarianceInput(BaseModel):
    """6x6 initial covariance matrix."""

    model_config = ConfigDict(strict=True)

    matrix: list[list[float]] = Field(
        ...,
        description="6x6 covariance matrix [km^2, km^2/s, km^2/s^2]",
    )

    @model_validator(mode="after")
    def _check_shape(self) -> "CovarianceInput":
        if len(self.matrix) != 6 or any(len(row) != 6 for row in self.matrix):
            raise ValueError("Covariance must be a 6x6 matrix")
        return self


# ---------------------------------------------------------------------------
# Tool input models
# ---------------------------------------------------------------------------


class MissionAnalyzeInput(BaseModel):
    """Input for ``mission_analyze`` tool."""

    model_config = ConfigDict(strict=True)

    tle: TLEInput | None = Field(
        default=None,
        description="TLE element set. Mutually exclusive with ``state``.",
    )
    state: FramedStateInput | None = Field(
        default=None,
        description="Initial orbital state. Mutually exclusive with ``tle``.",
    )
    start_epoch: str = Field(
        ...,
        description="Analysis start epoch (ISO 8601, UTC)",
    )
    end_epoch: str = Field(
        ...,
        description="Analysis end epoch (ISO 8601, UTC)",
    )
    sample_interval_seconds: float = Field(
        default=60.0,
        description="Sampling cadence in seconds (default: 60.0)",
        gt=0,
    )
    event_tolerance_seconds: float = Field(
        default=1e-3,
        description="Event refinement tolerance in seconds (default: 1e-3)",
        gt=0,
    )
    detection_resolution_seconds: float | None = Field(
        default=None,
        description="Shortest guaranteed detectable pass in seconds (default: sample interval)",
        gt=0,
    )
    analyses: list[Literal["ground_track", "access", "eclipse", "events"]] | None = Field(
        default=None,
        description="Subset of analyses to run (default: all four)",
    )
    station: GroundStationInput | None = Field(
        default=None,
        description="Ground station for access analysis. Required if 'access' is in analyses.",
    )

    @model_validator(mode="after")
    def _check_exclusive(self) -> "MissionAnalyzeInput":
        if self.tle is None and self.state is None:
            raise ValueError("Either 'tle' or 'state' must be provided")
        if self.tle is not None and self.state is not None:
            raise ValueError("Provide either 'tle' or 'state', not both")
        if "access" in (self.analyses or []) and self.station is None:
            raise ValueError("'station' is required when 'access' analysis is requested")
        return self


class ManeuverDesignInput(BaseModel):
    """Input for ``maneuver_design`` tool."""

    model_config = ConfigDict(strict=True)

    transfer_type: Literal[
        "hohmann",
        "bi_elliptic",
        "plane_change",
        "combined",
        "lambert",
        "sequence",
    ] = Field(default="hohmann", description="Type of transfer to design")
    mu_km3_s2: float = Field(
        default=398600.4418,
        description="Earth gravitational parameter [km^3/s^2]",
        gt=0,
    )
    radius_initial_km: float | None = Field(
        default=None,
        description="Initial orbit radius [km] (hohmann, bi_elliptic)",
        gt=0,
    )
    radius_final_km: float | None = Field(
        default=None,
        description="Final orbit radius [km] (hohmann, bi_elliptic)",
        gt=0,
    )
    radius_intermediate_km: float | None = Field(
        default=None,
        description="Intermediate orbit radius [km] (bi_elliptic)",
        gt=0,
    )
    radius_km: float | None = Field(
        default=None,
        description="Orbit radius [km] (plane_change)",
        gt=0,
    )
    inclination_change_rad: float | None = Field(
        default=None,
        description="Inclination change [rad] (plane_change, combined)",
    )
    r1: list[float] | None = Field(
        default=None,
        description="Departure position vector [km] (lambert)",
    )
    r2: list[float] | None = Field(
        default=None,
        description="Arrival position vector [km] (lambert)",
    )
    tof_seconds: float | None = Field(
        default=None,
        description="Time of flight [s] (lambert)",
        gt=0,
    )
    short: bool = Field(
        default=True,
        description="Short-way vs long-way Lambert solution",
    )
    initial_state: FramedStateInput | None = Field(
        default=None,
        description="Initial state (sequence)",
    )
    maneuvers: list[dict[str, Any]] | None = Field(
        default=None,
        description="Maneuver list (sequence). Each entry needs 'delta_v_km_s' and 'epoch'.",
    )
    final_epoch: str | None = Field(
        default=None,
        description="Final epoch for sequence execution (ISO 8601)",
    )
    initial_epoch: str | None = Field(
        default=None,
        description="Initial epoch for sequence execution (ISO 8601)",
    )
    coast_model: str = Field(
        default="two_body",
        description="Coast propagation model (sequence)",
    )
    propellant_model: bool = Field(
        default=False,
        description="Enable propellant estimation (sequence)",
    )
    dry_mass_limit_kg: float | None = Field(
        default=None,
        description="Dry mass limit [kg] (sequence)",
        gt=0,
    )
    initial_mass_kg: float = Field(
        default=1000.0,
        description="Initial spacecraft mass [kg] (sequence)",
        gt=0,
    )
    force_models: list[Any] | None = Field(
        default=None,
        description="Force model configuration (sequence)",
    )

    @model_validator(mode="after")
    def _check_transfer_type(self) -> "ManeuverDesignInput":
        tt = self.transfer_type
        if tt in ("hohmann", "bi_elliptic"):
            if self.radius_initial_km is None or self.radius_final_km is None:
                raise ValueError(f"'{tt}' requires 'radius_initial_km' and 'radius_final_km'")
            if tt == "bi_elliptic" and self.radius_intermediate_km is None:
                raise ValueError("'bi_elliptic' requires 'radius_intermediate_km'")
        elif tt == "plane_change":
            if self.radius_km is None or self.inclination_change_rad is None:
                raise ValueError("'plane_change' requires 'radius_km' and 'inclination_change_rad'")
        elif tt == "combined":
            if (
                self.radius_initial_km is None
                or self.radius_final_km is None
                or self.inclination_change_rad is None
            ):
                raise ValueError(
                    "'combined' requires 'radius_initial_km', 'radius_final_km', and 'inclination_change_rad'"
                )
        elif tt == "lambert":
            if self.r1 is None or self.r2 is None or self.tof_seconds is None:
                raise ValueError("'lambert' requires 'r1', 'r2', and 'tof_seconds'")
        elif tt == "sequence":
            if (
                self.initial_state is None
                or self.maneuvers is None
                or self.final_epoch is None
                or self.initial_epoch is None
            ):
                raise ValueError(
                    "'sequence' requires 'initial_state', 'maneuvers', 'initial_epoch', and 'final_epoch'"
                )
        return self


class OrbitEstimateInput(BaseModel):
    """Input for ``orbit_estimate`` tool."""

    model_config = ConfigDict(strict=True)

    method: Literal["batch", "ekf", "ukf"] = Field(
        default="batch",
        description="Estimation method: 'batch', 'ekf', or 'ukf'",
    )
    observations: list[ObservationInput] = Field(
        ...,
        description="List of ground-station observations",
    )
    initial_state: FramedStateInput = Field(
        ...,
        description="Initial state estimate",
    )
    reference_epoch: str | None = Field(
        default=None,
        description="Reference epoch for batch estimation (ISO 8601)",
    )
    initial_epoch: str | None = Field(
        default=None,
        description="Initial epoch for EKF/UKF estimation (ISO 8601)",
    )
    initial_covariance: CovarianceInput = Field(
        ...,
        description="Initial 6x6 covariance matrix",
    )
    propagator: Literal["two_body", "dop853"] = Field(
        default="two_body",
        description="Propagation backend",
    )
    measurement_noise: dict[str, Any] | None = Field(
        default=None,
        description="Measurement noise configuration",
    )
    process_noise: dict[str, Any] | None = Field(
        default=None,
        description="Process noise configuration (e.g. {'Qa': value})",
    )
    force_models: list[Any] | None = Field(
        default=None,
        description="Force model list (dop853)",
    )
    alpha: float = Field(
        default=1.0,
        description="UKF alpha parameter",
        gt=0,
    )
    beta: float = Field(
        default=2.0,
        description="UKF beta parameter",
    )
    kappa: float = Field(
        default=0.0,
        description="UKF kappa parameter",
    )

    @model_validator(mode="after")
    def _check_method_requirements(self) -> "OrbitEstimateInput":
        if self.method == "batch" and self.reference_epoch is None:
            raise ValueError("'batch' method requires 'reference_epoch'")
        return self


class OrbitSmoothInput(BaseModel):
    """Input for ``orbit_smooth`` tool."""

    model_config = ConfigDict(strict=True)

    estimator_type: Literal["ekf", "ukf"] = Field(
        default="ekf",
        description="Filter type whose history to smooth: 'ekf' or 'ukf'",
    )
    observations: list[ObservationInput] = Field(
        ...,
        description="List of ground-station observations",
    )
    initial_state: FramedStateInput = Field(
        ...,
        description="Initial state estimate",
    )
    initial_epoch: str | None = Field(
        default=None,
        description="Initial epoch for filtering (ISO 8601)",
    )
    initial_covariance: CovarianceInput = Field(
        ...,
        description="Initial 6x6 covariance matrix",
    )
    propagator: Literal["two_body", "dop853"] = Field(
        default="two_body",
        description="Propagation backend",
    )
    measurement_noise: dict[str, Any] | None = Field(
        default=None,
        description="Measurement noise configuration",
    )
    process_noise: dict[str, Any] | None = Field(
        default=None,
        description="Process noise configuration (e.g. {'Qa': value})",
    )
    force_models: list[Any] | None = Field(
        default=None,
        description="Force model list (dop853)",
    )
    alpha: float = Field(
        default=1.0,
        description="UKF alpha parameter",
        gt=0,
    )
    beta: float = Field(
        default=2.0,
        description="UKF beta parameter",
    )
    kappa: float = Field(
        default=0.0,
        description="UKF kappa parameter",
    )


# ---------------------------------------------------------------------------
# Output wrapper helpers
# ---------------------------------------------------------------------------


def to_tool_output(data: dict[str, Any]) -> dict[str, Any]:
    """Wrap a service-layer result dict as an MCP tool output.

    Ensures the top-level structure is consistent across tools and that the
    result is JSON-serializable.
    """
    return {
        "ok": True,
        "result": data,
    }


def to_tool_error(message: str) -> dict[str, Any]:
    """Wrap an error message as an MCP tool error output."""
    return {
        "ok": False,
        "error": message,
    }
