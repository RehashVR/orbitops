"""OrbitOps Model Context Protocol (MCP) server.

Exposes the four OrbitOps engineering workflows as MCP tools:

- ``mission_analyze`` — satellite mission analysis
- ``maneuver_design`` — impulsive transfer design
- ``orbit_estimate`` — orbit determination (batch, EKF, UKF)
- ``orbit_smooth`` — RTS smoothing (EKF, UKF)

The server uses stdio transport and delegates all computational logic to
the shared service layer in :mod:`orbitops.cli.services`. No aerospace
calculations are performed inside this adapter.
"""

from __future__ import annotations

import asyncio
from typing import Any

from mcp.server.mcpserver import MCPServer

from .. import __version__ as _orbitops_version
from ..cli.services import (
    run_maneuver_design,
    run_mission_analysis,
    run_orbit_estimate,
    run_orbit_smooth,
)
from .schemas import (
    ManeuverDesignInput,
    MissionAnalyzeInput,
    OrbitEstimateInput,
    OrbitSmoothInput,
    to_tool_error,
    to_tool_output,
)

__all__ = ["main", "server"]


server = MCPServer(
    name="orbitops-mcp",
    title="OrbitOps MCP Server",
    description=(
        "Exposes OrbitOps deterministic astrodynamics and mission-analysis "
        "workflows as MCP tools. Use stdio transport."
    ),
    version=_orbitops_version,
    instructions=(
        "Call one of the four tools (mission_analyze, maneuver_design, "
        "orbit_estimate, orbit_smooth) with a JSON configuration matching "
        "the tool's input schema. All positions are in km, velocities in "
        "km/s, epochs in ISO 8601 UTC, and angles in degrees or radians as "
        "documented per field."
    ),
)


def _to_service_config(model: Any) -> dict[str, Any]:
    """Convert a pydantic input model to a service-layer config dict.

    Flattens the :class:`CovarianceInput`` wrapper (``{"matrix": [...]}``)
    into a plain list of lists, and flattens :class:`FramedStateInput``
    (``{"state": {...}, "frame": ...}``) into ``{"x": ..., "frame": ...}``,
    matching what the service layer expects.
    """
    config = model.model_dump(exclude_none=True)
    for key in ("initial_covariance",):
        if key in config and isinstance(config[key], dict) and "matrix" in config[key]:
            config[key] = config[key]["matrix"]
    for key in ("initial_state", "state"):
        if key in config and isinstance(config[key], dict) and "state" in config[key]:
            inner = config[key].pop("state")
            config[key] = {**inner, **config[key]}
    return config


def _ensure_serializable(data: Any) -> Any:
    """Recursively convert data to JSON-serializable form.

    Uses the same :func:`_json_default` handler as the CLI so that
    ``astropy.time.Time``, ``numpy.ndarray``, and other domain objects are
    converted to JSON-compatible primitives before the MCP server attempts
    pydantic-based output serialization.
    """

    import json

    from ..cli.main import _json_default

    return json.loads(json.dumps(data, default=_json_default))


# ---------------------------------------------------------------------------
# Tool: mission_analyze
# ---------------------------------------------------------------------------


@server.tool(
    name="mission_analyze",
    description=(
        "Run satellite mission analysis from a TLE or initial orbital state. "
        "Supports orbital propagation, ground-track generation, ground-station "
        "access analysis, eclipse prediction, and orbital-event detection. "
        "Only analyses listed in 'analyses' are executed."
    ),
)
async def mission_analyze(input: MissionAnalyzeInput) -> dict[str, Any]:
    """Analyze a satellite mission from TLE or state input."""
    try:
        config = _to_service_config(input)
        result = run_mission_analysis(config)
        return to_tool_output(_ensure_serializable(result))
    except Exception as exc:  # noqa: BLE001 — report as MCP error
        return to_tool_error(str(exc))


# ---------------------------------------------------------------------------
# Tool: maneuver_design
# ---------------------------------------------------------------------------


@server.tool(
    name="maneuver_design",
    description=(
        "Design impulsive orbital transfers and compute delta-v/propellant "
        "budgets. Supports Hohmann, bi-elliptic, plane change, combined "
        "plane change, Lambert targeting, and maneuver-sequence execution."
    ),
)
async def maneuver_design(input: ManeuverDesignInput) -> dict[str, Any]:
    """Design orbital maneuvers from configuration."""
    try:
        config = _to_service_config(input)
        result = run_maneuver_design(config)
        return to_tool_output(_ensure_serializable(result))
    except Exception as exc:  # noqa: BLE001 — report as MCP error
        return to_tool_error(str(exc))


# ---------------------------------------------------------------------------
# Tool: orbit_estimate
# ---------------------------------------------------------------------------


@server.tool(
    name="orbit_estimate",
    description=(
        "Run orbit determination from ground-station observations. Supports "
        "batch weighted least squares, sequential EKF, and sequential UKF "
        "estimation. Returns the estimated state, covariance, residuals, "
        "diagnostics, and provenance."
    ),
)
async def orbit_estimate(input: OrbitEstimateInput) -> dict[str, Any]:
    """Estimate orbit from observations."""
    try:
        config = _to_service_config(input)
        result = run_orbit_estimate(config)
        return to_tool_output(_ensure_serializable(result))
    except Exception as exc:  # noqa: BLE001 — report as MCP error
        return to_tool_error(str(exc))


# ---------------------------------------------------------------------------
# Tool: orbit_smooth
# ---------------------------------------------------------------------------


@server.tool(
    name="orbit_smooth",
    description=(
        "Run Rauch-Tung-Striebel fixed-interval smoothing on EKF or UKF "
        "filter history. Returns smoothed states, covariances, and available "
        "cross-covariance information. Validates filter-history compatibility."
    ),
)
async def orbit_smooth(input: OrbitSmoothInput) -> dict[str, Any]:
    """Smooth filter history with RTS."""
    try:
        config = _to_service_config(input)
        result = run_orbit_smooth(config)
        return to_tool_output(_ensure_serializable(result))
    except Exception as exc:  # noqa: BLE001 — report as MCP error
        return to_tool_error(str(exc))


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    """Run the MCP server on stdio transport."""
    asyncio.run(server.run_stdio_async())


if __name__ == "__main__":
    main()
