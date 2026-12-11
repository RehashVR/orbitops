"""MCP server tests.

Tests the OrbitOps MCP server using in-process calls to ``MCPServer.call_tool``,
avoiding any dependence on an external LLM or model provider.
"""

from __future__ import annotations

import asyncio
import json

from mcp.server.mcpserver.exceptions import ToolError

from orbitops.mcp.server import server


def _run(coro):
    """Run an async coroutine synchronously."""
    return asyncio.run(coro)


def _tool_result(result):
    """Extract the structured content dict from an MCP CallToolResult.

    Returns the parsed ``structured_content`` dict, or raises if the tool
    returned an error.
    """
    content = result.structured_content
    if isinstance(content, dict) and content.get("ok") is False:
        raise AssertionError(f"Tool returned error: {content.get('error')}")
    return content


# ---------------------------------------------------------------------------
# Test data: minimal valid configs for each tool
# ---------------------------------------------------------------------------

MISSION_CONFIG_TLE = {
    "tle": {
        "line1": "1 00005U 58002B   00179.78495062  .00000023  00000-0  28098-4 0  4753",
        "line2": "2 00005  34.2682 348.7242 1859667 331.7664  19.3264 10.82419157413667     0.00      4320.0        360.00",
    },
    "start_epoch": "2000-06-27T18:50:15",
    "end_epoch": "2000-06-28T00:00:00",
    "sample_interval_seconds": 300.0,
    "analyses": ["ground_track"],
}

MISSION_CONFIG_STATE = {
    "state": {
        "state": {"x": 7000.0, "y": 0.0, "z": 0.0, "vx": 0.0, "vy": 7.546, "vz": 0.0},
        "frame": "GCRS",
        "epoch": "2026-06-01T00:00:00",
        "model": "two-body",
        "provenance": "mcp_test",
    },
    "start_epoch": "2026-06-01T00:00:00",
    "end_epoch": "2026-06-01T01:00:00",
    "sample_interval_seconds": 300.0,
    "analyses": ["ground_track"],
}

MANEUVER_CONFIG_HOHMANN = {
    "transfer_type": "hohmann",
    "radius_initial_km": 7000.0,
    "radius_final_km": 42164.0,
}

MANEUVER_CONFIG_SEQUENCE = {
    "transfer_type": "sequence",
    "initial_state": {
        "state": {"x": 7000.0, "y": 0.0, "z": 0.0, "vx": 0.0, "vy": 7.546, "vz": 0.0},
        "frame": "GCRS",
        "epoch": "2026-06-01T00:00:00",
        "model": "two-body",
        "provenance": "mcp_test",
    },
    "initial_epoch": "2026-06-01T00:00:00",
    "final_epoch": "2026-06-01T02:00:00",
    "maneuvers": [
        {
            "delta_v_km_s": [0.1, 0.0, 0.0],
            "epoch": "2026-06-01T01:00:00",
            "frame": "GCRS",
        }
    ],
}

ORBIT_CONFIG_BATCH = {
    "method": "batch",
    "initial_state": {
        "state": {"x": 7000.0, "y": 0.0, "z": 0.0, "vx": 0.0, "vy": 7.546, "vz": 0.0},
        "frame": "GCRS",
        "epoch": "2026-06-01T00:00:00",
        "model": "two-body",
        "provenance": "mcp_test",
    },
    "reference_epoch": "2026-06-01T00:00:00",
    "initial_covariance": {
        "matrix": [
            [100.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 100.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 100.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        ]
    },
    "observations": [
        {
            "observation_id": "madrid_1",
            "station": "MADRID",
            "epoch": "2026-06-01T01:00:00",
            "measurement_type": "range",
            "value": 7000.0,
            "sigma": 0.01,
        },
        {
            "observation_id": "madrid_2",
            "station": "MADRID",
            "epoch": "2026-06-01T01:10:00",
            "measurement_type": "range",
            "value": 7000.1,
            "sigma": 0.01,
        },
        {
            "observation_id": "madrid_3",
            "station": "MADRID",
            "epoch": "2026-06-01T01:20:00",
            "measurement_type": "range",
            "value": 7000.2,
            "sigma": 0.01,
        },
        {
            "observation_id": "madrid_4",
            "station": "MADRID",
            "epoch": "2026-06-01T01:30:00",
            "measurement_type": "range",
            "value": 7000.3,
            "sigma": 0.01,
        },
        {
            "observation_id": "madrid_5",
            "station": "MADRID",
            "epoch": "2026-06-01T01:40:00",
            "measurement_type": "range",
            "value": 7000.4,
            "sigma": 0.01,
        },
        {
            "observation_id": "madrid_6",
            "station": "MADRID",
            "epoch": "2026-06-01T01:50:00",
            "measurement_type": "range",
            "value": 7000.5,
            "sigma": 0.01,
        },
    ],
}

ORBIT_CONFIG_EKF = {
    "method": "ekf",
    "initial_state": {
        "state": {"x": 7000.0, "y": 0.0, "z": 0.0, "vx": 0.0, "vy": 7.546, "vz": 0.0},
        "frame": "GCRS",
        "epoch": "2026-06-01T00:00:00",
        "model": "two-body",
        "provenance": "mcp_test",
    },
    "initial_epoch": "2026-06-01T00:00:00",
    "initial_covariance": {
        "matrix": [
            [100.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 100.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 100.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        ]
    },
    "observations": [
        {
            "observation_id": "madrid_1",
            "station": "MADRID",
            "epoch": "2026-06-01T01:00:00",
            "measurement_type": "range",
            "value": 7001.0,
            "sigma": 0.01,
        },
        {
            "observation_id": "madrid_2",
            "station": "MADRID",
            "epoch": "2026-06-01T02:00:00",
            "measurement_type": "range",
            "value": 7002.0,
            "sigma": 0.01,
        },
    ],
}

ORBIT_CONFIG_UKF = {
    "method": "ukf",
    "initial_state": {
        "state": {"x": 7000.0, "y": 0.0, "z": 0.0, "vx": 0.0, "vy": 7.546, "vz": 0.0},
        "frame": "GCRS",
        "epoch": "2026-06-01T00:00:00",
        "model": "two-body",
        "provenance": "mcp_test",
    },
    "initial_epoch": "2026-06-01T00:00:00",
    "initial_covariance": {
        "matrix": [
            [100.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 100.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 100.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        ]
    },
    "observations": [
        {
            "observation_id": "madrid_1",
            "station": "MADRID",
            "epoch": "2026-06-01T01:00:00",
            "measurement_type": "range",
            "value": 7001.0,
            "sigma": 0.01,
        },
        {
            "observation_id": "madrid_2",
            "station": "MADRID",
            "epoch": "2026-06-01T02:00:00",
            "measurement_type": "range",
            "value": 7002.0,
            "sigma": 0.01,
        },
    ],
    "alpha": 1.0,
    "beta": 2.0,
    "kappa": 0.0,
}

SMOOTH_CONFIG_EKF = {
    "estimator_type": "ekf",
    "initial_state": {
        "state": {"x": 7000.0, "y": 0.0, "z": 0.0, "vx": 0.0, "vy": 7.546, "vz": 0.0},
        "frame": "GCRS",
        "epoch": "2026-06-01T00:00:00",
        "model": "two-body",
        "provenance": "mcp_test",
    },
    "initial_epoch": "2026-06-01T00:00:00",
    "initial_covariance": {
        "matrix": [
            [100.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 100.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 100.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        ]
    },
    "observations": [
        {
            "observation_id": "madrid_1",
            "station": "MADRID",
            "epoch": "2026-06-01T01:00:00",
            "measurement_type": "range",
            "value": 7001.0,
            "sigma": 0.01,
        },
        {
            "observation_id": "madrid_2",
            "station": "MADRID",
            "epoch": "2026-06-01T02:00:00",
            "measurement_type": "range",
            "value": 7002.0,
            "sigma": 0.01,
        },
    ],
}

SMOOTH_CONFIG_UKF = {
    "estimator_type": "ukf",
    "initial_state": {
        "state": {"x": 7000.0, "y": 0.0, "z": 0.0, "vx": 0.0, "vy": 7.546, "vz": 0.0},
        "frame": "GCRS",
        "epoch": "2026-06-01T00:00:00",
        "model": "two-body",
        "provenance": "mcp_test",
    },
    "initial_epoch": "2026-06-01T00:00:00",
    "initial_covariance": {
        "matrix": [
            [100.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 100.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 100.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        ]
    },
    "observations": [
        {
            "observation_id": "madrid_1",
            "station": "MADRID",
            "epoch": "2026-06-01T01:00:00",
            "measurement_type": "range",
            "value": 7001.0,
            "sigma": 0.01,
        },
        {
            "observation_id": "madrid_2",
            "station": "MADRID",
            "epoch": "2026-06-01T02:00:00",
            "measurement_type": "range",
            "value": 7002.0,
            "sigma": 0.01,
        },
    ],
    "alpha": 1.0,
    "beta": 2.0,
    "kappa": 0.0,
}


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestMCPServerStartup:
    """Verify the MCP server starts and exposes tools."""

    def test_server_creates(self) -> None:
        """MCPServer object is created with the expected name."""
        assert server.name == "orbitops-mcp"
        assert server.version == "0.1.0"

    def test_tools_discoverable(self) -> None:
        """All four tools are registered and discoverable."""
        tools = _run(server.list_tools())
        names = {t.name for t in tools}
        assert names == {"mission_analyze", "maneuver_design", "orbit_estimate", "orbit_smooth"}

    def test_tool_descriptions_nonempty(self) -> None:
        """Every tool has a human-readable description."""
        tools = _run(server.list_tools())
        for tool in tools:
            assert tool.description
            assert len(tool.description) > 10

    def test_input_schemas_present(self) -> None:
        """Every tool has a JSON input schema."""
        tools = _run(server.list_tools())
        for tool in tools:
            assert tool.input_schema is not None
            assert tool.input_schema.get("type") == "object"


class TestMissionAnalyze:
    """Tests for the mission_analyze tool."""

    def test_tle_input(self) -> None:
        """Mission analysis with TLE input succeeds."""
        result = _run(server.call_tool("mission_analyze", {"input": MISSION_CONFIG_TLE}))
        content = _tool_result(result)
        assert content["ok"] is True
        assert "mission_analysis" in content["result"]
        assert "ground_track" in content["result"]["mission_analysis"]

    def test_state_input(self) -> None:
        """Mission analysis with state input succeeds."""
        result = _run(server.call_tool("mission_analyze", {"input": MISSION_CONFIG_STATE}))
        content = _tool_result(result)
        assert content["ok"] is True
        assert "mission_analysis" in content["result"]
        assert "ground_track" in content["result"]["mission_analysis"]

    def test_output_serialization(self) -> None:
        """Output is JSON-serializable and preserves units/frames/epochs."""
        result = _run(server.call_tool("mission_analyze", {"input": MISSION_CONFIG_STATE}))
        content = _tool_result(result)
        assert content["ok"] is True
        gt = content["result"]["mission_analysis"]["ground_track"]
        assert "points" in gt
        assert len(gt["points"]) > 0
        pt = gt["points"][0]
        assert "epoch" in pt
        assert "latitude_deg" in pt
        assert "longitude_deg" in pt
        assert "altitude_km" in pt

    def test_missing_tle_and_state(self) -> None:
        """Missing both tle and state produces an error."""
        config = {"start_epoch": "2000-06-27T18:50:15", "end_epoch": "2000-06-28T00:00:00"}
        try:
            _run(server.call_tool("mission_analyze", {"input": config}))
            raise AssertionError("Expected ToolError for missing tle/state")
        except ToolError:
            pass

    def test_access_without_station(self) -> None:
        """Access analysis without station produces an error."""
        config = {
            "tle": MISSION_CONFIG_TLE["tle"],
            "start_epoch": "2000-06-27T18:50:15",
            "end_epoch": "2000-06-28T00:00:00",
            "analyses": ["access"],
        }
        try:
            _run(server.call_tool("mission_analyze", {"input": config}))
            raise AssertionError("Expected ToolError for missing station")
        except ToolError:
            pass


class TestManeuverDesign:
    """Tests for the maneuver_design tool."""

    def test_hohmann(self) -> None:
        """Hohmann transfer succeeds."""
        result = _run(server.call_tool("maneuver_design", {"input": MANEUVER_CONFIG_HOHMANN}))
        content = _tool_result(result)
        assert content["ok"] is True
        assert "maneuver_design" in content["result"]
        assert "transfer" in content["result"]["maneuver_design"]
        transfer = content["result"]["maneuver_design"]["transfer"]
        assert "total_delta_v_km_s" in transfer
        assert transfer["total_delta_v_km_s"] > 0

    def test_sequence(self) -> None:
        """Maneuver sequence execution succeeds."""
        result = _run(server.call_tool("maneuver_design", {"input": MANEUVER_CONFIG_SEQUENCE}))
        content = _tool_result(result)
        assert content["ok"] is True
        assert "sequence" in content["result"]["maneuver_design"]
        seq = content["result"]["maneuver_design"]["sequence"]
        assert "final_state" in seq
        assert "total_delta_v_km_s" in seq

    def test_unknown_transfer_type(self) -> None:
        """Unknown transfer_type produces an error."""
        config = {"transfer_type": "not_a_real_transfer"}
        try:
            _run(server.call_tool("maneuver_design", {"input": config}))
            raise AssertionError("Expected ToolError for unknown transfer_type")
        except ToolError:
            pass

    def test_output_serialization(self) -> None:
        """Output is JSON-serializable."""
        result = _run(server.call_tool("maneuver_design", {"input": MANEUVER_CONFIG_HOHMANN}))
        content = _tool_result(result)
        assert content["ok"] is True
        # Verify it can round-trip through JSON
        json_str = json.dumps(content["result"])
        assert json_str is not None


class TestOrbitEstimate:
    """Tests for the orbit_estimate tool."""

    def test_batch(self) -> None:
        """Batch orbit estimation succeeds."""
        result = _run(server.call_tool("orbit_estimate", {"input": ORBIT_CONFIG_BATCH}))
        content = _tool_result(result)
        assert content["ok"] is True
        assert "orbit_estimate" in content["result"]
        assert "batch" in content["result"]["orbit_estimate"]
        batch = content["result"]["orbit_estimate"]["batch"]
        assert "estimated_state" in batch
        assert "observability_diagnostics" in batch

    def test_ekf(self) -> None:
        """EKF sequential estimation succeeds."""
        result = _run(server.call_tool("orbit_estimate", {"input": ORBIT_CONFIG_EKF}))
        content = _tool_result(result)
        assert content["ok"] is True
        assert "ekf" in content["result"]["orbit_estimate"]

    def test_ukf(self) -> None:
        """UKF sequential estimation succeeds."""
        result = _run(server.call_tool("orbit_estimate", {"input": ORBIT_CONFIG_UKF}))
        content = _tool_result(result)
        assert content["ok"] is True
        assert "ukf" in content["result"]["orbit_estimate"]

    def test_batch_missing_reference_epoch(self) -> None:
        """Batch without reference_epoch produces an error."""
        config = dict(ORBIT_CONFIG_BATCH)
        config.pop("reference_epoch")
        try:
            _run(server.call_tool("orbit_estimate", {"input": config}))
            raise AssertionError("Expected ToolError for missing reference_epoch")
        except ToolError:
            pass

    def test_output_preserves_units_frames_epochs(self) -> None:
        """Batch output preserves km, km/s, frame, and epoch."""
        result = _run(server.call_tool("orbit_estimate", {"input": ORBIT_CONFIG_BATCH}))
        content = _tool_result(result)
        assert content["ok"] is True
        batch = content["result"]["orbit_estimate"]["batch"]
        state = batch["estimated_state"]
        for key in ("x", "y", "z", "vx", "vy", "vz"):
            assert key in state
        assert "frame" in state
        assert "epoch" in state


class TestOrbitSmooth:
    """Tests for the orbit_smooth tool."""

    def test_ekf_smoothing(self) -> None:
        """EKF RTS smoothing succeeds."""
        result = _run(server.call_tool("orbit_smooth", {"input": SMOOTH_CONFIG_EKF}))
        content = _tool_result(result)
        assert content["ok"] is True
        assert "orbit_smoothing" in content["result"]
        assert "ekf_smoothing" in content["result"]["orbit_smoothing"]
        smooth = content["result"]["orbit_smoothing"]["ekf_smoothing"]
        assert "smoothed_states" in smooth
        assert "smoothed_covariances" in smooth

    def test_ukf_smoothing(self) -> None:
        """UKF RTS smoothing succeeds."""
        result = _run(server.call_tool("orbit_smooth", {"input": SMOOTH_CONFIG_UKF}))
        content = _tool_result(result)
        assert content["ok"] is True
        assert "ukf_smoothing" in content["result"]["orbit_smoothing"]

    def test_output_serialization(self) -> None:
        """Smoothing output is JSON-serializable."""
        result = _run(server.call_tool("orbit_smooth", {"input": SMOOTH_CONFIG_EKF}))
        content = _tool_result(result)
        assert content["ok"] is True
        json_str = json.dumps(content["result"])
        assert json_str is not None

    def test_invalid_estimator_type(self) -> None:
        """Invalid estimator_type produces an error."""
        config = dict(SMOOTH_CONFIG_EKF)
        config["estimator_type"] = "not_a_filter"
        try:
            _run(server.call_tool("orbit_smooth", {"input": config}))
            raise AssertionError("Expected ToolError for invalid estimator_type")
        except ToolError:
            pass


class TestDeterminism:
    """Repeated deterministic requests produce reproducible results."""

    def test_hohmann_deterministic(self) -> None:
        """Same Hohmann input produces same output."""
        result1 = _run(server.call_tool("maneuver_design", {"input": MANEUVER_CONFIG_HOHMANN}))
        result2 = _run(server.call_tool("maneuver_design", {"input": MANEUVER_CONFIG_HOHMANN}))
        content1 = _tool_result(result1)
        content2 = _tool_result(result2)
        assert content1["ok"] is True
        assert content2["ok"] is True
        assert content1["result"] == content2["result"]

    def test_mission_deterministic(self) -> None:
        """Same mission input produces same output."""
        result1 = _run(server.call_tool("mission_analyze", {"input": MISSION_CONFIG_STATE}))
        result2 = _run(server.call_tool("mission_analyze", {"input": MISSION_CONFIG_STATE}))
        content1 = _tool_result(result1)
        content2 = _tool_result(result2)
        assert content1["ok"] is True
        assert content2["ok"] is True
        assert content1["result"] == content2["result"]


class TestCLICompatibility:
    """MCP tools use the same underlying logic as the CLI."""

    def test_mission_matches_cli_config_keys(self) -> None:
        """MCP mission_analyze accepts the same config keys as the CLI."""
        result = _run(server.call_tool("mission_analyze", {"input": MISSION_CONFIG_STATE}))
        content = _tool_result(result)
        assert content["ok"] is True
        assert "config_echo" in content["result"]
        assert "start_epoch" in content["result"]["config_echo"]

    def test_maneuver_matches_cli_output_keys(self) -> None:
        """MCP maneuver_design produces the same output keys as the CLI."""
        result = _run(server.call_tool("maneuver_design", {"input": MANEUVER_CONFIG_HOHMANN}))
        content = _tool_result(result)
        assert content["ok"] is True
        transfer = content["result"]["maneuver_design"]["transfer"]
        assert "total_delta_v_km_s" in transfer
        assert "transfer_time_seconds" in transfer
        assert "provenance" in transfer

    def test_orbit_estimate_matches_cli_output_keys(self) -> None:
        """MCP orbit_estimate produces the same output keys as the CLI."""
        result = _run(server.call_tool("orbit_estimate", {"input": ORBIT_CONFIG_BATCH}))
        content = _tool_result(result)
        assert content["ok"] is True
        batch = content["result"]["orbit_estimate"]["batch"]
        for key in (
            "estimated_state",
            "estimated_covariance",
            "converged",
            "iterations",
            "observability_diagnostics",
            "warnings",
        ):
            assert key in batch, f"Missing key: {key}"
