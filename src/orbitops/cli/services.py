"""Shared application service layer for OrbitOps workflows.

These functions contain the core orchestration logic for mission analysis,
maneuver design, orbit estimation, and orbit smoothing. They accept
configuration dictionaries and return structured result dictionaries without
performing any I/O. Both the CLI and the MCP server call into this layer so
that no engineering workflow is implemented twice.
"""

from __future__ import annotations

import math
from typing import Any

from astropy.time import Time

from ..core.propagation.sgp4 import parse_tle
from ..core.state import FramedState
from ..core.state_vectors import StateVector
from ..estimation import (
    BatchLeastSquaresEstimator,
    ExtendedKalmanFilter,
    NumericalPropagation,
    Observation,
    TwoBodyPropagation,
    process_noise,
)
from ..estimation.smoothing import EkfRtsSmoother, UkfRtsSmoother
from ..estimation.ukf import UnscentedKalmanFilter
from ..maneuver import (
    bi_elliptic_transfer,
    combined_plane_change_transfer,
    execute_sequence,
    hohmann_transfer,
    lambert,
    plane_change_transfer,
)
from ..maneuver.models import DeltaV
from ..mission import (
    WGS84,
    AccessWindowCalculator,
    EclipseCalculator,
    MissionProvenance,
    OrbitalEventDetector,
    ground_track,
    prepare_state_analysis,
    prepare_tle_analysis,
)
from ..mission.ground_station import GroundStation as _MissionGroundStation

# ---------------------------------------------------------------------------
# Known ground stations (shared by estimation and smoothing)
# ---------------------------------------------------------------------------

_KNOWN_STATIONS: dict[str, _MissionGroundStation] = {
    "MADRID": _MissionGroundStation("MADRID", 40.4168, -3.7038, 0.65),
    "CANBERRA": _MissionGroundStation("CANBERRA", -35.28, 149.13, 0.58),
    "NAIROBI": _MissionGroundStation("NAIROBI", -1.29, 36.82, 1.6),
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _parse_observations(obs_data: list[dict[str, Any]]) -> list[Observation]:
    """Parse observation config dicts into :class:`Observation` objects."""
    obs_list: list[Observation] = []
    for obs_data_item in obs_data:
        station_data = obs_data_item["station"]
        if isinstance(station_data, str):
            station = _KNOWN_STATIONS.get(station_data)
            if station is None:
                raise ValueError(f"Unknown station: {station_data}")
        elif isinstance(station_data, dict):
            station = _MissionGroundStation(
                station_id=station_data.get("name", "STATION"),
                latitude_deg=station_data["latitude_deg"],
                longitude_deg=station_data["longitude_deg"],
                altitude_km=station_data.get("altitude_km", 0.0),
                min_elevation_deg=station_data.get("min_elevation_deg", 10.0),
            )
        else:
            raise ValueError(f"station must be a string name or dict, got {type(station_data)}")
        obs = Observation(
            observation_id=obs_data_item["observation_id"],
            station=station,
            epoch=Time(obs_data_item["epoch"]),
            measurement_type=obs_data_item["measurement_type"],
            value=obs_data_item["value"],
            sigma=obs_data_item["sigma"],
        )
        obs_list.append(obs)
    return obs_list


def _parse_initial_state(
    initial_state_data: dict[str, Any], provenance: str = "service"
) -> FramedState:
    """Parse an initial-state config dict into a :class:`FramedState`.

    Accepts either the flat format (``{"x": ..., "frame": ...}`` used by MCP)
    or the nested format (``{"state": {...}, "frame": ...}`` used by CLI).
    """
    # Handle both flat and nested state formats
    state_data = initial_state_data.get("state", initial_state_data)
    # Only pass CartesianState fields to StateVector (exclude frame/epoch/etc.)
    cart_fields = {k: state_data[k] for k in ("x", "y", "z", "vx", "vy", "vz") if k in state_data}
    return FramedState(
        state=StateVector(**cart_fields),
        frame=initial_state_data.get("frame", "GCRS"),
        epoch=Time(initial_state_data["epoch"]),
        model=initial_state_data.get("model", "two_body"),
        provenance=initial_state_data.get("provenance", provenance),
    )


def _build_propagator(propagator_type: str, force_models: list[Any] | None = None) -> Any:
    """Build a propagation backend from a config string."""
    if propagator_type == "two_body":
        return TwoBodyPropagation()
    if propagator_type == "dop853":
        from ..core.dynamics import CentralGravity

        if not force_models:
            force_models = [CentralGravity()]
        return NumericalPropagation(force_models=force_models)
    raise ValueError(f"Unknown propagator: {propagator_type}")


def _serialize_state(state: FramedState) -> dict[str, Any]:
    """Serialize a :class:`FramedState` to a plain dict."""
    return {
        "x": state.x,
        "y": state.y,
        "z": state.z,
        "vx": state.vx,
        "vy": state.vy,
        "vz": state.vz,
        "frame": state.frame,
        "epoch": state.epoch.isot,
        "model": state.model,
        "provenance": state.provenance,
    }


def _serialize_transfer_solution(result: Any) -> dict[str, Any]:
    """Serialize an :class:`OrbitalTransferSolution` to a dict."""
    return {
        "impulses": [
            {
                "delta_v_km_s": list(imp.vector_gcrs_km_s),
                "delta_v_magnitude_km_s": imp.magnitude_km_s,
                "frame": imp.frame,
            }
            for imp in result.impulses
        ],
        "total_delta_v_km_s": result.total_delta_v_km_s,
        "transfer_time_seconds": result.transfer_time_seconds,
        "provenance": result.provenance,
    }


# ---------------------------------------------------------------------------
# Service: mission analysis
# ---------------------------------------------------------------------------


def run_mission_analysis(config: dict[str, Any]) -> dict[str, Any]:
    """Run mission analysis from a configuration dictionary.

    Args:
        config: Mission analysis configuration. Keys mirror the CLI config
            schema (see ``docs/CLI_GUIDE.md``).

    Returns:
        A JSON-serializable result dictionary with keys ``mission_analysis``
        and ``config_echo``.

    Raises:
        ValueError: If the configuration is invalid.
    """
    start_epoch = Time(config["start_epoch"])
    end_epoch = Time(config["end_epoch"])
    sample_interval_seconds = config.get("sample_interval_seconds", 60.0)
    event_tolerance_seconds = config.get("event_tolerance_seconds", 1e-3)
    detection_resolution_seconds = config.get(
        "detection_resolution_seconds", sample_interval_seconds
    )

    results: dict[str, Any] = {}

    # Prepare analysis input
    tle: Any = None
    state: FramedState | None = None
    analysis: Any = None

    if "tle" in config:
        tle_data = config["tle"]
        if isinstance(tle_data, dict):
            tle = parse_tle(tle_data["line1"], tle_data["line2"])
        elif isinstance(tle_data, list):
            tle = parse_tle(tle_data[0], tle_data[1])
        else:
            lines = tle_data.strip().splitlines()
            if len(lines) >= 2:
                tle = parse_tle(lines[0], lines[1])
            else:
                raise ValueError("Invalid TLE format")
        analysis = prepare_tle_analysis(
            tle=tle,
            start=start_epoch,
            end=end_epoch,
            sampling_interval_seconds=sample_interval_seconds,
        )
    elif "state" in config:
        state_data = config["state"]
        state = FramedState(
            state=StateVector(
                x=state_data["x"],
                y=state_data["y"],
                z=state_data["z"],
                vx=state_data["vx"],
                vy=state_data["vy"],
                vz=state_data["vz"],
            ),
            frame=state_data.get("frame", "GCRS"),
            epoch=Time(state_data["epoch"]),
            model=state_data.get("model", "two_body"),
            provenance=state_data.get("provenance", "service"),
        )
        analysis = prepare_state_analysis(
            state=state,
            start=start_epoch,
            end=end_epoch,
            sampling_interval_seconds=sample_interval_seconds,
        )
    else:
        raise ValueError("Either 'tle' or 'state' must be provided in config")

    requested = config.get("analyses", ["ground_track", "access", "eclipse", "events"])

    if "ground_track" in requested:
        provenance = MissionProvenance(
            analysis_id="ground_track",
            propagation_model=analysis.model,
            input_reference=analysis.input_reference,
            initial_epoch=analysis.initial_epoch,
            analysis_start=analysis.epochs[0],
            analysis_end=analysis.epochs[-1],
            time_scale=analysis.epochs[0].scale,
            reference_frame="ITRS",
            sampling_interval_seconds=sample_interval_seconds,
            earth_model=WGS84,
            solar_ephemeris="astropy" if analysis.model == "sgp4" else None,
            iers_quality=analysis.iers_quality,
            event_tolerance_seconds=None,
            assumptions=("spherical Earth", "no atmospheric refraction"),
            warnings=(),
            orbitops_version="1.0.0",
        )
        gt = ground_track(
            states=analysis.states,
            epochs=analysis.epochs,
            provenance=provenance,
        )
        results["ground_track"] = {
            "points": [
                {
                    "epoch": pt.epoch.isot,
                    "latitude_deg": pt.latitude_deg,
                    "longitude_deg": pt.longitude_deg,
                    "altitude_km": pt.altitude_km,
                }
                for pt in gt.points
            ],
            "provenance": gt.provenance.to_dict(),
        }

    if "access" in requested:
        station_data = config.get("station")
        if not station_data:
            results["access_windows"] = {
                "windows": [],
                "warning": "station required for access analysis, skipping",
            }
        else:
            station = _MissionGroundStation(
                station_id=station_data.get("name", "STATION"),
                latitude_deg=station_data["latitude_deg"],
                longitude_deg=station_data["longitude_deg"],
                altitude_km=station_data.get("altitude_km", 0.0),
                min_elevation_deg=station_data.get("min_elevation_deg", 10.0),
            )
            if "tle" in config:
                calc = AccessWindowCalculator(
                    station=station,
                    tle=tle,
                    start=start_epoch,
                    end=end_epoch,
                    sampling_interval_seconds=sample_interval_seconds,
                    event_tolerance_seconds=event_tolerance_seconds,
                    detection_resolution_seconds=detection_resolution_seconds,
                )
            elif state is not None:
                calc = AccessWindowCalculator(
                    station=station,
                    initial_state=state,
                    start=start_epoch,
                    end=end_epoch,
                    sampling_interval_seconds=sample_interval_seconds,
                    event_tolerance_seconds=event_tolerance_seconds,
                    detection_resolution_seconds=detection_resolution_seconds,
                )
            else:
                raise ValueError("Either 'tle' or 'state' must be provided in config")
            access = calc.analyse()
            results["access_windows"] = {
                "windows": [
                    {
                        "aos": w.aos.isot,
                        "los": w.los.isot,
                        "max_elevation_deg": w.max_elevation_deg,
                        "max_elevation_epoch": w.max_elevation_epoch.isot,
                        "slant_range_at_max_km": w.slant_range_at_max_km,
                        "azimuth_at_aos_deg": w.azimuth_at_aos_deg,
                        "azimuth_at_los_deg": w.azimuth_at_los_deg,
                        "duration_seconds": float(w.duration_seconds),
                    }
                    for w in access.windows
                ],
                "provenance": access.provenance.to_dict(),
            }

    if "eclipse" in requested:
        if "tle" in config:
            calc = EclipseCalculator(
                tle=tle,
                start=start_epoch,
                end=end_epoch,
                sample_seconds=sample_interval_seconds,
                event_tolerance_seconds=event_tolerance_seconds,
            )
        elif state is not None:
            calc = EclipseCalculator(
                initial_state=state,
                start=start_epoch,
                end=end_epoch,
                sample_seconds=sample_interval_seconds,
                event_tolerance_seconds=event_tolerance_seconds,
            )
        else:
            raise ValueError("Either 'tle' or 'state' must be provided in config")
        eclipse = calc.analyse()
        results["eclipse"] = {
            "intervals": [
                {
                    "start": iv.start.isot,
                    "end": iv.end.isot,
                    "regime": iv.regime,
                    "duration_seconds": float(iv.duration_seconds),
                }
                for iv in eclipse.intervals
            ],
            "provenance": eclipse.provenance.to_dict(),
        }

    if "events" in requested:
        if "tle" in config:
            detector = OrbitalEventDetector(
                tle=tle,
                start=start_epoch,
                end=end_epoch,
                sample_seconds=sample_interval_seconds,
                event_tolerance_seconds=event_tolerance_seconds,
            )
        elif state is not None:
            detector = OrbitalEventDetector(
                initial_state=state,
                start=start_epoch,
                end=end_epoch,
                sample_seconds=sample_interval_seconds,
                event_tolerance_seconds=event_tolerance_seconds,
            )
        else:
            raise ValueError("Either 'tle' or 'state' must be provided in config")
        events = detector.analyse()
        results["orbital_events"] = {
            "events": [
                {
                    "epoch": ev.epoch.isot,
                    "kind": ev.kind,
                    "position_km": list(ev.position),
                    "velocity_km_s": list(ev.velocity),
                }
                for ev in events.events
            ],
            "provenance": events.provenance.to_dict(),
        }

    return {
        "mission_analysis": results,
        "config_echo": {
            "start_epoch": start_epoch.isot,
            "end_epoch": end_epoch.isot,
            "sample_interval_seconds": sample_interval_seconds,
        },
    }


# ---------------------------------------------------------------------------
# Service: maneuver design
# ---------------------------------------------------------------------------


def run_maneuver_design(config: dict[str, Any]) -> dict[str, Any]:
    """Run maneuver design from a configuration dictionary.

    Args:
        config: Maneuver design configuration. Keys mirror the CLI config
            schema (see ``docs/CLI_GUIDE.md``).

    Returns:
        A JSON-serializable result dictionary with keys ``maneuver_design``
        and ``config_echo``.

    Raises:
        ValueError: If the configuration is invalid.
    """
    transfer_type = config.get("transfer_type", "hohmann")
    mu = config.get("mu_km3_s2", 398600.4418)
    results: dict[str, Any] = {}

    if transfer_type == "hohmann":
        result = hohmann_transfer(
            radius_initial_km=config["radius_initial_km"],
            radius_final_km=config["radius_final_km"],
            mu_km3_s2=mu,
        )
        results["transfer"] = _serialize_transfer_solution(result)

    elif transfer_type == "bi_elliptic":
        result = bi_elliptic_transfer(
            radius_initial_km=config["radius_initial_km"],
            radius_final_km=config["radius_final_km"],
            radius_intermediate_km=config["radius_intermediate_km"],
            mu_km3_s2=mu,
        )
        results["transfer"] = _serialize_transfer_solution(result)

    elif transfer_type == "plane_change":
        result = plane_change_transfer(
            radius_initial_km=config["radius_km"],
            inclination_change_rad=config["inclination_change_rad"],
            mu_km3_s2=mu,
        )
        results["transfer"] = _serialize_transfer_solution(result)

    elif transfer_type == "combined":
        result = combined_plane_change_transfer(
            radius_initial_km=config["radius_initial_km"],
            radius_final_km=config["radius_final_km"],
            inclination_change_rad=config["inclination_change_rad"],
            mu_km3_s2=mu,
        )
        results["transfer"] = _serialize_transfer_solution(result)

    elif transfer_type == "lambert":
        result = lambert(
            r1_km=config["r1"],
            r2_km=config["r2"],
            tof_s=config["tof_seconds"],
            mu_km3_s2=mu,
            short=config.get("short", True),
        )
        results["transfer"] = {
            "departure_velocity_km_s": list(result["v1_km_s"]),
            "arrival_velocity_km_s": list(result["v2_km_s"]),
            "delta_v1_km_s": float(result.get("delta_v1_km_s", 0.0)),
            "delta_v2_km_s": float(result.get("delta_v2_km_s", 0.0)),
            "total_delta_v_km_s": float(result.get("total_delta_v_km_s", 0.0)),
            "provenance": result.get("provenance", ""),
        }

    elif transfer_type == "sequence":
        initial_state_data = config["initial_state"]
        initial_state = _parse_initial_state(initial_state_data, "service")
        maneuvers_config = config["maneuvers"]
        final_epoch = Time(config["final_epoch"])
        coast_model = config.get("coast_model", "two_body")
        propellant_model = config.get("propellant_model", False)
        dry_mass_limit_kg = config.get("dry_mass_limit_kg")
        initial_mass_kg = config.get("initial_mass_kg", 1000.0)
        force_models = config.get("force_models")

        maneuver_dicts = []
        for m in maneuvers_config:
            dv = DeltaV(
                vector_gcrs_km_s=tuple(m["delta_v_km_s"]),
                magnitude_km_s=float(math.sqrt(sum(c * c for c in m["delta_v_km_s"]))),
                frame=m.get("frame", "GCRS"),
            )
            maneuver_dicts.append({**m, "delta_v": dv, "epoch": Time(m["epoch"])})

        result = execute_sequence(
            initial_state=initial_state,
            initial_epoch=Time(config["initial_epoch"]),
            maneuvers=maneuver_dicts,
            final_epoch=final_epoch,
            coast_model=coast_model,
            propellant_model=propellant_model,
            dry_mass_limit_kg=dry_mass_limit_kg,
            initial_mass_kg=initial_mass_kg,
            force_models=force_models,
        )
        results["sequence"] = {
            "final_state": _serialize_state(result["final_state"]),
            "maneuver_records": [
                {
                    "epoch": mr.epoch.isot,
                    "delta_v_km_s": list(mr.delta_v.vector_gcrs_km_s),
                    "delta_v_magnitude_km_s": mr.delta_v.magnitude_km_s,
                }
                for mr in result["maneuvers"]
            ],
            "total_delta_v_km_s": result["total_delta_v_km_s"],
            "propellant_kg": result.get("propellant_kg"),
            "final_mass_kg": result.get("final_mass_kg"),
        }

    else:
        raise ValueError(f"Unknown transfer_type: {transfer_type}")

    return {
        "maneuver_design": results,
        "config_echo": {
            "transfer_type": transfer_type,
            "mu_km3_s2": mu,
        },
    }


# ---------------------------------------------------------------------------
# Service: orbit estimation
# ---------------------------------------------------------------------------


def run_orbit_estimate(config: dict[str, Any]) -> dict[str, Any]:
    """Run orbit determination (batch, EKF, UKF) from a config dictionary.

    Args:
        config: Orbit estimation configuration. Keys mirror the CLI config
            schema.

    Returns:
        A JSON-serializable result dictionary with keys ``orbit_estimate``
        and ``config_echo``.

    Raises:
        ValueError: If the configuration is invalid.
    """
    import numpy as np

    method = config.get("method", "batch")
    results: dict[str, Any] = {}

    obs_list = _parse_observations(config["observations"])

    initial_state_data = config["initial_state"]
    initial_state = _parse_initial_state(initial_state_data, "service")

    initial_covariance = np.array(config["initial_covariance"], dtype=float)

    pn_config = config.get("process_noise")
    pn = None
    if pn_config:
        pn = process_noise(Qa=pn_config["Qa"])

    meas_noise = config.get("measurement_noise")

    if method == "batch":
        propagator_type = config.get("propagator", "two_body")
        force_models = None
        propagator = _build_propagator(propagator_type, force_models)

        estimator = BatchLeastSquaresEstimator(
            observations=tuple(obs_list),
            reference_epoch=Time(config["reference_epoch"]),
            initial_state=initial_state,
            force_models=force_models,
        )
        estimator.initial_covariance = initial_covariance
        result = estimator.estimate()
        results["batch"] = {
            "estimated_state": _serialize_state(result.estimated_state),
            "estimated_covariance": result.covariance,
            "converged": result.converged,
            "iterations": result.iterations,
            "nfev": result.nfev,
            "weighted_residual_rms": result.weighted_residual_norm,
            "chi_square": result.chi_square,
            "reduced_chi_square": result.reduced_chi_square,
            "observability_diagnostics": {
                "rank": result.diagnostics.jacobian_rank,
                "singular_values": list(result.diagnostics.singular_values),
                "condition_number": result.diagnostics.condition_number,
                "covariance_available": result.diagnostics.covariance_available,
            },
            "warnings": result.warnings,
        }

    elif method == "ekf":
        propagator_type = config.get("propagator", "two_body")
        force_models = None
        propagator = _build_propagator(propagator_type, force_models)

        ekf = ExtendedKalmanFilter(
            initial_state=initial_state,
            initial_covariance=initial_covariance,
            propagator=propagator,
            initial_epoch=Time(config["initial_epoch"]),
            process_noise=pn,
            measurement_noise=meas_noise,
        )
        result = ekf.filter(obs_list)
        results["ekf"] = result.to_dict()

    elif method == "ukf":
        propagator_type = config.get("propagator", "two_body")
        force_models = None
        propagator = _build_propagator(propagator_type, force_models)

        ukf = UnscentedKalmanFilter(
            initial_state=initial_state,
            initial_covariance=initial_covariance,
            propagator=propagator,
            initial_epoch=Time(config["initial_epoch"]),
            process_noise=pn,
            measurement_noise=meas_noise,
            alpha=config.get("alpha", 1.0),
            beta=config.get("beta", 2.0),
            kappa=config.get("kappa", 0.0),
        )
        result = ukf.filter(obs_list)
        results["ukf"] = result

    else:
        raise ValueError(f"Unknown method: {method}")

    return {
        "orbit_estimate": results,
        "config_echo": {
            "method": method,
        },
    }


# ---------------------------------------------------------------------------
# Service: orbit smoothing
# ---------------------------------------------------------------------------


def run_orbit_smooth(config: dict[str, Any]) -> dict[str, Any]:
    """Run RTS smoothing on EKF/UKF filter results from a config dictionary.

    Args:
        config: Orbit smoothing configuration. Keys mirror the CLI config
            schema.

    Returns:
        A JSON-serializable result dictionary with keys ``orbit_smoothing``
        and ``config_echo``.

    Raises:
        ValueError: If the configuration is invalid or the filter history is
        incompatible.
    """
    import numpy as np

    estimator_type = config.get("estimator_type", "ekf")
    results: dict[str, Any] = {}

    obs_list = _parse_observations(config["observations"])

    initial_state_data = config["initial_state"]
    initial_state = _parse_initial_state(initial_state_data, "service")

    initial_covariance = np.array(config["initial_covariance"], dtype=float)

    pn_config = config.get("process_noise")
    pn = None
    if pn_config:
        pn = process_noise(Qa=pn_config["Qa"])

    meas_noise = config.get("measurement_noise")

    if estimator_type == "ekf":
        propagator_type = config.get("propagator", "two_body")
        force_models = None
        propagator = _build_propagator(propagator_type, force_models)

        ekf = ExtendedKalmanFilter(
            initial_state=initial_state,
            initial_covariance=initial_covariance,
            propagator=propagator,
            initial_epoch=Time(config["initial_epoch"]),
            process_noise=pn,
            measurement_noise=meas_noise,
        )
        ekf_result = ekf.filter(obs_list)

        smoother = EkfRtsSmoother(
            propagator=propagator,
            process_noise=pn,
        )
        smooth_result = smoother.smooth_result(ekf_result)

        results["ekf_smoothing"] = {
            "smoothed_states": [s.tolist() for s in smooth_result.smoothed_states],
            "smoothed_covariances": [c.tolist() for c in smooth_result.smoothed_covariances],
            "cross_covariances": [
                {
                    "epoch_from": cc.epoch_from.isot,
                    "epoch_to": cc.epoch_to.isot,
                    "cross_covariance": cc.cross_covariance.tolist(),
                }
                for cc in smooth_result.cross_covariances
            ],
            "diagnostics": smooth_result.diagnostics,
        }

    elif estimator_type == "ukf":
        propagator_type = config.get("propagator", "two_body")
        force_models = None
        propagator = _build_propagator(propagator_type, force_models)

        ukf = UnscentedKalmanFilter(
            initial_state=initial_state,
            initial_covariance=initial_covariance,
            propagator=propagator,
            initial_epoch=Time(config["initial_epoch"]),
            process_noise=pn,
            measurement_noise=meas_noise,
            alpha=config.get("alpha", 1.0),
            beta=config.get("beta", 2.0),
            kappa=config.get("kappa", 0.0),
        )
        ukf_result = ukf.filter(obs_list)

        smoother = UkfRtsSmoother(
            propagator=propagator,
            process_noise=pn,
            alpha=config.get("alpha", 1.0),
            beta=config.get("beta", 2.0),
            kappa=config.get("kappa", 0.0),
        )
        smooth_result = smoother.smooth_result(ukf_result)

        results["ukf_smoothing"] = {
            "smoothed_states": [s.tolist() for s in smooth_result.smoothed_states],
            "smoothed_covariances": [c.tolist() for c in smooth_result.smoothed_covariances],
            "cross_covariances": [
                {
                    "epoch_from": cc.epoch_from.isot,
                    "epoch_to": cc.epoch_to.isot,
                    "cross_covariance": cc.cross_covariance.tolist(),
                }
                for cc in smooth_result.cross_covariances
            ],
            "diagnostics": smooth_result.diagnostics,
        }

    else:
        raise ValueError(f"Unknown estimator_type: {estimator_type}")

    return {
        "orbit_smoothing": results,
        "config_echo": {
            "estimator_type": estimator_type,
        },
    }
