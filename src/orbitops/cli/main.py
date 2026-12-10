"""OrbitOps CLI main entry point.

Provides the `orbitops` console script with subcommands for mission analysis,
maneuver design, orbit determination, and orbit smoothing.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

from .. import __version__


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="orbitops",
        description="OrbitOps - Deterministic Astrodynamics and Mission Analysis",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    # mission analyze
    mission_parser = subparsers.add_parser(
        "mission",
        help="Mission analysis: propagation, ground track, access, eclipse, events",
    )
    mission_sub = mission_parser.add_subparsers(dest="subcommand", required=True)

    analyze_parser = mission_sub.add_parser(
        "analyze",
        help="Run mission analysis from TLE or initial state",
    )
    analyze_parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to JSON configuration file",
    )
    analyze_parser.add_argument(
        "--output",
        type=Path,
        help="Output file path (default: stdout)",
    )
    analyze_parser.add_argument(
        "--indent",
        type=int,
        default=2,
        help="JSON indentation (default: 2)",
    )

    # maneuver design
    maneuver_parser = subparsers.add_parser(
        "maneuver",
        help="Maneuver design: transfers, Lambert, delta-v, propellant",
    )
    maneuver_sub = maneuver_parser.add_subparsers(dest="subcommand", required=True)

    design_parser = maneuver_sub.add_parser(
        "design",
        help="Design transfers and compute delta-v/propellant budgets",
    )
    design_parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to JSON configuration file",
    )
    design_parser.add_argument(
        "--output",
        type=Path,
        help="Output file path (default: stdout)",
    )
    design_parser.add_argument(
        "--indent",
        type=int,
        default=2,
        help="JSON indentation (default: 2)",
    )

    # orbit estimate
    orbit_parser = subparsers.add_parser(
        "orbit",
        help="Orbit determination: batch, EKF, UKF estimation and smoothing",
    )
    orbit_sub = orbit_parser.add_subparsers(dest="subcommand", required=True)

    estimate_parser = orbit_sub.add_parser(
        "estimate",
        help="Run batch or sequential orbit determination",
    )
    estimate_parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to JSON configuration file",
    )
    estimate_parser.add_argument(
        "--output",
        type=Path,
        help="Output file path (default: stdout)",
    )
    estimate_parser.add_argument(
        "--indent",
        type=int,
        default=2,
        help="JSON indentation (default: 2)",
    )

    smooth_parser = orbit_sub.add_parser(
        "smooth",
        help="Run RTS fixed-interval smoothing on EKF/UKF results",
    )
    smooth_parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to JSON configuration file",
    )
    smooth_parser.add_argument(
        "--output",
        type=Path,
        help="Output file path (default: stdout)",
    )
    smooth_parser.add_argument(
        "--indent",
        type=int,
        default=2,
        help="JSON indentation (default: 2)",
    )

    return parser


def _load_config(config_path: Path) -> dict[str, Any]:
    """Load and validate JSON configuration file."""
    try:
        with config_path.open("r") as f:
            config = json.load(f)
    except FileNotFoundError:
        sys.stderr.write(f"Error: Configuration file not found: {config_path}\n")
        sys.exit(1)
    except json.JSONDecodeError as e:
        sys.stderr.write(f"Error: Invalid JSON in {config_path}: {e}\n")
        sys.exit(1)
    return config


def _write_output(data: dict, output_path: Path | None, indent: int) -> None:
    """Write JSON output to file or stdout."""
    json_str = json.dumps(data, indent=indent, default=_json_default)
    if output_path:
        try:
            output_path.write_text(json_str)
        except OSError as e:
            sys.stderr.write(f"Error writing output file: {e}\n")
            sys.exit(1)
    else:
        sys.stdout.write(json_str + "\n")


def _json_default(obj: Any) -> Any:
    """Default JSON serializer for OrbitOps domain objects."""
    import numpy as np
    from astropy.time import Time, TimeDelta

    from ..core.state import FramedState
    from ..core.state_vectors import StateVector

    if isinstance(obj, (Time, TimeDelta)):
        return obj.isot
    if isinstance(obj, FramedState):
        return {
            "x": obj.x,
            "y": obj.y,
            "z": obj.z,
            "vx": obj.vx,
            "vy": obj.vy,
            "vz": obj.vz,
            "frame": obj.frame,
            "epoch": obj.epoch.isot,
            "model": obj.model,
            "provenance": obj.provenance,
        }
    if isinstance(obj, StateVector):
        return {
            "x": obj.x,
            "y": obj.y,
            "z": obj.z,
            "vx": obj.vx,
            "vy": obj.vy,
            "vz": obj.vz,
        }
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (set, frozenset)):
        return list(obj)
    # Mission models
    if hasattr(obj, "to_dict"):
        return obj.to_dict()
    # DeltaV
    if hasattr(obj, "vector_gcrs_km_s"):
        return {
            "vector_gcrs_km_s": list(obj.vector_gcrs_km_s),
            "magnitude_km_s": obj.magnitude_km_s,
            "frame": obj.frame,
        }
    # EarthModel
    if hasattr(obj, "name") and hasattr(obj, "equatorial_radius_km"):
        return {"name": obj.name, "equatorial_radius_km": obj.equatorial_radius_km}
    # Objects with __dict__ (e.g., dynamically created diagnostics objects)
    if hasattr(obj, "__dict__"):
        return obj.__dict__
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def _run_mission_analyze(config: dict, indent: int, output_path: Path | None) -> int:
    """Run mission analysis from config."""
    from astropy.time import Time

    from ..core.propagation.sgp4 import parse_tle
    from ..core.state import FramedState
    from ..core.state_vectors import StateVector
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

    try:
        # Parse common parameters
        start_epoch = Time(config["start_epoch"])
        end_epoch = Time(config["end_epoch"])
        sample_interval_seconds = config.get("sample_interval_seconds", 60.0)
        event_tolerance_seconds = config.get("event_tolerance_seconds", 1e-3)
        detection_resolution_seconds = config.get(
            "detection_resolution_seconds", sample_interval_seconds
        )

        results = {}

        # Prepare analysis input
        if "tle" in config:
            tle_data = config["tle"]
            if isinstance(tle_data, dict):
                # New format with line1/line2 keys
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
                provenance=state_data.get("provenance", "cli"),
            )
            analysis = prepare_state_analysis(
                state=state,
                start=start_epoch,
                end=end_epoch,
                sampling_interval_seconds=sample_interval_seconds,
            )
        else:
            raise ValueError("Either 'tle' or 'state' must be provided in config")

        # Run requested analyses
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
                orbitops_version="0.1.0",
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
                "provenance": gt.provenance.__dict__,
            }

        if "access" in requested:
            station_data = config.get("station")
            if not station_data:
                sys.stderr.write("Warning: 'station' required for access analysis, skipping\n")
            else:
                from ..mission import GroundStation

                station = GroundStation(
                    station_id=station_data.get("name", "STATION"),
                    latitude_deg=station_data["latitude_deg"],
                    longitude_deg=station_data["longitude_deg"],
                    altitude_km=station_data.get("altitude_km", 0.0),
                    min_elevation_deg=station_data.get("min_elevation_deg", 10.0),
                )

                # Use the already-parsed TLE or state from config parsing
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
                elif "state" in config:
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
                "provenance": access.provenance.__dict__,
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
            elif "state" in config:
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
                "provenance": eclipse.provenance.__dict__,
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
            elif "state" in config:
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
                "provenance": events.provenance.__dict__,
            }

        output = {
            "mission_analysis": results,
            "config_echo": {
                "start_epoch": start_epoch.isot,
                "end_epoch": end_epoch.isot,
                "sample_interval_seconds": sample_interval_seconds,
            },
        }
        _write_output(output, output_path, indent)
        return 0

    except Exception as e:
        sys.stderr.write(f"Error: {e}\n")
        return 1


def _run_maneuver_design(config: dict, indent: int, output_path: Path | None) -> int:
    """Run maneuver design from config."""
    from astropy.time import Time

    from ..maneuver import (
        bi_elliptic_transfer,
        combined_plane_change_transfer,
        execute_sequence,
        hohmann_transfer,
        lambert,
        plane_change_transfer,
    )

    try:
        transfer_type = config.get("transfer_type", "hohmann")
        mu = config.get("mu_km3_s2", 398600.4418)
        results = {}

        if transfer_type == "hohmann":
            result = hohmann_transfer(
                radius_initial_km=config["radius_initial_km"],
                radius_final_km=config["radius_final_km"],
                mu_km3_s2=mu,
            )
            results["transfer"] = _serialize_transfer_solution(result)

        elif transfer_type == "bi_elliptic":
            from ..maneuver import bi_elliptic_transfer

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
            # Execute a maneuver sequence
            initial_state_data = config["initial_state"]
            from astropy.time import Time

            from ..core.state import FramedState
            from ..core.state_vectors import StateVector

            initial_state = FramedState(
                state=StateVector(**initial_state_data["state"]),
                frame=initial_state_data.get("frame", "GCRS"),
                epoch=Time(initial_state_data["epoch"]),
                model=initial_state_data.get("model", "two_body"),
                provenance=initial_state_data.get("provenance", "cli"),
            )
            maneuvers = config["maneuvers"]
            final_epoch = Time(config["final_epoch"])
            coast_model = config.get("coast_model", "two_body")
            propellant_model = config.get("propellant_model", False)
            dry_mass_limit_kg = config.get("dry_mass_limit_kg")
            initial_mass_kg = config.get("initial_mass_kg", 1000.0)
            force_models = config.get("force_models")

            # Convert config maneuver dicts to DeltaV objects
            from ..maneuver.models import DeltaV

            maneuver_dicts = []
            for m in maneuvers:
                dv = DeltaV(
                    vector_gcrs_km_s=tuple(m["delta_v_km_s"]),
                    magnitude_km_s=float(math.sqrt(sum(c * c for c in m["delta_v_km_s"]))),
                    frame=m.get("frame", "GCRS"),
                )
                maneuver_dicts.append({**m, "delta_v": dv, "epoch": Time(m["epoch"])})
            maneuvers = maneuver_dicts

            result = execute_sequence(
                initial_state=initial_state,
                initial_epoch=Time(config["initial_epoch"]),
                maneuvers=maneuvers,
                final_epoch=final_epoch,
                coast_model=coast_model,
                propellant_model=propellant_model,
                dry_mass_limit_kg=dry_mass_limit_kg,
                initial_mass_kg=initial_mass_kg,
                force_models=force_models,
            )
            results["sequence"] = {
                "final_state": {
                    "x": result["final_state"].x,
                    "y": result["final_state"].y,
                    "z": result["final_state"].z,
                    "vx": result["final_state"].vx,
                    "vy": result["final_state"].vy,
                    "vz": result["final_state"].vz,
                    "frame": result["final_state"].frame,
                    "epoch": result["final_state"].epoch.isot,
                },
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

        output = {
            "maneuver_design": results,
            "config_echo": {
                "transfer_type": transfer_type,
                "mu_km3_s2": mu,
            },
        }
        _write_output(output, output_path, indent)
        return 0

    except Exception as e:
        sys.stderr.write(f"Error: {e}\n")
        return 1


def _run_orbit_estimate(config: dict, indent: int, output_path: Path | None) -> int:
    """Run orbit determination (batch, EKF, UKF)."""
    import numpy as np
    from astropy.time import Time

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
    from ..mission.ground_station import GroundStation

    try:
        method = config.get("method", "batch")
        results = {}

        # Known ground stations for observation config
        _KNOWN_STATIONS = {
            "MADRID": GroundStation("MADRID", 40.4168, -3.7038, 0.65),
            "CANBERRA": GroundStation("CANBERRA", -35.28, 149.13, 0.58),
            "NAIROBI": GroundStation("NAIROBI", -1.29, 36.82, 1.6),
        }

        # Parse observations
        obs_list = []
        for obs_data in config["observations"]:
            station_data = obs_data["station"]
            if isinstance(station_data, str):
                station = _KNOWN_STATIONS.get(station_data)
                if station is None:
                    raise ValueError(f"Unknown station: {station_data}")
            elif isinstance(station_data, dict):
                station = GroundStation(
                    station_id=station_data.get("name", "STATION"),
                    latitude_deg=station_data["latitude_deg"],
                    longitude_deg=station_data["longitude_deg"],
                    altitude_km=station_data.get("altitude_km", 0.0),
                    min_elevation_deg=station_data.get("min_elevation_deg", 10.0),
                )
            else:
                raise ValueError(f"station must be a string name or dict, got {type(station_data)}")
            obs = Observation(
                observation_id=obs_data["observation_id"],
                station=station,
                epoch=Time(obs_data["epoch"]),
                measurement_type=obs_data["measurement_type"],
                value=obs_data["value"],
                sigma=obs_data["sigma"],
            )
            obs_list.append(obs)

        # Parse initial state
        initial_state_data = config["initial_state"]
        from ..core.state import FramedState
        from ..core.state_vectors import StateVector

        initial_state = FramedState(
            state=StateVector(**initial_state_data["state"]),
            frame=initial_state_data.get("frame", "GCRS"),
            epoch=Time(initial_state_data["epoch"]),
            model=initial_state_data.get("model", "two_body"),
            provenance=initial_state_data.get("provenance", "cli"),
        )

        # Parse covariance
        initial_covariance = np.array(config["initial_covariance"], dtype=float)

        # Parse process noise
        pn_config = config.get("process_noise")
        pn = None
        if pn_config:
            pn = process_noise(Qa=pn_config["Qa"])

        # Parse measurement noise
        meas_noise = config.get("measurement_noise")

        if method == "batch":
            propagator_type = config.get("propagator", "two_body")
            force_models = None
            if propagator_type == "two_body":
                propagator = TwoBodyPropagation()
            elif propagator_type == "dop853":
                force_models = config.get("force_models", [])
                from ..core.dynamics import CentralGravity

                if not force_models:
                    force_models = [CentralGravity()]
                propagator = NumericalPropagation(force_models=force_models)
            else:
                raise ValueError(f"Unknown propagator: {propagator_type}")

            estimator = BatchLeastSquaresEstimator(
                observations=tuple(obs_list),
                reference_epoch=Time(config["reference_epoch"]),
                initial_state=initial_state,
                force_models=force_models,
            )
            estimator.initial_covariance = initial_covariance
            result = estimator.estimate()
            results["batch"] = {
                "estimated_state": {
                    "x": result.estimated_state.x,
                    "y": result.estimated_state.y,
                    "z": result.estimated_state.z,
                    "vx": result.estimated_state.vx,
                    "vy": result.estimated_state.vy,
                    "vz": result.estimated_state.vz,
                },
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
            if propagator_type == "two_body":
                propagator = TwoBodyPropagation()
            elif propagator_type == "dop853":
                force_models = config.get("force_models", [])
                from ..core.dynamics import CentralGravity

                if not force_models:
                    force_models = [CentralGravity()]
                propagator = NumericalPropagation(force_models=force_models)
            else:
                raise ValueError(f"Unknown propagator: {propagator_type}")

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
            from ..estimation.ukf import UnscentedKalmanFilter

            propagator_type = config.get("propagator", "two_body")
            if propagator_type == "two_body":
                propagator = TwoBodyPropagation()
            elif propagator_type == "dop853":
                force_models = config.get("force_models", [])
                from ..core.dynamics import CentralGravity

                if not force_models:
                    force_models = [CentralGravity()]
                propagator = NumericalPropagation(force_models=force_models)
            else:
                raise ValueError(f"Unknown propagator: {propagator_type}")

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

        output = {
            "orbit_estimate": results,
            "config_echo": {
                "method": method,
            },
        }
        _write_output(output, output_path, indent)
        return 0

    except Exception as e:
        sys.stderr.write(f"Error: {e}\n")
        return 1


def _run_orbit_smooth(config: dict, indent: int, output_path: Path | None) -> int:
    """Run RTS smoothing on EKF/UKF results."""
    import numpy as np
    from astropy.time import Time

    from ..core.state import FramedState
    from ..core.state_vectors import StateVector
    from ..estimation import (
        ExtendedKalmanFilter,
        NumericalPropagation,
        Observation,
        TwoBodyPropagation,
        process_noise,
    )
    from ..estimation.smoothing import EkfRtsSmoother, UkfRtsSmoother
    from ..estimation.ukf import UnscentedKalmanFilter
    from ..mission.ground_station import GroundStation

    try:
        estimator_type = config.get("estimator_type", "ekf")
        results = {}

        # Known ground stations for observation config
        _KNOWN_STATIONS = {
            "MADRID": GroundStation("MADRID", 40.4168, -3.7038, 0.65),
            "CANBERRA": GroundStation("CANBERRA", -35.28, 149.13, 0.58),
            "NAIROBI": GroundStation("NAIROBI", -1.29, 36.82, 1.6),
        }

        # First run the filter to get history
        obs_list = []
        for obs_data in config["observations"]:
            station_data = obs_data["station"]
            if isinstance(station_data, str):
                station = _KNOWN_STATIONS.get(station_data)
                if station is None:
                    raise ValueError(f"Unknown station: {station_data}")
            elif isinstance(station_data, dict):
                station = GroundStation(
                    station_id=station_data.get("name", "STATION"),
                    latitude_deg=station_data["latitude_deg"],
                    longitude_deg=station_data["longitude_deg"],
                    altitude_km=station_data.get("altitude_km", 0.0),
                    min_elevation_deg=station_data.get("min_elevation_deg", 10.0),
                )
            else:
                raise ValueError(f"station must be a string name or dict, got {type(station_data)}")
            obs = Observation(
                observation_id=obs_data["observation_id"],
                station=station,
                epoch=Time(obs_data["epoch"]),
                measurement_type=obs_data["measurement_type"],
                value=obs_data["value"],
                sigma=obs_data["sigma"],
            )
            obs_list.append(obs)

        initial_state_data = config["initial_state"]
        from ..core.state import FramedState
        from ..core.state_vectors import StateVector

        initial_state = FramedState(
            state=StateVector(**initial_state_data["state"]),
            frame=initial_state_data.get("frame", "GCRS"),
            epoch=Time(initial_state_data["epoch"]),
            model=initial_state_data.get("model", "two_body"),
            provenance=initial_state_data.get("provenance", "cli"),
        )

        initial_covariance = np.array(config["initial_covariance"], dtype=float)

        pn_config = config.get("process_noise")
        pn = None
        if pn_config:
            pn = process_noise(Qa=pn_config["Qa"])

        meas_noise = config.get("measurement_noise")

        if estimator_type == "ekf":
            propagator_type = config.get("propagator", "two_body")
            if propagator_type == "two_body":
                propagator = TwoBodyPropagation()
            elif propagator_type == "dop853":
                force_models = config.get("force_models", [])
                from ..core.dynamics import CentralGravity

                if not force_models:
                    force_models = [CentralGravity()]
                propagator = NumericalPropagation(force_models=force_models)
            else:
                raise ValueError(f"Unknown propagator: {propagator_type}")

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
            from ..estimation.ukf import UnscentedKalmanFilter

            propagator_type = config.get("propagator", "two_body")
            if propagator_type == "two_body":
                propagator = TwoBodyPropagation()
            elif propagator_type == "dop853":
                force_models = config.get("force_models", [])
                from ..core.dynamics import CentralGravity

                if not force_models:
                    force_models = [CentralGravity()]
                propagator = NumericalPropagation(force_models=force_models)
            else:
                raise ValueError(f"Unknown propagator: {propagator_type}")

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

        output = {
            "orbit_smoothing": results,
            "config_echo": {
                "estimator_type": estimator_type,
            },
        }
        _write_output(output, output_path, indent)
        return 0

    except Exception as e:
        sys.stderr.write(f"Error: {e}\n")
        return 1


def _serialize_transfer_solution(result) -> dict:
    """Serialize an OrbitalTransferSolution to a dict."""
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


def main() -> int:
    parser = _build_parser()
    args = parser.parse_args()

    if args.command == "mission":
        if args.subcommand == "analyze":
            config = _load_config(args.config)
            return _run_mission_analyze(config, args.indent, args.output)
        else:
            sys.stderr.write(f"Unknown mission subcommand: {args.subcommand}\n")
            return 1

    elif args.command == "maneuver":
        if args.subcommand == "design":
            config = _load_config(args.config)
            return _run_maneuver_design(config, args.indent, args.output)
        else:
            sys.stderr.write(f"Unknown maneuver subcommand: {args.subcommand}\n")
            return 1

    elif args.command == "orbit":
        if args.subcommand == "estimate":
            config = _load_config(args.config)
            return _run_orbit_estimate(config, args.indent, args.output)
        elif args.subcommand == "smooth":
            config = _load_config(args.config)
            return _run_orbit_smooth(config, args.indent, args.output)
        else:
            sys.stderr.write(f"Unknown orbit subcommand: {args.subcommand}\n")
            return 1

    else:
        sys.stderr.write(f"Unknown command: {args.command}\n")
        return 1


if __name__ == "__main__":
    sys.exit(main())
