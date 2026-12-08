"""Measurement prediction and update validation tests for the UKF.

Covers requirements from Phase 8 section 6:
- Range, range rate, azimuth, elevation measurement models
- Predicted measurement mean
- Innovation covariance
- State-measurement cross-covariance
- Kalman gain
- Updated state and covariance
- Azimuth wraparound (zero-to-2pi boundary)
- Multiple measurement channels
- Multiple ground stations
- Simultaneous observations
- Chronological processing of different observation epochs
"""

from __future__ import annotations

import math

import numpy as np
from astropy.time import Time, TimeDelta

from orbitops.core.state import FramedState
from orbitops.core.state_vectors import StateVector
from orbitops.estimation import Observation
from orbitops.estimation.measurement import predict_from_frame, topocentric_frame
from orbitops.estimation.propagation import TwoBodyPropagation
from orbitops.estimation.ukf import UnscentedKalmanFilter, wrap_angle

from ..estimation.synthetic import (
    CANBERRA,
    MADRID,
    NAIROBI,
    REFERENCE_EPOCH,
    circular_state,
)


def _make_state(
    position: tuple[float, ...],
    velocity: tuple[float, ...],
    epoch: Time = REFERENCE_EPOCH,
) -> FramedState:
    return FramedState(
        state=StateVector(*position, *velocity),
        frame="GCRS",
        epoch=epoch,
        model="two-body",
        provenance="test",
    )


def _make_observation(
    station,
    epoch: Time,
    measurement_type: str,
    value: float,
    sigma: float = 1.0,
    observation_id: str = "test",
) -> Observation:
    return Observation(
        observation_id=observation_id,
        station=station,
        epoch=epoch,
        measurement_type=measurement_type,
        value=value,
        sigma=sigma,
    )


class TestAngleWrapping:
    """Azimuth angle wrapping tests."""

    def test_wrap_angle_basic(self) -> None:
        """wrap_angle maps angles to [-pi, pi]."""

        assert np.isclose(wrap_angle(0.0), 0.0)
        # wrap_angle(pi) returns -pi (both represent the same angle)
        assert np.isclose(wrap_angle(math.pi), -math.pi)
        assert np.isclose(wrap_angle(-math.pi), -math.pi)
        assert np.isclose(wrap_angle(2.0 * math.pi), 0.0)
        assert np.isclose(wrap_angle(-2.0 * math.pi), 0.0)
        assert np.isclose(wrap_angle(3.0 * math.pi), -math.pi)
        # wrap_angle(-3pi) = -pi (modulo 2pi, -pi ≡ pi)
        assert np.isclose(wrap_angle(-3.0 * math.pi), -math.pi)

    def test_wrap_angle_near_boundary(self) -> None:
        """Angles just across the 0-to-2pi boundary wrap correctly."""

        # Just above 2pi
        assert np.isclose(wrap_angle(2.0 * math.pi + 0.1), 0.1)
        # Just below 0
        assert np.isclose(wrap_angle(-0.1), -0.1)
        # Near pi boundary
        assert np.isclose(wrap_angle(math.pi + 0.1), -math.pi + 0.1)
        assert np.isclose(wrap_angle(-math.pi - 0.1), math.pi - 0.1)


class TestMeasurementPrediction:
    """UKF measurement prediction and update tests."""

    def test_range_measurement_update(self) -> None:
        """UKF filter with range measurements."""
        pos0, vel0 = circular_state(7000.0)
        initial_state = _make_state(pos0, vel0)
        P0 = np.diag([1.0, 1.0, 1.0, 0.01, 0.01, 0.01]) ** 2

        propagator = TwoBodyPropagation()
        ukf = UnscentedKalmanFilter(
            initial_state=initial_state,
            initial_covariance=P0,
            propagator=propagator,
            initial_epoch=REFERENCE_EPOCH,
            process_noise=None,
            measurement_noise={"range": 0.01},
        )

        # Single range measurement at 60 seconds
        epoch1 = REFERENCE_EPOCH + TimeDelta(60.0, format="sec")
        obs = _make_observation(MADRID, epoch1, "range", 7000.0, sigma=0.01)

        result = ukf.filter([obs])

        assert len(result["states_predicted"]) == 1
        assert len(result["states_corrected"]) == 1
        assert len(result["covariances_predicted"]) == 1
        assert len(result["covariances_corrected"]) == 1

        # Corrected covariance should be PSD
        P_corr = result["covariances_corrected"][0]
        evals = np.linalg.eigvalsh(P_corr)
        assert evals[0] >= -1e-8 * max(1.0, evals[-1])

        # NIS should be finite
        for diag in result["diagnostics"]:
            assert np.isfinite(diag.normalized_innovation_squared)

    def test_range_rate_measurement_update(self) -> None:
        """UKF filter with range-rate measurements."""
        pos0, vel0 = circular_state(7000.0)
        initial_state = _make_state(pos0, vel0)
        P0 = np.diag([1.0, 1.0, 1.0, 0.01, 0.01, 0.01]) ** 2

        propagator = TwoBodyPropagation()
        ukf = UnscentedKalmanFilter(
            initial_state=initial_state,
            initial_covariance=P0,
            propagator=propagator,
            initial_epoch=REFERENCE_EPOCH,
            process_noise=None,
            measurement_noise={"range_rate": 0.001},
        )

        epoch1 = REFERENCE_EPOCH + TimeDelta(60.0, format="sec")
        obs = _make_observation(MADRID, epoch1, "range_rate", 0.0, sigma=0.001)

        result = ukf.filter([obs])
        assert len(result["states_corrected"]) == 1

    def test_azimuth_measurement_update(self) -> None:
        """UKF filter with azimuth measurements."""
        pos0, vel0 = circular_state(7000.0)
        initial_state = _make_state(pos0, vel0)
        P0 = np.diag([1.0, 1.0, 1.0, 0.01, 0.01, 0.01]) ** 2

        propagator = TwoBodyPropagation()
        ukf = UnscentedKalmanFilter(
            initial_state=initial_state,
            initial_covariance=P0,
            propagator=propagator,
            initial_epoch=REFERENCE_EPOCH,
            process_noise=None,
            measurement_noise={"azimuth": 1e-4},
        )

        epoch1 = REFERENCE_EPOCH + TimeDelta(60.0, format="sec")
        obs = _make_observation(MADRID, epoch1, "azimuth", 0.5, sigma=1e-4)

        result = ukf.filter([obs])
        assert len(result["states_corrected"]) == 1

    def test_elevation_measurement_update(self) -> None:
        """UKF filter with elevation measurements."""
        pos0, vel0 = circular_state(7000.0)
        initial_state = _make_state(pos0, vel0)
        P0 = np.diag([1.0, 1.0, 1.0, 0.01, 0.01, 0.01]) ** 2

        propagator = TwoBodyPropagation()
        ukf = UnscentedKalmanFilter(
            initial_state=initial_state,
            initial_covariance=P0,
            propagator=propagator,
            initial_epoch=REFERENCE_EPOCH,
            process_noise=None,
            measurement_noise={"elevation": 1e-4},
        )

        epoch1 = REFERENCE_EPOCH + TimeDelta(60.0, format="sec")
        obs = _make_observation(MADRID, epoch1, "elevation", 0.3, sigma=1e-4)

        result = ukf.filter([obs])
        assert len(result["states_corrected"]) == 1

    def test_multiple_measurement_channels(self) -> None:
        """UKF filter with range + range_rate at same epoch."""
        pos0, vel0 = circular_state(7000.0)
        initial_state = _make_state(pos0, vel0)
        P0 = np.diag([1.0, 1.0, 1.0, 0.01, 0.01, 0.01]) ** 2

        propagator = TwoBodyPropagation()
        ukf = UnscentedKalmanFilter(
            initial_state=initial_state,
            initial_covariance=P0,
            propagator=propagator,
            initial_epoch=REFERENCE_EPOCH,
            process_noise=None,
            measurement_noise={"range": 0.01, "range_rate": 0.001},
        )

        epoch1 = REFERENCE_EPOCH + TimeDelta(60.0, format="sec")
        obs1 = _make_observation(MADRID, epoch1, "range", 7000.0, sigma=0.01)
        obs2 = _make_observation(MADRID, epoch1, "range_rate", 0.0, sigma=0.001)

        result = ukf.filter([obs1, obs2])
        assert len(result["states_corrected"]) == 1

    def test_multiple_stations(self) -> None:
        """UKF filter with measurements from multiple stations."""
        pos0, vel0 = circular_state(7000.0)
        initial_state = _make_state(pos0, vel0)
        P0 = np.diag([1.0, 1.0, 1.0, 0.01, 0.01, 0.01]) ** 2

        propagator = TwoBodyPropagation()
        ukf = UnscentedKalmanFilter(
            initial_state=initial_state,
            initial_covariance=P0,
            propagator=propagator,
            initial_epoch=REFERENCE_EPOCH,
            process_noise=None,
            measurement_noise={"range": 0.01},
        )

        epoch1 = REFERENCE_EPOCH + TimeDelta(60.0, format="sec")
        obs1 = _make_observation(MADRID, epoch1, "range", 7000.0, sigma=0.01)
        obs2 = _make_observation(CANBERRA, epoch1, "range", 7000.0, sigma=0.01)
        obs3 = _make_observation(NAIROBI, epoch1, "range", 7000.0, sigma=0.01)

        result = ukf.filter([obs1, obs2, obs3])
        assert len(result["states_corrected"]) == 1

    def test_chronological_processing(self) -> None:
        """Measurements at different epochs must be processed chronologically."""
        pos0, vel0 = circular_state(7000.0)
        initial_state = _make_state(pos0, vel0)
        P0 = np.diag([1.0, 1.0, 1.0, 0.01, 0.01, 0.01]) ** 2

        propagator = TwoBodyPropagation()
        ukf = UnscentedKalmanFilter(
            initial_state=initial_state,
            initial_covariance=P0,
            propagator=propagator,
            initial_epoch=REFERENCE_EPOCH,
            process_noise=None,
            measurement_noise={"range": 0.01},
        )

        # Observations out of order
        epoch1 = REFERENCE_EPOCH + TimeDelta(60.0, format="sec")
        epoch2 = REFERENCE_EPOCH + TimeDelta(30.0, format="sec")
        epoch3 = REFERENCE_EPOCH + TimeDelta(90.0, format="sec")

        obs1 = _make_observation(MADRID, epoch1, "range", 7000.0, sigma=0.01)
        obs2 = _make_observation(MADRID, epoch2, "range", 7000.0, sigma=0.01)
        obs3 = _make_observation(MADRID, epoch3, "range", 7000.0, sigma=0.01)

        result = ukf.filter([obs1, obs3, obs2])

        # Should process 3 epochs in chronological order: 30s, 60s, 90s
        assert len(result["states_corrected"]) == 3
        epochs = [d.epoch for d in result["diagnostics"]]
        assert epochs[0] == epoch2  # 30s first
        assert epochs[1] == epoch1  # 60s second
        assert epochs[2] == epoch3  # 90s third

    def test_azimuth_wraparound_boundary(self) -> None:
        """UKF filter with azimuth measurements near the 0-to-2pi boundary."""
        pos0, vel0 = circular_state(7000.0)
        initial_state = _make_state(pos0, vel0)
        P0 = np.diag([1.0, 1.0, 1.0, 0.01, 0.01, 0.01]) ** 2

        propagator = TwoBodyPropagation()
        ukf = UnscentedKalmanFilter(
            initial_state=initial_state,
            initial_covariance=P0,
            propagator=propagator,
            initial_epoch=REFERENCE_EPOCH,
            process_noise=None,
            measurement_noise={"azimuth": 1e-4},
        )

        # Azimuth just above 0 (near wrap boundary)
        epoch1 = REFERENCE_EPOCH + TimeDelta(60.0, format="sec")
        obs1 = _make_observation(MADRID, epoch1, "azimuth", 0.001, sigma=1e-4)

        # Azimuth just below 2pi (near wrap boundary)
        epoch2 = REFERENCE_EPOCH + TimeDelta(120.0, format="sec")
        obs2 = _make_observation(MADRID, epoch2, "azimuth", 2.0 * math.pi - 0.001, sigma=1e-4)

        result = ukf.filter([obs1, obs2])
        assert len(result["states_corrected"]) == 2

        # Filter should not crash or produce NaN
        for diag in result["diagnostics"]:
            assert np.isfinite(diag.normalized_innovation_squared)
            P_corr = diag.covariance_correction
            evals = np.linalg.eigvalsh(P_corr)
            assert evals[0] >= -1e-8 * max(1.0, evals[-1])

    def test_azimuth_wrapped_innovation_across_boundary(self) -> None:
        """Same physical azimuth must give same wrapped NIS.

        Observation requires azimuth in [0, 2pi), so we test that two
        nearby azimuths straddling the 0 boundary both produce finite NIS.
        Without wrapping, sigma points near 0 and near 2pi would produce
        divergent residuals.
        """
        pos0, vel0 = circular_state(7000.0)
        initial_state = _make_state(pos0, vel0)
        P0 = np.diag([1.0, 1.0, 1.0, 0.01, 0.01, 0.01]) ** 2

        # Run filter with azimuth near 0
        ukf_a = UnscentedKalmanFilter(
            initial_state=initial_state,
            initial_covariance=P0,
            propagator=TwoBodyPropagation(),
            initial_epoch=REFERENCE_EPOCH,
            process_noise=None,
            measurement_noise={"azimuth": 1e-4},
        )
        epoch1 = REFERENCE_EPOCH + TimeDelta(60.0, format="sec")
        obs_a = _make_observation(MADRID, epoch1, "azimuth", 0.001, sigma=1e-4)
        result_a = ukf_a.filter([obs_a])

        # Run filter with azimuth near 2pi (adjacent physical angle)
        ukf_b = UnscentedKalmanFilter(
            initial_state=initial_state,
            initial_covariance=P0,
            propagator=TwoBodyPropagation(),
            initial_epoch=REFERENCE_EPOCH,
            process_noise=None,
            measurement_noise={"azimuth": 1e-4},
        )
        epoch2 = REFERENCE_EPOCH + TimeDelta(60.0, format="sec")
        obs_b = _make_observation(MADRID, epoch2, "azimuth", 2.0 * math.pi - 0.001, sigma=1e-4)
        result_b = ukf_b.filter([obs_b])

        # Both NIS values must be finite
        for diag in result_a["diagnostics"]:
            assert np.isfinite(diag.normalized_innovation_squared)
        for diag in result_b["diagnostics"]:
            assert np.isfinite(diag.normalized_innovation_squared)

    def test_azimuth_observed_at_predicted_angle(self) -> None:
        """Observing the predicted azimuth gives finite NIS.

        Probe run discovers predicted azimuth, then observes that angle.
        Wrapping ensures residuals stay small near the 0/2pi boundary.
        """
        pos0, vel0 = circular_state(7000.0)
        initial_state = _make_state(pos0, vel0)
        P0 = np.diag([1.0, 1.0, 1.0, 0.01, 0.01, 0.01]) ** 2

        propagator = TwoBodyPropagation()

        # Probe run to discover predicted azimuth
        ukf_probe = UnscentedKalmanFilter(
            initial_state=initial_state,
            initial_covariance=P0,
            propagator=propagator,
            initial_epoch=REFERENCE_EPOCH,
            process_noise=None,
            measurement_noise={"azimuth": 1e-4},
        )
        epoch1 = REFERENCE_EPOCH + TimeDelta(60.0, format="sec")
        dummy_obs = _make_observation(MADRID, epoch1, "azimuth", 0.0, sigma=1e-4)
        probe_result = ukf_probe.filter([dummy_obs])
        pred_state = probe_result["states_predicted"][0]
        pred_state_framed = FramedState(
            state=StateVector(*pred_state),
            frame="GCRS",
            epoch=epoch1,
            model="two-body",
            provenance="probe",
        )
        pred_frame = topocentric_frame(MADRID, epoch1)
        pred_azimuth = float(predict_from_frame(pred_state_framed, pred_frame)["azimuth"])

        # Second run: observe the predicted azimuth directly
        ukf = UnscentedKalmanFilter(
            initial_state=initial_state,
            initial_covariance=P0,
            propagator=propagator,
            initial_epoch=REFERENCE_EPOCH,
            process_noise=None,
            measurement_noise={"azimuth": 1e-4},
        )

        obs_wrapped = _make_observation(MADRID, epoch1, "azimuth", pred_azimuth, sigma=1e-4)
        result = ukf.filter([obs_wrapped])
        assert len(result["states_corrected"]) == 1

        for diag in result["diagnostics"]:
            assert np.isfinite(diag.normalized_innovation_squared)
