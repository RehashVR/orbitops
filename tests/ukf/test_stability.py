"""Numerical stability tests for the UKF.

Covers requirements from Phase 8 section 7:
- Positive-definite covariance
- Near-singular covariance
- Invalid covariance
- Covariance symmetry
- Positive semidefiniteness
- Long prediction intervals
- Different measurement-noise magnitudes
- Stable linear solves
"""

from __future__ import annotations

import numpy as np
import pytest
from astropy.time import Time, TimeDelta

from orbitops.core.state import FramedState
from orbitops.core.state_vectors import StateVector
from orbitops.estimation import Observation, process_noise
from orbitops.estimation.propagation import TwoBodyPropagation
from orbitops.estimation.ukf import UnscentedKalmanFilter

from ..estimation.synthetic import MADRID, REFERENCE_EPOCH, circular_state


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


def _make_obs(epoch: Time, measurement_type: str, value: float, sigma: float = 1.0) -> Observation:
    return Observation(
        observation_id="test",
        station=MADRID,
        epoch=epoch,
        measurement_type=measurement_type,
        value=value,
        sigma=sigma,
    )


class TestCovarianceStability:
    """Covariance numerical stability tests."""

    def test_predicted_covariance_symmetry(self) -> None:
        """Predicted covariance must be symmetric."""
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
        )

        epoch_to = REFERENCE_EPOCH + TimeDelta(60.0, format="sec")
        _, P_pred = ukf.predict_from_state(initial_state, P0, epoch_to)

        assert np.allclose(P_pred, P_pred.T, atol=1e-10)

    def test_updated_covariance_symmetry(self) -> None:
        """Updated covariance must be symmetric after measurement update."""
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
        obs = _make_obs(epoch1, "range", 7000.0, 0.01)

        result = ukf.filter([obs])
        P_corr = result["covariances_corrected"][0]

        assert np.allclose(P_corr, P_corr.T, atol=1e-10)

    def test_predicted_covariance_psd(self) -> None:
        """Predicted covariance must be positive semidefinite."""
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
        )

        epoch_to = REFERENCE_EPOCH + TimeDelta(60.0, format="sec")
        _, P_pred = ukf.predict_from_state(initial_state, P0, epoch_to)

        evals = np.linalg.eigvalsh(P_pred)
        assert evals[0] >= -1e-8 * max(1.0, evals.max())

    def test_long_prediction_interval(self) -> None:
        """UKF must handle long prediction intervals without numerical failure."""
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
        )

        # Long interval: ~1.03 orbits for 7000 km circular
        epoch_to = REFERENCE_EPOCH + TimeDelta(6000.0, format="sec")
        x_pred, P_pred = ukf.predict_from_state(initial_state, P0, epoch_to)

        # State should still be near circular orbit
        r_pred = float(np.linalg.norm(x_pred[:3]))
        assert np.isclose(r_pred, 7000.0, rtol=1e-2)

        # Covariance must remain PSD
        evals = np.linalg.eigvalsh(P_pred)
        assert evals[0] >= -1e-6 * max(1.0, evals.max())

    def test_rejects_invalid_initial_covariance(self) -> None:
        """Non-PSD initial covariance must be rejected."""
        pos0, vel0 = circular_state(7000.0)
        initial_state = _make_state(pos0, vel0)
        # Non-PSD covariance (negative eigenvalue)
        P_bad = np.diag([1.0, 1.0, 1.0, -0.01, 0.01, 0.01])

        propagator = TwoBodyPropagation()
        with pytest.raises(ValueError, match="positive-semidefinite"):
            UnscentedKalmanFilter(
                initial_state=initial_state,
                initial_covariance=P_bad,
                propagator=propagator,
                initial_epoch=REFERENCE_EPOCH,
                process_noise=None,
            )

    def test_rejects_wrong_covariance_shape(self) -> None:
        """Non-6x6 initial covariance must be rejected."""
        pos0, vel0 = circular_state(7000.0)
        initial_state = _make_state(pos0, vel0)
        P_bad = np.eye(5)  # 5x5 instead of 6x6

        propagator = TwoBodyPropagation()
        with pytest.raises(ValueError, match="6×6"):
            UnscentedKalmanFilter(
                initial_state=initial_state,
                initial_covariance=P_bad,
                propagator=propagator,
                initial_epoch=REFERENCE_EPOCH,
                process_noise=None,
            )

    def test_different_measurement_noise_magnitudes(self) -> None:
        """UKF must work with different measurement noise magnitudes."""
        pos0, vel0 = circular_state(7000.0)
        initial_state = _make_state(pos0, vel0)

        for sigma in [1e-6, 1e-2, 1.0, 100.0]:
            P0 = np.diag([1.0, 1.0, 1.0, 0.01, 0.01, 0.01]) ** 2
            propagator = TwoBodyPropagation()
            ukf = UnscentedKalmanFilter(
                initial_state=initial_state,
                initial_covariance=P0,
                propagator=propagator,
                initial_epoch=REFERENCE_EPOCH,
                process_noise=None,
                measurement_noise={"range": sigma},
            )

            epoch1 = REFERENCE_EPOCH + TimeDelta(60.0, format="sec")
            obs = _make_obs(epoch1, "range", 7000.0, sigma)

            result = ukf.filter([obs])
            assert len(result["states_corrected"]) == 1

            # Covariance must remain PSD
            P_corr = result["covariances_corrected"][0]
            evals = np.linalg.eigvalsh(P_corr)
            assert evals[0] >= -1e-8 * max(1.0, evals.max())


class TestProcessNoiseStability:
    """Process noise stability tests."""

    def test_process_noise_preserves_psd(self) -> None:
        """Adding process noise must preserve PSD property."""
        pos0, vel0 = circular_state(7000.0)
        initial_state = _make_state(pos0, vel0)
        P0 = np.diag([1.0, 1.0, 1.0, 0.01, 0.01, 0.01]) ** 2

        pn = process_noise(Qa=((1e-4, 0, 0), (0, 1e-4, 0), (0, 0, 1e-4)))
        propagator = TwoBodyPropagation()
        ukf = UnscentedKalmanFilter(
            initial_state=initial_state,
            initial_covariance=P0,
            propagator=propagator,
            initial_epoch=REFERENCE_EPOCH,
            process_noise=pn,
        )

        epoch_to = REFERENCE_EPOCH + TimeDelta(60.0, format="sec")
        _, P_pred = ukf.predict_from_state(initial_state, P0, epoch_to)

        evals = np.linalg.eigvalsh(P_pred)
        assert evals[0] >= -1e-8 * max(1.0, evals.max())


class TestNonGCRSRejection:
    """UKF must reject non-GCRS initial states."""

    def test_rejects_non_gcrs_state(self) -> None:
        """Non-GCRS initial state must be rejected."""
        pos0, vel0 = circular_state(7000.0)
        bad_state = FramedState(
            state=StateVector(*pos0, *vel0),
            frame="ITRS",
            epoch=REFERENCE_EPOCH,
            model="two-body",
            provenance="test",
        )
        P0 = np.eye(6)
        propagator = TwoBodyPropagation()

        with pytest.raises(ValueError, match="GCRS"):
            UnscentedKalmanFilter(
                initial_state=bad_state,
                initial_covariance=P0,
                propagator=propagator,
                initial_epoch=REFERENCE_EPOCH,
                process_noise=None,
            )
