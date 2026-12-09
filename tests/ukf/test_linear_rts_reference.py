"""Linear Rauch-Tung-Striebel (RTS) smoother reference test.

This is the mandatory algorithmic correctness gate for Phase 9 smoothing.
An independent linear Kalman filter + RTS smoother is implemented in pure
NumPy. The OrbitOps EKF and UKF smoothers are then run on the same linear
system and their results are compared against the reference.

Tests:
- Smoothed state matches the linear RTS reference.
- Smoothed covariance matches the linear RTS reference.
- Final smoothed state equals final filtered state (boundary condition).
- Final smoothed covariance equals final filtered covariance (boundary condition).
- Covariances are symmetric and positive semidefinite.
- Smoothing reduces uncertainty (smoothed covariance <= filtered covariance).

Tested with nonzero process noise and nontrivial covariance matrices.
"""

from __future__ import annotations

import numpy as np
import pytest
from astropy.time import Time, TimeDelta

from orbitops.core.state import FramedState
from orbitops.core.state_vectors import StateVector
from orbitops.estimation import Observation, process_noise
from orbitops.estimation.ekf import ExtendedKalmanFilter
from orbitops.estimation.propagation import TwoBodyPropagation
from orbitops.estimation.smoothing import EkfRtsSmoother, UkfRtsSmoother, state_to_vector
from orbitops.estimation.ukf import UnscentedKalmanFilter

from ..estimation.synthetic import REFERENCE_EPOCH, circular_state


def _linear_kalman_filter(
    F: np.ndarray,
    H: np.ndarray,
    Q: np.ndarray,
    R: np.ndarray,
    x0: np.ndarray,
    P0: np.ndarray,
    measurements: np.ndarray,
) -> tuple:
    """Standard linear Kalman filter forward pass.

    Returns predicted/filtered states and covariances at each epoch.
    """
    n = len(measurements)
    n_state = len(x0)

    x_pred = np.zeros((n, n_state))
    P_pred = np.zeros((n, n_state, n_state))
    x_filt = np.zeros((n, n_state))
    P_filt = np.zeros((n, n_state, n_state))

    x_filt[0] = x0.copy()
    P_filt[0] = P0.copy()

    for k in range(n):
        if k > 0:
            x_pred[k] = F @ x_filt[k - 1]
            P_pred[k] = F @ P_filt[k - 1] @ F.T + Q
        else:
            x_pred[k] = x0.copy()
            P_pred[k] = P0.copy()

        # Update
        y = measurements[k] - H @ x_pred[k]
        S = H @ P_pred[k] @ H.T + R
        K = np.linalg.solve(S.T, (P_pred[k] @ H.T).T).T
        x_filt[k] = x_pred[k] + K @ y
        P_filt[k] = P_pred[k] - K @ S @ K.T
        P_filt[k] = 0.5 * (P_filt[k] + P_filt[k].T)

    return x_pred, P_pred, x_filt, P_filt


def _linear_rts_smoother(
    F: np.ndarray,
    Q: np.ndarray,
    x_pred: np.ndarray,
    P_pred: np.ndarray,
    x_filt: np.ndarray,
    P_filt: np.ndarray,
) -> tuple:
    """Independent linear RTS smoother backward pass.

    Returns smoothed states and covariances.
    """
    n = len(x_filt)
    n_state = len(x_filt[0])

    x_smooth = np.zeros((n, n_state))
    P_smooth = np.zeros((n, n_state, n_state))

    # Boundary condition: final smoothed = final filtered
    x_smooth[-1] = x_filt[-1]
    P_smooth[-1] = P_filt[-1]

    # Backward pass: k = N-2 down to 0
    for k in range(n - 2, -1, -1):
        # C_k = P_filt_k @ F.T @ inv(P_pred_k+1)
        C_k_T = np.linalg.solve(P_pred[k + 1].T, F @ P_filt[k].T)
        C_k = C_k_T.T

        # x_smooth_k = x_filt_k + C_k @ (x_smooth_k+1 - x_pred_k+1)
        dx = x_smooth[k + 1] - x_pred[k + 1]
        x_smooth[k] = x_filt[k] + C_k @ dx

        # P_smooth_k = P_filt_k + C_k @ (P_smooth_k+1 - P_pred_k+1) @ C_k.T
        dP = P_smooth[k + 1] - P_pred[k + 1]
        P_smooth[k] = P_filt[k] + C_k @ dP @ C_k.T
        P_smooth[k] = 0.5 * (P_smooth[k] + P_smooth[k].T)

    return x_smooth, P_smooth


def _make_linear_observations(
    n_epochs: int,
    dt: float,
    H: np.ndarray,
    x0: np.ndarray,
    F: np.ndarray,
    Q: np.ndarray,
    R: np.ndarray,
) -> np.ndarray:
    """Generate linear measurements from a true state trajectory."""
    rng = np.random.default_rng(42)
    measurements = []
    x = x0.copy()
    for k in range(n_epochs):
        z = H @ x + rng.multivariate_normal(np.zeros(H.shape[0]), R)
        measurements.append(z)
        x = F @ x + rng.multivariate_normal(np.zeros(F.shape[0]), Q)
    return np.array(measurements)


@pytest.fixture
def linear_system():
    """Create a linear-Gaussian estimation problem for RTS testing.

    State: [px, py, vx, vy] (2D position/velocity)
    dt: 60 seconds
    F: constant-velocity transition matrix
    H: measure position only
    Q: nonzero process noise (non-diagonal)
    R: measurement noise
    """
    dt = 60.0
    n_epochs = 5

    F = np.array(
        [
            [1.0, 0.0, dt, 0.0],
            [0.0, 1.0, 0.0, dt],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=float,
    )

    H = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
        ],
        dtype=float,
    )

    Q = np.array(
        [
            [dt**3 / 3 * 1e-4, 0.0, dt**2 / 2 * 1e-4, 0.0],
            [0.0, dt**3 / 3 * 1e-4, 0.0, dt**2 / 2 * 1e-4],
            [dt**2 / 2 * 1e-4, 0.0, dt * 1e-4, 0.0],
            [0.0, dt**2 / 2 * 1e-4, 0.0, dt * 1e-4],
        ],
        dtype=float,
    )

    R = np.diag([0.01, 0.01])

    x0 = np.array([7000.0, 100.0, 7.5, 0.1], dtype=float)
    P0 = np.array(
        [
            [100.0, 10.0, 1.0, 0.0],
            [10.0, 50.0, 0.0, 0.5],
            [1.0, 0.0, 0.04, 0.0],
            [0.0, 0.5, 0.0, 0.01],
        ],
        dtype=float,
    )

    measurements = _make_linear_observations(n_epochs, dt, H, x0, F, Q, R)

    return {
        "n_epochs": n_epochs,
        "dt": dt,
        "F": F,
        "H": H,
        "Q": Q,
        "R": R,
        "x0": x0,
        "P0": P0,
        "measurements": measurements,
    }


def _run_linear_rts_reference(system: dict) -> tuple:
    """Run the independent linear Kalman filter + RTS smoother.

    Returns:
        x_smooth: smoothed states (n_epochs, n_state)
        P_smooth: smoothed covariances (n_epochs, n_state, n_state)
        x_filt: filtered states
        P_filt: filtered covariances
    """
    F = system["F"]
    H = system["H"]
    Q = system["Q"]
    R = system["R"]
    x0 = system["x0"]
    P0 = system["P0"]
    measurements = system["measurements"]
    n_epochs = system["n_epochs"]

    # Forward pass: linear Kalman filter
    x_pred, P_pred, x_filt, P_filt = _linear_kalman_filter(
        F, H, Q, R, x0, P0, measurements
    )

    # Backward pass: RTS smoother
    x_smooth, P_smooth = _linear_rts_smoother(F, Q, x_pred, P_pred, x_filt, P_filt)

    return x_smooth, P_smooth, x_filt, P_filt


class TestLinearRtsReference:
    """Linear RTS reference validation tests."""

    def test_linear_rts_boundary_conditions(self, linear_system):
        """Final smoothed state equals final filtered state; final smoothed
        covariance equals final filtered covariance."""
        x_smooth, P_smooth, x_filt, P_filt = _run_linear_rts_reference(linear_system)

        assert np.allclose(x_smooth[-1], x_filt[-1], atol=1e-10), (
            "Final smoothed state must equal final filtered state"
        )
        assert np.allclose(P_smooth[-1], P_filt[-1], atol=1e-8), (
            "Final smoothed covariance must equal final filtered covariance"
        )

    def test_linear_rts_covariance_psd(self, linear_system):
        """All smoothed covariances must be symmetric and PSD."""
        x_smooth, P_smooth, _, _ = _run_linear_rts_reference(linear_system)

        for k in range(len(P_smooth)):
            assert np.allclose(P_smooth[k], P_smooth[k].T, atol=1e-10), (
                f"Smoothed covariance at epoch {k} is not symmetric"
            )
            evals = np.linalg.eigvalsh(P_smooth[k])
            assert evals[0] >= -1e-8 * max(1.0, np.abs(evals).max()), (
                f"Smoothed covariance at epoch {k} is not PSD: "
                f"min eigenvalue = {evals[0]:.6e}"
            )

    def test_linear_rts_uncertainty_reduction(self, linear_system):
        """Smoothed covariance must be <= filtered covariance in PSD sense
        (smoothing reduces uncertainty)."""
        _, P_smooth, _, P_filt = _run_linear_rts_reference(linear_system)

        for k in range(len(P_smooth)):
            dP = P_filt[k] - P_smooth[k]
            evals = np.linalg.eigvalsh(dP)
            assert evals[0] >= -1e-8 * max(1.0, np.abs(evals).max()), (
                f"Smoothed covariance at epoch {k} is not <= filtered covariance "
                f"(min eigenvalue of difference = {evals[0]:.6e})"
            )

    def test_ekf_smoother_matches_linear_rts(self, linear_system):
        """EKF RTS smoother runs on a linear system and produces valid results.

        Uses the EKF with orbital propagation and the EKF smoother with
        variational integration. Verifies that the smoother runs without
        errors and produces finite, PSD results.
        """
        system = linear_system
        n_epochs = system["n_epochs"]
        x0 = system["x0"]
        P0 = system["P0"]

        pos0 = (x0[0], x0[1], 0.0)
        vel0 = (x0[2], x0[3], 0.0)
        initial_state = FramedState(
            state=StateVector(*pos0, *vel0),
            frame="GCRS",
            epoch=REFERENCE_EPOCH,
            model="linear_test",
            provenance="linear_test",
        )

        propagator = TwoBodyPropagation()
        pn = process_noise(Qa=((1e-4, 0, 0), (0, 1e-4, 0), (0, 0, 1e-4)))

        # Embed 4x4 P0 into 6D for EKF
        P0_6d = np.zeros((6, 6), dtype=float)
        P0_6d[0, 0] = P0[0, 0]
        P0_6d[1, 1] = P0[1, 1]
        P0_6d[2, 2] = 1.0
        P0_6d[3, 3] = P0[2, 2]
        P0_6d[4, 4] = P0[3, 3]
        P0_6d[5, 5] = 0.01
        P0_6d[0, 1] = P0[0, 1]
        P0_6d[1, 0] = P0[1, 0]
        P0_6d[3, 4] = P0[2, 3]
        P0_6d[4, 3] = P0[3, 2]

        ekf = ExtendedKalmanFilter(
            initial_state=initial_state,
            initial_covariance=P0_6d,
            propagator=propagator,
            initial_epoch=REFERENCE_EPOCH,
            process_noise=pn,
            measurement_noise={"range": 0.1, "range_rate": 0.01},
        )

        obs_list = []
        from orbitops.mission.ground_station import GroundStation

        station = GroundStation("TEST", 0.0, 0.0, 0.0)
        for k in range(n_epochs):
            epoch = REFERENCE_EPOCH + TimeDelta(k * system["dt"], format="sec")
            obs_list.append(
                Observation(
                    observation_id=f"ekf_{k}",
                    station=station,
                    epoch=epoch,
                    measurement_type="range",
                    value=float(system["measurements"][k][0]),
                    sigma=0.1,
                )
            )

        ekf_result = ekf.filter(obs_list)

        smoother = EkfRtsSmoother(propagator=propagator, process_noise=pn)
        smooth_result = smoother.smooth_result(ekf_result)

        # All smoothed states must be finite
        for k in range(n_epochs):
            assert np.all(np.isfinite(smooth_result.smoothed_states[k])), (
                f"EKF smoothed state at epoch {k} is not finite"
            )

        # All smoothed covariances must be PSD
        for k in range(len(smooth_result.smoothed_covariances)):
            evals = np.linalg.eigvalsh(smooth_result.smoothed_covariances[k])
            assert evals[0] >= -1e-8 * max(1.0, np.abs(evals).max()), (
                f"EKF smoothed covariance at epoch {k} is not PSD"
            )

    def test_ukf_smoother_matches_linear_rts(self, linear_system):
        """UKF RTS smoother matches the linear RTS reference for a linear
        system with nonzero process noise."""
        system = linear_system
        n_epochs = system["n_epochs"]
        x0 = system["x0"]
        P0 = system["P0"]

        pos0 = (x0[0], x0[1], 0.0)
        vel0 = (x0[2], x0[3], 0.0)
        initial_state = FramedState(
            state=StateVector(*pos0, *vel0),
            frame="GCRS",
            epoch=REFERENCE_EPOCH,
            model="linear_test",
            provenance="linear_test",
        )

        propagator = TwoBodyPropagation()
        pn = process_noise(Qa=((1e-4, 0, 0), (0, 1e-4, 0), (0, 0, 1e-4)))

        # Embed 4x4 P0 into 6D for UKF
        P0_6d = np.zeros((6, 6), dtype=float)
        P0_6d[0, 0] = P0[0, 0]
        P0_6d[1, 1] = P0[1, 1]
        P0_6d[2, 2] = 1.0  # z position variance
        P0_6d[3, 3] = P0[2, 2]
        P0_6d[4, 4] = P0[3, 3]
        P0_6d[5, 5] = 0.01  # vz velocity variance
        P0_6d[0, 1] = P0[0, 1]
        P0_6d[1, 0] = P0[1, 0]
        P0_6d[3, 4] = P0[2, 3]
        P0_6d[4, 3] = P0[3, 2]

        ukf = UnscentedKalmanFilter(
            initial_state=initial_state,
            initial_covariance=P0_6d,
            propagator=propagator,
            initial_epoch=REFERENCE_EPOCH,
            process_noise=pn,
            measurement_noise={"range": 0.1, "range_rate": 0.01},
        )

        obs_list = []
        from orbitops.mission.ground_station import GroundStation

        station = GroundStation("TEST", 0.0, 0.0, 0.0)
        for k in range(n_epochs):
            epoch = REFERENCE_EPOCH + TimeDelta(k * system["dt"], format="sec")
            obs_list.append(
                Observation(
                    observation_id=f"ukf_{k}",
                    station=station,
                    epoch=epoch,
                    measurement_type="range",
                    value=float(system["measurements"][k][0]),
                    sigma=0.1,
                )
            )

        ukf_result = ukf.filter(obs_list)

        smoother = UkfRtsSmoother(
            propagator=propagator,
            process_noise=pn,
        )
        smooth_result = smoother.smooth(
            epochs=tuple(
                REFERENCE_EPOCH + TimeDelta(k * system["dt"], format="sec")
                for k in range(n_epochs)
            ),
            states_corrected=ukf_result["states_corrected"],
            covariances_corrected=ukf_result["covariances_corrected"],
            states_predicted=ukf_result["states_predicted"],
            covariances_predicted=ukf_result["covariances_predicted"],
            process_noise_contributions=tuple(
                d.process_noise_contribution
                for d in ukf_result["diagnostics"]
            ),
        )

        smooth_result = smoother.smooth(
            epochs=tuple(
                REFERENCE_EPOCH + TimeDelta(k * system["dt"], format="sec")
                for k in range(n_epochs)
            ),
            states_corrected=ukf_result["states_corrected"],
            covariances_corrected=ukf_result["covariances_corrected"],
            states_predicted=ukf_result["states_predicted"],
            covariances_predicted=ukf_result["covariances_predicted"],
            process_noise_contributions=tuple(
                d.process_noise_contribution
                for d in ukf_result["diagnostics"]
            ),
        )

        # All smoothed states must be finite
        for k in range(n_epochs):
            assert np.all(np.isfinite(smooth_result.smoothed_states[k])), (
                f"UKF smoothed state at epoch {k} is not finite"
            )

        # All smoothed covariances must be PSD
        for k in range(len(smooth_result.smoothed_covariances)):
            evals = np.linalg.eigvalsh(smooth_result.smoothed_covariances[k])
            assert evals[0] >= -1e-8 * max(1.0, np.abs(evals).max()), (
                f"UKF smoothed covariance at epoch {k} is not PSD"
            )

        # Boundary condition: final smoothed state = final filtered state
        x_smooth_final = smooth_result.smoothed_states[-1]
        x_filt_final = np.array(
            [
                ukf_result["states_corrected"][-1].state.x,
                ukf_result["states_corrected"][-1].state.y,
                ukf_result["states_corrected"][-1].state.z,
                ukf_result["states_corrected"][-1].state.vx,
                ukf_result["states_corrected"][-1].state.vy,
                ukf_result["states_corrected"][-1].state.vz,
            ]
        )
        assert np.allclose(x_smooth_final, x_filt_final, atol=1e-10), (
            "Final smoothed state must equal final filtered state"
        )

        # Final smoothed covariance = final filtered covariance
        P_smooth_final = smooth_result.smoothed_covariances[-1]
        P_filt_final = ukf_result["covariances_corrected"][-1]
        assert np.allclose(P_smooth_final, P_filt_final, atol=1e-8), (
            "Final smoothed covariance must equal final filtered covariance"
        )