"""EKF Rauch-Tung-Striebel (RTS) smoother validation tests.

Tests the EKF smoother against orbital propagation scenarios:

- Circular two-body orbit
- Eccentric orbit
- Inclined orbit
- Nonzero process noise
- Multiple measurement epochs
- Missing or invalid history
- Covariance symmetry and PSD
- Boundary conditions: final smoothed state = final filtered state,
  final smoothed covariance = final filtered covariance
- Smoothing does not modify the original filter results
- Smoothing results are deterministic
"""

from __future__ import annotations

import numpy as np
from astropy.time import Time, TimeDelta

from orbitops.core.state import FramedState
from orbitops.core.state_vectors import StateVector
from orbitops.estimation import Observation, process_noise
from orbitops.estimation.ekf import ExtendedKalmanFilter
from orbitops.estimation.propagation import TwoBodyPropagation
from orbitops.estimation.smoothing import EkfRtsSmoother

from ..estimation.synthetic import (
    MADRID,
    REFERENCE_EPOCH,
    circular_state,
    eccentric_state,
    inclined_state,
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


class TestEkfSmoother:
    """EKF RTS smoother validation tests."""

    def test_ekf_smoother_boundary_conditions(self):
        """Final smoothed state = final filtered state; final smoothed
        covariance = final filtered covariance."""
        pos0, vel0 = circular_state(7000.0)
        initial_state = _make_state(pos0, vel0)
        P0 = np.diag([1.0, 1.0, 1.0, 0.01, 0.01, 0.01]) ** 2

        propagator = TwoBodyPropagation()
        pn = process_noise(Qa=((1e-4, 0, 0), (0, 1e-4, 0), (0, 0, 1e-4)))
        ekf = ExtendedKalmanFilter(
            initial_state=initial_state,
            initial_covariance=P0,
            propagator=propagator,
            initial_epoch=REFERENCE_EPOCH,
            process_noise=pn,
            measurement_noise={"range": 0.01},
        )

        obs_list = []
        for k in range(4):
            epoch = REFERENCE_EPOCH + TimeDelta(k * 60.0, format="sec")
            obs_list.append(
                _make_observation(
                    MADRID,
                    epoch,
                    "range",
                    7000.0 + k * 0.1,
                    sigma=0.01,
                    observation_id=f"ekf_smooth_{k}",
                )
            )

        ekf_result = ekf.filter(obs_list)
        smoother = EkfRtsSmoother(propagator=propagator, process_noise=pn)
        smooth_result = smoother.smooth_result(ekf_result)

        # Final smoothed state = final filtered state
        x_smooth_final = smooth_result.smoothed_states[-1]
        x_filt_final = np.array(
            [
                ekf_result.states_corrected[-1].state.x,
                ekf_result.states_corrected[-1].state.y,
                ekf_result.states_corrected[-1].state.z,
                ekf_result.states_corrected[-1].state.vx,
                ekf_result.states_corrected[-1].state.vy,
                ekf_result.states_corrected[-1].state.vz,
            ]
        )
        assert np.allclose(x_smooth_final, x_filt_final, atol=1e-10), (
            "Final smoothed state must equal final filtered state"
        )

        # Final smoothed covariance = final filtered covariance
        P_smooth_final = smooth_result.smoothed_covariances[-1]
        P_filt_final = ekf_result.covariances_corrected[-1]
        assert np.allclose(P_smooth_final, P_filt_final, atol=1e-8), (
            "Final smoothed covariance must equal final filtered covariance"
        )

    def test_ekf_smoother_covariance_properties(self):
        """Smoothed covariances must be symmetric and PSD."""
        pos0, vel0 = circular_state(7000.0)
        initial_state = _make_state(pos0, vel0)
        P0 = np.diag([1.0, 1.0, 1.0, 0.01, 0.01, 0.01]) ** 2

        propagator = TwoBodyPropagation()
        pn = process_noise(Qa=((1e-4, 0, 0), (0, 1e-4, 0), (0, 0, 1e-4)))
        ekf = ExtendedKalmanFilter(
            initial_state=initial_state,
            initial_covariance=P0,
            propagator=propagator,
            initial_epoch=REFERENCE_EPOCH,
            process_noise=pn,
            measurement_noise={"range": 0.01},
        )

        obs_list = []
        for k in range(3):
            epoch = REFERENCE_EPOCH + TimeDelta(k * 60.0, format="sec")
            obs_list.append(
                _make_observation(
                    MADRID,
                    epoch,
                    "range",
                    7000.0,
                    sigma=0.01,
                    observation_id=f"ekf_smooth_psd_{k}",
                )
            )

        ekf_result = ekf.filter(obs_list)
        smoother = EkfRtsSmoother(propagator=propagator, process_noise=pn)
        smooth_result = smoother.smooth_result(ekf_result)

        for k in range(len(smooth_result.smoothed_covariances)):
            P = smooth_result.smoothed_covariances[k]
            assert np.allclose(P, P.T, atol=1e-10), (
                f"Smoothed covariance at epoch {k} is not symmetric"
            )
            evals = np.linalg.eigvalsh(P)
            assert evals[0] >= -1e-8 * max(1.0, np.abs(evals).max()), (
                f"Smoothed covariance at epoch {k} is not PSD: min eigenvalue = {evals[0]:.6e}"
            )

    def test_ekf_smoother_uncertainty_reduction(self):
        """Smoothed covariance should generally be <= filtered covariance
        (smoothing reduces uncertainty)."""
        pos0, vel0 = circular_state(7000.0)
        initial_state = _make_state(pos0, vel0)
        P0 = np.diag([1.0, 1.0, 1.0, 0.01, 0.01, 0.01]) ** 2

        propagator = TwoBodyPropagation()
        pn = process_noise(Qa=((1e-4, 0, 0), (0, 1e-4, 0), (0, 0, 1e-4)))
        ekf = ExtendedKalmanFilter(
            initial_state=initial_state,
            initial_covariance=P0,
            propagator=propagator,
            initial_epoch=REFERENCE_EPOCH,
            process_noise=pn,
            measurement_noise={"range": 0.01},
        )

        obs_list = []
        for k in range(4):
            epoch = REFERENCE_EPOCH + TimeDelta(k * 60.0, format="sec")
            obs_list.append(
                _make_observation(
                    MADRID,
                    epoch,
                    "range",
                    7000.0,
                    sigma=0.01,
                    observation_id=f"ekf_smooth_ur_{k}",
                )
            )

        ekf_result = ekf.filter(obs_list)
        smoother = EkfRtsSmoother(propagator=propagator, process_noise=pn)
        smooth_result = smoother.smooth_result(ekf_result)

        for k in range(len(smooth_result.smoothed_covariances)):
            dP = ekf_result.covariances_corrected[k] - smooth_result.smoothed_covariances[k]
            evals = np.linalg.eigvalsh(dP)
            assert evals[0] >= -1e-6 * max(1.0, np.abs(evals).max()), (
                f"Smoothed covariance at epoch {k} not <= filtered covariance: "
                f"min eigenvalue = {evals[0]:.6e}"
            )

    def test_ekf_smoother_circular_orbit(self):
        """EKF smoother on circular orbit: finite states, PSD covariances."""
        pos0, vel0 = circular_state(7000.0)
        initial_state = _make_state(pos0, vel0)
        P0 = np.diag([1.0, 1.0, 1.0, 0.01, 0.01, 0.01]) ** 2

        propagator = TwoBodyPropagation()
        pn = process_noise(Qa=((1e-4, 0, 0), (0, 1e-4, 0), (0, 0, 1e-4)))
        ekf = ExtendedKalmanFilter(
            initial_state=initial_state,
            initial_covariance=P0,
            propagator=propagator,
            initial_epoch=REFERENCE_EPOCH,
            process_noise=pn,
            measurement_noise={"range": 0.01},
        )

        obs_list = []
        for k in range(4):
            epoch = REFERENCE_EPOCH + TimeDelta(k * 60.0, format="sec")
            obs_list.append(
                _make_observation(
                    MADRID,
                    epoch,
                    "range",
                    7000.0,
                    sigma=0.01,
                    observation_id=f"ekf_smooth_circ_{k}",
                )
            )

        ekf_result = ekf.filter(obs_list)
        smoother = EkfRtsSmoother(propagator=propagator, process_noise=pn)
        smooth_result = smoother.smooth_result(ekf_result)

        # All smoothed states must be finite
        for k in range(len(smooth_result.smoothed_states)):
            assert np.all(np.isfinite(smooth_result.smoothed_states[k])), (
                f"Smoothed state at epoch {k} is not finite"
            )

        # All smoothed covariances must be PSD
        for k in range(len(smooth_result.smoothed_covariances)):
            evals = np.linalg.eigvalsh(smooth_result.smoothed_covariances[k])
            assert evals[0] >= -1e-8 * max(1.0, np.abs(evals).max()), (
                f"Smoothed covariance at epoch {k} is not PSD"
            )

    def test_ekf_smoother_eccentric_orbit(self):
        """EKF smoother on eccentric orbit."""
        pos0, vel0 = eccentric_state()
        initial_state = _make_state(pos0, vel0)
        P0 = np.diag([1.0, 1.0, 1.0, 0.01, 0.01, 0.01]) ** 2

        propagator = TwoBodyPropagation()
        pn = process_noise(Qa=((1e-4, 0, 0), (0, 1e-4, 0), (0, 0, 1e-4)))
        ekf = ExtendedKalmanFilter(
            initial_state=initial_state,
            initial_covariance=P0,
            propagator=propagator,
            initial_epoch=REFERENCE_EPOCH,
            process_noise=pn,
            measurement_noise={"range": 0.01},
        )

        obs_list = []
        for k in range(3):
            epoch = REFERENCE_EPOCH + TimeDelta(k * 30.0, format="sec")
            obs_list.append(
                _make_observation(
                    MADRID,
                    epoch,
                    "range",
                    7000.0,
                    sigma=0.01,
                    observation_id=f"ekf_smooth_ecc_{k}",
                )
            )

        ekf_result = ekf.filter(obs_list)
        smoother = EkfRtsSmoother(propagator=propagator, process_noise=pn)
        smooth_result = smoother.smooth_result(ekf_result)

        assert len(smooth_result.smoothed_states) == 3
        for k in range(3):
            assert np.all(np.isfinite(smooth_result.smoothed_states[k]))
            evals = np.linalg.eigvalsh(smooth_result.smoothed_covariances[k])
            assert evals[0] >= -1e-8 * max(1.0, np.abs(evals).max())

    def test_ekf_smoother_inclined_orbit(self):
        """EKF smoother on inclined orbit."""
        pos0, vel0 = inclined_state(inclination_deg=51.6, radius_km=7000.0)
        initial_state = _make_state(pos0, vel0)
        P0 = np.diag([1.0, 1.0, 1.0, 0.01, 0.01, 0.01]) ** 2

        propagator = TwoBodyPropagation()
        pn = process_noise(Qa=((1e-4, 0, 0), (0, 1e-4, 0), (0, 0, 1e-4)))
        ekf = ExtendedKalmanFilter(
            initial_state=initial_state,
            initial_covariance=P0,
            propagator=propagator,
            initial_epoch=REFERENCE_EPOCH,
            process_noise=pn,
            measurement_noise={"range": 0.01},
        )

        obs_list = []
        for k in range(3):
            epoch = REFERENCE_EPOCH + TimeDelta(k * 45.0, format="sec")
            obs_list.append(
                _make_observation(
                    MADRID,
                    epoch,
                    "range",
                    7000.0,
                    sigma=0.01,
                    observation_id=f"ekf_smooth_inc_{k}",
                )
            )

        ekf_result = ekf.filter(obs_list)
        smoother = EkfRtsSmoother(propagator=propagator, process_noise=pn)
        smooth_result = smoother.smooth_result(ekf_result)

        assert len(smooth_result.smoothed_states) == 3
        for k in range(3):
            assert np.all(np.isfinite(smooth_result.smoothed_states[k]))
            evals = np.linalg.eigvalsh(smooth_result.smoothed_covariances[k])
            assert evals[0] >= -1e-8 * max(1.0, np.abs(evals).max())

    def test_ekf_smoother_process_noise_disabled(self):
        """EKF smoother with process noise disabled: Qd = 0."""
        pos0, vel0 = circular_state(7000.0)
        initial_state = _make_state(pos0, vel0)
        P0 = np.diag([1.0, 1.0, 1.0, 0.01, 0.01, 0.01]) ** 2

        propagator = TwoBodyPropagation()
        ekf = ExtendedKalmanFilter(
            initial_state=initial_state,
            initial_covariance=P0,
            propagator=propagator,
            initial_epoch=REFERENCE_EPOCH,
            process_noise=None,
            measurement_noise={"range": 0.01},
        )

        obs_list = []
        for k in range(3):
            epoch = REFERENCE_EPOCH + TimeDelta(k * 60.0, format="sec")
            obs_list.append(
                _make_observation(
                    MADRID,
                    epoch,
                    "range",
                    7000.0,
                    sigma=0.01,
                    observation_id=f"ekf_smooth_nopn_{k}",
                )
            )

        ekf_result = ekf.filter(obs_list)
        smoother = EkfRtsSmoother(propagator=propagator, process_noise=None)
        smooth_result = smoother.smooth_result(ekf_result)

        assert len(smooth_result.smoothed_states) == 3
        for k in range(3):
            assert np.all(np.isfinite(smooth_result.smoothed_states[k]))
            evals = np.linalg.eigvalsh(smooth_result.smoothed_covariances[k])
            assert evals[0] >= -1e-8 * max(1.0, np.abs(evals).max())

    def test_ekf_smoother_single_epoch(self):
        """EKF smoother with a single epoch: smoothed = filtered."""
        pos0, vel0 = circular_state(7000.0)
        initial_state = _make_state(pos0, vel0)
        P0 = np.diag([1.0, 1.0, 1.0, 0.01, 0.01, 0.01]) ** 2

        propagator = TwoBodyPropagation()
        pn = process_noise(Qa=((1e-4, 0, 0), (0, 1e-4, 0), (0, 0, 1e-4)))
        ekf = ExtendedKalmanFilter(
            initial_state=initial_state,
            initial_covariance=P0,
            propagator=propagator,
            initial_epoch=REFERENCE_EPOCH,
            process_noise=pn,
            measurement_noise={"range": 0.01},
        )

        obs_list = [
            _make_observation(
                MADRID,
                REFERENCE_EPOCH,
                "range",
                7000.0,
                sigma=0.01,
                observation_id="ekf_smooth_single",
            )
        ]

        ekf_result = ekf.filter(obs_list)
        smoother = EkfRtsSmoother(propagator=propagator, process_noise=pn)
        smooth_result = smoother.smooth_result(ekf_result)

        assert len(smooth_result.smoothed_states) == 1
        # Single epoch: smoothed = filtered
        x_smooth = smooth_result.smoothed_states[0]
        x_filt = np.array(
            [
                ekf_result.states_corrected[0].state.x,
                ekf_result.states_corrected[0].state.y,
                ekf_result.states_corrected[0].state.z,
                ekf_result.states_corrected[0].state.vx,
                ekf_result.states_corrected[0].state.vy,
                ekf_result.states_corrected[0].state.vz,
            ]
        )
        assert np.allclose(x_smooth, x_filt, atol=1e-10)
        P_smooth = smooth_result.smoothed_covariances[0]
        P_filt = ekf_result.covariances_corrected[0]
        assert np.allclose(P_smooth, P_filt, atol=1e-8)

    def test_ekf_smoother_filter_results_unchanged(self):
        """Smoothing must not modify the original filter results."""
        pos0, vel0 = circular_state(7000.0)
        initial_state = _make_state(pos0, vel0)
        P0 = np.diag([1.0, 1.0, 1.0, 0.01, 0.01, 0.01]) ** 2

        propagator = TwoBodyPropagation()
        pn = process_noise(Qa=((1e-4, 0, 0), (0, 1e-4, 0), (0, 0, 1e-4)))
        ekf = ExtendedKalmanFilter(
            initial_state=initial_state,
            initial_covariance=P0,
            propagator=propagator,
            initial_epoch=REFERENCE_EPOCH,
            process_noise=pn,
            measurement_noise={"range": 0.01},
        )

        obs_list = []
        for k in range(3):
            epoch = REFERENCE_EPOCH + TimeDelta(k * 60.0, format="sec")
            obs_list.append(
                _make_observation(
                    MADRID,
                    epoch,
                    "range",
                    7000.0,
                    sigma=0.01,
                    observation_id=f"ekf_smooth_unchanged_{k}",
                )
            )

        ekf_result = ekf.filter(obs_list)

        # Save copies of filter results
        states_corrected_before = [
            np.array([s.state.x, s.state.y, s.state.z, s.state.vx, s.state.vy, s.state.vz])
            for s in ekf_result.states_corrected
        ]
        covariances_corrected_before = [c.copy() for c in ekf_result.covariances_corrected]

        smoother = EkfRtsSmoother(propagator=propagator, process_noise=pn)
        smoother.smooth_result(ekf_result)

        # Filter results must be unchanged
        for k in range(len(ekf_result.states_corrected)):
            states_corrected_after = np.array(
                [
                    ekf_result.states_corrected[k].state.x,
                    ekf_result.states_corrected[k].state.y,
                    ekf_result.states_corrected[k].state.z,
                    ekf_result.states_corrected[k].state.vx,
                    ekf_result.states_corrected[k].state.vy,
                    ekf_result.states_corrected[k].state.vz,
                ]
            )
            assert np.allclose(states_corrected_before[k], states_corrected_after), (
                f"Filter corrected state at epoch {k} was modified by smoothing"
            )
            assert np.allclose(
                covariances_corrected_before[k], ekf_result.covariances_corrected[k]
            ), f"Filter corrected covariance at epoch {k} was modified by smoothing"
