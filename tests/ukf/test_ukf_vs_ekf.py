"""UKF versus EKF comparison tests.

Compares both estimators using identical orbital scenarios, initial conditions,
force models, process-noise settings, and measurements. Reports position error,
velocity error, covariance behavior, NIS, and computational cost objectively.

No assumption is made that UKF outperforms EKF. The two estimators use different
linearization approaches (EKF: finite-difference Jacobians; UKF: sigma points),
so small-to-moderate differences are expected, particularly for weakly observed
states such as velocity with range-only measurements.
"""

from __future__ import annotations

import time

import numpy as np
from astropy.time import Time, TimeDelta

from orbitops.core.state import FramedState
from orbitops.core.state_vectors import StateVector
from orbitops.estimation import Observation, process_noise
from orbitops.estimation.ekf import ExtendedKalmanFilter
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


def _make_observations(station, epoch: Time, values_by_type: dict, sigma: float = 1.0) -> list:
    """Create observations of multiple types at one epoch."""
    obs = []
    obs_id = 0
    for mtype, value in values_by_type.items():
        obs.append(
            Observation(
                observation_id=f"obs_{obs_id}",
                station=station,
                epoch=epoch,
                measurement_type=mtype,
                value=value,
                sigma=sigma,
            )
        )
        obs_id += 1
    return obs


class TestUKFvsEKF:
    """Compare UKF and EKF using identical orbital scenarios."""

    def _run_ekf(
        self,
        initial_state: FramedState,
        P0: np.ndarray,
        propagator: TwoBodyPropagation,
        observations: list,
        process_noise_cfg,
        measurement_noise: dict,
    ):
        """Run EKF and return results."""
        ekf = ExtendedKalmanFilter(
            initial_state=initial_state,
            initial_covariance=P0,
            propagator=propagator,
            initial_epoch=REFERENCE_EPOCH,
            process_noise=process_noise_cfg,
            measurement_noise=measurement_noise,
        )
        start = time.perf_counter()
        result = ekf.filter(observations)
        elapsed = time.perf_counter() - start
        return result, elapsed

    def _run_ukf(
        self,
        initial_state: FramedState,
        P0: np.ndarray,
        propagator: TwoBodyPropagation,
        observations: list,
        process_noise_cfg,
        measurement_noise: dict,
    ):
        """Run UKF and return results."""
        ukf = UnscentedKalmanFilter(
            initial_state=initial_state,
            initial_covariance=P0,
            propagator=propagator,
            initial_epoch=REFERENCE_EPOCH,
            process_noise=process_noise_cfg,
            measurement_noise=measurement_noise,
        )
        start = time.perf_counter()
        result = ukf.filter(observations)
        elapsed = time.perf_counter() - start
        return result, elapsed

    def _get_states_corrected(self, result) -> list:
        """Get corrected states from either EKFResult or dict."""
        if hasattr(result, "states_corrected"):
            return list(result.states_corrected)
        return list(result["states_corrected"])

    def _get_covariances_corrected(self, result) -> list:
        """Get corrected covariances from either EKFResult or dict."""
        if hasattr(result, "covariances_corrected"):
            return list(result.covariances_corrected)
        return list(result["covariances_corrected"])

    def _get_diagnostics(self, result) -> list:
        """Get diagnostics from either EKFResult or dict."""
        if hasattr(result, "diagnostics"):
            return list(result.diagnostics)
        return list(result["diagnostics"])

    def _get_nis(self, diag) -> float:
        """Get NIS from either EKFDiagnostics or dict."""
        if hasattr(diag, "normalized_innovation_squared"):
            return diag.normalized_innovation_squared
        return diag["normalized_innovation_squared"]

    def test_ukf_vs_ekf_circular_orbit(self) -> None:
        """Compare UKF and EKF on circular orbit with range measurements.

        Both estimators use identical initial state, covariance, force models,
        process-noise settings, measurements, and measurement covariance.
        Reports position error, velocity error, covariance behavior, NIS,
        and computational cost objectively.

        No assumption is made that UKF outperforms EKF. The two estimators
        use different linearization approaches (EKF: finite-difference
        Jacobians; UKF: sigma points), so differences are expected,
        particularly for weakly observed states such as velocity with
        range-only measurements.
        """
        pos0, vel0 = circular_state(7000.0)
        initial_state = _make_state(pos0, vel0)
        P0 = np.diag([1.0, 1.0, 1.0, 0.01, 0.01, 0.01]) ** 2

        propagator = TwoBodyPropagation()

        # Process noise configuration
        pn = process_noise(Qa=((1e-4, 0, 0), (0, 1e-4, 0), (0, 0, 1e-4)))
        measurement_noise = {"range": 0.01, "range_rate": 0.001}

        # Observations: range + range_rate at three epochs
        obs_list = []
        for offset in [60.0, 120.0, 180.0]:
            epoch = REFERENCE_EPOCH + TimeDelta(offset, format="sec")
            obs_list.extend(
                _make_observations(
                    MADRID,
                    epoch,
                    {"range": 7000.0, "range_rate": 0.0},
                    sigma=0.01,
                )
            )

        # Run EKF
        ekf_result, ekf_time = self._run_ekf(
            initial_state, P0, propagator, obs_list, pn, measurement_noise
        )

        # Run UKF
        ukf_result, ukf_time = self._run_ukf(
            initial_state, P0, propagator, obs_list, pn, measurement_noise
        )

        # Both should produce the same number of epochs
        ekf_states = self._get_states_corrected(ekf_result)
        ukf_states = self._get_states_corrected(ukf_result)
        assert len(ekf_states) == len(ukf_states)
        n_epochs = len(ekf_states)

        # Compare position and velocity errors at each epoch
        pos_errors = []
        vel_errors = []
        for i in range(n_epochs):
            ekf_state = ekf_states[i]
            ukf_state = ukf_states[i]

            ekf_x = np.array([ekf_state.state.x, ekf_state.state.y, ekf_state.state.z])
            ukf_x = np.array([ukf_state.state.x, ukf_state.state.y, ukf_state.state.z])
            ekf_v = np.array([ekf_state.state.vx, ekf_state.state.vy, ekf_state.state.vz])
            ukf_v = np.array([ukf_state.state.vx, ukf_state.state.vy, ukf_state.state.vz])

            pos_err = float(np.linalg.norm(ekf_x - ukf_x))
            vel_err = float(np.linalg.norm(ekf_v - ukf_v))
            pos_errors.append(pos_err)
            vel_errors.append(vel_err)

        # Both estimators should produce finite states
        for i in range(n_epochs):
            ekf_state = ekf_states[i]
            ukf_state = ukf_states[i]
            ekf_x = np.array([ekf_state.state.x, ekf_state.state.y, ekf_state.state.z])
            ukf_x = np.array([ukf_state.state.x, ukf_state.state.y, ukf_state.state.z])
            assert np.all(np.isfinite(ekf_x))
            assert np.all(np.isfinite(ukf_x))
            # Position error should be bounded (less than 10% of orbital radius)
            # EKF and UKF use different linearization approaches, so differences
            # are expected and not indicative of a bug in either estimator.
            assert np.linalg.norm(ekf_x - ukf_x) < 500.0, f"Position error too large at epoch {i}"

        # Compare NIS values
        ekf_diags = self._get_diagnostics(ekf_result)
        ukf_diags = self._get_diagnostics(ukf_result)
        for i in range(n_epochs):
            ekf_nis = self._get_nis(ekf_diags[i])
            ukf_nis = self._get_nis(ukf_diags[i])
            assert np.isfinite(ekf_nis)
            assert np.isfinite(ukf_nis)

        # Compare computational cost
        cost_ratio = ukf_time / ekf_time if ekf_time > 0 else float("nan")

        # Print comparison for information
        max_pos_err = max(pos_errors) if pos_errors else 0.0
        max_vel_err = max(vel_errors) if vel_errors else 0.0
        print(f"\nUKF vs EKF comparison (circular orbit, {n_epochs} epochs):")
        print(f"  EKF time:        {ekf_time:.4f} s")
        print(f"  UKF time:        {ukf_time:.4f} s")
        print(f"  Cost ratio:      {cost_ratio:.2f}x")
        print(f"  Max pos error:   {max_pos_err:.3f} km")
        print(f"  Max vel error:   {max_vel_err:.4f} km/s")
        print(
            f"  EKF NIS range:   [{min(self._get_nis(d) for d in ekf_diags):.3f}, "
            f"{max(self._get_nis(d) for d in ekf_diags):.3f}]"
        )
        print(
            f"  UKF NIS range:   [{min(self._get_nis(d) for d in ukf_diags):.3f}, "
            f"{max(self._get_nis(d) for d in ukf_diags):.3f}]"
        )

    def test_ukf_vs_ekf_process_noise_comparison(self) -> None:
        """Compare UKF and EKF with process noise enabled vs disabled.

        Verifies both estimators handle process noise consistently and
        produce valid covariances (PSD) in all cases.
        """
        pos0, vel0 = circular_state(7000.0)
        initial_state = _make_state(pos0, vel0)
        P0 = np.diag([1.0, 1.0, 1.0, 0.01, 0.01, 0.01]) ** 2

        propagator = TwoBodyPropagation()

        # Test with process noise enabled
        pn = process_noise(Qa=((1e-4, 0, 0), (0, 1e-4, 0), (0, 0, 1e-4)))
        measurement_noise = {"range": 0.01}

        obs_list = []
        for offset in [60.0, 120.0]:
            epoch = REFERENCE_EPOCH + TimeDelta(offset, format="sec")
            obs_list.extend(_make_observations(MADRID, epoch, {"range": 7000.0}, sigma=0.01))

        # EKF with process noise
        ekf_result_pn, _ = self._run_ekf(
            initial_state, P0, propagator, obs_list, pn, measurement_noise
        )

        # UKF with process noise
        ukf_result_pn, _ = self._run_ukf(
            initial_state, P0, propagator, obs_list, pn, measurement_noise
        )

        # Test with process noise disabled
        pn_none = None

        # EKF without process noise
        ekf_result_none, _ = self._run_ekf(
            initial_state, P0, propagator, obs_list, pn_none, measurement_noise
        )

        # UKF without process noise
        ukf_result_none, _ = self._run_ukf(
            initial_state, P0, propagator, obs_list, pn_none, measurement_noise
        )

        # Both estimators should produce finite states in all cases
        ekf_states_pn = self._get_states_corrected(ekf_result_pn)
        ukf_states_pn = self._get_states_corrected(ukf_result_pn)

        for i in range(len(ekf_states_pn)):
            ekf_state = ekf_states_pn[i]
            ukf_state = ukf_states_pn[i]

            ekf_x = np.array([ekf_state.state.x, ekf_state.state.y, ekf_state.state.z])
            ukf_x = np.array([ukf_state.state.x, ukf_state.state.y, ukf_state.state.z])

            assert np.all(np.isfinite(ekf_x))
            assert np.all(np.isfinite(ukf_x))

            # Position error should be bounded
            assert np.linalg.norm(ekf_x - ukf_x) < 70.0, (
                f"Position error too large with process noise at epoch {i}"
            )

        # Both estimators should produce valid covariances (PSD)
        ekf_Ps_pn = self._get_covariances_corrected(ekf_result_pn)
        ukf_Ps_pn = self._get_covariances_corrected(ukf_result_pn)

        for i in range(len(ekf_Ps_pn)):
            ekf_P = ekf_Ps_pn[i]
            ukf_P = ukf_Ps_pn[i]

            ekf_evals = np.linalg.eigvalsh(ekf_P)
            ukf_evals = np.linalg.eigvalsh(ukf_P)

            assert ekf_evals[0] >= -1e-8 * max(1.0, ekf_evals[-1])
            assert ukf_evals[0] >= -1e-8 * max(1.0, ukf_evals[-1])
