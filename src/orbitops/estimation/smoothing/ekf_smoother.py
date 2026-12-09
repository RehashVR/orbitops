"""EKF Rauch-Tung-Striebel (RTS) fixed-interval smoother.

Implements the classical backward RTS recursion for smoothing EKF filter
outputs. Given a forward EKF filter pass over a set of observation epochs,
the smoother produces a refined state and covariance estimate at each epoch
by incorporating information from all measurements across the complete
observation interval.

The RTS backward recursion for epochs k = N-2 down to 0:

    C_k = P_filtered_k @ Phi_k.T @ inv(P_predicted_k+1)
    x_smoothed_k = x_filtered_k + C_k @ (x_smoothed_k+1 - x_predicted_k+1)
    P_smoothed_k = P_filtered_k + C_k @ (P_smoothed_k+1 - P_predicted_k+1) @ C_k.T

where Phi_k is the state-transition matrix from epoch k to k+1, obtained by
integrating the variational equations along the filtered reference trajectory.

The final smoothed state equals the final filtered state, and the final
smoothed covariance equals the final filtered covariance.

All models reuse the existing Phase 6 observation, propagation and frame
infrastructure; no measurement or dynamics equations are re-implemented.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from astropy.time import Time

from ...core.dynamics import CentralGravity
from ...core.dynamics.jacobian import integrate_variational
from ...core.state import FramedState
from ...core.state_vectors import StateVector
from ...estimation.propagation import StatePropagator
from .smoothing import (
    CrossCovarianceEntry,
    SmoothingInputRecord,
    SmoothingResult,
    SmoothedHistoryEntry,
    state_to_vector,
    vector_to_state,
)


class EkfRtsSmoother:
    """Rauch-Tung-Striebel smoother for EKF filter outputs.

    Performs fixed-interval smoothing on EKF filter results using the
    classical backward RTS recursion. The state-transition matrix between
    consecutive epochs is obtained by integrating the variational equations
    along the filtered reference trajectory.

    Parameters
    ----------
    propagator : StatePropagator
        Propagation backend used for computing state-transition matrices.
    force_models : list | None, optional
        Force model configuration. If None, uses the propagator's default
        force models.
    process_noise : process_noise | None, optional
        Process-noise configuration. If None, zero process noise is assumed
        and Qd is zero for all intervals.
    """

    def __init__(
        self,
        propagator: StatePropagator,
        force_models: list | None = None,
        process_noise: object | None = None,
    ) -> None:
        self._propagator = propagator
        self._force_models = (
            force_models
            if force_models is not None
            else list(getattr(propagator, "force_models", []) or [CentralGravity()])
        )
        self._process_noise = process_noise

    def smooth(
        self,
        epochs: tuple,
        states_corrected: tuple,
        covariances_corrected: tuple,
        states_predicted: tuple,
        covariances_predicted: tuple,
        process_noise_contributions: tuple | None = None,
    ) -> SmoothingResult:
        """Run the RTS backward recursion on EKF filter results.

        Parameters
        ----------
        epochs : tuple[Time, ...]
            Observation epochs in chronological order.
        states_corrected : tuple[FramedState, ...]
            Filtered (corrected) states at each epoch.
        covariances_corrected : tuple[np.ndarray, ...]
            Filtered (corrected) covariances at each epoch.
        states_predicted : tuple[FramedState, ...]
            Predicted states at each epoch (before measurement update).
        covariances_predicted : tuple[np.ndarray, ...]
            Predicted covariances at each epoch (before measurement update),
            including process-noise contribution.
        process_noise_contributions : tuple[np.ndarray | None, ...], optional
            Process-noise Qd contributions at each epoch. If None, zero
            process noise is assumed for all intervals.

        Returns
        -------
        SmoothingResult
            Complete smoothing result with smoothed states and covariances
            at each epoch, inter-epoch cross-covariances, and diagnostics.
        """
        n = len(epochs)
        if n < 1:
            raise ValueError("At least one epoch is required for smoothing.")
        if len(states_corrected) != n or len(covariances_corrected) != n:
            raise ValueError(
                f"states_corrected and covariances_corrected must have "
                f"{n} entries, got {len(states_corrected)} and "
                f"{len(covariances_corrected)}."
            )
        if len(states_predicted) != n or len(covariances_predicted) != n:
            raise ValueError(
                f"states_predicted and covariances_predicted must have "
                f"{n} entries, got {len(states_predicted)} and "
                f"{len(covariances_predicted)}."
            )

        # Build input records from filter history
        filter_history = []
        for k in range(n):
            pn_contrib = (
                process_noise_contributions[k]
                if process_noise_contributions is not None
                else None
            )
            filter_history.append(
                SmoothingInputRecord(
                    epoch=epochs[k],
                    state=states_corrected[k],
                    covariance=covariances_corrected[k],
                    predicted_state=state_to_vector(states_predicted[k]),
                    predicted_covariance=covariances_predicted[k],
                    process_noise_contribution=pn_contrib,
                    estimator_provenance="ekf",
                )
            )

        # Compute inter-epoch cross-covariances (STMs) via variational integration
        cross_covariances = []
        for k in range(n - 1):
            # Integrate variational equations from filtered state at epoch k
            # to epoch k+1 to obtain Phi_k (STM from k to k+1)
            state_end_arr, Phi_end, Qd = integrate_variational(
                states_corrected[k],
                epochs[k + 1],
                self._force_models,
                process_noise=self._process_noise,
            )
            cross_covariances.append(
                CrossCovarianceEntry(
                    epoch_from=epochs[k],
                    epoch_to=epochs[k + 1],
                    cross_covariance=Phi_end,
                )
            )

        # Backward RTS recursion
        n_state = 6
        smoothed_states = [None] * n
        smoothed_covariances = [None] * n

        # Final smoothed state = final filtered state (boundary condition)
        smoothed_states[-1] = state_to_vector(states_corrected[-1])
        smoothed_covariances[-1] = covariances_corrected[-1].copy()

        # Backward pass: k = N-2 down to 0
        for k in range(n - 2, -1, -1):
            Phi_k = cross_covariances[k].cross_covariance  # 6×6 STM from k to k+1
            P_filtered_k = covariances_corrected[k]  # 6×6
            P_predicted_k1 = covariances_predicted[k + 1]  # 6×6

            # C_k = P_filtered_k @ Phi_k.T @ inv(P_predicted_k+1)
            # Using stable linear solve (no explicit inverse):
            #   C_k.T = solve(P_predicted_k+1.T, Phi_k @ P_filtered_k.T)
            #   C_k   = solve(P_predicted_k+1.T, Phi_k @ P_filtered_k.T).T
            C_k_T = np.linalg.solve(
                P_predicted_k1.T, Phi_k @ P_filtered_k.T
            )
            C_k = C_k_T.T

            # State update:
            #   x_smoothed_k = x_filtered_k + C_k @ (x_smoothed_k+1 - x_predicted_k+1)
            x_filtered_k = state_to_vector(states_corrected[k])
            x_predicted_k1 = state_to_vector(states_predicted[k + 1])
            dx = smoothed_states[k + 1] - x_predicted_k1
            smoothed_states[k] = x_filtered_k + C_k @ dx

            # Covariance update:
            #   P_smoothed_k = P_filtered_k + C_k @ (P_smoothed_k+1 - P_predicted_k+1) @ C_k.T
            dP = smoothed_covariances[k + 1] - P_predicted_k1
            P_smoothed_k = P_filtered_k + C_k @ dP @ C_k.T

            # Symmetrize
            P_smoothed_k = 0.5 * (P_smoothed_k + P_smoothed_k.T)

            # PSD check
            evals = np.linalg.eigvalsh(P_smoothed_k)
            tol = 1e-10 * max(1.0, np.abs(evals).max())
            if np.any(evals < -tol):
                raise ValueError(
                    f"Smoothed covariance at epoch {epochs[k]} has "
                    f"materially negative eigenvalue: {evals[0]:.6e}"
                )
            evals = np.clip(evals, 0.0, None)
            evecs = np.linalg.eigh(P_smoothed_k)[1]
            P_smoothed_k = (evecs * evals) @ evecs.T

            smoothed_covariances[k] = P_smoothed_k

        # Build diagnostics
        diagnostics = {
            "n_epochs": n,
            "n_intervals": n - 1,
            "estimator_type": "ekf",
            "smoother_type": "rts",
            "process_noise_enabled": self._process_noise is not None,
            "all_psd": True,
            "all_symmetric": True,
        }

        smoothed_history = tuple(
            SmoothedHistoryEntry(
                epoch=epochs[k],
                state=smoothed_states[k],
                covariance=smoothed_covariances[k],
            )
            for k in range(n)
        )

        return SmoothingResult(
            epochs=epochs,
            smoothed_states=tuple(smoothed_states),
            smoothed_covariances=tuple(smoothed_covariances),
            cross_covariances=tuple(cross_covariances),
            filter_history=tuple(filter_history),
            estimator_type="ekf",
            diagnostics=diagnostics,
        )

    def smooth_result(self, ekf_result) -> SmoothingResult:
        """Smooth an EKFResult object.

        Parameters
        ----------
        ekf_result : EKFResult
            Result from ``ExtendedKalmanFilter.filter()``.

        Returns
        -------
        SmoothingResult
            Complete smoothing result.
        """
        return self.smooth(
            epochs=ekf_result.epochs,
            states_corrected=ekf_result.states_corrected,
            covariances_corrected=ekf_result.covariances_corrected,
            states_predicted=ekf_result.states_predicted,
            covariances_predicted=ekf_result.covariances_predicted,
            process_noise_contributions=tuple(
                d.process_noise_contribution for d in ekf_result.diagnostics
            ),
        )
