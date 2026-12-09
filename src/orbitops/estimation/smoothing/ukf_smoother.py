"""UKF Rauch-Tung-Striebel (RTS) fixed-interval smoother.

Implements an unscented RTS smoother for UKF filter outputs. The
state-transition cross-covariance between consecutive epochs is computed
from propagated sigma points rather than an analytical state-transition
matrix:

    C_k = sum_i Wc[i] * outer(
        X_k[i] - x_filtered_k,
        X_predicted_k+1[i] - x_predicted_k+1
    )

The smoothing gain is:

    G_k = C_k @ inv(P_predicted_k+1)

computed via a stable linear solve (no explicit inverse).

The backward state and covariance corrections mirror the EKF RTS:

    x_smoothed_k = x_filtered_k + G_k @ (x_smoothed_k+1 - x_predicted_k+1)
    P_smoothed_k = P_filtered_k + G_k @ (P_smoothed_k+1 - P_predicted_k+1) @ G_k.T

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
from ...core.state import FramedState
from ...core.state_vectors import StateVector
from ...estimation.propagation import StatePropagator
from ...estimation.ukf.sigma_points import sigma_points_from_covariance
from ...estimation.ukf.unscented_kalman_filter import UKF_N, UKF_N_SIGMA
from .smoothing import (
    CrossCovarianceEntry,
    SmoothingInputRecord,
    SmoothingResult,
    SmoothedHistoryEntry,
    state_to_vector,
    vector_to_state,
)


class UkfRtsSmoother:
    """Unscented Rauch-Tung-Striebel smoother for UKF filter outputs.

    Performs fixed-interval smoothing on UKF filter results using an
    unscented RTS recursion. The inter-epoch cross-covariance is computed
    from sigma points propagated from the filtered state at each epoch to
    the next epoch.

    Parameters
    ----------
    propagator : StatePropagator
        Propagation backend used for propagating sigma points.
    force_models : list | None, optional
        Force model configuration. If None, uses the propagator's default
        force models.
    process_noise : process_noise | None, optional
        Process-noise configuration. If None, zero process noise is assumed.
    alpha : float, optional
        Spread of sigma points. Defaults to 1.0.
    beta : float, optional
        Incorporates prior knowledge of the distribution. Defaults to 2.0.
    kappa : float, optional
        Secondary scaling parameter. Defaults to 0.0.
    """

    def __init__(
        self,
        propagator: StatePropagator,
        force_models: list | None = None,
        process_noise: object | None = None,
        alpha: float = 1.0,
        beta: float = 2.0,
        kappa: float = 0.0,
    ) -> None:
        self._propagator = propagator
        self._force_models = (
            force_models
            if force_models is not None
            else list(getattr(propagator, "force_models", []) or [CentralGravity()])
        )
        self._process_noise = process_noise
        self._alpha = float(alpha)
        self._beta = float(beta)
        self._kappa = float(kappa)

    def smooth(
        self,
        epochs: tuple,
        states_corrected: tuple,
        covariances_corrected: tuple,
        states_predicted: tuple,
        covariances_predicted: tuple,
        process_noise_contributions: tuple | None = None,
    ) -> SmoothingResult:
        """Run the unscented RTS backward recursion on UKF filter results.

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
                    estimator_provenance="ukf",
                )
            )

        # Compute inter-epoch cross-covariances via sigma-point propagation
        cross_covariances = []
        for k in range(n - 1):
            C_k = self._compute_cross_covariance(
                states_corrected[k],
                covariances_corrected[k],
                states_predicted[k + 1],
                epochs[k],
                epochs[k + 1],
            )
            cross_covariances.append(
                CrossCovarianceEntry(
                    epoch_from=epochs[k],
                    epoch_to=epochs[k + 1],
                    cross_covariance=C_k,
                )
            )

        # Backward RTS recursion
        smoothed_states = [None] * n
        smoothed_covariances = [None] * n

        # Final smoothed state = final filtered state (boundary condition)
        smoothed_states[-1] = state_to_vector(states_corrected[-1])
        smoothed_covariances[-1] = covariances_corrected[-1].copy()

        # Backward pass: k = N-2 down to 0
        for k in range(n - 2, -1, -1):
            C_k = cross_covariances[k].cross_covariance  # 6×6
            P_filtered_k = covariances_corrected[k]  # 6×6
            P_predicted_k1 = covariances_predicted[k + 1]  # 6×6

            # G_k = C_k @ inv(P_predicted_k+1) via stable solve:
            #   G_k.T = solve(P_predicted_k+1.T, C_k.T)
            #   G_k   = solve(P_predicted_k+1.T, C_k.T).T
            G_k_T = np.linalg.solve(P_predicted_k1.T, C_k.T)
            G_k = G_k_T.T

            # State update:
            #   x_smoothed_k = x_filtered_k + G_k @ (x_smoothed_k+1 - x_predicted_k+1)
            x_filtered_k = state_to_vector(states_corrected[k])
            x_predicted_k1 = state_to_vector(states_predicted[k + 1])
            dx = smoothed_states[k + 1] - x_predicted_k1
            smoothed_states[k] = x_filtered_k + G_k @ dx

            # Covariance update:
            #   P_smoothed_k = P_filtered_k + G_k @ (P_smoothed_k+1 - P_predicted_k+1) @ G_k.T
            dP = smoothed_covariances[k + 1] - P_predicted_k1
            P_smoothed_k = P_filtered_k + G_k @ dP @ G_k.T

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
            "estimator_type": "ukf",
            "smoother_type": "rts",
            "process_noise_enabled": self._process_noise is not None,
            "alpha": self._alpha,
            "beta": self._beta,
            "kappa": self._kappa,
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
            estimator_type="ukf",
            diagnostics=diagnostics,
        )

    def smooth_result(self, ukf_result) -> SmoothingResult:
        """Smooth a UKF filter result dictionary.

        Parameters
        ----------
        ukf_result : dict
            Result from ``UnscentedKalmanFilter.filter()``, containing
            ``states_corrected``, ``covariances_corrected``,
            ``states_predicted``, ``covariances_predicted``, ``epochs``,
            and ``diagnostics``.

        Returns
        -------
        SmoothingResult
            Complete smoothing result.
        """
        return self.smooth(
            epochs=ukf_result["epochs"],
            states_corrected=ukf_result["states_corrected"],
            covariances_corrected=ukf_result["covariances_corrected"],
            states_predicted=ukf_result["states_predicted"],
            covariances_predicted=ukf_result["covariances_predicted"],
            process_noise_contributions=tuple(
                d.get("process_noise_contribution")
                for d in ukf_result["diagnostics"]
            ),
        )

    def _compute_cross_covariance(
        self,
        state_filtered_k: FramedState,
        covariance_filtered_k: np.ndarray,
        state_predicted_k1: FramedState,
        epoch_from: Time,
        epoch_to: Time,
    ) -> np.ndarray:
        """Compute the inter-epoch cross-covariance C_k via sigma points.

        Generates sigma points from the filtered state/covariance at epoch
        k, propagates each to epoch k+1, and computes:

            C_k = sum_i Wc[i] * outer(
                X_k[i] - x_filtered_k,
                X_prop_k1[i] - x_predicted_k+1
            )

        Parameters
        ----------
        state_filtered_k : FramedState
            Filtered state at epoch k.
        covariance_filtered_k : np.ndarray, shape (6, 6)
            Filtered covariance at epoch k.
        state_predicted_k1 : FramedState
            Predicted state at epoch k+1.
        epoch_from : Time
            Epoch k.
        epoch_to : Time
            Epoch k+1.

        Returns
        -------
        np.ndarray, shape (6, 6)
            Cross-covariance matrix C_k.
        """
        # Generate sigma points from the filtered state/covariance at epoch k
        x_filtered_k = state_to_vector(state_filtered_k)
        X, Wm, Wc, lam, c, L = sigma_points_from_covariance(
            x_filtered_k,
            covariance_filtered_k,
            n=UKF_N,
            alpha=self._alpha,
            beta=self._beta,
            kappa=self._kappa,
        )

        # Propagate each sigma point from epoch k to epoch k+1
        n_sigma = UKF_N_SIGMA
        X_prop_k1 = np.zeros((n_sigma, UKF_N), dtype=float)

        for i in range(n_sigma):
            sx = float(X[i, 0])
            sy = float(X[i, 1])
            sz = float(X[i, 2])
            svx = float(X[i, 3])
            svy = float(X[i, 4])
            svz = float(X[i, 5])

            sigma_state = FramedState(
                state=StateVector(sx, sy, sz, svx, svy, svz),
                frame="GCRS",
                epoch=epoch_from,
                model=state_filtered_k.model,
                provenance="ukf_smoother_sigma_point",
            )

            try:
                propagated = self._propagator.propagate(sigma_state, (epoch_to,))
                if len(propagated) >= 1:
                    final_state = propagated[-1]
                    X_prop_k1[i] = np.array(
                        [
                            float(final_state.x),
                            float(final_state.y),
                            float(final_state.z),
                            float(final_state.vx),
                            float(final_state.vy),
                            float(final_state.vz),
                        ],
                        dtype=float,
                    )
                else:
                    # Propagation failed: use predicted state as fallback
                    X_prop_k1[i] = state_to_vector(state_predicted_k1)
            except Exception:
                X_prop_k1[i] = state_to_vector(state_predicted_k1)

        # Compute cross-covariance:
        # C_k = sum_i Wc[i] * outer(X_k[i] - x_filtered_k, X_prop_k1[i] - x_predicted_k+1)
        x_predicted_k1 = state_to_vector(state_predicted_k1)
        dx_list = X - x_filtered_k  # shape (n_sigma, 6)
        dz_list = X_prop_k1 - x_predicted_k1  # shape (n_sigma, 6)

        C_k = np.zeros((UKF_N, UKF_N), dtype=float)
        for i in range(n_sigma):
            C_k += Wc[i] * np.outer(dx_list[i], dz_list[i])

        return C_k
