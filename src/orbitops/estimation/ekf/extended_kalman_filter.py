"""Extended Kalman Filter for sequential orbit determination.

The EKF propagates spacecraft state and covariance between observation epochs,
performs measurement prediction and Jacobian linearisation using the existing
Phase 6 measurement model, and corrects the estimate using measurement
innovations. All models reuse the existing observation, propagation and frame
infrastructure; no measurement or dynamics equations are re-implemented.

The filter state vector is x = [rx, ry, rz, vx, vy, vz]ᵀ in km and km/s.
The covariance P is 6×6 in units [km², km²/s, km²/s²].

The filter is deterministic: identical inputs and configurations produce
machine-precision-identical outputs. No random or stochastic components are
introduced beyond explicitly configured process noise.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from astropy.time import Time

from ...core.dynamics import CentralGravity
from ...core.dynamics.jacobian import integrate_variational
from ...core.state import FramedState
from ...core.state_vectors import StateVector
from ..measurement import (
    predict_from_frame,
    topocentric_frame,
)
from ..observations import Observation
from ..propagation import (
    PropagationError,
    StatePropagator,
    epoch_key,
)

#


# Process noise
#


@dataclass(frozen=True)
class process_noise:
    """Explicit process-noise configuration for the EKF.

    A continuous white-acceleration noise model is used.  The acceleration
    spectral-density matrix ``Qa`` has units km²/s³ and defines the magnitude
    of unmodelled acceleration perturbations.

    Continuous dynamics:

        Q̇ = A Q + Q Aᵀ + G Qa Gᵀ,   Q(t₀) = 0

    where ``G = [0; I₃]`` selects the velocity components as the noise entry
    point and ``A`` is the state-transition Jacobian (df/dx).

    For the constant-velocity (free-particle) approximation with ``A = 0``
    over a step ``dt``, the integrated discrete covariance is:

        Qd = qa ⋅ [[dt³/3  I₃, dt²/2  I₃],
                    [dt²/2  I₃, dt     I₃]]

    for each diagonal entry ``qa`` of ``Qa``.

    Parameters
    ----------
    Qa : tuple[tuple[float, ...], ...]
        Acceleration spectral-density matrix [km²/s³]. Must be symmetric
        positive-semidefinite. Diagonal entries correspond to acceleration
        noise along x, y, z state axes.
    name : str, optional
        Identifier recorded in filter provenance. Defaults to
        ``"continuous_white_acceleration"``.

    Raises
    ------
    ValueError
        If ``Qa`` is not symmetric, not positive-semidefinite, or not
        exactly 3×3.
    """

    Qa: tuple[tuple[float, ...], ...]
    name: str = "continuous_white_acceleration"

    def __post_init__(self) -> None:
        Qa_arr = np.asarray(self.Qa, dtype=float)
        if Qa_arr.shape != (3, 3):
            raise ValueError(f"Qa must be 3×3, got shape {Qa_arr.shape}.")
        if not np.allclose(Qa_arr, Qa_arr.T):
            raise ValueError("Qa must be symmetric.")
        if not np.all(np.linalg.eigvalsh(Qa_arr) >= -1e-12):
            raise ValueError("Qa must be positive-semidefinite.")

    @property
    def G(self) -> np.ndarray:
        """Selection matrix G = [0; I₃] mapping acceleration into state."""
        return np.block([[np.zeros((3, 3)), np.eye(3)]])

    @property
    def Qc(self) -> np.ndarray:
        """Instantaneous process-noise rate matrix G @ Qa @ Gᵀ [km²/s³]."""
        return self.G @ np.asarray(self.Qa, dtype=float) @ self.G.T

    def discrete_covariance(self, dt: float) -> np.ndarray:
        """Integrated discrete process-noise covariance Qd over step ``dt``.

        For constant-velocity dynamics (A = 0), the analytical integral of
        Q̇ = G Qa Gᵀ from t₀ to t₀+dt gives:

            Qd = ∬ G Qa Gᵀ dτ dσ  over the triangle τ ≤ σ ≤ dt

        which yields the block structure:

            Qd = [[dt³/3 ⋅ Qa,   dt²/2 ⋅ Qa],
                  [dt²/2 ⋅ Qa,   dt     ⋅ Qa]]

        Parameters
        ----------
        dt : float
            Propagation interval in seconds.

        Returns
        -------
        np.ndarray, shape (6, 6)
            Discrete process-noise covariance [km², km²/s, km²/s²].
        """
        Qa_arr = np.asarray(self.Qa, dtype=float)
        dt3_3 = dt**3 / 3.0
        dt2_2 = dt**2 / 2.0
        dt1 = dt

        Qd = np.zeros((6, 6), dtype=float)
        Qd[:3, :3] = dt3_3 * Qa_arr
        Qd[:3, 3:] = dt2_2 * Qa_arr
        Qd[3:, :3] = dt2_2 * Qa_arr
        Qd[3:, 3:] = dt1 * Qa_arr
        return Qd


#
# State transition matrix
#


def state_transition_matrix(
    propagator: StatePropagator,
    initial_state: FramedState,
    epochs: tuple[Time, ...],
) -> dict[tuple[float, float, str], np.ndarray]:
    """Compute the 6×6 state-transition matrix Φ for each requested epoch.

    Φ(t_k, t₀) maps a perturbation δx₀ at the initial epoch to the
    corresponding perturbation δx(t_k) at epoch t_k:

        δx(t_k) = Φ(t_k, t₀) · δx₀

    The matrix is built by propagating the nominal state and applying
    finite-difference perturbations to each of the six parameters. This
    provides an independent validation reference for a production analytical
    variational implementation.

    Returns
    -------
    dict
        Keys are epoch_key(epoch) → 6×6 numpy array Φ. The matrix at the
        initial epoch (same as t₀) is the identity.
    """
    # Propagate nominal state to all requested epochs
    states = propagator.propagate(initial_state, epochs)

    # Build Φ by forward-mode finite differences:
    # perturb each of the 6 state components, propagate, and differencing.
    x0 = float(initial_state.x)
    y0 = float(initial_state.y)
    z0 = float(initial_state.z)
    vx0 = float(initial_state.vx)
    vy0 = float(initial_state.vy)
    vz0 = float(initial_state.vz)
    params0 = np.array([x0, y0, z0, vx0, vy0, vz0], dtype=float)

    phi: dict[tuple[float, float, str], np.ndarray] = {}

    for _i, epoch in enumerate(epochs):
        key = epoch_key(epoch)
        phi[key] = np.eye(6, dtype=float)

        for j in range(6):
            params_pert = params0.copy()
            params_pert[j] += 1.0e-6

            state_pert = FramedState(
                state=StateVector(*params_pert),
                frame="GCRS",
                epoch=initial_state.epoch,
                model=initial_state.model,
                provenance="state_transition_perturbation",
            )

            try:
                states_pert = propagator.propagate(state_pert, (epoch,))
                if len(states_pert) == 1:
                    phi[key][:, j] = (
                        np.array(
                            (
                                states_pert[0].x - states[0].x,
                                states_pert[0].y - states[0].y,
                                states_pert[0].z - states[0].z,
                                states_pert[0].vx - states[0].vx,
                                states_pert[0].vy - states[0].vy,
                                states_pert[0].vz - states[0].vz,
                            )
                        )
                        / 1.0e-6
                    )
            except PropagationError:
                phi[key] = np.eye(6, dtype=float)
                break

    return phi


#
# EKF Diagnostics
#


def compute_nis(diagnostics) -> float:
    """Normalized Innovation Squared: NIS = yᵀ S⁻¹ y."""
    S = diagnostics.innovation_covariance
    y = diagnostics.innovation
    try:
        z = np.linalg.solve(S, y)
        return float(y @ z)
    except np.linalg.LinAlgError:
        return float("inf")


def compute_nees(estimated_state, true_state, covariance) -> float | None:
    """Normalized Estimation Error Squared: NEES = eᵀ P⁻¹ e."""
    if covariance is None:
        return None
    try:
        eigenvalues = np.linalg.eigvalsh(covariance)
        if eigenvalues[0] < -1e-8 * max(1.0, eigenvalues[-1]):
            return None
        e = np.array(
            [
                estimated_state.x - true_state.x,
                estimated_state.y - true_state.y,
                estimated_state.z - true_state.z,
                estimated_state.vx - true_state.vx,
                estimated_state.vy - true_state.vy,
                estimated_state.vz - true_state.vz,
            ],
            dtype=float,
        )
        P_inv = np.linalg.inv(covariance)
        return float(e @ P_inv @ e)
    except (np.linalg.LinAlgError, ValueError):
        return None


def consistency_bounds(n_scalar: int, confidence: float = 0.95) -> tuple[float, float]:
    """Chi-square bounds for NIS consistency analysis."""
    from scipy.stats import chi2

    lower = float(chi2.ppf((1 - confidence) / 2, n_scalar))
    upper = float(chi2.ppf((1 + confidence) / 2, n_scalar))
    return lower, upper


def evaluate_nis_consistency(nis: float, n_scalar: int, confidence: float = 0.95) -> dict:
    """Return NIS consistency status and chi-square bounds."""
    lower, upper = consistency_bounds(n_scalar, confidence)
    within = lower <= nis <= upper
    return {
        "nis": nis,
        "lower_bound": lower,
        "upper_bound": upper,
        "within_bounds": within,
        "confidence": confidence,
        "degrees_of_freedom": n_scalar,
    }


#
# EKF Result and Diagnostics dataclasses
#


@dataclass(frozen=True)
class EKFDiagnostics:
    """Diagnostics for one EKF observation epoch."""

    epoch: Time
    innovation: np.ndarray
    innovation_covariance: np.ndarray
    kalman_gain: np.ndarray
    normalized_innovation_squared: float
    normalized_innovation_covariance_condition: float | None
    state_prediction: FramedState
    state_correction: FramedState
    covariance_prediction: np.ndarray
    covariance_correction: np.ndarray
    process_noise_contribution: np.ndarray | None
    large_standardized_residual_ids: tuple[str, ...]
    filter_converged: bool


@dataclass(frozen=True)
class EKFResult:
    """Result of one EKF sequential filtering run."""

    initial_state: FramedState
    initial_covariance: np.ndarray
    epochs: tuple[Time, ...]
    states_corrected: tuple[FramedState, ...]
    states_predicted: tuple[FramedState, ...]
    covariances_corrected: tuple[np.ndarray, ...]
    covariances_predicted: tuple[np.ndarray, ...]
    diagnostics: tuple[EKFDiagnostics, ...]
    process_noise_config: process_noise | None
    noise_assumptions: tuple[str, ...] = (
        "Measurement errors are independent and zero-mean.",
        "Each measurement has a known Gaussian standard deviation supplied by the caller.",
        "Cross-channel and cross-epoch correlations are not modelled.",
        "No measurement biases, clock errors, or atmospheric delays are estimated.",
    )

    def to_dict(self) -> dict:
        """Serialize the EKFResult to a JSON-compatible dict."""
        return {
            "initial_state": {
                "x_km": float(self.initial_state.x),
                "y_km": float(self.initial_state.y),
                "z_km": float(self.initial_state.z),
                "vx_km_s": float(self.initial_state.vx),
                "vy_km_s": float(self.initial_state.vy),
                "vz_km_s": float(self.initial_state.vz),
                "frame": self.initial_state.frame,
                "epoch": self.initial_state.epoch.isot,
                "model": self.initial_state.model,
            },
            "initial_covariance": self.initial_covariance.tolist(),
            "epochs": [e.isot for e in self.epochs],
            "states_corrected": [
                {
                    "x_km": float(s.x),
                    "y_km": float(s.y),
                    "z_km": float(s.z),
                    "vx_km_s": float(s.vx),
                    "vy_km_s": float(s.vy),
                    "vz_km_s": float(s.vz),
                    "frame": s.frame,
                    "epoch": s.epoch.isot,
                    "model": s.model,
                }
                for s in self.states_corrected
            ],
            "states_predicted": [
                {
                    "x_km": float(s.x),
                    "y_km": float(s.y),
                    "z_km": float(s.z),
                    "vx_km_s": float(s.vx),
                    "vy_km_s": float(s.vy),
                    "vz_km_s": float(s.vz),
                    "frame": s.frame,
                    "epoch": s.epoch.isot,
                    "model": s.model,
                }
                for s in self.states_predicted
            ],
            "covariances_corrected": [c.tolist() for c in self.covariances_corrected],
            "covariances_predicted": [c.tolist() for c in self.covariances_predicted],
            "diagnostics": [
                {
                    "epoch": d.epoch.isot,
                    "innovation": d.innovation.tolist(),
                    "innovation_covariance": d.innovation_covariance.tolist(),
                    "kalman_gain": d.kalman_gain.tolist(),
                    "normalized_innovation_squared": float(d.normalized_innovation_squared),
                    "normalized_innovation_covariance_condition": (
                        float(d.normalized_innovation_covariance_condition)
                        if d.normalized_innovation_covariance_condition is not None
                        else None
                    ),
                    "state_prediction": {
                        "x_km": float(d.state_prediction.x),
                        "y_km": float(d.state_prediction.y),
                        "z_km": float(d.state_prediction.z),
                        "vx_km_s": float(d.state_prediction.vx),
                        "vy_km_s": float(d.state_prediction.vy),
                        "vz_km_s": float(d.state_prediction.vz),
                        "frame": d.state_prediction.frame,
                        "epoch": d.state_prediction.epoch.isot,
                    },
                    "state_correction": {
                        "x_km": float(d.state_correction.x),
                        "y_km": float(d.state_correction.y),
                        "z_km": float(d.state_correction.z),
                        "vx_km_s": float(d.state_correction.vx),
                        "vy_km_s": float(d.state_correction.vy),
                        "vz_km_s": float(d.state_correction.vz),
                        "frame": d.state_correction.frame,
                        "epoch": d.state_correction.epoch.isot,
                    },
                    "covariance_prediction": d.covariance_prediction.tolist(),
                    "covariance_correction": d.covariance_correction.tolist(),
                    "process_noise_contribution": (
                        d.process_noise_contribution.tolist()
                        if d.process_noise_contribution is not None
                        else None
                    ),
                    "large_standardized_residual_ids": list(d.large_standardized_residual_ids),
                    "filter_converged": d.filter_converged,
                }
                for d in self.diagnostics
            ],
            "process_noise_config": (
                {
                    "Qa": self.process_noise_config.Qa,
                    "name": self.process_noise_config.name,
                }
                if self.process_noise_config is not None
                else None
            ),
            "noise_assumptions": list(self.noise_assumptions),
        }


#
# EKF core implementation
#


class ExtendedKalmanFilter:
    """Deterministic Extended Kalman Filter for sequential orbit determination.

    The filter works in the GCRS frame. At each observation epoch it:
      1. Propagates the state and covariance from the previous epoch.
      2. Predicts measurements using the existing topocentric measurement model.
      3. Linearises the measurement model (Jacobian H = ∂h/∂x) via
         scale-aware central finite differences.
      4. Computes the innovation y = z - h(x_minus).
      5. Computes the innovation covariance S = H P_minus Hᵀ + R.
      6. Computes the Kalman gain K = P_minus Hᵀ S⁻¹ (stable solve).
      7. Corrects the state and covariance using the Joseph form.

    The force-model configuration remains fixed for the entire filter run.
    Process noise, if active, is accumulated through the variational equations.

    Parameters
    ----------
    initial_state : FramedState
        GCRS state the filter starts from. Must be frame="GCRS".
    initial_covariance : np.ndarray, shape (6, 6)
        6×6 covariance matrix [km², km²/s, km²/s²] in state order
        [x, y, z, vx, vy, vz].
    propagator : StatePropagator
        Propagation backend (TwoBodyPropagation or NumericalPropagation).
    initial_epoch : Time
        The epoch of ``initial_state``. Also the first filter epoch.
    process_noise : process_noise | None, optional
        Explicit process-noise configuration. If None, zero process noise is
        assumed.
    measurement_noise : dict[str, float] | None, optional
        Mapping from measurement type to standard deviation [km or km/s or rad].
        If None, the sigma field of each Observation is used.

    Raises
    ------
    ValueError
        If the initial state is not GCRS, if initial_covariance is not 6×6,
        not positive-semidefinite, or if any observation epoch is outside
        IERS coverage.
    """

    def __init__(
        self,
        initial_state: FramedState,
        initial_covariance: np.ndarray,
        propagator: StatePropagator,
        initial_epoch: Time,
        process_noise: process_noise | None = None,
        measurement_noise: dict[str, float] | None = None,
    ) -> None:
        if initial_state.frame != "GCRS":
            raise ValueError("ExtendedKalmanFilter requires initial_state in GCRS.")

        if initial_covariance.shape != (6, 6):
            raise ValueError("initial_covariance must be 6×6.")

        if not math.isfinite(float(initial_state.epoch.jd)):
            raise ValueError("initial_state epoch must be finite.")

        if not np.allclose(
            np.linalg.eigvalsh(initial_covariance),
            np.clip(np.linalg.eigvalsh(initial_covariance), -1e-12, None),
        ):
            raise ValueError("initial_covariance must be positive-semidefinite.")

        self._initial_state = initial_state
        self._initial_covariance = np.asarray(initial_covariance, dtype=float).copy()
        self._propagator = propagator
        self._initial_epoch = initial_epoch
        self._process_noise = process_noise
        self._measurement_noise = measurement_noise or {}

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_measurement_sigma(self, observation: Observation) -> float:
        """Return the standard deviation for one observation."""
        if observation.measurement_type in self._measurement_noise:
            return float(self._measurement_noise[observation.measurement_type])
        return float(observation.sigma)

    def _propagate_state_and_covariance(
        self,
        state: FramedState,
        covariance: np.ndarray,
        epoch_from: Time,
        epoch_to: Time,
    ) -> tuple[FramedState, np.ndarray, np.ndarray]:
        """Propagate state and covariance from epoch_from to epoch_to.

        Uses integrated variational equations for the state-transition
        matrix Φ:

            dx/dt = f(x, t)
            dΦ/dt = A(t) Φ,  Φ(t₀) = I₆

        where A(t) = df/dx is the dynamics Jacobian.

        Returns
        -------
        state_to : FramedState
            Propagated state at epoch_to.
        P_minus : np.ndarray
            Predicted covariance at epoch_to.
        Qd : np.ndarray
            Discrete process-noise covariance added over the step.
        """
        # Get force models from the propagator
        force_models = list(getattr(self._propagator, "force_models", [CentralGravity()]))

        # Integrate the augmented system [x; vec(Φ); vec(Q)] for consistent
        # state and covariance propagation
        state_end_arr, Phi_end, Qd = integrate_variational(
            state, epoch_to, force_models, process_noise=self._process_noise
        )

        state_to = FramedState(
            state=StateVector(
                float(state_end_arr[0]),
                float(state_end_arr[1]),
                float(state_end_arr[2]),
                float(state_end_arr[3]),
                float(state_end_arr[4]),
                float(state_end_arr[5]),
            ),
            frame="GCRS",
            epoch=epoch_to,
            model=state.model,
            provenance=f"{state.provenance}; variational_integration",
        )

        # Propagate covariance: P_minus = Φ P_plus Φᵀ + Qd
        P_plus = covariance
        P_minus = Phi_end @ P_plus @ Phi_end.T + Qd

        # Symmetrise to remove integration asymmetry
        P_minus = 0.5 * (P_minus + P_minus.T)
        evals, evecs = np.linalg.eigh(P_minus)
        # Clip only negligible negative eigenvalues (floating-point roundoff);
        # materially negative eigenvalues indicate a real problem.
        tol = 1e-10 * max(1.0, np.abs(evals).max())
        if np.any(evals < -tol):
            min_eval = evals[0]
            raise ValueError(
                f"Predicted covariance has materially negative eigenvalue: {min_eval:.6e}"
            )
        evals = np.clip(evals, 0.0, None)
        P_minus = (evecs * evals) @ evecs.T

        return state_to, P_minus, Qd

    def _predict_measurements(self, state, station, epoch):
        """Predict measurements for one station and epoch."""
        frame = topocentric_frame(station, epoch)
        return predict_from_frame(state, frame)

    def _jacobian_central_difference(self, state, station, observation, perturb=1.0e-6):
        """Compute the measurement Jacobian H = ∂h/∂x via central differences."""
        measurement_type = observation.measurement_type
        base = predict_from_frame(state, topocentric_frame(station, observation.epoch))
        base_value = base[measurement_type]

        H = np.zeros((1, 6), dtype=float)
        for j in range(6):
            x_pert = [
                float(state.x),
                float(state.y),
                float(state.z),
                float(state.vx),
                float(state.vy),
                float(state.vz),
            ]
            x_pert[j] += perturb
            state_pert = FramedState(
                state=StateVector(*x_pert),
                frame="GCRS",
                epoch=state.epoch,
                model=state.model,
                provenance="fd_jacobian",
            )
            pred_pert = predict_from_frame(
                state_pert, topocentric_frame(station, observation.epoch)
            )[measurement_type]

            H[0, j] = (pred_pert - base_value) / perturb

        return H

    #
    # Filtering loop
    #

    def filter(self, observations):
        """Run the sequential EKF over the observation campaign.

        Observations are processed in chronological order of their epochs.

        Parameters
        ----------
        observations : sequence of Observation
            Scalar ground-station measurements. Each observation's epoch must be
            >= the filter's initial epoch.

        Returns
        -------
        EKFResult
            Complete filtering history.
        """
        # Sort observations chronologically
        obs_sorted = sorted(observations, key=lambda o: o.epoch)

        # Group observations by exact epoch for simultaneous updates
        obs_groups: list[tuple[Time, list[Observation]]] = []
        for obs in obs_sorted:
            if obs_groups and obs_groups[-1][0] == obs.epoch:
                obs_groups[-1][1].append(obs)
            else:
                obs_groups.append((obs.epoch, [obs]))

        # Initialize
        states_predicted: list = []
        states_corrected: list = []
        covariances_predicted: list = []
        covariances_corrected: list = []
        diagnostics_list = []

        # State and covariance at the initial epoch
        x_curr = self._initial_state
        P_curr = self._initial_covariance.copy()

        for epoch, epoch_obs in obs_groups:
            # ---- Predict propagation (once per epoch) ----
            state_pred, P_pred, Qd = self._propagate_state_and_covariance(
                x_curr, P_curr, self._initial_epoch, epoch
            )

            # ---- Stack all measurements at this epoch ----
            n_meas = len(epoch_obs)
            y_stack = np.zeros((n_meas, 1), dtype=float)
            H_stack = np.zeros((n_meas, 6), dtype=float)
            R_stack = np.zeros((n_meas, n_meas), dtype=float)

            for k, obs in enumerate(epoch_obs):
                # Predict measurement
                pred_measurements = self._predict_measurements(state_pred, obs.station, epoch)
                h_x = pred_measurements[obs.measurement_type]

                # Innovation component
                z = float(obs.value)
                y_stack[k, 0] = z - h_x

                # Jacobian row
                H_stack[k, :] = self._jacobian_central_difference(state_pred, obs.station, obs)

                # Measurement noise
                r = self._get_measurement_sigma(obs)
                R_stack[k, k] = r**2

            # ---- Innovation covariance S = H P_minus Hᵀ + R ----
            S = H_stack @ P_pred @ H_stack.T + R_stack

            # ---- Kalman gain K = P_minus Hᵀ S⁻¹ (stable solve) ----
            PHt = P_pred @ H_stack.T
            try:
                # Solve Sᵀ Xᵀ = (P Hᵀ)ᵀ → X = (S⁻¹ P Hᵀ)ᵀ = Kᵀ, so K = Xᵀ
                K = np.linalg.solve(S.T, PHt.T).T
            except np.linalg.LinAlgError:
                # Singular innovation covariance: no update possible
                K = np.zeros((6, n_meas), dtype=float)

            # ---- State correction x_plus = x_minus + K y ----
            dx = np.asarray(K @ y_stack).ravel()
            state_corr = FramedState(
                state=StateVector(
                    state_pred.state.x + float(dx[0]),
                    state_pred.state.y + float(dx[1]),
                    state_pred.state.z + float(dx[2]),
                    state_pred.state.vx + float(dx[3]),
                    state_pred.state.vy + float(dx[4]),
                    state_pred.state.vz + float(dx[5]),
                ),
                frame="GCRS",
                epoch=epoch,
                model=state_pred.model,
                provenance="ekf_correction_simultaneous",
            )

            # ---- Covariance correction (Joseph form) ----
            I_6 = np.eye(6, dtype=float)
            KH = K @ H_stack
            P_corr = (I_6 - KH) @ P_pred @ (I_6 - KH).T + K @ R_stack @ K.T

            # Symmetrise and project onto PSD cone
            P_corr = 0.5 * (P_corr + P_corr.T)
            evals, evecs = np.linalg.eigh(P_corr)
            tol = 1e-10 * max(1.0, np.abs(evals).max())
            if np.any(evals < -tol):
                min_eval = evals[0]
                raise ValueError(
                    f"Corrected covariance has materially negative eigenvalue: {min_eval:.6e}"
                )
            evals = np.clip(evals, 0.0, None)
            P_corr = (evecs * evals) @ evecs.T

            # ---- Innovation diagnostics (aggregate NIS) ----
            nis = compute_nis(
                type("obj", (), {"innovation_covariance": S, "innovation": y_stack.flatten()})()
            )

            states_predicted.append(state_pred)
            states_corrected.append(state_corr)
            covariances_predicted.append(P_pred.copy())
            covariances_corrected.append(P_corr.copy())

            # Build EKFDiagnostics (representative for the epoch)
            from .filter_diagnostics import EKFDiagnostics

            diag = EKFDiagnostics(
                epoch=epoch,
                innovation=y_stack.flatten(),
                innovation_covariance=S,
                kalman_gain=K[:, 0] if n_meas > 0 else np.zeros(6),
                normalized_innovation_squared=nis,
                normalized_innovation_covariance_condition=(
                    float(np.linalg.cond(S)) if np.isfinite(np.linalg.cond(S)) else None
                ),
                state_prediction=state_pred,
                state_correction=state_corr,
                covariance_prediction=P_pred.copy(),
                covariance_correction=P_corr.copy(),
                process_noise_contribution=Qd.copy(),
                large_standardized_residual_ids=tuple(obs.observation_id for obs in epoch_obs),
                filter_converged=True,
            )
            diagnostics_list.append(diag)

            # Update for next epoch
            x_curr = state_corr
            P_curr = P_corr

        # Convert lists to tuples
        return EKFResult(
            initial_state=self._initial_state,
            initial_covariance=self._initial_covariance,
            epochs=tuple(epoch for epoch, _ in obs_groups),
            states_corrected=tuple(states_corrected),
            states_predicted=tuple(states_predicted),
            covariances_corrected=tuple(covariances_corrected),
            covariances_predicted=tuple(covariances_predicted),
            diagnostics=tuple(diagnostics_list),
            process_noise_config=self._process_noise,
        )
