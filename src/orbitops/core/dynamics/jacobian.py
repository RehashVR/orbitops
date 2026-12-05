"""Dynamics Jacobian (state sensitivity) computation for EKF variational equations.

Provides A(t) = df/dx for the Cartesian equations of motion

    dr/dt = v
    dv/dt = a_total(r, v, t)

where the state vector is x = [rx, ry, rz, vx, vy, vz]ᵀ.

The 6×6 Jacobian has the block structure

    A = [ 0₃   I₃ ]
        [ ∂a/∂r  ∂a/∂v ]

For central (two-body) gravity, an analytical Jacobian is provided.  For all
other force models (J2, drag, SRP, third-body), state-scaled central finite
differences are used since analytical derivatives are not available.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..constants import EARTH_MU_KM3_S2
from ..state import FramedState
from ..state_vectors import StateVector
from .force_models import ForceModel, compose_accelerations


def _state_vector_from_array(x: np.ndarray) -> StateVector:
    return StateVector(
        float(x[0]),
        float(x[1]),
        float(x[2]),
        float(x[3]),
        float(x[4]),
        float(x[5]),
    )


def central_gravity_jacobian(
    position: np.ndarray,
    mu: float = EARTH_MU_KM3_S2,
) -> np.ndarray:
    """Analytical Jacobian d(accel)/dr for central gravity.

    a = -mu * r / |r|**3

    d(accel)/dr = -mu * (I/|r|**3 - 3 * r * rᵀ / |r|**5)

    Parameters
    ----------
    position : np.ndarray, shape (3,)
        Spacecraft position [km].
    mu : float
        Gravitational parameter [km³/s²].

    Returns
    -------
    np.ndarray, shape (3, 3)
        d(accel)/dr [1/s²].
    """
    r = float(np.linalg.norm(position))
    if r <= 0.0:
        raise ValueError("position is singular at the origin.")
    r3 = r**3
    r5 = r**5
    rrT = np.outer(position, position)
    I3 = np.eye(3)
    return -mu * (I3 / r3 - 3.0 * rrT / r5)


def dynamics_jacobian(
    state: FramedState,
    epoch: Any,
    force_models: list[ForceModel],
    mu: float = EARTH_MU_KM3_S2,
) -> np.ndarray:
    """Compute the 6×6 dynamics Jacobian A = df/dx.

    Parameters
    ----------
    state : FramedState
        Current spacecraft state in GCRS.
    epoch : Any
        Epoch at which to evaluate the Jacobian.
    force_models : list[ForceModel]
        Active force models.  Must contain exactly one central gravity model.
    mu : float
        Gravitational parameter [km³/s²], used for the analytical central
        gravity Jacobian.

    Returns
    -------
    np.ndarray, shape (6, 6)
        Dynamics Jacobian A = df/dx [1/s, 1/s² mixed units].
    """
    r_vec = np.array([state.x, state.y, state.z], dtype=float)
    v_vec = np.array([state.vx, state.vy, state.vz], dtype=float)

    A = np.zeros((6, 6), dtype=float)
    A[:3, 3:] = np.eye(3)  # dr/dt = v

    # Determine if only central gravity is active (analytical path available)
    only_central = (
        len(force_models) == 1 and getattr(force_models[0], "name", "") == "central_gravity"
    )

    if only_central:
        dacc_dr = central_gravity_jacobian(r_vec, mu)
        dacc_dv = np.zeros((3, 3))  # central gravity is velocity-independent
    else:
        # State-scaled central finite differences for perturbed dynamics.
        # Perturbation scale is relative to the magnitude of each state
        # component to avoid roundoff for very small or very large values.
        def accel_at(r: np.ndarray, v: np.ndarray) -> np.ndarray:
            st = FramedState(
                state=_state_vector_from_array(np.concatenate([r, v])),
                frame="GCRS",
                epoch=epoch,
                model=state.model,
                provenance="jacobian_perturbation",
            )
            evaluations = [
                m.force_evaluation(epoch, tuple(st.position), tuple(st.velocity))
                for m in force_models
            ]
            total, _ = compose_accelerations(evaluations)
            return np.array(total, dtype=float)

        accel_at(r_vec, v_vec)

        dacc_dr = np.zeros((3, 3), dtype=float)
        dacc_dv = np.zeros((3, 3), dtype=float)

        for j in range(3):
            # Position perturbation: scale by |r_j| to handle different
            # magnitudes across components (e.g., near-equatorial vs polar).
            scale_r = max(abs(r_vec[j]), 1.0)
            h_r = 1.0e-6 * scale_r
            r_plus = r_vec.copy()
            r_plus[j] += h_r
            r_minus = r_vec.copy()
            r_minus[j] -= h_r
            a_plus = accel_at(r_plus, v_vec)
            a_minus = accel_at(r_minus, v_vec)
            dacc_dr[:, j] = (a_plus - a_minus) / (2.0 * h_r)

            # Velocity perturbation: scale by |v_j|.
            scale_v = max(abs(v_vec[j]), 1.0e-3)
            h_v = 1.0e-6 * scale_v
            v_plus = v_vec.copy()
            v_plus[j] += h_v
            v_minus = v_vec.copy()
            v_minus[j] -= h_v
            a_plus = accel_at(r_vec, v_plus)
            a_minus = accel_at(r_vec, v_minus)
            dacc_dv[:, j] = (a_plus - a_minus) / (2.0 * h_v)

    A[3:, :3] = dacc_dr
    A[3:, 3:] = dacc_dv
    return A


def augmented_rhs(
    t_s: float,
    y: np.ndarray,
    epoch_start: Any,
    force_models: list[ForceModel],
    mu: float = EARTH_MU_KM3_S2,
) -> list[float]:
    """Right-hand side for the augmented state [x; vec(Φ)].

    The augmented state has 6 + 36 = 42 components:
        y[0:6]     = spacecraft state x
        y[6:42]    = Φ flattened in row-major order

    Parameters
    ----------
    t_s : float
        Time since epoch start [s].
    y : np.ndarray, shape (42,)
        Augmented state vector.
    epoch_start : Any
        Start epoch for time conversion.
    force_models : list[ForceModel]
        Active force models.
    mu : float
        Gravitational parameter [km³/s²].

    Returns
    -------
    list[float], shape (42,)
        Derivative of the augmented state.
    """
    from astropy.time import TimeDelta

    x = y[0:6]
    Phi = y[6:42].reshape(6, 6)

    state = FramedState(
        state=_state_vector_from_array(x),
        frame="GCRS",
        epoch=epoch_start + TimeDelta(float(t_s), format="sec"),
        model="variational",
        provenance="variational_integration",
    )

    # State derivative: dx/dt = f(x, t)
    evaluations = [
        m.force_evaluation(state.epoch, tuple(state.position), tuple(state.velocity))
        for m in force_models
    ]
    total_accel, _ = compose_accelerations(evaluations)
    xdot = np.concatenate([state.velocity, total_accel])

    # Variational derivative: dΦ/dt = A(t) Φ
    A = dynamics_jacobian(state, state.epoch, force_models, mu)
    Phidot = (A @ Phi).reshape(-1)

    return list(np.concatenate([xdot, Phidot]))


def integrate_variational(
    initial_state: FramedState,
    end_epoch: Any,
    force_models: list[ForceModel],
    mu: float = EARTH_MU_KM3_S2,
    rtol: float = 1e-10,
    atol: float = 1e-12,
    max_step_s: float | None = 60.0,
    process_noise: Any = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Integrate the nominal state, STM, and process-noise covariance.

    Solves the augmented system:

        dx/dt   = f(x, t)
        dΦ/dt   = A(t) Φ,     Φ(t₀) = I₆
        dQ/dt   = A Q + Q Aᵀ + G Qa Gᵀ,  Q(t₀) = 0

    using scipy.integrate.solve_ivp with DOP853.

    Parameters
    ----------
    initial_state : FramedState
        Initial spacecraft state in GCRS.
    end_epoch : Any
        End epoch for integration.
    force_models : list[ForceModel]
        Active force models.
    mu : float
        Gravitational parameter [km³/s²].
    rtol : float
        Relative tolerance for the integrator.
    atol : float
        Absolute tolerance for the integrator.
    max_step_s : float | None
        Maximum step size [s].
    process_noise : process_noise | None
        Process-noise configuration. If None, Qd = 0.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray]
        (state_at_end, Phi_at_end, Qd_at_end) where state_at_end has shape
        (6,), Phi_at_end has shape (6, 6), and Qd_at_end has shape (6, 6).
    """
    from scipy.integrate import solve_ivp

    y0 = np.zeros(78, dtype=float)
    y0[0:6] = [
        initial_state.x,
        initial_state.y,
        initial_state.z,
        initial_state.vx,
        initial_state.vy,
        initial_state.vz,
    ]
    y0[6:42] = np.eye(6).reshape(-1)  # Φ(t₀) = I₆
    y0[42:78] = np.zeros(36)  # Q(t₀) = 0

    span_s = (end_epoch - initial_state.epoch).sec

    # Build G Qa Gᵀ once
    if process_noise is not None:
        Qa_arr = np.asarray(process_noise.Qa, dtype=float)
        G_Qa_Gt = np.zeros((6, 6), dtype=float)
        G_Qa_Gt[3:, 3:] = Qa_arr  # G = [0; I], so G Qa Gᵀ = [[0, 0], [0, Qa]]
    else:
        G_Qa_Gt = np.zeros((6, 6), dtype=float)

    def augmented_rhs_with_q(
        t_s: float, y: np.ndarray, epoch_start: Any, force_models: list[ForceModel], mu: float
    ) -> list[float]:
        from astropy.time import TimeDelta

        x = y[0:6]
        Phi = y[6:42].reshape(6, 6)
        Q = y[42:78].reshape(6, 6)

        state = FramedState(
            state=_state_vector_from_array(x),
            frame="GCRS",
            epoch=epoch_start + TimeDelta(float(t_s), format="sec"),
            model="variational",
            provenance="variational_integration",
        )

        evaluations = [
            m.force_evaluation(state.epoch, tuple(state.position), tuple(state.velocity))
            for m in force_models
        ]
        total_accel, _ = compose_accelerations(evaluations)
        xdot = np.concatenate([state.velocity, total_accel])

        A = dynamics_jacobian(state, state.epoch, force_models, mu)
        Phidot = (A @ Phi).reshape(-1)
        Qdot = (A @ Q + Q @ A.T + G_Qa_Gt).reshape(-1)

        return list(np.concatenate([xdot, Phidot, Qdot]))

    solution = solve_ivp(
        augmented_rhs_with_q,
        (0.0, span_s),
        y0,
        method="DOP853",
        rtol=rtol,
        atol=atol,
        max_step=max_step_s,
        args=(initial_state.epoch, force_models, mu),
    )

    if not solution.success:
        raise RuntimeError(f"Variational integration failed: {solution.message}")

    y_final = solution.y[:, -1]
    state_end = y_final[0:6]
    Phi_end = y_final[6:42].reshape(6, 6)
    Qd_end = y_final[42:78].reshape(6, 6)
    return state_end, Phi_end, Qd_end
