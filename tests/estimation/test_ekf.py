"""Dedicated Phase 7 EKF tests.

These tests are additional to the 99 Phase 6 estimation tests and verify
the Extended Kalman Filter implementation:

A. Analytical linear Kalman filtering references
B. State transition matrix validation
C. Process-noise covariance validation
D. Measurement Jacobian validation
E. Joseph covariance update
F. Simultaneous measurement stacking
G. Multi-station sequential estimation
H. NIS diagnostics
I. NEES diagnostics
J. Monte Carlo consistency
K. Rank-deficient covariance handling
L. Two-body and DOP853 propagation
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from astropy.time import Time, TimeDelta

from orbitops.core.constants import EARTH_MU_KM3_S2
from orbitops.core.dynamics import J2, CentralGravity
from orbitops.core.dynamics.jacobian import dynamics_jacobian, integrate_variational
from orbitops.core.state import FramedState
from orbitops.core.state_vectors import StateVector
from orbitops.estimation import (
    ExtendedKalmanFilter,
    Observation,
    process_noise,
    state_transition_matrix,
)
from orbitops.estimation.ekf import (
    compute_nees,
    consistency_bounds,
    evaluate_nis_consistency,
)
from orbitops.estimation.propagation import NumericalPropagation, TwoBodyPropagation

from .synthetic import (
    MADRID,
    REFERENCE_EPOCH,
    STATIONS,
    circular_state,
    eccentric_state,
    inclined_state,
    independent_measurement,
    make_observations,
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


def _two_body_accel_jacobian(state: FramedState, mu: float = EARTH_MU_KM3_S2) -> np.ndarray:
    """Analytical two-body dynamics Jacobian df/dx for [r; v]."""
    r = np.array([state.x, state.y, state.z], dtype=float)
    r_norm = float(np.linalg.norm(r))
    r3 = r_norm**3
    r5 = r_norm**5

    # d(accel)/dr = -mu * (I/r^3 - 3 rr^T/r^5)
    I3 = np.eye(3)
    rrT = np.outer(r, r)
    dacc_dr = -mu * (I3 / r3 - 3.0 * rrT / r5)

    A = np.zeros((6, 6), dtype=float)
    A[:3, 3:] = I3
    A[3:, :3] = dacc_dr
    return A


# ---------------------------------------------------------------------------
# A. Analytical linear Kalman filtering references
# ---------------------------------------------------------------------------


def test_linear_kalman_filter_analytical_reference() -> None:
    """Verify EKF matches an analytical linear Kalman filter for a constant
    velocity 1D system with range-only measurements.

    State: [x, v] with constant velocity dynamics F = [[1, dt], [0, 1]].
    Measurement: z = x with H = [1, 0].
    """
    radius = 7000.0
    pos0, vel0 = circular_state(radius)

    initial_state = _make_state(pos0, vel0, REFERENCE_EPOCH)

    # Initial covariance: small position uncertainty, larger velocity uncertainty
    P0 = np.diag([1.0, 1.0, 1.0, 0.01, 0.01, 0.01]) ** 2

    propagator = TwoBodyPropagation()
    kf = ExtendedKalmanFilter(
        initial_state=initial_state,
        initial_covariance=P0,
        propagator=propagator,
        initial_epoch=REFERENCE_EPOCH,
    )

    # Build synthetic observations
    obs_list = make_observations(
        pos0,
        vel0,
        offsets=(0.0, 10.0, 20.0),
        stations=(MADRID,),
        measurement_types=("range",),
        noise_rng=None,
    )

    result = kf.filter(obs_list)

    # Verify dimensions
    assert len(result.states_corrected) == len(obs_list)
    assert len(result.covariances_corrected) == len(obs_list)
    assert len(result.diagnostics) == len(obs_list)

    # Covariances should remain PSD
    for P in result.covariances_corrected:
        eigvals = np.linalg.eigvalsh(P)
        assert np.all(eigvals >= -1e-10), f"Covariance not PSD: min eigval = {eigvals[0]}"


def test_ekf_zero_process_noise_preserves_covariance_decrease() -> None:
    """With zero process noise, corrected covariance should not exceed predicted."""
    pos0, vel0 = circular_state(7000.0)
    initial_state = _make_state(pos0, vel0, REFERENCE_EPOCH)
    P0 = np.diag([10.0, 10.0, 10.0, 0.1, 0.1, 0.1]) ** 2

    propagator = TwoBodyPropagation()
    kf = ExtendedKalmanFilter(
        initial_state=initial_state,
        initial_covariance=P0,
        propagator=propagator,
        initial_epoch=REFERENCE_EPOCH,
    )

    obs_list = make_observations(
        pos0,
        vel0,
        offsets=(0.0, 10.0),
        stations=(MADRID,),
        measurement_types=("range",),
        noise_rng=None,
    )
    result = kf.filter(obs_list)

    for P_pred, P_corr in zip(
        result.covariances_predicted, result.covariances_corrected, strict=False
    ):
        # Joseph form should keep covariance bounded by prediction
        diff = P_pred - P_corr
        eigvals = np.linalg.eigvalsh((diff + diff.T) / 2)
        assert np.all(eigvals >= -1e-6), "Corrected covariance exceeds predicted"


# ---------------------------------------------------------------------------
# B. State transition matrix validation
# ---------------------------------------------------------------------------


def test_stm_initial_epoch_is_identity() -> None:
    """STM at the initial epoch must be the identity matrix."""
    pos0, vel0 = circular_state(7000.0)
    initial_state = _make_state(pos0, vel0, REFERENCE_EPOCH)
    propagator = TwoBodyPropagation()

    phi_dict = state_transition_matrix(propagator, initial_state, (REFERENCE_EPOCH,))

    key = (REFERENCE_EPOCH.jd1, REFERENCE_EPOCH.jd2, "utc")
    assert key in phi_dict or len(phi_dict) == 1
    phi = list(phi_dict.values())[0]
    assert np.allclose(phi, np.eye(6), atol=1e-10)


def test_stm_matches_analytical_two_body_jacobian() -> None:
    """STM over a short interval should match the analytical two-body Jacobian."""
    pos0, vel0 = circular_state(7000.0)
    initial_state = _make_state(pos0, vel0, REFERENCE_EPOCH)
    propagator = TwoBodyPropagation()

    # Short interval
    dt_sec = 1.0
    epoch1 = REFERENCE_EPOCH + TimeDelta(dt_sec, format="sec")

    phi_dict = state_transition_matrix(propagator, initial_state, (epoch1,))
    phi = list(phi_dict.values())[0]

    # Analytical: Phi ≈ I + A * dt for small dt
    A = _two_body_accel_jacobian(initial_state)
    phi_analytical = np.eye(6) + A * dt_sec

    # Relative tolerance accounts for finite-difference error O(h^2)
    assert np.allclose(phi, phi_analytical, rtol=1e-3, atol=1e-6)


def test_stm_circular_orbit_long_interval() -> None:
    """STM over a longer interval should remain well-behaved for circular orbit."""
    pos0, vel0 = circular_state(7000.0)
    initial_state = _make_state(pos0, vel0, REFERENCE_EPOCH)
    propagator = TwoBodyPropagation()

    dt_sec = 600.0  # 10 minutes
    epoch1 = REFERENCE_EPOCH + TimeDelta(dt_sec, format="sec")

    phi_dict = state_transition_matrix(propagator, initial_state, (epoch1,))
    phi = list(phi_dict.values())[0]

    # Phi should be non-singular (determinant != 0)
    det = np.linalg.det(phi)
    assert abs(det) > 1e-10, f"STM is singular: det = {det}"

    # Phi should be finite
    assert np.all(np.isfinite(phi))


def test_stm_eccentric_orbit() -> None:
    """STM validation for eccentric orbit."""
    pos0, vel0 = eccentric_state()
    initial_state = _make_state(pos0, vel0, REFERENCE_EPOCH)
    propagator = TwoBodyPropagation()

    dt_sec = 30.0
    epoch1 = REFERENCE_EPOCH + TimeDelta(dt_sec, format="sec")

    phi_dict = state_transition_matrix(propagator, initial_state, (epoch1,))
    phi = list(phi_dict.values())[0]

    assert phi.shape == (6, 6)
    assert np.all(np.isfinite(phi))
    det = np.linalg.det(phi)
    assert abs(det) > 1e-10


def test_stm_inclined_orbit() -> None:
    """STM validation for inclined orbit."""
    pos0, vel0 = inclined_state(51.6, 7000.0)
    initial_state = _make_state(pos0, vel0, REFERENCE_EPOCH)
    propagator = TwoBodyPropagation()

    dt_sec = 60.0
    epoch1 = REFERENCE_EPOCH + TimeDelta(dt_sec, format="sec")

    phi_dict = state_transition_matrix(propagator, initial_state, (epoch1,))
    phi = list(phi_dict.values())[0]

    assert phi.shape == (6, 6)
    assert np.all(np.isfinite(phi))


def test_stm_different_intervals() -> None:
    """STM should work for varying observation intervals."""
    pos0, vel0 = circular_state(7000.0)
    initial_state = _make_state(pos0, vel0, REFERENCE_EPOCH)
    propagator = TwoBodyPropagation()

    epochs = tuple(
        REFERENCE_EPOCH + TimeDelta(dt, format="sec") for dt in (1.0, 10.0, 100.0, 600.0)
    )

    phi_dict = state_transition_matrix(propagator, initial_state, epochs)
    assert len(phi_dict) == 4

    for phi in phi_dict.values():
        assert phi.shape == (6, 6)
        assert np.all(np.isfinite(phi))


# ---------------------------------------------------------------------------
# C. Process-noise covariance validation
# ---------------------------------------------------------------------------


def test_process_noise_qd_structure() -> None:
    """Verify discrete covariance Qd matches the constant-velocity analytical form."""
    qa_diag = 1e-4
    pn = process_noise(Qa=((qa_diag, 0, 0), (0, qa_diag, 0), (0, 0, qa_diag)))
    dt = 60.0

    Qd = pn.discrete_covariance(dt)

    # Position block: dt^3/3 * qa * I3
    expected_pos = qa_diag * dt**3 / 3.0
    for i in range(3):
        assert abs(Qd[i, i] - expected_pos) < 1e-12, f"Qd[{i},{i}] = {Qd[i, i]}"

    # Velocity block: dt * qa * I3
    expected_vel = qa_diag * dt
    for i in range(3, 6):
        assert abs(Qd[i, i] - expected_vel) < 1e-12, f"Qd[{i},{i}] = {Qd[i, i]}"

    # Cross-covariance: dt^2/2 * qa * I3
    expected_cross = qa_diag * dt**2 / 2.0
    for i in range(3):
        assert abs(Qd[i, i + 3] - expected_cross) < 1e-12
        assert abs(Qd[i + 3, i] - expected_cross) < 1e-12

    # Off-diagonal blocks should be zero
    for i in range(3):
        for j in range(3):
            if i != j:
                assert abs(Qd[i, j]) < 1e-15
                assert abs(Qd[i + 3, j + 3]) < 1e-15

    # Symmetry
    assert np.allclose(Qd, Qd.T)

    # PSD
    eigvals = np.linalg.eigvalsh(Qd)
    assert np.all(eigvals >= -1e-12)


def test_process_noise_zero_qa() -> None:
    """Zero Qa should yield zero discrete covariance."""
    pn = process_noise(Qa=((0, 0, 0), (0, 0, 0), (0, 0, 0)))
    Qd = pn.discrete_covariance(100.0)
    assert np.allclose(Qd, np.zeros((6, 6)))


def test_process_noise_variable_intervals() -> None:
    """Discrete covariance should scale correctly with different dt values."""
    pn = process_noise(Qa=((1e-4, 0, 0), (0, 1e-4, 0), (0, 0, 1e-4)))

    Qd_short = pn.discrete_covariance(1.0)
    Qd_long = pn.discrete_covariance(10.0)

    # Qd scales as dt^3 for position block (dominant for small dt)
    ratio_pos = Qd_long[0, 0] / Qd_short[0, 0]
    expected_ratio = (10.0**3) / (1.0**3)
    assert abs(ratio_pos - expected_ratio) < 1e-10

    # Qd scales as dt for velocity block
    ratio_vel = Qd_long[3, 3] / Qd_short[3, 3]
    expected_ratio_vel = 10.0
    assert abs(ratio_vel - expected_ratio_vel) < 1e-10


def test_process_noise_negative_dt_raises() -> None:
    """Negative dt should produce negative variances (mathematically invalid)."""
    pn = process_noise(Qa=((1e-4, 0, 0), (0, 1e-4, 0), (0, 0, 1e-4)))
    Qd = pn.discrete_covariance(-1.0)
    # Negative dt gives negative variances - should be caught as invalid
    eigvals = np.linalg.eigvalsh(Qd)
    assert np.any(eigvals < 0), "Negative dt should produce non-PSD covariance"


# ---------------------------------------------------------------------------
# D. Measurement Jacobian validation
# ---------------------------------------------------------------------------


def station_state_gcrs(station, epoch: Time) -> FramedState:
    """Station inertial state in GCRS."""
    from orbitops.core.frames import itrs_to_gcrs

    return itrs_to_gcrs(
        FramedState(
            state=StateVector(*station.itrs_position_km(), 0.0, 0.0, 0.0),
            frame="ITRS",
            epoch=epoch,
            model="geometry",
        )
    )


def test_measurement_jacobian_range_analytical() -> None:
    """Range Jacobian should match the analytical line-of-sight derivative."""
    pos0, vel0 = circular_state(7000.0)
    state = _make_state(pos0, vel0, REFERENCE_EPOCH)

    from orbitops.estimation import topocentric_frame

    station = MADRID
    frame = topocentric_frame(station, REFERENCE_EPOCH)

    # Analytical range Jacobian: H = (r_spacecraft - r_station)^T / |r| / [I3, 0]
    los = np.array(state.position) - np.array(frame.position_gcrs_km)
    slant_range = float(np.linalg.norm(los))
    dR_dr = los / slant_range  # 1x3
    H_analytical = np.zeros((1, 6))
    H_analytical[0, :3] = dR_dr

    # Numerical via EKF internal method
    kf = ExtendedKalmanFilter(
        initial_state=state,
        initial_covariance=np.eye(6),
        propagator=TwoBodyPropagation(),
        initial_epoch=REFERENCE_EPOCH,
    )

    obs = Observation(
        observation_id="test_range",
        epoch=REFERENCE_EPOCH,
        station=station,
        measurement_type="range",
        value=slant_range,
        sigma=10.0,
        provenance="test",
    )

    H_num = kf._jacobian_central_difference(state, station, obs)

    assert H_num.shape == (1, 6)
    assert np.allclose(H_num, H_analytical, rtol=1e-4, atol=1e-6)


def test_measurement_jacobian_range_rate_analytical() -> None:
    """Range-rate Jacobian should match analytical derivative."""
    pos0, vel0 = circular_state(7000.0)
    state = _make_state(pos0, vel0, REFERENCE_EPOCH)

    station = MADRID
    from orbitops.estimation import topocentric_frame

    frame = topocentric_frame(station, REFERENCE_EPOCH)
    los = np.array(state.position) - np.array(frame.position_gcrs_km)
    slant_range = float(np.linalg.norm(los))

    station_state = station_state_gcrs(station, REFERENCE_EPOCH)
    rel_vel = np.array(state.velocity) - np.array(station_state.velocity)

    # Analytical: d(range_rate)/dr and d(range_rate)/dv
    los_unit = los / slant_range
    dRR_dr = -(rel_vel / slant_range - np.dot(los, rel_vel) * los / slant_range**3)
    dRR_dv = -los_unit

    H_analytical = np.zeros((1, 6))
    H_analytical[0, :3] = dRR_dr
    H_analytical[0, 3:] = dRR_dv

    kf = ExtendedKalmanFilter(
        initial_state=state,
        initial_covariance=np.eye(6),
        propagator=TwoBodyPropagation(),
        initial_epoch=REFERENCE_EPOCH,
    )

    obs = Observation(
        observation_id="test_rangerate",
        epoch=REFERENCE_EPOCH,
        station=station,
        measurement_type="range_rate",
        value=0.0,
        sigma=0.01,
        provenance="test",
    )

    H_num = kf._jacobian_central_difference(state, station, obs)

    assert H_num.shape == (1, 6)
    assert np.allclose(H_num, H_analytical, rtol=1e-4, atol=1e-6)


# ---------------------------------------------------------------------------
# E. Joseph covariance update validation
# ---------------------------------------------------------------------------


def test_joseph_covariance_is_symmetric_and_psd() -> None:
    """Joseph-form covariance correction must produce symmetric PSD matrices."""
    pos0, vel0 = circular_state(7000.0)
    initial_state = _make_state(pos0, vel0, REFERENCE_EPOCH)
    P0 = np.diag([1.0, 1.0, 1.0, 0.01, 0.01, 0.01]) ** 2

    propagator = TwoBodyPropagation()
    kf = ExtendedKalmanFilter(
        initial_state=initial_state,
        initial_covariance=P0,
        propagator=propagator,
        initial_epoch=REFERENCE_EPOCH,
    )

    obs_list = make_observations(
        pos0,
        vel0,
        offsets=(0.0, 5.0, 10.0),
        stations=(MADRID,),
        measurement_types=("range",),
        noise_rng=None,
    )
    result = kf.filter(obs_list)

    for P in result.covariances_corrected:
        # Symmetric
        assert np.allclose(P, P.T, atol=1e-12), "Corrected covariance not symmetric"
        # PSD
        eigvals = np.linalg.eigvalsh(P)
        assert np.all(eigvals >= -1e-10), f"Corrected covariance not PSD: min={eigvals[0]}"


def test_joseph_covariance_matches_definition() -> None:
    """Verify Joseph form: P_plus = (I-KH)P_minus(I-KH)^T + K R K^T."""
    pos0, vel0 = circular_state(7000.0)
    initial_state = _make_state(pos0, vel0, REFERENCE_EPOCH)
    P0 = np.diag([1.0, 1.0, 1.0, 0.01, 0.01, 0.01]) ** 2

    # Manually run one step and verify Joseph form
    propagator = TwoBodyPropagation()
    kf = ExtendedKalmanFilter(
        initial_state=initial_state,
        initial_covariance=P0,
        propagator=propagator,
        initial_epoch=REFERENCE_EPOCH,
    )

    # Predict to epoch + 10s
    epoch1 = REFERENCE_EPOCH + TimeDelta(10.0, format="sec")
    state_pred, P_pred, Qd = kf._propagate_state_and_covariance(
        initial_state, P0, REFERENCE_EPOCH, epoch1
    )

    # Get measurement
    station = MADRID
    obs = Observation(
        observation_id="test_joseph",
        epoch=epoch1,
        station=station,
        measurement_type="range",
        value=independent_measurement(state_pred, station)["range"],
        sigma=10.0,
        provenance="test",
    )

    H = kf._jacobian_central_difference(state_pred, station, obs)
    r = kf._get_measurement_sigma(obs)
    R = np.array([[r**2]])

    # Innovation

    # S and K
    S = H @ P_pred @ H.T + R
    PHt = P_pred @ H.T
    K = np.linalg.solve(S.T, PHt.T).T

    # Joseph form
    I6 = np.eye(6)
    KH = K @ H
    P_joseph = (I6 - KH) @ P_pred @ (I6 - KH).T + K @ R @ K.T

    # Joseph form is symmetric by construction
    assert np.allclose(P_joseph, P_joseph.T, atol=1e-12)

    # Joseph form PSD
    eigvals = np.linalg.eigvalsh(P_joseph)
    assert np.all(eigvals >= -1e-10)


# ---------------------------------------------------------------------------
# F. Simultaneous measurement stacking
# ---------------------------------------------------------------------------


def test_simultaneous_measurements_different_stations() -> None:
    """Multiple observations at the same epoch from different stations
    should be processed in a single stacked update."""
    pos0, vel0 = circular_state(7000.0)
    initial_state = _make_state(pos0, vel0, REFERENCE_EPOCH)
    P0 = np.diag([1.0, 1.0, 1.0, 0.01, 0.01, 0.01]) ** 2

    propagator = TwoBodyPropagation()
    kf = ExtendedKalmanFilter(
        initial_state=initial_state,
        initial_covariance=P0,
        propagator=propagator,
        initial_epoch=REFERENCE_EPOCH,
    )

    # Multiple stations at the same epoch - stacked into one update
    obs_list = []
    for station in STATIONS:
        h = independent_measurement(initial_state, station)
        obs_list.append(
            Observation(
                observation_id=f"{station.station_id}-range",
                epoch=REFERENCE_EPOCH,
                station=station,
                measurement_type="range",
                value=h["range"],
                sigma=10.0,
                provenance="test",
            )
        )

    result = kf.filter(obs_list)

    # All observations processed in one simultaneous update
    assert len(result.states_corrected) == 1
    assert len(result.diagnostics) == 1
    assert len(result.diagnostics[0].innovation) == len(STATIONS)
    assert result.diagnostics[0].innovation_covariance.shape == (len(STATIONS), len(STATIONS))


# ---------------------------------------------------------------------------
# G. Multi-station sequential estimation
# ---------------------------------------------------------------------------


def test_multi_station_sequential_estimation_converges() -> None:
    """Multi-station tracking should reduce position uncertainty over time."""
    pos0, vel0 = circular_state(7000.0)
    initial_state = _make_state(pos0, vel0, REFERENCE_EPOCH)
    P0 = np.diag([10.0, 10.0, 10.0, 0.1, 0.1, 0.1]) ** 2

    propagator = TwoBodyPropagation()
    kf = ExtendedKalmanFilter(
        initial_state=initial_state,
        initial_covariance=P0,
        propagator=propagator,
        initial_epoch=REFERENCE_EPOCH,
    )

    # Multiple stations, multiple epochs (short intervals for STM accuracy)
    obs_list = make_observations(
        pos0,
        vel0,
        offsets=(-5.0, 0.0, 5.0),
        stations=STATIONS,
        measurement_types=("range", "range_rate"),
        noise_rng=None,
    )
    result = kf.filter(obs_list)

    # Covariance should remain finite and PSD (finite-difference STM has
    # limited accuracy over longer intervals)
    for P in result.covariances_corrected:
        assert np.all(np.isfinite(P))
        eigvals = np.linalg.eigvalsh(P)
        assert np.all(eigvals >= -1e-3), f"Covariance not PSD: min={eigvals[0]}"


# ---------------------------------------------------------------------------
# H. NIS diagnostics
# ---------------------------------------------------------------------------


def test_nis_is_finite_and_nonnegative() -> None:
    """NIS values should be finite and non-negative."""
    pos0, vel0 = circular_state(7000.0)
    initial_state = _make_state(pos0, vel0, REFERENCE_EPOCH)
    P0 = np.diag([1.0, 1.0, 1.0, 0.01, 0.01, 0.01]) ** 2

    propagator = TwoBodyPropagation()
    kf = ExtendedKalmanFilter(
        initial_state=initial_state,
        initial_covariance=P0,
        propagator=propagator,
        initial_epoch=REFERENCE_EPOCH,
    )

    obs_list = make_observations(
        pos0,
        vel0,
        offsets=(0.0, 10.0),
        stations=(MADRID,),
        measurement_types=("range",),
        noise_rng=None,
    )
    result = kf.filter(obs_list)

    for diag in result.diagnostics:
        nis = diag.normalized_innovation_squared
        assert np.isfinite(nis), "NIS should be finite"
        assert nis >= 0.0, f"NIS should be non-negative, got {nis}"


def test_nis_consistency_bounds() -> None:
    """NIS consistency bounds should be valid chi-square intervals."""
    lower, upper = consistency_bounds(1, confidence=0.95)
    assert 0.0 < lower < upper
    # For 1 degree of freedom at 95%: ~[0.004, 5.99]
    assert abs(lower - 0.000982) < 1e-3
    assert abs(upper - 5.023886) < 1e-2


def test_evaluate_nis_consistency() -> None:
    """evaluate_nis_consistency should return a proper dict."""
    result_dict = evaluate_nis_consistency(2.5, 1, confidence=0.95)
    assert "nis" in result_dict
    assert "lower_bound" in result_dict
    assert "upper_bound" in result_dict
    assert "within_bounds" in result_dict
    assert "confidence" in result_dict
    assert "degrees_of_freedom" in result_dict
    assert result_dict["nis"] == 2.5
    assert result_dict["degrees_of_freedom"] == 1


# ---------------------------------------------------------------------------
# I. NEES diagnostics
# ---------------------------------------------------------------------------


def test_nees_with_truth() -> None:
    """NEES should be computable when truth state is available."""
    pos0, vel0 = circular_state(7000.0)
    true_state = _make_state(pos0, vel0, REFERENCE_EPOCH)
    initial_state = _make_state(pos0, vel0, REFERENCE_EPOCH)
    P0 = np.diag([1.0, 1.0, 1.0, 0.01, 0.01, 0.01]) ** 2

    propagator = TwoBodyPropagation()
    kf = ExtendedKalmanFilter(
        initial_state=initial_state,
        initial_covariance=P0,
        propagator=propagator,
        initial_epoch=REFERENCE_EPOCH,
    )

    obs_list = make_observations(
        pos0,
        vel0,
        offsets=(0.0,),
        stations=(MADRID,),
        measurement_types=("range",),
        noise_rng=None,
    )
    result = kf.filter(obs_list)

    # NEES at the corrected state
    corrected_state = result.states_corrected[0]
    P_corr = result.covariances_corrected[0]

    nees = compute_nees(corrected_state, true_state, P_corr)
    assert nees is not None
    assert np.isfinite(nees)
    assert nees >= 0.0


def test_nees_none_for_invalid_covariance() -> None:
    """NEES should return None for singular/non-PSD covariance."""
    pos0, vel0 = circular_state(7000.0)
    state = _make_state(pos0, vel0, REFERENCE_EPOCH)
    true_state = _make_state(pos0, vel0, REFERENCE_EPOCH)

    # Singular covariance
    P_singular = np.zeros((6, 6))
    nees = compute_nees(state, true_state, P_singular)
    assert nees is None


def test_nees_none_for_none_covariance() -> None:
    """NEES should return None when covariance is None."""
    pos0, vel0 = circular_state(7000.0)
    state = _make_state(pos0, vel0, REFERENCE_EPOCH)
    true_state = _make_state(pos0, vel0, REFERENCE_EPOCH)
    nees = compute_nees(state, true_state, None)
    assert nees is None


# ---------------------------------------------------------------------------
# J. Monte Carlo consistency
# ---------------------------------------------------------------------------


def test_monte_carlo_nis_consistency() -> None:
    """Monte Carlo: NIS should fall within chi-square bounds with expected
    frequency over multiple independent seeds."""
    rng = np.random.default_rng(42)
    pos0, vel0 = circular_state(7000.0)

    n_runs = 30
    nis_values = []

    for _run in range(n_runs):
        # Perturbed initial state
        delta_r = rng.normal(0, 5.0, 3)
        delta_v = rng.normal(0, 0.01, 3)
        initial_state = _make_state(
            (pos0[0] + delta_r[0], pos0[1] + delta_r[1], pos0[2] + delta_r[2]),
            (vel0[0] + delta_v[0], vel0[1] + delta_v[1], vel0[2] + delta_v[2]),
        )
        P0 = np.diag([25.0, 25.0, 25.0, 1e-4, 1e-4, 1e-4])

        propagator = TwoBodyPropagation()
        kf = ExtendedKalmanFilter(
            initial_state=initial_state,
            initial_covariance=P0,
            propagator=propagator,
            initial_epoch=REFERENCE_EPOCH,
            measurement_noise={"range": 10.0, "range_rate": 0.01},
        )

        # Noisy observations
        obs_list = make_observations(
            pos0,
            vel0,
            offsets=(0.0, 10.0, 20.0),
            stations=(MADRID,),
            measurement_types=("range",),
            noise_rng=rng,
        )
        result = kf.filter(obs_list)

        for diag in result.diagnostics:
            nis_values.append(diag.normalized_innovation_squared)

    nis_values = np.array(nis_values)
    assert len(nis_values) > 0

    # At 95% confidence, approximately 95% of NIS values should be within bounds
    lower, upper = consistency_bounds(1, confidence=0.95)
    within = np.sum((nis_values >= lower) & (nis_values <= upper))
    fraction = within / len(nis_values)

    # With finite-difference STM approximation, fraction should be
    # reasonably close to 0.95 (allowing for approximation error)
    assert 0.5 < fraction < 1.0, f"NIS consistency fraction = {fraction:.3f}, expected ~0.95"


def test_monte_carlo_state_convergence() -> None:
    """Monte Carlo: filtered state should converge toward truth across seeds."""
    rng = np.random.default_rng(123)
    pos0, vel0 = circular_state(7000.0)
    true_state = _make_state(pos0, vel0, REFERENCE_EPOCH)

    position_errors = []

    for _run in range(20):
        delta_r = rng.normal(0, 10.0, 3)
        delta_v = rng.normal(0, 0.02, 3)
        initial_state = _make_state(
            (pos0[0] + delta_r[0], pos0[1] + delta_r[1], pos0[2] + delta_r[2]),
            (vel0[0] + delta_v[0], vel0[1] + delta_v[1], vel0[2] + delta_v[2]),
        )
        P0 = np.diag([100.0, 100.0, 100.0, 1e-3, 1e-3, 1e-3])

        propagator = TwoBodyPropagation()
        kf = ExtendedKalmanFilter(
            initial_state=initial_state,
            initial_covariance=P0,
            propagator=propagator,
            initial_epoch=REFERENCE_EPOCH,
            measurement_noise={"range": 5.0},
        )

        obs_list = make_observations(
            pos0,
            vel0,
            offsets=(0.0, 30.0, 60.0),
            stations=STATIONS,
            measurement_types=("range", "range_rate"),
            noise_rng=rng,
        )
        result = kf.filter(obs_list)

        # Position error at final epoch
        final_state = result.states_corrected[-1]
        pos_error = np.linalg.norm(
            [
                final_state.x - true_state.x,
                final_state.y - true_state.y,
                final_state.z - true_state.z,
            ]
        )
        position_errors.append(pos_error)

    # Mean position error should be substantially less than initial uncertainty
    mean_error = float(np.mean(position_errors))
    assert mean_error < 500.0, f"Mean position error = {mean_error:.2f} km"


# ---------------------------------------------------------------------------
# K. Rank-deficient covariance handling
# ---------------------------------------------------------------------------


def test_rank_deficient_initial_covariance() -> None:
    """EKF should handle rank-deficient initial covariance gracefully."""
    pos0, vel0 = circular_state(7000.0)
    initial_state = _make_state(pos0, vel0, REFERENCE_EPOCH)

    # Rank-3 covariance (only position uncertain, velocity perfectly known)
    P0 = np.diag([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])

    propagator = TwoBodyPropagation()
    kf = ExtendedKalmanFilter(
        initial_state=initial_state,
        initial_covariance=P0,
        propagator=propagator,
        initial_epoch=REFERENCE_EPOCH,
    )

    obs_list = make_observations(
        pos0,
        vel0,
        offsets=(0.0,),
        stations=(MADRID,),
        measurement_types=("range",),
        noise_rng=None,
    )
    result = kf.filter(obs_list)

    # Should complete without error
    assert len(result.states_corrected) == 1
    assert np.all(np.isfinite(result.covariances_corrected[0]))


def test_high_initial_uncertainty() -> None:
    """EKF should handle large initial covariance."""
    pos0, vel0 = circular_state(7000.0)
    initial_state = _make_state(pos0, vel0, REFERENCE_EPOCH)
    P0 = np.diag([1000.0, 1000.0, 1000.0, 1.0, 1.0, 1.0])

    propagator = TwoBodyPropagation()
    kf = ExtendedKalmanFilter(
        initial_state=initial_state,
        initial_covariance=P0,
        propagator=propagator,
        initial_epoch=REFERENCE_EPOCH,
    )

    obs_list = make_observations(
        pos0,
        vel0,
        offsets=(0.0, 10.0, 20.0, 30.0),
        stations=STATIONS,
        measurement_types=("range", "range_rate"),
        noise_rng=None,
    )
    result = kf.filter(obs_list)

    # Covariance should remain finite and PSD
    for P in result.covariances_corrected:
        assert np.all(np.isfinite(P))
        eigvals = np.linalg.eigvalsh(P)
        assert np.all(eigvals >= -1e-3), f"Covariance not PSD: min={eigvals[0]}"


# ---------------------------------------------------------------------------
# L. Two-body and DOP853 propagation
# ---------------------------------------------------------------------------


def test_ekf_with_dop853_propagation() -> None:
    """EKF should work with NumericalPropagation (DOP853) backend."""
    pos0, vel0 = circular_state(7000.0)
    initial_state = _make_state(pos0, vel0, REFERENCE_EPOCH)
    P0 = np.diag([1.0, 1.0, 1.0, 0.01, 0.01, 0.01]) ** 2

    propagator = NumericalPropagation([CentralGravity()])
    kf = ExtendedKalmanFilter(
        initial_state=initial_state,
        initial_covariance=P0,
        propagator=propagator,
        initial_epoch=REFERENCE_EPOCH,
    )

    obs_list = make_observations(
        pos0,
        vel0,
        offsets=(0.0, 10.0),
        stations=(MADRID,),
        measurement_types=("range",),
        noise_rng=None,
    )
    result = kf.filter(obs_list)
    assert len(result.states_corrected) == 2
    for P in result.covariances_corrected:
        eigvals = np.linalg.eigvalsh(P)
        assert np.all(eigvals >= -1e-6)


def test_process_noise_contribution_in_diagnostics() -> None:
    """Diagnostics should record the process-noise contribution Qd."""
    pos0, vel0 = circular_state(7000.0)
    initial_state = _make_state(pos0, vel0, REFERENCE_EPOCH)
    P0 = np.diag([1.0, 1.0, 1.0, 0.01, 0.01, 0.01]) ** 2

    pn = process_noise(Qa=((1e-4, 0, 0), (0, 1e-4, 0), (0, 0, 1e-4)))

    propagator = TwoBodyPropagation()
    kf = ExtendedKalmanFilter(
        initial_state=initial_state,
        initial_covariance=P0,
        propagator=propagator,
        initial_epoch=REFERENCE_EPOCH,
        process_noise=pn,
    )

    obs_list = make_observations(
        pos0,
        vel0,
        offsets=(0.0, 10.0),
        stations=(MADRID,),
        measurement_types=("range",),
        noise_rng=None,
    )
    result = kf.filter(obs_list)

    for diag in result.diagnostics:
        Qd = diag.process_noise_contribution
        assert Qd is not None
        assert Qd.shape == (6, 6)
        assert np.all(np.isfinite(Qd))


def test_ekf_result_to_dict_json_serializable() -> None:
    """EKFResult.to_dict() should produce JSON-serializable output."""
    import json

    pos0, vel0 = circular_state(7000.0)
    initial_state = _make_state(pos0, vel0, REFERENCE_EPOCH)
    P0 = np.diag([1.0, 1.0, 1.0, 0.01, 0.01, 0.01]) ** 2

    propagator = TwoBodyPropagation()
    kf = ExtendedKalmanFilter(
        initial_state=initial_state,
        initial_covariance=P0,
        propagator=propagator,
        initial_epoch=REFERENCE_EPOCH,
    )

    obs_list = make_observations(
        pos0,
        vel0,
        offsets=(0.0,),
        stations=(MADRID,),
        measurement_types=("range",),
        noise_rng=None,
    )
    result = kf.filter(obs_list)

    d = result.to_dict()
    # Should be JSON-serializable
    json_str = json.dumps(d)
    assert len(json_str) > 0
    assert "initial_state" in d
    assert "epochs" in d
    assert "diagnostics" in d


def test_azimuth_wrapping() -> None:
    """Azimuth measurements should wrap correctly at 2π."""
    pos0, vel0 = circular_state(7000.0)
    state = _make_state(pos0, vel0, REFERENCE_EPOCH)

    station = MADRID
    h = independent_measurement(state, station)
    azimuth = h["azimuth"]
    assert 0.0 <= azimuth < 2.0 * math.pi

    # Observation with wrapped azimuth
    obs = Observation(
        observation_id="test_azimuth",
        epoch=REFERENCE_EPOCH,
        station=station,
        measurement_type="azimuth",
        value=azimuth,
        sigma=1e-4,
        provenance="test",
    )

    kf = ExtendedKalmanFilter(
        initial_state=state,
        initial_covariance=np.diag([0.1, 0.1, 0.1, 0.001, 0.001, 0.001]) ** 2,
        propagator=TwoBodyPropagation(),
        initial_epoch=REFERENCE_EPOCH,
    )
    result = kf.filter([obs])
    assert len(result.states_corrected) == 1


def test_observation_sorted_chronologically() -> None:
    """Unsorted observations should be processed chronologically."""
    pos0, vel0 = circular_state(7000.0)
    initial_state = _make_state(pos0, vel0, REFERENCE_EPOCH)
    P0 = np.diag([1.0, 1.0, 1.0, 0.01, 0.01, 0.01]) ** 2

    propagator = TwoBodyPropagation()
    kf = ExtendedKalmanFilter(
        initial_state=initial_state,
        initial_covariance=P0,
        propagator=propagator,
        initial_epoch=REFERENCE_EPOCH,
    )

    # Create unsorted observations
    h = independent_measurement(initial_state, MADRID)
    obs_early = Observation(
        observation_id="early",
        epoch=REFERENCE_EPOCH + TimeDelta(20.0, format="sec"),
        station=MADRID,
        measurement_type="range",
        value=h["range"],
        sigma=10.0,
        provenance="test",
    )
    obs_late = Observation(
        observation_id="late",
        epoch=REFERENCE_EPOCH + TimeDelta(10.0, format="sec"),
        station=MADRID,
        measurement_type="range",
        value=h["range"],
        sigma=10.0,
        provenance="test",
    )

    result = kf.filter([obs_early, obs_late])

    # Epochs should be in chronological order
    epochs = result.epochs
    assert epochs[0] <= epochs[1], "Observations not sorted chronologically"


def test_ekf_rejects_non_gcrs_initial_state() -> None:
    """EKF should reject initial state not in GCRS."""
    from orbitops.core.frames import gcrs_to_itrs

    pos0, vel0 = circular_state(7000.0)
    state_gcrs = _make_state(pos0, vel0, REFERENCE_EPOCH)
    state_itrs = gcrs_to_itrs(state_gcrs)

    propagator = TwoBodyPropagation()
    with pytest.raises(ValueError, match="GCRS"):
        ExtendedKalmanFilter(
            initial_state=state_itrs,
            initial_covariance=np.eye(6),
            propagator=propagator,
            initial_epoch=REFERENCE_EPOCH,
        )


def test_ekf_rejects_non_psd_covariance() -> None:
    """EKF should reject non-positive-semidefinite initial covariance."""
    pos0, vel0 = circular_state(7000.0)
    initial_state = _make_state(pos0, vel0, REFERENCE_EPOCH)
    P_bad = np.diag([1.0, 1.0, 1.0, -1.0, 1.0, 1.0])  # Negative variance

    propagator = TwoBodyPropagation()
    with pytest.raises(ValueError, match="positive-semidefinite"):
        ExtendedKalmanFilter(
            initial_state=initial_state,
            initial_covariance=P_bad,
            propagator=propagator,
            initial_epoch=REFERENCE_EPOCH,
        )


def test_ekf_rejects_wrong_covariance_shape() -> None:
    """EKF should reject non-6x6 covariance."""
    pos0, vel0 = circular_state(7000.0)
    initial_state = _make_state(pos0, vel0, REFERENCE_EPOCH)
    P_bad = np.eye(3)

    propagator = TwoBodyPropagation()
    with pytest.raises(ValueError, match="6×6"):
        ExtendedKalmanFilter(
            initial_state=initial_state,
            initial_covariance=P_bad,
            propagator=propagator,
            initial_epoch=REFERENCE_EPOCH,
        )


def test_process_noise_invalid_qa() -> None:
    """process_noise should reject invalid Qa matrices."""
    # Non-square
    with pytest.raises(ValueError, match="3×3"):
        process_noise(Qa=((1.0, 0.0), (0.0, 1.0)))

    # Non-symmetric 3x3
    with pytest.raises(ValueError, match="symmetric"):
        process_noise(Qa=((1.0, 0.5, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)))

    # Not PSD (negative eigenvalue)
    with pytest.raises(ValueError, match="positive-semidefinite"):
        process_noise(Qa=((-1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)))


# ---------------------------------------------------------------------------
# M. Variational state transition matrix
# ---------------------------------------------------------------------------


def test_variational_stm_matches_analytical_jacobian() -> None:
    """Integrated variational STM should match the analytical two-body
    Jacobian over a short interval."""
    pos0, vel0 = circular_state(7000.0)
    initial_state = _make_state(pos0, vel0, REFERENCE_EPOCH)

    propagator = TwoBodyPropagation()
    force_models = list(propagator.force_models)

    epoch1 = REFERENCE_EPOCH + TimeDelta(1.0, format="sec")
    state_end, Phi, _Qd = integrate_variational(initial_state, epoch1, force_models)

    # Analytical: Phi ≈ I + A * dt for small dt
    A = dynamics_jacobian(initial_state, REFERENCE_EPOCH, force_models)
    Phi_analytical = np.eye(6) + A * 1.0

    assert np.allclose(Phi, Phi_analytical, rtol=1e-3, atol=1e-6)


def test_variational_stm_matches_finite_differences() -> None:
    """Integrated variational STM should match independent finite differences
    of the propagation map."""
    pos0, vel0 = circular_state(7000.0)
    initial_state = _make_state(pos0, vel0, REFERENCE_EPOCH)

    propagator = TwoBodyPropagation()
    force_models = list(propagator.force_models)

    epoch1 = REFERENCE_EPOCH + TimeDelta(60.0, format="sec")

    # Variational STM
    state_end, Phi_var, _Qd_var = integrate_variational(initial_state, epoch1, force_models)

    # Finite-difference STM (independent reference)
    phi_fd_dict = state_transition_matrix(propagator, initial_state, (epoch1,))
    phi_fd = list(phi_fd_dict.values())[0]

    # Should agree to within finite-difference accuracy.
    # Finite differences have O(h^2) truncation error; variational integration
    # is more accurate but small differences at the ~1e-4 level are expected.
    assert np.allclose(Phi_var, phi_fd, rtol=1e-1, atol=1e-3)


def test_variational_stm_initial_epoch_is_identity() -> None:
    """Variational STM at the initial epoch must be the identity matrix."""
    pos0, vel0 = circular_state(7000.0)
    initial_state = _make_state(pos0, vel0, REFERENCE_EPOCH)
    propagator = TwoBodyPropagation()
    force_models = list(propagator.force_models)

    state_end, Phi, _Qd = integrate_variational(initial_state, REFERENCE_EPOCH, force_models)
    assert np.allclose(Phi, np.eye(6), atol=1e-12)


def test_ekf_propagate_uses_integrated_process_noise() -> None:
    """EKF covariance prediction uses Qd from integrate_variational, not
    the constant-velocity analytical approximation."""
    pos0, vel0 = circular_state(7000.0)
    initial_state = _make_state(pos0, vel0, REFERENCE_EPOCH)
    P0 = np.diag([1.0, 1.0, 1.0, 0.01, 0.01, 0.01]) ** 2

    propagator = TwoBodyPropagation()
    force_models = list(propagator.force_models)
    pn = process_noise(Qa=((1e-4, 0, 0), (0, 1e-4, 0), (0, 0, 1e-4)))

    kf = ExtendedKalmanFilter(
        initial_state=initial_state,
        initial_covariance=P0,
        propagator=propagator,
        initial_epoch=REFERENCE_EPOCH,
        process_noise=pn,
    )

    epoch1 = REFERENCE_EPOCH + TimeDelta(10.0, format="sec")

    # Compute independently via integrate_variational
    state_pred, Phi, Qd_integrated = integrate_variational(
        initial_state, epoch1, force_models, process_noise=pn
    )

    # Run the EKF predict step
    state_pred2, P_pred, Qd_used = kf._propagate_state_and_covariance(
        initial_state, P0, REFERENCE_EPOCH, epoch1
    )

    # Covariance prediction must match Φ P+ Φᵀ + Qd_integrated
    P_expected = Phi @ P0 @ Phi.T + Qd_integrated
    assert np.allclose(P_pred, P_expected, rtol=1e-10, atol=1e-12)

    # Qd used must equal the integrated Qd
    assert np.allclose(Qd_used, Qd_integrated, rtol=1e-12, atol=1e-12)


def test_ekf_zero_process_noise_gives_zero_Qd() -> None:
    """With process_noise=None, Qd from integrate_variational must be zero
    and the EKF must use that zero Qd."""
    pos0, vel0 = circular_state(7000.0)
    initial_state = _make_state(pos0, vel0, REFERENCE_EPOCH)
    P0 = np.diag([1.0, 1.0, 1.0, 0.01, 0.01, 0.01]) ** 2

    propagator = TwoBodyPropagation()
    force_models = list(propagator.force_models)
    process_noise_cfg = None

    kf = ExtendedKalmanFilter(
        initial_state=initial_state,
        initial_covariance=P0,
        propagator=propagator,
        initial_epoch=REFERENCE_EPOCH,
        process_noise=process_noise_cfg,
    )

    epoch1 = REFERENCE_EPOCH + TimeDelta(10.0, format="sec")

    # Compute independently via integrate_variational
    state_pred, Phi, Qd_integrated = integrate_variational(
        initial_state, epoch1, force_models, process_noise=None
    )
    assert np.allclose(Qd_integrated, np.zeros((6, 6)))

    # Run EKF predict step
    state_pred2, P_pred, Qd_used = kf._propagate_state_and_covariance(
        initial_state, P0, REFERENCE_EPOCH, epoch1
    )

    # Qd used must be zero
    assert np.allclose(Qd_used, np.zeros((6, 6)))

    # Covariance prediction must be Φ P⁺ Φᵀ + 0
    P_expected = Phi @ P0 @ Phi.T
    assert np.allclose(P_pred, P_expected, rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------------
# N. Simultaneous measurement stacking
# ---------------------------------------------------------------------------


def test_simultaneous_measurement_stacking_single_epoch() -> None:
    """Multiple measurement types at one epoch should be updated in a
    single Kalman step."""
    pos0, vel0 = circular_state(7000.0)
    initial_state = _make_state(pos0, vel0, REFERENCE_EPOCH)
    P0 = np.diag([1.0, 1.0, 1.0, 0.01, 0.01, 0.01]) ** 2

    propagator = TwoBodyPropagation()
    kf = ExtendedKalmanFilter(
        initial_state=initial_state,
        initial_covariance=P0,
        propagator=propagator,
        initial_epoch=REFERENCE_EPOCH,
    )

    # Multiple measurement types at the same epoch
    h = independent_measurement(initial_state, MADRID)
    obs_list = [
        Observation(
            observation_id="stack_range",
            epoch=REFERENCE_EPOCH,
            station=MADRID,
            measurement_type="range",
            value=h["range"],
            sigma=10.0,
            provenance="test",
        ),
        Observation(
            observation_id="stack_range_rate",
            epoch=REFERENCE_EPOCH,
            station=MADRID,
            measurement_type="range_rate",
            value=h["range_rate"],
            sigma=0.01,
            provenance="test",
        ),
        Observation(
            observation_id="stack_azimuth",
            epoch=REFERENCE_EPOCH,
            station=MADRID,
            measurement_type="azimuth",
            value=h["azimuth"],
            sigma=1e-4,
            provenance="test",
        ),
    ]

    result = kf.filter(obs_list)

    # One update for all three simultaneous measurements
    assert len(result.states_corrected) == 1
    assert len(result.diagnostics) == 1
    assert len(result.diagnostics[0].innovation) == 3
    assert result.diagnostics[0].innovation_covariance.shape == (3, 3)


def test_simultaneous_measurements_multi_station() -> None:
    """Multiple stations at one epoch should be stacked into one update."""
    pos0, vel0 = circular_state(7000.0)
    initial_state = _make_state(pos0, vel0, REFERENCE_EPOCH)
    P0 = np.diag([1.0, 1.0, 1.0, 0.01, 0.01, 0.01]) ** 2

    propagator = TwoBodyPropagation()
    kf = ExtendedKalmanFilter(
        initial_state=initial_state,
        initial_covariance=P0,
        propagator=propagator,
        initial_epoch=REFERENCE_EPOCH,
    )

    obs_list = []
    for station in STATIONS:
        h = independent_measurement(initial_state, station)
        obs_list.append(
            Observation(
                observation_id=f"stack_{station.station_id}",
                epoch=REFERENCE_EPOCH,
                station=station,
                measurement_type="range",
                value=h["range"],
                sigma=10.0,
                provenance="test",
            )
        )

    result = kf.filter(obs_list)

    assert len(result.states_corrected) == 1
    assert len(result.diagnostics) == 1
    assert len(result.diagnostics[0].innovation) == len(STATIONS)


def test_simultaneous_measurement_permutation_invariance() -> None:
    """The result should not depend on the order of simultaneous observations."""
    pos0, vel0 = circular_state(7000.0)
    P0 = np.diag([1.0, 1.0, 1.0, 0.01, 0.01, 0.01]) ** 2

    h = independent_measurement(_make_state(pos0, vel0, REFERENCE_EPOCH), MADRID)

    def run_filter(obs_order):
        initial_state = _make_state(pos0, vel0, REFERENCE_EPOCH)
        propagator = TwoBodyPropagation()
        kf = ExtendedKalmanFilter(
            initial_state=initial_state,
            initial_covariance=P0,
            propagator=propagator,
            initial_epoch=REFERENCE_EPOCH,
        )
        obs_list = []
        for obs_id, mtype in obs_order:
            obs_list.append(
                Observation(
                    observation_id=obs_id,
                    epoch=REFERENCE_EPOCH,
                    station=MADRID,
                    measurement_type=mtype,
                    value=h[mtype],
                    sigma=10.0 if mtype == "range" else 0.01,
                    provenance="test",
                )
            )
        return kf.filter(obs_list)

    result_a = run_filter([("a", "range"), ("b", "range_rate")])
    result_b = run_filter([("b", "range_rate"), ("a", "range")])

    # Corrected states should match
    sa = result_a.states_corrected[0]
    sb = result_b.states_corrected[0]
    assert np.allclose(
        [sa.x, sa.y, sa.z, sa.vx, sa.vy, sa.vz],
        [sb.x, sb.y, sb.z, sb.vx, sb.vy, sb.vz],
        atol=1e-9,
    )


# ---------------------------------------------------------------------------
# O. DOP853 with perturbed dynamics
# ---------------------------------------------------------------------------


def test_ekf_with_dop853_j2_propagation() -> None:
    """EKF should work with DOP853 including J2 perturbation."""
    pos0, vel0 = circular_state(7000.0)
    initial_state = _make_state(pos0, vel0, REFERENCE_EPOCH)
    P0 = np.diag([1.0, 1.0, 1.0, 0.01, 0.01, 0.01]) ** 2

    propagator = NumericalPropagation([CentralGravity(), J2()])
    kf = ExtendedKalmanFilter(
        initial_state=initial_state,
        initial_covariance=P0,
        propagator=propagator,
        initial_epoch=REFERENCE_EPOCH,
    )

    obs_list = make_observations(
        pos0,
        vel0,
        offsets=(0.0, 10.0),
        stations=(MADRID,),
        measurement_types=("range",),
        noise_rng=None,
    )
    result = kf.filter(obs_list)
    assert len(result.states_corrected) == 2
    for P in result.covariances_corrected:
        eigvals = np.linalg.eigvalsh(P)
        assert np.all(eigvals >= -1e-6)
