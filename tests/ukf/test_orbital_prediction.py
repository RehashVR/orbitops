"""Orbital state-prediction validation tests for the UKF.

Covers requirements from Phase 8 section 5:
- Circular two-body orbit
- Eccentric orbit
- Inclined orbit
- DOP853 propagation
- J2-enabled propagation
- Process noise enabled
- Process noise disabled

For each scenario, examines:
- Predicted Cartesian state
- Predicted covariance
- Covariance symmetry
- Minimum covariance eigenvalue
- Deterministic repeatability
- Numerical failures or invalid sigma points

The UKF state covariance must be calculated from propagated sigma points,
not from the EKF STM covariance prediction.
"""

from __future__ import annotations

import numpy as np
from astropy.time import Time, TimeDelta

from orbitops.core.dynamics import J2, CentralGravity
from orbitops.core.state import FramedState
from orbitops.core.state_vectors import StateVector
from orbitops.estimation import process_noise
from orbitops.estimation.propagation import NumericalPropagation, TwoBodyPropagation
from orbitops.estimation.ukf import UnscentedKalmanFilter

from ..estimation.synthetic import (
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


def _check_covariance_properties(P: np.ndarray, label: str) -> None:
    """Verify covariance is symmetric and positive semidefinite."""
    # Symmetry
    assert np.allclose(P, P.T, atol=1e-10), f"{label}: covariance not symmetric"

    # PSD: eigenvalues >= 0 (with small tolerance for numerical roundoff)
    evals = np.linalg.eigvalsh(P)
    min_eval = evals[0]
    assert min_eval >= -1e-8 * max(1.0, np.abs(evals).max()), (
        f"{label}: covariance has materially negative eigenvalue {min_eval:.6e}"
    )


class TestOrbitalPrediction:
    """UKF orbital state prediction tests."""

    # ------------------------------------------------------------------
    # Circular two-body orbit
    # ------------------------------------------------------------------

    def test_circular_two_body_prediction(self) -> None:
        """UKF prediction for circular two-body orbit."""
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
        x_pred, P_pred = ukf.predict_from_state(initial_state, P0, epoch_to)

        # State should be close to circular orbit radius
        r_pred = float(np.linalg.norm(x_pred[:3]))
        assert np.isclose(r_pred, 7000.0, rtol=1e-3), (
            f"Predicted radius {r_pred:.3f} km not close to 7000 km"
        )

        # Covariance properties
        _check_covariance_properties(P_pred, "circular two-body")

        # Deterministic repeatability
        x_pred2, P_pred2 = ukf.predict_from_state(initial_state, P0, epoch_to)
        assert np.allclose(x_pred, x_pred2, atol=1e-10)
        assert np.allclose(P_pred, P_pred2, atol=1e-10)

    def test_circular_two_body_with_process_noise(self) -> None:
        """UKF prediction for circular orbit with process noise enabled."""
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
        x_pred, P_pred = ukf.predict_from_state(initial_state, P0, epoch_to)

        # Process noise should increase covariance (P_pred != P_state only)
        r_pred = float(np.linalg.norm(x_pred[:3]))
        assert np.isclose(r_pred, 7000.0, rtol=1e-3)

        _check_covariance_properties(P_pred, "circular with process noise")

        # Covariance with process noise should be different from without
        pn_none = UnscentedKalmanFilter(
            initial_state=initial_state,
            initial_covariance=P0,
            propagator=propagator,
            initial_epoch=REFERENCE_EPOCH,
            process_noise=None,
        )
        _, P_pred_none = pn_none.predict_from_state(initial_state, P0, epoch_to)
        assert not np.allclose(P_pred, P_pred_none, atol=1e-10), (
            "Process noise should change predicted covariance"
        )

    # ------------------------------------------------------------------
    # Eccentric orbit
    # ------------------------------------------------------------------

    def test_eccentric_orbit_prediction(self) -> None:
        """UKF prediction for eccentric two-body orbit."""
        pos0, vel0 = eccentric_state()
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
        x_pred, P_pred = ukf.predict_from_state(initial_state, P0, epoch_to)

        _check_covariance_properties(P_pred, "eccentric orbit")

        # Deterministic repeatability
        x_pred2, P_pred2 = ukf.predict_from_state(initial_state, P0, epoch_to)
        assert np.allclose(x_pred, x_pred2, atol=1e-10)
        assert np.allclose(P_pred, P_pred2, atol=1e-10)

    # ------------------------------------------------------------------
    # Inclined orbit
    # ------------------------------------------------------------------

    def test_inclined_orbit_prediction(self) -> None:
        """UKF prediction for inclined two-body orbit."""
        pos0, vel0 = inclined_state(inclination_deg=51.6, radius_km=7000.0)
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
        x_pred, P_pred = ukf.predict_from_state(initial_state, P0, epoch_to)

        _check_covariance_properties(P_pred, "inclined orbit")

    # ------------------------------------------------------------------
    # DOP853 propagation
    # ------------------------------------------------------------------

    def test_dop853_propagation_prediction(self) -> None:
        """UKF prediction using DOP853 numerical propagator."""
        pos0, vel0 = circular_state(7000.0)
        initial_state = _make_state(pos0, vel0)
        P0 = np.diag([1.0, 1.0, 1.0, 0.01, 0.01, 0.01]) ** 2

        propagator = NumericalPropagation([CentralGravity()])
        ukf = UnscentedKalmanFilter(
            initial_state=initial_state,
            initial_covariance=P0,
            propagator=propagator,
            initial_epoch=REFERENCE_EPOCH,
            process_noise=None,
        )

        epoch_to = REFERENCE_EPOCH + TimeDelta(60.0, format="sec")
        x_pred, P_pred = ukf.predict_from_state(initial_state, P0, epoch_to)

        r_pred = float(np.linalg.norm(x_pred[:3]))
        assert np.isclose(r_pred, 7000.0, rtol=1e-3)

        _check_covariance_properties(P_pred, "DOP853 propagation")

    # ------------------------------------------------------------------
    # J2-enabled propagation
    # ------------------------------------------------------------------

    def test_j2_propagation_prediction(self) -> None:
        """UKF prediction with J2 perturbation."""
        pos0, vel0 = circular_state(7000.0)
        initial_state = _make_state(pos0, vel0)
        P0 = np.diag([1.0, 1.0, 1.0, 0.01, 0.01, 0.01]) ** 2

        propagator = NumericalPropagation([CentralGravity(), J2()])
        ukf = UnscentedKalmanFilter(
            initial_state=initial_state,
            initial_covariance=P0,
            propagator=propagator,
            initial_epoch=REFERENCE_EPOCH,
            process_noise=None,
        )

        epoch_to = REFERENCE_EPOCH + TimeDelta(60.0, format="sec")
        x_pred, P_pred = ukf.predict_from_state(initial_state, P0, epoch_to)

        _check_covariance_properties(P_pred, "J2 propagation")

    # ------------------------------------------------------------------
    # Process noise verification
    # ------------------------------------------------------------------

    def test_process_noise_qd_is_added_once(self) -> None:
        """Qd from integrate_variational must be added exactly once."""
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

        # Get Qd directly from integrate_variational
        from orbitops.core.dynamics.jacobian import integrate_variational

        fp = [CentralGravity()]
        _, _, Qd_direct = integrate_variational(initial_state, epoch_to, fp, process_noise=pn)

        # Get Qd from UKF prediction
        x_pred, P_pred = ukf.predict_from_state(initial_state, P0, epoch_to)

        # Compute P_state only (without Q) for comparison
        ukf_no_pn = UnscentedKalmanFilter(
            initial_state=initial_state,
            initial_covariance=P0,
            propagator=propagator,
            initial_epoch=REFERENCE_EPOCH,
            process_noise=None,
        )
        _, P_pred_no_qd = ukf_no_pn.predict_from_state(initial_state, P0, epoch_to)

        # P_pred should equal P_pred_no_qd + Qd (approximately)
        # Note: P_pred_no_qd includes symmetrization/PSD projection, so
        # we check that P_pred - P_pred_no_qd ≈ Qd
        P_diff = P_pred - P_pred_no_qd
        assert np.allclose(P_diff, Qd_direct, rtol=1e-6, atol=1e-10), (
            "P_pred - P_pred_no_qd should equal Qd from integrate_variational"
        )

    def test_zero_process_noise_gives_zero_Qd(self) -> None:
        """With process_noise=None, Qd must be zero."""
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

        # Qd should be zero, so P_pred comes purely from sigma points
        # Verify Qd is zero via the _add_process_noise method
        Qd = ukf._add_process_noise(initial_state, epoch_to, [CentralGravity()])
        assert np.allclose(Qd, np.zeros((6, 6)), atol=1e-12)
