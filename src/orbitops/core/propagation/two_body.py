"""Two-body Keplerian propagation via the Universal Variable Formulation.

Implements Stumpff-function-based universal variable propagation for all
conic types (elliptic, parabolic, hyperbolic) with a safeguarded Newton
root solve on the universal anomaly.

Mathematical basis (Vallado / Bate-Mueller-White):

Stumpff functions:
    C(z) = (1 - cos(sqrt(z))) / z            (z > 0)
         = 1/2                               (z = 0)
         = (cosh(sqrt(-z)) - 1) / (-z)       (z < 0)

    S(z) = (sqrt(z) - sin(sqrt(z))) / sqrt(z**3)   (z > 0)
         = 1/6                               (z = 0)
         = (sinh(sqrt(-z)) - sqrt(-z)) / sqrt((-z)**3)   (z < 0)

Universal Kepler equation (solved for the universal anomaly x):

    f(x) = x**3 * S(z) + A * x**2 * C(z) + A * r0 * x - sqrt(mu) * dt
    where z = alpha * x**2, alpha = 2/|r0| - |v0|**2/mu (= 1/a),
          A = r0 * v_r0 / sqrt(mu)

Position and velocity at time dt are recovered from the Lagrange
coefficients:

    f_coeff = 1 - x**2 / r0 * C(z)
    g_coeff = dt - x**3 / sqrt(mu) * S(z)
    r = f_coeff * r0 + g_coeff * v0
    v = fdot_coeff * r0 + gdot_coeff * v0

with
    fdot_coeff = -sqrt(mu) * x / (r * r0) * (1 - z * S(z))
    gdot_coeff = 1 - x**2 / r * C(z)

Unit convention (project-wide, ADR-007):
- Position: kilometres (km)
- Velocity: kilometres per second (km/s)
- Time: seconds (s)
- Gravitational parameter: kilometres cubed per second squared (km^3/s^2)

The propagator preserves the reference frame of the input state: it never
assumes GCRS/J2000, TEME, or any other specific frame.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

from ..state_vectors import StateVector, cross_product, dot_product, state_vector_magnitude

__all__ = [
    "TwoBodyPropagator",
    "PropagationResult",
    "propagate_two_body",
]

# Convergence tolerance on the universal anomaly (dimensionless, in sqrt(km)).
_X_TOL: float = 1e-12
# Maximum Newton iterations.
_MAX_ITER: int = 50
# Bracketing safeguard: expand the search interval by this factor.
_BRACKET_EXPAND: float = 2.0


def _stumpff_c(z: float) -> float:
    """Stumpff C function."""
    if z > 1e-12:
        return (1.0 - math.cos(math.sqrt(z))) / z
    if z < -1e-12:
        return (math.cosh(math.sqrt(-z)) - 1.0) / (-z)
    return 0.5


def _stumpff_s(z: float) -> float:
    """Stumpff S function."""
    if z > 1e-12:
        return (math.sqrt(z) - math.sin(math.sqrt(z))) / (z ** 1.5)
    if z < -1e-12:
        return (math.sinh(math.sqrt(-z)) - math.sqrt(-z)) / ((-z) ** 1.5)
    return 1.0 / 6.0


def _kepler_residual(
    x: float,
    dt: float,
    r0: float,
    vr0: float,
    alpha: float,
    mu: float,
) -> float:
    """Universal Kepler equation residual f(x) (returns sqrt(mu)*dt - lhs)."""
    z = alpha * x * x
    cz = _stumpff_c(z)
    sz = _stumpff_s(z)
    lhs = x * x * x * sz + (r0 * vr0 / math.sqrt(mu)) * x * x * cz + r0 * x
    return lhs - math.sqrt(mu) * dt


def _kepler_residual_prime(
    x: float,
    r0: float,
    vr0: float,
    alpha: float,
    mu: float,
) -> float:
    """Derivative of the universal Kepler residual w.r.t. x."""
    z = alpha * x * x
    cz = _stumpff_c(z)
    sz = _stumpff_s(z)
    # dC/dz = (1 - z*S - 2*C) / (2*z) ; dS/dz = (C - 3*S) / (2*z)
    # dz/dx = 2*alpha*x
    if abs(z) > 1e-14:
        dcz_dz = (1.0 - z * sz - 2.0 * cz) / (2.0 * z)
        dsz_dz = (cz - 3.0 * sz) / (2.0 * z)
    else:
        dcz_dz = 0.0
        dsz_dz = 0.0
    dcz_dx = dcz_dz * 2.0 * alpha * x
    dsz_dx = dsz_dz * 2.0 * alpha * x
    return (
        3.0 * x * x * sz + x * x * x * dsz_dx
        + 2.0 * (r0 * vr0 / math.sqrt(mu)) * x * cz
        + (r0 * vr0 / math.sqrt(mu)) * x * x * dcz_dx
        + r0
    )


@dataclass(frozen=True)
class PropagationResult:
    """Result of a two-body propagation.

    Attributes:
        state: Propagated ``StateVector`` in the same frame as the input.
        epoch: Propagation epoch (input epoch + dt).
        mu: Gravitational parameter used [km^3/s^2].
        universal_anomaly: Converged universal anomaly x [sqrt(km)].
        iterations: Number of Newton iterations performed.
        converged: Whether the solver converged within tolerance.
    """

    state: StateVector
    epoch: float
    mu: float
    universal_anomaly: float
    iterations: int
    converged: bool


class TwoBodyPropagator:
    """Two-body Keplerian propagator using the universal variable formulation.

    Supports circular, elliptical, parabolic, and hyperbolic trajectories,
    forward and backward propagation, and near-parabolic conditions via
    numerically robust Stumpff functions and a safeguarded Newton solve.

    Attributes:
        mu: Earth gravitational parameter [km^3/s^2].
    """

    def __init__(self, mu: float = 398600.4418) -> None:
        if not math.isfinite(mu) or mu <= 0.0:
            raise ValueError("Gravitational parameter mu must be positive and finite.")
        self.mu = float(mu)

    def propagate(
        self,
        r0_km: tuple[float, float, float],
        v0_km_s: tuple[float, float, float],
        dt_seconds: float,
    ) -> PropagationResult:
        """Propagate a two-body state by an elapsed time.

        Args:
            r0_km: Initial position [km].
            v0_km_s: Initial velocity [km/s].
            dt_seconds: Elapsed time [s] (positive forward, negative backward).

        Returns:
            PropagationResult with the final state and solver diagnostics.

        Raises:
            ValueError: If the initial state is degenerate (zero position or
                velocity) or the solver fails to converge.
        """
        mu = self.mu
        r0 = state_vector_magnitude(r0_km)
        v0 = state_vector_magnitude(v0_km_s)
        if r0 <= 0.0:
            raise ValueError("Initial position magnitude must be positive.")
        if v0 <= 0.0:
            raise ValueError("Initial velocity magnitude must be positive.")

        vr0 = dot_product(r0_km, v0_km_s) / r0
        alpha = 2.0 / r0 - (v0 * v0) / mu

        # Reciprocal of semi-major axis; used only for diagnostics, never to
        # reject parabolic (alpha == 0) or hyperbolic (alpha < 0) states.
        a_km = 1.0 / alpha if alpha > 0.0 else float("nan")

        # Initial guess for the universal anomaly x.
        x = self._initial_guess(alpha, dt_seconds, r0, vr0, mu)

        # Safeguarded Newton solve with bisection fallback.
        x, iterations, converged = self._solve_universal_anomaly(
            x, dt_seconds, r0, vr0, alpha, mu
        )
        if not converged:
            raise ValueError(
                "Universal Kepler solver failed to converge within "
                f"{_MAX_ITER} iterations (dt={dt_seconds} s, alpha={alpha})."
            )

        z = alpha * x * x
        cz = _stumpff_c(z)
        sz = _stumpff_s(z)

        # Lagrange coefficients.
        f_coeff = 1.0 - (x * x / r0) * cz
        g_coeff = dt_seconds - (x * x * x / math.sqrt(mu)) * sz

        r_vec = (
            f_coeff * r0_km[0] + g_coeff * v0_km_s[0],
            f_coeff * r0_km[1] + g_coeff * v0_km_s[1],
            f_coeff * r0_km[2] + g_coeff * v0_km_s[2],
        )
        r_mag = state_vector_magnitude(r_vec)

        fdot_coeff = -(math.sqrt(mu) * x / (r_mag * r0)) * (1.0 - z * sz)
        gdot_coeff = 1.0 - (x * x / r_mag) * cz

        v_vec = (
            fdot_coeff * r0_km[0] + gdot_coeff * v0_km_s[0],
            fdot_coeff * r0_km[1] + gdot_coeff * v0_km_s[1],
            fdot_coeff * r0_km[2] + gdot_coeff * v0_km_s[2],
        )

        return PropagationResult(
            state=StateVector(
                x=r_vec[0], y=r_vec[1], z=r_vec[2],
                vx=v_vec[0], vy=v_vec[1], vz=v_vec[2],
            ),
            epoch=dt_seconds,
            mu=mu,
            universal_anomaly=x,
            iterations=iterations,
            converged=converged,
        )

    # ------------------------------------------------------------------
    # Internal solver
    # ------------------------------------------------------------------

    def _initial_guess(
        self,
        alpha: float,
        dt: float,
        r0: float,
        vr0: float,
        mu: float,
    ) -> float:
        """Initial guess for the universal anomaly x."""
        sqrt_mu = math.sqrt(mu)
        if alpha > 0.0:
            return sqrt_mu * alpha * dt
        if alpha < 0.0:
            # Hyperbolic: bounded guess based on max possible anomaly.
            return math.sqrt(-alpha) * abs(dt) * sqrt_mu
        # Parabolic: Barker-based estimate.
        return (mu / 2.0) ** (1.0 / 3.0) * abs(dt) + 1.0

    def _solve_universal_anomaly(
        self,
        x0: float,
        dt: float,
        r0: float,
        vr0: float,
        alpha: float,
        mu: float,
    ) -> tuple[float, int, bool]:
        """Safeguarded Newton solve with bisection fallback."""
        x = x0
        # Determine the sign of dt so the bracket straddles the root.
        direction = 1.0 if dt >= 0.0 else -1.0
        x = abs(x0) * direction

        f_prev = _kepler_residual(x, dt, r0, vr0, alpha, mu)
        if abs(f_prev) <= _X_TOL * max(1.0, abs(dt)):
            return x, 0, True

        # Expand a bracket around the initial guess.
        x_lo, x_hi = x, x + direction * _BRACKET_EXPAND
        f_lo = _kepler_residual(x_lo, dt, r0, vr0, alpha, mu)
        f_hi = _kepler_residual(x_hi, dt, r0, vr0, alpha, mu)
        for _ in range(20):
            if f_lo * f_hi <= 0.0:
                break
            x_lo, x_hi = x_hi, x_hi + direction * _BRACKET_EXPAND
            f_lo, f_hi = f_hi, _kepler_residual(x_hi, dt, r0, vr0, alpha, mu)
        else:
            return x, 0, False

        # Newton iterations safeguarded by the bracket.
        x_newton = x
        for iteration in range(1, _MAX_ITER + 1):
            f_val = _kepler_residual(x_newton, dt, r0, vr0, alpha, mu)
            if abs(f_val) <= _X_TOL * max(1.0, abs(dt)):
                return x_newton, iteration, True
            f_prime = _kepler_residual_prime(x_newton, r0, vr0, alpha, mu)
            if f_prime == 0.0:
                break
            x_trial = x_newton - f_val / f_prime
            # Safeguard: keep the trial inside the bracket.
            lo, hi = (x_lo, x_hi) if x_lo < x_hi else (x_hi, x_lo)
            if not (lo <= x_trial <= hi):
                x_trial = 0.5 * (lo + hi)  # bisection step
            x_newton = x_trial
            # Update bracket.
            f_trial = _kepler_residual(x_newton, dt, r0, vr0, alpha, mu)
            if f_lo * f_trial <= 0.0:
                x_hi, f_hi = x_newton, f_trial
            else:
                x_lo, f_lo = x_newton, f_trial

        f_final = _kepler_residual(x_newton, dt, r0, vr0, alpha, mu)
        converged = abs(f_final) <= _X_TOL * max(1.0, abs(dt))
        return x_newton, _MAX_ITER, converged


def propagate_two_body(
    r0_km: tuple[float, float, float],
    v0_km_s: tuple[float, float, float],
    dt_seconds: float,
    mu: float = 398600.4418,
) -> PropagationResult:
    """Convenience function: propagate a two-body state by dt.

    See :class:`TwoBodyPropagator.propagate` for details.
    """
    return TwoBodyPropagator(mu=mu).propagate(r0_km, v0_km_s, dt_seconds)
