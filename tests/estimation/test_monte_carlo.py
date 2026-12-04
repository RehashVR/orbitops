"""Deterministic Monte Carlo consistency of the batch estimator."""

from __future__ import annotations

import numpy as np

from orbitops.estimation import BatchLeastSquaresEstimator
from tests.estimation.synthetic import (
    REFERENCE_EPOCH,
    circular_state,
    initial_guess,
    make_observations,
)


def solve(position, velocity, observations):
    return BatchLeastSquaresEstimator(
        observations,
        reference_epoch=REFERENCE_EPOCH,
        initial_state=initial_guess(position, velocity),
    ).estimate()


def error_vector(result, position, velocity):
    state = result.estimated_state
    return np.array(
        [
            state.x - position[0],
            state.y - position[1],
            state.z - position[2],
            state.vx - velocity[0],
            state.vy - velocity[1],
            state.vz - velocity[2],
        ]
    )


def test_seeded_monte_carlo_is_deterministic_and_statistically_consistent():
    position, velocity = circular_state()
    seeds = (11, 22, 33, 44)
    errors = []
    estimates = []

    for seed in seeds:
        rng = np.random.default_rng(seed)
        observations = make_observations(position, velocity, noise_rng=rng)
        result = solve(position, velocity, observations)
        assert result.converged
        assert result.covariance is not None
        error = error_vector(result, position, velocity)
        covariance = np.asarray(result.covariance)
        mahalanobis_squared = float(error @ np.linalg.solve(covariance, error))
        assert mahalanobis_squared < 40.0
        errors.append(error)
        estimates.append(result.estimated_state.to_state_vector())

    errors_array = np.asarray(errors)
    # Averaging four realisations must beat the individual noise level and the
    # sample mean must be compatible with the reported covariance.
    mean_error = errors_array.mean(axis=0)
    covariance = np.asarray(result.covariance)
    mean_mahalanobis_squared = float(mean_error @ np.linalg.solve(covariance, mean_error))
    assert mean_mahalanobis_squared < 10.0

    # Different seeds are genuinely different realisations, not a frozen answer.
    assert len(set(estimates)) == len(seeds)


def test_same_seed_reproduces_the_same_estimate():
    position, velocity = circular_state()
    observations = make_observations(position, velocity, noise_rng=np.random.default_rng(1234))
    first = solve(position, velocity, observations)
    second = solve(position, velocity, observations)
    assert first.estimated_state.to_state_vector() == second.estimated_state.to_state_vector()
    assert first.covariance == second.covariance
    assert first.chi_square == second.chi_square
