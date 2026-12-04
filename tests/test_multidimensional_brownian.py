"""Tests for correlated Brownian motion."""

import numpy as np
import pytest

from src.processes import (
    simulate_multidimensional_brownian
)


SIGMA = np.array([
    [1.0, 0.6],
    [0.6, 1.0]
])


def test_multidimensional_shape():

    times, paths = simulate_multidimensional_brownian(
        SIGMA,
        n_steps=100,
        n_paths=20
    )

    assert times.shape == (101,)
    assert paths.shape == (20, 101, 2)


def test_multidimensional_initial_condition():

    _, paths = simulate_multidimensional_brownian(
        SIGMA
    )

    assert np.allclose(paths[:, 0, :], 0)


def test_multidimensional_reproducibility():

    _, paths1 = simulate_multidimensional_brownian(
        SIGMA, seed=42
    )

    _, paths2 = simulate_multidimensional_brownian(
        SIGMA, seed=42
    )

    assert np.array_equal(paths1, paths2)


def test_invalid_covariance_shape():

    with pytest.raises(ValueError):

        simulate_multidimensional_brownian(
            [[1, 0, 0], [0, 1, 0]]
        )


def test_nonsymmetric_covariance():

    with pytest.raises(ValueError):

        simulate_multidimensional_brownian(
            [[1, 0.5], [0.2, 1]]
        )


def test_nonpositive_definite_covariance():

    with pytest.raises(ValueError):

        simulate_multidimensional_brownian(
            [[1, 2], [2, 1]]
        )


def test_singular_covariance():

    with pytest.raises(ValueError):

        simulate_multidimensional_brownian(
            [[1, 1], [1, 1]]
        )


def test_invalid_terminal_time():

    with pytest.raises(ValueError):

        simulate_multidimensional_brownian(
            SIGMA, T=0
        )


def test_covariance_recovery():

    _, paths = simulate_multidimensional_brownian(
        SIGMA,
        T=1.0,
        n_steps=20,
        n_paths=20000,
        seed=42
    )

    empirical_covariance = np.cov(
        paths[:, -1, :],
        rowvar=False
    )

    assert np.allclose(
        empirical_covariance,
        SIGMA,
        atol=0.04,
        rtol=0
    )
