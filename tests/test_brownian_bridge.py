"""Tests for Brownian bridge simulations."""

import numpy as np
import pytest

from src.processes import simulate_brownian_bridge


def test_bridge_shape():

    times, paths = simulate_brownian_bridge(
        n_steps=100,
        n_paths=20
    )

    assert times.shape == (101,)
    assert paths.shape == (20, 101)


def test_standard_bridge_endpoints():

    _, paths = simulate_brownian_bridge(
        n_paths=100
    )

    assert np.allclose(paths[:, 0], 0)
    assert np.allclose(paths[:, -1], 0)


def test_generalized_bridge_endpoints():

    _, paths = simulate_brownian_bridge(
        a=-1,
        b=2
    )

    assert np.allclose(paths[:, 0], -1)
    assert np.allclose(paths[:, -1], 2)


def test_bridge_reproducibility():

    _, paths1 = simulate_brownian_bridge(seed=42)
    _, paths2 = simulate_brownian_bridge(seed=42)

    assert np.array_equal(paths1, paths2)


def test_bridge_invalid_time():

    with pytest.raises(ValueError):
        simulate_brownian_bridge(T=-1)


def test_bridge_invalid_endpoint():

    with pytest.raises(ValueError):
        simulate_brownian_bridge(a=np.inf)


def test_bridge_midpoint_variance():

    _, paths = simulate_brownian_bridge(
        T=1,
        n_steps=20,
        n_paths=20000,
        seed=42
    )

    empirical = paths[:, 10].var(ddof=1)

    theoretical = 0.25

    assert abs(empirical-theoretical) < 0.015
