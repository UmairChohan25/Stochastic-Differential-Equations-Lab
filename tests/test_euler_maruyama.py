
"""Automated tests for the Euler-Maruyama SDE solver."""

import numpy as np
import pytest

from src.solvers import euler_maruyama


def zero_drift(t, x):
    return 0.0


def zero_diffusion(t, x):
    return 0.0


def test_output_shape():

    times, paths = euler_maruyama(
        zero_drift, zero_diffusion,
        x0=1.0, T=1.0, N=100,
        n_paths=20, seed=42
    )

    assert times.shape == (101,)
    assert paths.shape == (20, 101)


def test_initial_condition():

    _, paths = euler_maruyama(
        zero_drift, zero_diffusion,
        x0=2.5, T=1.0, N=50,
        n_paths=10, seed=42
    )

    np.testing.assert_array_equal(
        paths[:, 0], np.full(10, 2.5)
    )


def test_time_grid():

    times, _ = euler_maruyama(
        zero_drift, zero_diffusion,
        x0=1.0, T=2.0, N=100
    )

    np.testing.assert_allclose(
        times, np.linspace(0.0, 2.0, 101)
    )


def test_zero_coefficients():

    _, paths = euler_maruyama(
        zero_drift, zero_diffusion,
        x0=3.0, T=1.0, N=100,
        n_paths=10
    )

    np.testing.assert_array_equal(
        paths, np.full((10, 101), 3.0)
    )


def test_deterministic_constant_drift():

    times, paths = euler_maruyama(
        drift=lambda t, x: 2.0,
        diffusion=zero_diffusion,
        x0=1.0, T=1.0, N=100,
        n_paths=10
    )

    expected = np.tile(
        1.0 + 2.0 * times, (10, 1)
    )

    np.testing.assert_allclose(
        paths, expected,
        atol=1e-12, rtol=0
    )


def test_arithmetic_brownian_exactness():

    N = 100
    M = 50
    T = 1.0

    rng = np.random.default_rng(42)

    dW = np.sqrt(T / N) * rng.standard_normal(
        (M, N)
    )

    times, paths = euler_maruyama(
        drift=lambda t, x: 0.5,
        diffusion=lambda t, x: 0.3,
        x0=1.0, T=T, N=N,
        n_paths=M, dW=dW
    )

    W = np.column_stack([
        np.zeros(M),
        np.cumsum(dW, axis=1)
    ])

    exact = 1.0 + 0.5 * times + 0.3 * W

    np.testing.assert_allclose(
        paths, exact,
        atol=1e-12, rtol=0
    )


def test_seed_reproducibility():

    kwargs = dict(
        drift=lambda t, x: 0.1 * x,
        diffusion=lambda t, x: 0.4 * x,
        x0=1.0, T=1.0, N=100,
        n_paths=20, seed=42
    )

    _, paths1 = euler_maruyama(**kwargs)
    _, paths2 = euler_maruyama(**kwargs)

    np.testing.assert_array_equal(
        paths1, paths2
    )


def test_external_increment_reproducibility():

    dW = np.full((5, 10), 0.1)

    kwargs = dict(
        drift=lambda t, x: 0.2 * x,
        diffusion=lambda t, x: 0.3 * x,
        x0=1.0, T=1.0, N=10,
        n_paths=5, dW=dW
    )

    _, paths1 = euler_maruyama(
        **kwargs, seed=42
    )

    _, paths2 = euler_maruyama(
        **kwargs, seed=99
    )

    np.testing.assert_array_equal(
        paths1, paths2
    )


def test_time_dependent_drift():

    N = 100
    T = 1.0
    dt = T / N

    times, paths = euler_maruyama(
        drift=lambda t, x: t,
        diffusion=zero_diffusion,
        x0=0.0, T=T, N=N
    )

    expected = np.concatenate([
        [0.0],
        np.cumsum(times[:-1] * dt)
    ])

    np.testing.assert_allclose(
        paths[0], expected,
        atol=1e-12, rtol=0
    )


def test_state_dependent_drift():

    N = 100
    dt = 1.0 / N

    _, paths = euler_maruyama(
        drift=lambda t, x: 0.5 * x,
        diffusion=zero_diffusion,
        x0=1.0, T=1.0, N=N
    )

    expected = (1.0 + 0.5 * dt) ** np.arange(N + 1)

    np.testing.assert_allclose(
        paths[0], expected,
        atol=1e-12, rtol=0
    )


def test_one_step_multiplicative_noise():

    dW = np.array([[0.2]])

    _, paths = euler_maruyama(
        drift=lambda t, x: 0.1 * x,
        diffusion=lambda t, x: 0.4 * x,
        x0=2.0, T=0.5, N=1,
        dW=dW
    )

    expected = (
        2.0
        + 0.1 * 2.0 * 0.5
        + 0.4 * 2.0 * 0.2
    )

    assert paths[0, -1] == pytest.approx(
        expected
    )


@pytest.mark.parametrize(
    "T", [0.0, -1.0, np.nan, np.inf]
)
def test_invalid_terminal_time(T):

    with pytest.raises(ValueError):

        euler_maruyama(
            zero_drift, zero_diffusion,
            x0=1.0, T=T, N=10
        )


@pytest.mark.parametrize(
    "N", [0, -1, 2.5, True]
)
def test_invalid_step_count(N):

    with pytest.raises(ValueError):

        euler_maruyama(
            zero_drift, zero_diffusion,
            x0=1.0, T=1.0, N=N
        )


@pytest.mark.parametrize(
    "n_paths", [0, -1, 2.5, True]
)
def test_invalid_path_count(n_paths):

    with pytest.raises(ValueError):

        euler_maruyama(
            zero_drift, zero_diffusion,
            x0=1.0, T=1.0, N=10,
            n_paths=n_paths
        )


@pytest.mark.parametrize(
    "x0", [np.nan, np.inf, -np.inf, [1.0, 2.0]]
)
def test_invalid_initial_condition(x0):

    with pytest.raises(ValueError):

        euler_maruyama(
            zero_drift, zero_diffusion,
            x0=x0, T=1.0, N=10
        )


@pytest.mark.parametrize(
    "shape", [(5, 9), (4, 10), (10,), (5, 10, 1)]
)
def test_invalid_increment_shape(shape):

    with pytest.raises(ValueError):

        euler_maruyama(
            zero_drift, zero_diffusion,
            x0=1.0, T=1.0, N=10,
            n_paths=5,
            dW=np.zeros(shape)
        )


@pytest.mark.parametrize(
    "value", [np.nan, np.inf, -np.inf]
)
def test_nonfinite_brownian_increments(value):

    dW = np.zeros((5, 10))
    dW[0, 0] = value

    with pytest.raises(ValueError):

        euler_maruyama(
            zero_drift, zero_diffusion,
            x0=1.0, T=1.0, N=10,
            n_paths=5, dW=dW
        )
