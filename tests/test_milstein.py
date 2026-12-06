
"""Automated tests for the scalar Milstein SDE solver."""

import numpy as np
import pytest

from src.solvers import milstein, euler_maruyama


def zero_drift(t, x):
    return 0.0


def zero_diffusion(t, x):
    return 0.0


def zero_derivative(t, x):
    return 0.0


def test_output_shape():

    times, paths = milstein(
        zero_drift,
        zero_diffusion,
        zero_derivative,
        x0=1.0, T=1.0, N=100,
        n_paths=20, seed=42
    )

    assert times.shape == (101,)
    assert paths.shape == (20, 101)


def test_initial_condition():

    _, paths = milstein(
        zero_drift,
        zero_diffusion,
        zero_derivative,
        x0=2.5, T=1.0, N=50,
        n_paths=10, seed=42
    )

    np.testing.assert_array_equal(
        paths[:, 0], np.full(10, 2.5)
    )


def test_time_grid():

    times, _ = milstein(
        zero_drift,
        zero_diffusion,
        zero_derivative,
        x0=1.0, T=2.0, N=100
    )

    np.testing.assert_allclose(
        times,
        np.linspace(0.0, 2.0, 101)
    )


def test_zero_coefficients():

    _, paths = milstein(
        zero_drift,
        zero_diffusion,
        zero_derivative,
        x0=3.0, T=1.0, N=100,
        n_paths=10
    )

    np.testing.assert_array_equal(
        paths, np.full((10, 101), 3.0)
    )


def test_deterministic_constant_drift():

    times, paths = milstein(
        drift=lambda t, x: 2.0,
        diffusion=zero_diffusion,
        diffusion_derivative=zero_derivative,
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

    times, paths = milstein(
        drift=lambda t, x: 0.5,
        diffusion=lambda t, x: 0.3,
        diffusion_derivative=zero_derivative,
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
        diffusion_derivative=lambda t, x: 0.4,
        x0=1.0, T=1.0, N=100,
        n_paths=20, seed=42
    )

    _, paths1 = milstein(**kwargs)
    _, paths2 = milstein(**kwargs)

    np.testing.assert_array_equal(
        paths1, paths2
    )


def test_external_increment_reproducibility():

    dW = np.full((5, 10), 0.1)

    kwargs = dict(
        drift=lambda t, x: 0.2 * x,
        diffusion=lambda t, x: 0.3 * x,
        diffusion_derivative=lambda t, x: 0.3,
        x0=1.0, T=1.0, N=10,
        n_paths=5, dW=dW
    )

    _, paths1 = milstein(
        **kwargs, seed=42
    )

    _, paths2 = milstein(
        **kwargs, seed=99
    )

    np.testing.assert_array_equal(
        paths1, paths2
    )


def test_time_dependent_drift():

    N = 100
    T = 1.0
    dt = T / N

    times, paths = milstein(
        drift=lambda t, x: t,
        diffusion=zero_diffusion,
        diffusion_derivative=zero_derivative,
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

    _, paths = milstein(
        drift=lambda t, x: 0.5 * x,
        diffusion=zero_diffusion,
        diffusion_derivative=zero_derivative,
        x0=1.0, T=1.0, N=N
    )

    expected = (
        1.0 + 0.5 * dt
    ) ** np.arange(N + 1)

    np.testing.assert_allclose(
        paths[0], expected,
        atol=1e-12, rtol=0
    )


def test_one_step_milstein_correction():

    x0 = 2.0
    dt = 0.5
    dw = 0.2
    mu = 0.1
    sigma = 0.4

    _, paths = milstein(
        drift=lambda t, x: mu * x,
        diffusion=lambda t, x: sigma * x,
        diffusion_derivative=lambda t, x: sigma,
        x0=x0, T=dt, N=1,
        dW=np.array([[dw]])
    )

    expected = (
        x0
        + mu * x0 * dt
        + sigma * x0 * dw
        + 0.5 * sigma**2 * x0
        * (dw**2 - dt)
    )

    assert paths[0, -1] == pytest.approx(
        expected
    )


def test_additive_noise_euler_equivalence():

    N = 100
    M = 50
    T = 1.0

    rng = np.random.default_rng(42)

    dW = np.sqrt(T / N) * rng.standard_normal(
        (M, N)
    )

    kwargs = dict(
        drift=lambda t, x: 2.0 * (1.5 - x),
        diffusion=lambda t, x: 0.4,
        x0=0.5, T=T, N=N,
        n_paths=M, dW=dW
    )

    times_em, paths_em = euler_maruyama(
        **kwargs
    )

    times_mil, paths_mil = milstein(
        **kwargs,
        diffusion_derivative=zero_derivative
    )

    np.testing.assert_array_equal(
        times_em, times_mil
    )

    np.testing.assert_allclose(
        paths_em, paths_mil,
        atol=1e-14, rtol=0
    )


def test_nonlinear_diffusion_derivative():

    x0 = 1.5
    dt = 0.1
    dw = 0.2

    _, paths = milstein(
        drift=zero_drift,
        diffusion=lambda t, x: x**2,
        diffusion_derivative=lambda t, x: 2.0 * x,
        x0=x0, T=dt, N=1,
        dW=np.array([[dw]])
    )

    expected = (
        x0
        + x0**2 * dw
        + x0**3 * (dw**2 - dt)
    )

    assert paths[0, -1] == pytest.approx(
        expected
    )


def test_time_dependent_diffusion():

    N = 20
    T = 1.0

    dW = np.full((1, N), 0.1)

    times, paths = milstein(
        drift=zero_drift,
        diffusion=lambda t, x: 1.0 + t,
        diffusion_derivative=zero_derivative,
        x0=0.0, T=T, N=N,
        dW=dW
    )

    expected = np.concatenate([
        [0.0],
        np.cumsum(
            (1.0 + times[:-1]) * dW[0]
        )
    ])

    np.testing.assert_allclose(
        paths[0], expected,
        atol=1e-12, rtol=0
    )


def test_time_dependent_diffusion_derivative():

    T = 0.4
    N = 2
    dt = T / N

    dW = np.array([[0.1, -0.2]])

    _, paths = milstein(
        drift=lambda t, x: t + 0.1 * x,
        diffusion=lambda t, x: (1.0 + t) * x,
        diffusion_derivative=lambda t, x: 1.0 + t,
        x0=2.0, T=T, N=N,
        dW=dW
    )

    x1 = (
        2.0
        + 0.2 * dt
        + 2.0 * 0.1
        + 1.0 * (0.1**2 - dt)
    )

    x2 = (
        x1
        + (0.2 + 0.1 * x1) * dt
        + 1.2 * x1 * (-0.2)
        + 0.5 * 1.2**2 * x1
        * ((-0.2)**2 - dt)
    )

    np.testing.assert_allclose(
        paths[0], [2.0, x1, x2],
        atol=1e-12, rtol=0
    )


@pytest.mark.parametrize(
    "T", [0.0, -1.0, np.nan, np.inf]
)
def test_invalid_terminal_time(T):

    with pytest.raises(ValueError):

        milstein(
            zero_drift,
            zero_diffusion,
            zero_derivative,
            x0=1.0, T=T, N=10
        )


@pytest.mark.parametrize(
    "N", [0, -1, 2.5, True]
)
def test_invalid_step_count(N):

    with pytest.raises(ValueError):

        milstein(
            zero_drift,
            zero_diffusion,
            zero_derivative,
            x0=1.0, T=1.0, N=N
        )


@pytest.mark.parametrize(
    "n_paths", [0, -1, 2.5, True]
)
def test_invalid_path_count(n_paths):

    with pytest.raises(ValueError):

        milstein(
            zero_drift,
            zero_diffusion,
            zero_derivative,
            x0=1.0, T=1.0, N=10,
            n_paths=n_paths
        )


@pytest.mark.parametrize(
    "x0", [np.nan, np.inf, -np.inf, [1.0, 2.0]]
)
def test_invalid_initial_condition(x0):

    with pytest.raises(ValueError):

        milstein(
            zero_drift,
            zero_diffusion,
            zero_derivative,
            x0=x0, T=1.0, N=10
        )


@pytest.mark.parametrize(
    "shape", [(5, 9), (4, 10), (10,), (5, 10, 1)]
)
def test_invalid_increment_shape(shape):

    with pytest.raises(ValueError):

        milstein(
            zero_drift,
            zero_diffusion,
            zero_derivative,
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

        milstein(
            zero_drift,
            zero_diffusion,
            zero_derivative,
            x0=1.0, T=1.0, N=10,
            n_paths=5, dW=dW
        )
