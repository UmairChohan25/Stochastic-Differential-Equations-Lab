"""Tests for numerical stochastic integrators."""

import numpy as np
import pytest

from src.processes import simulate_brownian_motion

from src.integrators import (
    ito_integral,
    ito_integral_multidimensional
)


@pytest.fixture
def brownian_data():

    return simulate_brownian_motion(
        T=1.0,
        n_steps=100,
        n_paths=50,
        seed=42
    )


def test_scalar_output_shape(brownian_data):

    t, W = brownian_data

    I = ito_integral(np.ones_like(t), W)

    assert I.shape == W.shape


def test_scalar_initial_condition(brownian_data):

    t, W = brownian_data

    I = ito_integral(np.ones_like(t), W)

    np.testing.assert_allclose(
        I[:, 0], 0
    )


def test_constant_integrand(brownian_data):

    t, W = brownian_data

    I = ito_integral(np.ones_like(t), W)

    np.testing.assert_allclose(
        I, W,
        atol=1e-12,
        rtol=0
    )


def test_zero_integrand(brownian_data):

    t, W = brownian_data

    I = ito_integral(np.zeros_like(t), W)

    np.testing.assert_allclose(I, 0)


def test_integral_linearity(brownian_data):

    t, W = brownian_data

    H = t
    G = t**2

    lhs = ito_integral(2*H-3*G, W)

    rhs = (
        2*ito_integral(H, W)
        -3*ito_integral(G, W)
    )

    np.testing.assert_allclose(
        lhs, rhs,
        atol=1e-12,
        rtol=0
    )


def test_brownian_integrand_identity(brownian_data):

    t, W = brownian_data

    I = ito_integral(W, W)

    Q = np.sum(
        np.diff(W, axis=1)**2,
        axis=1
    )

    expected = 0.5*(W[:, -1]**2-Q)

    np.testing.assert_allclose(
        I[:, -1],
        expected,
        atol=1e-12,
        rtol=0
    )


def test_deterministic_pathwise_equivalence(
    brownian_data
):

    t, W = brownian_data

    H = t**2

    H_pathwise = np.broadcast_to(
        H, W.shape
    )

    np.testing.assert_allclose(
        ito_integral(H, W),
        ito_integral(H_pathwise, W)
    )


@pytest.mark.parametrize(
    "bad_integrand",
    [
        np.ones(10),
        np.ones((3, 5)),
        np.ones((2, 3, 4))
    ]
)
def test_invalid_integrand_shape(
    brownian_data,
    bad_integrand
):

    _, W = brownian_data

    with pytest.raises(ValueError):

        ito_integral(bad_integrand, W)


def test_invalid_brownian_shape():

    with pytest.raises(ValueError):

        ito_integral(
            np.ones(10),
            np.ones(10)
        )


def test_nonfinite_integrand(brownian_data):

    t, W = brownian_data

    H = np.ones_like(t)

    H[0] = np.nan

    with pytest.raises(ValueError):

        ito_integral(H, W)


def test_nonfinite_brownian_paths(brownian_data):

    t, W = brownian_data

    W = W.copy()

    W[0, 0] = np.inf

    with pytest.raises(ValueError):

        ito_integral(np.ones_like(t), W)


def test_multidimensional_output_shape():

    rng = np.random.default_rng(42)

    W = rng.normal(
        size=(20, 101, 3)
    ).cumsum(axis=1)

    W -= W[:, :1, :].copy()

    H = np.ones((101, 2, 3))

    I = ito_integral_multidimensional(H, W)

    assert I.shape == (20, 101, 2)


def test_constant_matrix_identity():

    rng = np.random.default_rng(42)

    W = rng.normal(
        size=(20, 101, 3)
    ).cumsum(axis=1)

    W -= W[:, :1, :].copy()

    A = np.array([
        [1.0, 0.5, -0.25],
        [0.2, -0.4, 1.0]
    ])

    H = np.broadcast_to(
        A,
        (101, 2, 3)
    )

    I = ito_integral_multidimensional(H, W)

    np.testing.assert_allclose(
        I,
        W @ A.T,
        atol=1e-10,
        rtol=0
    )


def test_multidimensional_scalar_equivalence(
    brownian_data
):

    t, W = brownian_data

    H = t**2

    scalar = ito_integral(H, W)

    vector = ito_integral_multidimensional(
        H[:, None, None],
        W[:, :, None]
    )

    np.testing.assert_allclose(
        scalar,
        vector[:, :, 0],
        atol=1e-12,
        rtol=0
    )


def test_matrix_pathwise_equivalence():

    W = np.zeros((5, 11, 2))

    W[:, 1:, :] = np.arange(
        1, 11
    )[None, :, None]

    H = np.ones((11, 2, 2))

    H_pathwise = np.broadcast_to(
        H,
        (5, 11, 2, 2)
    )

    np.testing.assert_allclose(

        ito_integral_multidimensional(H, W),

        ito_integral_multidimensional(
            H_pathwise, W
        )
    )


@pytest.mark.parametrize(
    "bad_integrand",
    [
        np.ones((10, 2, 3)),
        np.ones((101, 2, 4)),
        np.ones((101, 0, 3)),
        np.ones((101, 3))
    ]
)
def test_invalid_matrix_integrand(bad_integrand):

    W = np.zeros((20, 101, 3))

    with pytest.raises(ValueError):

        ito_integral_multidimensional(
            bad_integrand, W
        )


def test_nonfinite_matrix_integrand():

    W = np.zeros((20, 101, 3))

    H = np.ones((101, 2, 3))

    H[0, 0, 0] = np.nan

    with pytest.raises(ValueError):

        ito_integral_multidimensional(H, W)


def test_invalid_multidimensional_paths():

    with pytest.raises(ValueError):

        ito_integral_multidimensional(
            np.ones((101, 2, 3)),
            np.zeros((20, 101))
        )
