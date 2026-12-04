"""Simulation utilities for stochastic processes."""

import numpy as np


def simulate_brownian_motion(
    T=1.0,
    n_steps=1000,
    n_paths=100,
    seed=42
):
    """Simulate independent standard Brownian motion paths."""

    if not np.isfinite(T) or T <= 0:
        raise ValueError("T must be finite and positive.")

    if not isinstance(n_steps, (int, np.integer)):
        raise TypeError("n_steps must be an integer.")

    if n_steps < 1:
        raise ValueError("n_steps must be positive.")

    if not isinstance(n_paths, (int, np.integer)):
        raise TypeError("n_paths must be an integer.")

    if n_paths < 1:
        raise ValueError("n_paths must be positive.")

    rng = np.random.default_rng(seed)

    dt = T / n_steps

    times = np.linspace(0, T, n_steps + 1)

    increments = rng.normal(
        loc=0.0,
        scale=np.sqrt(dt),
        size=(n_paths, n_steps)
    )

    paths = np.zeros((n_paths, n_steps + 1))

    paths[:, 1:] = np.cumsum(increments, axis=1)

    return times, paths


def simulate_brownian_bridge(
    T=1.0,
    n_steps=1000,
    n_paths=100,
    a=0.0,
    b=0.0,
    seed=42
):
    """Simulate Brownian bridges with fixed endpoints."""

    if not np.isfinite(a) or not np.isfinite(b):
        raise ValueError("Endpoints must be finite.")

    times, W = simulate_brownian_motion(
        T=T,
        n_steps=n_steps,
        n_paths=n_paths,
        seed=seed
    )

    bridge = W - (times / T) * W[:, -1, None]

    bridge += a + (b-a)*times/T

    return times, bridge


def simulate_multidimensional_brownian(
    covariance,
    T=1.0,
    n_steps=1000,
    n_paths=100,
    seed=42
):
    """Simulate correlated Brownian motion.

    The covariance matrix must be symmetric
    and positive definite.
    """

    covariance = np.asarray(
        covariance, dtype=float
    )

    if (
        covariance.ndim != 2
        or covariance.shape[0] != covariance.shape[1]
        or covariance.shape[0] == 0
    ):
        raise ValueError(
            "Covariance must be a nonempty square matrix."
        )

    if not np.all(np.isfinite(covariance)):
        raise ValueError("Covariance must be finite.")

    if not np.allclose(
        covariance, covariance.T,
        rtol=0, atol=1e-12
    ):
        raise ValueError("Covariance must be symmetric.")

    if not np.isfinite(T) or T <= 0:
        raise ValueError("T must be finite and positive.")

    for value in [n_steps, n_paths]:

        if not isinstance(value, (int, np.integer)):
            raise TypeError("Counts must be integers.")

        if value <= 0:
            raise ValueError("Counts must be positive.")

    try:
        L = np.linalg.cholesky(covariance)
    except np.linalg.LinAlgError as error:
        raise ValueError(
            "Covariance must be positive definite."
        ) from error

    d = covariance.shape[0]

    rng = np.random.default_rng(seed)

    dt = T/n_steps

    Z = rng.standard_normal(
        (n_paths, n_steps, d)
    )

    increments = np.sqrt(dt)*(Z @ L.T)

    paths = np.zeros(
        (n_paths, n_steps+1, d)
    )

    paths[:, 1:, :] = np.cumsum(
        increments, axis=1
    )

    times = np.linspace(
        0, T, n_steps+1
    )

    return times, paths
