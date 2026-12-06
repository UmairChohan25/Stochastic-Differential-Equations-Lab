
"""Numerical solvers for scalar Itô stochastic differential equations."""

import numpy as np


def _prepare_simulation(T, N, n_paths, seed, dW):
    """Validate simulation parameters and prepare Brownian increments."""

    if not isinstance(N, (int, np.integer)) or isinstance(N, bool):
        raise ValueError("N must be an integer.")

    if not isinstance(n_paths, (int, np.integer)) or isinstance(n_paths, bool):
        raise ValueError("n_paths must be an integer.")

    if not np.isfinite(T) or T <= 0:
        raise ValueError("T must be finite and positive.")

    if N <= 0 or n_paths <= 0:
        raise ValueError("N and n_paths must be positive.")

    dt = T / N

    times = np.linspace(0.0, T, N + 1)

    if dW is None:

        rng = np.random.default_rng(seed)

        dW = np.sqrt(dt) * rng.standard_normal(
            size=(n_paths, N)
        )

    else:

        dW = np.asarray(dW, dtype=float)

        if dW.shape != (n_paths, N):
            raise ValueError(
                f"Expected dW shape {(n_paths, N)}, "
                f"but received {dW.shape}."
            )

        if not np.all(np.isfinite(dW)):
            raise ValueError(
                "Brownian increments must be finite."
            )

    return dt, times, dW


def _initialize_paths(x0, n_paths, N):
    """Initialize numerical solution trajectories."""

    if np.ndim(x0) != 0 or not np.isfinite(x0):
        raise ValueError("x0 must be a finite scalar.")

    paths = np.empty(
        (n_paths, N + 1),
        dtype=float
    )

    paths[:, 0] = x0

    return paths


def euler_maruyama(
    drift,
    diffusion,
    x0,
    T,
    N,
    n_paths=1,
    seed=None,
    dW=None
):
    """
    Simulate a scalar Itô SDE using Euler-Maruyama.

    SDE:
        dX_t = a(t, X_t) dt + b(t, X_t) dW_t

    Parameters
    ----------
    drift : callable
        Drift coefficient a(t, x).
    diffusion : callable
        Diffusion coefficient b(t, x).
    x0 : float
        Initial condition.
    T : float
        Terminal simulation time.
    N : int
        Number of time steps.
    n_paths : int
        Number of simulated trajectories.
    seed : int or None
        Random seed.
    dW : ndarray or None
        Optional Brownian increments of shape (n_paths, N).

    Returns
    -------
    times : ndarray
        Time grid of shape (N + 1,).
    paths : ndarray
        Numerical trajectories of shape (n_paths, N + 1).

    Notes
    -----
    Under suitable regularity assumptions, the standard
    strong convergence order is 0.5 and weak order is 1.0.
    """

    dt, times, dW = _prepare_simulation(
        T, N, n_paths, seed, dW
    )

    paths = _initialize_paths(x0, n_paths, N)

    for n in range(N):

        t = times[n]
        x = paths[:, n]

        paths[:, n + 1] = (
            x
            + drift(t, x) * dt
            + diffusion(t, x) * dW[:, n]
        )

    return times, paths


def milstein(
    drift,
    diffusion,
    diffusion_derivative,
    x0,
    T,
    N,
    n_paths=1,
    seed=None,
    dW=None
):
    """
    Simulate a scalar Itô SDE using the Milstein scheme.

    SDE:
        dX_t = a(t, X_t) dt + b(t, X_t) dW_t

    Parameters
    ----------
    drift : callable
        Drift coefficient a(t, x).
    diffusion : callable
        Diffusion coefficient b(t, x).
    diffusion_derivative : callable
        Spatial derivative of b(t, x).
    x0 : float
        Initial condition.
    T : float
        Terminal simulation time.
    N : int
        Number of time steps.
    n_paths : int
        Number of simulated trajectories.
    seed : int or None
        Random seed.
    dW : ndarray or None
        Optional Brownian increments of shape (n_paths, N).

    Returns
    -------
    times : ndarray
        Time grid of shape (N + 1,).
    paths : ndarray
        Numerical trajectories of shape (n_paths, N + 1).

    Notes
    -----
    Under suitable regularity assumptions, the standard
    strong and weak convergence orders are both 1.0.

    For additive noise, the Milstein correction vanishes
    and the scheme reduces to Euler-Maruyama.
    """

    dt, times, dW = _prepare_simulation(
        T, N, n_paths, seed, dW
    )

    paths = _initialize_paths(x0, n_paths, N)

    for n in range(N):

        t = times[n]
        x = paths[:, n]
        dw = dW[:, n]

        a = drift(t, x)
        b = diffusion(t, x)
        db = diffusion_derivative(t, x)

        correction = (
            0.5 * b * db * (dw**2 - dt)
        )

        paths[:, n + 1] = (
            x
            + a * dt
            + b * dw
            + correction
        )

    return times, paths

