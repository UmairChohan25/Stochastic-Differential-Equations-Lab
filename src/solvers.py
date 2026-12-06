import numpy as np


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
    """Simulate a scalar Ito SDE using Euler-Maruyama."""

    if N <= 0 or T <= 0 or n_paths <= 0:
        raise ValueError("N, T and n_paths must be positive.")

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

    paths = np.zeros(
        (n_paths, N + 1),
        dtype=float
    )

    paths[:, 0] = x0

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
    n_steps,
    n_paths=1,
    seed=None,
    dW=None
):
    """
    Simulate a scalar Ito SDE using the Milstein method.

    Parameters
    ----------
    drift : callable
        Drift coefficient a(x, t).
    diffusion : callable
        Diffusion coefficient b(x, t).
    diffusion_derivative : callable
        Spatial derivative of diffusion db(x, t)/dx.
    x0 : float
        Initial condition.
    T : float
        Terminal simulation time.
    n_steps : int
        Number of time steps.
    n_paths : int
        Number of simulated paths.
    seed : int or None
        Random seed.
    dW : ndarray or None
        Optional pre-generated Brownian increments
        with shape (n_paths, n_steps).

    Returns
    -------
    times : ndarray
        Time discretization grid.
    paths : ndarray
        Simulated solution paths.
    """
    import numpy as np

    if T <= 0:
        raise ValueError("T must be positive.")

    if n_steps <= 0 or n_paths <= 0:
        raise ValueError(
            "n_steps and n_paths must be positive."
        )

    dt = T / n_steps
    times = np.linspace(0.0, T, n_steps + 1)

    if dW is None:
        rng = np.random.default_rng(seed)

        dW = rng.normal(
            loc=0.0,
            scale=np.sqrt(dt),
            size=(n_paths, n_steps)
        )
    else:
        dW = np.asarray(dW, dtype=float)

        if dW.shape != (n_paths, n_steps):
            raise ValueError(
                "Invalid Brownian increment shape."
            )

    paths = np.empty(
        (n_paths, n_steps + 1),
        dtype=float
    )

    paths[:, 0] = x0

    for n in range(n_steps):

        x = paths[:, n]
        t = times[n]
        dw = dW[:, n]

        a = drift(x, t)
        b = diffusion(x, t)
        db = diffusion_derivative(x, t)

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
