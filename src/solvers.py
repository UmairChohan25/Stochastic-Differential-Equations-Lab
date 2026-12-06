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
