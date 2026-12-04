"""Numerical stochastic integration methods."""

import numpy as np


def ito_integral(integrand, brownian_paths):
    """Approximate scalar Ito integrals using left endpoints.

    Parameters
    ----------
    integrand : array_like
        Integrand values at the observation grid.

        Shape may be (n_steps + 1,) for a deterministic
        integrand or (n_paths, n_steps + 1) for a
        path-dependent integrand.

    brownian_paths : array_like
        Brownian trajectories with shape
        (n_paths, n_steps + 1).

    Returns
    -------
    numpy.ndarray
        Cumulative stochastic integrals with shape
        (n_paths, n_steps + 1).

    Notes
    -----
    Adaptedness is a mathematical assumption and
    cannot be verified from array values alone.
    """

    paths = np.asarray(brownian_paths, dtype=float)
    H = np.asarray(integrand, dtype=float)

    if paths.ndim != 2:
        raise ValueError(
            "Brownian paths must be two-dimensional."
        )

    if paths.shape[0] == 0 or paths.shape[1] < 2:
        raise ValueError(
            "At least one path and one increment are required."
        )

    if not np.all(np.isfinite(paths)):
        raise ValueError("Brownian paths must be finite.")

    if not np.all(np.isfinite(H)):
        raise ValueError("Integrand values must be finite.")

    n_paths, n_times = paths.shape

    if H.ndim == 1:

        if H.shape[0] != n_times:
            raise ValueError("Invalid integrand length.")

        H_left = H[:-1]

    elif H.ndim == 2:

        if H.shape != paths.shape:
            raise ValueError("Invalid integrand shape.")

        H_left = H[:, :-1]

    else:
        raise ValueError(
            "Integrand must be one- or two-dimensional."
        )

    increments = np.diff(paths, axis=1)

    contributions = H_left * increments

    integral_paths = np.zeros_like(paths)

    integral_paths[:, 1:] = np.cumsum(
        contributions,
        axis=1
    )

    return integral_paths


def ito_integral_multidimensional(
    integrand,
    brownian_paths
):
    """Approximate vector-valued Ito integrals.

    Parameters
    ----------
    integrand : array_like
        Deterministic matrix integrand with shape
        (n_times, d, m), or path-dependent
        integrand with shape
        (n_paths, n_times, d, m).

    brownian_paths : array_like
        Brownian trajectories with shape
        (n_paths, n_times, m).

    Returns
    -------
    numpy.ndarray
        Cumulative stochastic integrals with shape
        (n_paths, n_times, d).

    Notes
    -----
    Predictability is assumed and cannot be
    verified from numerical arrays alone.
    """

    W = np.asarray(
        brownian_paths, dtype=float
    )

    H = np.asarray(
        integrand, dtype=float
    )

    if W.ndim != 3:
        raise ValueError(
            "Brownian paths must have three dimensions."
        )

    n_paths, n_times, m = W.shape

    if n_paths == 0 or n_times < 2 or m == 0:
        raise ValueError(
            "Invalid Brownian path dimensions."
        )

    if not np.all(np.isfinite(W)):
        raise ValueError(
            "Brownian paths must be finite."
        )

    if not np.all(np.isfinite(H)):
        raise ValueError(
            "Integrand must be finite."
        )

    increments = np.diff(W, axis=1)

    if H.ndim == 3:

        if H.shape[0] != n_times:
            raise ValueError(
                "Invalid number of observation times."
            )

        if H.shape[2] != m:
            raise ValueError(
                "Incompatible Brownian dimension."
            )

        d = H.shape[1]

        if d == 0:
            raise ValueError(
                "Output dimension must be positive."
            )

        contributions = np.einsum(
            "tdm,ptm->ptd",
            H[:-1],
            increments
        )

    elif H.ndim == 4:

        if H.shape[:2] != (n_paths, n_times):
            raise ValueError(
                "Incompatible path or time dimensions."
            )

        if H.shape[3] != m:
            raise ValueError(
                "Incompatible Brownian dimension."
            )

        d = H.shape[2]

        if d == 0:
            raise ValueError(
                "Output dimension must be positive."
            )

        contributions = np.einsum(
            "ptdm,ptm->ptd",
            H[:, :-1],
            increments
        )

    else:
        raise ValueError(
            "Integrand must have three or four dimensions."
        )

    integral_paths = np.zeros(
        (n_paths, n_times, d)
    )

    integral_paths[:, 1:, :] = np.cumsum(
        contributions,
        axis=1
    )

    return integral_paths
