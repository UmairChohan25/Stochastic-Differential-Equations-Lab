import numpy as np
import pytest

from src.processes import simulate_brownian_motion


def test_output_shape():

    times, paths = simulate_brownian_motion(
        T=2,
        n_steps=100,
        n_paths=10,
        seed=42
    )

    assert times.shape == (101,)
    assert paths.shape == (10, 101)


def test_initial_condition():

    _, paths = simulate_brownian_motion(
        n_paths=100,
        seed=42
    )

    assert np.all(paths[:, 0] == 0)


def test_time_grid():

    times, _ = simulate_brownian_motion(
        T=2,
        n_steps=100
    )

    assert np.isclose(times[0], 0)
    assert np.isclose(times[-1], 2)

    assert np.allclose(
        np.diff(times), 0.02
    )


def test_reproducibility():

    _, first = simulate_brownian_motion(
        seed=42
    )

    _, second = simulate_brownian_motion(
        seed=42
    )

    assert np.array_equal(first, second)


def test_invalid_terminal_time():

    with pytest.raises(ValueError):
        simulate_brownian_motion(T=-1)


def test_invalid_steps():

    with pytest.raises(ValueError):
        simulate_brownian_motion(n_steps=0)


def test_invalid_path_count():

    with pytest.raises(ValueError):
        simulate_brownian_motion(n_paths=0)
