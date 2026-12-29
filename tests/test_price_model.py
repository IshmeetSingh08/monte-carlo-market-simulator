import numpy as np
import pytest
from montecarlo.market.price_model import simulate_price_path


def test_output_size():
    rng = np.random.default_rng()
    output = simulate_price_path(100, 0.05, 0.2, 100, rng=rng)

    assert output.size == 101


def test_initial_price_preserved():
    output = simulate_price_path(
        100, 0.05, 0.2, 100,
        rng=np.random.default_rng()
    )

    assert output[0] == 100


def test_all_prices_positive():
    output = simulate_price_path(
        100, 0.05, 0.2, 1000,
        rng=np.random.default_rng()
    )
    assert np.all(output > 0)


def test_same_seed_produces_same_path():
    output1 = simulate_price_path(
        100, 0.05, 0.2, 100,
        rng=np.random.default_rng(1234)
    )
    output2 = simulate_price_path(
        100, 0.05, 0.2, 100,
        rng=np.random.default_rng(1234)
    )
    assert np.array_equal(output1, output2)


def test_zero_volatility_produces_deterministic_path():
    initial_price = 100
    mean = 0.05
    dt = 1.0
    n_steps = 10

    output = simulate_price_path(
        initial_price, mean, 0, n_steps, dt,
        rng=np.random.default_rng(42)
    )

    expected = initial_price * np.exp(
        mean * dt * np.arange(n_steps + 1)
    )

    assert np.allclose(output, expected)


def test_negative_drift_is_allowed():
    output = simulate_price_path(
        100, -0.05, 0.2, 100,
        rng=np.random.default_rng(42)
    )

    assert output.size == 101


def test_none_rng_is_supported():
    output = simulate_price_path(100, 0.05, 0.2, 100)

    assert output.size == 101


def test_invalid_initial_price_type():
    with pytest.raises(TypeError):
        simulate_price_path("100", 0.05, 0.2, 100)


def test_invalid_mean_type():
    with pytest.raises(TypeError):
        simulate_price_path(100, "0.05", 0.2, 100)


def test_invalid_standard_deviation_type():
    with pytest.raises(TypeError):
        simulate_price_path(100, 0.05, "0.2", 100)


def test_invalid_n_steps_type():
    with pytest.raises(TypeError):
        simulate_price_path(100, 0.05, 0.2, 10.5)


def test_boolean_n_steps_rejected():
    with pytest.raises(TypeError):
        simulate_price_path(100, 0.05, 0.2, True)


def test_invalid_dt_type():
    with pytest.raises(TypeError):
        simulate_price_path(100, 0.05, 0.2, 100, dt="1.0")


def test_invalid_rng_type():
    with pytest.raises(TypeError):
        simulate_price_path(100, 0.05, 0.2, 100, rng=42)


def test_zero_initial_price_rejected():
    with pytest.raises(ValueError):
        simulate_price_path(0, 0.05, 0.2, 100)


def test_negative_initial_price_rejected():
    with pytest.raises(ValueError):
        simulate_price_path(-100, 0.05, 0.2, 100)


def test_nan_initial_price_rejected():
    with pytest.raises(ValueError):
        simulate_price_path(np.nan, 0.05, 0.2, 100)


def test_infinite_initial_price_rejected():
    with pytest.raises(ValueError):
        simulate_price_path(np.inf, 0.05, 0.2, 100)


def test_nan_mean_rejected():
    with pytest.raises(ValueError):
        simulate_price_path(100, np.nan, 0.2, 100)


def test_infinite_mean_rejected():
    with pytest.raises(ValueError):
        simulate_price_path(100, np.inf, 0.2, 100)


def test_negative_standard_deviation_rejected():
    with pytest.raises(ValueError):
        simulate_price_path(100, 0.05, -0.1, 100)


def test_nan_standard_deviation_rejected():
    with pytest.raises(ValueError):
        simulate_price_path(100, 0.05, np.nan, 100)


def test_infinite_standard_deviation_rejected():
    with pytest.raises(ValueError):
        simulate_price_path(100, 0.05, np.inf, 100)


def test_zero_n_steps_rejected():
    with pytest.raises(ValueError):
        simulate_price_path(100, 0.05, 0.2, 0)


def test_negative_n_steps_rejected():
    with pytest.raises(ValueError):
        simulate_price_path(100, 0.05, 0.2, -10)


def test_zero_dt_rejected():
    with pytest.raises(ValueError):
        simulate_price_path(100, 0.05, 0.2, 100, dt=0)


def test_negative_dt_rejected():
    with pytest.raises(ValueError):
        simulate_price_path(100, 0.05, 0.2, 100, dt=-1)


def test_nan_dt_rejected():
    with pytest.raises(ValueError):
        simulate_price_path(100, 0.05, 0.2, 100, dt=np.nan)


def test_infinite_dt_rejected():
    with pytest.raises(ValueError):
        simulate_price_path(100, 0.05, 0.2, 100, dt=np.inf)
