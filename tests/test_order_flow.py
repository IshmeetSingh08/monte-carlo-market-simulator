import numpy as np
import pytest
from montecarlo.market.order_flow import (
    simulate_order_arrivals,
    simulate_order_directions,
    calculate_order_flow_imbalance
)

def test_output_length():
    result = simulate_order_arrivals(
        arrival_rate=5.0,
        n_steps=100,
        dt=1.0,
        rng=np.random.default_rng()
    )
    assert len(result) == 100


def test_output_contains_non_negative_integers():
    result = simulate_order_arrivals(
        arrival_rate=5.0,
        n_steps=100,
        dt=1.0,
        rng=np.random.default_rng()
    )
    assert np.issubdtype(result.dtype, np.integer)
    assert np.all(result >= 0)


def test_zero_arrival_rate():
    result = simulate_order_arrivals(
        arrival_rate=0.0,
        n_steps=100,
        dt=1.0,
        rng=np.random.default_rng()
    )
    assert np.all(result == 0)


def test_reproducibility_with_same_seed():
    result_1 = simulate_order_arrivals(
        5.0, 100, 1.0, np.random.default_rng(1234)
    )
    result_2 = simulate_order_arrivals(
        5.0, 100, 1.0, np.random.default_rng(1234)
    )
    np.testing.assert_array_equal(result_1, result_2)


def test_without_rng():
    result = simulate_order_arrivals(
        arrival_rate=5.0,
        n_steps=100,
        dt=1.0
    )
    assert len(result) == 100
    assert np.issubdtype(result.dtype, np.integer)


def test_fractional_arrival_rate():
    result = simulate_order_arrivals(
        arrival_rate=2.5,
        n_steps=100,
        dt=1.0,
        rng=np.random.default_rng(42)
    )
    assert len(result) == 100
    assert np.all(result >= 0)


def test_string_arrival_rate_raises_type_error():
    with pytest.raises(TypeError):
        simulate_order_arrivals("5", 100, 1.0)


def test_boolean_arrival_rate_raises_type_error():
    with pytest.raises(TypeError):
        simulate_order_arrivals(True, 100, 1.0)


def test_float_n_steps_raises_type_error():
    with pytest.raises(TypeError):
        simulate_order_arrivals(5.0, 100.5, 1.0)


def test_boolean_n_steps_raises_type_error():
    with pytest.raises(TypeError):
        simulate_order_arrivals(5.0, True, 1.0)


def test_string_dt_raises_type_error():
    with pytest.raises(TypeError):
        simulate_order_arrivals(5.0, 100, "1.0")


def test_boolean_dt_raises_type_error():
    with pytest.raises(TypeError):
        simulate_order_arrivals(5.0, 100, True)


def test_invalid_rng_raises_type_error():
    with pytest.raises(TypeError):
        simulate_order_arrivals(5.0, 100, 1.0, rng="invalid")


def test_negative_arrival_rate_raises_value_error():
    with pytest.raises(ValueError):
        simulate_order_arrivals(-1.0, 100, 1.0)


def test_infinite_arrival_rate_raises_value_error():
    with pytest.raises(ValueError):
        simulate_order_arrivals(float("inf"), 100, 1.0)


def test_nan_arrival_rate_raises_value_error():
    with pytest.raises(ValueError):
        simulate_order_arrivals(float("nan"), 100, 1.0)


def test_zero_n_steps_raises_value_error():
    with pytest.raises(ValueError):
        simulate_order_arrivals(5.0, 0, 1.0)


def test_negative_n_steps_raises_value_error():
    with pytest.raises(ValueError):
        simulate_order_arrivals(5.0, -10, 1.0)


def test_zero_dt_raises_value_error():
    with pytest.raises(ValueError):
        simulate_order_arrivals(5.0, 100, 0.0)


def test_negative_dt_raises_value_error():
    with pytest.raises(ValueError):
        simulate_order_arrivals(5.0, 100, -1.0)


def test_infinite_dt_raises_value_error():
    with pytest.raises(ValueError):
        simulate_order_arrivals(5.0, 100, float("inf"))


def test_nan_dt_raises_value_error():
    with pytest.raises(ValueError):
        simulate_order_arrivals(5.0, 100, float("nan"))


def test_overflowing_poisson_parameter_raises_value_error():
    with pytest.raises(ValueError):
        simulate_order_arrivals(
            1e308, 100, 1e308,
            rng=np.random.default_rng(42)
        )


def test_order_directions_output_length():
    rng = np.random.default_rng()

    result = simulate_order_directions(100, 0.5, rng)

    assert len(result) == 100


def test_order_directions_output_type():
    rng = np.random.default_rng()

    result = simulate_order_directions(100, 0.5, rng)

    assert isinstance(result, np.ndarray)
    assert np.issubdtype(result.dtype, np.integer)


def test_order_directions_only_contains_zero_and_one():
    rng = np.random.default_rng()

    result = simulate_order_directions(1000, 0.5, rng)

    assert np.all(np.isin(result, [0, 1]))


def test_order_directions_probability_zero():
    rng = np.random.default_rng()

    result = simulate_order_directions(100, 0.0, rng)

    assert np.all(result == 0)


def test_order_directions_probability_one():
    rng = np.random.default_rng()

    result = simulate_order_directions(100, 1.0, rng)

    assert np.all(result == 1)


def test_order_directions_buy_probability():
    rng = np.random.default_rng()

    result = simulate_order_directions(100000, 0.7, rng)

    observed_probability = np.mean(result)

    assert observed_probability == pytest.approx(0.7, abs=0.01)


def test_order_directions_sell_probability():
    rng = np.random.default_rng()

    result = simulate_order_directions(100000, 0.3, rng)

    observed_sell_probability = np.mean(result == 0)

    assert observed_sell_probability == pytest.approx(0.7, abs=0.01)


def test_order_directions_same_seed_same_result():
    rng1 = np.random.default_rng(1234)
    rng2 = np.random.default_rng(1234)

    result1 = simulate_order_directions(100, 0.5, rng1)
    result2 = simulate_order_directions(100, 0.5, rng2)

    assert np.array_equal(result1, result2)


def test_order_flow_imbalance_balanced():
    directions = np.array([1, 0, 1, 0])

    result = calculate_order_flow_imbalance(directions)

    assert result == 0.0


def test_order_flow_imbalance_buy_pressure():
    directions = np.array([1, 1, 1, 0])

    result = calculate_order_flow_imbalance(directions)

    assert result == 0.5


def test_order_flow_imbalance_sell_pressure():
    directions = np.array([0, 0, 0, 1])

    result = calculate_order_flow_imbalance(directions)

    assert result == -0.5


def test_order_flow_imbalance_all_buy():
    directions = np.array([1, 1, 1, 1])

    result = calculate_order_flow_imbalance(directions)

    assert result == 1.0


def test_order_flow_imbalance_all_sell():
    directions = np.array([0, 0, 0, 0])

    result = calculate_order_flow_imbalance(directions)

    assert result == -1.0


def test_order_flow_imbalance_empty_array():
    directions = np.array([], dtype=int)

    result = calculate_order_flow_imbalance(directions)

    assert result == 0.0


def test_order_flow_imbalance_returns_float():
    directions = np.array([1, 1, 0, 0])

    result = calculate_order_flow_imbalance(directions)

    assert isinstance(result, float)


def test_order_flow_imbalance_rejects_non_array():
    with pytest.raises(TypeError):
        calculate_order_flow_imbalance([1, 0, 1])


def test_order_flow_imbalance_rejects_multidimensional_array():
    directions = np.array([[1, 0], [1, 0]])

    with pytest.raises(ValueError):
        calculate_order_flow_imbalance(directions)


def test_order_flow_imbalance_rejects_non_integer_array():
    directions = np.array([1.0, 0.0, 1.0])

    with pytest.raises(TypeError):
        calculate_order_flow_imbalance(directions)


def test_order_flow_imbalance_rejects_invalid_directions():
    directions = np.array([1, 0, 2])

    with pytest.raises(ValueError):
        calculate_order_flow_imbalance(directions)


def test_order_flow_imbalance_rejects_negative_directions():
    directions = np.array([1, 0, -1])

    with pytest.raises(ValueError):
        calculate_order_flow_imbalance(directions)