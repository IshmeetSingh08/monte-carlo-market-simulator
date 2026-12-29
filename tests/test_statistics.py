import numpy as np
import pytest
from src.montecarlo.probability import statistics


# Expected Value Tests

def test_expected_value():
    values = [0, 1]
    probabilities = [0.6, 0.4]
    
    output = statistics.expected_value(values, probabilities)
    assert output == pytest.approx(0.4)


def test_expected_value_multiple_outcomes():
    values = [1, 2, 3]
    probabilities = [0.2, 0.3, 0.5]

    output = statistics.expected_value(values, probabilities)

    assert output == pytest.approx(2.3)


def test_expected_value_negative_outcomes():
    values = [-2, 0, 2]
    probabilities = [0.25, 0.5, 0.25]

    output = statistics.expected_value(values, probabilities)

    assert output == pytest.approx(0)


def test_expected_value_numpy_arrays():
    values = np.array([0, 1])
    probabilities = np.array([0.6, 0.4])

    output = statistics.expected_value(values, probabilities)

    assert output == pytest.approx(0.4)


def test_expected_value_invalid_values_type():
    values = "abc"
    probabilities = [0.5, 0.5]

    with pytest.raises(TypeError):
        statistics.expected_value(values, probabilities)


def test_expected_value_invalid_probability_type():
    values = [0, 1]
    probabilities = "abc"

    with pytest.raises(TypeError):
        statistics.expected_value(values, probabilities)


def test_expected_value_non_numeric_values():
    values = [0, "abc"]
    probabilities = [0.5, 0.5]

    with pytest.raises(TypeError):
        statistics.expected_value(values, probabilities)


def test_expected_value_boolean_values():
    values = [True, False]
    probabilities = [0.5, 0.5]

    with pytest.raises(TypeError):
        statistics.expected_value(values, probabilities)


def test_expected_value_complex_values():
    values = [1 + 2j, 2 + 3j]
    probabilities = [0.5, 0.5]

    with pytest.raises(TypeError):
        statistics.expected_value(values, probabilities)


def test_expected_value_empty_values():
    with pytest.raises(ValueError):
        statistics.expected_value([], [])


def test_expected_value_mismatched_lengths():
    values = [0, 1, 2]
    probabilities = [0.5, 0.5]

    with pytest.raises(ValueError):
        statistics.expected_value(values, probabilities)


def test_expected_value_non_finite_values():
    values = [0, np.inf]
    probabilities = [0.5, 0.5]

    with pytest.raises(ValueError):
        statistics.expected_value(values, probabilities)


def test_expected_value_non_finite_probabilities():
    values = [0, 1]
    probabilities = [0.5, np.nan]

    with pytest.raises(ValueError):
        statistics.expected_value(values, probabilities)


def test_expected_value_probability_below_zero():
    values = [0, 1]
    probabilities = [-0.1, 1.1]

    with pytest.raises(ValueError):
        statistics.expected_value(values, probabilities)


def test_expected_value_probability_above_one():
    values = [0, 1]
    probabilities = [1.2, -0.2]

    with pytest.raises(ValueError):
        statistics.expected_value(values, probabilities)


def test_expected_value_probabilities_not_summing_to_one():
    values = [0, 1]
    probabilities = [0.3, 0.3]

    with pytest.raises(ValueError):
        statistics.expected_value(values, probabilities)


def test_expected_value_probability_boundary():
    values = [0, 1]
    probabilities = [0, 1]

    output = statistics.expected_value(values, probabilities)

    assert output == pytest.approx(1)


def test_expected_value_output_type():
    values = [0, 1]
    probabilities = [0.6, 0.4]

    output = statistics.expected_value(values, probabilities)

    assert isinstance(output, float)


# Variance Tests

def test_variance_basic():
    values = [0, 1]
    probabilities = [0.6, 0.4]

    output = statistics.variance(values, probabilities)

    assert output == pytest.approx(0.24)


def test_variance_multiple_outcomes():
    values = [1, 2, 3]
    probabilities = [0.2, 0.3, 0.5]

    output = statistics.variance(values, probabilities)

    assert output == pytest.approx(0.61)


def test_variance_negative_outcomes():
    values = [-2, 0, 2]
    probabilities = [0.25, 0.5, 0.25]

    output = statistics.variance(values, probabilities)

    assert output == pytest.approx(2)


def test_variance_zero_when_all_outcomes_identical():
    values = [5, 5, 5]
    probabilities = [0.2, 0.3, 0.5]

    output = statistics.variance(values, probabilities)

    assert output == pytest.approx(0)


def test_variance_numpy_arrays():
    values = np.array([0, 1])
    probabilities = np.array([0.6, 0.4])

    output = statistics.variance(values, probabilities)

    assert output == pytest.approx(0.24)


def test_variance_invalid_values_type():
    values = "abc"
    probabilities = [0.5, 0.5]

    with pytest.raises(TypeError):
        statistics.variance(values, probabilities)


def test_variance_invalid_probability_type():
    values = [0, 1]
    probabilities = "abc"

    with pytest.raises(TypeError):
        statistics.variance(values, probabilities)


def test_variance_non_numeric_values():
    values = [0, "abc"]
    probabilities = [0.5, 0.5]

    with pytest.raises(TypeError):
        statistics.variance(values, probabilities)


def test_variance_boolean_values():
    values = [True, False]
    probabilities = [0.5, 0.5]

    with pytest.raises(TypeError):
        statistics.variance(values, probabilities)


def test_variance_complex_values():
    values = [1 + 2j, 2 + 3j]
    probabilities = [0.5, 0.5]

    with pytest.raises(TypeError):
        statistics.variance(values, probabilities)


def test_variance_empty_values():
    with pytest.raises(ValueError):
        statistics.variance([], [])


def test_variance_mismatched_lengths():
    values = [0, 1, 2]
    probabilities = [0.5, 0.5]

    with pytest.raises(ValueError):
        statistics.variance(values, probabilities)


def test_variance_non_finite_values():
    values = [0, np.inf]
    probabilities = [0.5, 0.5]

    with pytest.raises(ValueError):
        statistics.variance(values, probabilities)


def test_variance_non_finite_probabilities():
    values = [0, 1]
    probabilities = [0.5, np.nan]

    with pytest.raises(ValueError):
        statistics.variance(values, probabilities)


def test_variance_probability_below_zero():
    values = [0, 1]
    probabilities = [-0.1, 1.1]

    with pytest.raises(ValueError):
        statistics.variance(values, probabilities)


def test_variance_probability_above_one():
    values = [0, 1]
    probabilities = [1.2, -0.2]

    with pytest.raises(ValueError):
        statistics.variance(values, probabilities)


def test_variance_probabilities_not_summing_to_one():
    values = [0, 1]
    probabilities = [0.3, 0.3]

    with pytest.raises(ValueError):
        statistics.variance(values, probabilities)


def test_variance_output_type():
    values = [0, 1]
    probabilities = [0.6, 0.4]

    output = statistics.variance(values, probabilities)

    assert isinstance(output, float)