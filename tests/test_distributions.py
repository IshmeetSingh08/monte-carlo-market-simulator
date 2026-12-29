import numpy as np
import pytest
from src.montecarlo.probability import distributions
import math

# Bernoulli Simulation Tests

def test_output_size_simulate_bernoulli():
    rng = np.random.default_rng()

    output = distributions.simulate_bernoulli(10, 0.4, rng)

    assert output.size == 10


def test_output_element_simulate_bernoulli():
    rng = np.random.default_rng()

    output = distributions.simulate_bernoulli(10, 0.4, rng)

    assert np.all(np.isin(output, [0, 1]))


def test_n_type_error_simulate_bernoulli_1():
    rng = np.random.default_rng()
    with pytest.raises(TypeError):
        distributions.simulate_bernoulli(10.2, 0.4, rng)


def test_n_type_error_simulate_bernoulli_2():
    rng = np.random.default_rng()
    with pytest.raises(TypeError):
        distributions.simulate_bernoulli(True, 0.4, rng)


def test_p_type_error_simulate_bernoulli_1():
    rng = np.random.default_rng()
    with pytest.raises(TypeError):
        distributions.simulate_bernoulli(10, True, rng)


def test_p_type_error_simulate_bernoulli_2():
    rng = np.random.default_rng()
    with pytest.raises(TypeError):
        distributions.simulate_bernoulli(10, "abc", rng)


def test_rng_type_error_simulate_bernoulli():
    rng = "Test Case"
    with pytest.raises(TypeError):
        distributions.simulate_bernoulli(10, 0.5, rng)


def test_p_value_error_simulate_bernoulli_1():
    rng = np.random.default_rng()
    with pytest.raises(ValueError):
        distributions.simulate_bernoulli(10, 1.2, rng)


def test_p_value_error_simulate_bernoulli_2():
    rng = np.random.default_rng()
    with pytest.raises(ValueError):
        distributions.simulate_bernoulli(10, -0.2, rng)


def test_p_value_error_simulate_bernoulli_3():
    rng = np.random.default_rng()
    with pytest.raises(ValueError):
        distributions.simulate_bernoulli(10, np.nan, rng)


def test_p_value_error_simulate_bernoulli_4():
    rng = np.random.default_rng()
    with pytest.raises(ValueError):
        distributions.simulate_bernoulli(10, np.inf, rng)


def test_n_value_error_simulate_bernoulli_1():
    rng = np.random.default_rng()
    with pytest.raises(ValueError):
        distributions.simulate_bernoulli(-10, 1, rng)


def test_n_value_error_simulate_bernoulli_2():
    rng = np.random.default_rng()
    with pytest.raises(ValueError):
        distributions.simulate_bernoulli(0, 0.4, rng)


def test_same_output_for_same_seed_simulate_bernoulli():
    rng_1 = np.random.default_rng(1234)
    rng_2 = np.random.default_rng(1234)

    output_1 = distributions.simulate_bernoulli(10, 0.4, rng_1)
    output_2 = distributions.simulate_bernoulli(10, 0.4, rng_2)

    np.testing.assert_array_equal(output_1,output_2)


def test_p_is_zero_simulate_bernoulli():
    rng = np.random.default_rng()

    output = distributions.simulate_bernoulli(10, 0, rng)
    ideal = np.zeros(10)

    np.testing.assert_array_equal(output,ideal)


def test_p_is_one_simulate_bernoulli():
    rng = np.random.default_rng()

    output = distributions.simulate_bernoulli(10, 1, rng)
    ideal = np.ones(10)

    np.testing.assert_array_equal(output,ideal)


def test_empirical_probability_close_to_theoretical_probability():
    rng = np.random.default_rng(1000)
    p = 0.4
    n = 100000

    output = distributions.simulate_bernoulli(n, p, rng)
    empirical_probability = np.mean(output == 1)
    tolerance = (math.sqrt(((p)*(1-p))/n))*3

    assert (p - tolerance) <= empirical_probability <= (p+tolerance)



# Binomial Simulation Tests

def test_output_size_simulate_binomial():
    rng = np.random.default_rng()
    output = distributions.simulate_binomial(10, 0.4, 100, rng)
    assert output.size == 100


def test_output_element_simulate_binomial():
    rng = np.random.default_rng()
    output = distributions.simulate_binomial(10, 0.4, 100, rng)
    assert np.all((output >= 0) & (output <= 10))


def test_output_dtype_simulate_binomial():
    rng = np.random.default_rng()
    output = distributions.simulate_binomial(10, 0.4, 100, rng)
    assert np.issubdtype(output.dtype, np.integer)


def test_n_type_error_simulate_binomial_1():
    rng = np.random.default_rng()
    with pytest.raises(TypeError):
        distributions.simulate_binomial(10.2, 0.4, 100, rng)


def test_n_type_error_simulate_binomial_2():
    rng = np.random.default_rng()
    with pytest.raises(TypeError):
        distributions.simulate_binomial(True, 0.4, 100, rng)


def test_p_type_error_simulate_binomial_1():
    rng = np.random.default_rng()
    with pytest.raises(TypeError):
        distributions.simulate_binomial(10, True, 100, rng)


def test_p_type_error_simulate_binomial_2():
    rng = np.random.default_rng()
    with pytest.raises(TypeError):
        distributions.simulate_binomial(10, "abc", 100, rng)


def test_size_type_error_simulate_binomial_1():
    rng = np.random.default_rng()
    with pytest.raises(TypeError):
        distributions.simulate_binomial(10, 0.4, 10.5, rng)


def test_size_type_error_simulate_binomial_2():
    rng = np.random.default_rng()
    with pytest.raises(TypeError):
        distributions.simulate_binomial(10, 0.4, True, rng)


def test_rng_type_error_simulate_binomial():
    rng = "Test Case"
    with pytest.raises(TypeError):
        distributions.simulate_binomial(10, 0.4, 100, rng)


def test_p_value_error_simulate_binomial_1():
    rng = np.random.default_rng()
    with pytest.raises(ValueError):
        distributions.simulate_binomial(10, 1.2, 100, rng)


def test_p_value_error_simulate_binomial_2():
    rng = np.random.default_rng()
    with pytest.raises(ValueError):
        distributions.simulate_binomial(10, -0.2, 100, rng)


def test_p_value_error_simulate_binomial_3():
    rng = np.random.default_rng()
    with pytest.raises(ValueError):
        distributions.simulate_binomial(10, np.nan, 100, rng)


def test_p_value_error_simulate_binomial_4():
    rng = np.random.default_rng()
    with pytest.raises(ValueError):
        distributions.simulate_binomial(10, np.inf, 100, rng)


def test_n_value_error_simulate_binomial_1():
    rng = np.random.default_rng()
    with pytest.raises(ValueError):
        distributions.simulate_binomial(-10, 0.4, 100, rng)


def test_n_value_error_simulate_binomial_2():
    rng = np.random.default_rng()
    with pytest.raises(ValueError):
        distributions.simulate_binomial(0, 0.4, 100, rng)


def test_size_value_error_simulate_binomial_1():
    rng = np.random.default_rng()
    with pytest.raises(ValueError):
        distributions.simulate_binomial(10, 0.4, -100, rng)


def test_size_value_error_simulate_binomial_2():
    rng = np.random.default_rng()
    with pytest.raises(ValueError):
        distributions.simulate_binomial(10, 0.4, 0, rng)


def test_same_output_for_same_seed_simulate_binomial():
    rng_1 = np.random.default_rng(1234)
    rng_2 = np.random.default_rng(1234)
    output_1 = distributions.simulate_binomial(10, 0.4, 100, rng_1)
    output_2 = distributions.simulate_binomial(10, 0.4, 100, rng_2)
    np.testing.assert_array_equal(output_1, output_2)


def test_p_is_zero_simulate_binomial():
    rng = np.random.default_rng()
    output = distributions.simulate_binomial(10, 0, 100, rng)
    ideal = np.zeros(100, dtype=int)
    np.testing.assert_array_equal(output, ideal)


def test_p_is_one_simulate_binomial():
    rng = np.random.default_rng()
    output = distributions.simulate_binomial(10, 1, 100, rng)
    ideal = np.full(100, 10)
    np.testing.assert_array_equal(output, ideal)


def test_empirical_mean_close_to_theoretical_mean_simulate_binomial():
    rng = np.random.default_rng(1000)
    n = 10
    p = 0.4
    size = 100000
    output = distributions.simulate_binomial(n, p, size, rng)

    empirical_mean = np.mean(output)
    theoretical_mean = n * p
    tolerance = math.sqrt((n * p * (1 - p)) / size) * 3

    assert (theoretical_mean - tolerance) <= empirical_mean <= (theoretical_mean + tolerance)


def test_empirical_variance_close_to_theoretical_variance_simulate_binomial():
    rng = np.random.default_rng(1000)
    n = 10
    p = 0.4
    size = 100000
    output = distributions.simulate_binomial(n, p, size, rng)

    empirical_variance = np.var(output)
    theoretical_variance = n * p * (1 - p)

    tolerance = 0.05

    assert (theoretical_variance - tolerance) <= empirical_variance <= (theoretical_variance + tolerance)