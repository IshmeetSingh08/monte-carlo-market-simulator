import numpy as np
import pytest
from src.montecarlo.probability import distributions
import math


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