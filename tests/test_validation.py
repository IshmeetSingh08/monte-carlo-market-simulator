import numpy as np
import pytest

from montecarlo.validation import (
    validate_rng,
    validate_positive_integer,
    validate_finite_number,
    validate_positive_number,
    validate_non_negative_number
)

def test_validate_rng_accepts_generator():
    rng = np.random.default_rng()
    assert validate_rng(rng) is None


def test_validate_rng_rejects_none():
    with pytest.raises(TypeError):
        validate_rng(None)


def test_validate_rng_rejects_invalid_type():
    with pytest.raises(TypeError):
        validate_rng("invalid")


def test_validate_positive_integer_accepts_integer():
    assert validate_positive_integer(10, "n_steps") is None


def test_validate_positive_integer_rejects_float():
    with pytest.raises(TypeError):
        validate_positive_integer(10.5, "n_steps")


def test_validate_positive_integer_rejects_string():
    with pytest.raises(TypeError):
        validate_positive_integer("10", "n_steps")


def test_validate_positive_integer_rejects_boolean():
    with pytest.raises(TypeError):
        validate_positive_integer(True, "n_steps")


def test_validate_positive_integer_rejects_zero():
    with pytest.raises(ValueError):
        validate_positive_integer(0, "n_steps")


def test_validate_positive_integer_rejects_negative():
    with pytest.raises(ValueError):
        validate_positive_integer(-5, "n_steps")


def test_validate_finite_number_accepts_integer():
    assert validate_finite_number(10, "value") is None


def test_validate_finite_number_accepts_float():
    assert validate_finite_number(10.5, "value") is None


def test_validate_finite_number_rejects_string():
    with pytest.raises(TypeError):
        validate_finite_number("10", "value")


def test_validate_finite_number_rejects_boolean():
    with pytest.raises(TypeError):
        validate_finite_number(True, "value")


def test_validate_finite_number_rejects_infinity():
    with pytest.raises(ValueError):
        validate_finite_number(float("inf"), "value")


def test_validate_finite_number_rejects_negative_infinity():
    with pytest.raises(ValueError):
        validate_finite_number(float("-inf"), "value")


def test_validate_finite_number_rejects_nan():
    with pytest.raises(ValueError):
        validate_finite_number(float("nan"), "value")


def test_validate_positive_number_accepts_positive_integer():
    assert validate_positive_number(5, "value") is None


def test_validate_positive_number_accepts_positive_float():
    assert validate_positive_number(5.5, "value") is None


def test_validate_positive_number_rejects_zero():
    with pytest.raises(ValueError):
        validate_positive_number(0, "value")


def test_validate_positive_number_rejects_negative():
    with pytest.raises(ValueError):
        validate_positive_number(-5, "value")


def test_validate_positive_number_rejects_string():
    with pytest.raises(TypeError):
        validate_positive_number("5", "value")


def test_validate_positive_number_rejects_infinity():
    with pytest.raises(ValueError):
        validate_positive_number(float("inf"), "value")


def test_validate_non_negative_number_accepts_zero():
    assert validate_non_negative_number(0, "value") is None


def test_validate_non_negative_number_accepts_positive_number():
    assert validate_non_negative_number(5.5, "value") is None


def test_validate_non_negative_number_rejects_negative():
    with pytest.raises(ValueError):
        validate_non_negative_number(-1, "value")


def test_validate_non_negative_number_rejects_string():
    with pytest.raises(TypeError):
        validate_non_negative_number("5", "value")


def test_validate_non_negative_number_rejects_boolean():
    with pytest.raises(TypeError):
        validate_non_negative_number(True, "value")


def test_validate_non_negative_number_rejects_infinity():
    with pytest.raises(ValueError):
        validate_non_negative_number(float("inf"), "value")


def test_validate_non_negative_number_rejects_nan():
    with pytest.raises(ValueError):
        validate_non_negative_number(float("nan"), "value")
