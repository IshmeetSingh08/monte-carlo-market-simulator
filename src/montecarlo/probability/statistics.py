import numpy as np
import math


def expected_value(values: list[float], probabilities: list[float]) -> float:
    """
    Calculate the theoretical expected value of a discrete random variable.
    :param values: Possible outcomes of the random variable.
    :param probabilities: Probability associated with each outcome.
    :return: The expected value.
    """
    # Checking if the inputs are of correct type
    if not isinstance(values, (list, np.ndarray)) or not isinstance(probabilities, (list, np.ndarray)):
        raise TypeError("Inputs must be lists or NumPy arrays.")

    # Convert inputs into NumPy arrays.
    np_values = np.asarray(values)
    np_probabilities = np.asarray(probabilities)

    # Validate numeric types, excluding Boolean and complex values.
    if not (
            np.issubdtype(np_values.dtype, np.number)
            and not np.issubdtype(np_values.dtype, np.bool_)
            and not np.issubdtype(np_values.dtype, np.complexfloating)
            and np.issubdtype(np_probabilities.dtype, np.number)
            and not np.issubdtype(np_probabilities.dtype, np.bool_)
            and not np.issubdtype(np_probabilities.dtype, np.complexfloating)
    ):
        raise TypeError("Inputs must contain integers or floats.")

    # Validate that inputs are non-empty one-dimensional arrays.
    if np_values.ndim != 1 or np_probabilities.ndim != 1:
        raise ValueError("Inputs must be one-dimensional.")

    if np_values.size == 0 or np_probabilities.size == 0:
        raise ValueError("Inputs cannot be empty.")


    if np_values.size != np_probabilities.size:
        raise ValueError("Values and probabilities must have equal lengths.")


    if not (np.all(np.isfinite(np_values)) and np.all(np.isfinite(np_probabilities))):
        raise ValueError("Inputs must contain only finite values.")


    if not np.all((np_probabilities >= 0) & (np_probabilities <= 1)):
        raise ValueError("Probabilities must be between 0 and 1.")


    if not np.isclose(np.sum(np_probabilities), 1.0, rtol=1e-9, atol=1e-12):
        raise ValueError("Probabilities must sum to 1.")


    result = np.sum(np_values * np_probabilities)

    return float(result)

def variance(values: list[float], probabilities: list[float]) -> float:
    """
    Calculate the variance of a discrete random variable.
    :param values: Possible outcomes of the random variable.
    :param probabilities: Probability associated with each outcome.
    :return: The population variance.
    """
    expected_x = expected_value(values,probabilities)
    squared = np.square(values)
    expected_x2 = expected_value(squared,probabilities)

    return float(expected_x2 - np.square(expected_x))

def standard_deviation(values: list[float], probabilities: list[float]) -> float:
    """
    Calculate the population standard deviation of a discrete random variable.
    :param values: Possible outcomes of the random variable.
    :param probabilities: Probability associated with each outcome.
    :return: The population standard deviation.
    """
    result = math.sqrt(variance(values, probabilities))
    return result