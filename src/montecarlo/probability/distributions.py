import numpy as np

def simulate_bernoulli(n: int, p: float, rng: np.random.Generator) -> np.ndarray:
    """
    Simulate n independent Bernoulli trials.
    :param n: Number of trials. Must be an integer greater than 0.
    :param p: Probability of success. Must be finite and in [0, 1].
    :param rng: NumPy random generator.
    :return: Array of n integer outcomes, either 0 or 1.
    """

    # Checking if the inputs are of correct type
    if not (isinstance(n, int) and  (not isinstance(n, bool)) and
            isinstance(p, (float,int)) and (not isinstance(p, bool)) and
            isinstance(rng, np.random.Generator)):
        raise TypeError("Incorrect Type")

    # Checking if the inputs are in correct value range
    # Exclude bool because bool is a subclass of int in Python.
    if not ((n > 0) and (0<=p<=1) and np.isfinite(p)):
        raise ValueError("Incorrect Value")

    result = rng.binomial(n=1, p=p, size = n)
    return result

def simulate_binomial(n: int, p: float, size: int, rng: np.random.Generator) -> np.ndarray:
    """
    Simulate independent Binomial experiments.
    :param n: Number of Bernoulli trials per experiment. Must be an integer greater than 0.
    :param p: Probability of success per trial. Must be finite and in [0, 1].
    :param size: Number of independent experiments to simulate. Must be a positive integer.
    :param rng: NumPy random number generator.
    :return: NumPy array of size integer outcomes, each representing the number of successes in n trials.
    """
    if not (isinstance(n, int) and  (not isinstance(n, bool)) and
            isinstance(p, (float,int)) and (not isinstance(p, bool)) and
            isinstance(size, int) and  (not isinstance(size, bool)) and
            isinstance(rng, np.random.Generator)):
        raise TypeError("Incorrect Type")


    if not ((n > 0) and (size > 0) and (0<=p<=1) and np.isfinite(p)):
        raise ValueError("Incorrect Value")

    result = rng.binomial(n=n, p=p, size=size)

    return result