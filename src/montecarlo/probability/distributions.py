import numpy as np

def simulate_bernoulli(n: int, p: float, rng: np.random.Generator) -> np.ndarray:
    """
    Simulate n independent Bernoulli trials.
    :param n: Number of trials, must be integer greater than 0
    :param p: Probability of success, must be finite between 0 and 1
    :param rng: Numpy random generator
    :return: Array of n integer outcomes, either 0 or 1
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