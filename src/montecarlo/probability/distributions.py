import numpy as np

def simulate_bernoulli(n: int, p: float, rng: np.random.Generator) -> np.ndarray:
    if not (isinstance(n, int) and  (not isinstance(n, bool)) and
            isinstance(p, (float,int)) and (not isinstance(p, bool)) and
            isinstance(rng, np.random.Generator)):
        raise TypeError("Incorrect Type")
    if not ((n > 0) and (0<=p<=1) and np.isfinite(p)):
        raise ValueError("Incorrect Value")

    result = rng.binomial(n=1, p=p, size = n)
    return result