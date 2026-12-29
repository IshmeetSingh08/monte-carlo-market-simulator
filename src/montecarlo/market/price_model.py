import numpy as np

def simulate_price_path(
        initial_price: float,
        mean: float,
        standard_deviation: float,
        n_steps: int,
        dt: float = 1.0,
        rng: np.random.Generator | None = None
) -> np.ndarray:
    """
    Simulate price path using Geometric Brownian Motion (GBM) Stochastic Calculus.
    :param initial_price: Starting price of stock. Must be finite and greater than 0.
    :param mean: Average return over a unit time period. Must be finite.
    :param standard_deviation: Volatility of continuously compounded returns per square-root unit of time. Must be finite and non-negative.
    :param n_steps: Number of time increments to simulate. Must be a positive integer.
    :param dt: Length of each time increment. Must be finite and positive.
    :param rng: Optional NumPy random generator. If None, a generator will be created internally.
    :return: Array containing the initial price and all simulated prices, so its length is n_steps + 1
    """
    if not (isinstance(initial_price, (int, float)) and (not isinstance(initial_price, bool)) and
            isinstance(mean, (int, float)) and (not isinstance(mean, bool)) and
            isinstance(standard_deviation, (int, float)) and (not isinstance(standard_deviation, bool)) and
            isinstance(n_steps, int) and (not isinstance(n_steps, bool)) and
            isinstance(dt, (int, float)) and (not isinstance(dt, bool)) and
            (isinstance(rng, np.random.Generator) or rng is None)):
        raise TypeError("Incorrect Type")

    if not (initial_price > 0 and np.isfinite(initial_price) and
            np.isfinite(mean) and
            standard_deviation >= 0 and np.isfinite(standard_deviation) and
            n_steps > 0 and
            dt > 0 and np.isfinite(dt)):
        raise ValueError("Incorrect Value")


    if (rng is None):
        rng = np.random.default_rng()

    normal_samples = rng.normal(loc = 0, scale = 1, size = n_steps)
    const = (mean - ((standard_deviation**2)/2)) * dt
    log_returns = const + (standard_deviation*(np.sqrt(dt))*normal_samples)
    cumulative_sum = np.cumsum(log_returns)

    prices = initial_price * np.exp(cumulative_sum)
    price_path = np.insert(prices, 0, initial_price)
    return price_path