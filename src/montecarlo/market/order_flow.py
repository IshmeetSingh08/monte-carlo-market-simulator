import numpy as np
from montecarlo.validation import (
    validate_probability,
    validate_positive_integer,
    validate_rng
)

def simulate_order_arrivals(

        arrival_rate: float,
        n_steps: int,
        dt: float,
        rng: np.random.Generator | None = None
) -> np.ndarray:
    """
    Simulate the number of order arrivals in each time interval using a Poisson distribution.
    :param arrival_rate: Average number of orders arriving per unit time. Must be finite and non-negative.
    :param n_steps: Number of time intervals to simulate. Must be a positive integer.
    :param dt: Duration of each time interval. Must be finite and positive.
    :param rng: Optional NumPy random generator. If None, a generator is created internally.
    :return: NumPy integer array of length n_steps, where each element represents the number of orders arriving during that interval.
    """
    if not (isinstance(arrival_rate, (int, float)) and (not isinstance(arrival_rate, bool)) and
            isinstance(n_steps, int) and (not isinstance(n_steps, bool)) and
            isinstance(dt, (int, float)) and (not isinstance(dt, bool)) and
            (isinstance(rng, np.random.Generator) or rng is None)):
        raise TypeError("Incorrect Type")

    if not (arrival_rate >= 0 and np.isfinite(arrival_rate) and
            n_steps > 0 and
            dt > 0 and np.isfinite(dt)):
        raise ValueError("Incorrect Value")

    if(rng is None):
        rng = np.random.default_rng()

    poisson_parameter = arrival_rate*dt
    poisson_parameter = arrival_rate * dt

    if not np.isfinite(poisson_parameter):
        raise ValueError("Poisson parameter must be finite")

    result = rng.poisson (lam = poisson_parameter, size = n_steps)
    return result

def simulate_order_directions(
        n_orders: int,
        buy_probability: float,
        rng: np.random.Generator
) -> np.ndarray:
    """
    Simulate BUY and SELL order directions using a Bernoulli distribution.
    :param n_orders: Number of orders to simulate. Must be a positive integer.
    :param buy_probability: Probability of an order being BUY. Must be finite and between 0 and 1 inclusive.
    :param rng: NumPy random generator used to generate order directions.
    :return: NumPy integer array of length n_orders, where 1 represents BUY and 0 represents SELL.
    """
    validate_positive_integer(n_orders, "n_orders")
    validate_probability(buy_probability, "buy_probability")
    validate_rng(rng)

    order_directions = rng.binomial(n=1, p=buy_probability, size=n_orders)

    return order_directions


def calculate_order_flow_imbalance(order_directions: np.ndarray) -> float:
    """
    Calculate order-flow imbalance based on BUY and SELL orders.
    :param order_directions: One-dimensional NumPy array containing. 1 for BUY and 0 for SELL orders.
    :return: Float between -1 and 1 representing order-flow imbalance. Returns 0.0 if the array is empty.
    """
    if not isinstance(order_directions, np.ndarray):
        raise TypeError("order_directions must be a NumPy array")

    if order_directions.ndim != 1:
        raise ValueError("order_directions must be one-dimensional")

    if not np.issubdtype(order_directions.dtype, np.integer):
        raise TypeError("order_directions must contain integers")

    if not np.all(np.isin(order_directions, [0, 1])):
        raise ValueError("order_directions must contain only 0 and 1")

    if len(order_directions) == 0:
        return 0.0

    n_buy = np.sum(order_directions == 1)
    n_sell = np.sum(order_directions == 0)

    imbalance = (n_buy - n_sell) / (n_buy + n_sell)

    return float(imbalance)