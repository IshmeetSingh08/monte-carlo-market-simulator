import numpy as np

def validate_rng(rng: np.random.Generator) -> None:
    if not isinstance(rng, np.random.Generator):
        raise TypeError("rng must be a NumPy Generator")


def validate_positive_integer(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")

    if value <= 0:
        raise ValueError(f"{name} must be greater than zero")


def validate_finite_number(value: float, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a numeric value")

    if not np.isfinite(value):
        raise ValueError(f"{name} must be finite")


def validate_positive_number(value: float, name: str) -> None:
    validate_finite_number(value, name)

    if value <= 0:
        raise ValueError(f"{name} must be greater than zero")


def validate_non_negative_number(value: float, name: str) -> None:
    validate_finite_number(value, name)

    if value < 0:
        raise ValueError(f"{name} must be non-negative")


def validate_probability(value: float, name: str) -> None:
    validate_finite_number(value, name)

    if not 0 <= value <= 1:
        raise ValueError(f"{name} must be between 0 and 1 inclusive")