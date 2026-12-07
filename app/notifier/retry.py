"""Retry delay helpers."""

import random
from collections.abc import Callable

_MAX_EXPONENT = 64


def backoff_delay(
    attempt: int,
    *,
    base: float,
    cap: float,
    rng: Callable[[], float] = random.random,
) -> float:
    """Exponential backoff with full jitter; `attempt` is 1-based."""
    if attempt < 1:
        raise ValueError("attempt must be >= 1")
    exponent = min(attempt - 1, _MAX_EXPONENT)
    return rng() * min(cap, base * 2.0**exponent)


def rate_limited_delay(
    *,
    low: float = 1.0,
    high: float = 2.0,
    rng: Callable[[], float] = random.random,
) -> float:
    """Delay in [low, high) before retrying after a provider 429."""
    if high < low:
        raise ValueError("high must be >= low")
    return low + rng() * (high - low)
