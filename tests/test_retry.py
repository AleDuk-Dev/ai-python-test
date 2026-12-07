import pytest
from notifier.retry import backoff_delay, rate_limited_delay


def test_backoff_grows_and_is_capped() -> None:
    def delay(attempt: int) -> float:
        return backoff_delay(attempt, base=0.5, cap=30.0, rng=lambda: 1.0)

    assert delay(1) == 0.5
    assert delay(2) == 1.0
    assert delay(3) == 2.0
    assert delay(10) == 30.0


def test_backoff_full_jitter_lower_bound() -> None:
    for attempt in (1, 2, 5, 50):
        assert backoff_delay(attempt, base=0.5, cap=30.0, rng=lambda: 0.0) == 0.0


def test_backoff_is_scaled_by_random_source() -> None:
    assert backoff_delay(3, base=0.5, cap=30.0, rng=lambda: 0.25) == 0.5


def test_backoff_huge_attempt_does_not_overflow() -> None:
    assert backoff_delay(10_000, base=0.5, cap=30.0, rng=lambda: 0.5) == 15.0


def test_backoff_rejects_attempt_below_one() -> None:
    with pytest.raises(ValueError, match="attempt"):
        backoff_delay(0, base=0.5, cap=30.0)


def test_backoff_default_rng_stays_in_range() -> None:
    for _ in range(100):
        assert 0.0 <= backoff_delay(4, base=0.5, cap=30.0) <= 4.0


def test_rate_limited_delay_default_range() -> None:
    assert rate_limited_delay(rng=lambda: 0.0) == 1.0
    assert rate_limited_delay(rng=lambda: 0.5) == 1.5
    assert rate_limited_delay(rng=lambda: 0.999) < 2.0


def test_rate_limited_delay_custom_bounds() -> None:
    assert rate_limited_delay(low=2.0, high=4.0, rng=lambda: 0.5) == 3.0


def test_rate_limited_delay_rejects_inverted_bounds() -> None:
    with pytest.raises(ValueError, match="high"):
        rate_limited_delay(low=2.0, high=1.0)
