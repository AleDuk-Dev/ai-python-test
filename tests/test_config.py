import httpx
import pytest
from notifier.config import Settings


def test_defaults() -> None:
    s = Settings.from_env({})
    assert s.provider_base_url == "http://localhost:3001"
    assert s.provider_api_key == "test-dev-2026"
    assert (s.ai_connect_timeout, s.ai_read_timeout) == (2.0, 8.0)
    assert (s.notify_connect_timeout, s.notify_read_timeout) == (2.0, 5.0)
    assert (s.http_max_connections, s.http_max_keepalive) == (256, 64)
    assert s.extraction_concurrency == 128
    assert s.extraction_max_attempts == 3
    assert s.dispatch_workers == 4
    assert (s.notify_rate_limit, s.notify_rate_window) == (45, 10.0)
    assert s.notify_max_attempts == 5
    assert s.notify_max_rate_limited == 200
    assert (s.backoff_base, s.backoff_cap) == (0.5, 30.0)
    assert (s.rate_limited_delay_min, s.rate_limited_delay_max) == (1.0, 2.0)
    assert s.log_level == "INFO"


def test_from_env_overrides_defaults() -> None:
    s = Settings.from_env(
        {
            "PROVIDER_BASE_URL": "http://provider:3001",
            "DISPATCH_WORKERS": "2",
            "BACKOFF_CAP": "1.5",
            "LOG_LEVEL": "debug",
        }
    )
    assert s.provider_base_url == "http://provider:3001"
    assert s.dispatch_workers == 2
    assert s.backoff_cap == 1.5
    assert s.log_level == "DEBUG"
    assert s.notify_rate_limit == 45


def test_rate_limited_cap_is_read_from_the_environment() -> None:
    assert Settings.from_env({"NOTIFY_MAX_RATE_LIMITED": "7"}).notify_max_rate_limited == 7


def test_ignores_unrelated_variables() -> None:
    assert Settings.from_env({"PATH": "/usr/bin"}) == Settings()


def test_unparseable_value_names_variable() -> None:
    with pytest.raises(ValueError, match="DISPATCH_WORKERS"):
        Settings.from_env({"DISPATCH_WORKERS": "many"})


@pytest.mark.parametrize(
    "env",
    [
        {"DISPATCH_WORKERS": "0"},
        {"EXTRACTION_CONCURRENCY": "-1"},
        {"NOTIFY_RATE_LIMIT": "0"},
        {"NOTIFY_MAX_ATTEMPTS": "0"},
        {"NOTIFY_MAX_RATE_LIMITED": "0"},
        {"EXTRACTION_MAX_ATTEMPTS": "0"},
        {"HTTP_MAX_CONNECTIONS": "0"},
        {"NOTIFY_RATE_WINDOW": "0"},
        {"AI_READ_TIMEOUT": "-2"},
        {"BACKOFF_BASE": "0"},
    ],
)
def test_rejects_non_positive_values(env: dict[str, str]) -> None:
    (name,) = env
    with pytest.raises(ValueError, match=name):
        Settings.from_env(env)


def test_rejects_cap_below_base() -> None:
    with pytest.raises(ValueError, match="BACKOFF_CAP"):
        Settings.from_env({"BACKOFF_BASE": "5", "BACKOFF_CAP": "1"})


def test_rejects_inverted_rate_limited_delay() -> None:
    with pytest.raises(ValueError, match="RATE_LIMITED_DELAY_MAX"):
        Settings.from_env({"RATE_LIMITED_DELAY_MIN": "3", "RATE_LIMITED_DELAY_MAX": "2"})


def test_rejects_keepalive_above_max_connections() -> None:
    with pytest.raises(ValueError, match="HTTP_MAX_KEEPALIVE"):
        Settings.from_env({"HTTP_MAX_CONNECTIONS": "10", "HTTP_MAX_KEEPALIVE": "20"})


def test_rejects_unknown_log_level() -> None:
    with pytest.raises(ValueError, match="LOG_LEVEL"):
        Settings.from_env({"LOG_LEVEL": "LOUD"})


@pytest.mark.parametrize("url", ["", "localhost:3001", "ftp://x"])
def test_rejects_invalid_base_url(url: str) -> None:
    with pytest.raises(ValueError, match="PROVIDER_BASE_URL"):
        Settings.from_env({"PROVIDER_BASE_URL": url})


def test_rejects_empty_api_key() -> None:
    with pytest.raises(ValueError, match="PROVIDER_API_KEY"):
        Settings.from_env({"PROVIDER_API_KEY": "  "})


def test_settings_are_frozen() -> None:
    s = Settings()
    with pytest.raises(AttributeError):
        s.dispatch_workers = 9  # type: ignore[misc]


def test_httpx_helpers() -> None:
    s = Settings()
    assert s.ai_timeout() == httpx.Timeout(8.0, connect=2.0)
    assert s.notify_timeout() == httpx.Timeout(5.0, connect=2.0)
    limits = s.http_limits()
    assert limits.max_connections == 256
    assert limits.max_keepalive_connections == 64
