"""Runtime settings loaded from environment variables."""

import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass, fields
from typing import Any

import httpx

_LOG_LEVELS = frozenset({"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"})


@dataclass(frozen=True)
class Settings:
    """Service configuration. Each field is read from the env var of the same name, uppercased."""

    provider_base_url: str = "http://localhost:3001"
    provider_api_key: str = "test-dev-2026"
    ai_connect_timeout: float = 2.0
    ai_read_timeout: float = 8.0
    notify_connect_timeout: float = 2.0
    notify_read_timeout: float = 5.0
    http_max_connections: int = 256
    http_max_keepalive: int = 64
    extraction_concurrency: int = 128
    extraction_max_attempts: int = 3
    dispatch_workers: int = 4
    notify_rate_limit: int = 45
    notify_rate_window: float = 10.0
    notify_max_attempts: int = 5
    notify_max_rate_limited: int = 200
    backoff_base: float = 0.5
    backoff_cap: float = 30.0
    rate_limited_delay_min: float = 1.0
    rate_limited_delay_max: float = 2.0
    log_level: str = "INFO"

    @classmethod
    def from_env(cls, env: Mapping[str, str] = os.environ) -> "Settings":
        """Build settings from the environment, failing fast on invalid values."""
        converters: dict[type, Callable[[str], Any]] = {int: int, float: float, str: str}
        values: dict[str, Any] = {}
        for f in fields(cls):
            name = f.name.upper()
            raw = env.get(name)
            if raw is None:
                continue
            try:
                values[f.name] = converters[type(f.default)](raw.strip())
            except ValueError:
                raise ValueError(f"invalid value for {name}: {raw!r}") from None
        return cls(**values)

    def __post_init__(self) -> None:
        object.__setattr__(self, "log_level", self.log_level.strip().upper())
        object.__setattr__(self, "provider_base_url", self.provider_base_url.strip().rstrip("/"))
        for f in fields(self):
            value = getattr(self, f.name)
            if isinstance(value, int | float) and value <= 0:
                raise ValueError(f"{f.name.upper()} must be > 0, got {value!r}")
        if not self.provider_base_url.startswith(("http://", "https://")):
            raise ValueError(
                f"PROVIDER_BASE_URL must be an http(s) URL, got {self.provider_base_url!r}"
            )
        if not self.provider_api_key.strip():
            raise ValueError("PROVIDER_API_KEY must not be empty")
        if self.backoff_cap < self.backoff_base:
            raise ValueError("BACKOFF_CAP must be >= BACKOFF_BASE")
        if self.rate_limited_delay_max < self.rate_limited_delay_min:
            raise ValueError("RATE_LIMITED_DELAY_MAX must be >= RATE_LIMITED_DELAY_MIN")
        if self.http_max_keepalive > self.http_max_connections:
            raise ValueError("HTTP_MAX_KEEPALIVE must be <= HTTP_MAX_CONNECTIONS")
        if self.log_level not in _LOG_LEVELS:
            raise ValueError(
                f"LOG_LEVEL must be one of {sorted(_LOG_LEVELS)}, got {self.log_level!r}"
            )

    def ai_timeout(self) -> httpx.Timeout:
        return httpx.Timeout(self.ai_read_timeout, connect=self.ai_connect_timeout)

    def notify_timeout(self) -> httpx.Timeout:
        return httpx.Timeout(self.notify_read_timeout, connect=self.notify_connect_timeout)

    def http_limits(self) -> httpx.Limits:
        return httpx.Limits(
            max_connections=self.http_max_connections,
            max_keepalive_connections=self.http_max_keepalive,
        )
