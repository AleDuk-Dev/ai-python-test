"""Client for the provider's notification endpoint (POST /v1/notify)."""

from dataclasses import dataclass

import httpx

from notifier.models import NotificationPayload


@dataclass(frozen=True)
class Delivered:
    provider_id: str | None


@dataclass(frozen=True)
class RateLimited:
    pass


@dataclass(frozen=True)
class Retryable:
    reason: str


@dataclass(frozen=True)
class Permanent:
    reason: str


SendResult = Delivered | RateLimited | Retryable | Permanent


class NotifyClient:
    """Sends one notification and classifies the outcome; never raises for HTTP-level problems."""

    def __init__(
        self, http: httpx.AsyncClient, api_key: str, timeout: httpx.Timeout | None = None
    ) -> None:
        self._http = http
        self._api_key = api_key
        self._timeout = timeout

    async def send(self, request_id: str, payload: NotificationPayload) -> SendResult:
        try:
            response = await self._http.post(
                "/v1/notify",
                params={"trace_id": request_id},
                headers={"X-API-Key": self._api_key},
                json={"to": payload.to, "message": payload.message, "type": payload.type.value},
                timeout=httpx.USE_CLIENT_DEFAULT if self._timeout is None else self._timeout,
            )
        except httpx.TimeoutException:
            return Retryable("timeout")
        except httpx.TransportError:
            return Retryable("network error")
        return _classify(response)


def _classify(response: httpx.Response) -> SendResult:
    status = response.status_code
    if 200 <= status < 300:
        # Any 2xx means the provider accepted it; re-sending would duplicate.
        return Delivered(_provider_id(response))
    if status == 429:
        return RateLimited()
    if status == 408 or status >= 500:
        return Retryable(f"http {status}")
    return Permanent(f"http {status}")


def _provider_id(response: httpx.Response) -> str | None:
    try:
        body = response.json()
    except ValueError:
        return None
    if isinstance(body, dict):
        provider_id = body.get("provider_id")
        if isinstance(provider_id, str):
            return provider_id
    return None
