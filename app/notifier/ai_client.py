"""Client for the provider's AI extraction endpoint (POST /v1/ai/extract)."""

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

import httpx

ErrorKind = Literal["timeout", "network", "server", "client", "bad_response"]


@dataclass(frozen=True)
class AICompletion:
    content: str
    latency_ms: float


@dataclass(frozen=True)
class AIError:
    kind: ErrorKind
    retryable: bool
    detail: str


AIResult = AICompletion | AIError


class AIClient:
    """Requests one chat completion and returns a typed result; never raises for HTTP problems."""

    def __init__(
        self,
        http: httpx.AsyncClient,
        api_key: str,
        timeout: httpx.Timeout,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self._http = http
        self._api_key = api_key
        self._timeout = timeout
        self._clock = clock

    async def complete(self, messages: list[dict[str, str]]) -> AIResult:
        started = self._clock()
        try:
            response = await self._http.post(
                "/v1/ai/extract",
                headers={"X-API-Key": self._api_key},
                # temperature and response_format are ignored by the mock but expected
                # by OpenAI-compatible backends.
                json={
                    "messages": messages,
                    "temperature": 0,
                    "response_format": {"type": "json_object"},
                },
                timeout=self._timeout,
            )
        except httpx.TimeoutException as exc:
            return AIError("timeout", True, type(exc).__name__)
        except httpx.TransportError as exc:
            return AIError("network", True, type(exc).__name__)
        latency_ms = (self._clock() - started) * 1000.0

        status = response.status_code
        if status == 408 or status == 429 or status >= 500:
            return AIError("server", True, f"http {status}")
        if not 200 <= status < 300:
            return AIError("client", False, f"http {status}")

        content = _extract_content(response)
        if content is None:
            return AIError("bad_response", True, "missing or malformed choices[0].message.content")
        return AICompletion(content=content, latency_ms=latency_ms)


def _extract_content(response: httpx.Response) -> str | None:
    try:
        body: Any = response.json()
    except ValueError:
        return None
    if not isinstance(body, dict):
        return None
    choices = body.get("choices")
    if not isinstance(choices, list) or not choices:
        return None
    first = choices[0]
    if not isinstance(first, dict):
        return None
    message = first.get("message")
    if not isinstance(message, dict):
        return None
    content = message.get("content")
    return content if isinstance(content, str) else None
