import importlib.util
import logging
import random
from collections.abc import Callable, Sequence
from pathlib import Path

import pytest
from fixtures.llm_outputs import K6_PROMPTS, mock_extraction
from notifier.ai_client import AICompletion, AIError, AIResult
from notifier.extractor import ExtractionFailed, ExtractionSucceeded, Extractor
from notifier.models import Channel
from notifier.prompting import PROMPT_VERSION, build_messages

EMAIL_INPUT = "Manda un correo a marta@app.com: Tienes un nuevo mensaje."
VALID = '{"to": "marta@app.com", "message": "Tienes un nuevo mensaje.", "type": "email"}'
REFUSAL = "Lo siento, como IA no tengo permitido procesar datos de contacto personales."
CANNOT = "I cannot process the request. I was unable to identify the destination in your prompt."
UNGROUNDED = '{"to": "evil@x.com", "message": "hola", "type": "email"}'

Script = Sequence[AIResult | str]


class ScriptedAI:
    """Answers each call with the next scripted response; strings become completions."""

    def __init__(self, script: Script) -> None:
        self._script = list(script)
        self.calls: list[list[dict[str, str]]] = []

    async def complete(self, messages: list[dict[str, str]]) -> AIResult:
        self.calls.append(messages)
        answer = self._script[len(self.calls) - 1]
        return AICompletion(answer, 1.0) if isinstance(answer, str) else answer


class RecordingSleep:
    def __init__(self) -> None:
        self.delays: list[float] = []

    async def __call__(self, delay: float) -> None:
        self.delays.append(delay)


def _extractor(ai: ScriptedAI, sleep: RecordingSleep | None = None) -> Extractor:
    return Extractor(ai, max_attempts=3, sleep=sleep or RecordingSleep())


def _timeout() -> AIError:
    return AIError("timeout", True, "ReadTimeout")


async def test_success_on_the_first_call() -> None:
    ai = ScriptedAI([VALID])
    result = await _extractor(ai).extract("r1", EMAIL_INPUT)

    assert isinstance(result, ExtractionSucceeded)
    assert result.payload.to == "marta@app.com"
    assert result.payload.type is Channel.EMAIL
    assert result.attempts == 1
    assert result.repairs == ()
    assert len(ai.calls) == 1


async def test_the_ai_receives_the_built_messages() -> None:
    ai = ScriptedAI([REFUSAL, VALID])
    await _extractor(ai).extract("r1", EMAIL_INPUT)
    assert ai.calls == [build_messages(EMAIL_INPUT)] * 2


async def test_a_refusal_is_retried() -> None:
    ai = ScriptedAI([REFUSAL, VALID])
    result = await _extractor(ai).extract("r1", EMAIL_INPUT)

    assert isinstance(result, ExtractionSucceeded)
    assert result.attempts == 2
    assert len(ai.calls) == 2


async def test_repairs_of_the_successful_answer_are_reported() -> None:
    ai = ScriptedAI(["```json\n" + VALID + "\n```"])
    result = await _extractor(ai).extract("r1", EMAIL_INPUT)
    assert isinstance(result, ExtractionSucceeded)
    assert result.repairs == ("markdown_stripped",)


async def test_deterministic_inability_fails_without_retrying() -> None:
    ai = ScriptedAI([CANNOT, VALID])
    result = await _extractor(ai).extract("r1", "Avisa a Marta de la reunión")

    assert result == ExtractionFailed("missing_recipient", attempts=1, retryable_exhausted=False)
    assert len(ai.calls) == 1


async def test_an_error_object_from_the_llm_fails_without_retrying() -> None:
    ai = ScriptedAI(['{"error": "multiple_recipients"}', VALID])
    result = await _extractor(ai).extract("r1", "Escribe a ana@x.com y a luis@y.com: hola")
    assert result == ExtractionFailed("multiple_recipients", 1, retryable_exhausted=False)


async def test_an_error_object_contradicted_by_the_input_is_retried() -> None:
    ai = ScriptedAI(['{"error": "multiple_recipients"}', VALID])
    result = await _extractor(ai).extract("r1", EMAIL_INPUT)

    assert isinstance(result, ExtractionSucceeded)
    assert result.attempts == 2


async def test_attempts_are_capped_at_max_attempts() -> None:
    ai = ScriptedAI([REFUSAL, REFUSAL, REFUSAL, VALID])
    result = await _extractor(ai).extract("r1", EMAIL_INPUT)

    assert result == ExtractionFailed("refusal", attempts=3, retryable_exhausted=True)
    assert len(ai.calls) == 3


async def test_exhaustion_reports_the_last_reason() -> None:
    ai = ScriptedAI([REFUSAL, _timeout(), "not json at all"])
    result = await _extractor(ai).extract("r1", EMAIL_INPUT)
    assert result == ExtractionFailed("no_json_object", attempts=3, retryable_exhausted=True)


async def test_transport_errors_are_retried_with_a_growing_backoff() -> None:
    ai = ScriptedAI([_timeout(), AIError("server", True, "http 503"), VALID])
    sleep = RecordingSleep()
    result = await _extractor(ai, sleep).extract("r1", EMAIL_INPUT)

    assert isinstance(result, ExtractionSucceeded)
    assert result.attempts == 3
    assert sleep.delays == pytest.approx([0.2, 0.4])


async def test_no_backoff_after_the_last_attempt_or_after_a_guardrail_retry() -> None:
    ai = ScriptedAI([REFUSAL, _timeout(), _timeout()])
    sleep = RecordingSleep()
    result = await _extractor(ai, sleep).extract("r1", EMAIL_INPUT)

    assert result == ExtractionFailed("ai_timeout", attempts=3, retryable_exhausted=True)
    assert sleep.delays == pytest.approx([0.4])


async def test_a_non_retryable_ai_error_fails_immediately() -> None:
    ai = ScriptedAI([AIError("client", False, "http 401"), VALID])
    result = await _extractor(ai).extract("r1", EMAIL_INPUT)

    assert result == ExtractionFailed("ai_client", attempts=1, retryable_exhausted=False)
    assert len(ai.calls) == 1


async def test_an_ungrounded_recipient_gets_one_more_chance() -> None:
    ai = ScriptedAI([UNGROUNDED, VALID])
    result = await _extractor(ai).extract("r1", EMAIL_INPUT)
    assert isinstance(result, ExtractionSucceeded)
    assert result.attempts == 2


async def test_an_ungrounded_recipient_twice_in_a_row_is_rejected() -> None:
    ai = ScriptedAI([UNGROUNDED, UNGROUNDED, VALID])
    result = await _extractor(ai).extract("r1", EMAIL_INPUT)

    assert result == ExtractionFailed("ungrounded_recipient", 2, retryable_exhausted=False)
    assert len(ai.calls) == 2


async def test_ungrounded_answers_that_are_not_consecutive_keep_retrying() -> None:
    ai = ScriptedAI([UNGROUNDED, REFUSAL, UNGROUNDED])
    result = await _extractor(ai).extract("r1", EMAIL_INPUT)
    assert result == ExtractionFailed("ungrounded_recipient", 3, retryable_exhausted=True)


def test_max_attempts_must_be_positive() -> None:
    with pytest.raises(ValueError, match="max_attempts"):
        Extractor(ScriptedAI([]), max_attempts=0)


# --- structured logging -----------------------------------------------------


async def test_every_attempt_is_logged_with_structured_fields(
    caplog: pytest.LogCaptureFixture,
) -> None:
    ai = ScriptedAI([REFUSAL, "```json\n" + VALID + "\n```"])
    with caplog.at_level(logging.INFO, logger="notifier.extractor"):
        await _extractor(ai).extract("req-42", EMAIL_INPUT)

    attempts = [vars(r) for r in caplog.records if "attempt" in vars(r)]
    assert [(a["attempt"], a["outcome"], a["reason"]) for a in attempts] == [
        (1, "retry", "refusal"),
        (2, "valid", None),
    ]
    for fields in attempts:
        assert fields["request_id"] == "req-42"
        assert fields["stage"] == "extracting"
        assert fields["prompt_version"] == PROMPT_VERSION
        assert fields["input_length"] == len(EMAIL_INPUT)
        assert len(fields["input_sha256"]) == 12
        assert isinstance(fields["latency_ms"], float)
    assert attempts[-1]["repairs"] == ["markdown_stripped"]


async def test_logs_never_contain_the_user_input_or_the_message(
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret_input = "Manda un correo a marta@app.com: clave secreta 9f8e7d"
    ai = ScriptedAI(
        [
            REFUSAL,
            '{"to": "marta@app.com", "message": "clave secreta 9f8e7d", "type": "email"}',
        ]
    )
    with caplog.at_level(logging.DEBUG, logger="notifier.extractor"):
        await _extractor(ai).extract("r1", secret_input)

    assert caplog.records
    for record in caplog.records:
        dumped = record.getMessage() + repr(vars(record))
        assert "secreta" not in dumped
        assert "marta@app.com" not in dumped


# --- against the provider's mock LLM ----------------------------------------

RESPONSES_PATH = Path(__file__).resolve().parents[1] / "provider" / "responses.py"
REQUESTS = 1000
SEED = 20261207


class MockProviderAI:
    """Reproduces /v1/ai/extract: entity regexes on the last user message + the mock generator."""

    def __init__(self, generate: Callable[[str, str, str], str]) -> None:
        self._generate = generate
        self.calls = 0

    async def complete(self, messages: list[dict[str, str]]) -> AIResult:
        self.calls += 1
        prompt = [m["content"] for m in messages if m["role"] == "user"][-1]
        extraction = mock_extraction(prompt)
        return AICompletion(self._generate(extraction.target, extraction.msg, extraction.type), 1.0)


async def test_mean_calls_and_success_rate_against_the_mock_generator() -> None:
    spec = importlib.util.spec_from_file_location("mock_provider_responses_x", RESPONSES_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.random = random.Random(SEED)  # isolate from the global RNG

    ai = MockProviderAI(module.generate_ai_response)
    extractor = Extractor(ai, max_attempts=3, sleep=RecordingSleep())
    picker = random.Random(SEED + 1)
    succeeded = 0
    for index in range(REQUESTS):
        result = await extractor.extract(f"r{index}", picker.choice(K6_PROMPTS))
        succeeded += isinstance(result, ExtractionSucceeded)

    mean_calls = ai.calls / REQUESTS
    success_rate = succeeded / REQUESTS
    print(f"mean calls/request={mean_calls:.3f} success rate={success_rate:.3%}")
    assert mean_calls <= 1.2
    assert success_rate >= 0.99
