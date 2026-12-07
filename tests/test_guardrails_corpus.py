"""Property tests: the guardrails against the real mock generator and against random noise."""

import importlib.util
import random
import string
from collections import Counter
from pathlib import Path
from types import ModuleType

import pytest
from fixtures.llm_outputs import K6_PROMPTS, OUTPUT_SHAPES, mock_extraction
from notifier.guardrails import Reject, Retry, Valid, run_guardrails
from notifier.guardrails.candidates import (
    addressed_recipients,
    canonical_recipient,
    find_recipients,
    ground_recipient,
)
from notifier.models import Channel, channel_for

RESPONSES_PATH = Path(__file__).resolve().parents[1] / "provider" / "responses.py"
CORPUS_SIZE = 2000
SEED = 20261207


@pytest.fixture
def mock_responses() -> ModuleType:
    """Load provider/responses.py from its path, with a private seeded RNG."""
    spec = importlib.util.spec_from_file_location("mock_provider_responses", RESPONSES_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.random = random.Random(SEED)  # isolate from the global RNG
    return module


def test_corpus_from_the_mock_generator(mock_responses: ModuleType) -> None:
    picker = random.Random(SEED + 1)
    outcomes: Counter[str] = Counter()

    for _ in range(CORPUS_SIZE):
        prompt = picker.choice(K6_PROMPTS)
        extraction = mock_extraction(prompt)
        raw = mock_responses.generate_ai_response(
            extraction.target, extraction.msg, extraction.type
        )
        result = run_guardrails(raw, prompt)

        if "{" not in raw:  # the generator's only plain-text outputs are refusals
            assert result == Retry("refusal"), raw
            outcomes["retry"] += 1
            continue
        assert isinstance(result, Valid), (raw, result)
        assert result.payload.to == canonical_recipient(extraction.target)
        assert result.payload.message == extraction.msg
        assert result.payload.type == Channel(extraction.type)
        outcomes["valid"] += 1

    retry_rate = outcomes["retry"] / CORPUS_SIZE
    assert 0.08 <= retry_rate <= 0.14, outcomes


def test_fixture_shapes_cover_every_branch_of_the_generator(mock_responses: ModuleType) -> None:
    extraction = mock_extraction(K6_PROMPTS[2])
    rendered = {shape.render(extraction) for shape in OUTPUT_SHAPES}
    generated = {
        mock_responses.generate_ai_response(extraction.target, extraction.msg, extraction.type)
        for _ in range(3000)
    }
    assert generated == rendered


# --- fuzzing ------------------------------------------------------------------

_JSONISH = '{}[]:,"\'`\\ \n\r\t' + "…“”" + "﻿"
_ALPHABET = _JSONISH * 4 + string.ascii_letters + string.digits + "@.-+_ñé🎉"
_FUZZ_INPUTS = (
    *K6_PROMPTS,
    "Escribe a ana@x.com y a luis@y.com",
    "Envía un email a marta@app.com: tu pedido 123456789 ha salido",
    "SMS al 600111222: tu pedido 123456789 está listo",
    "Sin destinatario",
    "",
)


def _random_text(rng: random.Random) -> str:
    return "".join(rng.choice(_ALPHABET) for _ in range(rng.randint(0, 120)))


def _mutate(rng: random.Random, text: str) -> str:
    chars = list(text)
    for _ in range(rng.randint(1, 6)):
        position = rng.randint(0, len(chars))
        action = rng.random()
        if action < 0.4 and chars:
            del chars[min(position, len(chars) - 1)]
        elif action < 0.8:
            chars.insert(position, rng.choice(_ALPHABET))
        else:
            chars = chars[:position]
    return "".join(chars)


def _fuzz_corpus(rng: random.Random, size: int) -> list[str]:
    seeds = [
        shape.render(mock_extraction(prompt)) for shape in OUTPUT_SHAPES for prompt in K6_PROMPTS
    ]
    corpus: list[str] = []
    for _ in range(size):
        kind = rng.random()
        if kind < 0.4:
            corpus.append(_random_text(rng))
        elif kind < 0.9:
            corpus.append(_mutate(rng, rng.choice(seeds)))
        else:
            corpus.append(rng.randbytes(rng.randint(0, 80)).decode("utf-8", errors="replace"))
    return corpus


def test_guardrails_never_raise_and_never_return_an_ungrounded_payload() -> None:
    rng = random.Random(SEED)
    for raw in _fuzz_corpus(rng, 3000):
        user_input = rng.choice(_FUZZ_INPUTS)
        result = run_guardrails(raw, user_input)

        assert isinstance(result, Valid | Retry | Reject), (raw, result)
        if isinstance(result, Valid):
            candidates = find_recipients(user_input)
            assert ground_recipient(result.payload.to, candidates) == result.payload.to
            recipients = {result.payload.to} | {
                c for c in addressed_recipients(user_input) if channel_for(c) is result.payload.type
            }
            assert len(recipients) == 1, (raw, user_input)
