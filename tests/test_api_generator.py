"""Commercial API baseline: what is sent, what is refused, what is counted."""

from __future__ import annotations

import httpx
import pytest

from clinicalnoterag.config import Settings
from clinicalnoterag.rag.generators import IdentifierLeakError, OpenAIGenerator, chat_messages
from clinicalnoterag.rag.retriever import RetrievedChunk


@pytest.fixture
def sent(monkeypatch: pytest.MonkeyPatch) -> list[dict]:
    calls: list[dict] = []

    def post(self, url, **kwargs):  # noqa: ANN001, ANN202
        calls.append({"url": url, **kwargs})
        body = {
            "choices": [{"message": {"content": "Asthma was documented (ICD-10 J45.909) [1]."}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 170},
        }
        return httpx.Response(200, json=body, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx.Client, "post", post)
    return calls


def _generator() -> OpenAIGenerator:
    return OpenAIGenerator(
        Settings(
            openai_api_key="test",
            openai_base_url="https://example.test/v1/",
            cost_per_1k_input_tokens_usd=0.001,
            cost_per_1k_output_tokens_usd=0.01,
        )
    )


def _chunk(text: str) -> RetrievedChunk:
    return RetrievedChunk("R1", "C1", text, {"patient_id": "PAT-0001"}, 1.0)


def test_same_prompt_as_local_models_and_reasoning_tokens_are_billed(sent: list[dict]) -> None:
    result = _generator().generate("Which diagnosis?", [_chunk("ICD-10 J45.909 on 2025-01-02")])
    assert sent[0]["url"] == "https://example.test/v1/chat/completions"
    messages = sent[0]["json"]["messages"]
    assert messages == chat_messages(messages[1]["content"])
    assert result.output_tokens == 70  # 20 visible and 50 reasoning
    assert result.est_cost_usd == pytest.approx(0.0008)


def test_nothing_is_sent_when_an_identifier_is_left(sent: list[dict]) -> None:
    with pytest.raises(IdentifierLeakError, match="PHONE"):
        _generator().generate("Which diagnosis?", [_chunk("Call 555-201-3344 about asthma")])
    assert sent == []


def test_local_token_limit_is_not_used_and_cut_off_answers_fail(
    sent: list[dict], monkeypatch: pytest.MonkeyPatch
) -> None:
    _generator().generate("Which diagnosis?", [_chunk("ICD-10 J45.909")], max_new_tokens=256)
    assert sent[0]["json"]["max_tokens"] == 4096

    def cut_off(self, url, **kwargs):  # noqa: ANN001, ANN202
        body = {"choices": [{"finish_reason": "length", "message": {"content": "For encounter"}}]}
        return httpx.Response(200, json=body, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx.Client, "post", cut_off)
    with pytest.raises(RuntimeError, match="cut off"):
        _generator().generate("Which diagnosis?", [_chunk("ICD-10 J45.909")])
