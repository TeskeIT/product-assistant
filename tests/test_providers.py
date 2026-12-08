"""Tests for the provider layer: Claude calls (with a fake client), usage, cost, file names."""

import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

from product_assistant import llm
from product_assistant.llm import EmptyAnswer, Usage, claude_call, make_call, run_tag
from product_assistant.extract.llm_prose import ProseFacts


class FakeMessages:
    def __init__(self, replies):
        self.replies, self.requests = list(replies), []

    def create(self, **request):
        self.requests.append(request)
        text, stop = self.replies.pop(0)
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text=text)], stop_reason=stop,
            usage=SimpleNamespace(input_tokens=3000, output_tokens=500))


@pytest.fixture
def fake_anthropic(monkeypatch):
    """Replace the anthropic package with a fake whose client returns canned replies."""
    holder = {}

    def install(replies):
        messages = FakeMessages(replies)
        holder["messages"] = messages
        module = types.ModuleType("anthropic")
        module.Anthropic = lambda **kw: SimpleNamespace(messages=messages)
        module.transform_schema = lambda schema: {"type": "object", "from": schema.__name__}
        monkeypatch.setitem(sys.modules, "anthropic", module)
        return messages
    return install


def test_claude_call_sends_schema_and_records_usage(fake_anthropic):
    messages = fake_anthropic([('{"ok": true}', "end_turn")])
    usage = Usage("claude-sonnet-5-5")
    answer = claude_call("claude-sonnet-5-5", usage)("system text", "user text", ProseFacts)
    assert answer == '{"ok": true}'
    request = messages.requests[0]
    assert request["model"] == "claude-sonnet-5-5"
    assert request["system"] == "system text"
    assert request["output_config"]["format"]["schema"] == {"type": "object", "from": "ProseFacts"}
    assert "temperature" not in request
    assert (usage.calls, usage.input_tokens, usage.output_tokens) == (1, 3000, 500)
    assert usage.cost_usd == pytest.approx((3000 * 2 + 500 * 10) / 1_000_000)


def test_claude_cut_off_answer_is_an_empty_answer(fake_anthropic):
    fake_anthropic([('{"problems": [', "max_tokens")])
    with pytest.raises(EmptyAnswer, match="max_tokens"):
        claude_call("claude-haiku-5-5")("s", "u", ProseFacts)


def test_ask_retries_after_a_cut_off_claude_answer(fake_anthropic):
    fixture = Path(__file__).parent / "fixtures" / "hartmann_peha_soft_nitrile_fino.json"
    valid = json.dumps(json.loads(fixture.read_text(encoding="utf-8"))["prose"])
    fake_anthropic([("{", "max_tokens"), (valid, "end_turn")])
    usage = Usage("claude-haiku-5-5")
    facts, attempts, _ = llm.ask(claude_call("claude-haiku-5-5", usage), ProseFacts, "s", "u")
    assert attempts == 2
    assert usage.calls == 2  # the failed attempt is paid for too


def test_make_call_picks_provider_by_name(fake_anthropic, monkeypatch):
    fake_anthropic([])
    picked = []
    monkeypatch.setattr(llm, "claude_call", lambda m, u=None: picked.append("claude") or "c")
    monkeypatch.setattr(llm, "ollama_call", lambda m, *a, **k: picked.append("ollama") or "o")
    make_call("claude-sonnet-5-5")
    make_call("gemma4:12b")
    assert picked == ["claude", "ollama"]


def test_usage_cost_local_is_zero_and_unknown_model_is_none():
    local = Usage("gemma4:12b")
    local.add(3000, 500, 20.0)
    assert local.cost_usd == 0.0
    unknown = Usage("claude-future-9")
    unknown.add(10, 10, 1.0)
    assert unknown.cost_usd is None
    assert "cost unknown" in str(unknown)


def test_run_tag_keeps_default_names_and_makes_safe_file_names():
    assert run_tag(llm.DEFAULT_MODEL) == ""
    assert run_tag("claude-sonnet-5-5") == ".claude-sonnet-5-5"
    assert run_tag("qwen3:14b") == ".qwen3-14b"
