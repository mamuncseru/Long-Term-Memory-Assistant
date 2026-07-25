from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from memassist.config import load_settings
from memassist.modelclient import (
    AnthropicClient,
    ModelError,
    ModelRefusal,
    ScriptedClient,
    Usage,
    build_model_client,
)


class FakeMessages:
    """Stands in for `client.beta.messages`, recording the request it was given."""

    def __init__(self, response):
        self.response = response
        self.last_kwargs: dict | None = None

    def create(self, **kwargs):
        self.last_kwargs = kwargs
        return self.response


def make_response(text: str = '{"facts": []}', stop_reason: str = "end_turn", **usage):
    defaults = {
        "input_tokens": 1_000,
        "output_tokens": 500,
        "cache_read_input_tokens": 0,
        "cache_creation_input_tokens": 0,
    }
    defaults.update(usage)
    return SimpleNamespace(
        content=[SimpleNamespace(type="text", text=text)],
        stop_reason=stop_reason,
        stop_details=None,
        usage=SimpleNamespace(**defaults),
    )


def fake_client(response):
    messages = FakeMessages(response)
    return SimpleNamespace(beta=SimpleNamespace(messages=messages), messages=messages), messages


# -- usage accounting -----------------------------------------------------


def test_usage_costs_input_and_output_at_model_rates():
    usage = Usage()

    usage.record("claude-opus-5", SimpleNamespace(input_tokens=1_000_000, output_tokens=0))
    assert usage.cost_usd == pytest.approx(5.0)

    usage.record("claude-opus-5", SimpleNamespace(input_tokens=0, output_tokens=1_000_000))
    assert usage.cost_usd == pytest.approx(30.0)
    assert usage.calls == 2


def test_usage_prices_cache_reads_and_writes_differently():
    usage = Usage()

    usage.record(
        "claude-opus-5",
        SimpleNamespace(
            input_tokens=0,
            output_tokens=0,
            cache_read_input_tokens=1_000_000,
            cache_creation_input_tokens=1_000_000,
        ),
    )

    assert usage.cost_usd == pytest.approx(5.0 * 0.1 + 5.0 * 1.25)
    assert usage.cache_read_tokens == 1_000_000


def test_usage_falls_back_to_default_pricing_for_unknown_models():
    usage = Usage()

    usage.record("some-future-model", SimpleNamespace(input_tokens=1_000_000, output_tokens=0))

    assert usage.cost_usd == pytest.approx(5.0)


def test_usage_as_dict_is_serialisable():
    usage = Usage()
    usage.record("claude-opus-5", SimpleNamespace(input_tokens=10, output_tokens=20))

    assert json.loads(json.dumps(usage.as_dict()))["calls"] == 1


# -- live client request shape -------------------------------------------


def test_structured_call_uses_schema_thinking_and_effort():
    client, messages = fake_client(make_response('{"facts": [{"text": "x"}]}'))
    live = AnthropicClient(load_settings(), client=client)
    schema = {"type": "object", "properties": {}}

    result = live.structured(task="extract_facts", system="sys", prompt="hello", schema=schema)

    assert result == {"facts": [{"text": "x"}]}
    sent = messages.last_kwargs
    assert sent["model"] == "claude-opus-5"
    assert sent["thinking"] == {"type": "adaptive"}
    assert sent["output_config"]["effort"] == "high"
    assert sent["output_config"]["format"] == {"type": "json_schema", "schema": schema}
    assert sent["messages"] == [{"role": "user", "content": "hello"}]
    assert sent["system"] == "sys"


def test_server_side_fallbacks_are_enabled_by_default():
    client, messages = fake_client(make_response())
    live = AnthropicClient(load_settings(), client=client)

    live.structured(task="t", system="s", prompt="p", schema={})

    assert messages.last_kwargs["fallbacks"] == "default"
    assert messages.last_kwargs["betas"] == ["server-side-fallback-2026-07-01"]


def test_fallbacks_can_be_switched_off():
    client, messages = fake_client(make_response())
    live = AnthropicClient(load_settings(), client=client, use_fallbacks=False)

    live.structured(task="t", system="s", prompt="p", schema={})

    assert "fallbacks" not in messages.last_kwargs
    assert "betas" not in messages.last_kwargs


def test_structured_call_records_usage():
    client, _ = fake_client(make_response(input_tokens=2_000_000, output_tokens=0))
    live = AnthropicClient(load_settings(), client=client)

    live.structured(task="t", system="s", prompt="p", schema={})

    assert live.usage.calls == 1
    assert live.usage.input_tokens == 2_000_000
    assert live.usage.cost_usd == pytest.approx(10.0)


def test_text_call_includes_history():
    client, messages = fake_client(make_response("sure thing"))
    live = AnthropicClient(load_settings(), client=client)
    history = [{"role": "user", "content": "earlier"}, {"role": "assistant", "content": "ok"}]

    reply = live.text(task="chat", system="s", prompt="now", history=history)

    assert reply == "sure thing"
    assert messages.last_kwargs["messages"] == history + [{"role": "user", "content": "now"}]
    assert "format" not in messages.last_kwargs["output_config"]


def test_refusal_is_raised_before_content_is_read():
    """Opus 5 classifiers return HTTP 200 with an empty or partial body."""
    response = SimpleNamespace(
        content=[],
        stop_reason="refusal",
        stop_details=SimpleNamespace(category="cyber", explanation="declined"),
        usage=SimpleNamespace(input_tokens=1, output_tokens=0),
    )
    client, _ = fake_client(response)
    live = AnthropicClient(load_settings(), client=client)

    with pytest.raises(ModelRefusal) as excinfo:
        live.structured(task="t", system="s", prompt="p", schema={})

    assert excinfo.value.category == "cyber"


def test_missing_text_block_is_an_error():
    response = SimpleNamespace(
        content=[SimpleNamespace(type="thinking", thinking="hmm")],
        stop_reason="end_turn",
        stop_details=None,
        usage=SimpleNamespace(input_tokens=1, output_tokens=1),
    )
    client, _ = fake_client(response)
    live = AnthropicClient(load_settings(), client=client)

    with pytest.raises(ModelError, match="no text block"):
        live.structured(task="t", system="s", prompt="p", schema={})


# -- scripted client ------------------------------------------------------


def test_scripted_client_dispatches_on_task():
    scripted = ScriptedClient(
        structured_handlers={"extract_facts": lambda prompt: {"facts": [{"text": prompt}]}},
        # Text handlers also see the system prompt — that is where memory lives.
        text_handlers={"chat": lambda system, prompt: f"echo: {prompt} ({system})"},
    )

    assert scripted.structured(
        task="extract_facts", system="", prompt="hi", schema={}
    ) == {"facts": [{"text": "hi"}]}
    assert scripted.text(task="chat", system="sys", prompt="hi") == "echo: hi (sys)"
    assert scripted.calls == [("extract_facts", "hi"), ("chat", "hi")]
    assert scripted.usage.calls == 2


def test_scripted_client_rejects_unknown_tasks():
    scripted = ScriptedClient()

    with pytest.raises(ModelError, match="no scripted handler"):
        scripted.structured(task="mystery", system="", prompt="", schema={})

    with pytest.raises(ModelError, match="no scripted handler"):
        scripted.text(task="mystery", system="", prompt="")


def test_build_model_client_follows_the_live_flag(monkeypatch: pytest.MonkeyPatch):
    assert isinstance(build_model_client(load_settings()), ScriptedClient)

    monkeypatch.setenv("MEMASSIST_LIVE", "1")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    assert isinstance(build_model_client(load_settings()), AnthropicClient)
