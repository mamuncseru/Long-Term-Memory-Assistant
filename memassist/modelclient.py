"""Model access for the parts of the pipeline that need judgement.

Two implementations of one protocol:

* `AnthropicClient` — the real thing, using structured outputs so extraction and
  adjudication come back parseable, with per-call cost tracking.
* `ScriptedClient` — deterministic handlers keyed by task name. There is no API
  key on every machine, and memory behaviour needs to be testable, so the whole
  consolidation pipeline runs offline through this.

Callers pass a `task` label with every request. The live client uses it for
logging; the scripted client dispatches on it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Protocol

if TYPE_CHECKING:
    from memassist.config import Settings

#: USD per million tokens, (input, output).
PRICING: dict[str, tuple[float, float]] = {
    "claude-opus-5": (5.0, 25.0),
    "claude-opus-4-8": (5.0, 25.0),
    "claude-sonnet-5": (3.0, 15.0),
    "claude-haiku-4-5": (1.0, 5.0),
}
DEFAULT_PRICING = (5.0, 25.0)

#: Cache reads bill at a tenth of input; cache writes at 1.25x.
CACHE_READ_MULTIPLIER = 0.1
CACHE_WRITE_MULTIPLIER = 1.25


class ModelError(RuntimeError):
    """The model could not be used for this call."""


class ModelRefusal(ModelError):
    """Safety classifiers declined the request."""

    def __init__(self, category: str | None, explanation: str | None) -> None:
        super().__init__(f"model refused the request (category={category}): {explanation}")
        self.category = category
        self.explanation = explanation


@dataclass
class Usage:
    """Cumulative token and cost accounting for one client."""

    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_creation_tokens: int = 0
    cost_usd: float = 0.0

    def record(self, model: str, usage: Any) -> None:
        input_price, output_price = PRICING.get(model, DEFAULT_PRICING)
        plain_input = int(getattr(usage, "input_tokens", 0) or 0)
        output = int(getattr(usage, "output_tokens", 0) or 0)
        cache_read = int(getattr(usage, "cache_read_input_tokens", 0) or 0)
        cache_write = int(getattr(usage, "cache_creation_input_tokens", 0) or 0)

        self.calls += 1
        self.input_tokens += plain_input
        self.output_tokens += output
        self.cache_read_tokens += cache_read
        self.cache_creation_tokens += cache_write
        self.cost_usd += (
            plain_input * input_price
            + cache_read * input_price * CACHE_READ_MULTIPLIER
            + cache_write * input_price * CACHE_WRITE_MULTIPLIER
            + output * output_price
        ) / 1_000_000

    def as_dict(self) -> dict[str, Any]:
        return {
            "calls": self.calls,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cache_read_tokens": self.cache_read_tokens,
            "cache_creation_tokens": self.cache_creation_tokens,
            "cost_usd": round(self.cost_usd, 6),
        }


class ModelClient(Protocol):
    """What the memory pipeline needs from a model."""

    usage: Usage

    def structured(
        self,
        *,
        task: str,
        system: str,
        prompt: str,
        schema: dict[str, Any],
        max_tokens: int = 8000,
    ) -> dict[str, Any]: ...

    def text(
        self,
        *,
        task: str,
        system: str,
        prompt: str,
        history: list[dict[str, Any]] | None = None,
        max_tokens: int = 4000,
    ) -> str: ...


class AnthropicClient:
    """Live client for the Anthropic API.

    Uses adaptive thinking (extraction and contradiction calls are judgement
    calls) and JSON-schema structured outputs so responses parse without
    salvage logic. Server-side fallbacks are on by default: Claude Opus 5's
    safety classifiers can decline a request, and a fallback re-serves it in the
    same call rather than failing the consolidation job.
    """

    def __init__(
        self,
        settings: Settings,
        client: Any | None = None,
        use_fallbacks: bool = True,
    ) -> None:
        self._settings = settings
        self.model = settings.model
        self.effort = settings.effort
        self.usage = Usage()
        self._use_fallbacks = use_fallbacks
        if client is not None:
            self._client = client
        else:
            import anthropic

            self._client = anthropic.Anthropic()

    def _create(self, **kwargs: Any) -> Any:
        if self._use_fallbacks:
            kwargs["betas"] = ["server-side-fallback-2026-07-01"]
            kwargs["fallbacks"] = "default"
            return self._client.beta.messages.create(**kwargs)
        return self._client.messages.create(**kwargs)

    @staticmethod
    def _first_text(response: Any) -> str:
        for block in response.content:
            if block.type == "text":
                return block.text
        raise ModelError("model returned no text block")

    def _check(self, response: Any) -> None:
        # Guard before touching content: on a refusal it is empty or partial.
        if getattr(response, "stop_reason", None) == "refusal":
            details = getattr(response, "stop_details", None)
            raise ModelRefusal(
                getattr(details, "category", None), getattr(details, "explanation", None)
            )

    def structured(
        self,
        *,
        task: str,
        system: str,
        prompt: str,
        schema: dict[str, Any],
        max_tokens: int = 8000,
    ) -> dict[str, Any]:
        response = self._create(
            model=self.model,
            max_tokens=max_tokens,
            system=system,
            thinking={"type": "adaptive"},
            output_config={
                "effort": self.effort,
                "format": {"type": "json_schema", "schema": schema},
            },
            messages=[{"role": "user", "content": prompt}],
        )
        self._check(response)
        self.usage.record(self.model, response.usage)
        payload = self._first_text(response)
        try:
            return json.loads(payload)
        except json.JSONDecodeError as exc:  # pragma: no cover - schema guarantees JSON
            raise ModelError(f"task {task!r} returned unparseable JSON: {payload[:200]}") from exc

    def text(
        self,
        *,
        task: str,
        system: str,
        prompt: str,
        history: list[dict[str, Any]] | None = None,
        max_tokens: int = 4000,
    ) -> str:
        messages = list(history or []) + [{"role": "user", "content": prompt}]
        response = self._create(
            model=self.model,
            max_tokens=max_tokens,
            system=system,
            thinking={"type": "adaptive"},
            output_config={"effort": self.effort},
            messages=messages,
        )
        self._check(response)
        self.usage.record(self.model, response.usage)
        return self._first_text(response)


#: Structured handlers receive the prompt. Text handlers also receive the system
#: prompt, because that is where retrieved memories live and a scripted reply
#: has to be able to use them.
StructuredHandler = Callable[[str], dict[str, Any]]
TextHandler = Callable[[str, str], str]


@dataclass
class ScriptedClient:
    """Deterministic stand-in for the model, dispatching on the task label.

    Handlers are rule-based rather than recorded fixtures, so the offline demo
    works on conversations it has never seen.
    """

    structured_handlers: dict[str, StructuredHandler] = field(default_factory=dict)
    text_handlers: dict[str, TextHandler] = field(default_factory=dict)
    usage: Usage = field(default_factory=Usage)
    calls: list[tuple[str, str]] = field(default_factory=list)

    def structured(
        self,
        *,
        task: str,
        system: str,
        prompt: str,
        schema: dict[str, Any],
        max_tokens: int = 8000,
    ) -> dict[str, Any]:
        self.calls.append((task, prompt))
        self.usage.calls += 1
        handler = self.structured_handlers.get(task)
        if handler is None:
            raise ModelError(f"no scripted handler for structured task {task!r}")
        return handler(prompt)

    def text(
        self,
        *,
        task: str,
        system: str,
        prompt: str,
        history: list[dict[str, Any]] | None = None,
        max_tokens: int = 4000,
    ) -> str:
        self.calls.append((task, prompt))
        self.usage.calls += 1
        handler = self.text_handlers.get(task)
        if handler is None:
            raise ModelError(f"no scripted handler for text task {task!r}")
        return handler(system, prompt)


def build_model_client(settings: Settings) -> ModelClient:
    """The live client when `MEMASSIST_LIVE=1`, otherwise the scripted one."""
    if settings.live:
        return AnthropicClient(settings)

    from memassist.offline import build_scripted_client

    return build_scripted_client()
