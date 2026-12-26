# Configuration & live mode

Every runtime setting is an environment variable with a working default, parsed
by `load_settings()` in `memassist/config.py`. A `.env` file in the current
working directory is loaded via `python-dotenv` with `override=False`, so
variables exported in your shell always take precedence.

---

## Environment variables

| Variable | Default | Validation / Notes |
| --- | --- | --- |
| `MEMASSIST_DATA_DIR` | `./data` | Root directory for local state (`pgdata/` and default `chroma/`) |
| `MEMASSIST_PG_DSN` | *(unset)* | PostgreSQL connection URI; when unset, embedded PostgreSQL 16 starts under `<data>/pgdata` |
| `MEMASSIST_CHROMA_DIR` | `<data>/chroma` | Chroma persistence directory |
| `MEMASSIST_EMBEDDER` | `minilm` | Must be `minilm` or `hash` |
| `MEMASSIST_LIVE` | `0` | Truthy values: `1`, `true`, `yes`, `on` (case-insensitive) |
| `ANTHROPIC_API_KEY` | *(unset)* | Read by `anthropic.Anthropic()` when `MEMASSIST_LIVE=1` |
| `MEMASSIST_MODEL` | `claude-opus-5` | Model name passed to Anthropic Messages API |
| `MEMASSIST_EFFORT` | `high` | Adaptive thinking effort level (`output_config.effort`) |
| `MEMASSIST_HALF_LIFE_DAYS` | `30` | Must be `> 0`; base decay half-life in days |
| `MEMASSIST_RETIRE_BELOW` | `0.15` | Decay score threshold below which unprotected facts retire |
| `MEMASSIST_PIN_ABOVE` | `0.85` | Importance floor at or above which facts are permanently protected |
| `MEMASSIST_RETRIEVAL_K` | `8` | Must be `> 0`; max memories loaded at conversation start |

You can also override any field programmatically without touching the
environment:

```python
from pathlib import Path
from memassist.config import load_settings

settings = load_settings(
    data_dir=Path("/tmp/my_mem"),
    embedder="hash",
    half_life_days=45.0,
)
```

---

## Enabling live Anthropic mode

By default `MEMASSIST_LIVE=0` routes all model calls to `ScriptedClient`. To
switch to the Anthropic API:

```bash
export ANTHROPIC_API_KEY="your-key-here"
export MEMASSIST_LIVE=1
.venv/bin/python -m memassist chat
```

*(Never commit `.env` or API keys to git — `.env` is already listed in
`.gitignore`.)*

### How `AnthropicClient` calls the API

Defined in `memassist/modelclient.py`:

- **Adaptive thinking**: every `structured()` and `text()` call passes
  `thinking={"type": "adaptive"}` and `output_config={"effort": settings.effort}`.
- **JSON-schema structured outputs**: `extract_facts` and `adjudicate_fact`
  pass `output_config["format"] = {"type": "json_schema", "schema": ...}` so
  responses parse directly with `json.loads()` without markdown-fence salvage.
- **Server-side fallbacks**: enabled by default (`use_fallbacks=True`), sending
  `betas=["server-side-fallback-2026-07-01"]` and `fallbacks="default"` via
  `client.beta.messages.create()`.
- **Refusal handling**: checks `response.stop_reason == "refusal"` before
  reading content blocks and raises `ModelRefusal(category, explanation)`.
- **Per-call cost tracking**: `client.usage` (`Usage`) accumulates `calls`,
  `input_tokens`, `output_tokens`, `cache_read_tokens`, `cache_creation_tokens`,
  and `cost_usd` (with `0.1x` input pricing for cache reads and `1.25x` for
  cache writes).

Built-in pricing table (`PRICING` in `memassist/modelclient.py`):

| Model | Input ($/MTok) | Output ($/MTok) |
| --- | --- | --- |
| `claude-opus-5` | 5.0 | 25.0 |
| `claude-opus-4-8` | 5.0 | 25.0 |
| `claude-sonnet-5` | 3.0 | 15.0 |
| `claude-haiku-4-5` | 1.0 | 5.0 |
| *(unknown model fallback)* | 5.0 | 25.0 |
