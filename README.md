# Long-Term Memory Assistant

A personal assistant that remembers across sessions using two tiers of memory:

- **Episodic** — every raw conversation event, stored in PostgreSQL, alongside the
  provenance and audit trail behind each remembered fact.
- **Semantic** — facts extracted from those conversations, scored by importance and
  embedded in Chroma for similarity retrieval.

After each session a **consolidation job** extracts facts, reconciles them against what
is already known (reinforcing, refining or contradicting), and decays stale low-importance
memories. At the start of a conversation the assistant retrieves relevant memories into
context. A **memory-inspector UI** shows what it knows and why.

Build status and the phase plan live in [ROADMAP.md](ROADMAP.md).

## Setup

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

No PostgreSQL server, Docker daemon or API key is required to run or test the project.

## Using it

```bash
.venv/bin/python -m memassist chat          # talk; memories load at the start, consolidate at the end
.venv/bin/python -m memassist memories      # what it knows (--all includes retired and superseded)
.venv/bin/python -m memassist recall "..."  # what a given message would pull into context
.venv/bin/python -m memassist consolidate   # process sessions that ended without consolidation
.venv/bin/python -m memassist forget        # what decay will remove next (--run to sweep)
```

Without `MEMASSIST_LIVE=1` the assistant's replies come from a deterministic
rule-based stand-in rather than a model. Memory itself — extraction, contradiction
handling, decay and retrieval — runs exactly the same either way.

## Configuration

All settings are environment variables with working defaults.

| Variable | Default | Meaning |
| --- | --- | --- |
| `MEMASSIST_DATA_DIR` | `./data` | Root for local state (embedded Postgres cluster, Chroma) |
| `MEMASSIST_PG_DSN` | *(unset)* | Connection string for an existing PostgreSQL server. When unset, an embedded PostgreSQL 16 instance is started under the data directory |
| `MEMASSIST_CHROMA_DIR` | `<data>/chroma` | Chroma persistence directory |
| `MEMASSIST_EMBEDDER` | `minilm` | `minilm` (local ONNX model) or `hash` (deterministic, offline, used by tests) |
| `MEMASSIST_LIVE` | `0` | `1` routes model calls to the Anthropic API; otherwise a deterministic scripted client is used |
| `ANTHROPIC_API_KEY` | *(unset)* | Required only when `MEMASSIST_LIVE=1` |
| `MEMASSIST_MODEL` | `claude-opus-5` | Model used for extraction and adjudication |
| `MEMASSIST_EFFORT` | `high` | Effort level for model calls |
| `MEMASSIST_HALF_LIFE_DAYS` | `30` | Half-life for memory decay |
| `MEMASSIST_RETIRE_BELOW` | `0.15` | Decay score under which a fact is retired |
| `MEMASSIST_PIN_ABOVE` | `0.85` | Importance at or above which a fact is never retired |
| `MEMASSIST_RETRIEVAL_K` | `8` | Memories retrieved into context at conversation start |

## Tests

```bash
.venv/bin/python -m pytest
```
