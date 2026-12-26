# Getting Started

This page takes you from a fresh clone to running the test suite and talking to
the assistant across sessions. No PostgreSQL server, Docker daemon, or API key
is required.

!!! warning "Work in progress"
    Phases 0–6 (episodic storage, semantic storage, model client and extraction,
    consolidation engine, decay and forgetting, retrieval and CLI chat loop) are
    complete and verified by 241 passing tests. The Streamlit memory-inspector
    UI (Phase 7) and standalone end-to-end demo script (Phase 8) are still to
    come. See the [roadmap](roadmap.md).

---

## Requirements

- **Python 3.11 or later** (`pyproject.toml` sets `requires-python = ">=3.11"`).
- Dependencies in `requirements.txt`: `anthropic`, `chromadb`, `psycopg[binary]`,
  `pgserver`, `streamlit`, `python-dotenv`, and `pytest`.

`pgserver` ships embedded PostgreSQL 16 binaries, so the assistant runs real
PostgreSQL locally under `./data/pgdata` unless you point `MEMASSIST_PG_DSN` at
an existing server.

## Install

```bash
git clone https://github.com/mamuncseru/Long-Term-Memory-Assistant.git
cd Long-Term-Memory-Assistant

python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

---

## Step 1: Run the test suite

```bash
.venv/bin/python -m pytest
```

You should see **241 passed** (typically ~40 seconds on CPU). Every test runs
against a throwaway database on a shared embedded PostgreSQL 16 cluster and a
temporary Chroma directory with `MEMASSIST_EMBEDDER=hash` and no
`ANTHROPIC_API_KEY`.

What the suite verifies:

- `tests/test_config.py` — environment parsing, `.env` precedence, validation.
- `tests/test_db.py` and `tests/test_episodic.py` — SQL migrations, sessions,
  append-only events, transcript rendering, consolidation queue.
- `tests/test_embeddings.py` and `tests/test_semantic.py` — `HashEmbedder`,
  Chroma cosine search, metadata filters, status transitions, access counts.
- `tests/test_ledger.py` — provenance deduplication, audit timeline, retrieval
  logging, consolidation run records.
- `tests/test_modelclient.py` and `tests/test_extract.py` — `AnthropicClient`
  usage/cost accounting and refusal handling, `ScriptedClient`, candidate
  normalization, heuristic extraction rules.
- `tests/test_consolidate.py` — `new`, `reinforce`, `update`, `contradict`,
  revival of retired facts, error handling on failed runs.
- `tests/test_decay.py` — half-life scaling, retention, `pin_above` protection,
  manual pinning, `preview` and `sweep`.
- `tests/test_retrieve.py` and `tests/test_assistant.py` — blended scoring,
  always-on core memories, first-turn refresh, full conversation lifecycle.

## Step 2: Chat with the assistant

```bash
.venv/bin/python -m memassist chat
```

By default `MEMASSIST_LIVE=0`, so the assistant runs through `ScriptedClient`:
it uses rule-based extraction, rule-based adjudication, and a reply handler that
answers from the retrieved memory block. On the first run, `MEMASSIST_EMBEDDER`
defaults to `minilm` (which downloads Chroma's bundled `all-MiniLM-L6-v2` ONNX
model once to your local cache). To run completely offline without downloading
MiniLM, set `MEMASSIST_EMBEDDER=hash`:

```bash
MEMASSIST_EMBEDDER=hash .venv/bin/python -m memassist chat
```

Inside the chat loop:

- Type any message and press Enter.
- Type `/memories` to print the rendered memory block currently in the system
  prompt.
- Type `/quit` or `/exit` (or `Ctrl+D`) to end the session and run
  consolidation.

## Step 3: Inspect stored memories and decay

After ending a session, inspect what the assistant learned:

```bash
.venv/bin/python -m memassist memories          # active beliefs, sorted by importance
.venv/bin/python -m memassist memories --all    # include superseded and retired beliefs
.venv/bin/python -m memassist recall "Where do I live?"
.venv/bin/python -m memassist consolidate       # drain any unconsolidated sessions
.venv/bin/python -m memassist forget            # preview which facts decay first
.venv/bin/python -m memassist forget --run      # retire facts below MEMASSIST_RETIRE_BELOW
```

---

## What next

- Follow the full data flow in the [End-to-End Guide](end-to-end.md).
- Read [Concepts](concepts.md) for the two-tier architecture, formulas, and
  lifecycle rules.
- Try the four runnable [Tutorials](tutorials/index.md).
- Configure live Anthropic API mode in [Configuration & live mode](guides/configuration.md).
