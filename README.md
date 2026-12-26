# Long-Term Memory Assistant

[![Docs](https://img.shields.io/badge/docs-mamuncseru.github.io-0891b2)](https://mamuncseru.github.io/Long-Term-Memory-Assistant/)
![Status](https://img.shields.io/badge/status-work%20in%20progress-f59e0b)
![Python](https://img.shields.io/badge/python-3.11%2B-3776ab)

A personal assistant that remembers across sessions using two-tier memory:
append-only **episodic** events, provenance, and audit trails in PostgreSQL,
paired with importance-scored **semantic** beliefs embedded in Chroma. After
each conversation a consolidation job extracts facts, adjudicates them against
existing memories (new, reinforce, update, contradict), and decays stale
low-importance facts without ever hard-deleting them.

📖 **Documentation:** <https://mamuncseru.github.io/Long-Term-Memory-Assistant/>

## The question

> How do you give a personal assistant long-term memory that updates cleanly when
> facts change, forgets stale noise without losing safety-critical details, and
> can always explain *why* it believes anything?

A memory system that only appends will hold "the user lives in Lisbon" and "the
user lives in Porto" at the same time. One that overwrites in place cannot answer
where a belief came from. This project separates raw events and relational
history (PostgreSQL) from current beliefs and similarity search (Chroma), so
every belief has provenance, an audit timeline, and a reversible lifecycle.

## What works today

All core memory tiers and the CLI chat loop (Phases 0–6) are implemented and
verified by **241 passing tests** running against a real embedded PostgreSQL 16
cluster and Chroma — with no external server, no Docker daemon, and no API key
required.

| Capability | Implementation |
| --- | --- |
| Episodic tier | PostgreSQL 16 (`pgserver` embedded by default, or external `MEMASSIST_PG_DSN`) |
| Semantic tier | Persistent Chroma collection (`cosine` space) with `MiniLMEmbedder` or deterministic `HashEmbedder` |
| Extraction & adjudication | `AnthropicClient` (`claude-opus-5`, adaptive thinking, JSON-schema structured outputs, cost tracking) or keyless `ScriptedClient` |
| Consolidation | 4-way adjudication (`new` / `reinforce` / `update` / `contradict`), provenance linking, audit logging, run stats |
| Decay & forgetting | Half-life decay scaled by importance, reinforcement, and access; `pin_above` floor and manual pinning; `preview` and `sweep` |
| Retrieval & chat loop | Blended score (`0.55` similarity + `0.25` importance + `0.20` recency), always-on core memories, `retrieval_log`, interactive CLI |

## Quick start

```bash
git clone https://github.com/mamuncseru/Long-Term-Memory-Assistant.git
cd Long-Term-Memory-Assistant
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt

.venv/bin/python -m pytest                   # 241 tests, real Postgres + Chroma, keyless
.venv/bin/python -m memassist chat           # talk; memories load at start, consolidate at end
.venv/bin/python -m memassist memories       # list active beliefs (--all includes retired/superseded)
.venv/bin/python -m memassist recall "..."   # inspect what a message would pull into context
.venv/bin/python -m memassist consolidate    # process sessions that ended without consolidation
.venv/bin/python -m memassist forget         # preview what decay removes next (--run to sweep)
```

Without `MEMASSIST_LIVE=1`, model calls use the deterministic rule-based
`ScriptedClient`. Memory itself — extraction, contradiction handling, decay,
and retrieval — runs through the exact same pipeline either way.

## Configuration

All settings are environment variables with working defaults (`.env` is loaded
without overriding exported variables):

| Variable | Default | Meaning |
| --- | --- | --- |
| `MEMASSIST_DATA_DIR` | `./data` | Root for local state (embedded Postgres cluster, Chroma) |
| `MEMASSIST_PG_DSN` | *(unset)* | Connection string for an existing PostgreSQL server; when unset, embedded PostgreSQL 16 starts under `data/pgdata` |
| `MEMASSIST_CHROMA_DIR` | `<data>/chroma` | Chroma persistence directory |
| `MEMASSIST_EMBEDDER` | `minilm` | `minilm` (local ONNX model) or `hash` (deterministic, offline, used by tests) |
| `MEMASSIST_LIVE` | `0` | `1` routes model calls to the Anthropic API; otherwise uses `ScriptedClient` |
| `ANTHROPIC_API_KEY` | *(unset)* | Required only when `MEMASSIST_LIVE=1` |
| `MEMASSIST_MODEL` | `claude-opus-5` | Model used for extraction, adjudication, and chat |
| `MEMASSIST_EFFORT` | `high` | Effort level for Anthropic adaptive thinking calls |
| `MEMASSIST_HALF_LIFE_DAYS` | `30` | Base half-life for memory decay |
| `MEMASSIST_RETIRE_BELOW` | `0.15` | Decay score under which an unprotected fact is retired |
| `MEMASSIST_PIN_ABOVE` | `0.85` | Importance at or above which a fact is never retired |
| `MEMASSIST_RETRIEVAL_K` | `8` | Maximum memories retrieved into context at conversation start |

## Status

| Phase | State |
| --- | --- |
| 0–2: foundations, episodic memory (PostgreSQL), semantic memory (Chroma) | ✅ Done |
| 3–4: model client, fact extraction, consolidation engine | ✅ Done |
| 5–6: decay & forgetting, conversation-start retrieval & CLI chat loop | ✅ Done |
| 7: memory-inspector UI (Streamlit) | ⏳ Not started |
| 8: multi-session end-to-end demo script & polish | ⏳ Not started |

The full phase plan and design decisions are in [ROADMAP.md](ROADMAP.md).

## Layout

```
memassist/
  config.py          environment-driven Settings loader
  models.py          Session, Event, Fact, ProvenanceEntry, AuditEntry, ConsolidationRun
  db.py              PostgreSQL connection layer, embedded pgserver, SQL migrations
  migrations/        001_initial.sql (6 tables: sessions, events, consolidation_runs,
                     fact_provenance, fact_audit, retrieval_log)
  episodic.py        EpisodicStore (sessions, append-only events, transcript rendering)
  embeddings.py      Embedder protocol, HashEmbedder (256-d), MiniLMEmbedder (384-d)
  semantic.py        SemanticStore on Chroma (upsert, cosine search, status transitions)
  ledger.py          MemoryLedger (provenance, audit timeline, consolidation runs, retrieval log)
  modelclient.py     ModelClient protocol, AnthropicClient (cost tracking), ScriptedClient
  extract.py         CandidateFact extraction + validation + heuristic rules
  consolidate.py     Consolidator (new / reinforce / update / contradict + decay sweep)
  decay.py           DecayEngine (effective half-life, retention, sweep, preview, pin)
  retrieve.py        Retriever (blended scoring, core memories, memory block rendering)
  offline.py         wires ScriptedClient for keyless execution
  assistant.py       Assistant loop (begin / say / end / converse)
  __main__.py        CLI entry point (`python -m memassist`)
tests/               241 tests covering every module against real Postgres + Chroma
docs/                this project's documentation site
```

## Documentation site

```bash
pip install -r requirements-docs.txt
mkdocs serve
```

It deploys to GitHub Pages automatically on every push to `main`.
