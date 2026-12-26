# Roadmap

The project is built one phase per commit. The full design-decision table and
phase plan live in
[`ROADMAP.md`](https://github.com/mamuncseru/Long-Term-Memory-Assistant/blob/main/ROADMAP.md)
in the repository.

!!! warning "Work in progress"
    Phases 0–6 are complete and covered by 241 passing tests. Phases 7 and 8
    (the Streamlit memory-inspector UI and the standalone multi-session demo
    script) are not yet built.

| Phase | Scope | Status |
| --- | --- | --- |
| 0 — Foundations | Repo layout, pinned dependencies, environment-driven `Settings`, roadmap and README skeleton | ✅ Done |
| 1 — Episodic memory (PostgreSQL) | `001_initial.sql` (6 tables), embedded `pgserver` + external DSN support, `EpisodicStore` | ✅ Done |
| 2 — Semantic memory (Chroma) | `Fact` model, `HashEmbedder` + `MiniLMEmbedder`, `SemanticStore` (upsert, cosine search, status transitions) | ✅ Done |
| 3 — Model client & extraction | `ModelClient` protocol, `AnthropicClient` (adaptive thinking, structured outputs, cost tracking), `ScriptedClient`, `extract_facts` | ✅ Done |
| 4 — Consolidation engine | Neighbour search (`active` + `retired`), 4-way adjudication (`new` / `reinforce` / `update` / `contradict`), `MemoryLedger` provenance & audit | ✅ Done |
| 5 — Decay & forgetting | Effective half-life, `retention`, `decay_score`, `pin_above` protection, manual `pin`, `preview` & `sweep` | ✅ Done |
| 6 — Retrieval & chat loop | Blended scorer (`0.55` sim / `0.25` imp / `0.20` recency), core slots, `render_memory_block`, `retrieval_log`, `Assistant`, CLI | ✅ Done |
| 7 — Memory-inspector UI (Streamlit) | Four views: fact browser with filters; fact detail with provenance, audit timeline & neighbours; episodic transcript browser; consolidation & decay dashboard | ⏳ Not started |
| 8 — End-to-end demo & polish | Keyless multi-session demo showing learn → reinforce → contradict → forget → recall, final polish | ⏳ Not started |

## Key design decisions

| Decision | Rationale |
| --- | --- |
| PostgreSQL for events, provenance & audit; Chroma for facts & embeddings | Relational history (which turns produced a fact, what changed and when) belongs in SQL; beliefs need vector similarity search |
| Every mutation writes an audit row | The inspector's "why" view is only as trustworthy as the trail behind it |
| No hard deletes — facts move to `superseded` or `retired` | Forgetting and corrections remain explainable and reversible |
| Embedded PostgreSQL (`pgserver`) when `MEMASSIST_PG_DSN` is unset | Real Postgres 16 with no server install, no root, and no Docker — tests exercise production SQL |
| `HashEmbedder` for tests, `MiniLMEmbedder` for real use | Tests stay deterministic and keyless behind the same `Embedder` protocol |
| Offline `ScriptedClient` alongside `AnthropicClient` | The entire consolidation, decay, and retrieval pipeline stays verifiable without an `ANTHROPIC_API_KEY` |
