# ROADMAP — Long-Term Memory Assistant

A personal assistant with **two-tier memory**:

- **Episodic tier (PostgreSQL)** — raw conversation events, exactly as they happened, plus
  the provenance and audit trail that explains *why* the assistant believes anything.
- **Semantic tier (Chroma)** — extracted facts with importance scores, embedded for
  similarity retrieval. This is the assistant's set of current beliefs.

Around those two stores sit three processes: a **consolidation job** that runs after a
session (extract facts → reconcile against existing beliefs → decay stale ones), a
**retrieval step** that injects relevant memories at conversation start, and a
**memory-inspector UI** that shows what the assistant knows and why it knows it.

## Design decisions

| Decision | Why |
| --- | --- |
| Postgres is the system of record for *events*, *provenance* and *audit*; Chroma is the system of record for *facts + importance* | Matches the brief. Relational data (which events produced a fact, what changed and when) is relational; beliefs need vector search |
| Every mutation to a fact writes an audit row | The inspector's "why" view is only as good as the trail behind it |
| Facts are never hard-deleted — they move to `superseded` or `retired` | Forgetting must be explainable and reversible |
| Embedded PostgreSQL (`pgserver`) when no DSN is configured | Real Postgres 16 with no server, no root, no Docker — so tests and the demo run anywhere |
| Deterministic hash embedder for tests, MiniLM for real use | Tests must be reproducible and keyless; both satisfy the same interface |
| Offline `ScriptedClient` alongside the live Anthropic client | No `ANTHROPIC_API_KEY` on this machine, so the full pipeline has to be verifiable without one |
| Default model `claude-opus-5` with adaptive thinking + structured outputs | Extraction and contradiction adjudication are judgement calls; structured outputs keep them parseable |

## Phases

One commit per phase.

- [x] **Phase 0 — Foundations**
      Repo, venv, pinned dependencies, settings module, roadmap and README skeleton.

- [x] **Phase 1 — Episodic memory (PostgreSQL)**
      Schema + migrations for `sessions`, `events`, `fact_provenance`, `fact_audit`,
      `consolidation_runs`, `retrieval_log`. Connection layer that boots embedded Postgres
      when no DSN is set. `EpisodicStore` (start/end session, append event, read transcript).
      Tests run against a real Postgres instance.

- [ ] **Phase 2 — Semantic memory (Chroma)**
      `Fact` model (text, kind, subject, importance, confidence, status, timestamps,
      access count, decay score). Embedder interface with deterministic hash + MiniLM
      implementations. `SemanticStore`: upsert, similarity search with metadata filters,
      status transitions, reinforcement.

- [ ] **Phase 3 — Model client and fact extraction**
      `ModelClient` protocol; live Anthropic client (`claude-opus-5`, adaptive thinking,
      structured outputs, per-call cost tracking) and a deterministic `ScriptedClient`.
      Extractor that turns a session transcript into scored candidate facts with the
      source event ids they came from.

- [ ] **Phase 4 — Consolidation engine**
      For each candidate: retrieve neighbours, adjudicate `new` / `reinforce` / `update` /
      `contradict`, apply the change, write provenance + audit rows, record a
      `consolidation_run` with statistics.

- [ ] **Phase 5 — Decay and forgetting**
      Time-and-importance decay scoring, reinforcement bumps, retirement sweep with a
      floor that protects pinned and high-importance facts, and a "what gets forgotten
      next" preview.

- [ ] **Phase 6 — Retrieval at conversation start**
      Blended scorer (similarity + importance + recency), always-on core memories, the
      rendered memory block, retrieval logging, and a CLI chat loop that wires
      retrieve → converse → persist → consolidate.

- [ ] **Phase 7 — Memory inspector UI (Streamlit)**
      Four views: fact browser with filters; fact detail with provenance, audit timeline
      and neighbours; episodic transcript browser; consolidation-run and decay dashboard.

- [ ] **Phase 8 — End-to-end demo and docs**
      Keyless multi-session demo that shows a fact being learned, reinforced,
      contradicted and forgotten, then correctly recalled. Final README and polish.
