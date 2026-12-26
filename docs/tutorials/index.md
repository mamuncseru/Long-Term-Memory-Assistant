# Tutorials

Each tutorial is a short, self-contained Python walkthrough that runs locally on
CPU using the embedded PostgreSQL 16 cluster (`pgserver`), local Chroma,
`HashEmbedder`, and `ScriptedClient`. No external server and no API key are
required.

All examples run from the repository root with `.venv/bin/python` and clean up
their embedded PostgreSQL process via `shutdown_embedded_servers()`.

| # | Tutorial | What you will do | Time |
| --- | --- | --- | --- |
| 01 | [Multi-session conversation & recall](multi-session.md) | Run two sessions through `Assistant`, consolidate facts after session 1, and inspect core and query-matched recall at session 2 | 10 min |
| 02 | [Consolidation & contradictions](consolidation.md) | Walk beliefs through `new`, `reinforce`, `update`, and `contradict` across three sessions and inspect superseded facts | 15 min |
| 03 | [Decay, pinning & forgetting](decay-forgetting.md) | Preview days until forgotten, pin an active project, and simulate a 150-day decay sweep | 10 min |
| 04 | [Provenance & audit trail](provenance-audit.md) | Query `MemoryLedger` to trace a belief back to exact conversation turns and its full audit timeline | 10 min |
