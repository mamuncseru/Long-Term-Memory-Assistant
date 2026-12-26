# Storage & embeddings

Long-Term Memory Assistant is designed to work out of the box with zero
infrastructure, while allowing you to swap in an external PostgreSQL server or
choose between local semantic embeddings and deterministic hash embeddings.

---

## PostgreSQL: embedded vs. external

`Database` (`memassist/db.py`) runs the exact same SQL migrations
(`memassist/migrations/001_initial.sql`) in both modes:

### Embedded mode (default)

When `MEMASSIST_PG_DSN` is unset, `pgserver.get_server(pg_data_dir, cleanup_mode=None)`
boots a real PostgreSQL 16 cluster under `<MEMASSIST_DATA_DIR>/pgdata`.
`cleanup_mode=None` keeps the cluster alive between short CLI invocations so
`memassist chat`, `memassist memories`, and the upcoming Streamlit inspector can
share the same server without cold-starting on every command.

In scripts or tests that use temporary directories, call
`memassist.db.shutdown_embedded_servers()` in a `finally:` block to stop any
embedded clusters started by that process.

### External PostgreSQL server

Point `MEMASSIST_PG_DSN` at any reachable PostgreSQL database:

```bash
export MEMASSIST_PG_DSN="postgresql://user:password@localhost:5432/memassist"
.venv/bin/python -m memassist chat
```

`Database.migrate()` tracks applied versions in `schema_migrations` and creates
all six tables idempotently on startup:

- `sessions`
- `events`
- `consolidation_runs`
- `fact_provenance`
- `fact_audit`
- `retrieval_log`

---

## Chroma semantic store

`SemanticStore` (`memassist/semantic.py`) opens a `chromadb.PersistentClient` at
`MEMASSIST_CHROMA_DIR` (`<data>/chroma` by default) and uses a single collection
named `semantic_memory` configured with `{"hnsw:space": "cosine"}`.

Embeddings are always computed explicitly by an `Embedder` and passed to Chroma
(`embedding_function=None`). That guarantees Chroma never silently swaps
embedding models behind the store's back.

All timestamps (`created_at`, `updated_at`, `last_seen_at`) are stored as UTC
epoch floats (`created_ts`, `updated_ts`, `last_seen_ts`) so Chroma metadata
filters can operate on numeric ranges.

---

## Choosing an embedder

Both implementations satisfy the `Embedder` protocol in
`memassist/embeddings.py`:

| Setting | Class | Dimension | Behaviour |
| --- | --- | --- | --- |
| `MEMASSIST_EMBEDDER=minilm` *(default)* | `MiniLMEmbedder` | 384 | Wraps Chroma's bundled `all-MiniLM-L6-v2` ONNX model. Downloads once to the user cache on first use, then runs locally on CPU. Understands paraphrases and semantic similarity. |
| `MEMASSIST_EMBEDDER=hash` | `HashEmbedder` | 256 | Signed feature hashing with `blake2b` over stopword-filtered word tokens, L2-normalized. Deterministic across machines and runs, zero downloads, instant startup. Used by all 241 tests. |

!!! warning "Do not mix embedders in one Chroma directory"
    `MiniLMEmbedder` (384-d) and `HashEmbedder` (256-d) have different vector
    dimensions. Keep separate `MEMASSIST_DATA_DIR` / `MEMASSIST_CHROMA_DIR`
    paths if you switch between them.
