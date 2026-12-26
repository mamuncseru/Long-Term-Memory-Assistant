# CLI reference

The package exposes its command-line interface via `python -m memassist`
(`memassist/__main__.py`). All commands read configuration from environment
variables (or `.env`) and automatically create `data_dir`, `chroma_dir`, and
apply pending PostgreSQL migrations.

---

## `chat`

Start an interactive conversation. Core memories load at startup, the first user
turn refreshes retrieval for that topic, every turn is appended to PostgreSQL
`events`, and exiting runs consolidation.

```bash
.venv/bin/python -m memassist chat [--user USER] [--title TITLE]
```

| Flag | Default | Meaning |
| --- | --- | --- |
| `--user` | `default` | User identifier stored on `sessions.user_id` |
| `--title` | *(none)* | Optional human-readable session title |

In-session commands:

- `/memories` — print the rendered memory block currently injected into the
  system prompt.
- `/quit` or `/exit` (or `Ctrl+D`) — end the session, run consolidation, and
  print the consolidation `stats` dictionary.

---

## `memories`

List facts currently stored in Chroma, sorted by importance descending.

```bash
.venv/bin/python -m memassist memories [--all]
```

| Flag | Meaning |
| --- | --- |
| `--all` | Include `superseded` and `retired` facts alongside `active` facts |

Each line prints `[importance] text — kind, seen Nx`, with a pin marker for
pinned facts and `(superseded)` / `(retired)` for inactive facts.

---

## `recall`

Dry-run `Retriever.retrieve(query)` and print the exact memory block that would
be injected into the system prompt for a given message, without writing to
`retrieval_log` or incrementing `access_count`.

```bash
.venv/bin/python -m memassist recall "Where do I live?"
```

---

## `consolidate`

Drain the queue of sessions that ended (`ended_at IS NOT NULL`) without being
consolidated (`consolidated_at IS NULL`) — useful if a session was interrupted
or closed with `consolidate=False`.

```bash
.venv/bin/python -m memassist consolidate
```

Prints `<session_id>: <stats>` for each consolidated session, or
`nothing pending`.

---

## `forget`

Preview which active, unprotected memories will decay below
`MEMASSIST_RETIRE_BELOW` next, or execute the decay sweep.

```bash
.venv/bin/python -m memassist forget [--horizon DAYS] [--run]
```

| Flag | Meaning |
| --- | --- |
| `--horizon DAYS` | Only show facts due to be forgotten within the next `DAYS` days |
| `--run` | Run `DecayEngine.sweep()` and retire faded unprotected facts |
