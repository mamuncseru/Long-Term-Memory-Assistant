# 04 · Provenance & audit trail

Every belief in Chroma has a relational paper trail in PostgreSQL managed by
`MemoryLedger` (`memassist/ledger.py`). In this tutorial you will replay the
Lisbon → Porto relocation from Tutorial 02 and query `provenance_for()` and
`audit_for()` to answer *"why do you think that?"* and *"what happened to the
old belief?"*.

---

## Run the walkthrough

```python
import tempfile
from pathlib import Path

from memassist.assistant import Assistant
from memassist.config import load_settings
from memassist.db import shutdown_embedded_servers

try:
    with tempfile.TemporaryDirectory() as tmp:
        settings = load_settings(
            data_dir=Path(tmp) / "t4",
            chroma_dir=Path(tmp) / "t4/chroma",
            embedder="hash",
            live=False,
        )
        assistant = Assistant.build(settings)

        assistant.converse(["I live in Lisbon. I like jazz."], title="S1")
        assistant.converse(["I live in Lisbon. I like jazz and funk."], title="S2")
        assistant.converse(["I just moved to Porto."], title="S3")

        for f in assistant.semantic.list_facts(statuses=None):
            if "Lisbon" in f.text or "Porto" in f.text:
                print(f"Fact ({f.status}): {f.text}")
                for p in assistant.ledger.provenance_for(f.id):
                    print(f"  provenance event={p.event_id}: {p.snippet!r}")
                for au in assistant.ledger.audit_for(f.id):
                    print(f"  audit action={au.action}: {au.reason}")
finally:
    shutdown_embedded_servers()
```

### Real output

```text
Fact (superseded): The user lives in Lisbon
  provenance event=1: 'I live in Lisbon. I like jazz.'
  provenance event=3: 'I live in Lisbon. I like jazz and funk.'
  audit action=create: Memory holds nothing similar.
  audit action=reinforce: The conversation repeated a memory already held.
  audit action=supersede: Replaced by be3e550785a646d9a3267d72d93d54ae: Both describe the same single-valued attribute with different values.
Fact (active): The user lives in Porto
  provenance event=5: 'I just moved to Porto.'
  audit action=contradict: Both describe the same single-valued attribute with different values.
```

*(The replacement fact ID `be3e550785a646d9a3267d72d93d54ae` is a fresh UUID hex
per run.)*

---

## What `MemoryLedger` tracks

Beyond `provenance_for(fact_id)` and `audit_for(fact_id)`, `MemoryLedger`
provides the queries that will back the Phase 7 Streamlit inspector:

- **`recent_runs(limit=20)`** and **`audit_for_run(run_id)`** — inspect every
  consolidation pass and every fact mutation it made.
- **`retrievals_for(fact_id)`** and **`retrievals_for_session(session_id)`** —
  see which conversations pulled a fact into context, for which query, and at
  what blended score and rank.
- **`facts_touched_in_session(session_id)`** — list every fact created or
  modified by a given conversation.

Each `AuditEntry` also stores JSONB `before` and `after` snapshots (text, kind,
importance, confidence, status, decay score, reinforcement count) so the full
state transition is preserved in PostgreSQL.
