# 03 · Decay, pinning & forgetting

Without forgetting, a memory store fills with one-off details from months ago.
In this tutorial you will create three facts with different importance scores,
pin one of them, preview when unprotected facts will be forgotten, and simulate
a 150-day decay sweep.

---

## Run the walkthrough

```python
import tempfile
from datetime import timedelta
from pathlib import Path

from memassist.assistant import Assistant
from memassist.config import load_settings
from memassist.db import shutdown_embedded_servers
from memassist.decay import DecayEngine
from memassist.models import Fact, utcnow

try:
    with tempfile.TemporaryDirectory() as tmp:
        settings = load_settings(
            data_dir=Path(tmp) / "t3",
            chroma_dir=Path(tmp) / "t3/chroma",
            embedder="hash",
            live=False,
        )
        assistant = Assistant.build(settings)

        now = utcnow()
        f_hobby = Fact.new(
            "The user likes origami", kind="preference", importance=0.40, now=now
        )
        f_project = Fact.new(
            "The user is working on a memory engine", kind="project", importance=0.75, now=now
        )
        f_allergy = Fact.new(
            "The user is allergic to peanuts", kind="constraint", importance=0.95, now=now
        )
        assistant.semantic.add_many([f_hobby, f_project, f_allergy])

        engine = DecayEngine(assistant.semantic, assistant.ledger, settings)
        engine.pin(f_project.id, pinned=True)

        print("Preview at day 0 (after pinning project):")
        for entry in engine.preview(now=now):
            print(
                f"  {entry.days_remaining:6.1f} days left | "
                f"score={entry.decay_score:.3f} | {entry.fact.text}"
            )

        later = now + timedelta(days=150)
        report = engine.sweep(now=later)
        print(
            f"Sweep at day 150: scanned={report.scanned}, "
            f"retired={len(report.retired)}, protected={report.protected}"
        )
        for f in assistant.semantic.list_facts(statuses=None):
            pin_flag = " [pinned]" if f.pinned else ""
            print(
                f"  [{f.status:7s}] decay={f.decay_score:.3f} "
                f"imp={f.importance:.2f}{pin_flag} | {f.text}"
            )
finally:
    shutdown_embedded_servers()
```

### Real output

```text
Preview at day 0 (after pinning project):
    38.2 days left | score=0.400 | The user likes origami
Sweep at day 150: scanned=3, retired=1, protected=2
  [retired] decay=0.009 imp=0.40 | The user likes origami
  [active ] decay=0.047 imp=0.75 [pinned] | The user is working on a memory engine
  [active ] decay=0.087 imp=0.95 | The user is allergic to peanuts
```

---

## Why each fact ended up where it did

With the default `half_life_days = 30.0`, `retire_below = 0.15`, and
`pin_above = 0.85`:

- **Origami (`imp=0.40`)**: effective half-life is $30 \times (0.5 + 0.40) = 27.0$
  days. Solving $0.40 \times 0.5^{\,t/27} = 0.15$ gives **38.2 days** until
  retirement. By day 150 its `decay_score` is `0.009`, so `sweep()` retires it
  and writes a `retire` row to `fact_audit`.
- **Memory engine project (`imp=0.75`, pinned)**: its `decay_score` falls to
  `0.047` (below `0.15`), so it would have been retired — but `engine.pin()`
  protected it. It stays `active` and counts toward `protected=2`.
- **Peanut allergy (`imp=0.95`)**: even unpinned, `importance >= 0.85`
  (`pin_above`) makes it permanently protected. It never appears in `preview()`
  and stays `active` even when `decay_score` falls to `0.087`.

If the user mentions origami again in a future session, consolidation searches
both `active` and `retired` neighbours and **revives** the original fact rather
than creating a duplicate.

---

## Next

Inspect the PostgreSQL provenance and audit tables behind every memory change in
[Tutorial 04 · Provenance & audit trail](provenance-audit.md).
