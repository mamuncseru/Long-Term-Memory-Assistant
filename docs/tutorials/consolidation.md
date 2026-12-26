# 02 · Consolidation & contradictions

An append-only vector store accumulates stale and conflicting statements. In
this tutorial you will run three consecutive sessions to trigger all four
adjudication outcomes — `new`, `reinforce`, `update`, and `contradict` — and
inspect the resulting Chroma records.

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
            data_dir=Path(tmp) / "t2",
            chroma_dir=Path(tmp) / "t2/chroma",
            embedder="hash",
            live=False,
        )
        assistant = Assistant.build(settings)

        _, _, r1 = assistant.converse(["I live in Lisbon. I like jazz."], title="S1")
        print("S1:", [(d.action, d.candidate.text) for d in r1.decisions])

        _, _, r2 = assistant.converse(
            ["I live in Lisbon. I like jazz and funk."], title="S2"
        )
        print("S2:", [(d.action, d.candidate.text, d.reason) for d in r2.decisions])

        _, _, r3 = assistant.converse(["I just moved to Porto."], title="S3")
        print("S3:", [(d.action, d.candidate.text, d.reason) for d in r3.decisions])

        print("All stored facts:")
        for f in assistant.semantic.list_facts(statuses=None):
            print(
                f"  [{f.status:10s}] imp={f.importance:.2f} "
                f"reinf={f.reinforcement_count} | {f.text}"
            )
finally:
    shutdown_embedded_servers()
```

### Real output

```text
S1: [('new', 'The user lives in Lisbon'), ('new', 'The user likes jazz')]
S2: [('reinforce', 'The user lives in Lisbon', 'The conversation repeated a memory already held.'), ('update', 'The user likes jazz and funk', 'One statement is a more detailed version of the other.')]
S3: [('contradict', 'The user lives in Porto', 'Both describe the same single-valued attribute with different values.')]
All stored facts:
  [superseded] imp=0.93 reinf=1 | The user lives in Lisbon
  [active    ] imp=0.60 reinf=0 | The user likes jazz and funk
  [active    ] imp=0.93 reinf=0 | The user lives in Porto
```

---

## Reading the four transitions

- **Session 1 (`new`)**: memory is empty, so both candidates are stored as
  `active` facts (`imp=0.90` for location, `imp=0.60` for preference).
- **Session 2 (`reinforce` and `update`)**:
  - Repeating `"I live in Lisbon"` triggers `reinforce`. Importance rises from
    `0.90` to $0.90 + (1.0 - 0.90) \times 0.25 = 0.925$ (printed as `0.93`),
    and `reinforcement_count` increments to `1`.
  - Extending `"I like jazz"` to `"I like jazz and funk"` triggers `update`:
    the existing fact is updated in place and re-embedded in Chroma.
- **Session 3 (`contradict`)**:
  - `"I just moved to Porto"` extracts `"The user lives in Porto"` (`kind="identity"`).
  - Because `identity` is single-valued, the adjudicator chooses `contradict`.
  - `"The user lives in Lisbon"` is **not deleted** — it moves to
    `status="superseded"` with `superseded_by` pointing to the new Porto fact.
  - `"The user lives in Porto"` inherits the old fact's higher importance
    (`0.93`) so the correction carries the same weight as the belief it
    replaced.

---

## Next

See how unused memories fade over time and how pinning protects important facts
in [Tutorial 03 · Decay, pinning & forgetting](decay-forgetting.md).
