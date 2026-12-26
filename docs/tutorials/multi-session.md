# 01 · Multi-session conversation & recall

In this tutorial you will wire up an `Assistant` in a temporary directory, hold
an introductory conversation that consolidates into semantic memory, and then
open a second conversation to see how core memories and query-based retrieval
shape the assistant's reply.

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
            data_dir=Path(tmp) / "t1",
            chroma_dir=Path(tmp) / "t1/chroma",
            embedder="hash",
            live=False,
        )
        assistant = Assistant.build(settings)

        # Session 1: converse() runs begin -> say (for each message) -> end (consolidate)
        _, replies1, res1 = assistant.converse(
            [
                "My name is Ada and I live in Lisbon.",
                "I'm allergic to peanuts and I love strong espresso.",
            ],
            title="Introduction",
        )
        print("Session 1 stats:", res1.stats)

        # Session 2: begin() loads core memories; the first say() refreshes with the query
        conv2 = assistant.begin(title="Dinner planning")
        reply2 = assistant.say(conv2, "Where do I live?")
        print("Loaded memories:")
        for m in conv2.memories:
            print(f"  {m.rank}. [{m.score:.3f}] {m.fact.text}  ({m.why})")
        print("Reply:", reply2)
        assistant.end(conv2)
finally:
    shutdown_embedded_servers()
```

### Real output

```text
Session 1 stats: {'candidates': 4, 'new': 4, 'reinforced': 0, 'updated': 0, 'contradicted': 0, 'active_facts': 4, 'decay_scanned': 4, 'decay_retired': 0, 'decay_protected': 0}
Loaded memories:
  1. [0.987] The user is allergic to peanuts  (always included: pinned or high importance)
  2. [0.987] The user's name is Ada  (always included: pinned or high importance)
  3. [0.975] The user lives in Lisbon  (always included: pinned or high importance)
Reply: From what I remember, the user lives in Lisbon.
```

---

## What just happened

1. **`Assistant.build(settings)`** started an embedded PostgreSQL 16 server
   under `t1/pgdata`, applied `001_initial.sql`, created the Chroma
   `semantic_memory` collection, and wired `ScriptedClient`.
2. **Session 1 consolidation** extracted 4 durable facts from the two user
   turns (name `0.95`, location `0.90`, peanut allergy `0.95`, espresso
   preference `0.60`), stored all 4 as `active` in Chroma, and ran the decay
   sweep.
3. **Session 2 recall** automatically included the three high-importance facts
   (`importance >= 0.85`, `MEMASSIST_PIN_ABOVE`) in the 3 core memory slots
   (`DEFAULT_CORE_SLOTS = 3`). Notice the allergy and name are present even
   though the question only asked `"Where do I live?"`.
4. **First-turn reply**: `render_memory_block()` injected those memories into
   `conv2.system_prompt`, and `scripted_chat` answered from the memory sharing
   the most content words with the question.

---

## Next

See how the consolidator handles repeats, refinements, and contradictions in
[Tutorial 02 · Consolidation & contradictions](consolidation.md).
