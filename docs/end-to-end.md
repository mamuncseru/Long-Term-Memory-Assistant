# End-to-End Guide

Every conversation passes through four stages: **retrieve** at conversation
start, **converse & record** into episodic memory, **extract & adjudicate**
into semantic memory, and **decay** stale beliefs. Both the live Anthropic path
and the keyless offline path execute the exact same pipeline.

```mermaid
flowchart LR
  A["Assistant.begin()<br/>Start Postgres session"] --> B["Retriever.for_conversation()<br/>Core + blended recall"]
  B --> C["Assistant.say()<br/>Append turns to events"]
  C --> D["Assistant.end()<br/>Close session"]
  D --> E["extract_facts()<br/>Transcript → CandidateFacts"]
  E --> F["Consolidator.adjudicate()<br/>new / reinforce / update / contradict"]
  F --> G["SemanticStore + MemoryLedger<br/>Chroma upsert + provenance & audit"]
  G --> H["DecayEngine.sweep()<br/>Rescore & retire stale facts"]
```

| Stage | Module / Entry Point | Reads From | Writes To |
| --- | --- | --- | --- |
| Open session | `memassist/assistant.py` (`Assistant.begin`) | — | Postgres `sessions` |
| Start-of-chat recall | `memassist/retrieve.py` (`Retriever.for_conversation`) | Chroma `semantic_memory` | Chroma (`access_count`), Postgres `retrieval_log` |
| Conversation turns | `memassist/assistant.py` (`Assistant.say`) | Postgres `events`, `ModelClient.text` | Postgres `events` |
| Fact extraction | `memassist/extract.py` (`extract_facts`) | Rendered transcript, `ModelClient.structured` | In-memory `CandidateFact` list |
| Reconciliation | `memassist/consolidate.py` (`Consolidator.consolidate_candidate`) | Chroma neighbours (`active` + `retired`), `ModelClient.structured` | Chroma `semantic_memory`, Postgres `fact_provenance` & `fact_audit` |
| Decay sweep | `memassist/decay.py` (`DecayEngine.sweep`) | Chroma (`active` facts) | Chroma (`decay_score`, `status='retired'`), Postgres `fact_audit` |
| Run bookkeeping | `memassist/ledger.py` (`MemoryLedger`) | — | Postgres `consolidation_runs`, `sessions.consolidated_at` |

---

## 1. Opening a conversation and loading memories

`Assistant.begin(user_id="default", title=None, opening=None)` creates a row in
PostgreSQL `sessions` and calls `Retriever.for_conversation()`.

- If an `opening` string is passed, the retriever immediately loads up to 3
  **core memories** (pinned or `importance >= pin_above`) plus query-matched
  active memories up to `retrieval_k` (default 8).
- If no `opening` string is passed (as in `memassist chat`), only core memories
  are loaded at `begin()`. On the very first call to `Assistant.say()`, the
  assistant calls `refresh_memories(conversation, message)` so the user's first
  message sharpens retrieval before the model replies.

Every retrieved memory increments `access_count` on its Chroma record (without
touching `last_seen_at`) and writes a row to PostgreSQL `retrieval_log` with its
query, score, and rank.

## 2. Conversing and recording episodically

`Assistant.say(conversation, message)` performs three steps:

1. Appends the user turn to `events` with the next per-session `seq`.
2. Calls `ModelClient.text(task="chat", system=conversation.system_prompt, prompt=message, history=history)`.
   The system prompt combines `BASE_SYSTEM` with `render_memory_block(memories)`.
3. Appends the assistant reply to `events`.

Nothing in the episodic tier is edited or summarized. Every turn stays verbatim
so later provenance links can cite the exact `event_id`.

## 3. Extracting candidate facts

When `Assistant.end(conversation)` runs (or later via `memassist consolidate`),
`Consolidator.consolidate_session()` opens a `consolidation_runs` row and
renders the transcript as:

```text
[1] user: My name is Ada and I live in Lisbon.
[2] assistant: Noted.
```

`extract_facts()` sends this transcript to `ModelClient.structured(task="extract_facts", ...)`
with `EXTRACTION_SCHEMA`, then runs `normalize_candidates()` to:

- Drop empty texts and case-insensitive duplicates.
- Clamp `importance` and `confidence` into `[0.0, 1.0]`.
- Replace unknown `kind` values with `"other"`.
- Drop any `source_event_ids` not present in the actual session transcript.
- Cap the list at `max_facts` (default 12).

## 4. Adjudicating against existing beliefs

For each `CandidateFact`, `Consolidator.consolidate_candidate()` searches Chroma
for the top `neighbour_k` (default 5) similar facts with status `active` or
`retired`. (`superseded` facts are excluded — once corrected, they stay
corrected.)

`ModelClient.structured(task="adjudicate_fact", ...)` chooses one of four
actions:

| Action | Effect on Chroma | Effect on Postgres |
| --- | --- | --- |
| `new` | Inserts a new `active` `Fact` | `fact_provenance` + `fact_audit` (`create`) |
| `reinforce` | Boosts `importance` by 25% of remaining headroom, increments `reinforcement_count`, resets `last_seen_at`, revives if `retired` | `fact_provenance` + `fact_audit` (`reinforce`) |
| `update` | Replaces text with `merged_text` (re-embedding if changed), keeps max importance/confidence, revives if `retired` | `fact_provenance` + `fact_audit` (`update`) |
| `contradict` | Inserts a new `Fact` inheriting `max(candidate.importance, target.importance)`; marks old fact `superseded` with `superseded_by=new.id` | `fact_provenance` + two `fact_audit` rows (`contradict` on new, `supersede` on old) |

If the model returns an invalid action or names a `target_fact_id` that was not
in the offered neighbours, the consolidator falls back safely to `new` rather
than mutating the wrong memory.

## 5. Sweeping stale memories

At the end of `consolidate_session()` (when `decay=True`, the default),
`DecayEngine.sweep()` runs **after** reconciliation — so anything mentioned in
the session that just ended is fresh when the sweep evaluates it.

Every `active` fact has its `decay_score` updated. Any unprotected fact whose
score drops below `retire_below` (default `0.15`) moves to `status="retired"`
with a `retire` row in `fact_audit`. Pinned facts and facts with
`importance >= pin_above` (default `0.85`) are counted as `protected` and stay
`active`.

Finally, `consolidation_runs` is marked `ok` with the summary `stats` dict, and
`sessions.consolidated_at` is stamped. If any error occurs mid-run, the run is
marked `failed` with the error message and the session remains pending for
`memassist consolidate`.
