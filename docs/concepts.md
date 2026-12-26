# Concepts

This page explains the data model, the scoring formulas behind decay and
retrieval, and the design boundaries that keep the two memory tiers consistent.

---

## Two-tier memory architecture

Long-Term Memory Assistant splits memory into two stores with distinct
responsibilities:

| Tier | Store | System of record for | Mutation model |
| --- | --- | --- | --- |
| **Episodic** | PostgreSQL 16 | Raw conversation `sessions` and `events`, `fact_provenance`, `fact_audit`, `consolidation_runs`, `retrieval_log` | Append-only events and audit history |
| **Semantic** | Chroma (`semantic_memory`, cosine space) | Current `Fact` documents, embeddings, `importance`, `confidence`, `status`, `decay_score`, `pinned`, `access_count`, `reinforcement_count` | State transitions (`active` → `superseded` / `retired`) |

`fact_id` in PostgreSQL (`fact_provenance`, `fact_audit`, `retrieval_log`) is a
Chroma document ID (`uuid4().hex`) and is deliberately **not** a SQL foreign key
because the two tiers are separate stores.

---

## Fact model and lifecycle

Every semantic belief is a `Fact` (`memassist/models.py`) with:

- **`kind`**: one of 8 types — `identity`, `preference`, `project`,
  `relationship`, `routine`, `constraint`, `event`, `other`.
- **`subject`**: who or what the fact is about (e.g. `"user"`,
  `"user.daughter"`).
- **`importance`** and **`confidence`**: floats in `[0.0, 1.0]`.
- **`status`**: one of `active`, `superseded`, `retired`.

Facts are **never hard-deleted**:

```mermaid
stateDiagram-v2
  [*] --> active: create / contradict
  active --> active: reinforce / update / pin
  active --> superseded: contradict (replaced by newer fact)
  active --> retired: decay_score < retire_below
  retired --> active: reinforce / update (revived)
```

Notice the asymmetry between `retired` and `superseded`:

- **Retired** facts faded from disuse. Consolidation searches both `active` and
  `retired` neighbours, so if the user mentions a forgotten fact again, the
  original fact is **revived** instead of duplicated.
- **Superseded** facts were explicitly contradicted (e.g. the user moved from
  Lisbon to Porto). They are excluded from consolidation neighbour search and
  stay `superseded`, preserving the correction chain via `superseded_by`.

---

## Reinforcement and contradiction rules

### Importance boost on reinforcement

When a conversation confirms an existing fact (`reinforce`), its importance
moves toward `1.0` by `REINFORCE_GAIN = 0.25` of the remaining headroom:

$$
I_{\text{new}} = \min\!\big(1.0,\; I_{\text{old}} + (1.0 - I_{\text{old}}) \times 0.25\big)
$$

Repetition strengthens a memory asymptotically without immediately saturating it
at `1.0`, resets `last_seen_at` to `now`, increments `reinforcement_count`, and
resets `decay_score` to `I_new`.

### Importance inheritance on contradiction

When a new fact contradicts an old one (`contradict`), the replacement inherits
`max(candidate.importance, target.importance)`: if the old belief mattered,
being wrong about it matters just as much.

---

## Decay and forgetting math

Defined in `memassist/decay.py`. Each fact's **effective half-life** (in days)
scales the base `MEMASSIST_HALF_LIFE_DAYS` ($H_0$, default 30) by importance,
reinforcement count ($r$), and retrieval access count ($a$):

$$
H_{\text{eff}} = H_0 \cdot (0.5 + I) \cdot (1 + 0.5\,r + 0.25\,a)
$$

where `IMPORTANCE_FLOOR = 0.5`, `REINFORCEMENT_BOOST = 0.5`, and
`ACCESS_BOOST = 0.25`.

Given elapsed time $\Delta t$ in days since `last_seen_at`:

$$
\text{retention} = 0.5^{\,\Delta t / H_{\text{eff}}}, \qquad
\text{decay\_score} = I \cdot \text{retention}
$$

Two deliberate subtleties:

1. **Retrieval stretches half-life without resetting age.** `SemanticStore.record_access()`
   increments `access_count` but does **not** move `last_seen_at` — the
   assistant recalling a fact is weaker evidence than the user mentioning it
   again.
2. **Closed-form forgetting preview.** `days_until_forgotten()` solves
   $I \cdot 0.5^{\,\text{lifetime} / H_{\text{eff}}} = \text{retire\_below}$
   directly:

$$
\text{days\_remaining} = \max\!\left(0,\; H_{\text{eff}} \cdot \log_2\!\left(\frac{I}{\text{retire\_below}}\right) - \Delta t\right)
$$

### Protection floor

A fact is protected (`is_protected`) — and never retired by a sweep, nor shown
in `forget` previews — if either:

- `fact.pinned == True` (pinned explicitly via `DecayEngine.pin()`), or
- `fact.importance >= settings.pin_above` (default `0.85`), which protects
  identity and safety-critical constraints like allergies automatically.

---

## Retrieval ranking and core memories

Defined in `memassist/retrieve.py`. Pure cosine similarity fails for personal
memory because a vaguely-matching stale note can outrank a critical constraint.

`Retriever.retrieve()` selects up to `retrieval_k` (default 8) memories in two
parts:

1. **Core memories** (up to `DEFAULT_CORE_SLOTS = 3`): active facts that pass
   `is_protected`, sorted by `(pinned, importance)` descending. They are always
   included with `is_core=True` and `similarity=1.0`, regardless of the user's
   query.
2. **Query-matched memories**: active Chroma hits with `similarity >= 0.05`
   (`MIN_SIMILARITY`), scored by a weighted sum in `[0, 1]`:

$$
\text{score} = 0.55 \cdot \max(0, \text{similarity}) + 0.25 \cdot I + 0.20 \cdot \text{retention}
$$

Core memories always sort ahead of non-core memories, and each retrieved memory
exposes a `.why` string (e.g. `"always included: pinned or high importance"` or
`"similarity 0.64, importance 0.75, recency 0.99"`) for debugging and the
upcoming inspector UI.

---

## Live vs. keyless execution

Every model call goes through the `ModelClient` protocol (`structured()` and
`text()`), tagged with a `task` label (`extract_facts`, `adjudicate_fact`,
`chat`):

- **`MEMASSIST_LIVE=1`**: uses `AnthropicClient` (`claude-opus-5` by default,
  adaptive thinking, JSON-schema structured outputs, server-side fallbacks, and
  per-call `Usage` token/USD tracking).
- **`MEMASSIST_LIVE=0`** (default): uses `ScriptedClient`, wired by
  `memassist/offline.py` to `heuristic_extract`, `heuristic_adjudicate`, and
  `scripted_chat`. This exercises the exact same storage, consolidation, decay,
  and retrieval code without an API key.
