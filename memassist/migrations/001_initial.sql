-- Episodic tier: the raw record of what happened, plus the provenance and audit
-- trail that explains every belief held in the semantic tier.
--
-- Facts themselves live in Chroma. What lives here is everything relational
-- about them: which events produced them, and what was done to them and when.

CREATE TABLE IF NOT EXISTS sessions (
    id              uuid PRIMARY KEY,
    user_id         text NOT NULL DEFAULT 'default',
    title           text,
    started_at      timestamptz NOT NULL DEFAULT now(),
    ended_at        timestamptz,
    consolidated_at timestamptz,
    meta            jsonb NOT NULL DEFAULT '{}'::jsonb
);

CREATE INDEX IF NOT EXISTS sessions_user_started_idx
    ON sessions (user_id, started_at DESC);

-- One row per conversational turn, in order. `seq` is per-session so a
-- transcript can be reassembled without relying on the global id sequence.
CREATE TABLE IF NOT EXISTS events (
    id         bigserial PRIMARY KEY,
    session_id uuid NOT NULL REFERENCES sessions (id) ON DELETE CASCADE,
    seq        integer NOT NULL,
    role       text NOT NULL CHECK (role IN ('user', 'assistant', 'system', 'tool')),
    content    text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    meta       jsonb NOT NULL DEFAULT '{}'::jsonb,
    UNIQUE (session_id, seq)
);

CREATE INDEX IF NOT EXISTS events_session_seq_idx ON events (session_id, seq);

-- One consolidation job over one session.
CREATE TABLE IF NOT EXISTS consolidation_runs (
    id          uuid PRIMARY KEY,
    session_id  uuid REFERENCES sessions (id) ON DELETE CASCADE,
    started_at  timestamptz NOT NULL DEFAULT now(),
    finished_at timestamptz,
    status      text NOT NULL DEFAULT 'running'
                CHECK (status IN ('running', 'ok', 'failed')),
    stats       jsonb NOT NULL DEFAULT '{}'::jsonb,
    error       text
);

CREATE INDEX IF NOT EXISTS consolidation_runs_session_idx
    ON consolidation_runs (session_id, started_at DESC);

-- Why the assistant believes a fact: the events it was extracted from.
-- `fact_id` is a Chroma document id and is deliberately not a foreign key —
-- the two tiers are separate stores.
CREATE TABLE IF NOT EXISTS fact_provenance (
    id         bigserial PRIMARY KEY,
    fact_id    text NOT NULL,
    event_id   bigint REFERENCES events (id) ON DELETE CASCADE,
    session_id uuid REFERENCES sessions (id) ON DELETE CASCADE,
    snippet    text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE (fact_id, event_id)
);

CREATE INDEX IF NOT EXISTS fact_provenance_fact_idx ON fact_provenance (fact_id);

-- Everything that has ever happened to a fact, in order. This is the timeline
-- the memory inspector renders.
CREATE TABLE IF NOT EXISTS fact_audit (
    id         bigserial PRIMARY KEY,
    fact_id    text NOT NULL,
    action     text NOT NULL CHECK (action IN (
                   'create', 'reinforce', 'update', 'contradict',
                   'supersede', 'decay', 'retire', 'pin', 'access')),
    reason     text,
    before     jsonb,
    after      jsonb,
    session_id uuid REFERENCES sessions (id) ON DELETE SET NULL,
    run_id     uuid REFERENCES consolidation_runs (id) ON DELETE SET NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS fact_audit_fact_idx ON fact_audit (fact_id, created_at);
CREATE INDEX IF NOT EXISTS fact_audit_run_idx ON fact_audit (run_id);

-- Which memories were pulled into which conversation, and how they scored.
CREATE TABLE IF NOT EXISTS retrieval_log (
    id         bigserial PRIMARY KEY,
    session_id uuid REFERENCES sessions (id) ON DELETE CASCADE,
    fact_id    text NOT NULL,
    query      text,
    score      double precision,
    rank       integer,
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS retrieval_log_fact_idx ON retrieval_log (fact_id, created_at DESC);
CREATE INDEX IF NOT EXISTS retrieval_log_session_idx ON retrieval_log (session_id);
