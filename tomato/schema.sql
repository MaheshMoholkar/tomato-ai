-- Applied by every service at startup (see db.migrate), so every statement
-- must be safe to run again: IF NOT EXISTS everywhere.

CREATE EXTENSION IF NOT EXISTS vector;

-- ---------- control plane ----------
CREATE TABLE IF NOT EXISTS teams (
    id              uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    name            text NOT NULL UNIQUE,
    budget_inr      numeric,                         -- monthly rupee budget, NULL = unlimited
    token_budget    bigint,                          -- monthly token budget, NULL = unlimited
    blocked_topics  text[] NOT NULL DEFAULT '{}',
    default_policy  text NOT NULL DEFAULT 'cheapest', -- cheapest | fastest | quality
    cache_enabled   boolean NOT NULL DEFAULT true,
    cache_threshold real NOT NULL DEFAULT 0.75,      -- minimum cosine similarity to consider a cached answer
    cache_ttl_s     integer NOT NULL DEFAULT 3600,
    shadow_model    text,                            -- G3: candidate model that gets a copy of traffic
    shadow_rate     real NOT NULL DEFAULT 0,         -- fraction of requests to shadow, 0..1
    ab_model_a      text,                            -- bonus: A/B routing for "auto" requests
    ab_model_b      text,
    ab_percent_b    integer NOT NULL DEFAULT 0,
    created_at      timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS api_keys (
    id          uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    team_id     uuid NOT NULL REFERENCES teams(id) ON DELETE CASCADE,
    name        text NOT NULL DEFAULT 'default',
    key_hash    text NOT NULL UNIQUE,               -- sha256 of the key; the key itself is never stored
    key_prefix  text NOT NULL,                      -- first characters, for display only
    rpm         integer,                            -- requests per minute, NULL = unlimited
    revoked     boolean NOT NULL DEFAULT false,
    created_at  timestamptz NOT NULL DEFAULT now()
);

-- A route is a named use case inside a team ("support-chat", "summaries") with its own policy.
CREATE TABLE IF NOT EXISTS routes (
    team_id uuid NOT NULL REFERENCES teams(id) ON DELETE CASCADE,
    name    text NOT NULL,
    policy  text NOT NULL,
    PRIMARY KEY (team_id, name)
);

-- ---------- prompt registry ----------
CREATE TABLE IF NOT EXISTS prompts (
    id           uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    name         text NOT NULL UNIQUE,
    live_version integer,                           -- "promote" = update this one column
    created_at   timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS prompt_versions (
    prompt_id  uuid NOT NULL REFERENCES prompts(id) ON DELETE CASCADE,
    version    integer NOT NULL,
    template   text NOT NULL,                       -- uses {{variable}} placeholders
    note       text NOT NULL DEFAULT '',
    created_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (prompt_id, version)                -- versions are immutable; edits make a new row
);

-- ---------- evals ----------
CREATE TABLE IF NOT EXISTS eval_datasets (
    id         uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    name       text NOT NULL UNIQUE,
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS eval_items (
    id         bigserial PRIMARY KEY,
    dataset_id uuid NOT NULL REFERENCES eval_datasets(id) ON DELETE CASCADE,
    input      text NOT NULL,                       -- the user message
    variables  jsonb NOT NULL DEFAULT '{}',         -- values for the prompt's {{variables}}
    expected   text NOT NULL                        -- what a correct answer must contain
);

CREATE TABLE IF NOT EXISTS eval_runs (
    id          uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    dataset_id  uuid NOT NULL REFERENCES eval_datasets(id),
    prompt_id   uuid NOT NULL REFERENCES prompts(id),
    versions    integer[] NOT NULL,
    models      text[] NOT NULL,
    scorer      text NOT NULL DEFAULT 'contains',   -- contains | exact
    status      text NOT NULL DEFAULT 'queued',     -- queued | running | done | failed
    error       text,
    created_at  timestamptz NOT NULL DEFAULT now(),
    started_at  timestamptz,
    finished_at timestamptz
);

CREATE TABLE IF NOT EXISTS eval_results (
    run_id            uuid NOT NULL REFERENCES eval_runs(id) ON DELETE CASCADE,
    item_id           bigint NOT NULL,
    version           integer NOT NULL,
    model             text NOT NULL,
    output            text,
    correct           boolean NOT NULL DEFAULT false,
    latency_ms        real,
    cost_inr          numeric NOT NULL DEFAULT 0,
    prompt_tokens     integer NOT NULL DEFAULT 0,
    completion_tokens integer NOT NULL DEFAULT 0,
    error             text,
    PRIMARY KEY (run_id, item_id, version, model)
);

-- ---------- semantic cache ----------
CREATE TABLE IF NOT EXISTS semantic_cache (
    id         bigserial PRIMARY KEY,
    team_id    uuid NOT NULL,                       -- isolation: every lookup filters on this
    scope      text NOT NULL,                       -- hash of everything except the last user message
    guard      text NOT NULL,                       -- numbers / ids / names that must match exactly
    prompt     text NOT NULL,
    embedding  vector(1536) NOT NULL,
    response   jsonb NOT NULL,
    model      text NOT NULL,
    hits       integer NOT NULL DEFAULT 0,
    created_at timestamptz NOT NULL DEFAULT now(),
    expires_at timestamptz NOT NULL
);
-- Exact nearest-neighbour search inside one (team, scope, guard) partition. Partitions are
-- small, so a btree to find the partition beats an approximate index that ignores the filter.
CREATE INDEX IF NOT EXISTS semantic_cache_partition ON semantic_cache (team_id, scope, guard);
