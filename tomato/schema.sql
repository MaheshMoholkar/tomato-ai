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
