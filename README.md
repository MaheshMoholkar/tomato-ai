# Tomato AI Platform

An internal LLM gateway for a company where many product teams call several LLM providers directly. One OpenAI-compatible API in front of the providers, with routing, fallbacks, caching, guardrails, budgets, a prompt registry, evals and tracing, plus a reference refund-resolution agent that runs on it.

> **Status: work in progress.** The repository holds the project base: tooling, local infrastructure, the gateway service skeleton and its tests. No requirement from the brief is implemented yet; see [Feature status](#feature-status). The design is in [ARCHITECTURE.md](ARCHITECTURE.md).

## The problem

| Tomato's pain | What the platform will do about it |
| --- | --- |
| The bill is unpredictable | Per-team ₹ and token budgets, per-key rate limits, cost on every trace, spend by team |
| One provider outage took customer support down for 3 hours | Apps name a policy, not a provider. Fallback on 429, 5xx and timeouts, behind a circuit breaker |
| Nobody knows which prompt version is live | A prompt registry with immutable versions and one live pointer, promoted without a deploy |
| Customer phone numbers leak into logs | PII redacted at one point, before the provider, the cache and the trace |

## Services

| Service | Role | Status |
| --- | --- | --- |
| Gateway (data plane) | OpenAI-compatible API, streaming and tool calls, on the hot path | Skeleton |
| Control plane + admin UI | Teams, API keys, budgets, routing policies, prompt registry | Not started |
| Trace worker | Gateway → queue → trace store, never blocks a request | Not started |
| Eval runner | Background jobs comparing prompt versions and models | Not started |
| Reference app | Refund-resolution agent that reaches LLMs only through the gateway | Not started |

## Stack

Python 3.13 with FastAPI and uvicorn, Postgres 17 with pgvector, Valkey (Redis-compatible), [uv](https://docs.astral.sh/uv/) for dependencies. The reasons are in [ARCHITECTURE.md](ARCHITECTURE.md#trade-offs).

## Run it

Needs Docker and uv.

```bash
cp .env.example .env
uv sync
docker compose up -d --wait
uv run uvicorn tomato.gateway.app:app --port 8080
```

Then:

```bash
curl -s localhost:8080/healthz    # {"ok":true}
curl -s localhost:8080/readyz     # {"ok":true,"postgres":true,"redis":true}
```

## Tests

```bash
docker compose up -d --wait
uv run pytest -q
```

Tests use the Postgres and Valkey from `docker-compose.yml`, in a separate `tomato_test` database and key prefix, so they never touch development data. The same suite runs in CI on every push.

## Fixed contracts

The brief's automated tests call these, so they must be kept exactly. None is implemented yet.

- `POST /v1/chat/completions`, OpenAI-compatible, with `stream: true` and `tools` supported.
- The team's key arrives in `Authorization: Bearer`.
- Header `X-Tomato-Chaos: fail-provider=<name>` makes the gateway treat that provider as failing for that request. The request must still succeed through fallback.
- `POST /api/eval/team` with optional `{"rpm", "budget_inr", "blocked_topics"}` creates a team with one key and returns `{"api_key"}`.
- `GET /api/eval/providers` returns `{"providers": ["<name>", ...]}`, the names the chaos header accepts.
- An unknown model name (for example `"model": "auto"`) routes by the team's policy.
- The eval hooks are enabled by an environment flag on the deployment (`ENABLE_EVAL_HOOKS`).

## Feature status

| ID | Feature | Status |
| --- | --- | --- |
| M1 | Gateway: chat completions, SSE streaming, tool calls, 2+ providers, per-team API keys | Not started |
| M2 | Routing and resilience: per-route policy, fallback on 429/5xx/timeout, retries, backoff, circuit breaker | Not started |
| M3 | Budgets and rate limits: per-team token and ₹ budgets, per-key RPM, clear 429s, accurate usage accounting | Not started |
| M4 | Semantic cache: embedding-based, configurable threshold and TTL, isolated per team, hit-rate metric | Not started |
| M5 | Guardrails: PII redaction (phone, email, Aadhaar, PAN), blocked topics, JSON-schema validation with one repair retry | Not started |
| M6 | Prompt registry and evals: versioned prompts, eval datasets, v1 vs v2 across 2 models, promote without deploy | Not started |
| M7 | Observability: a trace per request (route, provider, tokens, ₹, latency, cache hit, fallback); dashboard with p50/p95 latency, error rate and spend by team | Not started |
| M8 | Reference agent: refund agent with tools on a mock orders database, traces visible | Not started |
| G1 | Admin UI for teams, keys, budgets and policies | Not started |
| G2 | Load test: 50 concurrent streams, gateway overhead p95 under 50 ms | Not started |
| G3 | Shadow traffic to a candidate model with a comparison report | Not started |
| | Deployment (live link) | Not started |

## Layout

```
tomato/
  config.py        every setting, read from the environment in one place
  db.py            Postgres pool and schema migration
  kv.py            Redis client and key prefixing
  schema.sql       the schema, applied idempotently at startup
  gateway/
    app.py         the gateway service: lifespan, health, error handlers
    errors.py      the OpenAI error envelope
tests/             run against real Postgres and Valkey
```

## Test logins

To be added with the deployment.

## AI usage log

To be kept as the project is built.
