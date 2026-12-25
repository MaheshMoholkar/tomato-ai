# Tomato AI Platform

An internal LLM gateway for a company where many product teams call several LLM providers directly. One OpenAI-compatible API in front of the providers, with routing, fallbacks, caching, guardrails, budgets, a prompt registry, evals and tracing, plus a reference refund-resolution agent that runs on it.

> **Status: work in progress.** M1 (the gateway API) is built and tested on mock providers; the other requirements are not started. See [Feature status](#feature-status) for exactly what has been run and how. The design is in [ARCHITECTURE.md](ARCHITECTURE.md).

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
| Gateway (data plane) | OpenAI-compatible API, streaming and tool calls, on the hot path | M1 built |
| Control plane + admin UI | Teams, API keys, budgets, routing policies, prompt registry | Not started |
| Trace worker | Gateway → queue → trace store, never blocks a request | Not started |
| Eval runner | Background jobs comparing prompt versions and models | Not started |
| Reference app | Refund-resolution agent that reaches LLMs only through the gateway | Not started |

## Stack

Python 3.13 with FastAPI and uvicorn, Postgres 17 with pgvector, Valkey (Redis-compatible), [uv](https://docs.astral.sh/uv/) for dependencies. Providers: Anthropic through its own SDK, and any OpenAI-compatible API (OpenAI, OpenRouter) through the OpenAI SDK. The reasons are in [ARCHITECTURE.md](ARCHITECTURE.md#trade-offs).

## Run it

Needs Docker and uv.

```bash
cp .env.example .env        # then add ANTHROPIC_API_KEY and OPENROUTER_API_KEY (or OPENAI_API_KEY)
uv sync
docker compose up -d --wait
uv run uvicorn tomato.gateway.app:app --port 8080
```

**Without provider keys:** set `ENABLE_MOCK_PROVIDER=1` in `.env`. Two fake providers (`mock-a`, `mock-b`) answer instantly and for free. They are what the test suite uses, and they do not count toward the brief's "2 real providers". Next to a real provider, the mocks are only reachable by naming a mock model.

Then:

```bash
curl -s localhost:8080/healthz    # {"ok":true}
curl -s localhost:8080/readyz     # {"ok":true,"postgres":true,"redis":true}

# A team key from the brief's hook, then a call with it
KEY=$(curl -s -X POST localhost:8080/api/eval/team | python3 -c 'import sys,json;print(json.load(sys.stdin)["api_key"])')
curl -s -D - localhost:8080/v1/chat/completions -H "Authorization: Bearer $KEY" \
  -H 'Content-Type: application/json' \
  -d '{"model":"auto","messages":[{"role":"user","content":"Say hello in five words."}]}'
```

Any OpenAI SDK works by pointing `base_url` at `http://localhost:8080/v1` and using a team key as the API key.

## Tests

```bash
docker compose up -d --wait
uv run pytest -q
```

Tests use the Postgres and Valkey from `docker-compose.yml`, in a separate `tomato_test` database and key prefix, so they never touch development data. The mock providers stand in for the real ones, so the suite needs no API keys and costs nothing. One file drives the gateway through the official OpenAI Python SDK. The same suite runs in CI on every push.

## Fixed contracts

The brief's automated tests call these, so they must be kept exactly.

| Contract | Status |
| --- | --- |
| `POST /v1/chat/completions`, OpenAI-compatible, with `stream: true` and `tools` supported | Built |
| The team's key arrives in `Authorization: Bearer` | Built |
| `POST /api/eval/team` with optional `{"rpm", "budget_inr", "blocked_topics"}` creates a team with one key and returns `{"api_key"}` | Built. The three options are stored; enforcing them is M3 and M5 |
| `GET /api/eval/providers` returns `{"providers": ["<name>", ...]}`, the names the chaos header accepts | Built |
| The eval hooks are enabled by an environment flag on the deployment (`ENABLE_EVAL_HOOKS`) | Built |
| An unknown model name (for example `"model": "auto"`) routes by the team's policy | Partly: it is routed to the cheapest available model. Per-team policy is M2 |
| Header `X-Tomato-Chaos: fail-provider=<name>` makes the gateway treat that provider as failing for that request; the request must still succeed | Not started (M2) |

## Feature status

| ID | Feature | Status |
| --- | --- | --- |
| M1 | Gateway: chat completions, SSE streaming, tool calls, 2+ providers, per-team API keys | Built. Passes its tests on the mock providers, including through the OpenAI SDK. Adapters for Anthropic and OpenAI-compatible APIs are written; not yet run against real providers from this repository |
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
config/
  models.json      the model catalog: provider, tier, price, per-model parameters
tomato/
  config.py        every setting, read from the environment in one place
  db.py            Postgres pool and schema migration
  kv.py            Redis client and key prefixing
  schema.sql       the schema, applied idempotently at startup
  auth.py          API keys (stored hashed) and the per-request view of a team
  catalog.py       loads the model catalog and prices a request in rupees
  gateway/
    app.py         the gateway service: lifespan, health, error handlers
    chat.py        POST /v1/chat/completions, the hot path
    hooks.py       the brief's test hooks, mounted only when enabled
    errors.py      the OpenAI error envelope
    providers/     one adapter per upstream API, plus the mock used in tests
tests/             run against real Postgres and Valkey
```

## Test logins

There is no deployment yet. Locally, a team key comes from `POST /api/eval/team` (see [Run it](#run-it)).

## AI usage log

To be kept as the project is built.
