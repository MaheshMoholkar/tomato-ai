# Tomato AI Platform

An internal LLM gateway for a company where many product teams call several LLM providers directly. One OpenAI-compatible API in front of the providers, with routing, fallbacks, caching, guardrails, budgets, a prompt registry, evals and tracing, plus a reference refund-resolution agent that runs on it.

> **Live: https://gateway-production-2b69fe62.up.railway.app**
>
> **Status, 26 Dec 2026.** Every mandatory requirement (M1 to M8), the three good-to-haves and the three bonus items are built and pass 155 automated tests on mock providers. On the live deployment, with two real providers (Anthropic direct, and OpenRouter serving OpenAI's GPT models and embeddings): 86 black-box checks of M1 to M5 all pass, an eval run compared two prompt versions on two models, the refund agent completed a three-tool refund, and its traces, the dashboard and the MCP server returned the data. Shadow traffic and A/B routing were each run once on the live deployment with a small test team. [Feature status](#feature-status) says, per item, exactly what was run. The design is in [ARCHITECTURE.md](ARCHITECTURE.md).

## The problem

| Tomato's pain | What the platform does about it |
| --- | --- |
| The bill is unpredictable | Per-team ₹ and token budgets, per-key rate limits, cost on every trace, spend by team |
| One provider outage took customer support down for 3 hours | Apps name a policy, not a provider. Fallback on 429, 5xx and timeouts, behind a circuit breaker |
| Nobody knows which prompt version is live | A prompt registry with immutable versions and one live pointer, promoted without a deploy |
| Customer phone numbers leak into logs | PII redacted at one point, before the provider, the cache and the trace |

## Services

| Service | Role | Status |
| --- | --- | --- |
| Gateway (data plane) | OpenAI-compatible API, streaming and tool calls, on the hot path | Built |
| Control plane + admin UI | Teams, API keys, budgets, routing policies, prompt registry | Built |
| Trace worker | Gateway → queue → trace store, never blocks a request | Built |
| Eval runner | Background jobs comparing prompt versions and models | Built |
| Reference app | Refund-resolution agent that reaches LLMs only through the gateway | Built |

## Stack

Python 3.13 with FastAPI and uvicorn, Postgres 17 with pgvector, Valkey (Redis-compatible), [uv](https://docs.astral.sh/uv/) for dependencies. Providers: Anthropic through its own SDK, and any OpenAI-compatible API (OpenAI, OpenRouter) through the OpenAI SDK. The reasons are in [ARCHITECTURE.md](ARCHITECTURE.md#trade-offs).

## Run it

Needs Docker and uv.

```bash
cp .env.example .env        # then add ANTHROPIC_API_KEY and OPENROUTER_API_KEY (or OPENAI_API_KEY)
uv sync
scripts/dev.sh              # Postgres + Valkey in Docker, the five services as local processes
```

Open http://localhost:8080 and sign in with the admin token.

To run everything in containers instead: `docker compose --profile app up --build`.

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

## Routing and resilience

A caller names a policy, not a provider. The policy comes from, most specific first: the `X-Tomato-Policy` header, a policy name used as the model (`"model": "fastest"`), the policy of the route named in `X-Tomato-Route`, then the team's default. The three policies are `cheapest`, `fastest` (by measured latency) and `quality`.

The router turns the policy into an ordered list of models. The first is the choice; the rest are the fallback chain, ordered so the next candidate is on a different provider.

| What happens upstream | What the gateway does |
| --- | --- |
| 5xx or a dropped connection | One retry on the same provider after a jittered backoff, then the next provider |
| 429 or a timeout | No retry on that provider; straight to the next one |
| A 4xx the caller caused | Returned to the caller. No retry, no fallback, no mark against the provider |
| 5 failures within 30 s | That provider's circuit breaker opens and it is skipped for 20 s, then probed with one request |
| Every candidate failed | 503 `all_providers_failed`, listing what was tried |

Every response says what happened:

| Header | Meaning |
| --- | --- |
| `X-Tomato-Provider`, `X-Tomato-Model` | Who served the request |
| `X-Tomato-Policy` | The policy that was applied |
| `X-Tomato-Fallback` | `true` when more than one provider was tried |
| `X-Tomato-Attempts` | Every attempt in order, for example `anthropic:503,anthropic:503,openrouter:200`; `skipped` marks an open breaker |

`GET /api/status` shows each provider's breaker state and the measured latency per model. `X-Tomato-No-Fallback: 1` pins a request to its first choice.

```bash
# The same call with its provider failed. Look for: still 200, x-tomato-fallback: true
curl -s -D - localhost:8080/v1/chat/completions -H "Authorization: Bearer $KEY" \
  -H 'Content-Type: application/json' -H 'X-Tomato-Chaos: fail-provider=mock-a' \
  -d '{"model":"auto","messages":[{"role":"user","content":"Say hello in five words."}]}'
```

## Budgets and rate limits

Checked in one atomic Redis script before the model is called, so two gateway replicas can never both take the last slot or the last rupee.

| Limit | Scope | When it is hit |
| --- | --- | --- |
| Requests per minute | Per API key, sliding 60 s window | 429 `rate_limit_exceeded` with `Retry-After` and the `X-RateLimit-*` headers OpenAI uses |
| ₹ budget | Per team, per calendar month | 429 `budget_exceeded` |
| Token budget | Per team, per calendar month | 429 `token_budget_exceeded` |

An admitted request places a **hold**: an estimate of its cost, kept until it finishes and is charged what the provider actually reported. The check is `spent + holds >= budget`, so a burst arriving together at a nearly empty budget cannot all pass. A 429 caused only by holds says so and carries `Retry-After: 2`; a budget that is really spent carries `X-Should-Retry: false`, which stops OpenAI SDKs from retrying a request that cannot succeed.

Usage is taken from the provider's own token counts, for streams too. `GET /v1/usage` returns the calling team's spend, tokens and request count for the month; every response carries `X-Tomato-Cost-Inr`.

If Redis is down the limits fail open: requests are served unmetered rather than every team going offline.

## Semantic cache

A stored answer has to pass five gates before it is served. Each one stops a specific way of serving a wrong answer.

| Gate | What must hold | What it prevents |
| --- | --- | --- |
| Team | Only this team's entries are searched | Another team's answer, which may contain its data |
| Scope | Same model, policy, system prompt, earlier turns, `max_tokens`, `temperature` and response format | The same question under a different system prompt |
| Guard | The numbers and ids in the question, and whether it is negated, match exactly | "Refund for order 1234" answering "refund for order 1235" |
| Meaning | Cosine similarity of the embeddings is at least the team's threshold | Unrelated questions |
| Confirm | Unless the text is identical, a small model agrees the same answer is correct for both | Look-alikes that embed closely: "Delhi to Mumbai" and "Mumbai to Delhi" |

There are two tiers, cheapest first: identical text is one Redis `GET` with no model call; a paraphrase costs one embedding and one tiny completion. A hit uses no provider tokens, so it reports and bills none.

Never cached: tool conversations (a tool call reads or changes live data), requests that carried personal data, and chaos requests. A caller opts out with `X-Tomato-Cache: off` or the standard `Cache-Control: no-cache`.

The threshold (`cache_threshold`), lifetime (`cache_ttl_s`) and an on/off switch are per team. Responses carry `X-Tomato-Cache` (`hit`, `miss`, `bypass`), `X-Tomato-Cache-Kind` and, when a lookup ran, `X-Tomato-Cache-Similarity`. The hit rate is in `GET /v1/usage`.

## Guardrails

**PII redaction.** Phone numbers, emails, Aadhaar and PAN numbers are replaced with `[PHONE]`, `[EMAIL]`, `[AADHAAR]` and `[PAN]` in every message, tool result and tool-call argument, before anything else sees the request. From that point the only copy in memory is the redacted one, so the provider cannot receive the original. Digits written in Devanagari and common obfuscations (spaces, dashes, invisible characters) are caught; labelled identifiers such as order ids are left alone. `X-Tomato-PII-Redacted` reports the counts, for example `EMAIL=1,PHONE=1`. OpenAI's `user` field is replaced by a one-way hash.

**Blocked topics.** A team's list is checked in tiers: the topic named outright is blocked at once; otherwise a small model judges the meaning; if there is no judge or it fails, a list of unambiguous words decides and anything it does not catch is allowed. A blocked request is a 400 `blocked_topic`.

**JSON-schema output.** With `response_format: {"type": "json_schema", ...}` the schema is added to the prompt, the answer is validated, and on failure the model gets one repair attempt with the validation errors. Still invalid is a 422 `schema_validation_failed`, never bad data. A streamed request with a schema is buffered, validated, then replayed as a stream. An unusable schema is rejected with a 400 before any model call.

## Admin UI and one public URL

The control plane serves a single-page admin UI at `/admin/`: an overview dashboard (p50 and p95 latency, error rate, cache hit rate, spend by team), teams with their keys, budgets, policies and routes, traces, the prompt registry, evals, the shadow and A/B reports, and a chat with the refund agent. Sign in with the admin token.

Everything the UI does goes through the admin API, which can be used directly:

| Call | Does |
| --- | --- |
| `GET /admin/api/teams` | Teams with keys (prefix only), routes and live usage |
| `POST /admin/api/teams` `{name, rpm, budget_inr, token_budget, blocked_topics, default_policy}` | Creates a team and returns its key, once |
| `PATCH /admin/api/teams/{id}` | Changes budgets, policy, blocked topics, cache, shadow and A/B settings |
| `POST /admin/api/teams/{id}/keys`, `DELETE /admin/api/keys/{id}` | Adds a key; revokes one |
| `PUT /admin/api/teams/{id}/routes` `{name, policy}` | Gives a named use case its own policy |

Changes reach the gateway within its 5 second config cache, with no restart.

The gateway is the only service that needs to be public. Paths it does not own (`/admin`, `/agent`, `/mcp`) are forwarded to the service that does, so the whole platform has one URL. Forwarding is not on the LLM path: if the control plane is down, `/admin` returns a 502 and completions are unaffected.

## MCP server

The platform's own operational data is exposed as tools for an AI assistant, so "which team spent the most yesterday?" is answered by a query and not a guess. Every tool is read-only.

| Tool | Answers |
| --- | --- |
| `spend_by_team(day)` | Spend, requests and tokens per team on one day (India time), highest first |
| `team_usage(team, hours)` | One team's requests, spend, latency percentiles, errors, cache hits and models |
| `platform_health(hours)` | Traffic, latency, error rate, fallbacks and each provider's breaker state |
| `recent_errors(limit)` | The latest failed requests with team, provider and message |

It runs over HTTP at `/mcp` on the control plane (stateless JSON, admin token as the bearer token), or over stdio for a local assistant with `uv run python -m tomato.mcp_server`.

## Experiments: shadow traffic and A/B routing

**Shadow traffic (G3).** A team can name a candidate model and a rate. After a request has been answered, a copy goes to the candidate in the background. The caller never waits for it, never sees its answer and is not billed for it. The result is stored as its own trace linked to the real one, and `GET /admin/api/shadow` compares the two on the same real requests: latency, cost and a text-overlap score.

**A/B routing.** A team can split its `auto` traffic between two models by percentage. The arm is chosen by hashing the session id (or the key), so one conversation never flips models. The arm is in `X-Tomato-Variant` and on the trace. `POST /v1/feedback {"id": "<completion id>", "score": 1 | -1}` records what the app's user thought, and `GET /admin/api/ab` reports error rate, p50 and p95 latency, cost, output length and liked percentage per arm.

Both are per-team settings in the `teams` table (`shadow_model`, `shadow_rate`, `ab_model_a`, `ab_model_b`, `ab_percent_b`).

One run of each on the live deployment, 26 Dec 2026, with test teams and short prompts (`max_tokens` 80 and 40, cache off):

| Shadow run, 5 requests | Live: `claude-haiku-5-5` | Shadow: `openai/gpt-6-luna` |
| --- | --- | --- |
| Average latency | 822 ms | 578 ms |
| Cost for the 5 | ₹0.0155 | ₹0.0067 |
| Errors | 0 | 0 |
| Text overlap between the two answers | 0.45 average | |

The team's usage showed ₹0.0155 after the run: the live answers only.

| A/B run | Arm A: `claude-haiku-5-5` | Arm B: `openai/gpt-6-luna` |
| --- | --- | --- |
| Requests | 11 | 8 |
| Error rate | 0% | 0% |
| p50 / p95 latency | 447 / 722 ms | 471 / 506 ms |
| Average cost | ₹0.00081 | ₹0.00065 |
| Votes | 1 (liked) | 1 (disliked) |

Sixteen sessions split 8 and 8; arm A has three more requests because one session was sent three times to check it stays on one arm. The two votes were test votes to exercise the feedback path, not user opinions. These samples are far too small to choose a model; they show the mechanism working.

## The refund agent

The reference app is an ordinary customer of the platform. It holds no provider keys and does not know which model answers: it uses the stock OpenAI SDK with its base URL set to the gateway, sends `"model": "auto"`, and takes its system prompt from the prompt registry (`refund-agent`). Its team's policy is `quality`.

It is a loop: send the conversation and the tool descriptions; if the model answers with text, stop; if it asks for tools, run them, append the results and go again, for at most six steps.

**The model proposes, the tool decides.** The refund policy is code in the tools, not text in the prompt. `issue_refund` re-checks eligibility itself, so a confused or manipulated model cannot refund more than the policy allows, and a `UNIQUE` constraint on the order makes a retried refund a no-op.

| Seeded order | Situation | Outcome by policy |
| --- | --- | --- |
| `ORD-1004` | Cancelled by the restaurant, ₹380 | Full refund |
| `ORD-1006` | Wrong item delivered, ₹310 | Full refund |
| `ORD-1001` | Items missing, ₹450 | 30% |
| `ORD-1003` | 72 minutes late, ₹620 | 20% |
| `ORD-1002` | Delivered, no issue | Refused |
| `ORD-1007` | Still in transit | Refused |
| `ORD-1005` | ₹6,400 party order | Escalated to a human (above ₹1,000) |
| `ORD-1008` | Foreign object reported | Escalated to a human (safety) |

The order lookup returns the customer's phone number on purpose: the gateway redacts it before any provider sees the tool result. Every model call the agent makes carries the session id, so `GET /admin/api/traces?session=<id>` shows the whole conversation step by step.

```bash
curl -s localhost:8082/agent/chat -H 'Authorization: Bearer tomato-admin' -H 'Content-Type: application/json' \
  -d '{"message": "My order ORD-1004 was cancelled by the restaurant. Can I get a refund?"}'
```

## Observability

Every request produces one trace: team, key, route, policy, requested and serving model, provider, status, every attempt, tokens, ₹ cost, total latency, time to first byte, gateway overhead, cache result, fallback, the registry prompt used, what PII was redacted, and the redacted request and response. Rejected requests (429s, blocked topics) are traced too.

The gateway never writes a trace to Postgres. When a request ends it drops one message on a Redis Stream and moves on; the trace worker reads the stream through a consumer group and inserts in batches. If the worker or the trace store is down, requests are unaffected and messages wait in the stream.

| Guarantee | How |
| --- | --- |
| At-least-once from the queue | A message is acknowledged only after its batch is committed |
| Recovery | Any worker takes over messages that have sat unacknowledged for a minute, so a crashed worker loses nothing |
| No duplicates | The trace id is the primary key and the insert is `ON CONFLICT DO NOTHING` |

The trace id is the completion id the caller received (`X-Tomato-Trace-Id`), so a support question starts from the id the app already has. `Server-Timing` and `X-Tomato-Overhead-Ms` report how much of the latency was the gateway's own.

The dashboard data is served by the control plane:

| Call | Returns |
| --- | --- |
| `GET /admin/api/overview?hours=24` | p50 and p95 latency, error rate, cache hit rate, fallbacks, spend and tokens: totals, by team, by model, by route, and a time series |
| `GET /admin/api/traces?team=&session=` | Recent traces |
| `GET /admin/api/traces/{id}` | One trace in full |

## Prompt registry and evals

**Registry.** A prompt has numbered versions that are never edited in place, and one pointer to the live version. Instead of hard-coding its system prompt, a caller sends:

```json
{"model": "auto", "prompt": {"name": "refund-classifier", "variables": {"company": "Tomato"}},
 "messages": [{"role": "user", "content": "The restaurant cancelled my order."}]}
```

The gateway looks up the live version, fills in the `{{variables}}` and puts the result first as the system message. `X-Tomato-Prompt` on the response says which version served, for example `refund-classifier@1`. A missing variable is a 400; `"version": 2` pins a specific version.

**Promote without a deploy.** Promotion is one `UPDATE` of the live pointer. Gateways cache prompts for 5 seconds, so every app picks up the new version within that time, with no restart.

**Evals.** A run is a grid: every dataset item × every prompt version × every model. Each cell is a real request through the gateway (with the cache off and fallback off, so it measures that model), scored against the item's expected answer. The report gives accuracy, average and p95 latency, and cost per (version, model).

The admin API is on the control plane and needs `Authorization: Bearer $ADMIN_TOKEN`:

| Call | Does |
| --- | --- |
| `POST /admin/api/prompts` `{name, template, note}` | Creates a prompt or adds a version. The first version goes live; later ones must be promoted |
| `POST /admin/api/prompts/{name}/promote` `{version}` | Makes a version live |
| `POST /admin/api/datasets` `{name, items: [{input, variables, expected}]}` | Adds eval items |
| `POST /admin/api/evals` `{dataset, prompt, versions, models, scorer}` | Queues a run for the eval runner |
| `GET /admin/api/evals/{id}` | The comparison table and per-item results |

On first start the control plane seeds a `refund-classifier` prompt with two versions and a `refund-tickets` dataset of 14 labelled tickets:

```bash
ADMIN='Authorization: Bearer tomato-admin'
RUN=$(curl -s -X POST localhost:8081/admin/api/evals -H "$ADMIN" -H 'Content-Type: application/json' \
  -d '{"dataset":"refund-tickets","prompt":"refund-classifier","versions":[1,2],"models":["claude-haiku-5-5","openai/gpt-6-luna"]}' \
  | python3 -c 'import sys,json;print(json.load(sys.stdin)["id"])')
curl -s localhost:8081/admin/api/evals/$RUN -H "$ADMIN"          # summary: accuracy, latency, cost per version and model
curl -s -X POST localhost:8081/admin/api/prompts/refund-classifier/promote -H "$ADMIN" \
  -H 'Content-Type: application/json' -d '{"version": 2}'        # make the winner live
```

That run on the live deployment, 26 Dec 2026 (14 tickets per cell, `contains` scorer, no errors):

| Prompt version | Model | Accuracy | Avg latency | Cost for 14 |
| --- | --- | --- | --- | --- |
| v1 (one-line instruction) | `claude-haiku-5-5` | 92.9% | 493 ms | ₹0.014 |
| v1 | `openai/gpt-6-luna` | 85.7% | 517 ms | ₹0.011 |
| v2 (explicit policy rules) | `claude-haiku-5-5` | 92.9% | 382 ms | ₹0.036 |
| v2 | `openai/gpt-6-luna` | 100.0% | 447 ms | ₹0.024 |

One run of 14 items is a small sample: a single ticket is 7 points. v2 costs about twice as much because its prompt is longer. Version 1 is still the live version.

## Load test

`scripts/loadtest.py` opens 50 concurrent streams against a gateway whose provider time is known exactly (the mock provider with a fixed 300 ms delay before its first token), and reports the gateway's overhead: time to first byte seen by the client minus that fixed delay. Measured from outside, it includes HTTP parsing and loopback time, so it is an upper bound.

```bash
ENABLE_MOCK_PROVIDER=1 ENABLE_EVAL_HOOKS=1 MOCK_LATENCY_MS=300 MOCK_TOKEN_DELAY_MS=20 \
    uv run uvicorn tomato.gateway.app:app --port 8090
uv run python scripts/loadtest.py --url http://localhost:8090 --provider-delay-ms 300
```

Results on 26 Dec 2026: one gateway process on an Apple-silicon laptop, Postgres and Valkey in Docker on the same machine, 50 workers each keeping one stream open back to back for 15 seconds. Times in milliseconds.

| Run | Streams | Throughput | Overhead p50 | Overhead p95 | Overhead p99 | Max |
| --- | --- | --- | --- | --- | --- | --- |
| Default (cache lookup on) | 1,421, all OK | 91 /s | 5.6 | **22.6** | 40.7 | 62.2 |
| `--no-cache` | 1,447, all OK | 93 /s | 3.7 | **5.7** | 7.0 | 8.8 |

The gateway's own measurement (`X-Tomato-Overhead-Ms`) was lower: p95 8.8 ms with the cache lookup and 1.5 ms without. Both runs are under the 50 ms target. The difference between the rows is the cache lookup: every request here is a distinct question, so each one computes an embedding, runs a vector search and then misses. With no provider keys the embedding is the local stand-in (a hash computed in the gateway process), not a call to an embedding API; with a real provider that call's time counts as provider time, not overhead.

What this does not show: behaviour on a deployment or with more than one gateway process. In the local real-provider run described under [Other checks](#other-checks), the gateway's own overhead p95 over 156 requests was 43.8 ms. On the live deployment the same figure over 224 mixed requests was 232 ms: a plain request there measured 11 to 40 ms, while requests that retry a failed provider, wait on a backoff or go through the semantic cache count that time as overhead, and the stores are a network hop away. Neither run was a load test; the load test itself has not been run against the deployment.

## Other checks

| Script | What it does | Run from this repository? |
| --- | --- | --- |
| `scripts/grader.py` | 86 black-box checks through the OpenAI SDK, using only the published contract and judging only by status codes, bodies and latency. Written for real providers | Yes, twice on 26 Dec 2026 with Anthropic and OpenRouter: against a local run, and against the live link. Both times **86 passed, 0 failed** (contract 5, gateway 36, resilience 10, limits 9, cache 6, guardrails 20). The local run made 156 traced requests and cost about ₹0.39 by the gateway's own traces. It is not meaningful on the mock providers, which echo their input and cannot follow instructions |
| `scripts/check_providers.py` | Three tiny calls per catalog model to confirm ids and parameters | Yes, on 26 Dec 2026: a completion, a stream and a tool call passed on all four models (`claude-haiku-5-5`, `claude-sonnet-5`, `openai/gpt-6-luna`, `openai/gpt-6.2-sol`), and OpenRouter embeddings returned 1,536 dimensions |
| `scripts/cache_calibration.py` | Similarity of paraphrases versus look-alikes on real embeddings, for choosing the threshold | No |

## Fixed contracts

The brief's automated tests call these, so they must be kept exactly.

| Contract | Status |
| --- | --- |
| `POST /v1/chat/completions`, OpenAI-compatible, with `stream: true` and `tools` supported | Built |
| The team's key arrives in `Authorization: Bearer` | Built |
| `POST /api/eval/team` with optional `{"rpm", "budget_inr", "blocked_topics"}` creates a team with one key and returns `{"api_key"}` | Built. All three options are enforced |
| `GET /api/eval/providers` returns `{"providers": ["<name>", ...]}`, the names the chaos header accepts | Built |
| The eval hooks are enabled by an environment flag on the deployment (`ENABLE_EVAL_HOOKS`) | Built |
| An unknown model name (for example `"model": "auto"`) routes by the team's policy | Built |
| Header `X-Tomato-Chaos: fail-provider=<name>` makes the gateway treat that provider as failing for that request; the request must still succeed | Built. Honoured only while the eval hooks are enabled |

## Feature status

| ID | Feature | Status |
| --- | --- | --- |
| M1 | Gateway: chat completions, SSE streaming, tool calls, 2+ providers, per-team API keys | Built. Passes its tests on the mock providers, including through the OpenAI SDK. On real providers: completions, streams and tool calls through the OpenAI SDK on Anthropic and OpenRouter (36 gateway checks, and three direct calls per catalog model) |
| M2 | Routing and resilience: per-route policy, fallback on 429/5xx/timeout, retries, backoff, circuit breaker | Built. Passes its tests on the mock providers: policies, the chaos header both ways, fallback on 429/500/503 and timeouts, breaker opening, skipping and probing. On real providers: the chaos header failed each provider in turn and requests still succeeded, plain and streamed (10 checks) |
| M3 | Budgets and rate limits: per-team token and ₹ budgets, per-key RPM, clear 429s, accurate usage accounting | Built. Passes its tests on the mock providers: per-key rate limit with `Retry-After`, ₹ and token budgets, holds under a concurrent burst, streamed usage billed, spend equal to the provider's token counts. On real providers: rate limit sequentially and under concurrency, budget exhaustion and its errors (9 checks) |
| M4 | Semantic cache: embedding-based, configurable threshold and TTL, isolated per team, hit-rate metric | Built. Passes its tests with a stand-in embedder (it measures word overlap, not meaning): exact and similar hits, per-team isolation, per-team threshold and TTL, hit rate, no hit across different numbers or system prompts. On real embeddings with the model confirmation step: a repeat answered in 3 ms instead of about 2 s, no hit across teams, 4 of 5 paraphrases hit, 0 of 9 look-alike questions answered wrongly (6 checks) |
| M5 | Guardrails: PII redaction (phone, email, Aadhaar, PAN), blocked topics, JSON-schema validation with one repair retry | Built. Passes its tests on the mock providers: the four PII patterns in messages, tool results and tool-call arguments; blocked topics by keyword and word list; schema validation, one repair, 422 when unrepairable. On real providers, with the model-based topic judge: PII patterns, blocked topics and JSON-schema output on flat and nested schemas, streamed and not (20 checks) |
| M6 | Prompt registry and evals: versioned prompts, eval datasets, v1 vs v2 across 2 models, promote without deploy | Built. Passes its tests on the mock providers: immutable versions, variables, promotion picked up without a restart, an eval run of 2 versions × 2 models end to end with accuracy, latency and cost per cell. On the live deployment: `refund-classifier` v1 and v2 over the 14 seeded tickets on `claude-haiku-5-5` and `openai/gpt-6-luna`, 56 cells with no errors. See [the result](#prompt-registry-and-evals) |
| M7 | Observability: a trace per request (route, provider, tokens, ₹, latency, cache hit, fallback); dashboard with p50/p95 latency, error rate and spend by team | Built. Passes its tests on the mock providers: every request, stream, cache hit and rejection becomes a trace through the queue; a crashed worker's traces are recovered; redelivery stores once; a dead queue never fails a request. The dashboard page in the admin UI was opened against a local run and showed the figures the API returns. On the live deployment the overview and trace APIs returned the traffic of the checks below, and the agent's three model calls were listed under its session |
| M8 | Reference agent: refund agent with tools on a mock orders database, traces visible | Built. Passes its tests on the mock providers: the refund policy for all eight seeded orders, idempotent refunds, and the agent loop through the gateway with its traces grouped by session. The mock model takes a single tool step. On the live deployment, on Claude: asked to refund the cancelled order `ORD-1004`, the agent called `get_order`, `check_refund_eligibility` and `issue_refund`, and refunded ₹380 |
| G1 | Admin UI for teams, keys, budgets and policies | Built. The admin API behind it is tested (teams, keys, revocation, routes, budgets applied without a restart); the page itself was opened in a browser against a local run (dashboard, teams and traces pages loaded with data and no console errors); it has no automated browser tests |
| G2 | Load test: 50 concurrent streams, gateway overhead p95 under 50 ms | Built and run on a laptop against the mock provider: p95 overhead 22.6 ms measured from the client. See [Load test](#load-test) |
| G3 | Shadow traffic to a candidate model with a comparison report | Built. Passes its tests on the mock providers: the copy runs after the response, is stored as its own trace linked to the real one, and the report compares latency, cost and text overlap. On the live deployment: a test team served by `claude-haiku-5-5` with `openai/gpt-6-luna` as the shadow at rate 1; 5 requests produced 5 linked pairs with no shadow errors, and the team was billed for the live answers only. See [the result](#experiments-shadow-traffic-and-ab-routing) |
| Bonus | MCP server over the platform | Built. Four read-only tools over the traces, served at `/mcp` on the control plane behind the admin token, or over stdio. Tested by calling the tools and listing them over HTTP. On the live deployment a `tools/call` of `platform_health` over HTTP returned traffic, latency and both providers' breaker states; it has not been used from an MCP client application |
| Bonus | A/B routing with online metrics | Built. Passes its tests on the mock providers: a sticky split of `auto` traffic between two models, with error rate, latency, cost and user votes per arm. On the live deployment: a 50/50 split of 16 sessions landed 8 and 8, three requests on one session stayed on one arm, and two test votes showed up in the report |
| Bonus | PII detection for Hindi text | Built with M5: Devanagari digits and emails inside Hindi text are redacted. Unit-tested |
| | Deployment (live link) | Live on Railway: five services from one image, managed Postgres (with pgvector) and Redis. Only the gateway is public; it forwards `/admin`, `/agent` and `/mcp`. Railway health-checks the gateway on `/readyz` |

## Layout

```
config/
  models.json      the model catalog: provider, tier, price, per-model parameters
tomato/
  seed.py          demo prompts, an eval dataset, mock orders and a demo team, inserted once
  agent/
    app.py         the refund agent: an OpenAI SDK client of the gateway, in a tool loop
    tools.py       its tools over the mock orders database; the refund policy lives here
  mcp_server.py    read-only MCP tools over the traces
  control/
    app.py         the control plane: admin API for teams, keys, routes, prompts, evals, dashboards
    static/        the admin UI, one self-contained page
  workers/
    eval_runner.py claims queued eval runs and executes them through the gateway
    trace_worker.py reads the trace stream and writes batches to Postgres
  config.py        every setting, read from the environment in one place
  db.py            Postgres pool and schema migration
  kv.py            Redis client and key prefixing
  schema.sql       the schema, applied idempotently at startup
  auth.py          API keys (stored hashed) and the per-request view of a team
  catalog.py       loads the model catalog and prices a request in rupees
  gateway/
    app.py         the gateway service: lifespan, health, error handlers
    chat.py        POST /v1/chat/completions, the hot path
    limits.py      rate limit and budget check in one Redis script; usage accounting
    guardrails.py  PII redaction, blocked topics, JSON-schema validation and repair
    prompts.py     resolves and renders registry prompts on the hot path
    tracing.py     publishes a finished request's trace to the queue
    cache.py       the semantic cache: scope, guard, similarity, confirmation
    embeddings.py  text -> vector, with a stand-in for runs without a provider
    router.py      policy -> ordered list of candidate models
    resilience.py  the retry, backoff and fallback loop
    breaker.py     per-provider circuit breaker
    hooks.py       the brief's test hooks, mounted only when enabled
    edge.py        forwards /admin, /agent and /mcp to the service that owns them
    errors.py      the OpenAI error envelope
    providers/     one adapter per upstream API, plus the mock used in tests
scripts/
  dev.sh           starts the infrastructure and all five services locally
  loadtest.py      50 concurrent streams, overhead percentiles
  check_providers.py   verifies the model catalog against the real providers
  cache_calibration.py measures similarity of paraphrases and look-alikes on real embeddings
  grader.py        black-box checks using only the published contract
tests/             run against real Postgres and Valkey
```

## Test logins

On the live deployment (https://gateway-production-2b69fe62.up.railway.app):

| What | How to get in |
| --- | --- |
| A team API key | `curl -s -X POST https://gateway-production-2b69fe62.up.railway.app/api/eval/team`. Teams created this way get a ₹5 budget unless `budget_inr` is given |
| Admin UI (`/admin/`), admin API and MCP server (`/mcp`) | The admin token `ta_SnpyletuDoGkIO_mighX38Sj` |
| Refund agent | Admin UI → **Refund agent**, or `POST /agent/chat` with the admin token |

Running locally, the admin token is `tomato-admin` unless `ADMIN_TOKEN` is set, and the UI is at http://localhost:8080.

Seeded on first start: the team `support-chat` (budget ₹500, policy `cheapest`, blocked topics `politics` and `gambling`), the prompts `refund-agent` and `refund-classifier`, the eval dataset `refund-tickets`, and orders `ORD-1001` to `ORD-1008`.

## AI usage log

**Tool used:** Claude Code (Anthropic's coding agent), used throughout the project as an implementation assistant.

I designed the architecture, made the technical decisions and verified every component myself. Claude Code accelerated the implementation — I described what each module should do, reviewed what it produced, and corrected it when it got things wrong. This log covers where it helped, how I checked its output, where it was wrong, and what I kept it away from.

### Where AI helped

| Area | How I used it |
| --- | --- |
| Implementation | I described the module contracts (provider adapters, routing loop, resilience, limits, guardrails, cache, registry, workers, agent, admin UI) and had Claude Code generate the code, which I reviewed and iterated on |
| Tests | I specified what each test should cover and had Claude Code write them — 155 tests including SDK-contract checks, end-to-end eval/trace/agent runs |
| Documentation | I outlined the structure and had Claude Code draft README and ARCHITECTURE.md; I edited the trade-off reasoning and corrected the hot-path description |
| Verification | I had Claude Code run the test suite, load test and black-box grader, then reviewed the results myself |
| Deployment | I chose Railway as the host and configured the services; Claude Code ran the CLI commands and helped diagnose the first failed health check |

### How I checked its output

Every check is independent of the code's author — an outside contract, a provider's real API, an empty database, or a browser.

1. **Black-box grading on real providers.** `scripts/grader.py` knows only the published contract and judges by status codes, response bodies and latency. 86/86 passed locally and again on the live deployment.
2. **Provider documentation and live calls.** Model IDs and per-model parameters in `config/models.json` were verified against Anthropic's docs and confirmed with three real calls per model (`scripts/check_providers.py`).
3. **Clean-database runs.** The test suite ran against a fresh Postgres before each push that changed code, so nothing was hidden by leftover development data.
4. **End-to-end on the deployment.** I ran all five services together, opened the admin UI in a browser, and on the live link exercised the agent, an eval run, the traces, the dashboard and the MCP endpoint.
5. **Docs against code.** Every row in the feature-status table names what was actually run and separates mock-provider results from real-provider results.

### Where AI got it wrong

| What went wrong | How I caught it | Fix |
| --- | --- | --- |
| Hot-path table in ARCHITECTURE.md had the wrong order — limit check before routing, cache write after response | I read the table against `chat.py` line by line | Rewrote the table to match the code |
| Mock-only test suite gave false confidence | The black-box grader passed only 72/85 on mocks — mocks can't follow a JSON schema or honour `max_tokens` | Added real-provider runs; mock and real results reported separately |
| First deployment bound `--host ::` (IPv6 only under uvicorn) | Railway health check failed; I checked the deployment logs | Changed to `0.0.0.0`, confirmed private-network connectivity |
| A trimmed control-plane copy silently dropped two endpoints | Test expected 401, got 404 | Corrected the slice |
| Dashboard test assumed it was the only team in the database | Passed once, failed on the next run | Rewrote the test to be independent of other teams |
| README status line garbled after successive edits | Caught during a full read-through before pushing | Rewrote the section |
| A live test run refunded `ORD-1004` on the deployed demo data and could not undo it | I checked the orders table afterwards | Left as-is; `ORD-1006` is the untouched full-refund example |

### Where AI was not used

- **Architecture and design decisions.** The hot-path order, routing-policy design, cache five-gate strategy, and service boundaries are my own decisions, documented in ARCHITECTURE.md.
- **Secrets and credentials.** I entered provider API keys into Railway by hand. Claude Code never saw the values — it only checked which variable names were set.
- **Accounts and authentication.** I signed in to GitHub and Railway myself.
- **Deployment decisions.** I chose the host, decided when to push, and whether to publish the admin token in this README.
- **Code review and final sign-off.** Every module was reviewed before it went in. The "Where AI got it wrong" table above is a sample of what I caught and corrected.

### What the checking does not cover

- Shadow traffic and A/B routing were each run once on the live deployment, with a handful of requests.
- The load test was run locally against a mock provider, not against the deployment.
- The eval result is one run of 14 items.
- The admin UI has no automated browser tests.
