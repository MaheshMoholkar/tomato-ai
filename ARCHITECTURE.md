# Architecture

Tomato AI Platform is five small services around two stores. One of them, the gateway, is on the path of every LLM request. The others exist so the gateway never has to wait for them.

> Everything described here is built and covered by tests on mock providers; the gateway path (M1 to M5) has also been checked against two real providers. Figures are given only where they were measured from this repository. It is deployed on Railway as five services from one image with managed Postgres and Redis; the README's feature status says what was checked there.

## Diagram

```mermaid
flowchart LR
    subgraph callers [Callers]
        app[Product team apps<br/>OpenAI SDK]
        agent[Refund agent<br/>reference app]
        admin[Admin in a browser<br/>or an MCP client]
    end

    subgraph dp [Data plane · hot path]
        gw[Gateway<br/>auth · limits · guardrails<br/>routing · cache · fallback]
    end

    subgraph cp [Control plane · off the hot path]
        control[Control plane<br/>admin API · UI · MCP]
        tracer[Trace worker]
        evals[Eval runner]
    end

    redis[(Redis / Valkey<br/>rate limits · budgets<br/>exact cache · trace stream)]
    pg[(Postgres + pgvector<br/>config · prompts · evals<br/>traces · semantic cache)]
    p1[LLM provider A]
    p2[LLM provider B]

    app -->|/v1/chat/completions| gw
    agent -->|/v1/chat/completions| gw
    admin -->|/admin, /mcp, /agent| gw
    gw -. forwards non-LLM paths .-> control
    gw -. forwards /agent .-> agent
    gw --> p1
    gw --> p2
    gw <--> redis
    gw -->|config on cache miss<br/>vector search| pg
    gw -->|XADD trace| redis
    redis -->|consumer group| tracer
    tracer -->|batched inserts| pg
    control <--> pg
    control -->|live spend| redis
    evals -->|claim jobs, store results| pg
    evals -->|eval requests| gw
```

The gateway is the only public service. Paths it does not own (`/admin`, `/agent`, `/mcp`) are forwarded to the service that does ([edge.py](tomato/gateway/edge.py)), so the whole platform has one URL.

## The hot path

`POST /v1/chat/completions`, in order ([chat.py](tomato/gateway/chat.py), `_handle`):

| Step | Store touched | Fails how |
| --- | --- | --- |
| 1. Authenticate (5 s in-memory cache), read and validate the body | Postgres on a miss | 401 / 400 / 413 |
| 2. Route: policy → ordered candidates. Pure computation, done first so the budget hold can be priced at the planned model | none | 503 if no provider is configured |
| 3. Rate limit + budget (spend plus in-flight holds), one Lua script | Redis | 429. If Redis is down: allow (fail open) |
| 4. Prompt registry lookup (5 s cache) | Postgres on a miss | 404 / 400 |
| 5. PII redaction | none | cannot fail |
| 6. Blocked topics: keyword, then small-model judge | Redis verdict cache, provider | 400. If the judge fails: allow |
| 7. JSON schema: screen it, add the instruction | none | 400 |
| 8. Cache: exact (Redis), then semantic (embedding + pgvector), then a small-model confirmation of every match that is not identical text | Redis, provider, Postgres | any failure is a cache miss |
| 9. Provider call: retry, fallback, circuit breaker. Usage is recorded as each call returns | provider, Redis | 503 when every candidate failed |
| 10. JSON-schema validation, one repair call | provider | 422 |
| Write the cache entry. Waited for, at most 0.5 s, so an immediate repeat hits; past that it finishes in the background | Redis, Postgres | a failed write is a later miss |
| **Response ends. The hot path ends here.** | | |
| Publish trace, shadow call | Redis, provider | dropped silently |

Rule used to draw the line: **money is synchronous, telemetry is asynchronous.**

For streams, the HTTP response is not started until a provider has produced its first chunk. Until that moment fallback is invisible to the caller. After it, a failure is reported as an error event inside the stream.

## Data model

The definitions live in [schema.sql](tomato/schema.sql). Every table below exists today.

| Table | Purpose | Key points |
| --- | --- | --- |
| `teams` | One row per product team | Budgets, blocked topics, default policy, cache settings |
| `api_keys` | Keys per team | Stores `sha256(key)` only. Per-key RPM. Revocable |
| `routes` | Per-route policy inside a team | `(team_id, name) → policy` |
| `prompts`, `prompt_versions` | Prompt registry | Versions are immutable. `prompts.live_version` is the promote switch |
| `eval_datasets`, `eval_items` | Eval inputs and expected answers | |
| `eval_runs`, `eval_results` | The job queue and the result grid | Claimed with `FOR UPDATE SKIP LOCKED` |
| `traces` | One row per request | Primary key is the completion id the caller received. Redacted request and response |
| `semantic_cache` | Cached answers with embeddings | Partitioned logically by `(team_id, scope, guard)` |
| `orders`, `refunds` | Mock data for the refund agent | `refunds.order_id` is UNIQUE, which makes refunds idempotent |

Redis keys, all under one prefix (see `kv.k`):

| Key | Type | Purpose |
| --- | --- | --- |
| `rl:{key_id}` | sorted set | Sliding 60 s window of request timestamps |
| `spend:{team}:{YYYYMM}`, `tokens:{team}:{YYYYMM}` | number | Monthly budget counters |
| `holds:{team}` | sorted set | Estimated cost of requests still in flight; entries expire after two minutes |
| `stats:{team}:{YYYYMM}` | hash | Request counters behind `GET /v1/usage` |
| `cache:{team}:{hash}` | string, TTL | Exact-match cache tier |
| `traces` | stream | The trace queue, capped at 100,000 entries |
| `agent:{session}` | string, TTL | Refund agent conversation history |

## Trade-offs

Each row is a decision that could reasonably have gone the other way.

| Decision | Chosen | Gave up | Why |
| --- | --- | --- | --- |
| Language | Python with FastAPI, fully async | Raw throughput per core (Go would be faster) | The gateway's time is spent waiting on providers, not computing. Official provider SDKs and one language across all five services |
| Stores | Postgres and Redis only | Specialised stores (ClickHouse for traces, a dedicated vector database) | Two things to run, deploy and reason about. Each can be swapped later behind the code that owns it |
| Schema migrations | One idempotent `schema.sql` applied at startup under an advisory lock | Versioned, reversible migrations | No migration tool to operate during a five-day build; every service can start in any order |
| Queries | Plain SQL through asyncpg, no ORM | Model classes and query building | The hot path runs a handful of known queries; seeing the SQL makes their cost obvious |
| Internal request format | OpenAI's format everywhere; adapters translate at the edge | Provider-specific features | One dialect keeps the pipeline simple; callers already speak it |
| API key storage | `sha256(key)` only, with a short prefix kept for display | Showing a key again after it is created | A database leak does not leak usable keys. SHA-256 rather than bcrypt because keys are long random strings, so there is nothing to brute-force, and the lookup is on the hot path |
| Provider SDK retries | Turned off (`max_retries=0`) | The SDKs' built-in retry behaviour | Retries, backoff and fallback are the gateway's decision; a hidden retry would double the caller's wait and blur the failure counts |
| Streaming start | Hold the response until the first chunk with content | A few milliseconds before the first byte | A provider that fails at the start is still an ordinary HTTP error, not a broken 200 |
| Circuit breaker state | In process memory | Fleet-wide detection: each replica learns of an outage separately | No network call on the hot path |
| Circuit breaker shape | Opens after 5 failures in a 30 s sliding window; after a 20 s cooldown one request probes; success closes it, failure reopens it | Faster reaction from a lower threshold | A window forgets old failures, so a provider with occasional errors is never locked out; one probe means a recovering provider is not hit by a burst |
| Retry policy | One same-provider retry for 5xx and dropped connections; none for timeouts or 429; a failed provider is not revisited in the request | A provider that would have recovered on a second try | A second timeout doubles the caller's wait; a 429 means stop adding load |
| Backoff | Exponential with full jitter | A predictable delay | Gateways that failed together do not retry together |
| Fallback order | The next candidate is always on a different provider | Staying on the preferred vendor's second model | When a provider is down its other models are down too |
| All breakers open | Probe a skipped provider once before giving up | Strict adherence to the cooldown | An open breaker is a prediction; when the alternative is a certain error, test it |
| Chaos header | Raises a synthetic 503 at the exact point a real call would fail, only when the eval hooks are on | A separate test-only path | Retry, breaker and fallback run their real code, and the header cannot be used against production |
| Config freshness | Short in-memory cache of key and team config | Instant revocation and budget changes | Zero SQL per request in steady state |
| Budget enforcement | Admit on `spent + holds < budget`; each admitted request holds an estimate, priced at the planned model, until it is charged its real cost | A team near its limit is refused slightly early while requests are in flight; one request can still overshoot | A burst cannot overspend, and billing still uses exact provider numbers only |
| Limit check | One Lua script for rate limit, budget and hold | Readability of plain commands | Atomic across replicas in a single round trip |
| Rate limiter | Sliding-window log (sorted set) | Memory: one entry per request per minute | Exact, no burst at window edges, simple to explain |
| Redis down | Fail open on limits | Limits are unenforced during a Redis outage | An outage of the limiter should not be an outage of every team |
| Trace delivery | At-least-once queue + idempotent insert | Traces are dropped if the worker is down long enough to fill the stream cap | The gateway must never block on, or fail because of, telemetry |
| Trace store | Postgres | Query speed at very large volume | One database to run; fine at this scale; swap later behind the same queue |
| Eval job queue | A Postgres table, polled | Sub-second pickup | No extra moving part; `SKIP LOCKED` makes it safe |
| Shadow traffic | Sent after the response, as a background task, billed to nobody | A guaranteed sample (a shadow call is dropped if the process dies) | The caller's latency and bill must not depend on an experiment |
| A/B assignment | Hash of the session id, falling back to the key | Per-request randomisation | A conversation stays on one model |
| Feedback | Its own table, keyed by trace id | One row per request | A vote can arrive before the asynchronous trace is written |
| Refund policy | In the agent's tools, re-checked inside `issue_refund` | Flexibility to change policy by editing a prompt | The model proposes, the tool decides: a manipulated model cannot exceed the policy |
| Refund idempotency | `UNIQUE (order_id)` on refunds with `ON CONFLICT DO NOTHING` | More than one refund per order | A retried tool call cannot pay twice |
| Prompt versions | Immutable rows; "promote" moves one pointer | Editing a prompt in place | An eval result stays reproducible, and a rollback is the same one-row update as a promotion |
| Evals go through the gateway | Each eval cell is an ordinary request with an internal team's key | A direct, cheaper path to the providers | Evals are limited, billed and (later) traced like any other team, and they measure what callers actually get |
| Eval isolation | Cache off and fallback off for eval requests | Resilience during a run | A cached or fallen-back answer would be scored against the wrong model |
| Vector search | Exact scan within a `(team, scope, guard)` partition | Speed on one very large partition | Approximate indexes can skip rows under a filter; exact is always right and partitions are small |
| Cache guard | Numbers, ids and negation must match exactly before similarity is considered | Questions that differ only in number formatting miss | Deterministic, free, and catches the case embeddings are worst at (order 1234 vs 1235) without a model call |
| Cache matching | A similarity floor, then a small model confirms every match that is not identical text | A short model call per uncertain candidate, even rejected ones | Paraphrases and different questions overlap in similarity, so no threshold alone is safe. Embeddings propose; a model disposes |
| Cache write | Awaited before the response ends, capped at half a second | A few milliseconds on a miss | A caller who repeats a question immediately gets a hit |
| Structured output | Prompt instruction + validate + one repair | Providers' native constrained decoding | Works identically on every provider |
| Schema + stream | Buffer, validate, then replay as a stream | Token-by-token streaming for schema requests | Cannot validate a document that is still arriving |
| PII redaction | One-way: the provider sees `[PHONE]` and so does the caller | A reply that could address the customer by their own details (the reversible design: restore values on the way back) | Nothing downstream ever holds the original, which is simple to reason about and to prove in a test |
| PII patterns | Favour recall: normalise digits and strip invisible characters before matching, with an exception for labelled identifiers | Some false positives on long numbers | A missed phone number is a leak; an over-redacted number is an inconvenience |
| Blocked-topic tiers | Topic named → block; else model judge; word list only when the judge is unreachable | Instant decisions for implied topics | A word list blocks innocent sentences; the judge reads meaning. The list keeps common policies enforced through a judge outage |
| Blank answers | A reply with no text and no tool call is retried once on another provider, without marking the first as unhealthy | One extra call in a rare case | An empty 200 is useless to the caller but is not an outage |
| One public URL | Gateway forwards `/admin`, `/agent`, `/mcp` | The gateway process handles a little non-LLM traffic | One link to deploy and share |
| Admin UI | One static HTML page calling the admin API | A component framework and a build step | Nothing to build or deploy separately; every screen is backed by an API a script can call too |
| Health endpoints | `/healthz` for liveness, `/readyz` for both stores | One endpoint | A restart does not fix a database outage, so the orchestrator must tell "process dead" from "dependency down" |

## Failure behaviour

| What fails | What callers see |
| --- | --- |
| One provider (errors, timeouts, 429s) | Nothing. Retried, then served by another provider. Breaker opens after 5 faults in 30 s |
| Every provider | 503 `all_providers_failed` listing what was tried |
| Redis | Requests still served. Rate limits and budgets unenforced, exact cache off, traces lost |
| Postgres | Requests from keys already cached are served briefly, then fail on key lookup. Semantic cache becomes a miss |
| Control plane | Nothing. Admin UI is down; traffic is unaffected |
| Trace worker | Nothing. Traces queue in Redis and are written when it returns |
| Eval runner | Nothing. Runs stay queued |

## Scaling

The gateway is stateless apart from the breaker state and the latency averages, so it scales by adding processes or replicas behind a load balancer. Rate limits, budgets and the cache already live in Redis and Postgres, so replicas agree on them.

One process on a laptop held 50 concurrent streams at about 90 streams per second with a p95 overhead of 22.6 ms (see the README's load test). The following is reasoning about what gives way first at ten times that, not a measurement:

| What | Why it is first | The fix |
| --- | --- | --- |
| The single Python process | One event loop does all JSON parsing, redaction and SSE framing; CPU saturates before any store does | Several workers per machine, then replicas |
| The semantic cache lookup | Each miss costs an embedding and an exact vector scan; it was most of the measured overhead even with the local stand-in embedder, and a real embedding API adds a network call | Skip it for routes that rarely repeat; an approximate index once partitions grow |
| The Postgres pool | 20 connections per gateway process, shared by cache search and config misses | A pooler in front of Postgres; a read replica for the cache |
| The trace stream | Capped at 100,000 entries; a slow worker drops the oldest traces | More trace workers on the same consumer group; a columnar trace store behind the same queue |
