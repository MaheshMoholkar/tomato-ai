# Tomato AI Platform

An internal LLM gateway for a company where many product teams call several LLM providers directly. One OpenAI-compatible API in front of the providers, with routing, fallbacks, caching, guardrails, budgets, a prompt registry, evals and tracing, plus a reference refund-resolution agent that runs on it.

**Status: work in progress.** The repository was just created; nothing below is built yet.

## Planned services

| Service | Role |
| --- | --- |
| Gateway (data plane) | OpenAI-compatible API, streaming and tool calls, on the hot path |
| Control plane + admin UI | Teams, API keys, budgets, routing policies, prompt registry |
| Trace pipeline | Gateway → queue → trace store, never blocks a request |
| Eval runner | Background jobs comparing prompt versions and models |
| Reference app | Refund-resolution agent that reaches LLMs only through the gateway |

## Fixed contracts

These are used by automated tests and must be kept exactly.

- Header `X-Tomato-Chaos: fail-provider=<name>` makes the gateway treat that provider as failing for that request. The request must still succeed through fallback.
- `POST /api/eval/team` with optional `{"rpm", "budget_inr", "blocked_topics"}` creates a team with one key and returns `{"api_key"}`.
- `GET /api/eval/providers` returns `{"providers": ["<name>", ...]}`, the names the chaos header accepts.
- An unknown model name (for example `"model": "auto"`) routes by the team's policy.
- The eval hooks are enabled by an environment flag on the deployment.

## Feature status

| ID | Feature | Status |
| --- | --- | --- |
| M1 | Gateway: chat completions, SSE streaming, tool calls, 2+ providers, per-team API keys | Not started |
| M2 | Routing and resilience: per-route policy, fallback on 429/5xx/timeout, retries, backoff, circuit breaker | Not started |
| M3 | Budgets and rate limits: per-team token and ₹ budgets, per-key RPM, clear 429s, accurate usage accounting | Not started |
| M4 | Semantic cache: embedding-based, configurable threshold and TTL, isolated per team, hit-rate metric | Not started |
| M5 | Guardrails: PII redaction (phone, email, Aadhaar, PAN), blocked topics, JSON-schema validation with one repair retry | Not started |
| M6 | Prompt registry and evals: versioned prompts, eval datasets, v1 vs v2 across 2 models, promote without deploy | Not started |
| M7 | Tracing | Not started |
| M8 | Reference agent: refund agent with tools on a mock orders database, traces visible | Not started |
| G1 | Admin UI for teams, keys, budgets and policies | Not started |
| G2 | Load test: 50 concurrent streams, gateway overhead p95 under 50 ms | Not started |
| G3 | Shadow traffic to a candidate model with a comparison report | Not started |

## Setup

To be written once there is something to run. Configuration will be documented in `.env.example`.

## Test logins

To be added with the deployment.

## AI usage log

To be kept as the project is built.
