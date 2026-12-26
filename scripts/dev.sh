#!/usr/bin/env bash
# Run the whole platform locally: infra in Docker, the five services as processes.
#   scripts/dev.sh          start everything (Ctrl-C stops it all)
set -euo pipefail
cd "$(dirname "$0")/.."
docker compose up -d --wait postgres valkey
mkdir -p .logs
pids=()
start() { echo "starting $1"; shift; "$@" > ".logs/$name.log" 2>&1 & pids+=($!); }
name=control;      start control      uv run uvicorn tomato.control.app:app --port 8081
sleep 2  # the control plane seeds demo data first
name=gateway;      start gateway      uv run uvicorn tomato.gateway.app:app --port 8080
name=trace-worker; start trace-worker uv run python -m tomato.workers.trace_worker
name=eval-runner;  start eval-runner  uv run python -m tomato.workers.eval_runner
sleep 2  # the agent needs the gateway
name=agent;        start agent        uv run uvicorn tomato.agent.app:app --port 8082
trap 'kill "${pids[@]}" 2>/dev/null' EXIT INT TERM
echo "Platform is up: http://localhost:8080  (admin token: see ADMIN_TOKEN in .env)   logs: .logs/"
wait
