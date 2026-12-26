"""G2 load test: 50 concurrent streams, gateway overhead p95 (provider time excluded).

Start a gateway whose provider time is known exactly (the mock provider), e.g.

    ENABLE_MOCK_PROVIDER=1 ENABLE_EVAL_HOOKS=1 MOCK_LATENCY_MS=300 MOCK_TOKEN_DELAY_MS=20 \\
        uv run uvicorn tomato.gateway.app:app --port 8090

    uv run python scripts/loadtest.py --url http://localhost:8090 --provider-delay-ms 300

Two modes:
  sustained (default)  50 workers each keep one stream open, back to back, for
                       --seconds. This is "50 concurrent streams": what 50 chat
                       users look like.
  burst                all 50 requests arrive in the same millisecond, repeated
                       --rounds times. The worst case for a single process.

Overhead is measured from OUTSIDE the gateway: time to first byte seen by this
script, minus the mock's fixed delay before its first token. That includes
HTTP parsing and loopback network time, so it is an upper bound on what the
gateway adds. The gateway's own X-Tomato-Overhead-Ms header is shown next to it.
"""
import argparse
import asyncio
import statistics
import time

import httpx


def percentile(values: list[float], p: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(round(p / 100 * (len(ordered) - 1))))]


async def one_stream(client: httpx.AsyncClient, url: str, headers: dict, n: int, model: str) -> dict:
    body = {"model": model, "stream": True,
            "messages": [{"role": "user", "content": f"load test request number {n} please answer"}]}
    started = time.perf_counter()
    first_byte = None
    async with client.stream("POST", f"{url}/v1/chat/completions", json=body, headers=headers) as reply:
        async for _ in reply.aiter_bytes():
            if first_byte is None:
                first_byte = time.perf_counter()
        return {
            "status": reply.status_code,
            "ttfb_ms": ((first_byte or time.perf_counter()) - started) * 1000,
            "total_ms": (time.perf_counter() - started) * 1000,
            "overhead_ms": float(reply.headers.get("x-tomato-overhead-ms", "nan")),
            "provider": reply.headers.get("x-tomato-provider"),
        }


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:8090")
    parser.add_argument("--mode", choices=["sustained", "burst"], default="sustained")
    parser.add_argument("--concurrency", type=int, default=50)
    parser.add_argument("--seconds", type=float, default=20)
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--model", default="mock-small")
    parser.add_argument("--provider-delay-ms", type=float, default=300, help="the mock's MOCK_LATENCY_MS")
    parser.add_argument("--no-cache", action="store_true", help="send X-Tomato-Cache: off (skips the cache lookup)")
    args = parser.parse_args()

    limits = httpx.Limits(max_connections=args.concurrency * 2)
    async with httpx.AsyncClient(timeout=60, limits=limits) as client:
        team = (await client.post(f"{args.url}/api/eval/team", json={})).json()
        headers = {"Authorization": f"Bearer {team['api_key']}"}
        if args.no_cache:
            headers["X-Tomato-Cache"] = "off"
        await asyncio.gather(*[one_stream(client, args.url, headers, -i - 1, args.model) for i in range(10)])  # warm up

        results, counter, started = [], iter(range(10**9)), time.perf_counter()
        if args.mode == "burst":
            for _ in range(args.rounds):
                results += await asyncio.gather(*[
                    one_stream(client, args.url, headers, next(counter), args.model) for _ in range(args.concurrency)
                ])
        else:
            deadline = started + args.seconds

            async def worker(index: int) -> None:
                await asyncio.sleep(index / args.concurrency)  # ramp up over one second
                while time.perf_counter() < deadline:
                    results.append(await one_stream(client, args.url, headers, next(counter), args.model))

            await asyncio.gather(*[worker(i) for i in range(args.concurrency)])
        elapsed = time.perf_counter() - started

    ok = [r for r in results if r["status"] == 200]
    overhead = [r["overhead_ms"] for r in ok]
    client_overhead = [r["ttfb_ms"] - args.provider_delay_ms for r in ok]
    print(f"mode: {args.mode}, concurrency: {args.concurrency}, streams: {len(results)}, ok: {len(ok)}, "
          f"throughput: {len(results) / elapsed:.0f} streams/s")
    print(f"{'':28}{'p50':>9}{'p95':>9}{'p99':>9}{'max':>9}")
    for label, values in (("overhead, client-measured", client_overhead), ("overhead, gateway header", overhead),
                          ("total stream time", [r["total_ms"] for r in ok])):
        print(f"{label:28}{statistics.median(values):9.1f}{percentile(values, 95):9.1f}"
              f"{percentile(values, 99):9.1f}{max(values):9.1f}")
    verdict = "PASS" if percentile(client_overhead, 95) < 50 else "FAIL"
    print(f"all times in ms. target: client-measured overhead p95 < 50 ms -> {verdict}")


if __name__ == "__main__":
    asyncio.run(main())
