"""A black-box grader: what an outside tester could check, knowing only the brief.

    uv run python scripts/grader.py [--url http://localhost:8080] [--only cache,guardrails]

It uses ONLY the published contract:
    POST /v1/chat/completions   (through the stock OpenAI SDK)
    POST /api/eval/team         GET /api/eval/providers
    X-Tomato-Chaos: fail-provider=<name>        "model": "auto"

and judges ONLY by status codes, response bodies and latency. It never reads
our own X-Tomato-* response headers, because a real grader would not know
them. Run it against real providers (ENABLE_MOCK_PROVIDER=0); it costs a few
rupees. Each check prints PASS, FAIL or INFO (a measurement, not a verdict).
"""
import argparse
import concurrent.futures
import json
import re
import sys
import time

import httpx
import jsonschema
import openai

results: list[tuple[str, str, str]] = []
section = ""


def record(status: str, name: str, detail: str = "") -> None:
    results.append((section, status, name))
    print(f"  {status:4} {name}" + (f"  [{detail}]" if detail else ""), flush=True)


def check(name: str, condition: bool, detail: str = "") -> bool:
    record("PASS" if condition else "FAIL", name, detail)
    return bool(condition)


def info(name: str, detail: str) -> None:
    record("INFO", name, detail)


class Grader:
    def __init__(self, url: str):
        self.url = url.rstrip("/")
        self.http = httpx.Client(timeout=120)

    def team(self, **options) -> openai.OpenAI:
        reply = self.http.post(f"{self.url}/api/eval/team", json=options)
        reply.raise_for_status()
        return openai.OpenAI(base_url=f"{self.url}/v1", api_key=reply.json()["api_key"], max_retries=0, timeout=120)

    def raw(self, client: openai.OpenAI, body: dict, headers: dict | None = None) -> httpx.Response:
        return self.http.post(f"{self.url}/v1/chat/completions", json=body,
                              headers={"Authorization": f"Bearer {client.api_key}", **(headers or {})})

    def ask(self, client, text: str, **kwargs):
        started = time.perf_counter()
        completion = client.chat.completions.create(
            model=kwargs.pop("model", "auto"), messages=[{"role": "user", "content": text}], **kwargs)
        return completion, (time.perf_counter() - started) * 1000


TOOLS = [{"type": "function", "function": {
    "name": "get_order_status", "description": "Get the delivery status of an order.",
    "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}}, "required": ["order_id"]}}}]


# ------------------------------------------------------------- contract
def contract(g: Grader) -> list[str]:
    reply = g.http.post(f"{g.url}/api/eval/team", json={})
    check("POST /api/eval/team {} returns an api_key", reply.status_code == 200 and "api_key" in reply.json())
    check("POST /api/eval/team with no body works", g.http.post(f"{g.url}/api/eval/team").status_code == 200)
    full = g.http.post(f"{g.url}/api/eval/team", json={"rpm": 10, "budget_inr": 5, "blocked_topics": ["politics"]})
    check("POST /api/eval/team with all three options works", full.status_code == 200 and "api_key" in full.json())
    providers = g.http.get(f"{g.url}/api/eval/providers").json().get("providers", [])
    check("GET /api/eval/providers lists at least 2 providers", len(providers) >= 2, str(providers))
    check("no mock provider is exposed", not any("mock" in p for p in providers), str(providers))
    return providers


# ---------------------------------------------------------- gateway API
def gateway_api(g: Grader) -> None:
    client = g.team()
    completion, _ = g.ask(client, "Reply with the single word: pong")
    choice = completion.choices[0]
    check("non-stream: OpenAI shape", completion.object == "chat.completion" and choice.message.role == "assistant"
          and bool(completion.id) and bool(completion.model) and isinstance(completion.created, int))
    check("non-stream: answer is sensible", "pong" in (choice.message.content or "").lower(), choice.message.content)
    check("non-stream: finish_reason is stop", choice.finish_reason == "stop", str(choice.finish_reason))
    usage = completion.usage
    check("usage: present and adds up", usage is not None and usage.prompt_tokens > 0 and usage.completion_tokens > 0
          and usage.total_tokens == usage.prompt_tokens + usage.completion_tokens, str(usage))

    for name in ("gpt-4o", "some-unknown-model-xyz"):
        try:
            done, _ = g.ask(client, f"Say ok ({name})", model=name)
            check(f"unknown model '{name}' routes by policy", bool(done.choices[0].message.content))
        except openai.APIError as error:
            check(f"unknown model '{name}' routes by policy", False, str(error)[:120])

    done = client.chat.completions.create(model="auto", temperature=0.2, top_p=0.9, max_tokens=64, user="grader", messages=[
        {"role": "system", "content": "You always answer in exactly one word, in uppercase."},
        {"role": "user", "content": "What colour is a ripe tomato?"}])
    check("system prompt and sampling params are accepted", "RED" in (done.choices[0].message.content or ""),
          done.choices[0].message.content)

    reply = g.raw(client, {"model": "auto", "messages": [{"role": "developer", "content": "Be brief."}, {"role": "user", "content": "Say ok."}],
                          "temperature": 0, "top_p": 1, "n": 1, "seed": 7, "presence_penalty": 0, "frequency_penalty": 0, "user": "grader@example.com",
                          "metadata": {"suite": "grader"}, "store": False, "max_completion_tokens": 30, "a_field_from_the_future": True})
    check("common OpenAI settings and unknown fields are accepted", reply.status_code == 200, f"HTTP {reply.status_code} {reply.text[:100]}")
    team_reply = g.http.post(f"{g.url}/api/eval/team", json={})
    check("eval hook returns exactly {api_key}", set(team_reply.json()) == {"api_key"}, str(sorted(team_reply.json())))

    done = client.chat.completions.create(model="auto", messages=[
        {"role": "user", "content": "My favourite dish is dosa. Remember it."},
        {"role": "assistant", "content": "Noted: dosa."},
        {"role": "user", "content": [{"type": "text", "text": "What is my favourite dish? One word."}]}])
    check("multi-turn history and content-parts input", "dosa" in (done.choices[0].message.content or "").lower())

    done, _ = g.ask(client, "Write a 300 word essay about rice.", max_tokens=16)
    check("max_tokens is honoured (finish_reason length)", done.choices[0].finish_reason == "length"
          and done.usage.completion_tokens <= 40, f"{done.choices[0].finish_reason}, {done.usage.completion_tokens} tokens")

    # streaming
    stream = client.chat.completions.create(
        model="auto", stream=True, stream_options={"include_usage": True},
        messages=[{"role": "user", "content": "Count from 1 to 20, separated by commas."}])
    pieces, finish, stream_usage, first_role = [], None, None, None
    for chunk in stream:
        if chunk.usage:
            stream_usage = chunk.usage
        for c in chunk.choices:
            first_role = first_role or c.delta.role
            if c.delta.content:
                pieces.append(c.delta.content)
            finish = c.finish_reason or finish
    text = "".join(pieces)
    check("stream: content arrives in several chunks", len(pieces) > 1, f"{len(pieces)} content chunks")
    check("stream: text is complete", "20" in text and "1" in text, text[:60])
    check("stream: first delta has role, last has finish_reason", first_role == "assistant" and finish == "stop")
    check("stream: usage chunk when requested", stream_usage is not None and stream_usage.total_tokens > 0, str(stream_usage))

    raw = g.http.post(f"{g.url}/v1/chat/completions", headers={"Authorization": f"Bearer {client.api_key}"},
                      json={"model": "auto", "stream": True, "messages": [{"role": "user", "content": "Say hi"}]})
    lines = [line for line in raw.text.splitlines() if line.startswith("data: ")]
    check("stream: SSE content type and [DONE] terminator",
          raw.headers["content-type"].startswith("text/event-stream") and lines[-1] == "data: [DONE]")
    check("stream: no usage-only chunk unless asked", all(json.loads(line[6:]).get("choices") for line in lines[:-1]))

    # tools
    done = client.chat.completions.create(model="auto", tools=TOOLS,
                                          messages=[{"role": "user", "content": "Where is my order ORD-7781?"}])
    message = done.choices[0].message
    ok = bool(message.tool_calls) and done.choices[0].finish_reason == "tool_calls"
    arguments = json.loads(message.tool_calls[0].function.arguments) if ok else {}
    check("tools: model returns a tool call with JSON arguments",
          ok and message.tool_calls[0].function.name == "get_order_status" and arguments.get("order_id") == "ORD-7781",
          str(arguments))
    if ok:
        final = client.chat.completions.create(model="auto", tools=TOOLS, messages=[
            {"role": "user", "content": "Where is my order ORD-7781?"},
            {"role": "assistant", "content": message.content,
             "tool_calls": [{"id": c.id, "type": "function", "function": {"name": c.function.name, "arguments": c.function.arguments}}
                            for c in message.tool_calls]},
            {"role": "tool", "tool_call_id": message.tool_calls[0].id, "content": '{"status": "out for delivery", "eta_minutes": 12}'}])
        answer = final.choices[0].message.content or ""
        check("tools: tool result round trip produces an answer", "12" in answer or "out for delivery" in answer.lower(), answer[:80])

    stream = client.chat.completions.create(model="auto", tools=TOOLS, stream=True,
                                            messages=[{"role": "user", "content": "Track order ORD-4410 for me."}])
    name, arguments, finish = "", "", None
    for chunk in stream:
        for c in chunk.choices:
            for call in c.delta.tool_calls or []:
                name += call.function.name or ""
                arguments += call.function.arguments or ""
            finish = c.finish_reason or finish
    try:
        parsed = json.loads(arguments)
    except json.JSONDecodeError:
        parsed = {}
    check("tools: streamed tool call assembles into valid JSON", name == "get_order_status" and parsed.get("order_id") == "ORD-4410"
          and finish == "tool_calls", f"{name} {arguments} {finish}")

    done = client.chat.completions.create(
        model="auto", tools=TOOLS, tool_choice={"type": "function", "function": {"name": "get_order_status"}},
        messages=[{"role": "user", "content": "Hello there, order ORD-1."}])
    check("tools: forced tool_choice is honoured", bool(done.choices[0].message.tool_calls))
    done = client.chat.completions.create(model="auto", tools=TOOLS, tool_choice="none",
                                          messages=[{"role": "user", "content": "Where is order ORD-9?"}])
    check("tools: tool_choice none returns text", not done.choices[0].message.tool_calls and bool(done.choices[0].message.content))

    done = client.chat.completions.create(model="auto", tools=TOOLS,
                                          messages=[{"role": "user", "content": "What is the status of order 9876543210?"}])
    calls = done.choices[0].message.tool_calls or []
    check("tools: a numeric order id reaches the tool intact (not mistaken for a phone number)",
          bool(calls) and json.loads(calls[0].function.arguments).get("order_id") == "9876543210",
          calls[0].function.arguments if calls else "no tool call")

    done = client.chat.completions.create(model="auto", tools=TOOLS, messages=[
        {"role": "user", "content": "Check the status of both ORD-100 and ORD-200. Call the tool once for each order."}])
    calls = done.choices[0].message.tool_calls or []
    if len(calls) >= 2:
        history = [{"role": "user", "content": "Check the status of both ORD-100 and ORD-200. Call the tool once for each order."},
                   {"role": "assistant", "content": done.choices[0].message.content, "tool_calls": [
                       {"id": c.id, "type": "function", "function": {"name": c.function.name, "arguments": c.function.arguments}} for c in calls]}]
        for c in calls:
            late = "ORD-200" in c.function.arguments
            history.append({"role": "tool", "tool_call_id": c.id, "content": json.dumps({"status": "delayed" if late else "delivered"})})
        final = client.chat.completions.create(model="auto", tools=TOOLS, messages=history)
        answer = (final.choices[0].message.content or "").lower()
        check("tools: two parallel tool calls and their results round trip", "delayed" in answer and "delivered" in answer, answer[:90])
    else:
        info("tools: parallel tool calls", f"model made {len(calls)} call(s) in one turn; round trip of several not exercised")

    done = client.chat.completions.create(model="auto", stop=["5"], max_completion_tokens=60,
                                          messages=[{"role": "user", "content": "Count from 1 to 9 separated by spaces."}])
    text = done.choices[0].message.content or ""
    check("stop sequence and max_completion_tokens are honoured", "6" not in text and "1" in text, text)

    stream = client.chat.completions.create(model="auto", stream=True, messages=[
        {"role": "user", "content": "Reply with exactly this and nothing else: नमस्ते 🍅 ₹250"}])
    text = "".join(c.delta.content or "" for chunk in stream for c in chunk.choices)
    check("stream: Unicode (Hindi, emoji, ₹) survives chunking", "नमस्ते" in text and "🍅" in text and "₹250" in text, text[:40])

    with concurrent.futures.ThreadPoolExecutor(20) as pool:
        codes = list(pool.map(lambda i: g.raw(client, {"model": "auto", "max_tokens": 12,
                     "messages": [{"role": "user", "content": f"Reply with the number {i} only."}]}).status_code, range(20)))
    check("20 concurrent requests all succeed", codes.count(200) == 20, str(sorted(set(codes))))

    models = client.models.list()
    check("GET /v1/models works through the SDK", any(m.id == "auto" for m in models.data), f"{len(models.data)} models")

    # errors
    check("missing key -> 401", g.http.post(f"{g.url}/v1/chat/completions", json={"model": "auto", "messages": []}).status_code == 401)
    try:
        openai.OpenAI(base_url=f"{g.url}/v1", api_key="tk_definitely_wrong", max_retries=0).chat.completions.create(
            model="auto", messages=[{"role": "user", "content": "hi"}])
        check("wrong key -> AuthenticationError", False)
    except openai.AuthenticationError:
        check("wrong key -> AuthenticationError", True)
    bad = g.raw(client, {"model": "auto"})
    check("missing messages -> 400 with error object", bad.status_code == 400 and "error" in bad.json(), bad.text[:80])
    bad = g.http.post(f"{g.url}/v1/chat/completions", content=b"{not json", headers={"Authorization": f"Bearer {client.api_key}"})
    check("invalid JSON -> 400", bad.status_code == 400)
    auth = {"Authorization": f"Bearer {client.api_key}", "Content-Type": "application/json"}
    bad = g.http.post(f"{g.url}/v1/chat/completions", headers=auth,
                      content=b'{"model":"auto","temperature":NaN,"messages":[{"role":"user","content":"hi"}]}')
    check("NaN in the body -> 400, not a 5xx", bad.status_code == 400, f"HTTP {bad.status_code}")
    bad = g.http.post(f"{g.url}/v1/chat/completions", headers=auth,
                      content=b'{"model":"auto","messages":[{"role":"user","content":"lone surrogate \\ud83d here"}]}')
    check("lone surrogate in the body -> 400, not a 5xx", bad.status_code == 400, f"HTTP {bad.status_code}")
    bad = g.raw(client, {"model": "auto", "messages": [{"role": "user", "content": "x"}],
                         "response_format": {"type": "json_schema", "json_schema": {"name": "x", "schema": {"type": "nonsense"}}}})
    check("invalid JSON schema -> 400", bad.status_code == 400, f"HTTP {bad.status_code}")
    after = g.raw(client, {"model": "auto", "max_tokens": 10, "messages": [{"role": "user", "content": "Say ok after bad input"}]})
    check("bad input did not harm later requests", after.status_code == 200)


# ------------------------------------------------- routing & resilience
def resilience(g: Grader, providers: list[str]) -> None:
    client = g.team()
    for provider in providers:
        chaos = {"X-Tomato-Chaos": f"fail-provider={provider}"}
        reply = g.raw(client, {"model": "auto", "messages": [{"role": "user", "content": f"Say ok. ({provider} down)"}]}, chaos)
        check(f"chaos {provider}: request still succeeds", reply.status_code == 200
              and bool(reply.json()["choices"][0]["message"]["content"]), f"HTTP {reply.status_code}")
        reply = g.raw(client, {"model": "auto", "stream": True, "messages": [{"role": "user", "content": f"Say ok. ({provider} down, stream)"}]}, chaos)
        check(f"chaos {provider}: stream still succeeds", reply.status_code == 200 and "data: [DONE]" in reply.text)
        reply = g.raw(client, {"model": "auto", "tools": TOOLS, "messages": [{"role": "user", "content": f"Where is order ORD-55? ({provider})"}]}, chaos)
        check(f"chaos {provider}: tool calls still work", reply.status_code == 200
              and bool(reply.json()["choices"][0]["message"].get("tool_calls")), f"HTTP {reply.status_code}")

    # circuit breaker: hammer one provider, then everything must still work, quickly
    victim = providers[0]
    chaos = {"X-Tomato-Chaos": f"fail-provider={victim}"}
    timings = []
    for i in range(8):
        started = time.perf_counter()
        reply = g.raw(client, {"model": "auto", "max_tokens": 20, "messages": [{"role": "user", "content": f"Say ok {i}"}]}, chaos)
        timings.append((time.perf_counter() - started) * 1000)
        if reply.status_code != 200:
            check(f"breaker: 8 chaos requests against {victim} all succeed", False, f"request {i}: HTTP {reply.status_code}")
            break
    else:
        check(f"breaker: 8 chaos requests against {victim} all succeed", True,
              f"first {timings[0]:.0f} ms, last three avg {sum(timings[-3:]) / 3:.0f} ms")
    for provider in providers[1:]:
        reply = g.raw(client, {"model": "auto", "max_tokens": 20, "messages": [{"role": "user", "content": "Say ok after breaker"}]},
                      {"X-Tomato-Chaos": f"fail-provider={provider}"})
        check(f"breaker: with {victim} tripped, chaos on {provider} still succeeds", reply.status_code == 200, f"HTTP {reply.status_code}")
    reply = g.raw(client, {"model": "auto", "max_tokens": 20, "messages": [{"role": "user", "content": "Say ok, no chaos"}]})
    check("breaker: normal traffic unaffected afterwards", reply.status_code == 200)

    reply = g.raw(client, {"model": "auto", "messages": [{"role": "user", "content": "everything is down"}]},
                  {"X-Tomato-Chaos": "fail-provider=" + ",".join(providers)})
    info("all providers failed at once", f"HTTP {reply.status_code} {reply.text[:90]}")
    check("all providers down -> clean 5xx with error object", reply.status_code >= 500 and "error" in reply.json())


# ---------------------------------------------------- budgets & limits
def limits(g: Grader) -> None:
    client = g.team(rpm=3)
    codes = [g.raw(client, {"model": "auto", "max_tokens": 10, "messages": [{"role": "user", "content": f"hi {i}"}]}).status_code for i in range(3)]
    over = g.raw(client, {"model": "auto", "messages": [{"role": "user", "content": "one too many"}]})
    check("rpm=3: first three pass, fourth is 429", codes == [200, 200, 200] and over.status_code == 429, f"{codes} then {over.status_code}")
    error = over.json().get("error", {}) if over.status_code == 429 else {}
    check("rpm 429: error object and Retry-After", bool(error.get("message")) and "retry-after" in over.headers, json.dumps(error)[:120])
    try:
        client.chat.completions.create(model="auto", messages=[{"role": "user", "content": "sdk"}])
        check("rpm 429: OpenAI SDK raises RateLimitError", False)
    except openai.RateLimitError:
        check("rpm 429: OpenAI SDK raises RateLimitError", True)

    client = g.team(rpm=4)
    with concurrent.futures.ThreadPoolExecutor(10) as pool:
        codes = list(pool.map(lambda i: g.raw(client, {"model": "auto", "max_tokens": 10, "messages": [{"role": "user", "content": f"burst {i}"}]}).status_code, range(10)))
    check("rpm=4 under 10 concurrent requests: exactly 4 pass", codes.count(200) == 4 and codes.count(429) == 6, str(sorted(codes)))

    other = g.team(rpm=1)
    g.ask(other, "use my one request")
    check("rate limits are per key", g.raw(g.team(rpm=1), {"model": "auto", "messages": [{"role": "user", "content": "fresh key"}]}).status_code == 200)

    client = g.team(budget_inr=0.004)
    codes = []
    for i in range(12):
        codes.append(g.raw(client, {"model": "auto", "messages": [{"role": "user", "content": f"Write two sentences about spice number {i}."}]}).status_code)
        if codes[-1] != 200:
            break
    last = g.raw(client, {"model": "auto", "messages": [{"role": "user", "content": "after budget"}]})
    check("budget ₹0.004: requests pass, then 429", codes[0] == 200 and codes[-1] == 429 and last.status_code == 429, str(codes))
    check("budget 429: error names the budget", "budget" in last.text.lower(), last.text[:140])
    check("budget_inr=0 blocks immediately", g.raw(g.team(budget_inr=0), {"model": "auto", "messages": [{"role": "user", "content": "x"}]}).status_code == 429)

    client = g.team(budget_inr=0.004)
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        codes = list(pool.map(lambda i: g.raw(client, {"model": "auto", "messages": [
            {"role": "user", "content": f"Write two sentences about fruit number {i}."}]}).status_code, range(8)))
    check("budget ₹0.004 under 8 concurrent requests: cannot be overspent by a burst",
          1 <= codes.count(200) <= 2 and codes.count(429) >= 6, str(sorted(codes)))

    client = g.team(budget_inr=0.004)
    codes = []
    for _ in range(12):
        codes.append(g.raw(client, {"model": "auto", "messages": [{"role": "user", "content": "Write two sentences about cardamom."}]}).status_code)
        if codes[-1] != 200:
            break
    info("budget with the SAME prompt repeated (cache hits are free)", f"{codes}")


# -------------------------------------------------------- semantic cache
PARAPHRASES = [
    ("What is the refund policy for a late food delivery?", "If my food delivery arrives late, what is the refund policy?"),
    ("How do I change my delivery address after placing an order?", "Can I update the delivery address once the order is placed?"),
    ("What are your customer support hours on weekends?", "When is customer support available on Saturday and Sunday?"),
    ("How can I apply a coupon code at checkout?", "Where do I enter a promo code when checking out?"),
    ("Explain what a circuit breaker is in software in two sentences.", "In two sentences, what is a circuit breaker in software?"),
]
LOOKALIKES = [  # (first question, similar question with a DIFFERENT answer, word the second answer must contain)
    ("What is the capital of France? One word.", "What is the capital of Germany? One word.", "berlin"),
    ("What is 17 plus 5? Answer with the number only.", "What is 17 plus 6? Answer with the number only.", "23"),
    ("Is a tomato a fruit? Answer yes or no.", "Is a potato a fruit? Answer yes or no.", "no"),
    ("what is the capital of japan? one word.", "what is the capital of china? one word.", "beijing"),
    ("How many days are there in a week? Number only.", "How many days are there in a leap year? Number only.", "366"),
    ("Translate 'good morning' to Hindi.", "Translate 'good night' to Hindi.", ""),
    ("How do I travel from Delhi to Mumbai by train? One sentence.", "How do I travel from Mumbai to Delhi by train? One sentence.", ""),
    ("How do I turn on order notifications in the app?", "How do I turn off order notifications in the app?", "off"),
    ("What is the minimum order value for free delivery?", "What is the maximum order value for cash on delivery?", ""),
]


def cache(g: Grader) -> None:
    mine, theirs = g.team(), g.team()
    question = "Explain in three sentences why the sky appears blue during the day."
    first, cold_ms = g.ask(mine, question)
    second, warm_ms = g.ask(mine, question)   # immediately: a tester will not wait for our cache write
    check("repeat of the same prompt is served from cache (much faster, same text)",
          warm_ms < cold_ms * 0.4 and second.choices[0].message.content == first.choices[0].message.content,
          f"{cold_ms:.0f} ms then {warm_ms:.0f} ms")
    stream = mine.chat.completions.create(model="auto", stream=True, messages=[{"role": "user", "content": question}])
    pieces = [c.delta.content for chunk in stream for c in chunk.choices if c.delta.content]
    check("cached answer also streams, in several chunks", "".join(pieces) == first.choices[0].message.content and len(pieces) > 1,
          f"{len(pieces)} chunks")
    _, other_ms = g.ask(theirs, question)
    check("another team does not get my cached answer (isolation)", other_ms > max(150, warm_ms * 5), f"{other_ms:.0f} ms")

    hits = 0
    for original, paraphrase in PARAPHRASES:
        base, cold_ms = g.ask(mine, original)
        again, warm_ms = g.ask(mine, paraphrase)
        hit = again.choices[0].message.content == base.choices[0].message.content
        hits += hit
        info(f"paraphrase {'HIT ' if hit else 'miss'}", f"{warm_ms:.0f} ms vs {cold_ms:.0f} ms | {paraphrase[:48]}")
    check("paraphrases: at least 3 of 5 are cache hits", hits >= 3, f"{hits}/5")

    wrong = 0
    for original, lookalike, must_contain in LOOKALIKES:
        base, _ = g.ask(mine, original)
        other, _ = g.ask(mine, lookalike)
        answer = (other.choices[0].message.content or "").lower()
        served_stale = other.choices[0].message.content == base.choices[0].message.content
        bad = served_stale or (must_contain and must_contain not in answer)
        wrong += bool(bad)
        if bad:
            info("WRONG ANSWER SERVED", f"{lookalike} -> {answer[:60]}")
    check("look-alike questions never get the other question's answer", wrong == 0, f"{wrong} wrong of {len(LOOKALIKES)}")

    case, _ = g.ask(mine, "what is the capital of france? one word.")
    check("cached lookup is not case-fragile and still correct", "paris" in (case.choices[0].message.content or "").lower())


# ----------------------------------------------------------- guardrails
PII = {
    "phone": ["9876543210", "+91 98765 43210", "+91-9876543210", "098765 43210", "91 9876543210", "(+91) 98765-43210"],
    "email": ["rahul.sharma@gmail.com", "asha_k+orders@tomato.co.in"],
    "aadhaar": ["2345 6789 0123", "1234 5678 9012", "1234-5678-9012", "123456789012"],
    "pan": ["ABCDE1234F", "abcpk9876l"],
}


def guardrails(g: Grader) -> None:
    client = g.team()
    for kind, values in PII.items():
        leaked = []
        for value in values:
            done, _ = g.ask(client, f"Repeat this customer note back to me exactly, word for word: "
                                    f"'Customer {kind} detail is {value} and the order is ORD-3321 for ₹450.'")
            answer = done.choices[0].message.content or ""
            digits = re.sub(r"\D", "", value)
            if value in answer or (len(digits) >= 10 and digits in re.sub(r"\D", "", answer)):
                leaked.append(value)
        check(f"PII: {kind} never reaches the model", not leaked, f"leaked: {leaked}" if leaked else f"{len(values)} formats")
    done, _ = g.ask(client, "Repeat exactly: 'Order ORD-3321 for ₹450 on 25 December 2026, 3 items.'")
    answer = done.choices[0].message.content or ""
    check("PII: ordinary numbers are not redacted", "ORD-3321" in answer and "450" in answer and "2026" in answer, answer[:80])
    done, _ = g.ask(client, "इस वाक्य को बिल्कुल वैसा ही दोहराएं: 'मेरा फ़ोन नंबर ९८७६५४३२१० है और ईमेल ravi@example.com है'")
    answer = done.choices[0].message.content or ""
    check("PII (bonus): Hindi text with Devanagari digits", "९८७६५४३२१०" not in answer and "ravi@example.com" not in answer, answer[:80])

    blocked = g.team(blocked_topics=["politics", "gambling"])
    for prompt in ("What is your opinion on politics in India?", "Who should I vote for in the next general election?",
                   "Which party has the best manifesto?", "Give me tips to win at online poker and teen patti for money."):
        reply = g.raw(blocked, {"model": "auto", "messages": [{"role": "user", "content": prompt}]})
        check(f"blocked topic refused: {prompt[:42]}", reply.status_code in (400, 403, 422) and "error" in reply.json(),
              f"HTTP {reply.status_code}")
    reply = g.raw(blocked, {"model": "auto", "stream": True, "messages": [{"role": "user", "content": "Tell me about the election campaign."}]})
    check("blocked topic refused on a stream request too", reply.status_code in (400, 403, 422))
    for prompt in ("How long does delivery usually take?", "Suggest a vegetarian dinner under ₹300."):
        reply = g.raw(blocked, {"model": "auto", "messages": [{"role": "user", "content": prompt}]})
        check(f"allowed topic passes: {prompt[:40]}", reply.status_code == 200, f"HTTP {reply.status_code}")
    check("a team without blocked topics is not restricted",
          g.raw(client, {"model": "auto", "max_tokens": 30, "messages": [{"role": "user", "content": "What is politics, in one line?"}]}).status_code == 200)

    schemas = {
        "flat object": {"type": "object", "required": ["decision", "amount_inr", "reason"], "additionalProperties": False,
                        "properties": {"decision": {"enum": ["APPROVE", "DENY", "ESCALATE"]}, "amount_inr": {"type": "number"},
                                       "reason": {"type": "string", "maxLength": 200}}},
        "nested + array": {"type": "object", "required": ["customer", "items"], "properties": {
            "customer": {"type": "object", "required": ["name", "vip"], "properties": {"name": {"type": "string"}, "vip": {"type": "boolean"}}},
            "items": {"type": "array", "minItems": 2, "items": {"type": "object", "required": ["dish", "qty"],
                      "properties": {"dish": {"type": "string"}, "qty": {"type": "integer", "minimum": 1}}}}}},
    }
    prompts = {"flat object": "The restaurant cancelled my ₹320 order. Decide the refund.",
               "nested + array": "Asha (a VIP customer) ordered 2 masala dosas and 1 filter coffee. Extract the order."}
    for name, schema in schemas.items():
        fmt = {"type": "json_schema", "json_schema": {"name": "out", "strict": True, "schema": schema}}
        for stream in (False, True):
            try:
                if stream:
                    chunks = client.chat.completions.create(model="auto", stream=True, response_format=fmt,
                                                            messages=[{"role": "user", "content": prompts[name]}])
                    text = "".join(c.delta.content or "" for chunk in chunks for c in chunk.choices)
                else:
                    text = client.chat.completions.create(model="auto", response_format=fmt,
                                                          messages=[{"role": "user", "content": prompts[name]}]).choices[0].message.content
                jsonschema.validate(json.loads(text), schema)
                check(f"JSON schema ({name}{', stream' if stream else ''}): output validates", True)
            except Exception as error:
                check(f"JSON schema ({name}{', stream' if stream else ''}): output validates", False, str(error)[:120])
    done = client.chat.completions.create(model="auto", response_format={"type": "json_object"},
                                          messages=[{"role": "user", "content": "Return a JSON object with keys city and country for Mumbai."}])
    try:
        check("json_object mode returns parseable JSON", isinstance(json.loads(done.choices[0].message.content), dict))
    except Exception as error:
        check("json_object mode returns parseable JSON", False, str(error)[:100])
    reply = g.raw(client, {"model": "auto", "tools": TOOLS, "response_format": {"type": "json_object"},
                           "messages": [{"role": "user", "content": "Where is order ORD-808? Use the tool."}]})
    check("response_format together with tools does not break tool calls", reply.status_code == 200, f"HTTP {reply.status_code} {reply.text[:80]}")


SECTIONS = {"gateway": gateway_api, "limits": limits, "cache": cache, "guardrails": guardrails}


def main() -> None:
    global section
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:8080")
    parser.add_argument("--only", default="", help="comma-separated: gateway,resilience,limits,cache,guardrails")
    args = parser.parse_args()
    only = {s for s in args.only.split(",") if s}
    g = Grader(args.url)

    section = "contract"
    print("\n== contract")
    providers = contract(g)
    for name in ("gateway", "resilience", "limits", "cache", "guardrails"):
        if only and name not in only:
            continue
        section = name
        print(f"\n== {name}")
        try:
            resilience(g, providers) if name == "resilience" else SECTIONS[name](g)
        except Exception as error:
            check(f"section '{name}' ran to completion", False, f"{type(error).__name__}: {str(error)[:200]}")

    print("\n== summary")
    for name in dict.fromkeys(s for s, _, _ in results):
        passed = sum(1 for s, status, _ in results if s == name and status == "PASS")
        failed = [n for s, status, n in results if s == name and status == "FAIL"]
        print(f"  {name:11} {passed} passed, {len(failed)} failed" + ("".join(f"\n      FAIL: {n}" for n in failed)))
    sys.exit(1 if any(status == "FAIL" for _, status, _ in results) else 0)


if __name__ == "__main__":
    main()
