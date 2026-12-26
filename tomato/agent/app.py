"""The reference app: Tomato's refund-resolution agent.

    uvicorn tomato.agent.app:app --port 8082

It is an ordinary customer of the platform. It has no provider SDK keys and
no idea which model answers: it uses the stock OpenAI SDK pointed at the
gateway. That is the proof the gateway is OpenAI-compatible.

An "agent" is just a loop:

    1. send the conversation plus the tool descriptions to the model
    2. if the model answers with text, we are done
    3. if it asks for tool calls, run them, append the results, go to 1
"""
import json
import uuid
from contextlib import asynccontextmanager

import openai
from fastapi import FastAPI, HTTPException, Request

from tomato import auth, db, kv, seed
from tomato.agent.tools import HANDLERS, TOOLS
from tomato.config import settings

MAX_STEPS = 6          # a hard stop so a confused model cannot loop forever
SESSION_TTL_S = 3600

state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    await db.init_db()
    await seed.seed()
    api_key = await auth.internal_key("refund-agent", policy="quality")
    state["llm"] = openai.AsyncOpenAI(base_url=f"{settings.gateway_url}/v1", api_key=api_key, max_retries=0, timeout=90)
    yield
    await kv.close_kv()
    await db.close_db()


app = FastAPI(title="Tomato Refund Agent", lifespan=lifespan, docs_url=None, redoc_url=None)


@app.get("/healthz")
async def healthz():
    return {"ok": True}


async def run_tool(name: str, raw_arguments: str) -> dict:
    handler = HANDLERS.get(name)
    if handler is None:
        return {"error": f"Unknown tool {name}."}
    try:
        return await handler(**json.loads(raw_arguments or "{}"))
    except Exception as error:
        # Tool errors go back to the model as data, so it can recover or apologise.
        return {"error": f"{type(error).__name__}: {error}"}


@app.post("/agent/chat")
async def chat(request: Request):
    if request.headers.get("authorization", "").removeprefix("Bearer ").strip() != settings.admin_token:
        raise HTTPException(401, "admin token required")
    body = await request.json()
    user_message = (body.get("message") or "").strip()
    if not user_message:
        raise HTTPException(400, "message is required")
    session_id = body.get("session_id") or "sess-" + uuid.uuid4().hex[:12]

    history_key = kv.k(f"agent:{session_id}")
    history = json.loads(await kv.client().get(history_key) or "[]")
    history.append({"role": "user", "content": user_message})

    steps, trace_ids, reply = [], [], None
    for _ in range(MAX_STEPS):
        try:
            completion = await state["llm"].chat.completions.create(
                model="auto",  # the agent does not pick a model: the gateway routes by the team's policy
                messages=history,
                tools=TOOLS,
                extra_headers={"X-Tomato-Session": session_id, "X-Tomato-Route": "refund-agent"},
                # The system prompt is not in this codebase. It lives in the prompt registry.
                extra_body={"prompt": {"name": "refund-agent", "variables": {"company": "Tomato"}}},
            )
        except openai.APIStatusError as error:
            raise HTTPException(502, f"gateway returned {error.status_code}: {error.message}")
        except openai.APIConnectionError as error:
            raise HTTPException(502, f"could not reach the gateway: {error}")
        trace_ids.append(completion.id)
        message = completion.choices[0].message

        if not message.tool_calls:
            reply = message.content or ""
            history.append({"role": "assistant", "content": reply})
            break

        history.append({
            "role": "assistant", "content": message.content,
            "tool_calls": [{"id": c.id, "type": "function",
                            "function": {"name": c.function.name, "arguments": c.function.arguments}}
                           for c in message.tool_calls],
        })
        for call in message.tool_calls:
            result = await run_tool(call.function.name, call.function.arguments)
            steps.append({"tool": call.function.name, "arguments": call.function.arguments, "result": result})
            history.append({"role": "tool", "tool_call_id": call.id, "content": json.dumps(result, default=str)})
    else:
        reply = "I could not finish this request in a reasonable number of steps. A human agent will follow up."
        history.append({"role": "assistant", "content": reply})

    await kv.client().set(history_key, json.dumps(history, default=str), ex=SESSION_TTL_S)
    return {"session_id": session_id, "reply": reply, "steps": steps, "trace_ids": trace_ids}
