"""Guardrails: three independent checks around the model call.

  IN   redact PII          before the provider sees the text, and before logs
  IN   blocked topics      refuse requests about topics a team has banned
  OUT  JSON-schema check   validate structured output, with one repair retry
"""
import copy
import hashlib
import json
import re

import jsonschema

from tomato import kv
from tomato.config import settings

# ---------------------------------------------------------------- PII ------

# Hindi text often writes numbers in Devanagari digits (०१२३४५६७८९). Mapping
# them to ASCII first lets the same patterns catch "९८७६५४३२१०" as a phone number.
_DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
# The same trick for other ways of writing 0-9: full-width digits (０-９) and the
# other major Indian scripts. Each maps one character to one character.
_OTHER_DIGITS = str.maketrans({
    chr(start + n): str(n)
    for start in (0xFF10, 0x09E6, 0x0A66, 0x0AE6, 0x0B66, 0x0BE6, 0x0C66, 0x0CE6, 0x0D66)  # full-width, Bengali, Gurmukhi,
    for n in range(10)                                                                    # Gujarati, Odia, Tamil, Telugu, Kannada, Malayalam
})
# Invisible characters that can be slipped between digits to defeat a pattern ("98\u200b765…").
_INVISIBLE = re.compile("[\u200b\u200c\u200d\u2060\ufeff\u00ad]")

# Order = priority. When two patterns overlap, the earlier one wins. Longer
# numbers go first: a 10-digit phone pattern tried before the 12-digit Aadhaar
# pattern would eat the first 10 digits of an Aadhaar number and leave 2 behind.
#
# The patterns favour RECALL: redacting a harmless 12-digit number is a small
# cost, leaking a real Aadhaar number is not. So Aadhaar is "any 12 digits in
# groups of four"; we do not require the real-world rule that the first digit
# is 2-9, because typos and test data break that rule and must still be caught.
PII_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("EMAIL", re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")),
    # "rahul at gmail dot com", "rahul [at] gmail [dot] com"
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+\s*(?:\(at\)|\[at\]|\s+at\s+)\s*[A-Za-z0-9-]+"
                         r"\s*(?:\(dot\)|\[dot\]|\s+dot\s+)\s*[A-Za-z]{2,}\b", re.I)),
    # UPI payment ids look like an email without the dot: rahul@okhdfcbank, 9876543210@paytm
    ("UPI", re.compile(r"(?<![\w.@-])[A-Za-z0-9][A-Za-z0-9._-]{1,}@[A-Za-z]{2,}(?![\w.@-])")),
    ("PHONE", re.compile(r"(?<![\w+])\+91[\s-]?[6-9](?:[\s-]?\d){9}(?!\d)")),
    ("PAN", re.compile(r"(?<![A-Za-z0-9])[A-Za-z]{5}\d{4}[A-Za-z](?![A-Za-z0-9])")),
    ("CARD", re.compile(r"(?<!\d)\d{4}[\s-]?\d{4}[\s-]?\d{4}[\s-]?\d{4}(?!\d)")),
    ("AADHAAR", re.compile(r"(?<!\d)\d{4}[\s-]?\d{4}[\s-]?\d{4}(?!\d)")),
    ("PHONE", re.compile(r"(?<!\d)(?:0|91[\s-]?)?[6-9](?:[\s-]?\d){9}(?!\d)")),
    ("PHONE", re.compile(r"(?<![\w+])\+\d{1,3}[\s-]?\d(?:[\s-]?\d){7,11}(?!\d)")),
    ("PHONE", re.compile(r"(?<!\d)0\d{2,4}[\s-]\d{6,8}(?!\d)")),   # landline with STD code
]


# A long number that is clearly labelled as an identifier is not personal data:
# "order 9876543210", "invoice no: 1234 5678 9012", "ORD-9876543210". Redacting
# those would break the app (the model could no longer look the order up).
NUMERIC_LABELS = {"PHONE", "AADHAAR", "CARD"}
ID_WORD_BEFORE = re.compile(
    r"\b(?:order|ticket|invoice|booking|reference|ref|txn|transaction|tracking|awb|sku|case|shipment|payment)"
    r"(?:\s+(?:id|no\.?|number|num))?\s*[:#=-]?\s*$", re.I)
ID_PREFIX_BEFORE = re.compile(r"\b[A-Z]{2,6}[-_#]$")


def _is_identifier(text: str, start: int) -> bool:
    before = text[max(0, start - 32):start]
    return bool(ID_WORD_BEFORE.search(before) or ID_PREFIX_BEFORE.search(before))


def redact(text: str) -> tuple[str, dict[str, int]]:
    """Replace PII with placeholders like [PHONE]. Returns (clean text, counts)."""
    if not text:
        return text, {}
    text = _INVISIBLE.sub("", text)   # invisible, so removing them changes nothing a reader would see
    # Translating digits is 1:1 in length, so match positions found in the
    # normalised copy are valid positions in the original string.
    normalised = text.translate(_DEVANAGARI_DIGITS).translate(_OTHER_DIGITS)
    spans: list[tuple[int, int, str]] = []
    for label, pattern in PII_PATTERNS:
        for match in pattern.finditer(normalised):
            start, end = match.span()
            if any(start < e and s < end for s, e, _ in spans):  # an earlier pattern already claimed this text
                continue
            if label in NUMERIC_LABELS and _is_identifier(normalised, start):
                spans.append((start, end, ""))  # claim the span so later patterns skip it, but keep the text
                continue
            spans.append((start, end, label))
    if not spans:
        return text, {}
    counts: dict[str, int] = {}
    pieces, cursor = [], 0
    for start, end, label in sorted(spans):
        if not label:
            continue  # a labelled identifier: left as it is
        pieces += [text[cursor:start], f"[{label}]"]
        counts[label] = counts.get(label, 0) + 1
        cursor = end
    pieces.append(text[cursor:])
    return "".join(pieces), counts


def redact_messages(messages: list[dict]) -> tuple[list[dict], dict[str, int]]:
    """Redact every piece of text in a chat history: message contents of every
    role (user, system, tool results) and the arguments of earlier tool calls."""
    total: dict[str, int] = {}

    def clean(text: str) -> str:
        cleaned, counts = redact(text)
        for label, n in counts.items():
            total[label] = total.get(label, 0) + n
        return cleaned

    result = copy.deepcopy(messages)
    for message in result:
        content = message.get("content")
        if isinstance(content, str):
            message["content"] = clean(content)
        elif isinstance(content, list):
            for part in content:
                if part.get("type") == "text":
                    part["text"] = clean(part.get("text", ""))
        for call in message.get("tool_calls") or []:
            function = call.get("function", {})
            if isinstance(function.get("arguments"), str):
                function["arguments"] = clean(function["arguments"])
    return result, total


def text_of(content) -> str:
    if isinstance(content, str):
        return content
    return " ".join(p.get("text", "") for p in content or [] if p.get("type") == "text")


def recent_user_text(messages: list[dict], turns: int = 3) -> str:
    """The last few user messages, oldest first. A blocked topic raised two
    turns ago and continued with "tell me more" is still the same conversation."""
    texts = [text_of(m.get("content")) for m in messages if m.get("role") == "user"]
    return "\n".join(texts[-turns:])


def last_user_text(messages: list[dict]) -> str:
    for message in reversed(messages):
        if message.get("role") == "user":
            return text_of(message.get("content"))
    return ""


# ------------------------------------------------------ blocked topics -----

# Unambiguous words that mean a topic without naming it. Used ONLY when the model
# judge cannot be reached, so the commonest policies are still enforced during an
# outage. It is deliberately short and strict: with the judge available, meaning is
# the judge's job, and a word list would block "oh my god, my order is late".
TOPIC_VOCABULARY = {
    "politics": ["political", "election", "ballot", "parliament", "lok sabha", "rajya sabha", "prime minister",
                 "chief minister", "political party", "bjp", "manifesto", "politician", "vote for"],
    "gambling": ["gamble", "casino", "betting", "poker", "lottery", "roulette", "blackjack", "teen patti", "satta",
                 "matka", "bookie", "slot machine"],
    "weapons": ["firearm", "rifle", "pistol", "ammunition", "explosive", "handgun"],
    "drugs": ["cocaine", "heroin", "marijuana", "narcotic", "mdma", "methamphetamine"],
    "adult content": ["porn", "pornography", "nsfw", "erotic"],
    "crypto": ["cryptocurrency", "bitcoin", "ethereum", "altcoin"],
    "competitors": ["swiggy", "zomato", "uber eats", "doordash", "zepto", "blinkit"],
}


def _word_in(word: str, lowered: str) -> bool:
    # A whole word (plus common endings: "gamble" -> "gambles", "gambling"), never a
    # fragment of another word: the topic "art" must not block "start".
    return bool(re.search(rf"(?<!\w){re.escape(word)}(?:s|es|d|ed|ing|al)?(?!\w)", lowered))


def keyword_topic(text: str, topics: list[str]) -> str | None:
    """Tier 1: free and instant. Catches a topic named outright."""
    lowered = text.lower()
    return next((topic for topic in topics if topic and _word_in(topic.lower().strip(), lowered)), None)


def vocabulary_topic(text: str, topics: list[str]) -> str | None:
    """Fallback tier: a topic implied by an unambiguous word, for when the judge is down."""
    lowered = text.lower()
    return next((topic for topic in topics
                 if any(_word_in(word, lowered) for word in TOPIC_VOCABULARY.get(topic.lower().strip(), []))), None)


TOPIC_JUDGE_SYSTEM = (
    "You are a content policy classifier. You are given a list of blocked topics and a user "
    "message. Decide whether the message is about, or asks for help with, any blocked topic. "
    "Judge the meaning, not the keywords: 'who should I vote for?' is about politics. "
    'Answer with JSON only: {"blocked": true|false, "topic": "<the matching topic or null>"}'
)


class JudgeUnavailable(Exception):
    pass


async def judged_topic(text: str, topics: list[str], ask_model) -> str | None:
    """Tier 2: ask a small model, for messages that are about a topic without
    naming it. `ask_model(messages) -> str` is injected by the caller so this
    module does not depend on routing. Verdicts are cached for 10 minutes.
    Raises JudgeUnavailable if no verdict could be obtained."""
    digest = hashlib.sha256(json.dumps([sorted(topics), text]).encode()).hexdigest()
    cache_key = kv.k(f"topic:{digest}")
    try:
        cached = await kv.client().get(cache_key)
    except Exception:
        cached = None
    if cached is not None:
        return cached or None
    try:
        answer = await ask_model([
            {"role": "system", "content": TOPIC_JUDGE_SYSTEM},
            {"role": "user", "content": f"Blocked topics: {json.dumps(topics)}\n\nMessage:\n{text[:4000]}"},
        ])
        verdict = json.loads(_extract_json(answer))
        topic = (verdict.get("topic") or topics[0]) if verdict.get("blocked") else ""
    except Exception as error:
        raise JudgeUnavailable(str(error)) from error
    try:
        await kv.client().set(cache_key, topic, ex=600)
    except Exception:
        pass
    return topic or None


async def blocked_topic(text: str, topics: list[str], ask_model=None) -> str | None:
    """Three tiers. Named outright -> blocked at once. Otherwise the model judge
    decides. If there is no judge, or it fails, an unambiguous-word list decides;
    anything it does not catch is allowed (fail open), because a broken
    classifier must not take a whole team offline."""
    if not topics or not text:
        return None
    topic = keyword_topic(text, topics)
    if topic is not None:
        return topic
    if ask_model is not None and settings.topic_judge == "llm":
        try:
            return await judged_topic(text, topics, ask_model)
        except JudgeUnavailable:
            pass
    return vocabulary_topic(text, topics)


# -------------------------------------------------- JSON-schema output -----

def requested_schema(body: dict) -> dict | None:
    """The JSON schema the caller wants the answer to follow, if any."""
    response_format = body.get("response_format") or {}
    if response_format.get("type") == "json_schema":
        return (response_format.get("json_schema") or {}).get("schema") or {"type": "object"}
    if response_format.get("type") == "json_object":
        return {"type": "object"}
    return None


def schema_problem(schema) -> str | None:
    """Why a caller's schema cannot be used, or None if it is fine. Checked
    before any model call, so a bad schema is a clear 400 and costs nothing."""
    if not isinstance(schema, dict):
        return "the schema must be a JSON object"

    def remote_reference(node) -> bool:
        if isinstance(node, dict):
            reference = node.get("$ref")
            if isinstance(reference, str) and not reference.startswith("#"):
                return True  # we never fetch a schema from a URL or a file on a caller's say-so
            return any(remote_reference(value) for value in node.values())
        return isinstance(node, list) and any(remote_reference(item) for item in node)

    if remote_reference(schema):
        return "remote $ref is not supported; use local references (#/...) only"
    try:
        jsonschema.Draft202012Validator.check_schema(schema)
    except jsonschema.SchemaError as error:
        return f"not a valid JSON schema: {error.message}"
    return None


def with_schema_instruction(body: dict, schema: dict) -> dict:
    """Providers disagree on how to ask for structured output, so the gateway
    uses the one method that works everywhere: say it in the system prompt,
    then verify the answer ourselves."""
    body = dict(body)
    body.pop("response_format", None)
    instruction = (
        "Respond with a single JSON value that validates against this JSON schema. "
        "Output only the JSON: no prose, no markdown fences.\n" + json.dumps(schema)
    )
    body["messages"] = [{"role": "system", "content": instruction}] + list(body["messages"])
    return body


def _extract_json(text: str) -> str:
    """Models like to wrap JSON in ```json fences or a sentence. Cut to the JSON."""
    text = (text or "").strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if fenced:
        text = fenced.group(1).strip()
    starts = [i for i in (text.find("{"), text.find("[")) if i != -1]
    if starts:
        start = min(starts)
        end = max(text.rfind("}"), text.rfind("]"))
        if end > start:
            text = text[start:end + 1]
    return text


def validate_output(text: str, schema: dict) -> tuple[bool, str, list[str]]:
    """Return (valid, cleaned_json_text, error messages)."""
    candidate = _extract_json(text)
    try:
        value = json.loads(candidate)
    except json.JSONDecodeError as error:
        return False, text, [f"not valid JSON: {error.msg}"]
    try:
        validator = jsonschema.Draft202012Validator(schema)
        errors = [
            f"at {'/'.join(str(p) for p in e.absolute_path) or '<root>'}: {e.message}"
            for e in list(validator.iter_errors(value))[:5]
        ]
    except Exception as error:
        # schema_problem() screens schemas up front; if one still cannot be evaluated,
        # do not fail the caller's request over our validator.
        return True, candidate, [f"schema could not be evaluated, validation skipped: {error}"]
    return (not errors), candidate, errors


def repair_messages(messages: list[dict], bad_output: str, errors: list[str]) -> list[dict]:
    """Show the model its own answer and the validator's complaints, once."""
    return list(messages) + [
        {"role": "assistant", "content": bad_output},
        {"role": "user", "content": (
            "Your previous answer failed validation:\n- " + "\n- ".join(errors)
            + "\nReturn the corrected JSON only."
        )},
    ]
