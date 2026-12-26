"""All configuration comes from environment variables (12-factor style).

Nothing else in the codebase reads os.environ. To move from laptop to a
deployment you change the environment, not the code.
"""
import os
from pathlib import Path


def _load_dotenv(path: str = ".env") -> None:
    """Read KEY=VALUE lines from .env into the environment, without overriding
    variables that are already set (so real env vars always win)."""
    file = Path(path)
    if not file.exists():
        return
    for line in file.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_dotenv()


def _flag(name: str, default: bool = False) -> bool:
    return os.environ.get(name, str(default)).lower() in ("1", "true", "yes", "on")


class Settings:
    # --- infrastructure ---
    database_url = os.environ.get("DATABASE_URL", "postgresql://tomato:tomato@localhost:5433/tomato")
    redis_url = os.environ.get("REDIS_URL", "redis://localhost:6380/0")
    redis_key_prefix = os.environ.get("REDIS_KEY_PREFIX", "tomato:")

    # --- providers (a provider is enabled when its key is present) ---
    openai_api_key = os.environ.get("OPENAI_API_KEY", "")
    anthropic_api_key = os.environ.get("ANTHROPIC_API_KEY", "")
    openrouter_api_key = os.environ.get("OPENROUTER_API_KEY", "")
    # Explicit base URLs: we never inherit OPENAI_BASE_URL / ANTHROPIC_BASE_URL
    # from the shell, because dev machines often point those at a proxy.
    openai_base_url = os.environ.get("TOMATO_OPENAI_BASE_URL", "https://api.openai.com/v1")
    anthropic_base_url = os.environ.get("TOMATO_ANTHROPIC_BASE_URL", "https://api.anthropic.com")
    openrouter_base_url = os.environ.get("TOMATO_OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
    enable_mock_provider = _flag("ENABLE_MOCK_PROVIDER")
    mock_latency_ms = int(os.environ.get("MOCK_LATENCY_MS", "20"))          # delay before the first token
    mock_token_delay_ms = int(os.environ.get("MOCK_TOKEN_DELAY_MS", "0"))   # delay between streamed tokens
    models_file = os.environ.get("MODELS_FILE", "config/models.json")
    usd_inr = float(os.environ.get("USD_INR", "85"))
    provider_timeout_s = float(os.environ.get("PROVIDER_TIMEOUT_S", "45"))
    first_chunk_timeout_s = float(os.environ.get("FIRST_CHUNK_TIMEOUT_S", "20"))
    default_max_tokens = int(os.environ.get("DEFAULT_MAX_TOKENS", "4096"))

    # --- resilience ---
    same_provider_retries = int(os.environ.get("SAME_PROVIDER_RETRIES", "1"))
    backoff_base_s = float(os.environ.get("BACKOFF_BASE_S", "0.15"))
    breaker_failure_threshold = int(os.environ.get("BREAKER_FAILURE_THRESHOLD", "5"))
    breaker_window_s = float(os.environ.get("BREAKER_WINDOW_S", "30"))
    breaker_cooldown_s = float(os.environ.get("BREAKER_COOLDOWN_S", "20"))

    # --- gateway ---
    auth_cache_ttl_s = float(os.environ.get("AUTH_CACHE_TTL_S", "5"))
    max_body_bytes = int(os.environ.get("MAX_BODY_BYTES", str(2 * 1024 * 1024)))

    # --- semantic cache ---
    embedding_model = os.environ.get("EMBEDDING_MODEL", "text-embedding-3-small")
    openrouter_embedding_model = os.environ.get("OPENROUTER_EMBEDDING_MODEL", "openai/text-embedding-3-small")
    # Semantic-cache matches below this similarity must be confirmed by a small model
    # before they are served. The default is above 1, so EVERY non-identical match is
    # confirmed: "Delhi to Mumbai" and "Mumbai to Delhi" embed almost identically.
    # 0 turns confirmation off (then raise the team threshold to about 0.88).
    cache_verify_below = float(os.environ.get("CACHE_VERIFY_BELOW", "1.01"))
    embedding_timeout_s = float(os.environ.get("EMBEDDING_TIMEOUT_S", "3"))
    embedding_usd_per_million = float(os.environ.get("EMBEDDING_USD_PER_MILLION", "0.02"))

    # --- guardrails ---
    topic_judge = os.environ.get("TOPIC_JUDGE", "llm")  # "llm" or "keyword"

    # --- service wiring ---
    admin_token = os.environ.get("ADMIN_TOKEN", "tomato-admin")
    gateway_url = os.environ.get("GATEWAY_URL", "http://localhost:8080")
    control_url = os.environ.get("CONTROL_URL", "http://localhost:8081")
    agent_url = os.environ.get("AGENT_URL", "http://localhost:8082")

    # --- the brief's test hooks ---
    enable_eval_hooks = _flag("ENABLE_EVAL_HOOKS")
    # Teams created through the unauthenticated eval hook get this budget when they ask for none,
    # so a stranger who finds the hook cannot spend without limit.
    eval_team_default_budget_inr = float(os.environ.get("EVAL_TEAM_DEFAULT_BUDGET_INR", "50"))
    eval_hook_teams_per_minute = int(os.environ.get("EVAL_HOOK_TEAMS_PER_MINUTE", "300"))  # per client IP


settings = Settings()
