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


class Settings:
    database_url = os.environ.get("DATABASE_URL", "postgresql://tomato:tomato@localhost:5433/tomato")
    redis_url = os.environ.get("REDIS_URL", "redis://localhost:6380/0")
    redis_key_prefix = os.environ.get("REDIS_KEY_PREFIX", "tomato:")


settings = Settings()
