"""The model catalog: which models exist, who serves them and what they cost."""
import json
from dataclasses import dataclass, field
from pathlib import Path

from tomato.config import settings


@dataclass(frozen=True)
class ModelInfo:
    id: str
    provider: str
    tier: str            # "small" or "large": used to pick an equivalent model on another provider
    input_usd: float     # per 1M prompt tokens
    output_usd: float    # per 1M completion tokens
    quality: int
    latency_ms: int
    params: dict = field(default_factory=dict)
    drop: tuple = ()

    def cost_inr(self, prompt_tokens: int, completion_tokens: int) -> float:
        usd = (prompt_tokens * self.input_usd + completion_tokens * self.output_usd) / 1_000_000
        return usd * settings.usd_inr


def _load() -> dict[str, ModelInfo]:
    raw = json.loads(Path(settings.models_file).read_text())
    models = {}
    for m in raw["models"]:
        m = dict(m, drop=tuple(m.get("drop", [])))
        models[m["id"]] = ModelInfo(**m)
    return models


MODELS: dict[str, ModelInfo] = _load()


def get(model_id: str | None) -> ModelInfo | None:
    return MODELS.get(model_id or "")
