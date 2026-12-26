# One image for all five services; each service is a different command (see docker-compose.yml).
FROM python:3.13-slim
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 PYTHONUNBUFFERED=1 PATH="/app/.venv/bin:$PATH"
COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --frozen --no-dev
COPY config ./config
COPY tomato ./tomato
EXPOSE 8080
CMD ["uvicorn", "tomato.gateway.app:app", "--host", "0.0.0.0", "--port", "8080"]
