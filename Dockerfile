FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy EMBED_CACHE_DIR=/app/.cache/fastembed PYTHONUNBUFFERED=1

COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project
COPY . .
RUN uv sync --frozen --no-dev
# Bake the embedding model into the image so the bot starts fast.
RUN uv run --no-sync python -c "from matchwise import embed; embed.warm()"

CMD ["uv", "run", "--no-sync", "matchwise", "bot"]
