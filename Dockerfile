FROM ghcr.io/astral-sh/uv:0.13.12@sha256:9a080616fc96583cc7014041433121eec66b0e00d255a25b4d9ba81397716fbb AS uv
FROM node:24-bookworm-slim@sha256:f3690d9da7fcdea20facb2f14f08cbd0f6e442164d8b4bae44f11e850597b48f AS widget
WORKDIR /widget
COPY widget/package.json widget/package-lock.json ./
RUN --mount=type=cache,target=/root/.npm npm ci --no-audit --no-fund
COPY widget/ ./
RUN npm run build

FROM python:3.12-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64

COPY --from=uv /uv /usr/local/bin/uv

WORKDIR /app
ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy

ARG CHAT_ENABLED=false
ARG LOCAL_EMBEDDINGS_ENABLED=false
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    set --; \
    case "$CHAT_ENABLED" in true|1) set -- "$@" --extra chat ;; esac; \
    case "$LOCAL_EMBEDDINGS_ENABLED" in true|1) set -- "$@" --extra embeddings ;; esac; \
    uv sync --locked "$@"

COPY alembic.ini ./
COPY backend/ ./backend/
COPY --from=widget /widget/dist/ ./widget/dist/

EXPOSE 8000
CMD ["/bin/sh", "-c", "alembic upgrade head && exec uvicorn backend.main:app --host 0.0.0.0 --port 8000"]

