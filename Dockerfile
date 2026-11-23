# The API and the web UI in one image: the UI is built with Node, then served as static files by
# the Python app next to the API.

FROM node:26-slim AS ui
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web/ ./
RUN npm run build

FROM python:3.12-slim-trixie
COPY --from=ghcr.io/astral-sh/uv:0.12.8 /uv /bin/uv
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    PATH=/app/.venv/bin:$PATH
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project
COPY README.md LICENSE ./
COPY src ./src
RUN uv sync --locked --no-dev
COPY --from=ui /web/dist ./web/dist
RUN useradd --system --no-create-home app
USER app
EXPOSE 8000
CMD ["narrative-drift", "serve", "--host", "0.0.0.0", "--port", "8000"]
