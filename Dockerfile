FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
RUN uv sync --frozen --no-dev --extra proxy

# Inside Docker, "localhost" is the container itself. To reach Ollama on your PC,
# use host.docker.internal (works on Docker Desktop for Windows/Mac).
ENV VEIL_UPSTREAM_URL=http://host.docker.internal:11434/v1

EXPOSE 8080
CMD ["uv", "run", "--no-sync", "veil-proxy", "--host", "0.0.0.0", "--port", "8080"]
