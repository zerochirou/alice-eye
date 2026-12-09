FROM python:3.13-slim

WORKDIR /app

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

COPY pyproject.toml README.md .python-version ./
COPY src ./src
COPY configs ./configs

RUN uv sync --no-dev

ENTRYPOINT ["uv", "run", "--no-sync", "alice-eye"]
CMD ["run", "--config", "configs/instruments.example.toml"]
