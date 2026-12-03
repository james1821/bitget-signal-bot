FROM python:3.11-slim

# Non-root user: this process talks to an exchange and writes a registry, so it
# should never run with root privileges.
RUN useradd --create-home --uid 10001 botuser

WORKDIR /app

# Install dependencies first so code changes do not invalidate the layer cache.
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir --upgrade pip && pip install --no-cache-dir .

# Writable locations for the registry, data and reports.
RUN mkdir -p /app/data /app/reports && chown -R botuser:botuser /app

USER botuser

ENV PYTHONUNBUFFERED=1 \
    BOT_CONFIG=/app/config/config.yaml

# Default action is a one-shot scan. Override the command for `serve`.
ENTRYPOINT ["bot"]
CMD ["scan"]
