# syntax=docker/dockerfile:1
# One image for Docker and Apptainer. It holds the app only: results.db is
# mounted at /data or fetched from S3, and the account store lives on the
# writable /state volume. See README, Deployment.
FROM python:3.12-slim-bookworm

# Nothing is written into the image at runtime (Apptainer mounts it
# read-only), and no inotify watches are taken on shared HPC nodes.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    STREAMLIT_SERVER_FILE_WATCHER_TYPE=none \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY *.py ./
COPY views/ views/
COPY .streamlit/ .streamlit/
COPY docker/ docker/

# Apptainer ignores USER and runs as the calling user, which is fine:
# everything under /app is world-readable.
RUN useradd --uid 10001 --create-home --shell /usr/sbin/nologin app \
 && mkdir -p /data /state \
 && chown 10001:10001 /state \
 && chmod 0755 /app/docker/entrypoint.sh

USER 10001
EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD ["python", "/app/docker/healthcheck.py"]

LABEL org.opencontainers.image.source="https://github.com/adityauj/clusterbench-dashboard-poc" \
      org.opencontainers.image.title="clusterbench-dashboard" \
      org.opencontainers.image.description="HPC benchmark regression dashboard" \
      org.opencontainers.image.licenses="MIT"

ENTRYPOINT ["/app/docker/entrypoint.sh"]
