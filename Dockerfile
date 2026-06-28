# ── Build stage ────────────────────────────────────────────────────────────────
FROM python:3.11-slim AS builder

WORKDIR /build

# Install build tools
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc g++ && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt


# ── Runtime stage ──────────────────────────────────────────────────────────────
FROM python:3.11-slim AS runtime

# Non-root user for security
RUN useradd --create-home --shell /bin/bash mlops
WORKDIR /app

# Copy installed packages
COPY --from=builder /install /usr/local

# Copy application source
COPY config/      ./config/
COPY src/         ./src/
COPY api/         ./api/
COPY models/      ./models/
COPY data/        ./data/
COPY pipelines/   ./pipelines/

# Environment
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    ENVIRONMENT=production \
    PORT=8080

# Healthcheck — Kubernetes uses /ready for readiness probe
HEALTHCHECK --interval=30s --timeout=10s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8080/ready')"
  
RUN mkdir -p /app/mlruns /app/logs /app/models && \
    chown -R mlops:mlops /app
    
USER mlops
EXPOSE 8080

CMD ["uvicorn", "api.main:app", \
     "--host", "0.0.0.0", \
     "--port", "8080", \
     "--workers", "2", \
     "--log-level", "info"]
