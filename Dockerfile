# ==============================================================================
# TerraSpectra: Hyperspectral Crop Classification & Spectral Analytics
# Production Hardened Container
# ==============================================================================

FROM python:3.13-slim AS base

# Prevent Python from writing .pyc files and enable unbuffered logging
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/workspace/src:/workspace \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /workspace

# Install minimal OS dependencies for numerical libraries
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install pinned Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Create an unprivileged non-root user for security compliance
RUN groupadd -g 10001 appgroup && \
    useradd -u 10001 -g appgroup -s /bin/bash -m appuser

# Copy application source code, reusable package, models, and processed data assets
COPY pyproject.toml /workspace/
COPY src/ /workspace/src/
COPY models/ /workspace/models/
COPY app/ /workspace/app/
COPY scripts/ /workspace/scripts/
COPY docs/ /workspace/docs/
COPY data/ /workspace/data/
COPY tests/ /workspace/tests/

# Set ownership to unprivileged user
RUN chown -R appuser:appgroup /workspace

USER appuser

# Expose FastAPI REST service (8000) and Streamlit Digital Twin (8501)
EXPOSE 8000
EXPOSE 8501

# Healthcheck targeting FastAPI REST microservice
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Default command starts the FastAPI REST microservice
CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "4"]
