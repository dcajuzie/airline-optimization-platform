# =============================================================================
# Airline Operations Research Platform - Production Dockerfile
# =============================================================================
# Multi-stage build for optimized image size and security
# =============================================================================

# =============================================================================
# Stage 1: Builder - Install dependencies
# =============================================================================
FROM python:3.11-slim as builder

# Set working directory
WORKDIR /build

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    g++ \
    make \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements
COPY requirements.txt .

# Install Python dependencies in a virtual environment
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
RUN pip install --no-cache-dir --upgrade pip setuptools wheel && \
    pip install --no-cache-dir -r requirements.txt

# =============================================================================
# Stage 2: Runtime - Minimal production image
# =============================================================================
FROM python:3.11-slim

# Set working directory
WORKDIR /app

# Install runtime system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy virtual environment from builder
COPY --from=builder /opt/venv /opt/venv

# Set environment variables
ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    STREAMLIT_SERVER_PORT=8501 \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

# Create non-root user for security
RUN useradd -m -u 1000 appuser && \
    mkdir -p /app/data/raw /app/data/processed /app/data/cache /app/data/solutions /app/logs && \
    chown -R appuser:appuser /app

# Copy application code
COPY --chown=appuser:appuser src/ /app/src/
COPY --chown=appuser:appuser config/ /app/config/
COPY --chown=appuser:appuser tests/ /app/tests/
COPY --chown=appuser:appuser examples/ /app/examples/
COPY --chown=appuser:appuser README.md /app/

# Copy scripts and make executable
COPY --chown=appuser:appuser scripts/ /app/scripts/
RUN chmod +x /app/scripts/*.sh || true

# Switch to non-root user
USER appuser

# Expose Streamlit port
EXPOSE 8501

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
    CMD curl --fail http://localhost:8501/_stcore/health || exit 1

# Default command - run Streamlit dashboard
CMD ["streamlit", "run", "src/or_planning_dashboard.py", "--server.port=8501", "--server.address=0.0.0.0"]

# =============================================================================
# Build & Run Instructions
# =============================================================================
# Build:
#   docker build -t airline-optimizer:latest .
#
# Run (with environment file):
#   docker run -p 8501:8501 --env-file .env airline-optimizer:latest
#
# Run (interactive):
#   docker run -it --rm -p 8501:8501 --env-file .env airline-optimizer:latest
#
# Run (with volume for data persistence):
#   docker run -p 8501:8501 --env-file .env -v $(pwd)/data:/app/data airline-optimizer:latest
# =============================================================================