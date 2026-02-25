# =============================================================================
# Stage 1 — builder
# Install all Python dependencies into an isolated prefix so the runtime
# stage stays lean.
# =============================================================================
FROM python:3.11-slim AS builder

# System build deps needed by some Python packages (e.g. OpenCV, Pillow)
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        libglib2.0-0 \
        libgl1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /build

# Copy only the dependency manifest first so Docker cache is reused when
# source changes but deps do not.
COPY pyproject.toml ./
# Stub package so pip can resolve the local package without the full src tree
RUN mkdir -p src/thoth && touch src/thoth/__init__.py

# Install into a dedicated prefix — makes copying to runtime stage trivial
RUN pip install --upgrade pip \
    && pip install --prefix=/install ".[dev]" --no-cache-dir


# =============================================================================
# Stage 2 — model-download
# Pre-fetch all ML model weights during the build so the final image is fully
# offline-capable.  Runs AFTER builder so it inherits the installed packages.
# =============================================================================
FROM python:3.11-slim AS model-download

# Runtime system libs required by ultralytics / OpenCV
RUN apt-get update && apt-get install -y --no-install-recommends \
        libglib2.0-0 \
        libgl1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /install /usr/local

# Create model cache directory
ENV MODEL_CACHE_DIR=/models
RUN mkdir -p /models

# Download YOLOv8n detection weights
RUN python - <<'EOF'
from ultralytics import YOLO
import os
model = YOLO("yolov8n.pt")          # downloads to ~/.config/Ultralytics
# Copy into our explicit cache dir
import shutil, pathlib
src = pathlib.Path.home() / ".config" / "Ultralytics" / "yolov8n.pt"
if not src.exists():
    # ultralytics may store in CWD on some versions
    src = pathlib.Path("yolov8n.pt")
dst = pathlib.Path(os.environ["MODEL_CACHE_DIR"]) / "yolov8n.pt"
dst.parent.mkdir(parents=True, exist_ok=True)
if src.exists():
    shutil.copy(str(src), str(dst))
EOF

# Pre-download fast-alpr ONNX models (detector + recogniser)
RUN python - <<'EOF'
import os
from fast_alpr import ALPR
# Instantiating the ALPR class triggers model download
alpr = ALPR(
    detector_model="global-plates-mobile-vit-v2-model",
    ocr_model="global-plates-mobile-vit-v2-model",
)
EOF


# =============================================================================
# Stage 3 — runtime
# Minimal image: no build tools, non-root user, pre-loaded model weights.
# =============================================================================
FROM python:3.11-slim AS runtime

# Runtime system libs only
RUN apt-get update && apt-get install -y --no-install-recommends \
        libglib2.0-0 \
        libgl1 \
    && rm -rf /var/lib/apt/lists/*

# Non-root user
RUN groupadd --gid 1001 thoth && useradd --uid 1001 --gid thoth --no-create-home thoth

WORKDIR /app

# Python packages from builder
COPY --from=builder /install /usr/local

# Pre-downloaded model weights
COPY --from=model-download --chown=thoth:thoth /models /app/models

# Copy application source
COPY --chown=thoth:thoth src/ ./src/

ENV PYTHONPATH=/app/src
ENV MODEL_CACHE_DIR=/app/models
ENV LOG_LEVEL=info

USER thoth

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/api/v1/health')" || exit 1

CMD ["uvicorn", "thoth.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
