# ATLAS — single image that builds the dashboard and serves it from the API.
#
#   docker build -t atlas .
#   docker run --rm -p 8010:8010 -v atlas-data:/data atlas
#
# CPU-only on purpose: no torch and no ultralytics in the image. Detection runs
# the real YOLOv8n COCO model through onnxruntime instead (models/yolov8n.onnx),
# which costs ~10 MB of dependency rather than torch's hundreds, and the image
# stays near 1 GB instead of ~4 GB. Memory (SQLite + evidence JPEGs) lives in
# /data — mount a volume to keep it across restarts.

# --- stage 1: dashboard ------------------------------------------------------
FROM oven/bun:1 AS web
WORKDIR /app/frontend
COPY frontend/package.json frontend/bun.lock ./
RUN bun install --frozen-lockfile
COPY frontend/ ./
RUN bun run build

# --- stage 2: runtime --------------------------------------------------------
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app/backend \
    ATLAS_DATA_DIR=/data \
    ATLAS_DETECTOR=auto \
    ATLAS_YOLO_IMGSZ=640 \
    ATLAS_DEVICE=cpu

# libgl1 + libglib2.0-0 are what opencv-python links against in a slim image.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY backend/requirements.txt backend/requirements.txt
# The server never opens a window, so swap the GUI OpenCV build for the headless
# one (~150 MB smaller). Both happen in one layer, so only the final size counts.
RUN pip install -r backend/requirements.txt \
    && pip uninstall -y opencv-python \
    && pip install opencv-python-headless

COPY backend/ backend/
COPY --from=web /app/frontend/dist frontend/dist
# YOLOv8n exported to ONNX (~13 MB). This is what makes the container label
# "person", "cup", "sink" instead of falling back to the classical baseline.
COPY models/ models/

RUN useradd --create-home atlas \
    && mkdir -p /data \
    && chown -R atlas:atlas /data
USER atlas

EXPOSE 8010

# The host supplies PORT (Render sets it); bind all interfaces inside the container.
CMD python backend/run.py --host 0.0.0.0 --port "${PORT:-8010}"
