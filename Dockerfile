# ============================================================
# Surveillance System - Jetson Nano Production Dockerfile
# Base: NVIDIA L4T (Linux for Tegra) r32.7.1 - JetPack 4.6.x
# Architecture: ARM64 (aarch64)
# ============================================================

FROM nvcr.io/nvidia/l4t-ml:r32.7.1-py3

LABEL maintainer="Surveillance System"
LABEL description="Person detection surveillance system for Jetson Nano"
LABEL version="1.0.0"
LABEL jetpack="4.6.x"
LABEL architecture="arm64"

# ── Environment ──────────────────────────────────────────────
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1
ENV CUDA_HOME=/usr/local/cuda
ENV PATH="${CUDA_HOME}/bin:${PATH}"
ENV LD_LIBRARY_PATH="${CUDA_HOME}/lib64:/usr/lib/aarch64-linux-gnu:${LD_LIBRARY_PATH}"
ENV OPENCV_DNN_BACKEND=cuda
ENV DISPLAY=""

# ── System dependencies ───────────────────────────────────────
RUN apt-get update && apt-get install -y --no-install-recommends \
    # Video / codec support
    ffmpeg \
    libavcodec-dev \
    libavformat-dev \
    libavutil-dev \
    libswscale-dev \
    libgstreamer1.0-dev \
    libgstreamer-plugins-base1.0-dev \
    gstreamer1.0-plugins-good \
    gstreamer1.0-plugins-bad \
    gstreamer1.0-plugins-ugly \
    gstreamer1.0-libav \
    # OpenCV dependencies
    libopencv-dev \
    python3-opencv \
    # System utilities
    v4l-utils \
    nano \
    vim \
    htop \
    curl \
    wget \
    unzip \
    git \
    # Python build tools
    python3-pip \
    python3-dev \
    python3-setuptools \
    python3-wheel \
    # Additional libs
    libhdf5-dev \
    libhdf5-serial-dev \
    libatlas-base-dev \
    libjpeg-dev \
    libpng-dev \
    libtiff-dev \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# ── Python packages ───────────────────────────────────────────
# NOTE: OpenCV is pre-installed in l4t-ml with CUDA support.
# We install only lightweight compatible packages for Jetson Nano JetPack 4.6.x

COPY requirements.txt /tmp/requirements.txt

RUN pip3 install --no-cache-dir --upgrade pip setuptools wheel && \
    pip3 install --no-cache-dir -r /tmp/requirements.txt

# ── Project directories ───────────────────────────────────────
RUN mkdir -p /app/videos /app/output /app/models /app/logs /app/config /app/scripts

WORKDIR /app

# ── Copy project files ────────────────────────────────────────
COPY models/       /app/models/
COPY config/       /app/config/
COPY scripts/      /app/scripts/
COPY *.py          /app/

# ── Download MobileNet SSD model at build time ────────────────
# This avoids network dependency at runtime
RUN python3 /app/scripts/download_models.py

# ── Permissions ───────────────────────────────────────────────
RUN chmod +x /app/scripts/*.sh 2>/dev/null || true && \
    chmod +x /app/scripts/*.py 2>/dev/null || true

# ── Entrypoint ────────────────────────────────────────────────
ENTRYPOINT ["python3", "/app/surveillance.py"]
CMD ["--config", "/app/config/config.json"]
