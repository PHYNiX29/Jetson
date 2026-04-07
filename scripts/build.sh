#!/bin/bash
# =============================================================================
# build.sh — Build Docker image for Jetson Nano Surveillance System
# Run this on the Jetson Nano AFTER transferring the project to /sdcard
# =============================================================================

set -euo pipefail

IMAGE_NAME="surveillance-jetson"
IMAGE_TAG="v1.0"
PROJECT_DIR="/sdcard/surveillance-project"

echo "=============================================="
echo " JETSON NANO SURVEILLANCE — DOCKER BUILD"
echo "=============================================="
echo " Image   : ${IMAGE_NAME}:${IMAGE_TAG}"
echo " Context : ${PROJECT_DIR}"
echo ""

# Check Docker daemon is running
if ! docker info > /dev/null 2>&1; then
    echo "[ERROR] Docker daemon not running."
    echo "  → Run: sudo systemctl start docker"
    exit 1
fi

# Check NVIDIA container runtime
if ! docker info 2>/dev/null | grep -q "nvidia"; then
    echo "[WARN] NVIDIA runtime not detected in Docker."
    echo "  → Ensure nvidia-container-runtime is installed."
    echo "  → Run: sudo apt install nvidia-container-runtime"
fi

# Build the image (no cache for clean build; remove --no-cache to use cache)
docker build \
    --no-cache \
    -t "${IMAGE_NAME}:${IMAGE_TAG}" \
    -f "${PROJECT_DIR}/Dockerfile" \
    "${PROJECT_DIR}"

echo ""
echo "=============================================="
echo " BUILD COMPLETE"
echo " Image: ${IMAGE_NAME}:${IMAGE_TAG}"
echo " Run:  ./scripts/run.sh"
echo "=============================================="
