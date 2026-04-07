#!/bin/bash
# =============================================================================
# run.sh — Run surveillance container on Jetson Nano
# Persistent container (no --rm) so you don't need to reinstall.
# =============================================================================

set -euo pipefail

IMAGE_NAME="surveillance-jetson"
IMAGE_TAG="v1.0"
CONTAINER_NAME="surveillance"
PROJECT_DIR="/sdcard/surveillance-project"

echo "=============================================="
echo " JETSON NANO SURVEILLANCE — STARTING"
echo "=============================================="

# If container already exists, show how to restart it
if docker ps -a --format '{{.Names}}' | grep -q "^${CONTAINER_NAME}$"; then
    echo ""
    echo "[INFO] Container '${CONTAINER_NAME}' already exists."
    echo ""
    CONTAINER_STATUS=$(docker inspect --format='{{.State.Status}}' "${CONTAINER_NAME}")
    echo "  Status: ${CONTAINER_STATUS}"
    echo ""
    if [ "${CONTAINER_STATUS}" = "running" ]; then
        echo "  → Container is already running."
        echo "  → To view logs:  docker logs -f ${CONTAINER_NAME}"
        echo "  → To stop     :  docker stop ${CONTAINER_NAME}"
        exit 0
    else
        echo "  → Removing stopped container to start fresh ..."
        docker rm "${CONTAINER_NAME}"
    fi
fi

# Create output directory if missing
mkdir -p "${PROJECT_DIR}/output"
mkdir -p "${PROJECT_DIR}/logs"

echo ""
echo "[INFO] Starting container: ${CONTAINER_NAME}"
echo ""

docker run \
    --name "${CONTAINER_NAME}" \
    --runtime nvidia \
    --privileged \
    --network host \
    \
    `# GPU access` \
    --device /dev/nvhost-ctrl \
    --device /dev/nvhost-ctrl-gpu \
    --device /dev/nvhost-prof-gpu \
    --device /dev/nvmap \
    --device /dev/nvhost-gpu \
    --device /dev/nvhost-as-gpu \
    \
    `# Camera / video devices (add as needed)` \
    $([ -e /dev/video0 ] && echo "--device /dev/video0" || echo "") \
    $([ -e /dev/video1 ] && echo "--device /dev/video1" || echo "") \
    \
    `# Volume mounts` \
    -v "${PROJECT_DIR}/videos:/app/videos:ro" \
    -v "${PROJECT_DIR}/output:/app/output:rw" \
    -v "${PROJECT_DIR}/logs:/app/logs:rw" \
    -v "${PROJECT_DIR}/config:/app/config:ro" \
    -v "${PROJECT_DIR}/models:/app/models:rw" \
    \
    `# Environment` \
    -e DISPLAY="" \
    -e PYTHONUNBUFFERED=1 \
    \
    `# Limits — Jetson Nano has 4GB RAM` \
    --memory="3g" \
    --memory-swap="3g" \
    \
    `# Detached mode` \
    -d \
    \
    "${IMAGE_NAME}:${IMAGE_TAG}" \
    --config /app/config/config.json

echo ""
echo "=============================================="
echo " Container started: ${CONTAINER_NAME}"
echo ""
echo " View live logs  : docker logs -f ${CONTAINER_NAME}"
echo " Stop            : docker stop ${CONTAINER_NAME}"
echo " Restart         : docker start ${CONTAINER_NAME}"
echo " Shell access    : docker exec -it ${CONTAINER_NAME} bash"
echo " Output video    : ${PROJECT_DIR}/output/surveillance_output.mp4"
echo "=============================================="
