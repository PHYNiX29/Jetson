#!/bin/bash
# =============================================================================
# transfer.sh — Run this on YOUR LOCAL MACHINE to transfer the project to Jetson
# Usage: bash transfer.sh
# =============================================================================

JETSON_IP="192.168.55.1"
JETSON_USER="nvidia"
JETSON_PASS="nvidia"
LOCAL_PROJECT_DIR="$(dirname "$(realpath "$0")")/.."
REMOTE_DIR="/sdcard/surveillance-project"

echo "=============================================="
echo " TRANSFER PROJECT TO JETSON NANO"
echo " From : $LOCAL_PROJECT_DIR"
echo " To   : $JETSON_USER@$JETSON_IP:$REMOTE_DIR"
echo "=============================================="
echo ""

# Check if sshpass is available (for non-interactive password)
if command -v sshpass &> /dev/null; then
    SCP="sshpass -p ${JETSON_PASS} scp"
    SSH="sshpass -p ${JETSON_PASS} ssh"
else
    echo "[INFO] sshpass not found — you'll be prompted for password."
    echo "  Install: sudo apt install sshpass"
    SCP="scp"
    SSH="ssh"
fi

# Check connectivity first
echo "[1] Checking connectivity to Jetson ..."
if ping -c 1 -W 3 "$JETSON_IP" > /dev/null 2>&1; then
    echo "  ✓ Jetson reachable at $JETSON_IP"
else
    echo "  ✗ Cannot reach $JETSON_IP"
    echo "  → Connect Jetson Nano via USB/Ethernet and try again"
    exit 1
fi

# Create remote directory structure
echo ""
echo "[2] Creating remote directory structure ..."
$SSH -o StrictHostKeyChecking=no "${JETSON_USER}@${JETSON_IP}" \
    "sudo mkdir -p /sdcard && sudo mount /dev/mmcblk1p1 /sdcard 2>/dev/null || true; \
     sudo mkdir -p ${REMOTE_DIR}/{videos,output,logs,models,config,scripts}; \
     sudo chown -R ${JETSON_USER}:${JETSON_USER} ${REMOTE_DIR}"

# Transfer the project (excluding large video files and output)
echo ""
echo "[3] Transferring project files ..."
$SCP -r \
    -o StrictHostKeyChecking=no \
    "${LOCAL_PROJECT_DIR}/Dockerfile" \
    "${LOCAL_PROJECT_DIR}/requirements.txt" \
    "${LOCAL_PROJECT_DIR}/surveillance.py" \
    "${LOCAL_PROJECT_DIR}/detector.py" \
    "${LOCAL_PROJECT_DIR}/feed_reader.py" \
    "${LOCAL_PROJECT_DIR}/frame_composer.py" \
    "${JETSON_USER}@${JETSON_IP}:${REMOTE_DIR}/"

$SCP -r -o StrictHostKeyChecking=no \
    "${LOCAL_PROJECT_DIR}/config/" \
    "${JETSON_USER}@${JETSON_IP}:${REMOTE_DIR}/"

$SCP -r -o StrictHostKeyChecking=no \
    "${LOCAL_PROJECT_DIR}/scripts/" \
    "${JETSON_USER}@${JETSON_IP}:${REMOTE_DIR}/"

echo ""
echo "[4] Setting permissions on Jetson ..."
$SSH -o StrictHostKeyChecking=no "${JETSON_USER}@${JETSON_IP}" \
    "chmod +x ${REMOTE_DIR}/scripts/*.sh"

echo ""
echo "=============================================="
echo " TRANSFER COMPLETE"
echo ""
echo " Now run on the Jetson:"
echo "   ssh ${JETSON_USER}@${JETSON_IP}"
echo "   cd ${REMOTE_DIR}"
echo "   # Copy your video files:"
echo "   cp /path/to/cam1.mp4 ${REMOTE_DIR}/videos/"
echo "   cp /path/to/cam2.mp4 ${REMOTE_DIR}/videos/"
echo "   # Build Docker image:"
echo "   bash scripts/build.sh"
echo "   # Run surveillance:"
echo "   bash scripts/run.sh"
echo "=============================================="
