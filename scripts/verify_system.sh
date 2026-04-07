#!/bin/bash
# =============================================================================
# verify_system.sh — Pre-deployment verification for Jetson Nano
# Run this ON THE JETSON NANO DIRECTLY (not in Docker) before building
# =============================================================================

set -uo pipefail

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
CYAN='\033[0;36m'
NC='\033[0m' # No Color

PASS="${GREEN}[PASS]${NC}"
FAIL="${RED}[FAIL]${NC}"
WARN="${YELLOW}[WARN]${NC}"
INFO="${CYAN}[INFO]${NC}"

echo -e "${CYAN}=============================================="
echo " JETSON NANO — SYSTEM VERIFICATION SCRIPT"
echo " Surveillance Project Pre-Deployment Check"
echo -e "==============================================${NC}"
echo ""

ERRORS=0

# ── 1. System info ────────────────────────────────────────────────────────────
echo -e "${INFO} [1] System Information"
echo "  Hostname  : $(hostname)"
echo "  OS        : $(cat /etc/os-release | grep PRETTY | cut -d= -f2 | tr -d '"')"
echo "  Arch      : $(uname -m)"
echo "  Kernel    : $(uname -r)"
echo ""

# ── 2. Docker ─────────────────────────────────────────────────────────────────
echo -e "${INFO} [2] Docker"
if command -v docker &> /dev/null; then
    DOCKER_VER=$(docker --version)
    echo -e "  $PASS Docker installed: $DOCKER_VER"
    if docker info > /dev/null 2>&1; then
        echo -e "  $PASS Docker daemon running"
    else
        echo -e "  $FAIL Docker daemon not running → sudo systemctl start docker"
        ERRORS=$((ERRORS+1))
    fi
else
    echo -e "  $FAIL Docker not found → Install: sudo apt install docker.io"
    ERRORS=$((ERRORS+1))
fi
echo ""

# ── 3. NVIDIA runtime ─────────────────────────────────────────────────────────
echo -e "${INFO} [3] NVIDIA Runtime"
if docker info 2>/dev/null | grep -q "nvidia"; then
    echo -e "  $PASS NVIDIA container runtime registered"
else
    echo -e "  $WARN NVIDIA runtime not in docker info"
    echo "    → Install: sudo apt install nvidia-container-runtime"
    echo "    → Then: sudo systemctl restart docker"
fi

# Check NVIDIA GPU
if command -v nvcc &> /dev/null; then
    CUDA_VER=$(nvcc --version | grep release | awk '{print $6}' | tr -d ',')
    echo -e "  $PASS CUDA found: $CUDA_VER"
else
    echo -e "  $WARN nvcc not in PATH — CUDA may still be installed at /usr/local/cuda"
fi

if ls /dev/nvhost-gpu > /dev/null 2>&1; then
    echo -e "  $PASS GPU device /dev/nvhost-gpu present"
else
    echo -e "  $WARN /dev/nvhost-gpu not found"
fi
echo ""

# ── 4. GPU visibility test inside Docker ──────────────────────────────────────
echo -e "${INFO} [4] GPU Visibility Inside Docker"
if docker run --rm --runtime nvidia nvcr.io/nvidia/l4t-base:r32.7.1 \
    bash -c "ls /dev/nvhost-gpu && echo GPU_OK" 2>/dev/null | grep -q "GPU_OK"; then
    echo -e "  $PASS GPU accessible inside Docker container"
else
    echo -e "  $WARN Cannot verify GPU in Docker (image may not be pulled yet)"
    echo "    → This will be tested after: docker pull nvcr.io/nvidia/l4t-ml:r32.7.1-py3"
fi
echo ""

# ── 5. Storage verification ────────────────────────────────────────────────────
echo -e "${INFO} [5] Storage"
echo "  Disk usage:"
df -h | grep -E "^(Filesystem|/dev|tmpfs)" | head -8
echo ""

# SD card check
if lsblk | grep -q "mmcblk1"; then
    echo -e "  $PASS SD card detected (mmcblk1)"
    if mount | grep -q "/sdcard"; then
        echo -e "  $PASS /sdcard is mounted"
        SDCARD_FREE=$(df -h /sdcard | tail -1 | awk '{print $4}')
        echo "    Free space: $SDCARD_FREE"
    else
        echo -e "  $WARN /sdcard not mounted"
        echo "    → Run: sudo mount /dev/mmcblk1p1 /sdcard"
    fi
else
    echo -e "  $WARN mmcblk1 not detected — SD card may not be inserted"
fi
echo ""

# ── 6. Video devices ──────────────────────────────────────────────────────────
echo -e "${INFO} [6] Camera / Video Devices"
if ls /dev/video* > /dev/null 2>&1; then
    for dev in /dev/video*; do
        echo -e "  $PASS Found: $dev"
        if command -v v4l2-ctl &> /dev/null; then
            v4l2-ctl --device="$dev" --info 2>/dev/null | grep "Card type" | sed 's/^/    /'
        fi
    done
else
    echo "  No /dev/video* devices found (OK for file-only mode)"
fi
echo ""

# ── 7. FFmpeg ────────────────────────────────────────────────────────────────
echo -e "${INFO} [7] FFmpeg and Codec Support"
if command -v ffmpeg &> /dev/null; then
    FFMPEG_VER=$(ffmpeg -version 2>&1 | head -1)
    echo -e "  $PASS FFmpeg: $FFMPEG_VER"
    # Check mp4v codec
    if ffmpeg -codecs 2>/dev/null | grep -q "mp4v"; then
        echo -e "  $PASS mp4v codec available"
    else
        echo -e "  $WARN mp4v codec not listed — may still work"
    fi
    # Check H.264
    if ffmpeg -codecs 2>/dev/null | grep -q "h264"; then
        echo -e "  $PASS H.264 codec available"
    fi
else
    echo -e "  $WARN FFmpeg not found on host"
    echo "    → Install: sudo apt install ffmpeg"
    echo "    → (FFmpeg IS included inside the Docker image)"
fi
echo ""

# ── 8. Python and OpenCV ──────────────────────────────────────────────────────
echo -e "${INFO} [8] Python / OpenCV (host)"
if command -v python3 &> /dev/null; then
    PY_VER=$(python3 --version)
    echo -e "  $PASS $PY_VER"
    if python3 -c "import cv2; print(cv2.getBuildInformation())" 2>/dev/null | grep -q "CUDA"; then
        echo -e "  $PASS OpenCV with CUDA support detected on host"
    else
        echo "  OpenCV CUDA check: will run inside Docker (expected)"
    fi
else
    echo -e "  $WARN python3 not found on host system"
fi
echo ""

# ── 9. Editor tools ───────────────────────────────────────────────────────────
echo -e "${INFO} [9] Editor Tools"
for tool in nano vim; do
    if command -v $tool &> /dev/null; then
        echo -e "  $PASS $tool available"
    else
        echo -e "  $WARN $tool not found → sudo apt install $tool"
    fi
done
echo ""

# ── Summary ────────────────────────────────────────────────────────────────────
echo -e "${CYAN}=============================================="
if [ $ERRORS -eq 0 ]; then
    echo -e "${GREEN} ALL CRITICAL CHECKS PASSED"
    echo -e " System ready for surveillance deployment.${NC}"
else
    echo -e "${RED} $ERRORS CRITICAL ERROR(S) FOUND"
    echo -e " Fix errors above before proceeding.${NC}"
fi
echo -e "${CYAN}=============================================="
echo ""
echo -e " Next steps:"
echo "  1. Mount SD card  : sudo mount /dev/mmcblk1p1 /sdcard"
echo "  2. Copy project   : scp -r surveillance-project/ nvidia@192.168.55.1:/sdcard/"
echo -e "  3. Build Docker   : cd /sdcard/surveillance-project && ./scripts/build.sh"
echo -e "  4. Run           : ./scripts/run.sh"
echo -e "${CYAN}==============================================${NC}"
