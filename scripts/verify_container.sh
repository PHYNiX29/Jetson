#!/bin/bash
# =============================================================================
# verify_container.sh — Run inside the Docker container to verify setup
# Usage: docker exec -it surveillance bash /app/scripts/verify_container.sh
# =============================================================================

set -uo pipefail

GREEN='\033[0;32m'
RED='\033[0;31m'
YELLOW='\033[1;33m'
CYAN='\033[0;36m'
NC='\033[0m'

PASS="${GREEN}[PASS]${NC}"
FAIL="${RED}[FAIL]${NC}"
WARN="${YELLOW}[WARN]${NC}"

echo -e "${CYAN}=============================================="
echo " CONTAINER VERIFICATION — Inside Docker"
echo -e "==============================================${NC}"
echo ""

ERRORS=0

# ── 1. Python ────────────────────────────────────────────────
echo "[1] Python"
python3 --version && echo -e "    $PASS" || echo -e "    $FAIL"
echo ""

# ── 2. OpenCV ────────────────────────────────────────────────
echo "[2] OpenCV version and CUDA support"
python3 -c "
import cv2
print(f'  OpenCV version: {cv2.__version__}')
cuda_count = cv2.cuda.getCudaEnabledDeviceCount()
print(f'  CUDA-enabled devices: {cuda_count}')
build = cv2.getBuildInformation()
if 'CUDA' in build:
    for line in build.split('\n'):
        if 'CUDA' in line or 'cuDNN' in line:
            print(f'  {line.strip()}')
" 2>&1
echo ""

# ── 3. DNN backends ──────────────────────────────────────────
echo "[3] OpenCV DNN CUDA backend"
python3 -c "
import cv2, numpy as np
net_available = hasattr(cv2.dnn, 'DNN_BACKEND_CUDA')
print(f'  DNN_BACKEND_CUDA available: {net_available}')
" 2>&1
echo ""

# ── 4. NumPy ─────────────────────────────────────────────────
echo "[4] NumPy"
python3 -c "import numpy as np; print(f'  NumPy: {np.__version__}')"
echo ""

# ── 5. Model files ───────────────────────────────────────────
echo "[5] Model files"
for f in /app/models/MobileNetSSD_deploy.prototxt /app/models/MobileNetSSD_deploy.caffemodel; do
    if [ -f "$f" ]; then
        SIZE=$(du -sh "$f" | cut -f1)
        echo -e "  $PASS $f ($SIZE)"
    else
        echo -e "  $FAIL MISSING: $f"
        ERRORS=$((ERRORS+1))
    fi
done
echo ""

# ── 6. Video files ───────────────────────────────────────────
echo "[6] Input video files"
for f in /app/videos/cam1.mp4 /app/videos/cam2.mp4; do
    if [ -f "$f" ]; then
        SIZE=$(du -sh "$f" | cut -f1)
        echo -e "  $PASS $f ($SIZE)"
    else
        echo -e "  $WARN MISSING: $f — copy to /sdcard/surveillance-project/videos/"
    fi
done
echo ""

# ── 7. Output dir writable ───────────────────────────────────
echo "[7] Output directory writable"
if touch /app/output/.write_test 2>/dev/null; then
    rm -f /app/output/.write_test
    echo -e "  $PASS /app/output is writable"
else
    echo -e "  $FAIL /app/output is NOT writable"
    ERRORS=$((ERRORS+1))
fi
echo ""

# ── 8. FFmpeg ────────────────────────────────────────────────
echo "[8] FFmpeg"
if command -v ffmpeg &> /dev/null; then
    echo -e "  $PASS $(ffmpeg -version 2>&1 | head -1)"
else
    echo -e "  $FAIL FFmpeg not found"
    ERRORS=$((ERRORS+1))
fi
echo ""

# ── 9. VideoWriter codec test ────────────────────────────────
echo "[9] OpenCV VideoWriter codec test"
python3 -c "
import cv2, numpy as np, tempfile, os
tmp = '/tmp/codec_test.mp4'
writer = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*'mp4v'), 15, (640, 480))
if writer.isOpened():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    for _ in range(10):
        writer.write(frame)
    writer.release()
    size = os.path.getsize(tmp)
    os.remove(tmp)
    print(f'  PASS mp4v VideoWriter OK (test file: {size} bytes)')
else:
    print('  FAIL mp4v VideoWriter could not open')
" 2>&1
echo ""

# ── 10. Full pipeline smoke test ─────────────────────────────
echo "[10] Full detector smoke test (CPU mode)"
python3 -c "
import cv2, numpy as np, sys
sys.path.insert(0, '/app')

# Check if model files exist
import os
prototxt = '/app/models/MobileNetSSD_deploy.prototxt'
caffemodel = '/app/models/MobileNetSSD_deploy.caffemodel'

if not (os.path.exists(prototxt) and os.path.exists(caffemodel)):
    print('  SKIP — model files not yet downloaded')
else:
    net = cv2.dnn.readNetFromCaffe(prototxt, caffemodel)
    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
    dummy = np.zeros((300, 300, 3), dtype=np.uint8)
    blob = cv2.dnn.blobFromImage(dummy, 0.007843, (300,300), (127.5,)*3)
    net.setInput(blob)
    out = net.forward()
    print(f'  PASS Detector forward pass OK — output shape: {out.shape}')
" 2>&1
echo ""

# ── Summary ──────────────────────────────────────────────────
echo -e "${CYAN}=============================================="
if [ $ERRORS -eq 0 ]; then
    echo -e "${GREEN} CONTAINER VERIFICATION PASSED${NC}"
else
    echo -e "${RED} $ERRORS ERROR(S) — fix before running${NC}"
fi
echo -e "${CYAN}==============================================${NC}"
