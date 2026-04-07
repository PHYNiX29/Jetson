#!/bin/bash
# =============================================================================
# debug.sh — Debugging helpers for the surveillance container
# =============================================================================

CONTAINER_NAME="surveillance"

echo "════════════════════════════════════════"
echo "  SURVEILLANCE SYSTEM — DEBUG MENU"
echo "════════════════════════════════════════"
echo ""
echo "  1) View live container logs"
echo "  2) Open shell inside container"
echo "  3) Run container verification script"
echo "  4) Show GPU usage (tegrastats)"
echo "  5) Show container resource stats"
echo "  6) Check output MP4 file"
echo "  7) Play output MP4 via ffprobe"
echo "  8) List all docker containers"
echo "  9) Restart surveillance container"
echo "  0) Exit"
echo ""
read -p "Choose option: " CHOICE

case $CHOICE in
    1)
        echo "[INFO] Showing logs (Ctrl+C to stop) ..."
        docker logs -f "$CONTAINER_NAME"
        ;;
    2)
        echo "[INFO] Opening shell ..."
        docker exec -it "$CONTAINER_NAME" bash
        ;;
    3)
        echo "[INFO] Running container verification ..."
        docker exec -it "$CONTAINER_NAME" bash /app/scripts/verify_container.sh
        ;;
    4)
        echo "[INFO] GPU/Thermal stats (Ctrl+C to stop) ..."
        tegrastats
        ;;
    5)
        echo "[INFO] Container resource stats ..."
        docker stats "$CONTAINER_NAME" --no-stream
        ;;
    6)
        OUTPUT_PATH="/sdcard/surveillance-project/output/surveillance_output.mp4"
        if [ -f "$OUTPUT_PATH" ]; then
            echo "[INFO] Output MP4 found:"
            ls -lh "$OUTPUT_PATH"
        else
            echo "[WARN] Output MP4 not yet created: $OUTPUT_PATH"
        fi
        ;;
    7)
        OUTPUT_PATH="/sdcard/surveillance-project/output/surveillance_output.mp4"
        if command -v ffprobe &> /dev/null; then
            ffprobe -v quiet -print_format json -show_format -show_streams "$OUTPUT_PATH" 2>&1
        else
            echo "[WARN] ffprobe not installed on host"
            echo "  → Install: sudo apt install ffmpeg"
        fi
        ;;
    8)
        docker ps -a
        ;;
    9)
        echo "[INFO] Restarting container ..."
        docker restart "$CONTAINER_NAME"
        sleep 2
        docker logs --tail=20 "$CONTAINER_NAME"
        ;;
    0)
        exit 0
        ;;
    *)
        echo "[ERROR] Invalid option"
        exit 1
        ;;
esac
