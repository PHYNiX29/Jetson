# Jetson Nano Surveillance System

A **production-ready person detection surveillance system** for NVIDIA Jetson Nano (JetPack 4.6.x).

## Features

- **MobileNet SSD** person detection via OpenCV DNN (no YOLO)
- **CUDA-accelerated** inference on Jetson GPU (CPU fallback automatic)
- **Multi-feed** support: 2+ video files or USB cameras
- **Smart dashboard recording**: only active (person-detected) feeds are shown
- **MP4 output** — no display required (headless Jetson)
- Fully **Dockerised** — persistent container, no reinstall needed

## Detection Logic

| Scenario | Output Frame |
|---|---|
| Person in cam1 only | Full frame — cam1 |
| Person in cam2 only | Full frame — cam2 |
| Persons in both | Side-by-side split screen |
| No person detected | Black frame: "NO PERSON DETECTED" |

## Quick Start

```bash
# 1. Copy your video files
cp cam1.mp4 cam2.mp4 videos/

# 2. Build Docker image (on Jetson Nano)
bash scripts/build.sh

# 3. Run surveillance
bash scripts/run.sh

# 4. View logs
docker logs -f surveillance

# 5. Get output recording
ls output/surveillance_output.mp4
```

## Project Structure

```
surveillance-project/
├── Dockerfile              # L4T ARM64 image (JetPack 4.6.x)
├── requirements.txt        # Pinned Python deps for Jetson Nano
├── surveillance.py         # Main orchestrator
├── detector.py             # MobileNet SSD person detector
├── feed_reader.py          # Threaded video/camera reader
├── frame_composer.py       # Smart grid frame composer
├── test_detector.py        # Unit tests + FPS benchmark
├── config/config.json      # Runtime configuration
└── scripts/
    ├── build.sh            # Docker build
    ├── run.sh              # Run persistent container
    ├── transfer.sh         # SCP project → Jetson
    ├── verify_system.sh    # Pre-deployment host checks
    ├── verify_container.sh # In-container checks
    └── debug.sh            # Interactive debug menu
```

## Requirements

- NVIDIA Jetson Nano (4GB)
- JetPack 4.6.x (CUDA 10.2)
- Docker with NVIDIA runtime
- SD card mounted at `/sdcard`

## Base Docker Image

```
nvcr.io/nvidia/l4t-ml:r32.7.1-py3
```

Pre-built with CUDA-compiled OpenCV — no recompilation needed.

## SSH / Connection

```bash
ping 192.168.55.1
ssh nvidia@192.168.55.1     # password: nvidia
```

## Full Deployment Guide

See `scripts/verify_system.sh` for system pre-checks and `scripts/run.sh` for the complete docker run command with all GPU, camera, and volume flags.
