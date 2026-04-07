#!/usr/bin/env python3
"""
test_detector.py — Offline unit test for the person detector
============================================================
Run inside the Docker container to verify the detector works
without live video feeds.

Usage:
    docker exec -it surveillance python3 /app/test_detector.py
    or
    python3 test_detector.py --no-cuda
"""

import argparse
import sys
import time
import os
import logging

import cv2
import numpy as np

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)-8s] %(message)s")
log = logging.getLogger("test_detector")


def create_test_frame_with_rect(width=640, height=480, color=(100, 150, 200)):
    """Create a synthetic test frame (not a real person — just functional test)."""
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    frame[:] = (30, 30, 30)  # dark grey background

    # Draw a rough "person-like" colored rectangle
    # (The detector won't recognize this as a person, but tests forward pass)
    cv2.rectangle(frame, (220, 80), (300, 380), color, -1)  # body
    cv2.circle(frame, (260, 60), 40, (200, 180, 150), -1)   # "head"

    cv2.putText(frame, "TEST FRAME", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2)
    return frame


def test_model_load(prototxt, caffemodel, use_cuda):
    """Test that the model loads successfully."""
    log.info("[TEST 1] Model load test ...")
    if not os.path.exists(prototxt):
        log.error(f"  Missing: {prototxt}")
        return False
    if not os.path.exists(caffemodel):
        log.error(f"  Missing: {caffemodel}")
        log.error("  → Run: python3 /app/scripts/download_models.py")
        return False

    try:
        net = cv2.dnn.readNetFromCaffe(prototxt, caffemodel)

        if use_cuda:
            try:
                net.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
                net.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA)
                log.info("  Backend: CUDA (Jetson GPU)")
            except Exception:
                net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
                net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
                log.warning("  Backend: CPU (CUDA failed — fallback)")
        else:
            net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
            net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
            log.info("  Backend: CPU")

        log.info("  ✓ Model loaded")
        return net
    except Exception as e:
        log.error(f"  ✗ Model load failed: {e}")
        return None


def test_forward_pass(net):
    """Test a single forward pass with a synthetic frame."""
    log.info("[TEST 2] Forward pass test ...")
    frame = create_test_frame_with_rect()
    blob = cv2.dnn.blobFromImage(
        cv2.resize(frame, (300, 300)),
        0.007843, (300, 300), (127.5, 127.5, 127.5)
    )
    net.setInput(blob)

    t0 = time.time()
    detections = net.forward()
    elapsed = (time.time() - t0) * 1000

    log.info(f"  ✓ Forward pass completed in {elapsed:.1f}ms")
    log.info(f"  Output shape: {detections.shape}")
    return detections


def test_detection_on_frame(net, frame_path=None):
    """Test detection on a real image file if provided."""
    if frame_path is None or not os.path.exists(frame_path):
        log.info("[TEST 3] No test image provided — using synthetic frame")
        frame = create_test_frame_with_rect()
    else:
        log.info(f"[TEST 3] Running detection on: {frame_path}")
        frame = cv2.imread(frame_path)
        if frame is None:
            log.error(f"  Cannot load image: {frame_path}")
            return

    h, w = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(
        cv2.resize(frame, (300, 300)),
        0.007843, (300, 300), (127.5, 127.5, 127.5)
    )
    net.setInput(blob)
    detections = net.forward()

    PERSON_CLASS = 15
    CONFIDENCE_THRESHOLD = 0.45
    person_count = 0

    for i in range(detections.shape[2]):
        conf = float(detections[0, 0, i, 2])
        cls = int(detections[0, 0, i, 1])
        if cls == PERSON_CLASS and conf > CONFIDENCE_THRESHOLD:
            person_count += 1
            x1 = int(detections[0, 0, i, 3] * w)
            y1 = int(detections[0, 0, i, 4] * h)
            x2 = int(detections[0, 0, i, 5] * w)
            y2 = int(detections[0, 0, i, 6] * h)
            log.info(f"  Person #{person_count}: conf={conf:.3f}  box=({x1},{y1},{x2},{y2})")

    if person_count == 0:
        log.info("  No persons detected (expected for synthetic frame)")
    else:
        log.info(f"  ✓ Detected {person_count} person(s)")


def test_video_file(video_path):
    """Test that a video file can be opened and read."""
    log.info(f"[TEST 4] Video file test: {video_path}")
    if not os.path.exists(video_path):
        log.warning(f"  SKIP — file not found: {video_path}")
        return

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        log.error(f"  ✗ Cannot open: {video_path}")
        return

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    ret, frame = cap.read()
    cap.release()

    if ret:
        log.info(f"  ✓ Opened: {width}×{height} @ {fps:.1f}fps, {total} frames")
    else:
        log.error(f"  ✗ Cannot read first frame")


def test_videowriter():
    """Test VideoWriter can create an MP4 file."""
    log.info("[TEST 5] VideoWriter (mp4v codec) test ...")
    test_path = "/tmp/videowriter_test.mp4"
    writer = cv2.VideoWriter(
        test_path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        15, (640, 480)
    )
    if not writer.isOpened():
        log.error("  ✗ VideoWriter failed to open")
        return

    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    for i in range(30):
        frame[:] = (i * 8, 0, 0)
        writer.write(frame)
    writer.release()

    size = os.path.getsize(test_path) if os.path.exists(test_path) else 0
    if size > 1024:
        log.info(f"  ✓ VideoWriter OK — wrote {size} bytes to {test_path}")
        os.remove(test_path)
    else:
        log.error("  ✗ VideoWriter produced empty/no file")


def test_inference_fps(net, n_frames=50):
    """Benchmark inference speed."""
    log.info(f"[TEST 6] Inference FPS benchmark ({n_frames} frames) ...")
    frame = create_test_frame_with_rect()

    t0 = time.time()
    for _ in range(n_frames):
        blob = cv2.dnn.blobFromImage(
            cv2.resize(frame, (300, 300)),
            0.007843, (300, 300), (127.5,) * 3
        )
        net.setInput(blob)
        net.forward()

    elapsed = time.time() - t0
    fps = n_frames / elapsed
    ms_per_frame = (elapsed / n_frames) * 1000
    log.info(f"  ✓ Inference speed: {fps:.1f} FPS  ({ms_per_frame:.1f}ms/frame)")
    return fps


def main():
    parser = argparse.ArgumentParser(description="Surveillance detector unit tests")
    parser.add_argument("--no-cuda", action="store_true", help="Force CPU mode")
    parser.add_argument("--image", type=str, default=None, help="Test with this image file")
    parser.add_argument(
        "--prototxt",
        default="/app/models/MobileNetSSD_deploy.prototxt"
    )
    parser.add_argument(
        "--caffemodel",
        default="/app/models/MobileNetSSD_deploy.caffemodel"
    )
    args = parser.parse_args()

    log.info("=" * 55)
    log.info("  SURVEILLANCE SYSTEM — DETECTOR UNIT TESTS")
    log.info(f"  OpenCV: {cv2.__version__}")
    log.info(f"  CUDA devices: {cv2.cuda.getCudaEnabledDeviceCount()}")
    log.info("=" * 55)

    use_cuda = not args.no_cuda

    # Run tests
    net = test_model_load(args.prototxt, args.caffemodel, use_cuda)
    if net is None:
        log.error("Cannot continue without model — exiting")
        sys.exit(1)

    test_forward_pass(net)
    test_detection_on_frame(net, args.image)
    test_video_file("/app/videos/cam1.mp4")
    test_video_file("/app/videos/cam2.mp4")
    test_videowriter()
    fps = test_inference_fps(net)

    log.info("=" * 55)
    log.info("  ALL TESTS COMPLETED")
    log.info(f"  Inference speed: {fps:.1f} FPS")
    log.info("=" * 55)


if __name__ == "__main__":
    main()
