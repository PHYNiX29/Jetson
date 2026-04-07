#!/usr/bin/env python3
"""
detector.py — MobileNet SSD Person Detector
============================================
Uses OpenCV DNN module with MobileNet SSD (Caffe) model.
Supports CUDA backend for Jetson Nano GPU acceleration.
Gracefully falls back to CPU if CUDA is unavailable.

Author: Surveillance System v1.0
Target: Jetson Nano / JetPack 4.6.x / CUDA 10.2
"""

import os
import sys
import logging
import time
import urllib.request

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# ── MobileNet SSD class labels ────────────────────────────────────────────────
SSD_CLASSES = [
    "background", "aeroplane", "bicycle", "bird", "boat",
    "bottle", "bus", "car", "cat", "chair", "cow", "diningtable",
    "dog", "horse", "motorbike", "person", "pottedplant",
    "sheep", "sofa", "train", "tvmonitor"
]
PERSON_CLASS_ID = 15

# ── Model download URLs ───────────────────────────────────────────────────────
MODEL_URLS = {
    "MobileNetSSD_deploy.prototxt": (
        "https://raw.githubusercontent.com/chuanqi305/MobileNet-SSD/master/deploy.prototxt"
    ),
    "MobileNetSSD_deploy.caffemodel": (
        "https://github.com/PINTO0309/MobileNet-SSD-RealSense/raw/master/caffemodel/MobileNetSSD_deploy.caffemodel"
    ),
}


class PersonDetector:
    """
    MobileNet SSD based person detector using OpenCV DNN.

    Detection pipeline:
        1. Resize frame to 300×300 (SSD requirement)
        2. Normalize via mean subtraction + scale factor (SSD preprocessing)
        3. Run forward pass through the network
        4. Filter detections by confidence and class == "person"
        5. Return bounding boxes and confidences

    CUDA backend is used if available (Jetson Nano GPU).
    Falls back to CPU automatically.
    """

    def __init__(self, config: dict):
        self.config = config
        self.net = None
        self.use_cuda = config.get("use_cuda", True)
        self.confidence_threshold = config.get("confidence_threshold", 0.45)
        self.nms_threshold = config.get("nms_threshold", 0.4)
        self.input_size = tuple(config.get("input_size", [300, 300]))
        self.mean = tuple(config.get("mean_subtraction", [127.5, 127.5, 127.5]))
        self.scale = config.get("scale_factor", 0.007843)

        self.prototxt_path = config.get("prototxt", "/app/models/MobileNetSSD_deploy.prototxt")
        self.caffemodel_path = config.get("caffemodel", "/app/models/MobileNetSSD_deploy.caffemodel")
        self.models_dir = os.path.dirname(self.prototxt_path)

        self._load_model()

    # ── Model loading ─────────────────────────────────────────────────────────

    def _ensure_models(self):
        """Download models if not present in the expected locations."""
        os.makedirs(self.models_dir, exist_ok=True)
        for filename, url in MODEL_URLS.items():
            dest = os.path.join(self.models_dir, filename)
            if os.path.exists(dest) and os.path.getsize(dest) > 1024:
                logger.info(f"[Detector] Model present: {filename}")
                continue
            logger.warning(f"[Detector] Model missing — downloading: {filename}")
            try:
                self._download_with_progress(url, dest, filename)
            except Exception as e:
                logger.error(f"[Detector] Download failed for {filename}: {e}")
                raise RuntimeError(
                    f"Model file not found and download failed: {dest}\n"
                    "Please manually copy the model files into /app/models/"
                ) from e

    def _download_with_progress(self, url: str, dest: str, label: str):
        """Download a file with progress logging."""
        def hook(count, block_size, total_size):
            if total_size > 0 and count % 100 == 0:
                percent = min(int(count * block_size * 100 / total_size), 100)
                logger.info(f"  Downloading {label}: {percent}%")

        urllib.request.urlretrieve(url, dest, hook)
        logger.info(f"  Saved: {dest}")

    def _load_model(self):
        """Load MobileNet SSD and configure compute backend."""
        self._ensure_models()

        logger.info("[Detector] Loading MobileNet SSD model ...")
        try:
            self.net = cv2.dnn.readNetFromCaffe(
                self.prototxt_path,
                self.caffemodel_path
            )
        except cv2.error as e:
            raise RuntimeError(
                f"Cannot load model:\n  prototxt: {self.prototxt_path}\n"
                f"  caffemodel: {self.caffemodel_path}\nOpenCV error: {e}"
            )

        # ── Backend selection ──────────────────────────────────────────────
        if self.use_cuda:
            if self._try_set_cuda_backend():
                logger.info("[Detector] ✓ CUDA backend enabled (Jetson GPU active)")
            else:
                logger.warning("[Detector] ⚠ CUDA backend unavailable — using CPU")
                self.use_cuda = False
        else:
            self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
            self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
            logger.info("[Detector] CPU backend active")

    def _try_set_cuda_backend(self) -> bool:
        """Attempt to configure CUDA; return True on success."""
        try:
            self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
            self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA)
            # Warm-up forward pass to verify CUDA actually works
            dummy = np.zeros((300, 300, 3), dtype=np.uint8)
            blob = cv2.dnn.blobFromImage(dummy, self.scale, (300, 300), self.mean)
            self.net.setInput(blob)
            self.net.forward()
            return True
        except Exception as e:
            logger.warning(f"[Detector] CUDA warmup failed: {e}")
            # Reset to CPU
            self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
            self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
            return False

    # ── Detection API ─────────────────────────────────────────────────────────

    def detect(self, frame: np.ndarray) -> list:
        """
        Run person detection on a single frame.

        Parameters
        ----------
        frame   BGR frame from OpenCV (any resolution)

        Returns
        -------
        List of dicts:
            {
                "box":        (x1, y1, x2, y2)  — pixel coords in original frame,
                "confidence": float              — detection confidence [0,1],
                "label":      "person"
            }
        """
        if frame is None or frame.size == 0:
            return []

        h, w = frame.shape[:2]
        blob = cv2.dnn.blobFromImage(
            cv2.resize(frame, self.input_size),
            self.scale,
            self.input_size,
            self.mean,
            swapRB=False,
            crop=False
        )
        self.net.setInput(blob)
        detections = self.net.forward()   # shape: (1, 1, N, 7)

        results = []
        for i in range(detections.shape[2]):
            confidence = float(detections[0, 0, i, 2])
            class_id = int(detections[0, 0, i, 1])

            if class_id != PERSON_CLASS_ID:
                continue
            if confidence < self.confidence_threshold:
                continue

            # Bounding box in [0,1] space → pixel coords
            x1 = max(0, int(detections[0, 0, i, 3] * w))
            y1 = max(0, int(detections[0, 0, i, 4] * h))
            x2 = min(w, int(detections[0, 0, i, 5] * w))
            y2 = min(h, int(detections[0, 0, i, 6] * h))

            results.append({
                "box": (x1, y1, x2, y2),
                "confidence": confidence,
                "label": "person"
            })

        return results

    def get_backend_name(self) -> str:
        return "CUDA (Jetson GPU)" if self.use_cuda else "CPU (OpenCV DNN)"
