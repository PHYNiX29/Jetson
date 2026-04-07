#!/usr/bin/env python3
"""
feed_reader.py — Camera / Video Feed Reader
===========================================
Abstracts both file-based (MP4) and USB camera inputs.
Supports looping for video files and GStreamer pipelines for Jetson.

Author: Surveillance System v1.0
Target: Jetson Nano / JetPack 4.6.x
"""

import logging
import threading
import time
import queue

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class FeedReader:
    """
    Thread-safe feed reader for either:
        - Video files (.mp4, .avi, etc.)  — source_type: "file"
        - USB cameras (/dev/videoX)       — source_type: "usb_camera"

    Each reader runs in its own daemon thread and pushes decoded
    frames into a bounded queue.  The main surveillance loop calls
    get_frame() to pop from that queue.

    Queuing decouples heavy I/O from the detector thread so that slow
    reads never block inference on the GPU.
    """

    QUEUE_MAXSIZE = 4          # Low to avoid memory build-up on Jetson Nano

    def __init__(self, feed_config: dict, target_fps: float = 15.0):
        self.feed_id = feed_config["id"]
        self.label = feed_config.get("label", self.feed_id)
        self.source = feed_config["source"]
        self.source_type = feed_config.get("source_type", "file")
        self.loop = feed_config.get("loop", True)      # loop video files
        self.enabled = feed_config.get("enabled", True)
        self.color_bgr = tuple(feed_config.get("color_bgr", [0, 255, 0]))
        self.target_fps = target_fps

        self._cap = None
        self._frame_queue = queue.Queue(maxsize=self.QUEUE_MAXSIZE)
        self._thread = None
        self._stop_event = threading.Event()
        self._latest_frame = None
        self._frame_lock = threading.Lock()

        self.total_frames_read = 0
        self.dropped_frames = 0
        self._running = False

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    def start(self):
        """Open capture and launch background reader thread."""
        if not self.enabled:
            logger.info(f"[Feed:{self.feed_id}] Disabled — skipping")
            return

        self._open_capture()
        self._stop_event.clear()
        self._running = True
        self._thread = threading.Thread(
            target=self._reader_loop,
            name=f"feed-{self.feed_id}",
            daemon=True
        )
        self._thread.start()
        logger.info(f"[Feed:{self.feed_id}] Started — source: {self.source}")

    def stop(self):
        """Signal thread to stop and release capture."""
        self._stop_event.set()
        self._running = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=3.0)
        if self._cap:
            self._cap.release()
            self._cap = None
        logger.info(f"[Feed:{self.feed_id}] Stopped")

    def is_running(self) -> bool:
        return self._running and not self._stop_event.is_set()

    # ── Frame access ──────────────────────────────────────────────────────────

    def get_frame(self):
        """
        Return the latest available frame (non-blocking).
        Returns None if no frame is ready yet.
        """
        with self._frame_lock:
            return self._latest_frame.copy() if self._latest_frame is not None else None

    # ── Internal ──────────────────────────────────────────────────────────────

    def _open_capture(self):
        """Create cv2.VideoCapture for the configured source."""
        if self.source_type == "file":
            self._cap = cv2.VideoCapture(self.source)
            if not self._cap.isOpened():
                raise RuntimeError(
                    f"[Feed:{self.feed_id}] Cannot open video file: {self.source}\n"
                    "→ Ensure the file exists at the mounted path inside Docker."
                )
            # Report file properties
            total = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))
            src_fps = self._cap.get(cv2.CAP_PROP_FPS)
            w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            logger.info(
                f"[Feed:{self.feed_id}] File opened: {w}×{h} @ {src_fps:.1f}fps, "
                f"{total} frames"
            )

        elif self.source_type == "usb_camera":
            # USB camera — try V4L2 backend first (reliable on Jetson)
            device_index = self._parse_device_index(self.source)
            self._cap = cv2.VideoCapture(device_index, cv2.CAP_V4L2)
            if not self._cap.isOpened():
                raise RuntimeError(
                    f"[Feed:{self.feed_id}] Cannot open USB camera: {self.source}\n"
                    "→ Check: ls /dev/video*  and  v4l2-ctl --list-devices"
                )
            # Set resolution and FPS
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            self._cap.set(cv2.CAP_PROP_FPS, 30)
            logger.info(f"[Feed:{self.feed_id}] USB camera opened: {self.source}")

        else:
            raise ValueError(f"[Feed:{self.feed_id}] Unknown source_type: {self.source_type}")

    def _parse_device_index(self, source: str) -> int:
        """Convert '/dev/video0' → 0 or pass through integer strings."""
        if isinstance(source, int):
            return source
        if source.startswith("/dev/video"):
            return int(source.replace("/dev/video", ""))
        return int(source)

    def _reader_loop(self):
        """Background thread: continuously read frames and update latest_frame."""
        frame_delay = 1.0 / max(self.target_fps, 1.0)

        while not self._stop_event.is_set():
            if self._cap is None or not self._cap.isOpened():
                logger.error(f"[Feed:{self.feed_id}] Capture lost")
                self._running = False
                break

            ret, frame = self._cap.read()

            if not ret:
                # End of file
                if self.source_type == "file" and self.loop:
                    logger.debug(f"[Feed:{self.feed_id}] EOF — looping")
                    self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                else:
                    logger.info(f"[Feed:{self.feed_id}] EOF — feed ended")
                    self._running = False
                    break

            self.total_frames_read += 1

            with self._frame_lock:
                self._latest_frame = frame

            time.sleep(frame_delay)

        logger.info(
            f"[Feed:{self.feed_id}] Reader loop exited — "
            f"total frames: {self.total_frames_read}"
        )
