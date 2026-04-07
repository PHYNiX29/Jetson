#!/usr/bin/env python3
"""
surveillance.py — Main Surveillance System Orchestrator
=======================================================
Entry point for the Jetson Nano surveillance system.

Pipeline:
    1. Load configuration (config/config.json or --config path)
    2. Initialize PersonDetector (MobileNet SSD / OpenCV DNN)
    3. Launch FeedReader threads for all configured inputs
    4. Enter main processing loop:
        a. Grab latest frame from each feed
        b. Run person detection on each frame (respecting skip_frames)
        c. Collect "active" feeds (where person detected)
        d. Compose output frame via FrameComposer
        e. Write frame to output MP4 via VideoWriter
    5. On exit (Ctrl-C or all feeds ended): release all resources

Author: Surveillance System v1.0
Target: Jetson Nano / JetPack 4.6.x / CUDA 10.2
"""

import argparse
import json
import logging
import os
import signal
import sys
import time
from datetime import datetime
from typing import List, Dict, Optional

import cv2
import numpy as np

from detector import PersonDetector
from feed_reader import FeedReader
from frame_composer import FrameComposer

# ── Logging setup ─────────────────────────────────────────────────────────────

def setup_logging(log_level: str, log_file: Optional[str] = None):
    level = getattr(logging, log_level.upper(), logging.INFO)
    handlers = [logging.StreamHandler(sys.stdout)]
    if log_file:
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        handlers.append(logging.FileHandler(log_file))
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)-8s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=handlers
    )


# ── Config loader ─────────────────────────────────────────────────────────────

def load_config(config_path: str) -> dict:
    if not os.path.exists(config_path):
        raise FileNotFoundError(
            f"Config file not found: {config_path}\n"
            "→ Mount the config directory with: -v /sdcard/surveillance-project/config:/app/config"
        )
    with open(config_path, "r") as f:
        raw = f.read()
    # Strip comments (lines starting with "_comment")
    import re
    cleaned = re.sub(r'"_comment"\s*:\s*"[^"]*",?\n?', '', raw)
    return json.loads(cleaned)


# ── Video writer factory ──────────────────────────────────────────────────────

def create_video_writer(config: dict) -> cv2.VideoWriter:
    out_cfg = config.get("output", {})
    output_path = out_cfg.get("path", "/app/output/surveillance_output.mp4")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    width = out_cfg.get("width", 1280)
    height = out_cfg.get("height", 720)
    fps = out_cfg.get("fps", 15)
    fourcc_str = out_cfg.get("fourcc", "mp4v")

    fourcc = cv2.VideoWriter_fourcc(*fourcc_str)
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    if not writer.isOpened():
        raise RuntimeError(
            f"Cannot create VideoWriter at: {output_path}\n"
            "→ Ensure /app/output is writable and codec 'mp4v' is available.\n"
            "→ Try: ffmpeg -codecs | grep mp4v"
        )

    logging.getLogger(__name__).info(
        f"[Writer] Output: {output_path}  |  {width}×{height} @ {fps}fps  |  codec: {fourcc_str}"
    )
    return writer, output_path


# ── Detection rate limiter ────────────────────────────────────────────────────

class DetectionScheduler:
    """
    Runs full inference only every N frames per feed.
    Between those frames, the last known detection result is reused.
    This is critical on Jetson Nano to maintain throughput.
    """

    def __init__(self, detection_interval: int = 3):
        self.interval = max(1, detection_interval)
        self._counters: Dict[str, int] = {}
        self._last_results: Dict[str, list] = {}

    def should_detect(self, feed_id: str) -> bool:
        count = self._counters.get(feed_id, 0)
        self._counters[feed_id] = (count + 1) % self.interval
        return count == 0

    def get_last(self, feed_id: str) -> list:
        return self._last_results.get(feed_id, [])

    def update(self, feed_id: str, results: list):
        self._last_results[feed_id] = results


# ── Main surveillance loop ────────────────────────────────────────────────────

class SurveillanceSystem:

    def __init__(self, config: dict):
        self.config = config
        self.log = logging.getLogger(self.__class__.__name__)
        self._running = False
        self._feeds: List[FeedReader] = []
        self._writer: Optional[cv2.VideoWriter] = None
        self._output_path: str = ""

    def run(self):
        self.log.info("=" * 60)
        self.log.info("  SURVEILLANCE SYSTEM — JETSON NANO")
        self.log.info(f"  OpenCV version: {cv2.__version__}")
        self.log.info(f"  CUDA support: {cv2.cuda.getCudaEnabledDeviceCount() > 0}")
        self.log.info("=" * 60)

        # ── Init components ───────────────────────────────────────────────
        self.log.info("[Main] Initializing detector ...")
        detector = PersonDetector(self.config.get("detector", {}))
        self.log.info(f"[Main] Detector backend: {detector.get_backend_name()}")

        composer = FrameComposer(self.config)

        perf_cfg = self.config.get("performance", {})
        scheduler = DetectionScheduler(
            detection_interval=perf_cfg.get("detection_interval_frames", 3)
        )

        # ── Start feed readers ────────────────────────────────────────────
        self.log.info("[Main] Starting feed readers ...")
        enabled_feeds_cfg = [f for f in self.config.get("feeds", []) if f.get("enabled", True)]

        if not enabled_feeds_cfg:
            self.log.error("[Main] No enabled feeds in config — exiting.")
            return

        out_fps = self.config.get("output", {}).get("fps", 15)
        for feed_cfg in enabled_feeds_cfg:
            reader = FeedReader(feed_cfg, target_fps=out_fps)
            try:
                reader.start()
                self._feeds.append(reader)
            except Exception as e:
                self.log.error(f"[Main] Feed '{feed_cfg['id']}' failed to start: {e}")

        if not self._feeds:
            self.log.error("[Main] All feeds failed — exiting.")
            return

        # ── Create video writer ───────────────────────────────────────────
        self._writer, self._output_path = create_video_writer(self.config)

        # ── Register signal handlers ──────────────────────────────────────
        self._running = True
        signal.signal(signal.SIGINT, self._handle_signal)
        signal.signal(signal.SIGTERM, self._handle_signal)

        # ── Warm-up pause to let feed threads fill their buffers ──────────
        self.log.info("[Main] Warm-up pause (2s) ...")
        time.sleep(2.0)

        # ── Statistics ────────────────────────────────────────────────────
        total_frames_written = 0
        frames_with_detection = 0
        frames_no_detection = 0
        loop_start = time.time()
        frame_interval = 1.0 / max(out_fps, 1)

        self.log.info("[Main] ✓ Entering main surveillance loop ...")
        self.log.info(f"[Main]   Output: {self._output_path}")
        self.log.info(f"[Main]   Feeds: {[f.feed_id for f in self._feeds]}")
        self.log.info("[Main]   Press Ctrl+C to stop gracefully.")

        while self._running:
            loop_tick = time.time()

            # Check if all feeds ended (non-looping files)
            active_readers = [r for r in self._feeds if r.is_running()]
            if not active_readers:
                self.log.info("[Main] All feeds ended — stopping loop.")
                break

            # ── Grab frames from all readers ──────────────────────────────
            feed_frames: Dict[str, np.ndarray] = {}
            for reader in active_readers:
                frame = reader.get_frame()
                if frame is not None:
                    feed_frames[reader.feed_id] = (frame, reader)

            # ── Run detection on each feed ────────────────────────────────
            active_feeds = []   # feeds with person detected

            for feed_id, (frame, reader) in feed_frames.items():
                if scheduler.should_detect(feed_id):
                    detections = detector.detect(frame)
                    scheduler.update(feed_id, detections)
                else:
                    detections = scheduler.get_last(feed_id)

                if detections:
                    active_feeds.append({
                        "id": feed_id,
                        "label": reader.label,
                        "frame": frame,
                        "detections": detections,
                        "color_bgr": reader.color_bgr,
                    })
                    self.log.debug(
                        f"[Loop] {feed_id}: {len(detections)} person(s) detected"
                    )

            # ── Compose and write frame ───────────────────────────────────
            output_frame = composer.compose(active_feeds)
            self._writer.write(output_frame)
            total_frames_written += 1

            if active_feeds:
                frames_with_detection += 1
            else:
                frames_no_detection += 1

            # ── Progress log every 100 frames ─────────────────────────────
            if total_frames_written % 100 == 0:
                elapsed = time.time() - loop_start
                actual_fps = total_frames_written / max(elapsed, 0.001)
                self.log.info(
                    f"[Stats] Frames: {total_frames_written}  |  "
                    f"With person: {frames_with_detection}  |  "
                    f"Blank: {frames_no_detection}  |  "
                    f"FPS: {actual_fps:.1f}"
                )

            # ── Frame rate cap ─────────────────────────────────────────────
            elapsed_this_frame = time.time() - loop_tick
            sleep_time = frame_interval - elapsed_this_frame
            if sleep_time > 0:
                time.sleep(sleep_time)

        # ── Shutdown ──────────────────────────────────────────────────────
        self._shutdown()

        # Final stats
        total_runtime = time.time() - loop_start
        self.log.info("=" * 60)
        self.log.info("  SURVEILLANCE COMPLETE")
        self.log.info(f"  Runtime          : {total_runtime:.1f}s")
        self.log.info(f"  Frames written   : {total_frames_written}")
        self.log.info(f"  Frames w/ person : {frames_with_detection}")
        self.log.info(f"  Blank frames     : {frames_no_detection}")
        self.log.info(f"  Output MP4       : {self._output_path}")
        self.log.info("=" * 60)

    def _handle_signal(self, signum, frame):
        self.log.info(f"\n[Main] Signal {signum} received — shutting down gracefully ...")
        self._running = False

    def _shutdown(self):
        self.log.info("[Main] Releasing resources ...")
        for reader in self._feeds:
            try:
                reader.stop()
            except Exception:
                pass
        if self._writer:
            self._writer.release()
            self._writer = None
        self.log.info(f"[Main] Output saved: {self._output_path}")


# ── Entrypoint ────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description="Jetson Nano Surveillance System — Person Detection + MP4 Recording"
    )
    parser.add_argument(
        "--config", type=str,
        default="/app/config/config.json",
        help="Path to JSON config file"
    )
    parser.add_argument(
        "--cam1", type=str, default=None,
        help="Override cam1 source (file path or /dev/videoX)"
    )
    parser.add_argument(
        "--cam2", type=str, default=None,
        help="Override cam2 source (file path or /dev/videoX)"
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="Override output MP4 path"
    )
    parser.add_argument(
        "--no-cuda", action="store_true",
        help="Force CPU-only mode (disable CUDA)"
    )
    parser.add_argument(
        "--confidence", type=float, default=None,
        help="Override detection confidence threshold (0.0-1.0)"
    )
    return parser.parse_args()


def apply_cli_overrides(config: dict, args) -> dict:
    """Apply command-line argument overrides to the loaded config."""
    if args.cam1:
        for feed in config.get("feeds", []):
            if feed["id"] == "cam1":
                feed["source"] = args.cam1
                if args.cam1.startswith("/dev/video"):
                    feed["source_type"] = "usb_camera"

    if args.cam2:
        for feed in config.get("feeds", []):
            if feed["id"] == "cam2":
                feed["source"] = args.cam2
                if args.cam2.startswith("/dev/video"):
                    feed["source_type"] = "usb_camera"

    if args.output:
        config.setdefault("output", {})["path"] = args.output

    if args.no_cuda:
        config.setdefault("detector", {})["use_cuda"] = False

    if args.confidence is not None:
        config.setdefault("detector", {})["confidence_threshold"] = args.confidence

    return config


if __name__ == "__main__":
    args = parse_args()

    try:
        config = load_config(args.config)
    except Exception as e:
        print(f"[FATAL] Config load error: {e}", file=sys.stderr)
        sys.exit(1)

    config = apply_cli_overrides(config, args)

    sys_cfg = config.get("system", {})
    setup_logging(
        log_level=sys_cfg.get("log_level", "INFO"),
        log_file=sys_cfg.get("log_file", None)
    )

    system = SurveillanceSystem(config)
    try:
        system.run()
    except Exception as e:
        logging.getLogger("main").exception(f"Unhandled exception: {e}")
        sys.exit(1)
