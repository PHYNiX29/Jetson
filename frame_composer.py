#!/usr/bin/env python3
"""
frame_composer.py — Surveillance Dashboard Frame Composer
=========================================================
Assembles the final output frame from active (person-detected) feeds.

Layout logic:
    0 feeds active  →  blank black frame with "NO PERSON DETECTED" text
    1 feed active   →  full-frame, that single camera fills the output
    2 feeds active  →  side-by-side split screen
    3 feeds active  →  2-column grid (1 on top, 2 on bottom)
    4+ feeds active →  2×2 grid (or NxN auto-scaled)

All feeds are rescaled to fit their tile without stretching (letterboxed).
OSD (On-Screen Display) overlays: timestamp, camera label, person count.

Author: Surveillance System v1.0
Target: Jetson Nano / JetPack 4.6.x
"""

import logging
import math
import time
from datetime import datetime
from typing import List, Dict, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)


# ── Font / OSD settings ───────────────────────────────────────────────────────
FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE_LABEL = 0.55
FONT_SCALE_STATUS = 0.75
FONT_SCALE_NO_DETECTION = 1.1
FONT_THICKNESS = 1
FONT_THICKNESS_BOLD = 2

# Annotation colors (BGR)
COLOR_LABEL_BG = (0, 0, 0)
COLOR_LABEL_FG = (220, 220, 220)
COLOR_BOX = (0, 255, 0)
COLOR_NO_DETECT = (80, 80, 80)
COLOR_RED_ALERT = (0, 0, 200)
COLOR_TIMESTAMP = (180, 180, 180)


class FrameComposer:
    """Composes surveillance grid frames from per-feed data."""

    def __init__(self, config: dict):
        out_cfg = config.get("output", {})
        self.out_w = out_cfg.get("width", 1280)
        self.out_h = out_cfg.get("height", 720)
        self.show_boxes = out_cfg.get("show_detection_boxes", True)
        self.show_scores = out_cfg.get("show_confidence_scores", True)
        self.show_labels = out_cfg.get("show_feed_labels", True)
        self.show_timestamp = out_cfg.get("show_timestamp", True)
        self.blank_frame_on_no_detection = out_cfg.get("blank_frame_on_no_detection", True)
        self.blank_color = tuple(out_cfg.get("blank_frame_color_bgr", [20, 20, 20]))
        self.font_color = tuple(out_cfg.get("font_color_bgr", [200, 200, 200]))

    # ── Public API ────────────────────────────────────────────────────────────

    def compose(self, active_feeds: List[Dict]) -> np.ndarray:
        """
        Compose the final output frame.

        Parameters
        ----------
        active_feeds  list of dicts for feeds where persons were detected:
            {
                "id":          str,
                "label":       str,
                "frame":       np.ndarray (BGR),
                "detections":  list of detection dicts from PersonDetector.detect(),
                "color_bgr":   tuple,
            }

        Returns
        -------
        np.ndarray  BGR frame of shape (out_h, out_w, 3)
        """
        if not active_feeds:
            return self._make_no_detection_frame()

        n = len(active_feeds)
        cols, rows = self._compute_grid(n)
        tile_w = self.out_w // cols
        tile_h = self.out_h // rows

        canvas = np.zeros((self.out_h, self.out_w, 3), dtype=np.uint8)

        for idx, feed_data in enumerate(active_feeds):
            col = idx % cols
            row = idx // cols
            x_off = col * tile_w
            y_off = row * tile_h

            tile = self._prepare_tile(feed_data, tile_w, tile_h)
            canvas[y_off:y_off + tile_h, x_off:x_off + tile_w] = tile

        # Global timestamp overlay (bottom-right of canvas)
        if self.show_timestamp:
            self._draw_timestamp(canvas)

        # System status bar (top strip)
        self._draw_status_bar(canvas, len(active_feeds))

        return canvas

    # ── Private helpers ───────────────────────────────────────────────────────

    def _compute_grid(self, n: int) -> Tuple[int, int]:
        """Return (cols, rows) for N feeds."""
        if n == 1:
            return 1, 1
        if n == 2:
            return 2, 1
        if n <= 4:
            return 2, 2
        cols = math.ceil(math.sqrt(n))
        rows = math.ceil(n / cols)
        return cols, rows

    def _prepare_tile(self, feed_data: dict, tile_w: int, tile_h: int) -> np.ndarray:
        """Resize + annotate a single feed tile."""
        frame = feed_data["frame"].copy()
        detections = feed_data.get("detections", [])
        color = feed_data.get("color_bgr", (0, 255, 0))

        # Draw bounding boxes on original frame
        if self.show_boxes:
            for det in detections:
                x1, y1, x2, y2 = det["box"]
                cv2.rectangle(frame, (x1, y1), (x2, y2), COLOR_BOX, 2)
                if self.show_scores:
                    label_text = f"Person {det['confidence']:.2f}"
                    self._draw_text_with_bg(
                        frame, label_text, (x1, max(y1 - 6, 15)),
                        FONT_SCALE_LABEL, COLOR_BOX, COLOR_LABEL_BG
                    )

        # Letterbox-resize to tile dimensions
        tile = self._letterbox(frame, tile_w, tile_h)

        # Camera label bar (bottom of tile)
        if self.show_labels:
            label = feed_data.get("label", feed_data.get("id", "?"))
            n_persons = len(detections)
            bar_text = f"  {label}  [PERSON: {n_persons}]  "
            self._draw_bottom_bar(tile, bar_text, color)

        # Coloured border to identify the feed
        cv2.rectangle(tile, (0, 0), (tile_w - 1, tile_h - 1), color, 2)

        return tile

    def _letterbox(self, frame: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
        """Resize maintaining aspect ratio; pad with black."""
        h, w = frame.shape[:2]
        scale = min(target_w / w, target_h / h)
        new_w = int(w * scale)
        new_h = int(h * scale)
        resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        canvas = np.zeros((target_h, target_w, 3), dtype=np.uint8)
        x_off = (target_w - new_w) // 2
        y_off = (target_h - new_h) // 2
        canvas[y_off:y_off + new_h, x_off:x_off + new_w] = resized
        return canvas

    def _draw_bottom_bar(self, tile: np.ndarray, text: str, color: tuple):
        """Semi-transparent bottom bar with camera label."""
        h, w = tile.shape[:2]
        bar_h = 26
        overlay = tile.copy()
        cv2.rectangle(overlay, (0, h - bar_h), (w, h), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.65, tile, 0.35, 0, tile)
        tv_size, _ = cv2.getTextSize(text, FONT, FONT_SCALE_LABEL, FONT_THICKNESS)
        ty = h - (bar_h - tv_size[1]) // 2
        cv2.putText(tile, text, (4, ty), FONT, FONT_SCALE_LABEL, color, FONT_THICKNESS, cv2.LINE_AA)

    def _draw_text_with_bg(self, img, text, pos, scale, fg_color, bg_color):
        """Draw text with an opaque background rectangle."""
        (tw, th), baseline = cv2.getTextSize(text, FONT, scale, FONT_THICKNESS)
        x, y = pos
        cv2.rectangle(img, (x, y - th - baseline), (x + tw, y + baseline), bg_color, -1)
        cv2.putText(img, text, (x, y), FONT, scale, fg_color, FONT_THICKNESS, cv2.LINE_AA)

    def _draw_timestamp(self, canvas: np.ndarray):
        """Timestamp in bottom-right corner of combined canvas."""
        ts = datetime.now().strftime("%Y-%m-%d  %H:%M:%S")
        (tw, th), _ = cv2.getTextSize(ts, FONT, FONT_SCALE_LABEL, FONT_THICKNESS)
        x = self.out_w - tw - 10
        y = self.out_h - 10
        cv2.putText(canvas, ts, (x, y), FONT, FONT_SCALE_LABEL,
                    COLOR_TIMESTAMP, FONT_THICKNESS, cv2.LINE_AA)

    def _draw_status_bar(self, canvas: np.ndarray, active_count: int):
        """Thin status bar at the top of the canvas."""
        bar_h = 22
        overlay = canvas.copy()
        cv2.rectangle(overlay, (0, 0), (self.out_w, bar_h), (10, 10, 10), -1)
        cv2.addWeighted(overlay, 0.75, canvas, 0.25, 0, canvas)
        label = f"  SURVEILLANCE  |  ACTIVE FEEDS: {active_count}"
        cv2.putText(canvas, label, (4, 16), FONT, FONT_SCALE_LABEL,
                    (0, 200, 0), FONT_THICKNESS, cv2.LINE_AA)

    def _make_no_detection_frame(self) -> np.ndarray:
        """Full-frame black canvas with 'NO PERSON DETECTED' text."""
        frame = np.zeros((self.out_h, self.out_w, 3), dtype=np.uint8)
        frame[:] = self.blank_color

        lines = [
            ("NO PERSON DETECTED", FONT_SCALE_NO_DETECTION, self.font_color),
            ("All feeds inactive — awaiting detection ...", FONT_SCALE_LABEL, COLOR_NO_DETECT),
        ]
        y_start = self.out_h // 2 - 30
        for i, (text, scale, color) in enumerate(lines):
            (tw, th), _ = cv2.getTextSize(text, FONT, scale, FONT_THICKNESS_BOLD)
            x = (self.out_w - tw) // 2
            y = y_start + i * (th + 20)
            cv2.putText(frame, text, (x, y), FONT, scale, color,
                        FONT_THICKNESS_BOLD, cv2.LINE_AA)

        # Timestamp even on blank frame
        if self.show_timestamp:
            self._draw_timestamp(frame)

        return frame
