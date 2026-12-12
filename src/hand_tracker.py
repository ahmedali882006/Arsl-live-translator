"""
hand_tracker.py
Location: arsl_project/src/hand_tracker.py

One small wrapper around MediaPipe hand tracking that works with BOTH:
  * old MediaPipe  (mp.solutions.hands - removed in recent releases)
  * new MediaPipe  (Tasks API: HandLandmarker, needs a small 'hand_landmarker.task' model file,
                    downloaded automatically the first time)

process(rgb) returns (points, handedness):
    points     : float64 array (21, 3) with x, y normalised to [0, 1] (image coordinates), z relative depth
                 -> the same coordinate system as the dataset's x0..y20 columns
    handedness : "Left" / "Right" / None   (input must be MIRRORED/selfie view, which live.py does)
or (None, None) when no hand is visible.
"""
from __future__ import annotations

import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np

HAND_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
                  "hand_landmarker/float16/1/hand_landmarker.task")

HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11),
              (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]


def ensure_model_file(path: Path, url: str = HAND_MODEL_URL) -> Path:
    path = Path(path)
    if path.exists() and path.stat().st_size > 100_000:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading the MediaPipe hand model (~8 MB) to {path} ...")
    try:
        urllib.request.urlretrieve(url, str(path))
    except Exception as e:
        if path.exists():
            path.unlink()
        raise SystemExit(
            f"Could not download the hand model automatically ({e}).\n"
            f"Download it manually in your browser from:\n  {url}\n"
            f"and save it exactly as:\n  {path}"
        )
    return path


def draw_hand(frame_bgr, points):
    """Draw the skeleton with plain OpenCV (works with every MediaPipe version)."""
    h, w = frame_bgr.shape[:2]
    px = [(int(p[0] * w), int(p[1] * h)) for p in points]
    for a, b in HAND_EDGES:
        cv2.line(frame_bgr, px[a], px[b], (200, 200, 200), 2, cv2.LINE_AA)
    for i, q in enumerate(px):
        cv2.circle(frame_bgr, q, 4, (0, 80, 255) if i in (4, 8, 12, 16, 20) else (80, 220, 100), -1, cv2.LINE_AA)


class HandTracker:
    def __init__(self, model_path, min_detection=0.6, min_tracking=0.5):
        import mediapipe as mp

        self._mp = mp
        self._last_ts = 0
        self._hands = None
        self._landmarker = None
        if hasattr(mp, "solutions") and hasattr(mp.solutions, "hands"):          # legacy API
            self.backend = "legacy"
            self._hands = mp.solutions.hands.Hands(
                static_image_mode=False, max_num_hands=1, model_complexity=1,
                min_detection_confidence=min_detection, min_tracking_confidence=min_tracking)
        else:                                                                    # Tasks API
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision

            self.backend = "tasks"
            model_file = ensure_model_file(model_path)
            options = vision.HandLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(model_file)),
                running_mode=vision.RunningMode.VIDEO, num_hands=1,
                min_hand_detection_confidence=min_detection,
                min_hand_presence_confidence=0.5, min_tracking_confidence=min_tracking)
            self._landmarker = vision.HandLandmarker.create_from_options(options)

    def process(self, rgb):
        """rgb: uint8 (H, W, 3) RGB frame, already mirrored. Returns (points | None, handedness | None)."""
        if self._hands is not None:
            res = self._hands.process(rgb)
            if not res.multi_hand_landmarks:
                return None, None
            pts = np.array([[p.x, p.y, p.z] for p in res.multi_hand_landmarks[0].landmark], dtype=np.float64)
            hand = None
            if res.multi_handedness:
                hand = res.multi_handedness[0].classification[0].label
            return pts, hand

        rgb = np.ascontiguousarray(rgb)
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        ts = max(int(time.monotonic() * 1000), self._last_ts + 1)        # must strictly increase
        self._last_ts = ts
        res = self._landmarker.detect_for_video(image, ts)
        if not res.hand_landmarks:
            return None, None
        pts = np.array([[p.x, p.y, p.z] for p in res.hand_landmarks[0]], dtype=np.float64)
        hand = None
        if res.handedness and res.handedness[0]:
            hand = res.handedness[0][0].category_name
        return pts, hand

    def close(self):
        if self._hands is not None:
            self._hands.close()
        if self._landmarker is not None:
            self._landmarker.close()