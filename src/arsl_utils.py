"""
arsl_utils.py
=============
Shared code for TRAINING and LIVE INFERENCE.

Everything that turns raw hand landmarks into model features lives here, so the
training notebook and the live camera loop use the *exact same math*
(this prevents "train/serve skew", the #1 silent bug in CV projects).
"""
from __future__ import annotations

import os
import queue
import re
import tempfile
import threading
import time
from collections import Counter, deque

import numpy as np

N_LANDMARKS = 21
WRIST = 0
EPS = 1e-6
FEATURE_VERSION = 1  # bump if the feature extraction ever changes

# ----------------------------------------------------------------------------
# 1) Landmark column detection (CSV -> 21 x {x, y, (z)})
# ----------------------------------------------------------------------------
_PREFIX = r"(?:lm|landmark|landmarks|point|pt|p|kp|hand|right_hand|rh)?"
_PAT_AXIS_FIRST = re.compile(rf"^{_PREFIX}[_\s\-]*([xyz])[_\s\-]*(\d{{1,2}})$", re.I)
_PAT_INDEX_FIRST = re.compile(rf"^{_PREFIX}[_\s\-]*(\d{{1,2}})[_\s\-]*([xyz])$", re.I)


def detect_landmark_columns(columns):
    """Find the raw landmark columns by name.

    Returns (axes, cols): axes like ["x","y","z"], cols = {axis: [21 column names
    ordered by landmark index 0..20]}. Raises a clear error if anything is
    ambiguous or incomplete, so we never train on a wrong mapping silently.
    """
    found = {"x": {}, "y": {}, "z": {}}
    for col in columns:
        name = str(col).strip()
        m = _PAT_AXIS_FIRST.match(name)
        if m:
            axis, idx = m.group(1).lower(), int(m.group(2))
        else:
            m = _PAT_INDEX_FIRST.match(name)
            if not m:
                continue
            idx, axis = int(m.group(1)), m.group(2).lower()
        if idx in found[axis]:
            raise ValueError(
                f"Ambiguous columns for axis '{axis}', index {idx}: "
                f"'{found[axis][idx]}' and '{col}'. Set MANUAL_COLUMNS in the config cell."
            )
        found[axis][idx] = col

    idxs = sorted(found["x"])
    if idxs not in (list(range(0, 21)), list(range(1, 22))):
        raise ValueError(
            f"Could not find a complete set of 21 x-columns (found indices: {idxs}). "
            "Print df.columns and set MANUAL_COLUMNS in the config cell."
        )
    if sorted(found["y"]) != idxs:
        raise ValueError("x and y landmark columns do not match. Set MANUAL_COLUMNS.")

    axes = ["x", "y"]
    cols = {"x": [found["x"][i] for i in idxs], "y": [found["y"][i] for i in idxs]}
    if sorted(found["z"]) == idxs:
        axes.append("z")
        cols["z"] = [found["z"][i] for i in idxs]
    return axes, cols


# ----------------------------------------------------------------------------
# 2) Normalisation + features
# ----------------------------------------------------------------------------
def normalize_landmarks(points):
    """(21, 2|3) raw landmarks -> (21, d) float32, or None if degenerate.

    * translation invariance : wrist becomes the origin
    * scale invariance       : divide by the max wrist->point distance (xy plane)
    """
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[0] != N_LANDMARKS or pts.shape[1] not in (2, 3):
        raise ValueError(f"Expected (21, 2|3) landmarks, got {pts.shape}")
    if not np.all(np.isfinite(pts)):
        return None
    pts = pts - pts[WRIST]
    scale = np.linalg.norm(pts[:, :2], axis=1).max()
    if scale < EPS:
        return None
    return (pts / scale).astype(np.float32)


def mirror_x(norm_pts):
    """Mirror a normalised hand (wrist is the origin, so just negate x)."""
    out = norm_pts.copy()
    out[:, 0] *= -1.0
    return out


def to_feature_vector(norm_pts):
    """Drop the wrist (always 0,0,0 after normalisation) and flatten."""
    return norm_pts[1:].reshape(-1).astype(np.float32)


def landmarks_to_features(points, mirror=False):
    """The single entry point used by LIVE inference (and by the sanity test)."""
    norm = normalize_landmarks(points)
    if norm is None:
        return None
    if mirror:
        norm = mirror_x(norm)
    return to_feature_vector(norm)


def normalize_batch(raw):
    """raw: (N, 21, d) -> (normalised (M, 21, d), valid_mask (N,))."""
    raw = np.asarray(raw)
    kept = []
    valid = np.zeros(len(raw), dtype=bool)
    for i, pts in enumerate(raw):
        n = normalize_landmarks(pts)
        if n is not None:
            kept.append(n)
            valid[i] = True
    if kept:
        return np.stack(kept), valid
    return np.empty((0, N_LANDMARKS, raw.shape[2]), dtype=np.float32), valid


def batch_to_features(norm_batch):
    """(N, 21, d) normalised -> (N, 20*d). Same ordering as to_feature_vector."""
    return norm_batch[:, 1:, :].reshape(len(norm_batch), -1).astype(np.float32)


def augment_normalized(batch, rng, n_copies=2, max_rot_deg=15.0, aniso=0.10, noise_std=0.01):
    """Geometric augmentation on NORMALISED landmarks (apply to TRAIN split only).

    Returns n_copies * N samples, copy-major order (use np.tile(labels, n_copies)).
    """
    out = []
    for _ in range(n_copies):
        b = batch.astype(np.float32).copy()
        n = b.shape[0]
        th = np.deg2rad(rng.uniform(-max_rot_deg, max_rot_deg, size=n)).astype(np.float32)
        c, s = np.cos(th)[:, None], np.sin(th)[:, None]
        sx = rng.uniform(1 - aniso, 1 + aniso, size=(n, 1)).astype(np.float32)
        sy = rng.uniform(1 - aniso, 1 + aniso, size=(n, 1)).astype(np.float32)
        x, y = b[:, :, 0].copy(), b[:, :, 1].copy()
        b[:, :, 0] = (x * c - y * s) * sx
        b[:, :, 1] = (x * s + y * c) * sy
        jitter = rng.normal(0.0, noise_std, size=b.shape).astype(np.float32)
        jitter[:, WRIST, :] = 0.0
        b += jitter
        scale = np.linalg.norm(b[:, :, :2], axis=2).max(axis=1)[:, None, None]
        b /= np.maximum(scale, EPS)
        out.append(b)
    return np.concatenate(out, axis=0)


# ----------------------------------------------------------------------------
# 3) Live logic: stabiliser + sentence builder (pure python -> unit-testable)
# ----------------------------------------------------------------------------
class SignStabilizer:
    """Turns noisy per-frame predictions into confirmed letters.

    A letter is *committed* once, after it has been the majority prediction
    (>= min_votes of the last `window` frames, each above conf_threshold)
    continuously for `hold_seconds`. To repeat the same letter, drop the hand /
    change sign and show it again.
    """

    def __init__(self, window=9, min_votes=6, conf_threshold=0.75,
                 hold_seconds=0.9, ignore_labels=()):
        if not (window // 2 < min_votes <= window):
            raise ValueError("min_votes must be > window/2 and <= window")
        self.window = window
        self.min_votes = min_votes
        self.conf_threshold = conf_threshold
        self.hold_seconds = hold_seconds
        self.ignore = {str(s).lower() for s in ignore_labels}
        self._votes = deque(maxlen=window)
        self._reset_hold()

    def _reset_hold(self):
        self._hold_label = None
        self._hold_start = 0.0
        self._committed = False

    def no_hand(self):
        self._votes.clear()
        self._reset_hold()

    def reset(self):
        self.no_hand()

    def update(self, label, conf, now):
        """Returns (stable_label | None, progress 0..1, committed_label | None)."""
        ok = label is not None and conf >= self.conf_threshold
        self._votes.append(label if ok else None)
        top, cnt = Counter(self._votes).most_common(1)[0]
        stable = top if (top is not None and cnt >= self.min_votes) else None

        if stable is None or stable != self._hold_label:
            self._hold_label = stable
            self._hold_start = now
            self._committed = False

        progress, committed = 0.0, None
        if stable is not None and stable.lower() not in self.ignore:
            progress = min((now - self._hold_start) / self.hold_seconds, 1.0)
            if progress >= 1.0 and not self._committed:
                self._committed = True
                committed = stable
        return stable, progress, committed


class SentenceBuilder:
    """Builds the sentence from committed labels.

    space_labels  : sign that closes a word (the word is returned so it can be spoken)
    delete_labels : sign that deletes the last character
    finish_labels : sign that asks to speak the WHOLE sentence
    display_map   : dataset label -> character shown/typed (e.g. "Alef" -> "ا")
    """

    def __init__(self, space_labels=(), delete_labels=(), finish_labels=(), display_map=None):
        self.space = {str(s).lower() for s in space_labels}
        self.delete = {str(s).lower() for s in delete_labels}
        self.finish = {str(s).lower() for s in finish_labels}
        self.display_map = dict(display_map or {})
        self.text = ""

    def add_space(self):
        """Close the current word. Returns the word to speak (or None)."""
        word = self.text.rsplit(" ", 1)[-1]
        if not word:
            return None
        self.text += " "
        return word

    def backspace(self):
        self.text = self.text[:-1]

    def clear(self):
        self.text = ""

    def apply_label(self, label):
        """Apply a committed label. Returns text to speak, or None."""
        low = label.lower()
        if low in self.space:
            return self.add_space()
        if low in self.delete:
            self.backspace()
            return None
        if low in self.finish:
            return self.text.strip() or None
        self.text += self.display_map.get(label, label)
        return None


# ----------------------------------------------------------------------------
# 4) Arabic text on OpenCV frames (cv2.putText cannot draw Arabic!)
# ----------------------------------------------------------------------------
_ARABIC_RE = re.compile(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF\uFB50-\uFDFF\uFE70-\uFEFF]")


def has_arabic(text):
    return bool(_ARABIC_RE.search(text or ""))


def shape_arabic(text):
    """Reshape + bidi so Arabic renders correctly in PIL / matplotlib."""
    if not text or not has_arabic(text):
        return text
    try:
        import arabic_reshaper
        from bidi.algorithm import get_display

        return get_display(arabic_reshaper.reshape(text))
    except Exception:
        return text


_FONT_CANDIDATES = [
    r"C:\Windows\Fonts\segoeui.ttf",
    r"C:\Windows\Fonts\tahoma.ttf",
    r"C:\Windows\Fonts\arial.ttf",
    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
    "/Library/Fonts/Arial Unicode.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/dejavu/DejaVuSans.ttf",
]
_font_cache = {}


def get_font(size):
    from PIL import ImageFont

    if size in _font_cache:
        return _font_cache[size]
    font = None
    for path in _FONT_CANDIDATES:
        if os.path.exists(path):
            try:
                font = ImageFont.truetype(path, size)
                break
            except Exception:
                continue
    if font is None:
        print("[warn] no Unicode TTF font found - Arabic text may not render.")
        font = ImageFont.load_default()
    _font_cache[size] = font
    return font


def put_texts(frame_bgr, items):
    """Draw several texts in ONE PIL round-trip per frame (fast enough for live).

    items: list of (text, (x, y), font_size, (b, g, r)). Modifies frame in place.
    """
    import cv2
    from PIL import Image, ImageDraw

    img = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img)
    for text, (x, y), size, (b, g, r) in items:
        draw.text((x, y), shape_arabic(text), font=get_font(size), fill=(r, g, b))
    frame_bgr[:] = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)
    return frame_bgr


# ----------------------------------------------------------------------------
# 5) Text-to-speech in a background thread (never blocks the camera loop)
# ----------------------------------------------------------------------------
class Speaker:
    """gTTS (needs internet) + pygame playback, queued in a worker thread."""

    def __init__(self, lang="ar"):
        self.lang = lang
        self._q = queue.Queue()
        self._cache = {}
        self.ok = False
        try:
            import pygame

            pygame.mixer.init()
            self._pg = pygame
            self.ok = True
        except Exception as e:  # no audio device, pygame missing, ...
            print(f"[warn] audio disabled: {e}")
        if self.ok:
            self._thread = threading.Thread(target=self._worker, daemon=True)
            self._thread.start()

    def say(self, text):
        if self.ok and text and text.strip():
            self._q.put(text.strip())

    def _worker(self):
        while True:
            text = self._q.get()
            if text is None:
                break
            try:
                path = self._cache.get(text)
                if path is None:
                    from gtts import gTTS

                    tmp = tempfile.NamedTemporaryFile(suffix=".mp3", delete=False)
                    tmp.close()
                    gTTS(text=text, lang=self.lang).save(tmp.name)
                    path = self._cache[text] = tmp.name
                self._pg.mixer.music.load(path)
                self._pg.mixer.music.play()
                while self._pg.mixer.music.get_busy():
                    time.sleep(0.05)
            except Exception as e:
                print(f"[warn] TTS failed for '{text}': {e} (internet needed for gTTS)")

    def close(self):
        if not self.ok:
            return
        self._q.put(None)
        self._thread.join(timeout=3)
        try:
            self._pg.mixer.music.unload()
            self._pg.mixer.quit()
        except Exception:
            pass
        for p in self._cache.values():
            try:
                os.remove(p)
            except OSError:
                pass
