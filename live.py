"""
live.py
Location: arsl_project/live.py

Usage (from the arsl_project folder, venv activated, AFTER python train.py):
    python live.py
    python live.py --camera 1        # another camera
    python live.py --no-speech       # disable text-to-speech
    python live.py --mirror          # start with X mirroring ON

Keys:  Q / Esc quit | SPACE finish word (+speak it) | BACKSPACE delete | C clear | S speak sentence | M mirror
Signs: Space / Delete / Finish (speak whole sentence) are handled from the camera too.
"""
import argparse
import sys
import time

import cv2
import joblib
import numpy as np

import config as C
from src import arsl_utils as U
from src.hand_tracker import HandTracker, draw_hand


def load_bundle():
    if not C.MODEL_PATH.exists():
        raise SystemExit(f"Model not found: {C.MODEL_PATH}\nRun  python train.py  first.")
    bundle = joblib.load(C.MODEL_PATH)
    if bundle["feature_version"] != U.FEATURE_VERSION:
        raise SystemExit("The model was trained with a different feature version - run python train.py again.")
    return bundle


def run_live(camera_index=C.CAMERA_INDEX, mirror=C.MIRROR_X, speak=C.SPEAK):
    bundle = load_bundle()
    model, classes, n_dims = bundle["model"], np.array(bundle["classes"]), bundle["n_dims"]
    print(f"Model: {bundle['model_name']} | test acc {bundle['test_accuracy']:.4f} | {len(classes)} classes")
    low = {c.lower() for c in classes}
    for nm in ("SPACE_LABELS", "DELETE_LABELS", "FINISH_LABELS"):
        if not (getattr(C, nm) & low):
            print(f"[note] config.{nm} matches no class name (fine if your dataset has no such control sign).")

    stabilizer = U.SignStabilizer(C.SMOOTH_WINDOW, C.MIN_VOTES, C.CONF_THRESHOLD, C.HOLD_SECONDS,
                                  ignore_labels=C.NOTHING_LABELS)
    builder = U.SentenceBuilder(C.SPACE_LABELS, C.DELETE_LABELS, C.FINISH_LABELS, C.DISPLAY_MAP)

    tracker = HandTracker(C.HAND_MODEL_PATH)
    print(f"Hand tracking backend: {tracker.backend}")
    backend = cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY
    cap = cv2.VideoCapture(camera_index, backend)
    if not cap.isOpened():
        tracker.close()
        raise SystemExit(f"Cannot open camera {camera_index}. Close other apps using it or try --camera 1.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, C.FRAME_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, C.FRAME_H)

    speaker = U.Speaker(C.TTS_LANG) if speak else None
    say = (lambda w: speaker.say(w)) if speaker else (lambda w: None)
    window = "ArSL Live Translator"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    fps, t_prev, n_frames = 0.0, time.perf_counter(), 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Camera read failed - stopping.")
                break
            n_frames += 1
            frame = cv2.flip(frame, 1)          # selfie view (also makes MediaPipe handedness = the real hand)
            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pts_all, handed = tracker.process(rgb)
            now = time.perf_counter()

            label, conf = None, 0.0
            stable, progress, committed = None, 0.0, None
            if pts_all is not None:
                draw_hand(frame, pts_all)
                pts = pts_all.copy()
                pts[:, 0] *= C.X_ASPECT_SCALE
                feats = U.landmarks_to_features(pts[:, :n_dims], mirror=mirror)
                if feats is not None:
                    proba = model.predict_proba(feats.reshape(1, -1))[0]
                    k = int(np.argmax(proba))
                    label, conf = str(classes[k]), float(proba[k])
                stable, progress, committed = stabilizer.update(label, conf, now)
            else:
                stabilizer.no_hand()

            if committed is not None:
                word = builder.apply_label(committed)
                if word:
                    say(word)

            # ------------------------------------------------------------ UI
            dt, t_prev = now - t_prev, now
            if dt > 0:
                fps = 0.9 * fps + 0.1 * (1.0 / dt)
            cv2.rectangle(frame, (0, h - 100), (w, h), (24, 24, 24), -1)
            cv2.rectangle(frame, (8, 74), (8 + int(progress * 200), 78), (80, 220, 100), -1)
            col = (80, 220, 100) if stable else (60, 200, 255)
            texts = [
                (f"FPS {fps:4.1f} | hand: {handed or '-'} | mirror: {'ON' if mirror else 'OFF'}", (8, 6), 18, (230, 230, 230)),
                (C.DISPLAY_MAP.get(label, label) if label else "no hand", (8, 30), 34, col),
                (builder.text or " ", (10, h - 92), 38, (255, 255, 255)),
                ("Q quit | SPACE word | BACKSPACE del | C clear | S speak | M mirror", (10, h - 26), 16, (170, 170, 170)),
            ]
            if label:                           # confidence drawn separately: mixing Arabic + digits flips the order
                texts.append((f"{conf:.0%}", (170, 38), 24, col))
            if handed == "Left" and not mirror:
                texts.append(("Dataset = RIGHT hand. Use your right hand (or press M).", (8, 84), 18, (60, 80, 255)))
            U.put_texts(frame, texts)
            cv2.imshow(window, frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
            elif key == 32:
                word = builder.add_space()
                if word:
                    say(word)
            elif key in (8, 127):
                builder.backspace()
            elif key == ord("c"):
                builder.clear()
            elif key == ord("s") and builder.text.strip():
                say(builder.text.strip())
            elif key == ord("m"):
                mirror = not mirror
                stabilizer.reset()
            if n_frames > 15 and cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break                                       # window closed with the X button
    finally:
        cap.release()
        tracker.close()
        cv2.destroyAllWindows()
        for _ in range(4):
            cv2.waitKey(1)
        if speaker:
            speaker.close()
    return builder.text


def main():
    ap = argparse.ArgumentParser(description="Live Arabic sign language translator")
    ap.add_argument("--camera", type=int, default=C.CAMERA_INDEX)
    ap.add_argument("--no-speech", action="store_true")
    ap.add_argument("--mirror", action="store_true")
    args = ap.parse_args()
    text = run_live(args.camera, args.mirror or C.MIRROR_X, C.SPEAK and not args.no_speech)
    print("Final text:", text)


if __name__ == "__main__":
    main()