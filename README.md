# ArSL Live Translator 🤟

Real-time **Arabic Sign Language (alphabet) → text → speech** from a webcam.

Computer Vision course project. The app tracks your hand with **MediaPipe**, converts the 21 hand landmarks
into a position- and scale-invariant feature vector, classifies the letter with a classical ML model
(**SVM**, selected by cross-validation against Random Forest and MLP), stabilises the predictions over time
and builds a sentence that can be spoken aloud in Arabic.

> **Quick summary (عربي):** مشروع بيترجم حروف لغة الإشارة العربية لحظيًا من الكاميرا إلى نص وصوت.
> شغّله بالأوامر الموجودة في [Quick start](#quick-start) (الموديل المدرّب موجود في الـ repo، مش محتاج تدريب).

---

## Features

- 28 Arabic letters + 3 control signs: **Space** (finish word and speak it), **Delete** (remove last letter), **Finish** (speak the whole sentence).
- Live webcam translation with an on-screen skeleton, prediction, confidence and a progress bar.
- **Stable typing:** a letter is typed only after it stays the majority prediction (above a confidence threshold) for about one second.
- Arabic text on screen (correct shaping and right-to-left) and Arabic speech with gTTS.
- Works with both old and new MediaPipe versions (the hand model is downloaded automatically when needed).

## How it works

```
webcam ─► MediaPipe hand landmarks (21 points, x/y)
       ─► normalise (wrist = origin, divide by hand size)
       ─► classifier (SVM) ─► probability per letter
       ─► temporal voting + hold-to-confirm ─► sentence ─► Arabic text-to-speech
```

Design decisions that matter:

- **No train/serve skew:** training and the live app use the exact same feature code
  (`src/arsl_utils.py`), and `train.py` verifies at the end that the live feature path reproduces the training predictions.
- **Raw landmarks only:** the dataset also contains engineered columns (angles, distances); they are ignored on purpose,
  because the live camera only provides raw landmarks.
- **Leak-free evaluation:** stratified train/test split *before* augmentation; model selection by 5-fold CV on the training
  split only; augmentation (small rotation, anisotropic scaling, landmark jitter) is applied to training data only.
- **Data checks:** missing values, duplicates, conflicting labels and degenerate hands are removed and reported.

## Project structure

```
Arsl-live-translator/
├── config.py            # all settings: camera, thresholds, label → Arabic letter map
├── train.py             # data checks, model selection, training, evaluation, saving
├── live.py              # live webcam translator
├── requirements.txt
├── models/
│   ├── arsl_model.joblib        # trained classifier
│   └── hand_landmarker.task     # MediaPipe hand model
└── src/
    ├── arsl_utils.py    # shared normalisation, augmentation, stabiliser, Arabic text, TTS
    ├── data_loader.py   # CSV loading, column detection, cleaning
    └── hand_tracker.py  # MediaPipe wrapper (old + new API)
```

## Quick start

Requires **Python 3.10 – 3.12**, a webcam, and internet access (speech uses gTTS; the first run may download a small hand model).

```bash
git clone https://github.com/ahmedali882006/Arsl-live-translator.git
cd Arsl-live-translator

python -m venv venv
venv\Scripts\activate            # Windows   (Linux/Mac: source venv/bin/activate)
pip install -r requirements.txt

python live.py
```

Options:

```bash
python live.py --camera 1     # use another camera
python live.py --no-speech    # disable sound
python live.py --mirror       # start with X mirroring ON
```

### How to use it

1. Use your **right hand** (the dataset contains right-hand samples), keep it in the middle of the frame, with good lighting.
2. Hold a sign steady for about **one second**. The green bar under the prediction fills, then the letter is added.
3. To type the same letter twice, remove your hand (or change the sign) and show it again.

| Key / sign | Action |
|---|---|
| hold a sign ~1 s | type the letter |
| `Space` key or **Space** sign | finish the word and speak it |
| `Backspace` or **Delete** sign | delete the last character |
| `S` key or **Finish** sign | speak the whole sentence |
| `C` | clear the sentence |
| `M` | mirror X (toggle) – try it if predictions are consistently wrong |
| `Q` / `Esc` | quit |

## Re-training (optional)

The repository already contains a trained model. To re-train you need the dataset:

1. Download the **Arabic Sign Language (ArSL) landmarks dataset** from Zenodo: <https://zenodo.org/records/18363162>
   (please check the dataset page for its license and citation terms).
2. Create a folder named `data` in the project root and put the CSV file inside it (only one CSV, without `encoded` in its name).
3. Run:

```bash
python train.py --check-only   # load/clean data and save plots to reports/ (sample_hands.png must look like hands)
python train.py                # compare SVM / Random Forest / MLP with 5-fold CV, train, evaluate, save
python train.py --model svm    # faster: train a single model
```

The dataset CSV uses `;` as separator, a `Sign` column (label) and `x0..x20`, `y0..y20` raw landmark columns.
Training writes the confusion matrix and the per-class report to `reports/`.

## Configuration

Everything is in `config.py`. The most useful settings:

| Setting | Meaning | Tip |
|---|---|---|
| `HOLD_SECONDS` | how long a sign must be held | raise to 1.2 if letters are typed by mistake |
| `CONF_THRESHOLD` | minimum probability for a frame to count | raise to 0.88 for fewer false letters |
| `CAMERA_INDEX` | which camera to open | try 1 for an external camera |
| `DISPLAY_MAP` | dataset class name → Arabic letter | edit if a letter name is mapped wrongly |
| `SPEAK`, `TTS_LANG` | text-to-speech on/off and language | `SPEAK = False` for silent mode |

## Results

| Item | Value |
|---|---|
| Classes | 31 (28 letters + Space, Delete, Finish) |
| Selected model | SVM (RBF kernel) |
| Test accuracy (held-out split of the dataset) | 99.93 % |

Accuracy on the dataset's held-out split is optimistic: the samples come from a limited number of signers and are very
similar to each other. Real-world accuracy on a webcam is lower and depends on lighting, camera angle and the signer.

## Limitations

- Alphabet (static signs) only – not full sign-language sentences or motion-based signs.
- The dataset has **no "no sign" class**, so the model always predicts some letter while a hand is visible;
  the confidence threshold and the hold time are what prevent false letters.
- Right hand only.
- Speech needs an internet connection (gTTS).

## Troubleshooting

| Problem | Fix |
|---|---|
| Camera does not open | close apps that use it (Zoom, browser tabs) or try `python live.py --camera 1` |
| Predictions are wrong on the live camera but good in training | use the right hand, improve lighting, press `M`, keep the hand centred |
| Hand model download fails | download <https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task> and save it as `models/hand_landmarker.task` |
| No sound | needs internet and an audio device; or run with `--no-speech` |
| Arabic letters look broken on screen | the app needs a Unicode font (Segoe UI / Tahoma / Arial exist on Windows) |

## Credits

- Hand tracking: [MediaPipe](https://developers.google.com/mediapipe)
- Dataset: see the Zenodo record linked above.
- Speech: [gTTS](https://github.com/pndurette/gTTS) · Playback: pygame

---

### بالعربي

**ArSL Live Translator** مشروع لترجمة حروف لغة الإشارة العربية لحظيًا من الكاميرا إلى نص وصوت.

**التشغيل:**
```
git clone https://github.com/ahmedali882006/Arsl-live-translator.git
cd Arsl-live-translator
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python live.py
```

**الاستخدام:** استخدم إيدك اليمين، وثبّت كل إشارة حوالي ثانية لحد ما الشريط الأخضر يكمل والحرف يتكتب.
إشارة **Space** تنهي الكلمة وتنطقها، و**Delete** تمسح حرف، و**Finish** تنطق الجملة كلها.

**ملحوظة:** النطق بيحتاج إنترنت، والداتا الأصلية مش داخل الـ repo (رابطها فوق) لأن الموديل المدرّب موجود جاهز.
