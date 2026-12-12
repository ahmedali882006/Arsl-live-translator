"""
config.py  -  ALL settings of the project live here (edit this file, not the code).
Location: arsl_project/config.py
"""
from pathlib import Path

# ------------------------------------------------------------------ paths
PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
MODELS_DIR = PROJECT_DIR / "models"
REPORTS_DIR = PROJECT_DIR / "reports"
MODEL_PATH = MODELS_DIR / "arsl_model.joblib"
HAND_MODEL_PATH = MODELS_DIR / "hand_landmarker.task"   # downloaded automatically (new MediaPipe only)

# ------------------------------------------------------------------ data
# Leave as None for auto-detection. Set manually only if train.py complains.
DATA_FILE = None          # e.g. DATA_DIR / "ArSL_dataset.csv"
LABEL_COLUMN = None       # e.g. "label"
MANUAL_COLUMNS = None     # e.g. {"x": [21 names], "y": [21 names], "z": [21 names] (optional)}

# ------------------------------------------------------------------ training
SEED = 42
TEST_SIZE = 0.20
CV_FOLDS = 5
AUG_COPIES = 2            # augmented copies per training sample
AUG_MAX_ROT_DEG = 15.0
AUG_ANISO = 0.10
AUG_NOISE_STD = 0.01

# ------------------------------------------------------------------ live camera
CAMERA_INDEX = 0
FRAME_W, FRAME_H = 640, 480   # 4:3 on purpose
CONF_THRESHOLD = 0.80         # min probability for a frame to count as a vote
SMOOTH_WINDOW = 9             # frames in the voting window
MIN_VOTES = 6                 # votes needed inside the window (must be > window/2)
HOLD_SECONDS = 0.9            # how long a sign must be held to be typed
SPEAK = True                  # text-to-speech (gTTS needs internet)
TTS_LANG = "ar"
MIRROR_X = False              # press M live to toggle
X_ASPECT_SCALE = 1.0          # advanced: try 0.75 or 1.33 if predictions are systematically off

# Control signs of YOUR dataset (compared in lower-case against the class names).
SPACE_LABELS = {"space"}          # finish the current word (and speak it)
DELETE_LABELS = {"delete"}        # delete the last character
FINISH_LABELS = {"finish"}        # speak the whole sentence
NOTHING_LABELS = set()            # this dataset has NO "no sign" class

# Dataset class name -> Arabic letter shown on screen, typed in the sentence and spoken.
DISPLAY_MAP = {
    "Alef": "ا", "Ba2": "ب", "Ta2": "ت", "Tha2": "ث", "Jim": "ج", "7a2": "ح", "Kha2": "خ",
    "Dal": "د", "Thal": "ذ", "Ra2": "ر", "Zayn": "ز", "Sin": "س", "Chin": "ش", "SSad": "ص",
    "DDad": "ض", "TTa2": "ط", "TTha2": "ظ", "3ayn": "ع", "Ghayn": "غ", "Fa2": "ف", "9af": "ق",
    "Kaf": "ك", "Lam": "ل", "Mim": "م", "Noon": "ن", "Ha2": "ه", "Waw": "و", "Ya2": "ي",
}

