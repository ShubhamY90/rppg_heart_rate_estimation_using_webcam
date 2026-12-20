"""
rppg_paths.py
=============
Single source of truth for every file path used by the project.

All paths are absolute and derived from this file's location, so every
script works no matter which folder you run it from.

Repository layout (after the restructuring):

    <PROJECT_ROOT>/
        src/rppg/            <- this file lives here
        models/bilstm/       rppg_lstm_model.keras      (used by the live pipeline)
        models/lstm/         lstm_rppg_model.h5         (Trial-1 LSTM, experiments only)
        models/rhythmformer/ UBFC-rPPG_RhythmFormer.pth
        models/mediapipe/    face_landmarker.task       (auto-downloaded)
        scripts/  tests/  experiments/  docs/

Any path can be overridden with an environment variable:
    RPPG_LSTM_MODEL, RPPG_RHYTHMFORMER_WEIGHTS, RPPG_FACE_LANDMARKER
"""

import os
import shutil
import urllib.request

# ── Folders ─────────────────────────────────────────────────────────
RPPG_DIR     = os.path.dirname(os.path.abspath(__file__))   # src/rppg
SRC_DIR      = os.path.dirname(RPPG_DIR)                     # src
PROJECT_ROOT = os.path.dirname(SRC_DIR)                      # repo root

MODELS_DIR      = os.path.join(PROJECT_ROOT, "models")
SCRIPTS_DIR     = os.path.join(PROJECT_ROOT, "scripts")
TESTS_DIR       = os.path.join(PROJECT_ROOT, "tests")
EXPERIMENTS_DIR = os.path.join(PROJECT_ROOT, "experiments")
DOCS_DIR        = os.path.join(PROJECT_ROOT, "docs")


def _env(name, default):
    value = os.environ.get(name)
    return os.path.abspath(value) if value else default


# ── Model files ─────────────────────────────────────────────────────
# BiLSTM (Trial 2) — the model the fusion pipeline uses
LSTM_MODEL_PATH = _env(
    "RPPG_LSTM_MODEL",
    os.path.join(MODELS_DIR, "bilstm", "rppg_lstm_model.keras"),
)

# Simple LSTM (Trial 1) — kept for reference, not used by the pipeline
LEGACY_LSTM_MODEL_PATH = os.path.join(MODELS_DIR, "lstm", "lstm_rppg_model.h5")

RHYTHMFORMER_WEIGHTS = _env(
    "RPPG_RHYTHMFORMER_WEIGHTS",
    os.path.join(MODELS_DIR, "rhythmformer", "UBFC-rPPG_RhythmFormer.pth"),
)

FACE_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
FACE_LANDMARKER_PATH = _env(
    "RPPG_FACE_LANDMARKER",
    os.path.join(MODELS_DIR, "mediapipe", "face_landmarker.task"),
)

# Places where older versions of the code dropped face_landmarker.task
# (it used to be downloaded into whatever folder you ran from).
_LEGACY_LANDMARKER_LOCATIONS = [
    os.path.join(PROJECT_ROOT, "face_landmarker.task"),
    os.path.join(RPPG_DIR, "face_landmarker.task"),
    os.path.join(SCRIPTS_DIR, "face_landmarker.task"),
    os.path.join(os.getcwd(), "face_landmarker.task"),
]


# ── Helpers ─────────────────────────────────────────────────────────
def require_file(path, description):
    """Raise a clear error if a required model/weights file is missing."""
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"{description} not found at:\n    {path}\n"
            f"Expected layout: models/bilstm, models/lstm, models/rhythmformer "
            f"under {PROJECT_ROOT}"
        )
    return path


def ensure_face_landmarker():
    """
    Return the path of face_landmarker.task, downloading it into
    models/mediapipe/ if needed. A copy left at an old location is
    moved into place instead of being downloaded again.
    """
    if os.path.isfile(FACE_LANDMARKER_PATH):
        return FACE_LANDMARKER_PATH

    os.makedirs(os.path.dirname(FACE_LANDMARKER_PATH), exist_ok=True)

    for old in _LEGACY_LANDMARKER_LOCATIONS:
        if os.path.isfile(old) and os.path.getsize(old) > 0:
            shutil.copy2(old, FACE_LANDMARKER_PATH)
            print(f"Copied existing face_landmarker.task from {old}")
            return FACE_LANDMARKER_PATH

    print("Downloading MediaPipe face landmark model...")
    tmp = FACE_LANDMARKER_PATH + ".part"
    urllib.request.urlretrieve(FACE_LANDMARKER_URL, tmp)
    os.replace(tmp, FACE_LANDMARKER_PATH)   # no half-written file on failure
    print(f"Download complete -> {FACE_LANDMARKER_PATH}")
    return FACE_LANDMARKER_PATH


def load_face_landmarker_bytes():
    """
    Read the .task model into memory. Passing bytes (model_asset_buffer)
    instead of a path avoids MediaPipe path problems on Windows.
    """
    with open(ensure_face_landmarker(), "rb") as f:
        return f.read()


if __name__ == "__main__":
    for name in ["PROJECT_ROOT", "LSTM_MODEL_PATH", "LEGACY_LSTM_MODEL_PATH",
                 "RHYTHMFORMER_WEIGHTS", "FACE_LANDMARKER_PATH"]:
        path = globals()[name]
        status = "OK " if os.path.exists(path) else "MISSING"
        print(f"[{status}] {name:<24} {path}")
