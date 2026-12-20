# rPPG Heart Rate Estimation via Webcam

> Real-time, contact-free heart rate measurement using Remote Photoplethysmography (rPPG) — directly from a standard webcam, powered by a 3-branch adaptive fusion pipeline combining classical signal processing, a custom-trained BiLSTM, and the RhythmFormer transformer model.

📄 **Technical Report:**  
**[Read the complete project report (PDF)](https://github.com/ShubhamY90/rppg_heart_rate_estimation_using_webcam/blob/main/docs/IEEE_Journal_of_Biomedical_and_Health_Informatics_paper.pdf)** (`docs/IEEE_Journal_of_Biomedical_and_Health_Informatics_paper.pdf`)

---

## 📋 Table of Contents

1. [Overview](#overview)
2. [Repository Structure](#repository-structure)
3. [Quick Start](#quick-start)
4. [Pipeline Architecture — Fusion](#pipeline-architecture--fusion-srcrppgrppg_main_fpy)
5. [Signal-Processing-Only Pipeline](#signal-processing-only-pipeline-srcrppgrppg_mainpy)
6. [Models Used](#models-used)
7. [Face Detection — MediaPipe FaceMesh](#face-detection--mediapipe-facemesh)
8. [Signal Processing Pipeline](#signal-processing-pipeline)
9. [File-by-File Role Reference](#file-by-file-role-reference)
10. [Test Utilities & Evaluation](#test-utilities--evaluation)
11. [Training Experiments](#training-experiments)
12. [Installation & Running](#installation--running) — [macOS](#macos) · [Windows](#windows)
13. [Makefile & restructure.ps1](#makefile--restructureps1)
14. [Known Notes & Tips](#known-notes--tips)
15. [Known Limitations](#known-limitations)

---

## Overview

This project estimates **heart rate (BPM) in real time** from webcam video without any contact sensor. It is based on the physiological principle that the subtle colour changes in skin caused by pulsating blood flow can be captured by a camera — this is called **remote photoplethysmography (rPPG)**.

The system runs **three independent branches** in parallel and dynamically fuses their outputs every second:

| Branch | Method | Model File |
|--------|--------|-----------|
| 1 | POS + CHROM signal processing + FFT | *(algorithmic — no weights)* |
| 2 | BiLSTM neural network | `models/bilstm/rppg_lstm_model.keras` |
| 3 | RhythmFormer transformer | `models/rhythmformer/UBFC-rPPG_RhythmFormer.pth` |

Dynamic weights are computed every second based on **signal-to-noise ratio (SNR)** and **branch agreement**, so the fusion adapts automatically to signal quality.

---

## Repository Structure

```
rppg_heart_rate_estimation_using_webcam/
├── src/rppg/                       ← application code (the live pipeline)
│   ├── rppg_main_f.py              ← MAIN: 3-branch fusion pipeline (run this)
│   ├── rppg_main.py                ← ALT:  signal-processing-only pipeline
│   ├── rppg_paths.py               ← NEW: every file path in one place
│   ├── forehead_and_cheeks.py      ← face detection + ROI extraction (moved here from scripts/)
│   ├── buffer.py                   ← SignalBuffer (rolling R, G, B)
│   ├── signal_processing.py        ← bandpass_filter(), estimate_bpm()
│   ├── chrom.py                    ← chrom_signal()
│   ├── fusion.py                   ← dynamic_fusion_3branch()
│   ├── model_predictor.py          ← LSTMPredictor (BiLSTM wrapper)
│   ├── rhythmformer_predictor.py   ← RhythmFormer architecture + predictor
│   └── __init__.py
│
├── models/                         ← trained weights (never modified by the code)
│   ├── bilstm/rppg_lstm_model.keras        ← Trial 2 BiLSTM — used by the pipeline
│   ├── lstm/lstm_rppg_model.h5             ← Trial 1 LSTM — kept for reference
│   ├── rhythmformer/UBFC-rPPG_RhythmFormer.pth
│   └── mediapipe/face_landmarker.task      ← auto-downloaded on first run (git-ignored)
│
├── scripts/                        ← stand-alone checks / demos
│   ├── webcam_test.py              ← does the webcam open?
│   ├── roi_demo.py                 ← simple forehead box with MediaPipe
│   ├── forehead_and_cheeks.py      ← full ROI demo (runs src/rppg/forehead_and_cheeks.py)
│   └── inspect_model.py            ← print RhythmFormer checkpoint structure
│
├── tests/
│   └── test_rhythmformer.py        ← RhythmFormer evaluation on UBFC-rPPG (MAE/RMSE/r)
│
├── experiments/                    ← training scripts (converted Kaggle notebooks)
│   ├── cnn_lstm/rppg-roi-cheeks-forehead-mae-10-28.py
│   └── lstm_bilstm/ubfc-lstm-mae-and-rmse-10-04-and-10-65-respective.py
│
├── docs/IEEE_Journal_of_Biomedical_and_Health_Informatics_paper.pdf
├── requirements.txt                ← runtime dependencies
├── requirements-experiments.txt    ← + training dependencies
├── Makefile                        ← shortcuts: make run, make test-rf, ...
└── restructure.ps1                 ← one-time script that created this layout
```

All paths are resolved in **`src/rppg/rppg_paths.py`** relative to the repository, so **every script works from any folder**. To use a model stored elsewhere, set an environment variable:

| Variable | Default |
|----------|---------|
| `RPPG_LSTM_MODEL` | `models/bilstm/rppg_lstm_model.keras` |
| `RPPG_RHYTHMFORMER_WEIGHTS` | `models/rhythmformer/UBFC-rPPG_RhythmFormer.pth` |
| `RPPG_FACE_LANDMARKER` | `models/mediapipe/face_landmarker.task` |
| `UBFC_DATASET_PATH` | *(none)* — UBFC-rPPG folder for the test and experiments |
| `RPPG_OUTPUT_DIR` | `/kaggle/working` on Kaggle, else `outputs/<experiment>` |

Check that everything is in place with:

```bash
python src/rppg/rppg_paths.py
```

---

## Quick Start

```bash
pip install -r requirements.txt
python src/rppg/rppg_paths.py        # all model files should show [OK ] (MediaPipe is downloaded on first run)
python src/rppg/rppg_main_f.py       # full 3-branch fusion — press Q to quit
```

---

## Pipeline Architecture — Fusion (`src/rppg/rppg_main_f.py`)

This is the **primary, recommended entry point** and runs the full 3-branch fusion system.

```
Webcam Frame
     │
     ▼
[src/rppg/forehead_and_cheeks.py] ── MediaPipe FaceMesh (468 landmarks)
     │  Detects: forehead ROI, left cheek ROI, right cheek ROI
     │  Also: glasses detection, skin quality check, tilt correction
     │
     ├──────────────────┬──────────────────┐
     ▼                  ▼                  ▼
Forehead Buffer    Left Cheek Buffer  Right Cheek Buffer
(weight 0.60)      (weight 0.20)      (weight 0.20)
     │
     └──────────── combine_roi_signals() ──────────────────┐
                   Weighted POS signals from all 3 ROIs    │
                                                           ▼
                                              ┌────────────────────┐
                                              │  Combined rPPG sig │
                                              └────────────────────┘
                                                     │
                   ┌─────────────────────────────────┼──────────────────────────┐
                   ▼                                 ▼                          ▼
          [BRANCH 1]                         [BRANCH 2]                 [BRANCH 3]
     POS + FFT  &  CHROM + FFT           BiLSTM Predictor           RhythmFormer
     signal_processing.py               model_predictor.py         rhythmformer_predictor.py
     → bpm_signal, bpm_chrom            → bpm_lstm                 → bpm_rf
                   │                                 │                          │
                   └─────────────────────────────────┼──────────────────────────┘
                                                     ▼
                                        [fusion.py] dynamic_fusion_3branch()
                                        SNR-based adaptive weights → bpm_fused
                                                     │
                                                     ▼
                                         Final BPM + Confidence + Stress
                                         Displayed on live webcam feed
```

### Key novelties implemented

| Feature | Description |
|---------|-------------|
| **Multi-ROI weighted combination** | Forehead (0.60), left cheek (0.20), right cheek (0.20) — independently buffered then combined with POS |
| **Dual signal algorithms** | POS (Wang et al., 2017) *and* CHROM (De Haan & Jeanne, 2013) run in parallel in Branch 1 |
| **Harmonic correction** | If FFT peak ≈ 2× or 0.5× the previous BPM, it is halved/doubled to avoid octave errors |
| **Per-branch smoothing** | Each branch has its own temporal smoothing window + outlier rejection before fusion |
| **3-branch SNR-adaptive fusion** | Weights re-calculated every second from live SNR; branches that agree get bonus weight |
| **Confidence score** | SNR quality + inter-branch spread → `0–1` confidence with HIGH / MEDIUM / LOW label |
| **Stress indicator** | 30 s baseline HR acquired silently; current elevation mapped to `0–100` stress score |
| **Glasses detection** | Eye-region non-skin ratio flags glasses presence (reduces accuracy warning) |
| **Live rPPG waveform** | Mini oscilloscope panel drawn in bottom-right of the video feed |

### On-screen HUD

```
BPM: 72
--- Branches ---
POS+FFT  : 71 BPM  w=0.42
CHROM+FFT: 70 BPM
LSTM     : 73 BPM  w=0.31
RhythmF  : 72 BPM  w=0.27
─────────────────────────
SNR      : 0.312
Conf     : 0.78 [HIGH]
Stress   : 12/100 [LOW]
```

---

## Signal-Processing-Only Pipeline (`src/rppg/rppg_main.py`)

This is a **lightweight alternative** for anyone who wants to test rPPG without loading neural network models. It uses **only the forehead ROI** and a single projection + bandpass filter + FFT.

> Note: the code comments in this file say "POS", but the projection it computes (`X = 3R − 2G`, `Y = 1.5R + G − 1.5B`) is the **CHROM** projection. The behaviour is unchanged; only this description has been corrected.

Use this if:
- You don't have PyTorch / TensorFlow installed (it only needs OpenCV, MediaPipe, NumPy and SciPy)
- You want to validate that the webcam and face detection are working before running the full pipeline
- You are debugging signal quality

```
Webcam → MediaPipe FaceMesh → Forehead mask → mean R, G, B
      → CHROM-style projection → normalize → bandpass → FFT → BPM
```

```bash
python src/rppg/rppg_main.py
```

---

## Models Used

### 1. BiLSTM Model — `models/bilstm/rppg_lstm_model.keras`

| Property | Detail |
|----------|--------|
| **Framework** | TensorFlow / Keras 3 |
| **Architecture** | BiLSTM(64, return_sequences) → Dropout(0.3) → BiLSTM(32) → Dropout(0.3) → Dense(32, ReLU) → Dense(1) |
| **Training script** | `experiments/lstm_bilstm/…` (Trial 2) |
| **Trained on** | UBFC-rPPG, POS signal from forehead + cheeks, bandpass 1.0–3.0 Hz, Huber loss |
| **Input** | Normalized rPPG window. The length is **read from the model** (`[1, 300, 1]` = 10 s at 30 fps for Trial 2) |
| **Output** | Single BPM value (regression) |

**Wrapper:** `src/rppg/model_predictor.py` → `LSTMPredictor`. It takes the last *window ÷ 30* seconds of the live signal and resamples them to the model's window length, so the network gets the same 10 s window it was trained on even when the webcam isn't at exactly 30 fps. (The previous version always sent 150 samples, which didn't match the 300-sample training windows.)

### 1b. Trial-1 LSTM — `models/lstm/lstm_rppg_model.h5`

LSTM(32) → Dense(16) → Dense(1) on 300 frames of raw green-channel signal (Trial 1 in the same experiment script). It is **kept for reference only** — the live pipeline does not use it.

---

### 2. RhythmFormer Transformer — `models/rhythmformer/UBFC-rPPG_RhythmFormer.pth`

| Property | Detail |
|----------|--------|
| **Framework** | PyTorch |
| **Architecture** | RhythmFormer — hierarchical spatiotemporal transformer for rPPG |
| **Trained on** | UBFC-rPPG dataset |
| **Input** | 160 consecutive webcam frames, each resized to 128×128 RGB (shape `[1, 3, 160, 128, 128]`) |
| **Output** | Waveform of length 160; converted to BPM via FFT |
| **Warmup** | Requires 160 frames (≈5 s) before the first prediction |

#### How RhythmFormer works

RhythmFormer is a hierarchical spatiotemporal transformer architecture:

1. **FusionStem** — processes raw RGB frames (3 → 64 ch) and temporal *difference* frames (4 consecutive diffs stacked → 12 → 64 ch) in parallel, then fuses them by addition. This gives the model sensitivity to both absolute colour and subtle frame-to-frame changes caused by blood flow.

2. **Patch embedding** — a `1×4×4` 3D convolution reduces spatial resolution (`H×W → H/4×W/4`), producing a compact spatiotemporal token grid.

3. **Three Transformer Stages** — each stage contains:
   - *Downsample* layers (temporal stride-2 convolution)
   - *Attention3D* blocks (local 3D attention with LEPE positional encoding)
   - *MLP3D* blocks (channel-mixing FFN with GELU activations)
   - *Upsample* layers (trilinear upsampling back to original temporal length)

4. **Global spatial average pooling** → `(B, 64, T)` → `Conv1d(64→1)` → rPPG waveform of length T.

5. **BPM estimation** — the output waveform is detrended, normalized, bandpass-filtered (0.7–3.5 Hz), and the dominant FFT peak in `[0.7, 3.5]` Hz is converted to BPM.

**Wrapper:** `src/rppg/rhythmformer_predictor.py` → `RhythmFormerPredictor` class

---

## Face Detection — MediaPipe FaceMesh

The project uses **MediaPipe FaceLandmarker** (Tasks API), which runs in two phases:

1. **BlazeFace** — a lightweight single-shot face detector that finds bounding boxes with sub-millisecond latency. This is the *detection* phase.

2. **Deep Landmark Network** — once a face is found, a second model runs a dense mesh prediction producing **468 3D facial landmarks** that accurately segment key facial geometry.

### What we use from the 468 landmarks

| Usage | Landmarks |
|-------|-----------|
| Eye line / tilt angle | `#33` (left eye corner), `#263` (right eye corner) |
| Face width reference | `#127` (left jaw), `#356` (right jaw) |
| Face height reference | `#152` (chin), eye midpoint |
| Forehead top | `#10` |
| Cheek positions | `#266`, `#323` (left), `#36`, `#93` (right) |
| Glasses detection | Eye-outline landmarks `#33, 160, 159…` (left) + `#263, 387, 386…` (right) |

### ROI construction

- Landmarks are used to compute **face width, face height, tilt angle, and anchor positions**.
- Each ROI (forehead, left cheek, right cheek) is an **oriented (rotated) bounding box** aligned to the detected face angle, so tilted faces are handled correctly.
- ROI sizes are relative to face scale (e.g. forehead = 45% face width × 25% face height).
- A **hybrid HSV + YCrCb skin detection** is applied inside each ROI to filter out hair, glasses, and background pixels.
- If the skin coverage falls below a threshold, alerts are shown and measurement is paused.

**Model file:** `models/mediapipe/face_landmarker.task` (downloaded automatically on first run, see `src/rppg/rppg_paths.py`)

---

## Signal Processing Pipeline

The signal processing used within Branch 1 follows these steps in order:

```
Raw ROI pixels
    │
    ▼  1. Mean RGB per frame over mask pixels
    ▼  2. POS algorithm (Wang et al. 2017)
       X  = Xn[G] - Xn[B]
       Y  = Xn[R] + Xn[G] - 2·Xn[B]
       α  = std(X) / std(Y)
       sig = X - α·Y
    │
    ▼  3. Detrending (scipy.signal.detrend — removes slow drift)
    ▼  4. Z-score normalization (zero mean, unit variance)
    ▼  5. Butterworth Bandpass Filter (0.75–3.0 Hz = 45–180 BPM)
       Order 3, zero-phase via filtfilt
    │
    ▼  6. FFT → find dominant frequency in [0.75, 3.0] Hz range
    ▼  7. Convert Hz → BPM  (BPM = peak_freq × 60)
    ▼  8. SNR = peak_power² / total_band_power²
    │
    ▼  9. Harmonic correction (halve if ≈2× prev, double if ≈0.5× prev)
    ▼ 10. Per-branch temporal smoothing (6-frame rolling mean, outlier rejection)
    │
    ▼ → bpm_signal
```

**CHROM** (De Haan & Jeanne, 2013) runs in parallel on the forehead-only buffer:
```
Xs = 3·Rn - 2·Gn
Ys = 1.5·Rn + Gn - 1.5·Bn
α  = std(Xs) / std(Ys)
sig = Xs - α·Ys
```
CHROM is more robust to motion artifacts and provides a secondary estimate (`bpm_chrom`) shown on the HUD but not fused.

### Dynamic Fusion Weights (`src/rppg/fusion.py`)

```
SNR  (computed from combined_sig FFT)
      │
      ▼
snr_norm = clip(SNR / 0.3, 0, 1)

w_SP   = 0.25 + 0.25 × snr_norm      # ↑ when signal is clean
w_LSTM = 0.25 + 0.10 × (1−snr_norm)  # ↑ when signal is noisy
w_RF   = 0.50 − 0.35 × snr_norm      # dominant when signal is weak

If RF and SP agree (|bpm_rf − bpm_sp| < 5):
    w_SP  += 0.10
    w_RF  += 0.10
    w_LSTM = max(0.10, w_LSTM − 0.20)

If RF not yet warmed up:
    extra weight redistributed: 60% → SP, 40% → LSTM

Normalize so w_SP + w_LSTM + w_RF = 1
BPM_final = w_SP·SP + w_LSTM·LSTM + w_RF·RF
```

---

## File-by-File Role Reference

| File | Role |
|------|------|
| `src/rppg/rppg_main_f.py` | Entry point for the full system. Opens webcam, orchestrates ROI extraction, fills buffers, runs all three branches, calls fusion, computes confidence + stress, draws HUD and waveform. |
| `src/rppg/rppg_main.py` | Simplified entry point. Only forehead ROI, one projection, no neural network models. Good for debugging. |
| `src/rppg/rppg_paths.py` | **New.** Resolves every path (repo root, `models/…`, MediaPipe model) from its own location, supports environment-variable overrides, downloads `face_landmarker.task` when missing, and gives clear errors for missing weights. Run it directly to check your setup. |
| `src/rppg/forehead_and_cheeks.py` | Loads MediaPipe FaceLandmarker. Provides `get_rois(frame)` which returns binary masks for forehead, left cheek and right cheek, skin-quality ratios, a glasses flag and alert messages. **Moved here from `scripts/`** because the pipelines import it. |
| `src/rppg/buffer.py` | `SignalBuffer` stores rolling windows of mean R, G, B values per ROI. `ready()` returns True once filled to `window_seconds × fps` samples. |
| `src/rppg/signal_processing.py` | `bandpass_filter()` — 3rd-order Butterworth zero-phase filter. `estimate_bpm()` — FFT-based peak frequency → BPM. |
| `src/rppg/chrom.py` | `chrom_signal()` — standalone CHROM rPPG extraction (the main pipeline has its own inline copy). |
| `src/rppg/model_predictor.py` | `LSTMPredictor` loads `models/bilstm/rppg_lstm_model.keras` and exposes `predict(signal, fps=None)` → BPM float. |
| `src/rppg/rhythmformer_predictor.py` | Full RhythmFormer architecture (FusionStem, Attention3D, MLP3D, TransformerBlock, Stage, RhythmFormer). `RhythmFormerPredictor` manages the frame buffer, loads weights and exposes `add_frame()` / `predict()`. |
| `src/rppg/fusion.py` | `dynamic_fusion_3branch()` — live SNR, adaptive weights, missing-RhythmFormer handling, normalization → fused BPM + weights + SNR. |
| `scripts/forehead_and_cheeks.py` | Thin launcher for the ROI demo in `src/rppg/forehead_and_cheeks.py`. |
| `scripts/roi_demo.py`, `scripts/webcam_test.py`, `scripts/inspect_model.py` | Environment checks (see below). |
| `tests/test_rhythmformer.py` | Offline RhythmFormer evaluation on UBFC-rPPG. |
| `experiments/…` | Training scripts for the CNN-LSTM, LSTM and BiLSTM models. |

---

## Test Utilities & Evaluation

Run these from the repository root to check your setup step by step (they also work from any other folder).

| Step | Command | Confirms |
|------|---------|----------|
| 0 | `python src/rppg/rppg_paths.py` | All model files are where the code expects them |
| 1 | `python scripts/webcam_test.py` | Webcam index 0 opens and streams (Q to quit) |
| 2 | `python scripts/inspect_model.py` | RhythmFormer checkpoint loads; prints keys/shapes (`module.` prefixes are stripped by the loader). Optional: pass another `.pth` path |
| 3 | `python scripts/roi_demo.py` | MediaPipe is installed and your face is detected (simple forehead box) |
| 4 | `python scripts/forehead_and_cheeks.py` | Full forehead + cheek ROIs, skin ratios and glasses detection |

### RhythmFormer evaluation on UBFC-rPPG — `tests/test_rhythmformer.py`

Runs the pre-trained RhythmFormer on every `subjectN/vid.avi` in a UBFC-rPPG folder using non-overlapping 160-frame clips and reports MAE, RMSE and Pearson r per subject and overall.

```bash
python tests/test_rhythmformer.py --dataset /path/to/UBFC-rPPG
# options: --subjects subject1 subject3   --stride 80   --device cuda|mps|cpu
#          --weights other.pth   (default: models/rhythmformer/UBFC-rPPG_RhythmFormer.pth)
```

The dataset can also be given via `UBFC_DATASET_PATH`. The ground-truth reader handles UBFC's 3-row `ground_truth.txt` layout (PPG / HR / time); the previous version read it as columns and picked up only 3 values.

---

## Training Experiments

Both scripts are converted Kaggle notebooks. They still run unchanged on Kaggle and can now also run locally:

```bash
pip install -r requirements-experiments.txt

# macOS / Linux
export UBFC_DATASET_PATH=/path/to/UBFC-rPPG
# Windows (PowerShell)
$env:UBFC_DATASET_PATH = "C:\data\UBFC-rPPG"

python experiments/lstm_bilstm/ubfc-lstm-mae-and-rmse-10-04-and-10-65-respective.py
python experiments/cnn_lstm/rppg-roi-cheeks-forehead-mae-10-28.py
```

| Script | Trains | Output (in `RPPG_OUTPUT_DIR`, default `outputs/<name>/`) |
|--------|--------|------|
| `experiments/lstm_bilstm/…` | Trial 1: LSTM on raw green signal · Trial 2: BiLSTM on POS signal | `lstm_rppg_model.h5`, `rppg_lstm_model.keras` |
| `experiments/cnn_lstm/…` | TimeDistributed CNN + LSTM on 36×36 forehead/cheek crops (150-frame windows) | `rppg_train_data.npz`, `rppg_test_data.npz`, `final_rppg_cnn_lstm_model.h5` |

Training writes to `outputs/`, never to `models/`. To use a newly trained BiLSTM in the app, copy it to `models/bilstm/` or set `RPPG_LSTM_MODEL`. The BiLSTM script's signal-processing baseline step was moved after the cell that creates `data_windows_fixed`; before that, running the script top to bottom crashed with a `NameError`.

---

## Installation & Running

### macOS

**Recommended Python: 3.10 or 3.11** (TensorFlow and MediaPipe are best tested here).

```bash
git clone https://github.com/ShubhamY90/rppg_heart_rate_estimation_using_webcam
cd rppg_heart_rate_estimation_using_webcam

python3 -m venv .venv
source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt               # app
pip install -r requirements-experiments.txt   # optional: training scripts

python src/rppg/rppg_paths.py       # check model files
python scripts/webcam_test.py       # webcam works
python scripts/inspect_model.py     # PyTorch checkpoint loads
python scripts/roi_demo.py          # MediaPipe detects your face

python src/rppg/rppg_main_f.py      # full fusion pipeline
python src/rppg/rppg_main.py        # optional: signal-processing only
```

**Camera permissions:** System Settings → Privacy & Security → Camera → allow your terminal app (Terminal / iTerm2 / VS Code).

> If you see a protobuf `ImportError`, reinstall protobuf in the version MediaPipe asks for: `pip install --force-reinstall mediapipe`.

---

### Windows

**Recommended Python: 3.10 or 3.11** (from [python.org](https://python.org) — check *Add to PATH*).

```powershell
git clone https://github.com/ShubhamY90/rppg_heart_rate_estimation_using_webcam
cd rppg_heart_rate_estimation_using_webcam

python -m venv .venv
.venv\Scripts\activate

python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -r requirements-experiments.txt   # optional

python src\rppg\rppg_paths.py
python scripts\webcam_test.py
python scripts\inspect_model.py
python scripts\roi_demo.py

python src\rppg\rppg_main_f.py
python src\rppg\rppg_main.py
```

> **Windows notes**
> - TensorFlow needs the **Microsoft Visual C++ Redistributable**.
> - For NVIDIA GPU acceleration of PyTorch: `pip install torch --index-url https://download.pytorch.org/whl/cu121`
> - If PowerShell blocks `activate`, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.

**Camera permissions:** Settings → Privacy & Security → Camera → enable access for desktop apps / your terminal.

---

## Makefile & restructure.ps1

Both files were added with the repository restructuring.

**`restructure.ps1`** — a one-time PowerShell migration that created `src/`, `models/`, `experiments/`, `scripts/`, `tests/` and `docs/` and moved the old root-level files into them (`make restructure` runs the same moves and stops instead of overwriting a file that already exists). **The layout already exists, so you don't need to run it again.**

**`Makefile`** — shortcuts for the commands above (needs `make`; on Windows e.g. `choco install make` or Git Bash):

| Command | Runs |
|---------|------|
| `make install` / `make install-exp` | install runtime / training dependencies |
| `make check-paths` | `python src/rppg/rppg_paths.py` |
| `make webcam` · `make roi-demo` · `make roi` · `make inspect` | the check scripts |
| `make run` | full fusion pipeline |
| `make run-sp` | signal-processing-only pipeline |
| `make test-rf DATASET=/path/to/UBFC-rPPG` | RhythmFormer evaluation |
| `make restructure` | one-time layout migration (Windows/PowerShell, already done) |

Use another interpreter with e.g. `make run PYTHON=python3`.

---

## Known Notes & Tips

| Situation | Tip |
|-----------|-----|
| **RhythmFormer shows "warming (X/160)"** | Normal — it needs 160 frames (~5 s) before its first prediction. |
| **BPM jumps wildly at start** | The 15 s signal buffer must fill first. The progress bar at the bottom shows how full it is. |
| **`FileNotFoundError: … not found at models/…`** | A weights file isn't where the code expects it. Run `python src/rppg/rppg_paths.py` to see which one. |
| **First run is slow / needs internet** | `face_landmarker.task` (~4 MB) is downloaded to `models/mediapipe/`. An old copy at the repo root or in `src/rppg/` is reused instead. |
| **Glasses detected warning** | Glasses absorb or reflect light and reduce accuracy. Remove them or accept reduced precision. |
| **"Move hair from forehead"** | Hair inside the forehead ROI introduces noise. Pull hair back or adjust your position. |
| **Low SNR (red indicator)** | Improve lighting — a bright, even, front-facing light source dramatically improves signal quality. |
| **Stress indicator locked at "calibrating"** | The stress baseline takes 30 s of readings to establish. Sit still for the first 30 s. |
| **Face not detected on tilt** | FaceMesh handles moderate tilt. Extreme angles (>45°) may cause detection loss. |
| **RhythmFormer prints "Missing keys"** | Weights load with `strict=False`; any missing layers keep random weights. A non-zero count means the architecture and checkpoint don't fully match — check with `scripts/inspect_model.py`. |
| **macOS M1/M2 chips** | RhythmFormer runs on CPU (`device='cpu'` in `rhythmformer_predictor.py`). `tests/test_rhythmformer.py --device mps` uses Metal. |
| **Working directory** | Doesn't matter any more — all paths are resolved from the files' own locations. |

---

## Known Limitations

These were found while updating the code for the new layout. They were **left unchanged** because fixing them would change the models' behaviour or invalidate the reported results:

- **RhythmFormer input:** the live pipeline and the test feed the **whole frame** resized to 128×128, not a face crop. RhythmFormer is normally run on face crops, so accuracy is likely lower than the paper's.
- **CNN-LSTM experiment:** `normalize_windows()` writes float values into an `np.empty_like` copy of the **uint8** array, so the normalized values are truncated to integers before training. `best_rppg_model1.h5` is printed but never saved (no checkpoint callback).
- **Trial-1 LSTM labels:** `load_ground_truth()` in Trial 1 averages the **whole** `ground_truth.txt` (PPG + HR + timestamps), not just the HR row.
- **Pipeline band:** the BiLSTM was trained on a 1.0–3.0 Hz bandpassed signal; the live pipeline feeds a 0.75–3.0 Hz signal.

---

## References

- Wang, W. et al. (2017). *Algorithmic Principles of Remote PPG*. IEEE TBME.
- De Haan, G. & Jeanne, V. (2013). *Robust Pulse Rate From Chrominance-Based rPPG*. IEEE TBME.
- Zou et al. *RhythmFormer: Extracting Patterned rPPG Signals based on Periodic Sparse Attention*. Pattern Recognition, 2025. arXiv:2402.12788. (UBFC-rPPG weights used with permission / public release.)
- X. Zhang, Z. Zhang, Y. Wang, M. Wang and B. W.-K. Ling, "An End-to-End Non-Contact Heart Rate Estimation Method Based on Facial Videos via Continuous Tracking Model," *IEEE Transactions on Consumer Electronics*, vol. 72, no. 1, pp. 1205–1207, Feb. 2026, doi: 10.1109/TCE.2025.3650004.
- UBFC-rPPG Dataset: Bobbia et al., *Unsupervised skin tissue segmentation for remote photoplethysmography*, Pattern Recognition Letters, 2019.
- MediaPipe FaceLandmarker: Google LLC. https://developers.google.com/mediapipe
