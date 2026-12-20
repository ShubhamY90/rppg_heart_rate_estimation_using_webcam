"""
Python script converted from ubfc-lstm-mae-and-rmse-10-04-and-10-65-respective.ipynb.
Notebook cell order is preserved; markdown cells are retained as comments,
except that the "SP baseline" cell (originally cell 20) now runs inside
cell 21, right after `data_windows_fixed` is created — it used that
variable before it existed and crashed with NameError when run top-to-bottom.

Paths (Kaggle defaults, override with environment variables when running
locally from the repo):
    UBFC_DATASET_PATH  -> folder containing subject1/, subject2/, ...
    RPPG_OUTPUT_DIR    -> where trained models are saved
                          (default: /kaggle/working on Kaggle, otherwise
                           <repo>/outputs/lstm_bilstm)
    RPPG_LSTM_MODEL    -> .keras model evaluated in the last cell
                          (default: the model saved by this run)

Trained models used by the app live in <repo>/models/lstm (Trial 1) and
<repo>/models/bilstm (Trial 2). Copy a new model there yourself if you
want the app to use it; this script never overwrites them.
"""

# %% Code cell 1
# This Python 3 environment comes with many helpful analytics libraries installed
# It is defined by the kaggle/python Docker image: https://github.com/kaggle/docker-python
# For example, here's several helpful packages to load

import numpy as np # linear algebra
import pandas as pd # data processing, CSV file I/O (e.g. pd.read_csv)

# Input data files are available in the read-only "../input/" directory
# For example, running this (by clicking run or pressing Shift+Enter) will list all files under the input directory

import os
for dirname, _, filenames in os.walk('/kaggle/input'):
    for filename in filenames:
        print(os.path.join(dirname, filename))

# You can write up to 20GB to the current directory (/kaggle/working/) that gets preserved as output when you create a version using "Save & Run All" 
# You can also write temporary files to /kaggle/temp/, but they won't be saved outside of the current session

# %% Code cell 2
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

# %% Code cell 3
def extract_green_signal(video_path):

    cap = cv2.VideoCapture(video_path)

    signal = []

    while True:
        ret, frame = cap.read()

        if not ret:
            break

        h, w, _ = frame.shape

        # Forehead ROI
        roi = frame[int(h*0.1):int(h*0.3), int(w*0.3):int(w*0.7)]

        green = np.mean(roi[:, :, 1])

        signal.append(green)

    cap.release()

    return np.array(signal)

# %% Code cell 4
def load_ground_truth(gt_path):

    gt = np.loadtxt(gt_path)

    return np.mean(gt)

# %% Code cell 5
dataset_path = os.environ.get(
    "UBFC_DATASET_PATH",
    "/kaggle/input/datasets/malekdinarito/ubfc-rppg-dataset")

def _default_output_dir():
    if os.path.isdir("/kaggle/working"):
        return "/kaggle/working/"
    try:
        here = os.path.dirname(os.path.abspath(__file__))
        root = os.path.abspath(os.path.join(here, "..", ".."))
    except NameError:  # running inside a notebook
        root = os.getcwd()
    return os.path.join(root, "outputs", "lstm_bilstm")

OUTPUT_PATH = os.environ.get("RPPG_OUTPUT_DIR", _default_output_dir())
os.makedirs(OUTPUT_PATH, exist_ok=True)

data = []
labels = []

for subject in os.listdir(dataset_path):

    subject_path = os.path.join(dataset_path, subject)

    video_path = os.path.join(subject_path, "vid.avi")
    gt_path = os.path.join(subject_path, "ground_truth.txt")

    if os.path.exists(video_path):

        signal = extract_green_signal(video_path)

        # Fixed sequence length
        signal = signal[:300]

        if len(signal) == 300:

            bpm = load_ground_truth(gt_path)

            data.append(signal)
            labels.append(bpm)

data = np.array(data)
labels = np.array(labels)

print(data.shape)
print(labels.shape)

# %% Code cell 6
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

data = scaler.fit_transform(data)

data = data.reshape(data.shape[0], data.shape[1], 1)

print(data.shape)

# %% Code cell 7
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

model = Sequential()

model.add(LSTM(32, input_shape=(300,1)))
model.add(Dense(16, activation='relu'))
model.add(Dense(1))

model.compile(
    optimizer='adam',
    loss='mse',
    metrics=['mae']
)

model.summary()

# %% Code cell 8
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    data, labels,
    test_size=0.2,
    random_state=42
)

history = model.fit(
    X_train,
    y_train,
    epochs=20,
    batch_size=4,
    validation_data=(X_test, y_test)
)

# %% Code cell 9
pred = model.predict(X_test)

for i in range(len(pred)):
    print("True:", y_test[i], "Predicted:", pred[i][0])

# %% Code cell 10
from sklearn.metrics import mean_absolute_error, mean_squared_error

mae = mean_absolute_error(y_test, pred)
rmse = np.sqrt(mean_squared_error(y_test, pred))

print("MAE:", mae)
print("RMSE:", rmse)

# %% Code cell 11
model.save(os.path.join(OUTPUT_PATH, "lstm_rppg_model.h5"))

# %% [markdown] Cell 12
#
# **Trial 2**

# %% Code cell 13
import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy import signal
from scipy.stats import pearsonr
from scipy.signal import resample
from scipy.fft import fft, fftfreq
from collections import deque
from tqdm import tqdm

import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Bidirectional, LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error

import warnings
warnings.filterwarnings('ignore')

print("TF version:", tf.__version__)
print("GPU:", tf.config.list_physical_devices('GPU'))

# %% Code cell 14
DATASET_PATH = dataset_path          # same dataset as Trial 1 (see cell 5)
# OUTPUT_PATH is defined in cell 5

os.makedirs(OUTPUT_PATH, exist_ok=True)

FPS_DEFAULT = 30.0
WINDOW_SEC = 10
STRIDE_SEC = 2

HPF = 1.0
LPF = 3.0

LSTM_UNITS = 64
EPOCHS = 50
BATCH_SIZE = 16

print("Config ready")

# %% Code cell 15
def butter_bandpass_filter(x, fs, lowcut=HPF, highcut=LPF, order=3):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq

    low = np.clip(low, 0.01, 0.99)
    high = np.clip(high, 0.01, 0.99)

    b, a = signal.butter(order, [low, high], btype='band')

    if len(x) < order * 3:
        return signal.detrend(x)

    try:
        return signal.filtfilt(b, a, x)
    except:
        return signal.lfilter(b, a, x)


def detrend_and_normalize(x):
    x = np.array(x, dtype=np.float64)
    x = signal.detrend(x)
    std = np.std(x)
    if std == 0:
        return x
    return (x - np.mean(x)) / (std + 1e-8)


def pos_method(rgb_ts):
    X = rgb_ts.T
    mean_rgb = np.mean(X, axis=1, keepdims=True)
    Xn = X / (mean_rgb + 1e-8)

    projection = np.array([
        [0, 1, -1],
        [-2, 1, 1]
    ])

    S = projection @ Xn
    alpha = np.std(S[0]) / (np.std(S[1]) + 1e-8)

    return S[0] - alpha * S[1]


def estimate_hr_fft(rppg_signal, fps):
    N = len(rppg_signal)

    freqs = fftfreq(N, d=1.0 / fps)
    mag = np.abs(fft(rppg_signal))

    valid = (freqs >= 0.7) & (freqs <= 3.5)

    if not valid.any():
        return None, 0.0

    valid_freqs = freqs[valid]
    valid_mag = mag[valid]

    peak_idx = np.argmax(valid_mag)

    hr_bpm = valid_freqs[peak_idx] * 60.0
    snr = valid_mag[peak_idx]**2 / (np.sum(valid_mag**2) + 1e-8)

    return hr_bpm, float(snr)

# %% Code cell 16
def get_face_rois(face_box, frame_shape):
    x, y, fw, fh = face_box
    H, W = frame_shape[:2]

    rois = [
        (int(x + 0.30*fw), int(y + 0.05*fh), int(0.40*fw), int(0.18*fh)),
        (int(x + 0.15*fw), int(y + 0.55*fh), int(0.20*fw), int(0.15*fh)),
        (int(x + 0.65*fw), int(y + 0.55*fh), int(0.20*fw), int(0.15*fh)),
    ]

    clamped = []

    for (rx, ry, rw, rh) in rois:
        rx = max(0, rx)
        ry = max(0, ry)
        rw = min(rw, W - rx)
        rh = min(rh, H - ry)

        if rw > 0 and rh > 0:
            clamped.append((rx, ry, rw, rh))

    return clamped


def extract_roi_mean_rgb(frame, rois):
    pixels = []

    for (rx, ry, rw, rh) in rois:
        crop = frame[ry:ry+rh, rx:rx+rw]

        if crop.size > 0:
            pixels.append(crop.reshape(-1, 3))

    if not pixels:
        return None

    all_pixels = np.vstack(pixels)
    mean_bgr = np.mean(all_pixels, axis=0)

    return mean_bgr[::-1]


def load_ground_truth(path):
    with open(path) as f:
        lines = f.readlines()

    ppg = np.array([float(x) for x in lines[0].split()])
    hr = np.array([float(x) for x in lines[1].split()])
    time = np.array([float(x) for x in lines[2].split()])

    return ppg, hr, time

# %% Code cell 17
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

def extract_rgb_from_video(video_path):
    cap = cv2.VideoCapture(video_path)

    fps = cap.get(cv2.CAP_PROP_FPS) or FPS_DEFAULT

    rgb_list = []
    face_box = None
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        if frame_idx % 10 == 0:
            faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(80,80))

            if len(faces) > 0:
                face_box = sorted(faces, key=lambda r: r[2]*r[3], reverse=True)[0]

        if face_box is None:
            continue

        rois = get_face_rois(face_box, frame.shape)

        mean_rgb = extract_roi_mean_rgb(frame, rois)

        if mean_rgb is not None:
            rgb_list.append(mean_rgb)

    cap.release()

    return np.array(rgb_list), fps

# %% Code cell 18
all_rgb = {}
all_gt_hr = {}

subject_nums = []

for i in range(1, 50):
    vp = f"{DATASET_PATH}/subject{i}/vid.avi"
    gp = f"{DATASET_PATH}/subject{i}/ground_truth.txt"

    if os.path.exists(vp) and os.path.exists(gp):
        subject_nums.append(i)

print("Subjects:", subject_nums)

for i in tqdm(subject_nums):
    vp = f"{DATASET_PATH}/subject{i}/vid.avi"
    gp = f"{DATASET_PATH}/subject{i}/ground_truth.txt"

    rgb, fps = extract_rgb_from_video(vp)

    _, hr_gt, _ = load_ground_truth(gp)

    if len(rgb) > fps * 15:
        all_rgb[i] = (rgb, fps)
        all_gt_hr[i] = hr_gt

# %% Code cell 19
data_windows = []
labels_windows = []
snr_windows = []
subject_ids = []

for i, (rgb_arr, fps) in tqdm(all_rgb.items()):
    rppg_raw = pos_method(rgb_arr)

    rppg_det = detrend_and_normalize(rppg_raw)

    rppg_filt = butter_bandpass_filter(rppg_det, fps)

    hr_gt = all_gt_hr[i]

    window_frames = int(WINDOW_SEC * fps)
    stride_frames = int(STRIDE_SEC * fps)

    for start in range(0, len(rppg_filt) - window_frames, stride_frames):
        end = start + window_frames

        window = rppg_filt[start:end]

        gt_start = int(start / len(rppg_filt) * len(hr_gt))
        gt_end = min(int(end / len(rppg_filt) * len(hr_gt)), len(hr_gt))

        if gt_end <= gt_start:
            continue

        window_hr = np.mean(hr_gt[gt_start:gt_end])

        _, snr = estimate_hr_fft(window, fps)

        data_windows.append(window)
        labels_windows.append(window_hr)
        snr_windows.append(snr)
        subject_ids.append(i)

# %% Code cell 21
TARGET_LEN = int(WINDOW_SEC * FPS_DEFAULT)  # 300 frames (10s × 30fps)

data_windows_fixed = np.array([
    resample(w, TARGET_LEN) if len(w) != TARGET_LEN else w
    for w in data_windows
])
labels_windows = np.array(labels_windows)
snr_windows    = np.array(snr_windows)

print(f"Fixed shape: {data_windows_fixed.shape}")  # should be (1220, 300)

# ── (originally Code cell 20) Signal-processing baseline ──
hr_sp_all = []

for idx, window in enumerate(tqdm(data_windows_fixed, desc="SP baseline")):
    fps_i = all_rgb[subject_ids[idx]][1]
    hr, _ = estimate_hr_fft(window, fps_i)
    hr_sp_all.append(hr if (hr and 40 <= hr <= 200) else 75.0)

hr_sp_all = np.array(hr_sp_all)

sp_mae  = mean_absolute_error(labels_windows, hr_sp_all)
sp_rmse = np.sqrt(mean_squared_error(labels_windows, hr_sp_all))
print(f"Signal Processing Baseline → MAE: {sp_mae:.2f} BPM | RMSE: {sp_rmse:.2f} BPM")

# Now normalize
data_norm = np.array([
    (w - np.mean(w)) / (np.std(w) + 1e-8)
    for w in data_windows_fixed
])
data_norm = data_norm.reshape(data_norm.shape[0], data_norm.shape[1], 1)

# Train/test split (rest of your code unchanged)
unique_subjects = list(set(subject_ids))
np.random.seed(42)
np.random.shuffle(unique_subjects)
split          = int(len(unique_subjects) * 0.8)
train_subjects = set(unique_subjects[:split])

train_mask = np.array([s in train_subjects for s in subject_ids])
test_mask  = ~train_mask

X_train, X_test = data_norm[train_mask], data_norm[test_mask]
y_train, y_test = labels_windows[train_mask], labels_windows[test_mask]
snr_train, snr_test     = snr_windows[train_mask], snr_windows[test_mask]
hr_sp_train, hr_sp_test = hr_sp_all[train_mask],   hr_sp_all[test_mask]

print(f"Train: {X_train.shape}, Test: {X_test.shape}")

# %% Code cell 22
def build_model(input_len):
    inp = Input(shape=(input_len,1))

    x = Bidirectional(LSTM(64, return_sequences=True))(inp)
    x = Dropout(0.3)(x)

    x = Bidirectional(LSTM(32))(x)
    x = Dropout(0.3)(x)

    x = Dense(32, activation='relu')(x)

    out = Dense(1)(x)

    model = Model(inp, out)

    model.compile(
        optimizer='adam',
        loss='huber',
        metrics=['mae']
    )

    return model

model = build_model(X_train.shape[1])

model.summary()

# %% Code cell 23
history = model.fit(
    X_train,
    y_train,
    epochs=50,
    batch_size=16,
    validation_data=(X_test, y_test),
    verbose=1
)

# %% Code cell 24
model.save(os.path.join(OUTPUT_PATH, "rppg_lstm_model.keras"))

print("Saved model successfully")

# %% Code cell 25
import os

print(os.listdir(OUTPUT_PATH))

# %% Code cell 26
from sklearn.metrics import mean_absolute_error, mean_squared_error
from scipy.stats import pearsonr
import numpy as np
import tensorflow as tf
import json

# Model to evaluate: RPPG_LSTM_MODEL env var, otherwise the one saved above.
# (Previously hard-coded to a private Kaggle model path.)
MODEL_PATH = os.environ.get(
    "RPPG_LSTM_MODEL", os.path.join(OUTPUT_PATH, "rppg_lstm_model.keras"))

model = tf.keras.models.load_model(MODEL_PATH)
print("Model loaded successfully")

hr_lstm_pred = model.predict(X_test, verbose=0).flatten()

mae  = mean_absolute_error(y_test, hr_lstm_pred)
rmse = np.sqrt(mean_squared_error(y_test, hr_lstm_pred))
r, p = pearsonr(y_test, hr_lstm_pred)

print("=" * 40)
print(f"MAE     : {mae:.2f} BPM")
print(f"RMSE    : {rmse:.2f} BPM")
print(f"Pearson : {r:.3f}  (p = {p:.4f})")
print("=" * 40)
