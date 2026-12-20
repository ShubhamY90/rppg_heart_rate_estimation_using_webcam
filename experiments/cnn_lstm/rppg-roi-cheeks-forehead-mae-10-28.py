"""
Python script converted from rppg-roi-cheeks-forehead-mae-10-28.ipynb.
Notebook cell order is preserved; markdown cells are retained as comments.

Paths (Kaggle defaults, override with environment variables when running
locally from the repo):
    UBFC_DATASET_PATH  -> folder containing subject1/, subject2/, ...
    RPPG_OUTPUT_DIR    -> where .npz datasets and the trained model are saved
                          (default: /kaggle/working on Kaggle, otherwise
                           <repo>/outputs/cnn_lstm)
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
from tqdm import tqdm

# %% Code cell 3
DATASET_PATH = os.environ.get("UBFC_DATASET_PATH",
                              "/kaggle/input/ubfc-rppg-dataset")

def _default_output_dir():
    if os.path.isdir("/kaggle/working"):
        return "/kaggle/working/"
    try:
        here = os.path.dirname(os.path.abspath(__file__))
        root = os.path.abspath(os.path.join(here, "..", ".."))
    except NameError:  # running inside a notebook
        root = os.getcwd()
    return os.path.join(root, "outputs", "cnn_lstm")

OUTPUT_PATH = os.environ.get("RPPG_OUTPUT_DIR", _default_output_dir())
os.makedirs(OUTPUT_PATH, exist_ok=True)

all_subjects = sorted([
    d for d in os.listdir(DATASET_PATH)
    if d.startswith("subject")
])

print("Total subjects:", len(all_subjects))
print("Subjects:", all_subjects)

# %% Code cell 4
TRAIN_SUBJECTS = all_subjects[:37]
TEST_SUBJECTS  = all_subjects[37:]

print("Training subjects:", len(TRAIN_SUBJECTS))
print("Testing subjects:", len(TEST_SUBJECTS))

# %% Code cell 5
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

print("Face detector loaded:", not face_cascade.empty())

# %% Code cell 6
def extract_face_rois(frame, roi_size=36):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.3,
        minNeighbors=5
    )

    if len(faces) == 0:
        return None

    x, y, w, h = max(faces, key=lambda b: b[2] * b[3])

    forehead = frame[
        y:int(y + 0.25*h),
        x + int(0.3*w):x + int(0.7*w)
    ]

    left_cheek = frame[
        y + int(0.4*h):y + int(0.7*h),
        x + int(0.1*w):x + int(0.4*w)
    ]

    right_cheek = frame[
        y + int(0.4*h):y + int(0.7*h),
        x + int(0.6*w):x + int(0.9*w)
    ]

    try:
        forehead = cv2.resize(forehead, (roi_size, roi_size))
        left_cheek = cv2.resize(left_cheek, (roi_size, roi_size))
        right_cheek = cv2.resize(right_cheek, (roi_size, roi_size))
    except:
        return None

    return np.concatenate([forehead, left_cheek, right_cheek], axis=2)

# %% Code cell 7
sample_subject = TRAIN_SUBJECTS[0]
print("Sample subject:", sample_subject)

# %% Code cell 8
subject_path = os.path.join(DATASET_PATH, sample_subject)
video_path = os.path.join(subject_path, "vid.avi")
gt_path = os.path.join(subject_path, "ground_truth.txt")

# Load BPM signal
gt = np.loadtxt(gt_path)
bpm_signal = gt[1]  # BPM row

print("Video path:", video_path)
print("BPM signal length:", len(bpm_signal))

# %% Code cell 9
cap = cv2.VideoCapture(video_path)

roi_frames = []
valid_indices = []

frame_idx = 0
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

for _ in tqdm(range(total_frames), desc="Extracting ROIs"):
    ret, frame = cap.read()
    if not ret:
        break

    roi = extract_face_rois(frame)

    if roi is not None:
        roi_frames.append(roi)
        valid_indices.append(frame_idx)

    frame_idx += 1

cap.release()

roi_frames = np.array(roi_frames)
aligned_bpm = bpm_signal[valid_indices]

print("ROI frames shape:", roi_frames.shape)
print("Aligned BPM shape:", aligned_bpm.shape)

# %% Code cell 10
WINDOW_SIZE = 150
STRIDE = 15

X_subject = []
y_subject = []

for start in range(0, len(roi_frames) - WINDOW_SIZE, STRIDE):
    end = start + WINDOW_SIZE

    X_subject.append(roi_frames[start:end])
    y_subject.append(aligned_bpm[start:end].mean())

X_subject = np.array(X_subject)
y_subject = np.array(y_subject)

print("X_subject shape:", X_subject.shape)
print("y_subject shape:", y_subject.shape)

# %% Code cell 11
WINDOW_SIZE = 150   # ~5 seconds
STRIDE = 15         # overlap
ROI_SIZE = 36

# %% Code cell 12
def process_subject_windows(subject_name):
    subject_path = os.path.join(DATASET_PATH, subject_name)
    video_path = os.path.join(subject_path, "vid.avi")
    gt_path = os.path.join(subject_path, "ground_truth.txt")

    # Load BPM
    gt = np.loadtxt(gt_path)
    bpm_signal = gt[1]

    cap = cv2.VideoCapture(video_path)

    roi_frames = []
    valid_indices = []

    frame_idx = 0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    for _ in range(total_frames):
        ret, frame = cap.read()
        if not ret:
            break

        roi = extract_face_rois(frame, ROI_SIZE)
        if roi is not None:
            roi_frames.append(roi)
            valid_indices.append(frame_idx)

        frame_idx += 1

    cap.release()

    roi_frames = np.array(roi_frames)
    aligned_bpm = bpm_signal[valid_indices]

    X, y = [], []

    for start in range(0, len(roi_frames) - WINDOW_SIZE, STRIDE):
        end = start + WINDOW_SIZE
        X.append(roi_frames[start:end])
        y.append(aligned_bpm[start:end].mean())

    return np.array(X), np.array(y)

# %% Code cell 13
X_train_all = []
y_train_all = []

for subject in tqdm(TRAIN_SUBJECTS, desc="Processing TRAIN subjects"):
    X_sub, y_sub = process_subject_windows(subject)

    if len(X_sub) == 0:
        print(f"Skipping {subject} (no valid windows)")
        continue

    X_train_all.append(X_sub)
    y_train_all.append(y_sub)

X_train_all = np.concatenate(X_train_all, axis=0)
y_train_all = np.concatenate(y_train_all, axis=0)

print("Training dataset created")
print("X_train shape:", X_train_all.shape)
print("y_train shape:", y_train_all.shape)

# %% Code cell 14
X_test_all = []
y_test_all = []

for subject in tqdm(TEST_SUBJECTS, desc="Processing TEST subjects"):
    X_sub, y_sub = process_subject_windows(subject)

    if len(X_sub) == 0:
        print(f"Skipping {subject} (no valid windows)")
        continue

    X_test_all.append(X_sub)
    y_test_all.append(y_sub)

X_test_all = np.concatenate(X_test_all, axis=0)
y_test_all = np.concatenate(y_test_all, axis=0)

print("Test dataset created")
print("X_test shape:", X_test_all.shape)
print("y_test shape:", y_test_all.shape)

# %% Code cell 15
save_path = OUTPUT_PATH

np.savez_compressed(
    os.path.join(save_path, "rppg_train_data.npz"),
    X=X_train_all,
    y=y_train_all
)

np.savez_compressed(
    os.path.join(save_path, "rppg_test_data.npz"),
    X=X_test_all,
    y=y_test_all
)

print("Datasets saved successfully in", save_path)

# %% Code cell 16
import os

print(f"Files in {OUTPUT_PATH}:")
for f in os.listdir(OUTPUT_PATH):
    print(" -", f)

# %% Code cell 17
import numpy as np

train_data = np.load(os.path.join(OUTPUT_PATH, "rppg_train_data.npz"), mmap_mode="r")
test_data  = np.load(os.path.join(OUTPUT_PATH, "rppg_test_data.npz"), mmap_mode="r")

X_train = train_data["X"]   # memory-mapped, not fully loaded
y_train = train_data["y"]

X_test  = test_data["X"]
y_test  = test_data["y"]

print("Loaded with memory mapping")
print("Train samples:", X_train.shape[0])
print("Test samples:", X_test.shape[0])

# %% Code cell 18
def normalize_batch(X):
    X = X.astype("float32") / 255.0
    mean = X.mean(axis=1, keepdims=True)
    std  = X.std(axis=1, keepdims=True) + 1e-6
    return (X - mean) / std

# %% Code cell 19
def normalize_windows(X):
    X_norm = np.empty_like(X)
    for i in range(len(X)):
        mean = X[i].mean(axis=0, keepdims=True)
        std  = X[i].std(axis=0, keepdims=True) + 1e-6
        X_norm[i] = (X[i] - mean) / std
    return X_norm

X_train = normalize_windows(X_train)
X_test  = normalize_windows(X_test)

# %% Code cell 20
import tensorflow as tf

BATCH_SIZE = 4

def train_generator():
    idx = np.arange(len(X_train))
    while True:
        np.random.shuffle(idx)
        for i in range(0, len(idx), BATCH_SIZE):
            batch_idx = idx[i:i+BATCH_SIZE]
            X_batch = normalize_batch(X_train[batch_idx])
            y_batch = y_train[batch_idx]
            yield X_batch, y_batch

def test_generator():
    for i in range(0, len(X_test), BATCH_SIZE):
        X_batch = normalize_batch(X_test[i:i+BATCH_SIZE])
        y_batch = y_test[i:i+BATCH_SIZE]
        yield X_batch, y_batch

# %% Code cell 21
import tensorflow as tf
from tensorflow.keras.layers import (
    Input, TimeDistributed, Conv2D, MaxPooling2D,
    BatchNormalization, Flatten, LSTM, Dense, Dropout
)
from tensorflow.keras.models import Model

input_layer = Input(shape=(150, 36, 36, 9))

x = TimeDistributed(Conv2D(32, (3,3), padding="same", activation="relu"))(input_layer)
x = TimeDistributed(BatchNormalization())(x)
x = TimeDistributed(MaxPooling2D((2,2)))(x)

x = TimeDistributed(Conv2D(64, (3,3), padding="same", activation="relu"))(x)
x = TimeDistributed(BatchNormalization())(x)
x = TimeDistributed(MaxPooling2D((2,2)))(x)

x = TimeDistributed(Conv2D(128, (3,3), padding="same", activation="relu"))(x)
x = TimeDistributed(MaxPooling2D((2,2)))(x)

x = TimeDistributed(Flatten())(x)

x = LSTM(128)(x)
x = Dropout(0.5)(x)

output = Dense(1, activation="linear")(x)

model = Model(inputs=input_layer, outputs=output)

model.compile(
    optimizer="adam",
    loss="mse",
    metrics=["mae"]
)

model.summary()

# %% Code cell 22
print("Train samples:", len(X_train))
print("Test samples:", len(X_test))

# %% Code cell 23
steps_per_epoch = len(X_train) // BATCH_SIZE
val_steps = len(X_test) // BATCH_SIZE

history = model.fit(
    train_generator(),
    steps_per_epoch=steps_per_epoch,
    epochs=30,
    validation_data=test_generator(),
    validation_steps=val_steps,
    verbose=1
)

# %% Code cell 24
BATCH_SIZE = 4

def test_generator_only():
    for i in range(0, len(X_test), BATCH_SIZE):
        X_batch = X_test[i:i+BATCH_SIZE].astype("float32") / 255.0

        mean = X_batch.mean(axis=1, keepdims=True)
        std  = X_batch.std(axis=1, keepdims=True) + 1e-6
        X_batch = (X_batch - mean) / std

        yield (X_batch,)

# Predict
y_pred = model.predict(
    test_generator_only(),
    steps=len(X_test)//BATCH_SIZE,
    verbose=1
).flatten()

y_true = y_test[:len(y_pred)]

# %% [markdown] Cell 25
# MAE & RMSE

# %% Code cell 26
from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np

mae = mean_absolute_error(y_true, y_pred)
rmse = np.sqrt(mean_squared_error(y_true, y_pred))

print(f"Test MAE  (BPM): {mae:.2f}")
print(f"Test RMSE (BPM): {rmse:.2f}")

# %% [markdown] Cell 27
# Pearson Correlation (IMPORTANT)

# %% Code cell 28
import numpy as np

print("y_true stats:")
print(" min:", np.min(y_true))
print(" max:", np.max(y_true))
print(" std:", np.std(y_true))

print("\ny_pred stats:")
print(" min:", np.min(y_pred))
print(" max:", np.max(y_pred))
print(" std:", np.std(y_pred))

# %% [markdown] Cell 29
# Ground Truth vs Prediction****

# %% Code cell 30
import matplotlib.pyplot as plt

plt.figure(figsize=(6,6))
plt.scatter(y_true, y_pred, alpha=0.5)
plt.plot([y_true.min(), y_true.max()],
         [y_true.min(), y_true.max()], 'r--')
plt.xlabel("Ground Truth BPM")
plt.ylabel("Predicted BPM")
plt.title("GT vs Predicted BPM (Test Set)")
plt.grid(True)
plt.show()

# %% [markdown] Cell 31
# **Error distribution**

# %% Code cell 32
errors = y_pred - y_true

plt.figure(figsize=(6,4))
plt.hist(errors, bins=30)
plt.xlabel("Prediction Error (BPM)")
plt.ylabel("Count")
plt.title("Error Distribution on Test Set")
plt.grid(True)
plt.show()

# %% Code cell 33
model_path = os.path.join(OUTPUT_PATH, "final_rppg_cnn_lstm_model.h5")
model.save(model_path)

print("Model saved at:", model_path)

# %% Code cell 34
# NOTE: no ModelCheckpoint callback is used above, so this file is only
# created if you add one; the trained model is the file saved in cell 33.
best_model_path = os.path.join(OUTPUT_PATH, "best_rppg_model1.h5")
print("Best model saved at:", best_model_path)
