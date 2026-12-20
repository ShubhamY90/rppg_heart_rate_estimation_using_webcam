import os
import sys

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "src", "rppg"))
from rppg_paths import load_face_landmarker_bytes

# Load Face Landmarker model (models/mediapipe/face_landmarker.task,
# downloaded automatically if missing)
base_options = python.BaseOptions(
    model_asset_buffer=load_face_landmarker_bytes()
)
options = vision.FaceLandmarkerOptions(
    base_options=base_options,
    output_face_blendshapes=False,
    output_facial_transformation_matrixes=False,
    num_faces=1
)
detector = vision.FaceLandmarker.create_from_options(options)

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = detector.detect(mp_image)

    if result.face_landmarks:
        lm = result.face_landmarks[0]

        # Forehead landmarks (indices work here too)
        ids = [10, 338, 297, 332]
        xs = [int(lm[i].x * w) for i in ids]
        ys = [int(lm[i].y * h) for i in ids]

        x1, x2 = min(xs), max(xs)
        y1, y2 = min(ys), max(ys)

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)

    cv2.imshow("Live ROI (MediaPipe Tasks)", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
