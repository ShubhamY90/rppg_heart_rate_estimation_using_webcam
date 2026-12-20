import os
import sys

import numpy as np
from scipy.signal import resample
from tensorflow.keras.models import load_model

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from rppg_paths import LSTM_MODEL_PATH, require_file


class LSTMPredictor:
    """
    Wrapper around the trained (Bi)LSTM in models/bilstm/rppg_lstm_model.keras.

    The window length is read from the model's input shape, so the network
    always receives what it was trained on (the Trial-2 BiLSTM was trained on
    300-sample windows = 10 s at 30 fps). If the model accepts any length,
    the original 150-sample window is used.
    """

    TRAIN_FPS = 30.0       # sampling rate of the training windows
    DEFAULT_WINDOW = 150   # previous behaviour, used for variable-length models

    def __init__(self, model_path=None):

        model_path = model_path or LSTM_MODEL_PATH
        require_file(model_path, "LSTM model (rppg_lstm_model.keras)")

        self.model = load_model(model_path)

        shape = self.model.input_shape
        if isinstance(shape, list):
            shape = shape[0]
        self.window = (int(shape[1]) if shape[1] is not None
                       else self.DEFAULT_WINDOW)

    def predict(self, signal, fps=None):
        """
        signal : 1-D rPPG signal (most recent sample last)
        fps    : sampling rate of `signal`. When given, the last
                 window/TRAIN_FPS seconds are taken and resampled to the
                 model's window, matching the training data.
        """
        signal = np.asarray(signal, dtype=np.float64).ravel()

        if fps:
            n_src = max(2, int(round(self.window / self.TRAIN_FPS * fps)))
            signal = signal[-n_src:]
        else:
            # match typical rPPG LSTM window
            signal = signal[-self.window:]

        if len(signal) != self.window:
            signal = resample(signal, self.window)

        # normalize
        signal = (signal - np.mean(signal)) / (np.std(signal) + 1e-6)

        signal = signal.reshape(1, self.window, 1)

        bpm = self.model.predict(signal, verbose=0)

        return float(bpm[0][0])
