"""
Loads the trained CNN-ViT model and its real evaluation results.

Nothing here is simulated: if models/cnn_vit_alzheimer.keras does not exist
(run `python scripts/download_model.py`) or TensorFlow is not installed, the app
reports that no model is deployed and refuses to classify scans.
"""

import json
import os
import sys
import threading

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from config import CLASS_NAMES, MODEL_TYPES, MODELS_DIR, metrics_path, model_path  # noqa: E402
from data.preprocessing import preprocess_image  # noqa: E402

DEPLOYED_MODEL = os.environ.get("DEPLOYED_MODEL", "cnn_vit")


class Predictor:
    def __init__(self, model_type=DEPLOYED_MODEL):
        self.model_type = model_type
        self._model = None
        self._error = None
        self._lock = threading.Lock()

    # ---- status -------------------------------------------------------
    @property
    def model_file(self):
        return model_path(self.model_type)

    def model_exists(self):
        return os.path.exists(self.model_file)

    def load(self):
        """Load the model once; returns True if ready."""
        if self._model is not None:
            return True
        if not self.model_exists():
            self._error = "No trained model found. Run: python scripts/download_model.py (or train.py)."
            return False
        with self._lock:
            if self._model is None:
                try:
                    from model import load_trained_model
                    self._model = load_trained_model(self.model_file)
                    self._error = None
                except Exception as exc:  # TensorFlow missing, corrupt file, ...
                    self._error = f"Model could not be loaded: {exc}"
                    return False
        return True

    @property
    def ready(self):
        return self._model is not None or self.load()

    @property
    def error(self):
        return self._error

    # ---- inference ----------------------------------------------------
    def predict(self, pil_image):
        if not self.ready:
            raise RuntimeError(self._error or "Model not available")
        x = preprocess_image(pil_image)[np.newaxis, ...].astype("float32") / 255.0
        probs = np.asarray(self._model.predict(x, verbose=0))[0]
        return {name: float(p) for name, p in zip(CLASS_NAMES, probs)}

    # ---- evaluation results ------------------------------------------
    def metrics(self, model_type=None):
        path = metrics_path(model_type or self.model_type)
        if not os.path.exists(path):
            return None
        with open(path) as fh:
            return json.load(fh)

    def meta(self):
        path = os.path.join(MODELS_DIR, f"{self.model_type}_meta.json")
        if not os.path.exists(path):
            return None
        with open(path) as fh:
            return json.load(fh)

    @property
    def model_name(self):
        return MODEL_TYPES.get(self.model_type, self.model_type)
