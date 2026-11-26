"""
Shared configuration for the CNN-ViT Alzheimer's Disease Detection System.

The class order below is the order of the trained model's output layer
(alphabetical, as produced by the training pipeline). Do not reorder it:
index i of the model's Softmax output is CLASS_NAMES[i].
"""

import os

# ---- Classes (index = model output position) ----
CLASS_NAMES = [
    "MildDemented",
    "ModerateDemented",
    "NonDemented",
    "VeryMildDemented",
]
CLASS_LABELS = {
    "MildDemented": "Mild Demented",
    "ModerateDemented": "Moderate Demented",
    "NonDemented": "Non-Demented",
    "VeryMildDemented": "Very Mild Demented",
}
CLASS_DESCRIPTIONS = {
    "NonDemented": "No dementia-related structural patterns were detected in this scan.",
    "VeryMildDemented": "Very early structural changes consistent with very mild dementia were detected.",
    "MildDemented": "Structural changes consistent with mild dementia were detected.",
    "ModerateDemented": "Pronounced structural changes consistent with moderate dementia were detected.",
}
# Clinical order of the stages (used for display and error analysis)
STAGE_ORDER = ["NonDemented", "VeryMildDemented", "MildDemented", "ModerateDemented"]
NUM_CLASSES = len(CLASS_NAMES)

# ---- Image / data ----
IMG_SIZE = 224
INPUT_SHAPE = (IMG_SIZE, IMG_SIZE, 3)
TEST_SPLIT = 0.30          # 70:30 train/test (objective ii)
VAL_SPLIT_OF_TRAIN = 0.10  # validation carved out of the 70% training portion
RANDOM_SEED = 42

# ---- CNN-ViT hyperparameters (match the trained model) ----
PROJECTION_DIM = 128
NUM_TRANSFORMER_LAYERS = 4
NUM_HEADS = 4
TRANSFORMER_MLP_UNITS = [256, 128]
DROPOUT_RATE = 0.1
# Scratch backbone (compact CNN) settings
SCRATCH_FILTERS = [32, 64, 128]
SCRATCH_PATCH_SIZE = 2

# ---- Training ----
BATCH_SIZE = 32
EPOCHS = 25
LEARNING_RATE = 1e-4
EARLY_STOPPING_PATIENCE = 6

# ---- Paths ----
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
SPLITS_DIR = os.path.join(PROJECT_ROOT, "splits")

MODEL_TYPES = {
    "cnn_vit": "Proposed CNN-ViT (pretrained ResNet50V2 backbone)",
    "cnn_vit_scratch": "Proposed CNN-ViT (compact CNN trained from scratch)",
    "existing": "Existing system: Enhanced Inception V3 (Cui et al., 2019)",
}
MODEL_FILES = {
    "cnn_vit": "cnn_vit_alzheimer.keras",
    "cnn_vit_scratch": "cnn_vit_scratch.keras",
    "existing": "existing_enhanced_inception.keras",
}

# Where the trained model is published (GitHub release asset); see scripts/download_model.py
MODEL_RELEASE_REPO = os.environ.get("MODEL_RELEASE_REPO", "")
MODEL_RELEASE_TAG = os.environ.get("MODEL_RELEASE_TAG", "model-v1")


def model_path(model_type):
    return os.path.join(MODELS_DIR, MODEL_FILES[model_type])


def metrics_path(model_type):
    return os.path.join(RESULTS_DIR, f"metrics_{model_type}.json")
