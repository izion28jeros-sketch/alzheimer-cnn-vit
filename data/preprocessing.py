"""
Data loading and preprocessing (section 3.4.2 of the dissertation).

Steps:
  1. Collect every image under the dataset folder, whatever its layout.
     The Kaggle dataset ships as train/ and test/ folders, each holding one
     sub-folder per class; all images are pooled and re-split so that the
     70:30 ratio in objective (ii) is actually what is used.
  2. Remove exact duplicate files (same bytes) so that no image can appear
     in both the training and the test set.
  3. Stratified 70:30 train/test split; 10% of the training portion is held
     out as a validation set for early stopping.
  4. Each image is converted to greyscale, resized to 224 x 224 and stacked
     to 3 channels (224 x 224 x 3, uint8). Normalisation to [0, 1] and data
     augmentation happen inside the model (Rescaling / augmentation layers).

The split is saved to splits/split.json so that training and evaluation
always use exactly the same test images.
"""

import hashlib
import json
import os
import re
import sys

import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (  # noqa: E402
    CLASS_NAMES, IMG_SIZE, RANDOM_SEED, SPLITS_DIR, TEST_SPLIT, VAL_SPLIT_OF_TRAIN,
)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
_NORMALISED = {re.sub(r"[^a-z]", "", c.lower()): c for c in CLASS_NAMES}


def folder_to_class(folder_name):
    """Map folder names such as 'Very_Mild_Demented' or 'VeryMildDemented' to a class."""
    return _NORMALISED.get(re.sub(r"[^a-z]", "", folder_name.lower()))


def collect_images(data_dir):
    """Return a list of (path, class_index) for every labelled image under data_dir."""
    items = []
    for root, _dirs, files in os.walk(data_dir):
        cls = folder_to_class(os.path.basename(root))
        if cls is None:
            continue
        for f in sorted(files):
            if os.path.splitext(f)[1].lower() in IMAGE_EXTENSIONS:
                items.append((os.path.join(root, f), CLASS_NAMES.index(cls)))
    if not items:
        raise RuntimeError(
            f"No labelled images found under {data_dir}. Expected class folders named "
            f"like {CLASS_NAMES} (underscores/spaces are fine)."
        )
    return items


def deduplicate(items):
    seen, unique, dropped = set(), [], 0
    for path, label in items:
        with open(path, "rb") as fh:
            digest = hashlib.md5(fh.read()).hexdigest()
        if digest in seen:
            dropped += 1
            continue
        seen.add(digest)
        unique.append((path, label))
    return unique, dropped


def make_split(data_dir, save=True):
    """Create (or reuse) the stratified train/val/test split."""
    split_file = os.path.join(SPLITS_DIR, "split.json")
    items = collect_images(data_dir)
    items, dropped = deduplicate(items)
    paths = [p for p, _ in items]
    labels = [l for _, l in items]

    tr_p, te_p, tr_l, te_l = train_test_split(
        paths, labels, test_size=TEST_SPLIT, stratify=labels, random_state=RANDOM_SEED
    )
    tr_p, va_p, tr_l, va_l = train_test_split(
        tr_p, tr_l, test_size=VAL_SPLIT_OF_TRAIN, stratify=tr_l, random_state=RANDOM_SEED
    )
    split = {
        "data_dir": os.path.abspath(data_dir),
        "duplicates_removed": dropped,
        "train": list(zip(tr_p, tr_l)),
        "val": list(zip(va_p, va_l)),
        "test": list(zip(te_p, te_l)),
    }
    if save:
        os.makedirs(SPLITS_DIR, exist_ok=True)
        with open(split_file, "w") as fh:
            json.dump(split, fh)
    return split


def load_split():
    split_file = os.path.join(SPLITS_DIR, "split.json")
    if not os.path.exists(split_file):
        raise FileNotFoundError("splits/split.json not found - run train.py first.")
    with open(split_file) as fh:
        return json.load(fh)


def split_summary(split):
    """Counts per class for each partition (used for Table 4.4 in the thesis)."""
    summary = {}
    for part in ("train", "val", "test"):
        counts = [0] * len(CLASS_NAMES)
        for _p, l in split[part]:
            counts[l] += 1
        summary[part] = dict(zip(CLASS_NAMES, counts))
        summary[part]["total"] = sum(counts)
    return summary


def preprocess_image(image, img_size=IMG_SIZE):
    """PIL image or path -> uint8 array of shape (img_size, img_size, 3)."""
    if not isinstance(image, Image.Image):
        image = Image.open(image)
    image = image.convert("L").resize((img_size, img_size), Image.BILINEAR)
    arr = np.asarray(image, dtype=np.uint8)
    return np.stack([arr, arr, arr], axis=-1)


def load_arrays(pairs, preprocessor=None):
    """Load images as uint8 arrays.

    preprocessor: function(path) -> float array in [0, 1]. Default: 224 x 224 x 3 RGB.
    Arrays are stored as uint8 to save memory and converted to float per batch.
    """
    if preprocessor is None:
        first = preprocess_image(pairs[0][0])
        fn = preprocess_image
    else:
        fn = lambda p: np.round(preprocessor(p) * 255).astype(np.uint8)
        first = fn(pairs[0][0])
    x = np.zeros((len(pairs),) + first.shape, dtype=np.uint8)
    y = np.zeros((len(pairs),), dtype=np.int64)
    for i, (path, label) in enumerate(pairs):
        x[i] = fn(path)
        y[i] = label
    return x, y


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Create and summarise the 70:30 split")
    ap.add_argument("--data_dir", required=True)
    s = make_split(ap.parse_args().data_dir)
    print(json.dumps(split_summary(s), indent=2))
    print("Duplicates removed:", s["duplicates_removed"])
