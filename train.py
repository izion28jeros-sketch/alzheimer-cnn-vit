"""
Train a model on the Alzheimer's MRI dataset.

Usage:
  python train.py --data_dir /path/to/dataset --model cnn_vit           # proposed, pretrained ResNet50V2
  python train.py --data_dir /path/to/dataset --model cnn_vit_scratch   # proposed, trained from scratch
  python train.py --data_dir /path/to/dataset --model existing          # Cui et al. (2019) enhanced Inception V3

The first run creates splits/split.json: a stratified 70:30 train/test split,
with 10% of the training portion held out as a validation set. The test set is
never used during training (not even for early stopping or learning-rate
schedules). Later runs reuse the same split, so all models are compared on the
same test images.
"""

import argparse
import json
import os
import time
from datetime import datetime, timezone

import numpy as np

from config import (
    BATCH_SIZE, EARLY_STOPPING_PATIENCE, EPOCHS, LEARNING_RATE, MODEL_TYPES, MODELS_DIR, RESULTS_DIR,
    SPLITS_DIR, model_path,
)
from data.preprocessing import load_arrays, load_split, make_split, split_summary


def make_batches(x, y, batch_size, shuffle, augment):
    """Keras PyDataset that converts uint8 arrays to float32 [0, 1] batch by batch."""
    import keras

    class Batches(keras.utils.PyDataset):
        def __init__(self):
            super().__init__()
            self.order = np.arange(len(x))
            self.on_epoch_end()

        def __len__(self):
            return int(np.ceil(len(x) / batch_size))

        def on_epoch_end(self):
            if shuffle:
                np.random.shuffle(self.order)

        def __getitem__(self, i):
            idx = self.order[i * batch_size:(i + 1) * batch_size]
            xb = x[idx].astype("float32") / 255.0
            if augment:
                flip = np.random.rand(len(idx)) < 0.5
                xb[flip] = xb[flip, :, ::-1, :]                                  # horizontal flip
                xb = np.clip(xb * np.random.uniform(0.9, 1.1, (len(idx), 1, 1, 1)), 0, 1)  # brightness
            return xb, y[idx]

    return Batches()


def plot_history(history, model_type, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    epochs = range(1, len(history["loss"]) + 1)
    for ax, key, title in [(axes[0], "accuracy", "Accuracy"), (axes[1], "loss", "Loss")]:
        ax.plot(epochs, history[key], label="Training")
        ax.plot(epochs, history[f"val_{key}"], label="Validation")
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle(f"Training curves - {MODEL_TYPES[model_type]}")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True, help="Folder containing the class sub-folders")
    ap.add_argument("--model", default="cnn_vit", choices=list(MODEL_TYPES))
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--batch_size", type=int, default=BATCH_SIZE)
    ap.add_argument("--learning_rate", type=float, default=LEARNING_RATE)
    ap.add_argument("--resplit", action="store_true", help="Discard the saved split and make a new one")
    args = ap.parse_args()

    import keras
    from sklearn.utils.class_weight import compute_class_weight

    from model import build_model, input_preprocessor

    keras.utils.set_random_seed(42)
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(os.path.join(RESULTS_DIR, "figures"), exist_ok=True)

    if args.resplit or not os.path.exists(os.path.join(SPLITS_DIR, "split.json")):
        split = make_split(args.data_dir)
        print("Created new split.")
    else:
        split = load_split()
        print("Reusing existing split from splits/split.json.")
    summary = split_summary(split)
    print(json.dumps(summary, indent=2))

    print("Loading images...")
    pre = None if args.model != "existing" else input_preprocessor("existing")
    x_train, y_train = load_arrays(split["train"], pre)
    x_val, y_val = load_arrays(split["val"], pre)

    classes = np.unique(y_train)
    weights = compute_class_weight("balanced", classes=classes, y=y_train)
    class_weight = {int(c): float(w) for c, w in zip(classes, weights)}
    print("Class weights:", class_weight)

    model = build_model(args.model)
    model.compile(
        optimizer=keras.optimizers.Adam(args.learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.summary()

    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=EARLY_STOPPING_PATIENCE, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6),
    ]
    start = time.time()
    hist = model.fit(
        make_batches(x_train, y_train, args.batch_size, shuffle=True, augment=True),
        validation_data=make_batches(x_val, y_val, args.batch_size, shuffle=False, augment=False),
        epochs=args.epochs,
        class_weight=class_weight,
        callbacks=callbacks,
        verbose=2,
    )
    minutes = (time.time() - start) / 60

    model.save(model_path(args.model), include_optimizer=False)
    history = {k: [float(v) for v in vals] for k, vals in hist.history.items()}
    with open(os.path.join(RESULTS_DIR, f"history_{args.model}.json"), "w") as fh:
        json.dump(history, fh, indent=2)
    plot_history(history, args.model, os.path.join(RESULTS_DIR, "figures", f"training_curves_{args.model}.png"))

    meta = {
        "model_type": args.model,
        "model_name": MODEL_TYPES[args.model],
        "epochs_run": len(history["loss"]),
        "epochs_max": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "trainable_parameters": int(sum(np.prod(w.shape) for w in model.trainable_weights)),
        "training_time_minutes": round(minutes, 1),
        "split_summary": summary,
        "duplicates_removed": split.get("duplicates_removed", 0),
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    with open(os.path.join(MODELS_DIR, f"{args.model}_meta.json"), "w") as fh:
        json.dump(meta, fh, indent=2)
    print(f"\nSaved {model_path(args.model)} ({meta['epochs_run']} epochs, {meta['training_time_minutes']} min)")
    print(f"Next: python evaluate.py --model {args.model}")


if __name__ == "__main__":
    main()
