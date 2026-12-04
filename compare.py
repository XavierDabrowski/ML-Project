# Compare fixed softmax and ordinal models on the same validation images.
# Run from the project root with: python compare.py

"""Paired bootstrap comparison of the two best Option A models on validation images.

Run from the ML-Project root: python compare_ordinal_bootstrap.py
Does NOT train models and never reads the test dataset's images.
"""

import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import train_test_split


SEED = 42
BOOTSTRAP_SAMPLES = 2000
IMG_SIZE = (128, 128)
BATCH_SIZE = 32
NUM_CLASSES = 5
BASELINE_PATH = Path("models_new_groups/age_group_option_a_v2.keras")
ORDINAL_PATH = Path("models_ordinal/age_group_ordinal_v3.keras")
IMAGE_LIST_PATH = Path("data_files/final_clean_images.json")


def original_group(age):
    if age <= 12:
        return 0
    if age <= 19:
        return 1
    if age <= 39:
        return 2
    if age <= 59:
        return 3
    return 4


def new_group(age):
    if age <= 14:
        return 0
    if age <= 25:
        return 1
    if age <= 39:
        return 2
    if age <= 59:
        return 3
    return 4


def load_image(path):
    contents = tf.io.read_file(path)
    image = tf.image.decode_jpeg(contents, channels=3)
    return tf.image.resize(image, IMG_SIZE) / 255.0


def make_validation_dataset(paths):
    ds = tf.data.Dataset.from_tensor_slices(np.asarray(paths, dtype=str))
    ds = ds.map(load_image, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)


def scores(y, preds):
    return {
        "accuracy": accuracy_score(y, preds),
        "macro_f1": f1_score(y, preds, labels=range(NUM_CLASSES), average="macro", zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(y, preds),
        "within_one": np.mean(np.abs(y - preds) <= 1),
    }


def main():
    for filepath in (BASELINE_PATH, ORDINAL_PATH, IMAGE_LIST_PATH):
        if not filepath.is_file():
            raise SystemExit(f"Missing file: {filepath}. Run this from the ML-Project folder.")

    with IMAGE_LIST_PATH.open("r", encoding="utf-8") as fh:
        paths = json.load(fh)
    old_labels = [original_group(int(Path(p).name.split("_")[0])) for p in paths]

    # Exactly the same two-stage split as main_new_groups.py and main_ordinal.py.
    _, temp_paths, _, temp_old_labels = train_test_split(
        paths, old_labels, test_size=0.30, stratify=old_labels, random_state=SEED
    )
    val_paths, _, _, _ = train_test_split(
        temp_paths, temp_old_labels, test_size=0.50,
        stratify=temp_old_labels, random_state=SEED
    )
    y_true = np.asarray([new_group(int(Path(p).name.split("_")[0])) for p in val_paths], dtype=np.int32)
    missing = [p for p in val_paths if not Path(p).is_file()]
    if missing:
        raise SystemExit(
            f"{len(missing)} validation image paths do not exist. First missing: {missing[0]}\n"
            "Fix dataset paths before running this comparison."
        )
    print(f"Validation images only: {len(val_paths)} (test set not evaluated)")
    ds = make_validation_dataset(val_paths)

    print("\nLoading baseline EfficientNetB0 v2...")
    baseline = tf.keras.models.load_model(BASELINE_PATH, compile=False)
    if baseline.output_shape[-1] != NUM_CLASSES:
        raise SystemExit("Baseline checkpoint does not have five softmax outputs.")
    baseline_probs = baseline.predict(ds, verbose=1)
    baseline_pred = np.argmax(baseline_probs, axis=1).astype(np.int32)
    del baseline, baseline_probs
    tf.keras.backend.clear_session()

    print("\nLoading ordinal EfficientNetB0 v2...")
    ordinal = tf.keras.models.load_model(ORDINAL_PATH, compile=False)
    if ordinal.output_shape[-1] != NUM_CLASSES - 1:
        raise SystemExit("Ordinal checkpoint does not have four threshold outputs.")
    ordinal_probs = ordinal.predict(ds, verbose=1)
    ordinal_pred = (ordinal_probs >= 0.5).sum(axis=1).astype(np.int32)
    del ordinal, ordinal_probs
    tf.keras.backend.clear_session()

    before = scores(y_true, baseline_pred)
    after = scores(y_true, ordinal_pred)
    print("\nMetric                    Baseline       Ordinal       Difference")
    print("-" * 68)
    for metric in before:
        print(f"{metric:24} {before[metric]:10.4f}    {after[metric]:10.4f}     {after[metric] - before[metric]:+.4f}")

    print(f"\nRunning {BOOTSTRAP_SAMPLES:,} paired bootstrap resamples on the same images...")
    rng = np.random.default_rng(SEED)
    n = len(y_true)
    # Store the ordinal-minus-softmax score for each paired resample.
    differences = {metric: np.empty(BOOTSTRAP_SAMPLES) for metric in before}
    for i in range(BOOTSTRAP_SAMPLES):
        idx = rng.integers(0, n, size=n)  # SAME indices for BOTH models
        base_sample = scores(y_true[idx], baseline_pred[idx])
        ord_sample = scores(y_true[idx], ordinal_pred[idx])
        for metric in differences:
            differences[metric][i] = ord_sample[metric] - base_sample[metric]

    print("\nPaired bootstrap 95% percentile intervals (ordinal minus baseline):")
    for metric, delta in differences.items():
        low, high = np.percentile(delta, [2.5, 97.5])
        print(f"  {metric:20} observed {after[metric] - before[metric]:+.4f} | 95% CI [{low:+.4f}, {high:+.4f}]")
    print("\nInterpretation: If a 95% interval includes zero, this comparison does not\n"
          "clearly establish which model is better on that metric. Even if it\n"
          "excludes zero, this only measures uncertainty for these two trained\n"
          "checkpoints on the validation dataset, not across training seeds.\n"
          "Keep the test set untouched until a final model is selected.")


if __name__ == "__main__":
    main()

