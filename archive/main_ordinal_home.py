# Archived alternate copy of the 128 px ordinal experiment. It uses the
# same checkpoint directory as the active script, models_ordinal/.

"""Experimental ordinal age-group classifier (Option A: 0-14, 15-25, 26-39, 40-59, 60+).

Keep main_new_groups.py and models_new_groups/ unchanged.
The CNN predicts four binary age thresholds: age_group > 0, > 1, > 2, > 3.
Final class = number of thresholds with predicted probability >= 0.5.
This is an ordinal-threshold baseline, not a guaranteed performance improvement.
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

tf.keras.utils.set_random_seed(42)

CLASS_NAMES = ["0-14", "15-25", "26-39", "40-59", "60+"]
IMG_SIZE = (128, 128)
BATCH_SIZE = 32
NUM_CLASSES = len(CLASS_NAMES)
NUM_THRESHOLDS = NUM_CLASSES - 1
MODELS_DIR = Path("models_ordinal")
MODELS_DIR.mkdir(exist_ok=True)


def get_age_group(age):
    if age <= 14:
        return 0
    if age <= 25:
        return 1
    if age <= 39:
        return 2
    if age <= 59:
        return 3
    return 4


def get_original_age_group(age):
    """Use old group labels only for the split, matching main_new_groups.py."""
    if age <= 12:
        return 0
    if age <= 19:
        return 1
    if age <= 39:
        return 2
    if age <= 59:
        return 3
    return 4


def labels_from_paths(paths):
    return np.asarray(
        [get_age_group(int(Path(p).name.split("_")[0])) for p in paths],
        dtype=np.int32,
    )


def encode_ordinal(labels):
    """Class 0 -> [0,0,0,0], class 2 -> [1,1,0,0], class 4 -> [1,1,1,1]."""
    labels = np.asarray(labels, dtype=np.int32)
    return (labels[:, None] > np.arange(NUM_THRESHOLDS)).astype(np.float32)


def decode_ordinal(probabilities):
    """Count yes answers for the 4 ordered age thresholds."""
    return np.sum(np.asarray(probabilities) >= 0.5, axis=1).astype(np.int32)


def load_image(path, ordinal_target, sample_weight):
    image = tf.io.read_file(path)
    image = tf.image.decode_jpeg(image, channels=3)
    image = tf.image.resize(image, IMG_SIZE) / 255.0
    return image, ordinal_target, sample_weight


def make_dataset(paths, labels, class_weights, training=False):
    targets = encode_ordinal(labels)
    weights = np.asarray([class_weights[int(y)] for y in labels], dtype=np.float32)
    dataset = tf.data.Dataset.from_tensor_slices((np.asarray(paths), targets, weights))
    if training:
        dataset = dataset.shuffle(buffer_size=1000, seed=42)
    dataset = dataset.map(load_image, num_parallel_calls=tf.data.AUTOTUNE)
    return dataset.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)


def build_model():
    """Same EfficientNetB0 image features as Option A, but four sigmoid outputs."""
    base_model = tf.keras.applications.EfficientNetB0(
        input_shape=(*IMG_SIZE, 3), include_top=False, weights="imagenet"
    )
    base_model.trainable = False
    return tf.keras.Sequential([
        tf.keras.Input(shape=(*IMG_SIZE, 3)),
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.Rescaling(255.0),  # EfficientNet has its own internal preprocessing
        base_model,
        tf.keras.layers.GlobalAveragePooling2D(),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dense(NUM_THRESHOLDS, activation="sigmoid"),
    ])


def fine_tune_last_20(model):
    candidates = [
        layer for layer in model.layers
        if isinstance(layer, tf.keras.Model) and "efficientnet" in layer.name.lower()
    ]
    if len(candidates) != 1:
        raise SystemExit("Saved model must contain one EfficientNetB0 base model.")
    base_model = candidates[0]
    base_model.trainable = True
    for layer in base_model.layers[:-40]:
        layer.trainable = False
    for layer in base_model.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False
    print("Fine-tuning the eligible final 20 EfficientNetB0 layers; BatchNorm stays frozen.")


class ValMacroF1(tf.keras.callbacks.Callback):
    def __init__(self, dataset, true_labels):
        super().__init__()
        self.dataset = dataset
        self.true_labels = np.asarray(true_labels)

    def on_epoch_end(self, epoch, logs=None):
        probabilities = self.model.predict(self.dataset, verbose=0)
        predictions = decode_ordinal(probabilities)
        score = f1_score(
            self.true_labels, predictions,
            labels=range(NUM_CLASSES), average="macro", zero_division=0,
        )
        if logs is not None:
            logs["val_macro_f1"] = score
        print(f" - val_macro_f1: {score:.4f}")


def select_saved_model():
    files = sorted(MODELS_DIR.glob("*.keras"))
    if not files:
        raise SystemExit("No ordinal .keras models exist yet. Train a new one first.")
    for i, f in enumerate(files, 1):
        print(f"{i}. {f.name}")
    try:
        choice = int(input("Choose a model number: ").strip())
    except ValueError:
        raise SystemExit("Enter a valid model number.")
    if not 1 <= choice <= len(files):
        raise SystemExit("Invalid model number.")
    model = tf.keras.models.load_model(files[choice - 1], compile=False)
    if model.output_shape[-1] != NUM_THRESHOLDS:
        raise SystemExit("That is not a four-threshold ordinal model.")
    print("Loaded:", files[choice - 1].name)
    return model


def analyse_results(predictions, labels, paths):
    errors = np.abs(predictions - labels)
    wrong = errors[errors > 0]
    print("\n--- AGE GROUP ERROR ANALYSIS ---")
    print(f"Exact group accuracy: {np.mean(errors == 0):.2%}")
    print(f"Within one group: {np.mean(errors <= 1):.2%}")
    print(f"Adjacent among mistakes: {np.mean(wrong == 1) if len(wrong) else 0:.2%}")

    true_ages = np.array([int(Path(p).name.split("_")[0]) for p in paths])
    distances = np.min(np.abs(true_ages[:, None] - np.array([15, 26, 40, 60])), axis=1)
    near = distances <= 2
    far = ~near
    print("\n--- BOUNDARY ANALYSIS ---")
    print("Images near boundaries:", np.sum(near))
    print("Images away from boundaries:", np.sum(far))
    if near.any():
        print(f"Accuracy near boundaries: {np.mean(errors[near] == 0):.2%}")
    if far.any():
        print(f"Accuracy away from boundaries: {np.mean(errors[far] == 0):.2%}")


def main():
    with open("data_files/final_clean_images.json", "r", encoding="utf-8") as file:
        clean_paths = json.load(file)
    original_labels = [
        get_original_age_group(int(Path(p).name.split("_")[0])) for p in clean_paths
    ]
    # Stratify by the original age groups to reproduce the project's shared split.
    train_paths, temp_paths, _, temp_original_labels = train_test_split(
        clean_paths, original_labels, test_size=0.30,
        stratify=original_labels, random_state=42,
    )
    val_paths, test_paths, _, _ = train_test_split(
        temp_paths, temp_original_labels, test_size=0.50,
        stratify=temp_original_labels, random_state=42,
    )
    # Apply the revised boundaries after the split so membership stays comparable.
    train_labels = labels_from_paths(train_paths)
    val_labels = labels_from_paths(val_paths)
    test_labels = labels_from_paths(test_paths)

    classes = np.unique(train_labels)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=train_labels)
    class_weights = {int(cls): float(w) for cls, w in zip(classes, weights)}
    # Class weights become sample weights inside the dataset; model.fit(class_weight=...)
    # is intentionally NOT used for the four-dimensional ordinal targets.
    train_dataset = make_dataset(train_paths, train_labels, class_weights, training=True)
    unit_weights = {int(c): 1.0 for c in range(NUM_CLASSES)}
    val_dataset = make_dataset(val_paths, val_labels, unit_weights)
    test_dataset = make_dataset(test_paths, test_labels, unit_weights)

    print("\nOrdinal age-group experiment (EfficientNetB0)")
    print("Training:", len(train_paths), "Validation:", len(val_paths), "Testing:", len(test_paths))
    print("1. Train NEW ordinal model (frozen EfficientNetB0)")
    print("2. Fine-tune SAVED ordinal model (last 20 eligible CNN layers)")
    print("3. Validate SAVED ordinal model")
    print("4. Final TEST SAVED ordinal model")
    mode = input("Choose 1, 2, 3 or 4: ").strip()
    if mode not in ("1", "2", "3", "4"):
        raise SystemExit("Invalid option.")
    if mode == "4" and input("Type TEST to confirm: ").strip() != "TEST":
        raise SystemExit("Test evaluation cancelled.")

    if mode == "1":
        model = build_model()
        learning_rate = 0.001
        print("Training ordinal classifier head with frozen EfficientNetB0.")
    else:
        model = select_saved_model()
        if mode == "2":
            fine_tune_last_20(model)
            learning_rate = 0.00001

    if mode in ("1", "2"):
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
            loss=tf.keras.losses.BinaryCrossentropy(),
        )
        macro_callback = ValMacroF1(val_dataset, val_labels)
        stop_callback = tf.keras.callbacks.EarlyStopping(
            monitor="val_macro_f1", mode="max", patience=4,
            restore_best_weights=True,
        )
        model.fit(
            train_dataset, validation_data=val_dataset,
            epochs=10, callbacks=[macro_callback, stop_callback],
        )
        name = input("Enter NEW ordinal model name (without .keras): ").strip()
        if not name or Path(name).name != name or name in (".", "..") or name.endswith(".keras") or "/" in name or "\\" in name:
            raise SystemExit("Use a simple filename without .keras or slashes.")
        path = MODELS_DIR / f"{name}.keras"
        if path.exists():
            print("That filename already exists. Model not saved.")
        else:
            model.save(path)
            print("Saved:", path)

    if mode == "4":
        eval_dataset, eval_labels, eval_paths = test_dataset, test_labels, test_paths
        print("\nEvaluating FINAL TEST set")
    else:
        eval_dataset, eval_labels, eval_paths = val_dataset, val_labels, val_paths
        print("\nEvaluating VALIDATION set")

    probabilities = model.predict(eval_dataset)
    predictions = decode_ordinal(probabilities)
    print("\nClassification report:")
    print(classification_report(
        eval_labels, predictions, labels=range(NUM_CLASSES),
        target_names=CLASS_NAMES, zero_division=0,
    ))
    print("Macro F1:", round(f1_score(eval_labels, predictions,
        labels=range(NUM_CLASSES), average="macro", zero_division=0), 4))
    print("Balanced accuracy:", round(balanced_accuracy_score(eval_labels, predictions), 4))
    analyse_results(predictions, eval_labels, eval_paths)
    cm = confusion_matrix(eval_labels, predictions, labels=range(NUM_CLASSES))
    print("Confusion matrix:\n", cm)
    ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=CLASS_NAMES).plot(cmap="Blues")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()