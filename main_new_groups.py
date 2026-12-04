# Train or evaluate a five-class softmax model using the revised Option A age
# boundaries. Checkpoints are stored in models_new_groups/.

# ==========================================
# AGE-GROUP CLASSIFIER — OPTION A
# Groups: 0–14, 15–25, 26–39, 40–59, 60+
# ==========================================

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

# Reproducible dataset split and random operations (where supported).
tf.keras.utils.set_random_seed(42)

CLASS_NAMES = ["0-14", "15-25", "26-39", "40-59", "60+"]
IMG_SIZE = (128, 128)
BATCH_SIZE = 32

# Keep new-group models separate from your original models.
MODELS_DIR = Path("models_new_groups")
MODELS_DIR.mkdir(exist_ok=True)


# ==========================================
# 1. AGE-GROUP LABELS (OPTION A)
# ==========================================

def get_age_group(age):
    if 0 <= age <= 14:
        return 0
    elif 15 <= age <= 25:
        return 1
    elif 26 <= age <= 39:
        return 2
    elif 40 <= age <= 59:
        return 3
    else:
        return 4


# ==========================================
# 2. LOAD CLEANED IMAGE PATHS AND AGES
# ==========================================

with open("data_files/final_clean_images.json", "r", encoding="utf-8") as file:
    clean_paths = json.load(file)

labels = []
for image_path in clean_paths:
    filename = Path(image_path).name
    age = int(filename.split("_")[0])
    labels.append(get_age_group(age))

print("Total images:", len(clean_paths))
for group, name in enumerate(CLASS_NAMES):
    print(f"Group {group} ({name}): {labels.count(group)} images")


# ==========================================
# 3. CHOOSE MODE
# ==========================================

print("\n1. Train a model (EfficientNetB0 or MobileNetV2)")
print("2. Load and validate a new-groups model")
print("3. Test a new-groups model (final evaluation only)")
mode = input("Choose 1, 2 or 3: ").strip()

if mode not in ("1", "2", "3"):
    raise SystemExit("Invalid option.")

training_type = None
if mode == "1":
    print("\n1. Train a NEW EfficientNetB0 (frozen base)")
    print("2. Fine-tune a SAVED EfficientNetB0")
    print("3. Train a NEW MobileNetV2 (frozen base)")
    print("4. Fine-tune a SAVED MobileNetV2")
    training_type = input("Choose 1, 2, 3 or 4: ").strip()
    if training_type not in ("1", "2", "3", "4"):
        raise SystemExit("Invalid training choice.")

if mode == "3":
    confirmation = input("Type TEST to confirm final test evaluation: ").strip()
    if confirmation != "TEST":
        raise SystemExit("Test evaluation cancelled.")

# Validation, testing, and fine-tuning all load an existing Option A model.
if mode in ("2", "3") or (mode == "1" and training_type in ("2", "4")):
    saved_models = sorted(MODELS_DIR.glob("*.keras"))
    if not saved_models:
        raise SystemExit("No new-groups models saved yet. Train one first.")

    for number, path in enumerate(saved_models, start=1):
        print(f"{number}. {path.name}")

    try:
        choice = int(input("Choose a model number: "))
    except ValueError:
        raise SystemExit("Enter a valid model number.")

    if not 1 <= choice <= len(saved_models):
        raise SystemExit("Invalid model number.")

    selected_model = saved_models[choice - 1]
    print("Loading:", selected_model.name)
    model = tf.keras.models.load_model(selected_model)
    print("Model loaded successfully!")


# ==========================================
# 4. SPLIT THE DATASET
# ==========================================

# IMPORTANT: Split using the ORIGINAL labels to preserve the same image
# membership as v9. If we stratified on new labels, the random split could
# assign different photos to training/validation/testing even with seed 42.
def get_original_age_group(age):
    if age <= 12:
        return 0
    elif age <= 19:
        return 1
    elif age <= 39:
        return 2
    elif age <= 59:
        return 3
    return 4


original_labels = [
    get_original_age_group(int(Path(path).name.split("_")[0]))
    for path in clean_paths
]

train_paths, temp_paths, _, temp_original_labels = train_test_split(
    clean_paths,
    original_labels,
    test_size=0.30,
    stratify=original_labels,
    random_state=42,
)

val_paths, test_paths, _, _ = train_test_split(
    temp_paths,
    temp_original_labels,
    test_size=0.50,
    stratify=temp_original_labels,
    random_state=42,
)

# Now relabel the SAME split images using Option A age boundaries.
def labels_from_paths(paths):
    return [get_age_group(int(Path(path).name.split("_")[0])) for path in paths]


train_labels = labels_from_paths(train_paths)
val_labels = labels_from_paths(val_paths)
test_labels = labels_from_paths(test_paths)

# We keep all images in the training split: NO undersampling.
train_labels = np.asarray(train_labels)

print("\nTraining:", len(train_paths))
print("Validation:", len(val_paths))
print("Testing:", len(test_paths))
print("Training age groups:", np.bincount(train_labels, minlength=5))

# Recalculate class weights using the FULL training set.
classes = np.unique(train_labels)
weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=train_labels,
)
class_weight_dict = {
    int(group): float(weight)
    for group, weight in zip(classes, weights)
}
print("Class weights:", class_weight_dict)


# ==========================================
# 5. IMAGE PREPROCESSING
# ==========================================

def load_image(path, label):
    image = tf.io.read_file(path)
    image = tf.image.decode_jpeg(image, channels=3)
    image = tf.image.resize(image, IMG_SIZE)
    image = image / 255.0  # Dataset pixels: 0–1
    return image, label


def make_dataset(paths, labels, training=False):
    dataset = tf.data.Dataset.from_tensor_slices((paths, labels))
    dataset = dataset.map(load_image, num_parallel_calls=tf.data.AUTOTUNE)

    if training:
        dataset = dataset.shuffle(buffer_size=1000, seed=42)

    return dataset.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)


train_dataset = make_dataset(train_paths, train_labels, training=True)
val_dataset = make_dataset(val_paths, val_labels)
test_dataset = make_dataset(test_paths, test_labels)


# ==========================================
# 6. BUILD A FRESH EFFICIENTNETB0
# ==========================================

def build_efficientnet_model():
    base_model = tf.keras.applications.EfficientNetB0(
        input_shape=(128, 128, 3),
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False

    model = tf.keras.Sequential([
        tf.keras.Input(shape=(128, 128, 3)),
        tf.keras.layers.RandomFlip("horizontal"),
        # Keras EfficientNetB0 expects 0–255 inputs; its own
        # preprocessing is built into the pretrained network.
        tf.keras.layers.Rescaling(255.0),
        base_model,
        tf.keras.layers.GlobalAveragePooling2D(),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dense(5, activation="softmax"),
    ])
    return model


def build_mobilenet_model():
    # Start with ImageNet weights, not weights from the old age groups.
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(128, 128, 3),
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False

    model = tf.keras.Sequential([
        tf.keras.Input(shape=(128, 128, 3)),
        tf.keras.layers.RandomFlip("horizontal"),
        # Dataset values are 0–1. MobileNetV2 expects -1 to +1.
        tf.keras.layers.Rescaling(2.0, offset=-1.0),
        base_model,
        tf.keras.layers.GlobalAveragePooling2D(),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dense(5, activation="softmax"),
    ])
    return model


# ==========================================
# 7. VALIDATION MACRO F1 AFTER EACH EPOCH
# ==========================================

class ValMacroF1(tf.keras.callbacks.Callback):
    def __init__(self, dataset, true_labels):
        super().__init__()
        self.dataset = dataset
        self.true_labels = np.asarray(true_labels)

    def on_epoch_end(self, epoch, logs=None):
        probabilities = self.model.predict(self.dataset, verbose=0)
        predicted_labels = np.argmax(probabilities, axis=1)
        score = f1_score(
            self.true_labels,
            predicted_labels,
            labels=range(5),
            average="macro",
            zero_division=0,
        )
        if logs is not None:
            logs["val_macro_f1"] = score
        print(f" - val_macro_f1: {score:.4f}")


# ==========================================
# 8. TRAIN (OPTION 1)
# ==========================================

if mode == "1":
    if training_type == "1":
        # Fresh EfficientNetB0: train the new classifier head only.
        model = build_efficientnet_model()
        learning_rate = 0.001
        print("Training a NEW EfficientNetB0 with frozen feature extractor.")

    elif training_type == "3":
        # Fresh MobileNetV2: train the new classifier head only.
        model = build_mobilenet_model()
        learning_rate = 0.001
        print("Training a NEW MobileNetV2 with frozen feature extractor.")

    else:
        # Fine-tune the saved architecture chosen in the training menu.
        expected_name = "efficientnet" if training_type == "2" else "mobilenet"
        candidates = [
            layer for layer in model.layers
            if isinstance(layer, tf.keras.Model)
            and expected_name in layer.name.lower()
        ]
        if len(candidates) != 1:
            raise SystemExit(
                f"Expected a saved {expected_name} model. "
                "Select a checkpoint with the matching architecture."
            )

        base_model = candidates[0]
        print("Fine-tuning feature extractor:", base_model.name)
        base_model.trainable = True

        # Fine-tune only the last 20 layers of the pretrained CNN.
        for layer in base_model.layers[:-20]:
            layer.trainable = False

        # Freeze BatchNormalization layers throughout the pretrained CNN.
        for layer in base_model.layers:
            if isinstance(layer, tf.keras.layers.BatchNormalization):
                layer.trainable = False

        learning_rate = 0.00001

    # Recompile after changing which layers are trainable.
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    macro_f1_callback = ValMacroF1(val_dataset, val_labels)
    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_macro_f1",
        mode="max",
        patience=4,
        restore_best_weights=True,
    )

    model.fit(
        train_dataset,
        validation_data=val_dataset,
        class_weight=class_weight_dict,
        epochs=10,
        callbacks=[macro_f1_callback, early_stopping],
    )

    name = input("Enter a NEW model name (without .keras): ").strip()
    if (
        not name
        or name in (".", "..")
        or Path(name).name != name
        or name.endswith(".keras")
        or "/" in name
        or "\\" in name
    ):
        raise SystemExit("Enter a simple filename without .keras or slashes.")

    save_path = MODELS_DIR / f"{name}.keras"
    if save_path.exists():
        print("That filename already exists. Model not saved.")
    else:
        model.save(save_path)
        print("Saved:", save_path)


# ==========================================
# 9. VALIDATION / TEST EVALUATION
# ==========================================

if mode == "3":
    evaluation_dataset = test_dataset
    evaluation_labels = test_labels
    print("\nEvaluating FINAL TEST set")
else:
    evaluation_dataset = val_dataset
    evaluation_labels = val_labels
    print("\nEvaluating VALIDATION set")

probabilities = model.predict(evaluation_dataset)
predicted_labels = np.argmax(probabilities, axis=1)
y_true = np.asarray(evaluation_labels)

# ==========================================
# EXTRA: AGE CLASSIFICATION ERROR ANALYSIS
# ==========================================

# How far away are incorrect predictions?
errors = np.abs(predicted_labels - y_true)

accuracy = np.mean(errors == 0)
within_one = np.mean(errors <= 1)

wrong = errors[errors > 0]

if len(wrong) > 0:
    adjacent_errors = np.mean(wrong == 1)
else:
    adjacent_errors = 0.0

print("\n--- AGE GROUP ERROR ANALYSIS ---")
print(f"Exact group accuracy: {accuracy:.2%}")
print(f"Within one age group: {within_one:.2%}")
print(f"Adjacent among mistakes: {adjacent_errors:.2%}")

# ==========================================
# EXTRA: AGE BOUNDARY ANALYSIS
# ==========================================

if mode == "3":
    evaluation_paths = test_paths
else:
    evaluation_paths = val_paths

true_ages = np.array([
    int(Path(path).name.split("_")[0])
    for path in evaluation_paths
])

# Boundaries between our five age groups.
boundaries = np.array([15, 26, 40, 60])

# Distance to the nearest boundary.
distance_to_boundary = np.min(
    np.abs(true_ages[:, None] - boundaries),
    axis=1
)

# People within 2 years of a boundary.
near_boundary = distance_to_boundary <= 2

# Everyone else.
far_boundary = distance_to_boundary > 2

print("\n--- BOUNDARY ANALYSIS ---")

print("Images near boundaries:", np.sum(near_boundary))
print("Images away from boundaries:", np.sum(far_boundary))

if np.any(near_boundary):
    print(
        "Accuracy near boundaries:",
        f"{np.mean(errors[near_boundary] == 0):.2%}"
    )

if np.any(far_boundary):
    print(
        "Accuracy away from boundaries:",
        f"{np.mean(errors[far_boundary] == 0):.2%}"
    )

print("\nClassification report:")
print(classification_report(
    y_true,
    predicted_labels,
    labels=range(5),
    target_names=CLASS_NAMES,
    zero_division=0,
))

print("Macro F1:", round(f1_score(y_true, predicted_labels, labels=range(5), average="macro", zero_division=0), 4))
print("Balanced accuracy:", round(balanced_accuracy_score(y_true, predicted_labels), 4))

cm = confusion_matrix(y_true, predicted_labels, labels=range(5))
print("Confusion matrix:\n", cm)

ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=CLASS_NAMES,
).plot(cmap="Blues")
plt.tight_layout()
plt.show()
