# Train, fine-tune, or evaluate CNNs using the original five UTKFace age groups.
# Checkpoints are stored in models/.

# ==========================================
# 1. IMPORT LIBRARIES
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

# Improves reproducibility (some operations can still be nondeterministic).
tf.keras.utils.set_random_seed(42)


# ==========================================
# 2. DEFINE AGE GROUPS
# ==========================================

CLASS_NAMES = ["0-12", "13-19", "20-39", "40-59", "60+"]
IMG_SIZE = (128, 128)
BATCH_SIZE = 32
MODELS_DIR = Path("models")
MODELS_DIR.mkdir(exist_ok=True)


def get_age_group(age):
    if 0 <= age <= 12:
        return 0
    elif 13 <= age <= 19:
        return 1
    elif 20 <= age <= 39:
        return 2
    elif 40 <= age <= 59:
        return 3
    else:
        return 4


# ==========================================
# 3. LOAD CLEANED IMAGE PATHS AND LABELS
# ==========================================

with open("data_files/final_clean_images.json", "r", encoding="utf-8") as file:
    clean_paths = json.load(file)

labels = []
for image_path in clean_paths:
    filename = Path(image_path).name
    age = int(filename.split("_")[0])
    labels.append(get_age_group(age))

print("Total images:", len(clean_paths))
print("Total labels:", len(labels))
for group, name in enumerate(CLASS_NAMES):
    print(f"Age group {group} ({name}): {labels.count(group)} images")


# ==========================================
# 4. CHOOSE MODE AND LOAD A SAVED MODEL
# ==========================================

print("\n1. Train a model")
print("2. Load and validate a model")
print("3. Test a model (final evaluation only)")
mode = input("Choose 1, 2 or 3: ").strip()

if mode not in ("1", "2", "3"):
    raise SystemExit("Invalid mode.")

model_type = None
if mode == "1":
    print("\nWhich model do you want to train?")
    print("1. Continue training a saved MobileNetV2")
    print("2. Train a NEW EfficientNetB0")
    print("3. Fine-tune a saved EfficientNetB0")
    model_type = input("Choose 1, 2 or 3: ").strip()
    if model_type not in ("1", "2", "3"):
        raise SystemExit("Invalid model type.")

if mode == "3":
    confirmation = input("Type TEST to confirm final test evaluation: ").strip()
    if confirmation != "TEST":
        raise SystemExit("Test evaluation cancelled.")

# Option 1 -> NEW EfficientNetB0 builds a model instead of loading one.
# Other training choices and evaluation choices load saved models.
if mode in ("2", "3") or (mode == "1" and model_type in ("1", "3")):
    saved_models = sorted(MODELS_DIR.glob("*.keras"))
    if not saved_models:
        raise SystemExit("No saved .keras models found in the models folder.")

    print("\nSaved models:")
    for index, model_path in enumerate(saved_models, start=1):
        print(f"{index}. {model_path.name}")

    try:
        choice = int(input("Choose a model number: ").strip())
    except ValueError:
        raise SystemExit("Please enter a valid model number.")
    if not 1 <= choice <= len(saved_models):
        raise SystemExit("Invalid model number.")

    selected_model = saved_models[choice - 1]
    print("Selected model:", selected_model.name)
    model = tf.keras.models.load_model(selected_model)
    print("Model loaded successfully!")

# ==========================================
# 5. SPLIT THE DATASET
# ==========================================

# Keep the same two-stage stratified split used for v9.
train_paths, temp_paths, train_labels, temp_labels = train_test_split(
    clean_paths,
    labels,
    test_size=0.30,
    stratify=labels,
    random_state=42,
)

val_paths, test_paths, val_labels, test_labels = train_test_split(
    temp_paths,
    temp_labels,
    test_size=0.50,
    stratify=temp_labels,
    random_state=42,
)

# Undersample only the training portion of group 2 (20-39).
# Do not alter the validation or test datasets.
rng = np.random.default_rng(42)
train_labels_array = np.array(train_labels)

group_2_indices = np.where(train_labels_array == 2)[0]
keep_group_2 = rng.choice(group_2_indices, size=3500, replace=False)
other_indices = np.where(train_labels_array != 2)[0]
keep_indices = np.concatenate([other_indices, keep_group_2])
rng.shuffle(keep_indices)

train_paths = np.array(train_paths)[keep_indices]
train_labels = train_labels_array[keep_indices]

print("\nTraining:", len(train_paths))
print("Validation:", len(val_paths))
print("Testing:", len(test_paths))
print("Training age groups:", np.bincount(train_labels, minlength=5))

# Weights are needed only for training; calculate them from training labels.
classes = np.unique(train_labels)
class_weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=train_labels,
)
class_weight_dict = {
    int(group): float(weight)
    for group, weight in zip(classes, class_weights)
}
print("Class weights:", class_weight_dict)


# ==========================================
# 6. IMAGE PREPROCESSING (MATCHES ORIGINAL V9)
# ==========================================


def load_image(path, label):
    image = tf.io.read_file(path)
    image = tf.image.decode_jpeg(image, channels=3)
    image = tf.image.resize(image, IMG_SIZE)
    image = image / 255.0
    return image, label


def make_ds(paths, labels, training=False):
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    ds = ds.map(load_image, num_parallel_calls=tf.data.AUTOTUNE)

    if training:
        ds = ds.shuffle(buffer_size=1000, seed=42)

    ds = ds.batch(BATCH_SIZE)
    ds = ds.prefetch(tf.data.AUTOTUNE)
    return ds


train_dataset = make_ds(train_paths, train_labels, training=True)
val_dataset = make_ds(val_paths, val_labels)
test_dataset = make_ds(test_paths, test_labels)

for images, batch_labels in train_dataset.take(1):
    print("Images:", images.shape)
    print("Labels:", batch_labels.shape)
    print("Pixel range:", float(tf.reduce_min(images)), "to", float(tf.reduce_max(images)))


# ==========================================
# 7. VALIDATION MACRO F1 CALLBACK
# ==========================================

class ValMacroF1(tf.keras.callbacks.Callback):
    """Compute macro F1 on the unchanged validation set each epoch."""

    def __init__(self, dataset, true_labels):
        super().__init__()
        self.dataset = dataset
        self.true_labels = np.asarray(true_labels)

    def on_epoch_end(self, epoch, logs=None):
        predictions = self.model.predict(self.dataset, verbose=0)
        predicted_labels = np.argmax(predictions, axis=1)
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
# 8. MODEL BUILDER AND TRAINING (MODE 1)
# ==========================================


def build_efficientnet_model():
    # Keras EfficientNetB0 expects pixel values in 0-255 and contains
    # its own built-in preprocessing. Our dataset outputs 0-1,
    # so we multiply by 255 before passing images to EfficientNetB0.
    base_model = tf.keras.applications.EfficientNetB0(
        input_shape=(128, 128, 3),
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False

    model = tf.keras.Sequential([
        tf.keras.Input(shape=(128, 128, 3)),
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.Rescaling(255.0),
        base_model,
        tf.keras.layers.GlobalAveragePooling2D(),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dense(5, activation="softmax"),
    ])
    return model


def find_base_model(model, architecture):
    # Prevent accidentally fine-tuning the wrong architecture.
    candidates = [
        layer for layer in model.layers
        if isinstance(layer, tf.keras.Model)
        and architecture in layer.name.lower()
    ]
    if len(candidates) != 1:
        raise SystemExit(
            f"Expected one nested {architecture} feature extractor. "
            "Please select a checkpoint of the correct architecture."
        )
    return candidates[0]


if mode == "1":
    if model_type == "1":
        # Continue from a saved MobileNetV2 checkpoint.
        base_model = find_base_model(model, "mobilenetv2")
        base_model.trainable = True
        for layer in base_model.layers[:-20]:
            layer.trainable = False
        for layer in base_model.layers:
            if isinstance(layer, tf.keras.layers.BatchNormalization):
                layer.trainable = False
        learning_rate = 0.00001
        print("Fine-tuning MobileNetV2:", base_model.name)

    elif model_type == "2":
        # Build a fresh EfficientNetB0 with ImageNet pretrained weights.
        # Only the new classifier layers are trainable at first.
        model = build_efficientnet_model()
        learning_rate = 0.001
        print("Training new EfficientNetB0 classification head")

    elif model_type == "3":
        # Continue from an EfficientNetB0 checkpoint, e.g. v15.
        base_model = find_base_model(model, "efficientnetb0")
        base_model.trainable = True
        for layer in base_model.layers[:-20]:
            layer.trainable = False
        for layer in base_model.layers:
            if isinstance(layer, tf.keras.layers.BatchNormalization):
                layer.trainable = False
        learning_rate = 0.00001
        print("Fine-tuning EfficientNetB0:", base_model.name)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    # Compute validation macro F1 before EarlyStopping reads the value.
    macro_f1_callback = ValMacroF1(val_dataset, val_labels)
    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_macro_f1",
        mode="max",
        patience=4,
        restore_best_weights=True,
    )

    history = model.fit(
        train_dataset,
        validation_data=val_dataset,
        class_weight=class_weight_dict,
        epochs=10,
        callbacks=[macro_f1_callback, early_stopping],
    )

    new_model_name = input("Enter a name for the new model (without .keras): ").strip()
    if (not new_model_name or Path(new_model_name).name != new_model_name
            or "\\" in new_model_name or new_model_name.endswith(".keras")
            or new_model_name in (".", "..")):
        raise SystemExit("Enter a simple nonempty filename without .keras or path separators.")

    new_model_path = MODELS_DIR / f"{new_model_name}.keras"
    if new_model_path.exists():
        print("A model with that name already exists. Not saving.")
    else:
        model.save(new_model_path)
        print("Model saved:", new_model_path)

# ==========================================
# 9. EVALUATE ON VALIDATION OR FINAL TEST SET
# ==========================================

if mode == "3":
    evaluation_dataset = test_dataset
    evaluation_labels = test_labels
    print("\nEVALUATING ON TEST SET")
else:
    evaluation_dataset = val_dataset
    evaluation_labels = val_labels
    print("\nEVALUATING ON VALIDATION SET")

predictions = model.predict(evaluation_dataset)
print("Prediction array shape:", predictions.shape)
predicted_labels = np.argmax(predictions, axis=1)

for group, name in enumerate(CLASS_NAMES):
    count = np.sum(predicted_labels == group)
    print(f"Age group {group} ({name}): {count} predictions")

y_true = np.asarray(evaluation_labels)
cm = confusion_matrix(y_true, predicted_labels, labels=range(5))

print("\nClassification report:")
print(
    classification_report(
        y_true,
        predicted_labels,
        labels=range(5),
        target_names=CLASS_NAMES,
        zero_division=0,
    )
)

per_class_recall = np.divide(
    cm.diagonal(),
    cm.sum(axis=1),
    out=np.zeros(5, dtype=float),
    where=cm.sum(axis=1) != 0,
)
print("Per-class recall:", np.round(per_class_recall, 3))
print("Balanced accuracy:", round(balanced_accuracy_score(y_true, predicted_labels), 4))

dist = np.abs(y_true - predicted_labels)
print("Within-one-group accuracy:", round(float(np.mean(dist <= 1)), 4))
print("Mean group distance:", round(float(dist.mean()), 4))

# Bootstrap interval measures variation from sampling the evaluated images;
# it does not account for different training runs or dataset bias.
boot_rng = np.random.default_rng(0)
scores = []
for _ in range(1000):
    idx = boot_rng.integers(0, len(y_true), size=len(y_true))
    scores.append(
        f1_score(
            y_true[idx],
            predicted_labels[idx],
            labels=range(5),
            average="macro",
            zero_division=0,
        )
    )
print("Macro F1 95% bootstrap CI:", np.round(np.percentile(scores, [2.5, 97.5]), 3))

print("Confusion matrix:\n", cm)
ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=CLASS_NAMES).plot(cmap="Blues")
plt.show()
