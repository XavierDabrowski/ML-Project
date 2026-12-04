# Train and validate the earlier 128 px CNN with three convolution and pooling
# stages. The fresh training branch saves models/age_group_cnn_v5.keras.


# ==========================================
# 1. IMPORT LIBRARIES
# ==========================================

# Allows us to load the cleaned image paths
# from the JSON file.
import json

import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

# Makes it easier to work with filenames and paths.
from pathlib import Path


# ==========================================
# 2. DEFINE OUR AGE GROUPS
# ==========================================

# This function takes an age and returns
# the corresponding age-group label.
#
# Group 0: 0-12 years
# Group 1: 13-19 years
# Group 2: 20-39 years
# Group 3: 40-59 years
# Group 4: 60+ years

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
# 3. LOAD THE CLEANED IMAGE PATHS
# ==========================================

# Open the JSON file created during data cleaning.
# "r" means read mode.
with open("data_files/final_clean_images.json", "r") as file:

    # Convert the JSON data into a Python list.
    # Each item is a string containing an image path.
    clean_paths = json.load(file)


# ==========================================
# 4. EXTRACT AGES AND CREATE LABELS
# ==========================================

# Create an empty list to store the age-group
# label corresponding to each image.
labels = []

# Loop through all the cleaned image paths.
for image_path in clean_paths:

    # Extract only the filename from the full path.
    #
    # Example:
    # dataset/UTKFace/25_0_1_photo.jpg
    # becomes:
    # 25_0_1_photo.jpg
    filename = Path(image_path).name

    # UTKFace filenames begin with the person's age.
    #
    # split("_") separates the filename into parts.
    # [0] selects the first part containing the age.
    # int() converts that text into an integer.
    age = int(filename.split("_")[0])

    # Convert the exact age into one of our
    # five age-group labels.
    age_group = get_age_group(age)

    # Add the label to our labels list.
    labels.append(age_group)


# ==========================================
# 5. CHECK OUR RESULTS
# ==========================================

# Check that every image has a corresponding label.
print("Total images:", len(clean_paths))
print("Total labels:", len(labels))

# Count how many images belong to each age group.
for group in range(5):
    print(f"Age group {group}: {labels.count(group)} images")


# ==========================================
# RESULT
# ==========================================
#
# clean_paths contains the image file locations.
#
# labels contains the corresponding age-group
# labels as integers from 0 to 4.
#
# IMPORTANT:
# The order of both lists must remain the same.
#
# Example:
# clean_paths[0] corresponds to labels[0].
# clean_paths[1] corresponds to labels[1].
#
# We will use these two lists when creating our
# training, validation and testing datasets.
#
# This code does NOT load image pixel data yet.
# It only prepares the paths and labels.
# ==========================================

# ==========================================
# 6. SPLIT THE DATASET
# ==========================================

MODELS_DIR = Path("models")
MODELS_DIR.mkdir(exist_ok=True)

print("1. Train a new model")
print("2. Load an existing model")
mode = input("Choose 1 or 2: ")

if mode == "2":
    saved_models = list(MODELS_DIR.glob("*.keras"))

    for index, model_path in enumerate(saved_models, start=1):
        print(f"{index}. {model_path.name}")

    choice = input("Choose a model number: ")
    selected_model = saved_models[int(choice) - 1]
    print("Selected model:", selected_model.name)

    model = tf.keras.models.load_model(selected_model)
    print("Selected model selected successfully!")

train_paths, temp_paths, train_labels, temp_labels = train_test_split(
    clean_paths,
    labels,
    test_size=0.30,
    stratify=labels,
    random_state=42
)

val_paths, test_paths, val_labels, test_labels = train_test_split(
    temp_paths,
    temp_labels,
    test_size=0.50,
    stratify=temp_labels,
    random_state=42
)

print("Training:", len(train_paths))
print("Validation:", len(val_paths))
print("Testing:", len(test_paths))


class_weights = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(train_labels),
    y=train_labels
)

class_weight_dict = {}
for group, weight in enumerate(class_weights):
    class_weight_dict[group] = float(weight)

print("Class weights:", class_weight_dict)

# ==========================================
# 7. IMAGE PREPROCESSING
# ==========================================



IMG_SIZE = (128, 128)

def load_image(path, label):
    image = tf.io.read_file(path)
    image = tf.image.decode_jpeg(image, channels=3)
    image = tf.image.resize(image, IMG_SIZE)
    image = image / 255.0

    return image, label

train_dataset = tf.data.Dataset.from_tensor_slices((train_paths, train_labels))
train_dataset = train_dataset.map(load_image, num_parallel_calls=tf.data.AUTOTUNE)
train_dataset = train_dataset.shuffle(buffer_size=1000)
train_dataset = train_dataset.batch(32)
train_dataset = train_dataset.prefetch(tf.data.AUTOTUNE)

val_dataset = tf.data.Dataset.from_tensor_slices((val_paths, val_labels))
val_dataset = val_dataset.map(load_image, num_parallel_calls=tf.data.AUTOTUNE)
val_dataset = val_dataset.batch(32)
val_dataset = val_dataset.prefetch(tf.data.AUTOTUNE)

test_dataset = tf.data.Dataset.from_tensor_slices((test_paths, test_labels))
test_dataset = test_dataset.map(load_image, num_parallel_calls=tf.data.AUTOTUNE)
test_dataset = test_dataset.batch(32)
test_dataset = test_dataset.prefetch(tf.data.AUTOTUNE)

for images, batch_labels in train_dataset.take(1):
    print("Images:", images.shape)
    print("Labels:", batch_labels.shape)


#CNN

if mode == "1":
    data_augmentation = tf.keras.Sequential()
    data_augmentation.add(tf.keras.layers.RandomFlip("horizontal"))

    model = tf.keras.Sequential() # empty neural network
    model.add(tf.keras.layers.Input(shape=(128, 128, 3)))
    model.add(data_augmentation)
    model.add(tf.keras.layers.Conv2D(
        filters=32,
        kernel_size=(3, 3),
        activation="relu",
        padding="same"
    ))
    model.add(tf.keras.layers.MaxPooling2D(2, 2))

    model.add(tf.keras.layers.Conv2D(
        filters=64,
        kernel_size=(3, 3),
        activation="relu",
        padding="same"
    ))
    model.add(tf.keras.layers.MaxPooling2D(2, 2))

    model.add(tf.keras.layers.Conv2D(
        filters=128,
        kernel_size=(3, 3),
        activation="relu",
        padding="same"
    ))
    model.add(tf.keras.layers.MaxPooling2D(2, 2))

    model.add(tf.keras.layers.GlobalAveragePooling2D())

    model.add(tf.keras.layers.Dense(
        units=64,
        activation="relu"
    ))

    model.add(tf.keras.layers.Dense(
        units=5,
        activation="softmax"
    ))

    model.summary()


    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    # Stop training if validation loss stops improving
    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True
    )


    history = model.fit(
        train_dataset,
        validation_data=val_dataset,
        class_weight=class_weight_dict,
        epochs=10,
        callbacks=[early_stopping]
    )
    model.save("models/age_group_cnn_v5.keras")

predictions = model.predict(val_dataset)
print(predictions.shape)
predicted_labels = np.argmax(predictions, axis=1)

for group in range(5):
    count = np.sum(predicted_labels == group)
    print(f"Age group {group}: {count} predictions")

print(classification_report(
    val_labels,
    predicted_labels,
    labels=[0, 1, 2, 3, 4],
    target_names=["0-12", "13-19", "20-39", "40-59", "60+"],
    zero_division=0
))

cm = confusion_matrix(val_labels, predicted_labels)
print(cm)

import matplotlib.pyplot as plt

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["0-12", "13-19", "20-39", "40-59", "60+"]
)

display.plot(cmap="Blues")
plt.show()
