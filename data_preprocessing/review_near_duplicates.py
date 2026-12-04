# Show candidate image pairs side by side for manual review. Save each
# keyboard decision to data_files/review_decisions.json so the review can resume.

import json
from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image


# ==============================================
# 1. FILE PATHS
# ==============================================

matches_file = Path("data_files/potential_matches.json")
hashes_file = Path("data_files/perceptual_hashes.json")
decisions_file = Path("data_files/review_decisions.json")


# ==============================================
# 2. LOAD POTENTIAL MATCHES AND IMAGE HASHES
# ==============================================

with open(matches_file, "r") as file:
    potential_matches = json.load(file)

with open(hashes_file, "r") as file:
    loaded_hashes = json.load(file)


# Reverse the dictionary:
# hash -> list of image paths
hash_to_images = {}

for image_path, hash_string in loaded_hashes.items():
    hash_to_images.setdefault(hash_string, []).append(image_path)


# ==============================================
# 3. LOAD PREVIOUS REVIEW DECISIONS
# ==============================================

try:
    with open(decisions_file, "r") as file:
        review_decisions = json.load(file)
except FileNotFoundError:
    review_decisions = {}


def save_decisions():
    """Save decisions to JSON."""
    with open(decisions_file, "w") as file:
        json.dump(review_decisions, file, indent=4)


# ==============================================
# 4. FIND THE FIRST UNREVIEWED PAIR
# ==============================================

current_index = 0

while (
    current_index < len(potential_matches)
    and str(current_index + 1) in review_decisions
):
    current_index += 1


# ==============================================
# 5. CREATE THE IMAGE WINDOW
# ==============================================

fig, axes = plt.subplots(1, 2, figsize=(10, 5))


def display_pair():
    """Display the currently selected image pair."""

    if current_index >= len(potential_matches):
        axes[0].clear()
        axes[1].clear()
        fig.suptitle("All candidate pairs reviewed!")
        fig.canvas.draw_idle()
        return

    hash1, hash2, distance = potential_matches[current_index]

    # Each hash may correspond to several image paths.
    # For now, display the first image for each hash.
    image1 = hash_to_images[hash1][0]
    image2 = hash_to_images[hash2][0]

    # Clear previous images before showing the next pair.
    axes[0].clear()
    axes[1].clear()

    with Image.open(image1) as img:
        axes[0].imshow(img.copy())

    with Image.open(image2) as img:
        axes[1].imshow(img.copy())

    axes[0].set_title(Path(image1).name)
    axes[1].set_title(Path(image2).name)

    axes[0].axis("off")
    axes[1].axis("off")

    pair_number = current_index + 1

    fig.suptitle(
        f"Pair {pair_number}/{len(potential_matches)} "
        f"| pHash distance: {distance}\n"
        "I = Identical | D = Different | U = Unsure | B = Back | Q = Quit"
    )

    fig.tight_layout()
    fig.canvas.draw_idle()


# ==============================================
# 6. HANDLE KEYBOARD INPUT
# ==============================================

def on_key(event):
    global current_index

    if event.key is None:
        return

    key = event.key.lower()

    # Quit the review window.
    if key == "q":
        save_decisions()
        plt.close(fig)
        return

    # Go back to the previous pair.
    if key == "b":
        if current_index > 0:
            current_index -= 1
            display_pair()
        return

    # Ignore keys that are not valid decisions.
    if key not in ["i", "d", "u"]:
        return

    if current_index >= len(potential_matches):
        return

    # Record the decision using the pair number.
    pair_number = str(current_index + 1)
    review_decisions[pair_number] = key

    # Save immediately so progress isn't lost.
    save_decisions()

    print(f"Saved pair {pair_number}: {key}")

    # Move forward to the next unreviewed pair.
    current_index += 1

    while (
        current_index < len(potential_matches)
        and str(current_index + 1) in review_decisions
    ):
        current_index += 1

    display_pair()


# ==============================================
# 7. START THE REVIEW
# ==============================================

fig.canvas.mpl_connect("key_press_event", on_key)

display_pair()

plt.show()



