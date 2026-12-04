# Compare how four different sets of age boundaries distribute the cleaned
# images. Print the counts and show them together as a bar chart.

import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# 1. LOAD CLEANED IMAGES
# ==========================================

with open("data_files/final_clean_images.json", "r") as file:
    clean_paths = json.load(file)

# Extract exact ages from filenames
ages = []

for image_path in clean_paths:
    filename = Path(image_path).name
    age = int(filename.split("_")[0])
    ages.append(age)

ages = np.array(ages)


# ==========================================
# 2. DEFINE AGE GROUP OPTIONS
# ==========================================

groupings = {
    "Original": [(0, 12), (13, 19), (20, 39), (40, 59), (60, 120)],
    "Option A": [(0, 14), (15, 25), (26, 39), (40, 59), (60, 120)],
    "Option B": [(0, 12), (13, 24), (25, 39), (40, 59), (60, 120)],
    "Option C": [(0, 14), (15, 29), (30, 44), (45, 59), (60, 120)]
}


# ==========================================
# 3. COUNT IMAGES IN EACH GROUP
# ==========================================

all_counts = {}

for name, groups in groupings.items():

    print(f"\n{name}")

    counts = []

    for lower, upper in groups:
        count = np.sum((ages >= lower) & (ages <= upper))

        counts.append(count)

        print(f"Ages {lower}-{upper}: {count} images")

    # Save the counts so we can use them in the graph
    all_counts[name] = counts


# ==========================================
# 4. DISPLAY COMPARISON GRAPH
# ==========================================

group_labels = ["Group 0", "Group 1", "Group 2", "Group 3", "Group 4"]

x = np.arange(5)
width = 0.2

fig, ax = plt.subplots(figsize=(12, 6))

# Create four sets of bars
for i, (name, counts) in enumerate(all_counts.items()):

    positions = x + (i - 1.5) * width

    bars = ax.bar(
        positions,
        counts,
        width,
        label=name
    )

    # Display image counts above each bar
    ax.bar_label(
        bars,
        padding=3,
        fontsize=8,
        rotation=90
    )

ax.set_xlabel("Age Group")
ax.set_ylabel("Number of Images")
ax.set_title("Comparison of Age Group Distributions")

ax.set_xticks(x)
ax.set_xticklabels(group_labels)

ax.legend()

# Leave room for numbers above the bars
ax.set_ylim(0, max(max(c) for c in all_counts.values()) * 1.15)

plt.tight_layout()
plt.show()