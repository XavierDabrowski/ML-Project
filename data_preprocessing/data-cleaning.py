from pathlib import Path
import hashlib
import json

dataset_path = Path("dataset/UTKFace")
images = list(dataset_path.glob("*.jpg"))
print("Total images:", len(images))

def get_img_hash (image_path):
    with open(image_path, "rb") as file:
        return hashlib.sha256(file.read()).hexdigest()

hash_groups = {}
for image in images:
    image_hash = get_img_hash(image)
    hash_groups.setdefault(image_hash, []).append(image)

print("Unique hashes:", len(hash_groups))

conflicting_groups = []
conflicting_hashes = set()

for image_hash, group in hash_groups.items():
    if len(group) > 1:
        ages = set()

        for image in group:
            age = image.name.split("_")[0]
            ages.add(age)

    if len(ages) > 1:
        conflicting_groups.append(group)
        conflicting_hashes.add(image_hash)

print("Conflicting groups:", len(conflicting_groups))

total_conflicting_images = 0
