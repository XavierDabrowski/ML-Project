# Resolve pairs marked identical in the manual review back to image paths
# and print them for inspection.

from pathlib import Path
import json

matches_file = Path("data_files/potential_matches.json")
hashes_file = Path("data_files/perceptual_hashes.json")
decisions_file = Path("data_files/review_decisions.json")

with open(matches_file, "r") as file:
    potential_matches = json.load(file)

with open(hashes_file, "r") as file:
    loaded_hashes = json.load(file)

with open(decisions_file, "r") as file:
    decisions = json.load(file)

#print(decisions)

print(len(potential_matches))
print(len(loaded_hashes))

# Reverse the saved mapping because each reviewed pair refers to hashes.
hash_to_images = {}

for image_path, hash_string in loaded_hashes.items():
    hash_to_images.setdefault(hash_string, []).append(image_path)

indentical_pairs = []
for count, decision_number in enumerate(decisions, start=1):
    #print(decision_number, ":", decisions[str(decision_number)])
    decision = decisions[str(decision_number)]
    if decision != "i":
        continue

    #print(decision_number, ":", decisions[str(decision_number)])
    # Review decision keys are one-based pair numbers. The JSON list is zero-based.
    pair = potential_matches[int(decision_number) - 1]
    #print(count, " ", pair)

    hash1, hash2, difference = pair

    path1 = hash_to_images[hash1]
    path2 = hash_to_images[hash2]
    indentical_pairs.append(( path1, path2 ))

print(indentical_pairs)
