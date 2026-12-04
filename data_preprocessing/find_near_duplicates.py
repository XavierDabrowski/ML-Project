# Use a BK-tree to find nearby perceptual hashes by Hamming distance. Save
# candidate hash pairs in data_files/potential_matches.json for manual review.


# ==================================================
# 1. IMPORT LIBRARIES
# ==================================================


# Allows us to load and save JSON files.
import json


# Allows us to work with perceptual hashes.
import imagehash


# Provides the BK-tree data structure.
# A BK-tree helps us efficiently search for hashes
# that are close to each other.
import pybktree




# ==================================================
# 2. LOAD THE SAVED PERCEPTUAL HASHES
# ==================================================


# Open the JSON file created by near_duplicate_check.py.
with open("data_files/perceptual_hashes.json", "r") as file:


    # Load the JSON dictionary into Python.
    #
    # Key   = image path (string)
    # Value = perceptual hash (hexadecimal string)
    loaded_hashes = json.load(file)




# ==================================================
# 3. CONVERT HASH STRINGS INTO IMAGEHASH OBJECTS
# ==================================================


# Create an empty dictionary.
hashes = {}


# Loop through every saved image path and hash.
for image_path, hash_string in loaded_hashes.items():


    # JSON stores hashes as strings.
    #
    # hex_to_hash() converts each string back into
    # an ImageHash object so we can compare hashes.
    hashes[image_path] = imagehash.hex_to_hash(hash_string)


# NOTE:
# The 'hashes' dictionary is not used later in
# this script. It can be removed without changing
# the results, but we'll leave it here for now.




# ==================================================
# 4. CREATE A HASH DISTANCE FUNCTION
# ==================================================


# This function calculates the Hamming distance
# between two perceptual hashes.
def hash_distance(hash1, hash2):


    # ImageHash objects support subtraction.
    #
    # The result is the number of bits that differ
    # between the two hashes.
    return hash1 - hash2




# ==================================================
# 5. GROUP IMAGES THAT SHARE THE SAME PHASH
# ==================================================


# Create an empty dictionary.
#
# Key   = perceptual hash (string)
# Value = list of image paths with that hash
hash_to_images = {}


# Go through every image path and its saved hash.
for image_path, hash_string in loaded_hashes.items():


    # If this hash doesn't exist as a key,
    # setdefault() creates an empty list.
    #
    # append() adds the image path to that list.
    hash_to_images.setdefault(hash_string, []).append(image_path)


# Multiple images can share the exact same pHash.
#
# IMPORTANT:
# Matching pHashes do NOT guarantee the images
# are identical photographs.




# ==================================================
# 6. CREATE A LIST OF UNIQUE PERCEPTUAL HASHES
# ==================================================


# Create an empty list.
unique_hashes = []


# Loop through the dictionary keys.
# Each key is already unique.
for hash_string in hash_to_images:


    # Convert the hexadecimal string into
    # an ImageHash object.
    unique_hashes.append(imagehash.hex_to_hash(hash_string))


# This means the BK-tree stores each distinct
# perceptual hash only once.




# ==================================================
# 7. GIVE EACH UNIQUE HASH AN INDEX
# ==================================================


# Create an empty dictionary.
#
# Key   = perceptual hash string
# Value = its position in unique_hashes
hash_indices = {}


# enumerate() provides both an index and a hash.
#
# Example:
# index = 0, image_hash = first hash
# index = 1, image_hash = second hash
for index, image_hash in enumerate(unique_hashes):


    # Convert the hash to a string to use as the key.
    hash_indices[str(image_hash)] = index




# ==================================================
# 8. BUILD THE BK-TREE
# ==================================================


# Build a BK-tree containing all unique hashes.
#
# hash_distance tells the tree how to measure
# the distance between two hashes.
#
# unique_hashes contains the values to search.
tree = pybktree.BKTree(hash_distance, unique_hashes)


# Create an empty list to store potential matches.
potential_matches = []




# ==================================================
# 9. SEARCH FOR SIMILAR PERCEPTUAL HASHES
# ==================================================


# Go through each unique hash.
#
# count starts at 1 so we can display progress.
for count, current_hash in enumerate(unique_hashes, start=1):


    # Search the BK-tree for hashes with a
    # Hamming distance of 5 or less.
    #
    # This includes distance 0 through 5.
    matches = tree.find(current_hash, 5)


    # Look up the current hash's position
    # in the unique_hashes list.
    current_index = hash_indices[str(current_hash)]


    # Go through every match returned by the BK-tree.
    #
    # tree.find() returns:
    # (distance, matching_hash)
    for distance, matching_hash in matches:


        # Find the matching hash's index.
        matching_index = hash_indices[str(matching_hash)]


        # Skip the match if its index is less than
        # or equal to the current hash's index.
        #
        # This prevents:
        # 1. Comparing a hash with itself.
        # 2. Saving the same pair twice in reverse.
        #
        # Example:
        # A-B gets saved.
        # B-A gets skipped.
        if matching_index <= current_index:
            continue


        # Save this pair as a potential near-duplicate.
        #
        # Each entry contains:
        # (first hash, second hash, distance)
        potential_matches.append((
            current_hash,
            matching_hash,
            distance
        ))


    # Print progress every 500 unique hashes.
    if count % 500 == 0:


        print("Processed", count, "out of", len(unique_hashes))


        # Calculate the percentage completed.
        percentage = (count / len(unique_hashes)) * 100


        # :.1f formats the result to 1 decimal place.
        print(f"Progress: {percentage:.1f}%")


# Print a message when the search is complete.
print("Completed Processing!")




# ==================================================
# 10. PREPARE THE MATCHES FOR JSON
# ==================================================


# Create an empty list for the converted results.
saved_matches = []


# Go through each potential match.
for current_hash, matching_hash, distance in potential_matches:


    # Convert both ImageHash objects to strings.
    #
    # Convert the distance to a normal Python int.
    #
    # This is necessary because JSON cannot directly
    # serialize ImageHash objects or numpy.int64 values.
    saved_matches.append((
        str(current_hash),
        str(matching_hash),
        int(distance)
    ))




# ==================================================
# 11. SAVE THE POTENTIAL MATCHES
# ==================================================


# Open or create the output JSON file.
with open("data_files/potential_matches.json", "w") as file:


    # Save the list of potential matches as JSON.
    #
    # Python tuples are stored as JSON arrays.
    json.dump(saved_matches, file)




# Print the total number of potential hash pairs.
print("Potential hash pairs:", len(saved_matches))




# ==================================================
# RESULT
# ==================================================
#
# This script:
#
# 1. Loads the saved perceptual hashes.
# 2. Groups image paths by their pHash.
# 3. Builds a BK-tree using unique hashes.
# 4. Searches for hashes within distance 5.
# 5. Avoids saving reversed duplicate pairs.
# 6. Saves the candidates for manual inspection.
#
# IMPORTANT:
# These are potential duplicates, not confirmed ones.
#
# Also, this script only saves pairs of DIFFERENT
# perceptual hashes.
#
# Images sharing the exact same pHash are grouped
# in hash_to_images but aren't included as pairs
# in potential_matches.json.
# ==================================================





