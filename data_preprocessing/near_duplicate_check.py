# Calculate a perceptual hash for each path in clean_images.json and save
# the path-to-hash mapping in data_files/perceptual_hashes.json.


# ==================================================
# 1. IMPORT LIBRARIES
# ==================================================


# json allows us to read and save data in JSON files.
import json


# Path allows us to work with file and folder paths.
from pathlib import Path


# Pillow allows us to open and process images.
from PIL import Image


# imagehash allows us to calculate perceptual hashes.
# These help us find images that look visually similar.
import imagehash




# ==================================================
# 2. LOAD THE CLEANED IMAGE PATHS
# ==================================================


# Open the JSON file created by data-cleaning.py.
# "r" means read mode.
with open("data_files/clean_images.json", "r") as file:


    # json.load() reads the saved image paths.
    # It returns a Python list of strings.
    clean_paths = json.load(file)




# ==================================================
# 3. CONVERT STRINGS INTO PATH OBJECTS
# ==================================================


# Create an empty list for the image paths.
clean_images = []


# Loop through each saved path.
for path in clean_paths:


    # Convert the string into a Path object.
    # This makes it convenient to work with files.
    clean_images.append(Path(path))




# ==================================================
# 4. CALCULATE PERCEPTUAL HASHES
# ==================================================


# Create an empty dictionary.
#
# Key   = image path
# Value = perceptual hash
#
# Example:
# {
#     Path("face1.jpg"): ImageHash(...),
#     Path("face2.jpg"): ImageHash(...)
# }
perceptual_hashes = {}




# Go through every cleaned image.
#
# enumerate() gives us:
# count = current image number
# image = current image path
#
# start=1 means counting begins at 1.
for count, image in enumerate(clean_images, start=1):


    # Open the current image using Pillow.
    # The with statement closes the file afterwards.
    with Image.open(image) as img:


        # Calculate the image's perceptual hash (pHash).
        #
        # Unlike SHA-256, pHash is designed to capture
        # aspects of the image's visual appearance.
        #
        # Similar-looking images may produce
        # similar perceptual hashes.
        image_hash = imagehash.phash(img)


        # Store the hash in our dictionary.
        #
        # image = dictionary key
        # image_hash = dictionary value
        perceptual_hashes[image] = image_hash


    # Print progress after every 500 images.
    #
    # % is the modulo operator.
    # It gives the remainder after division.
    #
    # If count is divisible by 500,
    # the remainder is 0.
    if count % 500 == 0:
        print("Processed", count, "images")




# ==================================================
# 5. CONVERT DATA INTO STRINGS FOR JSON
# ==================================================


# JSON cannot directly save Python Path objects
# or ImageHash objects.
#
# We therefore create another dictionary
# containing strings instead.
saved_hashes = {}




# .items() lets us access both the dictionary
# key (image) and value (image_hash).
for image, image_hash in perceptual_hashes.items():


    # Convert the image path into a string.
    #
    # Convert the ImageHash object into
    # a hexadecimal string.
    #
    # Store both in the new dictionary.
    saved_hashes[str(image)] = str(image_hash)




# ==================================================
# 6. SAVE PERCEPTUAL HASHES TO JSON
# ==================================================


# Open or create the JSON file in write mode.
#
# "w" means write.
# If the file already exists, it is overwritten.
with open("data_files/perceptual_hashes.json", "w") as file:


    # Save our dictionary containing
    # image paths and perceptual hashes.
    json.dump(saved_hashes, file)




# ==================================================
# RESULT
# ==================================================
#
# This program:
#
# 1. Loads the previously cleaned image paths.
# 2. Opens each image.
# 3. Calculates its perceptual hash.
# 4. Associates each image with its hash.
# 5. Saves the results in a JSON file.
#
# We can now compare perceptual hashes without
# repeatedly opening and processing every image.
#
# IMPORTANT:
# This script does NOT remove near-duplicates.
# It only calculates and saves their hashes.
#
# The BK-tree script searches these hashes
# to identify potentially similar images.
# ==================================================



