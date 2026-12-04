# Create data_files/clean_images.json from the raw UTKFace JPEGs. Use SHA-256
# to keep one path per exact duplicate group and omit groups with conflicting ages.


# ==================================================
# 1. IMPORT LIBRARIES
# ==================================================


# Path allows us to work with files and folders.
from pathlib import Path


# hashlib allows us to generate SHA-256 hashes.
# We use these to identify identical image files.
import hashlib


# json allows us to save our cleaned image paths
# so we can load them later without cleaning again.
import json




# ==================================================
# 2. LOAD THE UTKFACE DATASET
# ==================================================


# Specify where the dataset is stored.
dataset_path = Path("dataset/UTKFace")


# Find every file ending in .jpg inside the folder.
# list() converts the results into a Python list.
images = list(dataset_path.glob("*.jpg"))


# Print the total number of images found.
print("Total images:", len(images))




# ==================================================
# 3. CREATE A FUNCTION TO HASH IMAGES
# ==================================================


# This function takes an image's file path
# and returns its SHA-256 hash.
def get_img_hash(image_path):


    # Open the image in binary read mode.
    # "rb" means "read binary".
    # with automatically closes the file afterwards.
    with open(image_path, "rb") as file:


        # file.read() reads the contents of the image.
        # sha256() calculates a digital fingerprint.
        # hexdigest() converts the hash into readable text.
        return hashlib.sha256(file.read()).hexdigest()




# ==================================================
# 4. GROUP IDENTICAL IMAGES
# ==================================================


# Create an empty dictionary.
#
# Key   = SHA-256 hash
# Value = list of image paths sharing that hash
hash_groups = {}


# Go through every image in the dataset.
for image in images:


    # Calculate the hash of the current image.
    image_hash = get_img_hash(image)


    # If the hash doesn't exist, setdefault creates
    # a new key with an empty list [].
    #
    # If it already exists, setdefault returns
    # the existing list.
    #
    # append(image) adds the current image path.
    hash_groups.setdefault(image_hash, []).append(image)




# Count how many different hashes we found.
# Identical files share the same hash.
print("Unique hashes:", len(hash_groups))




# ==================================================
# 5. FIND IMAGES WITH CONFLICTING AGE LABELS
# ==================================================


# Stores groups of identical images that have
# different ages written in their filenames.
conflicting_groups = []


# Stores the hashes belonging to conflicting groups.
# A set only stores unique values and supports
# fast membership checks.
conflicting_hashes = set()




# .items() lets us access both the dictionary's
# key (image_hash) and value (group).
for image_hash, group in hash_groups.items():


    # If there is more than one image in a group,
    # we know there are identical file copies.
    if len(group) > 1:


        # Create a set to store unique age labels.
        ages = set()


        # Go through each image in the duplicate group.
        for image in group:


            # Get the age from the filename.
            #
            # Example:
            # "25_0_1_photo.jpg"
            #
            # .name gets the filename.
            # .split("_") separates it at underscores.
            # [0] selects the first part: "25".
            age = image.name.split("_")[0]


            # Add the age to the set.
            # Repeated ages will only be stored once.
            ages.add(age)


        # If there is more than one unique age,
        # identical images have conflicting labels.
        if len(ages) > 1:


            # Save the entire conflicting group.
            conflicting_groups.append(group)


            # Save the hash so we can exclude
            # this group when cleaning the dataset.
            conflicting_hashes.add(image_hash)




# Print the number of groups with conflicting ages.
# This is NOT the total number of images.
print("Conflicting groups:", len(conflicting_groups))




# ==================================================
# 6. COUNT IMAGES IN CONFLICTING GROUPS
# ==================================================


# Start the counter at zero.
total_conflicting_images = 0

# Loop through every conflicting group.
for group in conflicting_groups:
    # Loop through every image inside that group.
    for image in group:
        # Increase the counter by one for each image.
        # += 1 means add 1 to the existing value.
        total_conflicting_images += 1

# Print the total number of images involved
# in conflicting groups.
print(total_conflicting_images)

# ==================================================
# 7. CREATE A CLEAN IMAGE LIST
# ==================================================


# Create an empty list for cleaned image paths.
clean_images = []


# Go through each hash group again.
for image_hash, group in hash_groups.items():


    # Only keep groups whose hashes are NOT
    # in our set of conflicting hashes.
    if image_hash not in conflicting_hashes:


        # Keep only the first image in the group.
        #
        # group[0] selects the first image.
        #
        # This removes redundant exact duplicates
        # and excludes groups with conflicting ages.
        clean_images.append(group[0])




# ==================================================
# 8. CONVERT IMAGE PATHS INTO STRINGS
# ==================================================


# JSON cannot directly store Python Path objects.
# We must convert them into strings first.
clean_paths = []


# Loop through the cleaned images.
for image in clean_images:


    # str(image) converts a Path object to text.
    # append() adds that string to clean_paths.
    clean_paths.append(str(image))




# ==================================================
# 9. SAVE THE CLEANED IMAGE PATHS AS JSON
# ==================================================


# Open or create the JSON file in write mode.
#
# "w" means write.
# If the file already exists, it is overwritten.
#
# with automatically closes the file afterwards.
with open("data_files/clean_images.json", "w") as file:


    # Save the clean_paths list into the JSON file.
    json.dump(clean_paths, file)




# The original JPEG files have NOT been deleted.
# Only the paths of the selected images are saved.
#
# Our later scripts can load clean_images.json
# without recalculating the SHA-256 hashes.



