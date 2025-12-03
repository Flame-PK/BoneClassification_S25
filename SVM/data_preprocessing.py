"""
Preprocessing the image and apply data augmentation before using for feature extraction and model training
Data augmentation: Make the image diverse, decrease the bias, especially when we don't have much data
"""


import os
import cv2
import numpy as np
import random
from glob import glob
import matplotlib.pyplot as plt


def load_images(dataset_path):
    """
    Loads all images from the dataset directory.
    """
    images = []
    labels = []

    for class_name in os.listdir(dataset_path):
        class_path = os.path.join(dataset_path, class_name)

        if os.path.isdir(class_path):  # Ensure it's a folder
            for img_path in glob(os.path.join(class_path, "*.png")):
                img = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)  # Read image with alpha channel if exists
                if img is not None:
                    image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                    images.append(img)
                    labels.append(class_name)  # Store the class name as label

    return images, labels


def fill_background_white(image):
    """
    Fills the transparent background of an image with white.

    Args:
        image (numpy.ndarray): Input image (RGBA or grayscale).

    Returns:
        numpy.ndarray: Processed image with a white background.
    """
    if image.shape[-1] == 4:  # Check if image has an alpha channel
        alpha = image[:, :, 3]  # Extract the alpha channel
        rgb = image[:, :, :3]  # Extract RGB channels

        # Create a white background
        white_background = np.ones_like(rgb, dtype=np.uint8) * 255

        # Blend the original image onto the white background using alpha
        alpha = alpha.astype(float) / 255
        image_filled = (rgb * alpha[..., None] + white_background * (1 - alpha[..., None])).astype(np.uint8)
        grayscale_image = cv2.cvtColor(image_filled, cv2.COLOR_RGB2GRAY)
        return grayscale_image


    return image  # Return original if no alpha channel

def enhance_contrast(image, method="CLAHE"):
    """
    Enhances image contrast using CLAHE.
    """
    if method == "CLAHE":
        # Divide the image into cells
        # Compute the histogram H(i), which counts pixel intensity occurrences
        # Clips the histogram at a threshold C to prevent over-enhancement. (C = \sum H(i) / 256), and merge the excess pixel to one bin
        # Normalize the histogram => Spreads out intensity values to increase local contrast.
        # Smoothly blend neighboring tiles using bilinear interpolation.
        # I = w1 I1 + w2 I2 + w3 I3 + w4 I4 for I1, I2, I3, I4:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        return clahe.apply(image)
    # elif method == "histogram_equalization":
    #     return cv2.equalizeHist(image)
    # elif method == "gamma_correction":
    #     gamma = random.uniform(0.5, 2.0)  # Random gamma value
    #     inv_gamma = 1.0 / gamma
    #     table = np.array([(i / 255.0) ** inv_gamma * 255 for i in np.arange(0, 256)]).astype(np.uint8)
    #     return cv2.LUT(image, table)

    return image  # Default: return original

def random_rotation(image, max_angle=30):
    """
    Rotates the image by a random angle between -max_angle and max_angle.
    """
    angle = random.uniform(-max_angle, max_angle)  # Random angle
    h, w = image.shape[:2]

    # Get rotation matrix
    M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1)

    # Apply affine transformation with white background
    rotated = cv2.warpAffine(image, M, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=255)

    return rotated


def random_scaling(image, scale_range=(0.8, 1.2)):
    """
    Randomly scales an image within the given range while ensuring it fits inside the original dimensions.
    """
    scale_factor = random.uniform(*scale_range)
    h, w = image.shape[:2]
    new_w, new_h = int(w * scale_factor), int(h * scale_factor)

    # Ensure minimum size is at least 1x1 to prevent errors
    new_w = max(1, new_w)
    new_h = max(1, new_h)

    # Resize the image
    scaled = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    # Create a white background canvas
    canvas = np.ones((h, w), dtype=np.uint8) * 255

    # Ensure new image fits into the original canvas
    if new_w > w or new_h > h:
        x_offset = 0
        y_offset = 0
        canvas = scaled[:h, :w]  # Crop if too large
    else:
        x_offset = (w - new_w) // 2
        y_offset = (h - new_h) // 2
        canvas[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = scaled

    return canvas



def random_translation(image, max_shift=20):
    """
    Applies random translation (shifting) to the image.
    """
    h, w = image.shape[:2]
    tx = random.randint(-max_shift, max_shift)  # Random shift in x
    ty = random.randint(-max_shift, max_shift)  # Random shift in y

    M = np.float32([[1, 0, tx], [0, 1, ty]])
    translated = cv2.warpAffine(image, M, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=255)

    return translated


def random_flip(image):
    """
    Randomly flips the image horizontally and/or vertically.
    """
    if random.random() > 0.5:
        image = cv2.flip(image, 1)  # Horizontal flip
    # if random.random() > 0.5:
    #     image = cv2.flip(image, 0)  # Vertical flip
    return image


def random_brightness(image, max_change=50):
    """
    Adjusts image brightness randomly.
    """
    brightness_factor = random.randint(-max_change, max_change)
    brightened = np.clip(image.astype(np.int16) + brightness_factor, 0, 255).astype(np.uint8)
    return brightened


def apply_gaussian_blur(image, max_kernel_size=5):
    """
    Applies Gaussian blur with a random kernel size.
    """
    kernel_size = random.choice([3, 5])  # Must be odd
    blurred = cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)
    return blurred


def augment_image(image):
    """
    Applies a series of augmentations to the input image.
    """
    # image = fill_background_white(image)

    contrast_method = "CLAHE"
    image = enhance_contrast(image, method=contrast_method)

    image = random_rotation(image, max_angle=360)
    image = random_scaling(image, scale_range=(0.8, 1.2))
    image = random_translation(image, max_shift=20)
    image = random_flip(image)
    image = random_brightness(image, max_change=50)
    image = apply_gaussian_blur(image, max_kernel_size=5)
    return image


def preprocess_pipeline(dataset_path):
    """
    Loads, processes, and augments images from the dataset.
    """
    images, labels = load_images(dataset_path)
    processed_images = []

    for img in images:
        img = augment_image(img)  # Apply full augmentation pipeline
        processed_images.append(img)

    return processed_images, labels

# image_path = r"D:\Tuan Minh\purdue\Spring 2025\VIP 279\Bone Classification project\BoneClassification_S25\Deer_Bone_Dataset_Rendered\Tibia_Distal\4270-29-5-tibia-distal\view_042_ao.png"
# image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)  # Load grayscale image
# image = enhance_contrast(image)
# plt.figure(figsize=(10, 5))
# plt.subplot(1, 2, 1)
# plt.imshow(image, cmap="gray")
# plt.show()

def extract_central_tile(image, tile_size=(8, 8)):
    """
    Extracts the central tile from the image.
    """
    h, w = image.shape
    tile_h, tile_w = tile_size
    center_x, center_y = w // 2, h // 2

    # Extracting the central tile
    start_x, start_y = center_x - tile_w // 2, center_y - tile_h // 2
    end_x, end_y = start_x + tile_w, start_y + tile_h

    return image[start_y:end_y, start_x:end_x]

def plot_histogram(image, title="Histogram"):
    """
    Plots the histogram of an image tile.
    """
    plt.figure(figsize=(5, 4))
    plt.hist(image.ravel(), bins=256, range=[0, 256], color='gray', alpha=0.7)
    plt.title(title)
    plt.xlabel("Pixel Intensity")
    plt.ylabel("Frequency")
    plt.show()

# Example Usage
image_path = r"D:\Tuan Minh\purdue\Spring 2025\VIP 279\Bone Classification project\BoneClassification_S25\Deer_Bone_Dataset_Rendered\Tibia_Distal\4270-29-5-tibia-distal\view_042_ao.png"
image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)  # Load grayscale image

# Extract and visualize histogram before CLAHE
central_tile_before = extract_central_tile(image)
plot_histogram(central_tile_before, title="Central Tile Before CLAHE")

# Apply CLAHE
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
enhanced_image = clahe.apply(image)

# Extract and visualize histogram after CLAHE
central_tile_after = extract_central_tile(enhanced_image)
plot_histogram(central_tile_after, title="Central Tile After CLAHE")
print("...")