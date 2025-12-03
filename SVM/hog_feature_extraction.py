"""
Using Histogram of Oriented Gradient to extract the edge-base feature in the image
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

def compute_gradients(image):
    """Computes the gradient magnitude and orientation using Sobel filters."""
    """Sobel filter to enhance the edge: 
    Gx = I * [[-1,0,1],[-2,0,2],[-1,0,1]]
    Gy = I * [[-1,-2,-11],[0,0,0],[1,2,1]]"""
    Gx = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=3)  # X-gradient
    Gy = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=3)  # Y-gradient

    """Compute the gradient magnitude and sobel filters"""
    magnitude = np.sqrt(Gx ** 2 + Gy ** 2)  # Gradient magnitude
    orientation = np.arctan2(Gy, Gx) * (180 / np.pi)  # Convert radians to degrees
    orientation[orientation < 0] += 180  # Keep angles in range [0, 180]

    return magnitude, orientation


def interpolate_bins(angle, magnitude, num_bins=12):
    """Convert gradient information into histograms."""
    """Grouping gradients into bins divided by orientation (angle)"""

    bin_size = 180 / num_bins
    lower_bin = int(angle // bin_size) % num_bins
    upper_bin = (lower_bin + 1) % num_bins  # Wrap around at 180 degrees

    """Distribute the magnitudes to two nearest bin to make the histogram more robust"""
    weight_upper = (angle % bin_size) / bin_size  # Fraction to upper bin
    weight_lower = 1 - weight_upper  # Fraction to lower bin

    return lower_bin, upper_bin, weight_lower * magnitude, weight_upper * magnitude


def compute_histogram(magnitude, orientation, pixels_per_cell=8, num_bins=12):
    """Computes the HOG histogram for each cell."""

    """Number of cells"""
    h, w = magnitude.shape
    cells_x = w // pixels_per_cell
    cells_y = h // pixels_per_cell

    hog_histogram = np.zeros((cells_y, cells_x, num_bins))

    """Loop for each pixels in each cell"""
    for i in range(cells_y):
        for j in range(cells_x):
            for x in range(pixels_per_cell):
                for y in range(pixels_per_cell):
                    pixel_x = i * pixels_per_cell + x
                    pixel_y = j * pixels_per_cell + y
                    if pixel_x >= h or pixel_y >= w:
                        continue

                    """Compute the gradient attribute"""
                    angle = orientation[pixel_x, pixel_y]
                    mag = magnitude[pixel_x, pixel_y]

                    """Align each gradient to the bin"""
                    lower_bin, upper_bin, lower_contrib, upper_contrib = interpolate_bins(angle, mag, num_bins)
                    hog_histogram[i, j, lower_bin] += lower_contrib
                    hog_histogram[i, j, upper_bin] += upper_contrib

    return hog_histogram


def normalize_block(block, epsilon=1e-5):
    """Applies L2-Hys normalization to a HOG block."""
    """Compute the norm, with epsilon to prevent dividing by zero, and normalize the block"""
    norm = np.sqrt(np.sum(block ** 2) + epsilon ** 2)
    block = block / norm

    """Ensures that no feature dominates the representation (which is 20% threshold)"""
    block[block > 0.2] = 0.2  # Cap values at 0.2

    """Normalize again"""
    norm = np.sqrt(np.sum(block ** 2) + epsilon ** 2)
    return block / norm


def extract_hog_features(image, pixels_per_cell=8, cells_per_block=2, num_bins=12):
    """Extracts HOG features from an image."""

    """Grayscale the image"""
    if len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    """Compute the gradients and the histogram"""
    magnitude, orientation = compute_gradients(image)
    hog_histogram = compute_histogram(magnitude, orientation, pixels_per_cell, num_bins)

    cells_y, cells_x, _ = hog_histogram.shape
    normalized_blocks = []

    """Normalize the blocks and concentrate again"""
    for i in range(cells_y - cells_per_block + 1):
        for j in range(cells_x - cells_per_block + 1):
            block = hog_histogram[i:i + cells_per_block, j:j + cells_per_block].flatten()
            normalized_block = normalize_block(block)
            normalized_blocks.append(normalized_block)

    hog_features = np.concatenate(normalized_blocks)
    return hog_features


def visualize_hog(image_path, pixels_per_cell=8, num_bins=12):
    """Visualizes the HOG features by drawing gradient vectors."""
    # Ensure file exists
    if not os.path.exists(image_path):
        print(f"Error: Image path does not exist - {image_path}")
        return

    # Load image
    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if image is None:
        print(f"Error: Could not load image {image_path}")
        return

    # Resize if too small
    if image.shape[0] < 64 or image.shape[1] < 64:
        print("Warning: Image is too small, resizing for HOG computation.")
        image = cv2.resize(image, (64, 64))

    # Compute HOG features
    magnitude, orientation = compute_gradients(image)
    hog_histogram = compute_histogram(magnitude, orientation, pixels_per_cell, num_bins)

    # Get cell size
    cells_y, cells_x, _ = hog_histogram.shape
    cell_size = pixels_per_cell

    # Create a blank plot
    fig, ax = plt.subplots(figsize=(10, 10))
    ax.imshow(image, cmap='gray')  # Show the original image in grayscale

    # Normalize for visualization
    max_mag = np.max(hog_histogram) if np.max(hog_histogram) > 0 else 1

    # Iterate through HOG cells
    for i in range(cells_y):
        for j in range(cells_x):
            cell_x = j * cell_size + cell_size // 2
            cell_y = i * cell_size + cell_size // 2

            for bin_idx in range(num_bins):
                angle = (bin_idx * (180 / num_bins)) * (np.pi / 180)  # Convert to radians
                magnitude_value = (hog_histogram[i, j, bin_idx] / max_mag) * 10  # Normalize and scale

                if magnitude_value > 0:
                    dx = np.cos(angle) * magnitude_value
                    dy = np.sin(angle) * magnitude_value

                    ax.arrow(cell_x, cell_y, dx, -dy, color='red', head_width=1.5, head_length=1.5)

    plt.title("HOG Visualization")
    plt.show()

# Example usage
# image_path = r"D:\Tuan Minh\purdue\Spring 2025\VIP 279\Bone Classification project\BoneClassification_S25\Deer_Bone_Dataset_Rendered\Tibia_Distal\4270-29-5-tibia-distal\view_042_ao.png"
# visualize_hog(image_path)