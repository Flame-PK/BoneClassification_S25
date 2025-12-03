import numpy as np
import cv2
import matplotlib.pyplot as plt

def compute_lbp(image, radius=1, neighbors=8):
    """
    Computes the Local Binary Pattern (LBP) for a grayscale image.
    The LBP method converts a grayscale image into a texture descriptor by comparing pixel intensity values
    """
    # Thresholding before applying LBP
    image[image < 5] = 0  # Remove very dark regions before LBP
    h, w = image.shape
    lbp_image = np.zeros((h, w), dtype=np.uint8)
    # Apply a mask before computing LBP

    for y in range(radius, h - radius):
        for x in range(radius, w - radius):
            center = image[y, x]
            binary_string = ""

            for n in range(neighbors):
                # Position of each neighbor in a circular pattern
                theta = 2.0 * np.pi * n / neighbors
                dx = int(round(radius * np.cos(theta)))
                dy = int(round(radius * np.sin(theta)))
                neighbor_value = image[y + dy, x + dx]
                # Compute their intensity relative to the center pixel
                # Concentrate to the binary string
                binary_string += '1' if neighbor_value >= center else '0'
            lbp_value = int(binary_string, 2)  # Convert binary to decimal
            lbp_image[y, x] = lbp_value
    # Concentrate all value to the matrx
    return lbp_image

def compute_lbp_histogram(lbp_image, bins=256, grid_size=(4, 4)):
    """
    Computes a histogram of LBP values over small regions.
    """
    # Divide the image in small blocks (4x4)
    h, w = lbp_image.shape
    cell_h, cell_w = h // grid_size[0], w // grid_size[1]
    hist_features = []

    # Compute the histogram forv the value of LBP in each cell
    for i in range(grid_size[0]):
        for j in range(grid_size[1]):
            cell = lbp_image[i * cell_h: (i + 1) * cell_h, j * cell_w: (j + 1) * cell_w]
            hist, _ = np.histogram(cell.ravel(), bins=bins, range=(0, 256), density=True)
            hist_features.extend(hist)

    return np.array(hist_features)

# Example Usage
image_path = r"D:\Tuan Minh\purdue\Spring 2025\VIP 279\Bone Classification project\BoneClassification_S25\Deer_Bone_Dataset_Rendered\Tibia_Distal\4270-29-5-tibia-distal\view_042_ao.png"
image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)  # Load grayscale image
lbp_result = compute_lbp(image)

# Visualizing LBP
# plt.figure(figsize=(10, 5))
# plt.subplot(1, 2, 1)
# plt.imshow(image, cmap="gray")
# plt.title("Original Image")
# plt.subplot(1, 2, 2)
# plt.imshow(lbp_result, cmap="gray")
# plt.title("LBP Image")
# plt.show()

def extract_central_lbp_histogram(lbp_image, bins=256, cell_size=4):
    """
    Extracts the LBP histogram from the **center region** of the image.
    """
    h, w = lbp_image.shape
    center_x, center_y = w // 2, h // 2  # Get center coordinates

    # Define central region boundaries
    x_start = max(center_x - cell_size // 2, 0)
    x_end = min(center_x + cell_size // 2, w)
    y_start = max(center_y - cell_size // 2, 0)
    y_end = min(center_y + cell_size // 2, h)

    # Extract central region
    central_cell = lbp_image[y_start:y_end, x_start:x_end]

    # Compute histogram
    hist, _ = np.histogram(central_cell.ravel(), bins=bins, range=(0, 256), density=True)

    plt.figure(figsize=(8, 6))
    plt.bar(range(bins), hist, color="gray", alpha=0.7)
    plt.title("Histogram for Central Region of LBP Image")
    plt.xlabel("LBP Value")
    plt.ylabel("Frequency")
    plt.show()

extract_central_lbp_histogram(lbp_result)