import numpy as np
import cv2
import matplotlib.pyplot as plt

def gabor_filter(image, frequency=0.2, theta=0, sigma=1.0, gamma=0.5, kernel_size=31):
    """
    Applies a Gabor filter to a grayscale image.
    Gabor filter is a frequency-based feature extraction technique
    that enhances textures and edges in an image.
    """
    # Generate Gabor Kernel
    # Get all mean-center coordinate
    y, x = np.meshgrid(
        np.linspace(-kernel_size // 2, kernel_size // 2, kernel_size),
        np.linspace(-kernel_size // 2, kernel_size // 2, kernel_size)
    )

    # Rotation
    x_theta = x * np.cos(theta) + y * np.sin(theta)
    y_theta = -x * np.sin(theta) + y * np.cos(theta)

    # Gabor formula
    gabor_kernel = np.exp(-(x_theta**2 + (gamma * y_theta)**2) / (2 * sigma**2)) * np.cos(2 * np.pi * frequency * x_theta)

    # Apply filter
    filtered_image = cv2.filter2D(image, cv2.CV_64F, gabor_kernel)
    return filtered_image

# Example Usage
image_path = r"D:\Tuan Minh\purdue\Spring 2025\VIP 279\Bone Classification project\BoneClassification_S25\Deer_Bone_Dataset_Rendered\Tibia_Distal\4270-29-5-tibia-distal\view_042_ao.png"
image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)  # Load grayscale image
gabor_result = gabor_filter(image, frequency=0.2, theta=np.pi/4)

# Visualizing Gabor Filter Response
plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1)
plt.imshow(image, cmap="gray")
plt.title("Original Image")
plt.subplot(1, 2, 2)
plt.imshow(gabor_result, cmap="gray")
plt.title("Gabor Filtered Image")
plt.show()
