import numpy as np
import cv2


def compute_gradients(image):
    """
    Computes image gradients using Sobel filters.

    Args:
        image (numpy.ndarray): Input grayscale image.

    Returns:
        magnitude (numpy.ndarray): Gradient magnitudes.
        orientation (numpy.ndarray): Gradient orientations.
    """
    Gx = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=3)  # X gradient
    Gy = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=3)  # Y gradient
    magnitude = np.sqrt(Gx ** 2 + Gy ** 2)
    orientation = np.arctan2(Gy, Gx) * (180 / np.pi)  # Convert radians to degrees
    orientation[orientation < 0] += 360  # Keep angles in range [0, 360]
    return magnitude, orientation


def detect_keypoints(image, threshold=0.03):
    """
    Detects keypoints using Difference of Gaussians (DoG).

    Args:
        image (numpy.ndarray): Input grayscale image.
        threshold (float): Keypoint selection threshold.

    Returns:
        keypoints (list): List of detected keypoints.
    """
    blurred1 = cv2.GaussianBlur(image, (5, 5), 1)  # Apply Gaussian blur
    blurred2 = cv2.GaussianBlur(image, (5, 5), 2)
    dog = blurred1 - blurred2  # Compute Difference of Gaussian (DoG)

    keypoints = []
    for y in range(1, dog.shape[0] - 1):
        for x in range(1, dog.shape[1] - 1):
            if np.abs(dog[y, x]) > threshold:
                keypoints.append((x, y))

    return keypoints


def compute_sift_descriptors(image, keypoints, window_size=16, num_bins=8):
    """
    Computes SIFT descriptors for detected keypoints.

    Args:
        image (numpy.ndarray): Input grayscale image.
        keypoints (list): List of detected keypoints.
        window_size (int): Size of region around each keypoint.
        num_bins (int): Number of histogram bins.

    Returns:
        descriptors (list): List of feature descriptors.
    """
    magnitude, orientation = compute_gradients(image)
    descriptors = []

    for x, y in keypoints:
        hist = np.zeros(num_bins)
        for i in range(-window_size // 2, window_size // 2):
            for j in range(-window_size // 2, window_size // 2):
                if 0 <= y + j < image.shape[0] and 0 <= x + i < image.shape[1]:
                    bin_idx = int(orientation[y + j, x + i] // (360 / num_bins)) % num_bins
                    hist[bin_idx] += magnitude[y + j, x + i]

        hist /= np.linalg.norm(hist) + 1e-6  # Normalize the histogram
        descriptors.append(hist)

    return descriptors


# Example Usage
image_path = r"D:\Tuan Minh\purdue\Spring 2025\VIP 279\Bone Classification project\BoneClassification_S25\Deer_Bone_Dataset_Rendered\Tibia_Distal\4270-29-5-tibia-distal\view_042_ao.png"
image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)  # Load grayscale image
keypoints = detect_keypoints(image)  # Detect keypoints
descriptors = compute_sift_descriptors(image, keypoints)  # Compute descriptors
print(f"Detected {len(keypoints)} keypoints.")
