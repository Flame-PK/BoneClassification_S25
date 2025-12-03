import numpy as np
import cv2


def compute_glcm(image, distances=[1], angles=[0], levels=256):
    """
    Computes the Gray-Level Co-occurrence Matrix (GLCM) for a grayscale image.
    """
    # GLCM(i,j) represents the number of times a pixel with gray level i
    # occurs next to a pixel with gray level j at a given distance and direction.
    h, w = image.shape
    glcm = np.zeros((levels, levels, len(distances), len(angles)), dtype=np.float64)

    for d_idx, d in enumerate(distances):
        for a_idx, theta in enumerate(angles):
            dx = int(np.round(d * np.cos(theta)))
            dy = int(np.round(d * np.sin(theta)))

            for y in range(h):
                for x in range(w):
                    ref_pixel = image[y, x]
                    neighbor_x = x + dx
                    neighbor_y = y + dy

                    if 0 <= neighbor_x < w and 0 <= neighbor_y < h:
                        neighbor_pixel = image[neighbor_y, neighbor_x]
                        glcm[ref_pixel, neighbor_pixel, d_idx, a_idx] += 1

    # Normalize GLCM
    glcm /= glcm.sum()
    return glcm


def compute_glcm_features(glcm):
    """
    Computes texture features from the GLCM matrix.
    """
    # For each feature, we calculate in different way
    # Contrast: Measures the difference in pixel intensities.
    # \sum P(i,j) * (i-j)^2
    contrast = np.sum(glcm * np.array([[abs(i - j) ** 2 for j in range(glcm.shape[1])] for i in range(glcm.shape[0])]))
    # Energy: Measures the repetition of pattern
    # \sum P(i,j)^2
    energy = np.sum(glcm ** 2)
    # Homogeneity: Measures Smoothness
    # \sum P(i,j) / (1 + |i - j|)
    homogeneity = np.sum(glcm / (1 + np.abs(np.arange(glcm.shape[0])[:, None] - np.arange(glcm.shape[1]))))

    # Correlation: Measures how correlated the pixel intensities are
    # Higher correlation means more structured textures.
    i, j = np.indices(glcm.shape[:2])
    mu_i = np.sum(i * glcm)
    mu_j = np.sum(j * glcm)
    sigma_i = np.sqrt(np.sum((i - mu_i) ** 2 * glcm))
    sigma_j = np.sqrt(np.sum((j - mu_j) ** 2 * glcm))
    correlation = np.sum(((i - mu_i) * (j - mu_j) * glcm) / (sigma_i * sigma_j + 1e-6))  # Avoid division by zero

    return {
        "contrast": contrast,
        "energy": energy,
        "homogeneity": homogeneity,
        "correlation": correlation
    }


# Example Usage
image_path = r"D:\Tuan Minh\purdue\Spring 2025\VIP 279\Bone Classification project\BoneClassification_S25\Deer_Bone_Dataset_Rendered\Tibia_Distal\4270-29-5-tibia-distal\view_042_ao.png"
image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)  # Load grayscale image
glcm = compute_glcm(image, distances=[1], angles=[0])  # Compute GLCM
features = compute_glcm_features(glcm[:, :, 0, 0])  # Extract texture features
print("GLCM Features:", features)
