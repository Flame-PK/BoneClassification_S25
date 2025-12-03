import numpy as np
import cv2
import matplotlib.pyplot as plt

# Define the Gabor filter function
def gabor_filter(sigma, theta, Lambda, psi, gamma):
    """Generate a Gabor filter for feature extraction in bone classification."""
    sigma_x = sigma
    sigma_y = float(sigma) / gamma

    # Bounding box
    nstds = 3  # Number of standard deviation sigma
    xmax = max(abs(nstds * sigma_x * np.cos(theta)), abs(nstds * sigma_y * np.sin(theta)))
    xmax = np.ceil(max(1, xmax))
    ymax = max(abs(nstds * sigma_x * np.sin(theta)), abs(nstds * sigma_y * np.cos(theta)))
    ymax = np.ceil(max(1, ymax))
    xmin = -xmax
    ymin = -ymax
    (y, x) = np.meshgrid(np.arange(ymin, ymax + 1), np.arange(xmin, xmax + 1))

    # Rotation
    x_theta = x * np.cos(theta) + y * np.sin(theta)
    y_theta = -x * np.sin(theta) + y * np.cos(theta)

    # Gabor filter
    gb = np.exp(-0.5 * (x_theta**2 / sigma_x**2 + y_theta**2 / sigma_y**2)) * np.cos(2 * np.pi / Lambda * x_theta + psi)
    return gb

# Function to apply multiple Gabor filters and extract features
def apply_gabor_filters(image, thetas=[0, np.pi/4, np.pi/2, 3*np.pi/4], Lambda=10, sigma=5, gamma=0.5, psi=0):
    """Applies multiple Gabor filters to an image to enhance bone structure visibility."""
    filtered_images = []
    
    for theta in thetas:
        gabor_kernel = gabor_filter(sigma, theta, Lambda, psi, gamma)
        filtered_image = cv2.filter2D(image, cv2.CV_64F, gabor_kernel)
        filtered_images.append(filtered_image)
    
    # Combine filtered images by averaging
    combined_features = np.mean(np.array(filtered_images), axis=0)
    return combined_features


