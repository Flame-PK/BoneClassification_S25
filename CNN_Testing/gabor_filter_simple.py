import numpy as np
import cv2
import matplotlib.pyplot as plt
from pathlib import Path
import os

# ===== EDIT THESE VARIABLES =====
# Path to your input image - CHANGE THIS TO YOUR IMAGE PATH
INPUT_IMAGE = r"D:\BoneClassification_S25\CNN_Testing\New folder\Box 1 #1 - 0\view_008.png"

# Where to save the results
OUTPUT_FOLDER = r"gabor_results"

# Filter parameters (you can adjust these if needed)
KERNEL_SIZE = 31  # Size of the kernel (odd number)
SIGMA = 5         # Standard deviation of the Gaussian envelope
WAVELENGTH = 10   # Wavelength of the sinusoidal factor
GAMMA = 0.5       # Spatial aspect ratio
# ================================

def create_gabor_kernel(ksize=31, sigma=5, theta=0, lambd=10, gamma=0.5, psi=0, with_envelope=True):
    """Create a Gabor filter kernel with or without Gaussian envelope"""
    if with_envelope:
        # Standard Gabor filter with Gaussian envelope
        kernel = cv2.getGaborKernel((ksize, ksize), sigma, theta, lambd, gamma, psi, cv2.CV_32F)
        return kernel
    else:
        # Unlimited range Gabor filter (sine wave without Gaussian envelope)
        y, x = np.meshgrid(np.arange(-ksize//2, ksize//2 + 1), np.arange(-ksize//2, ksize//2 + 1))
        # Rotate coordinates
        x_theta = x * np.cos(theta) + y * np.sin(theta)
        # Sine wave component only (no Gaussian envelope)
        sine_wave = np.sin(2 * np.pi * x_theta / lambd + psi)
        return sine_wave.astype(np.float32)

def apply_gabor_filter(image, kernel):
    """Apply Gabor filter to an image"""
    # Convert to grayscale if needed
    if len(image.shape) == 3 and image.shape[2] == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()
    
    # Apply filter
    filtered = cv2.filter2D(gray.astype(np.float32), cv2.CV_32F, kernel)
    
    # Normalize result for display
    filtered = (filtered - filtered.min()) / (filtered.max() - filtered.min() + 1e-7)
    
    # Enhance contrast
    filtered_uint8 = (filtered * 255).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    filtered_uint8 = clahe.apply(filtered_uint8)
    
    return filtered_uint8

def process_image():
    # Check if image exists
    if not os.path.exists(INPUT_IMAGE):
        print(f"Error: Image not found at {INPUT_IMAGE}")
        print("Please edit the INPUT_IMAGE variable at the top of the script.")
        return
    
    # Create output directory
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    
    # Load image
    image = cv2.imread(INPUT_IMAGE)
    basename = Path(INPUT_IMAGE).stem
    
    # Convert BGR to RGB for display
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # Define orientations to test
    orientations = [
        (0, "horizontal"),
        (np.pi/4, "45_degrees"),
        (np.pi/2, "vertical"),
        (3*np.pi/4, "135_degrees")
    ]
    
    # Create figure for all results
    plt.figure(figsize=(15, 12))
    
    # Original image
    plt.subplot(5, 2, 1)
    plt.imshow(image_rgb)
    plt.title("Original Image")
    plt.axis('off')
    
    # Process each orientation
    for i, (theta, name) in enumerate(orientations):
        # Create kernels
        kernel_with_envelope = create_gabor_kernel(
            ksize=KERNEL_SIZE, 
            sigma=SIGMA, 
            theta=theta, 
            lambd=WAVELENGTH, 
            gamma=GAMMA,
            with_envelope=True
        )
        
        kernel_without_envelope = create_gabor_kernel(
            ksize=KERNEL_SIZE, 
            sigma=SIGMA, 
            theta=theta, 
            lambd=WAVELENGTH, 
            gamma=GAMMA,
            with_envelope=False
        )
        
        # Visualize kernels
        plt.figure(figsize=(10, 5))
        
        plt.subplot(1, 2, 1)
        plt.imshow(kernel_with_envelope, cmap='gray')
        plt.title(f"{name.capitalize()} - With Envelope")
        plt.axis('off')
        
        plt.subplot(1, 2, 2)
        plt.imshow(kernel_without_envelope, cmap='gray')
        plt.title(f"{name.capitalize()} - Without Envelope")
        plt.axis('off')
        
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_FOLDER, f"kernel_{name}.png"))
        plt.close()
        
        # Apply filters
        filtered_with_envelope = apply_gabor_filter(image, kernel_with_envelope)
        filtered_without_envelope = apply_gabor_filter(image, kernel_without_envelope)
        
        # Save individual filtered images
        cv2.imwrite(
            os.path.join(OUTPUT_FOLDER, f"{basename}_{name}_with_envelope.png"), 
            filtered_with_envelope
        )
        cv2.imwrite(
            os.path.join(OUTPUT_FOLDER, f"{basename}_{name}_without_envelope.png"), 
            filtered_without_envelope
        )
        
        # Add to comparison figure
        plt.figure(figsize=(15, 12))
        
        # Display results for with envelope
        plt.subplot(5, 2, i*2+3)
        plt.imshow(filtered_with_envelope, cmap='gray')
        plt.title(f"{name.capitalize()} - With Envelope")
        plt.axis('off')
        
        # Display results for without envelope
        plt.subplot(5, 2, i*2+4)
        plt.imshow(filtered_without_envelope, cmap='gray')
        plt.title(f"{name.capitalize()} - Without Envelope")
        plt.axis('off')
        
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_FOLDER, f"{basename}_comparison_{name}.png"))
        plt.close()
    
    # Create summary figure with all orientations
    plt.figure(figsize=(15, 12))
    
    # Original image
    plt.subplot(5, 2, 1)
    plt.imshow(image_rgb)
    plt.title("Original Image")
    plt.axis('off')
    
    for i, (theta, name) in enumerate(orientations):
        # Get filtered images
        filtered_with_envelope = cv2.imread(
            os.path.join(OUTPUT_FOLDER, f"{basename}_{name}_with_envelope.png"),
            cv2.IMREAD_GRAYSCALE
        )
        filtered_without_envelope = cv2.imread(
            os.path.join(OUTPUT_FOLDER, f"{basename}_{name}_without_envelope.png"),
            cv2.IMREAD_GRAYSCALE
        )
        
        # Add to figure
        plt.subplot(5, 2, i*2+3)
        plt.imshow(filtered_with_envelope, cmap='gray')
        plt.title(f"{name.capitalize()} - With Envelope")
        plt.axis('off')
        
        plt.subplot(5, 2, i*2+4)
        plt.imshow(filtered_without_envelope, cmap='gray')
        plt.title(f"{name.capitalize()} - Without Envelope")
        plt.axis('off')
    
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_FOLDER, f"{basename}_all_filters.png"))
    plt.close()
    
    print(f"Processing complete! Results saved to {OUTPUT_FOLDER}")
    print(f"The following files were created:")
    print(f"- {basename}_all_filters.png (summary of all filters)")
    print(f"- Individual filtered images for each orientation")
    print(f"- Kernel visualizations")

if __name__ == "__main__":
    process_image() 