"""
Using SVM Classifier for the HOG
"""

import os
import numpy as np
import joblib
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
from data_preprocessing import preprocess_pipeline  # Import preprocessing
from hog_feature_extraction import extract_hog_features  # Import HOG feature extraction
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

# Define dataset path and class labels
DATASET_PATH = os.path.join(os.getcwd(), r"..\Deer_Bone_Dataset_Rendered")
CATEGORIES = ["Tibia_Distal", "Radius_Proximal"]


def load_and_extract_features(dataset_path, categories):
    """
    Loads images, applies preprocessing, and extracts HOG features.
    """
    features, labels = [], []

    for label, category in enumerate(categories):
        class_folder = os.path.join(dataset_path, category)
        if not os.path.exists(class_folder):
            print(f"Warning: Folder {class_folder} not found.")
            continue
        print("Preprocessing..." + category)
        processed_images, image_labels = preprocess_pipeline(class_folder)  # Apply preprocessing

        for img, img_label in zip(processed_images, image_labels):
            print("Extracting HOG..." + img_label)
            hog_features = extract_hog_features(img)  # Extract HOG features
            features.append(hog_features)
            labels.append(label)  # Use numeric labels for classification

    return np.array(features), np.array(labels)


def train_svm():
    """Train SVM model using extracted HOG features and save the trained model.
    SVM (Support Vector Machine): Find a decision boundary w^T Phi(X) + b that divide the data into two half that minimize the error
    Solve the optimization problem: min_{w, b} 1/2 * ||w||^2 + C * sum epsilon_i, with y_i * (w^T Phi(X) + b) >= 1 - epsilon_i
    Prediction: y = sign(w^T Phi(x) + b)
    We are using linear classifier, so Phi(X) = X
    Method: Sequential Minimal Optimization:
    Convert to the Dual form, and solve each pair of the Lagrange Multiplier, which define the decision boundary indirectly
    """
    print("Start!!!")
    # Load images and extract features
    X, y = load_and_extract_features(DATASET_PATH, CATEGORIES)
    # visualize_hog_features(X, y, n_components=2, method="PCA")
    # visualize_hog_features(X, y, n_components=2, method="t-SNE")

    # Standardize features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Split dataset into train and test
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

    # Train SVM model
    svm_classifier = SVC(kernel='linear', C=1.0, probability=True)
    svm_classifier.fit(X_train, y_train)

    # Evaluate model
    y_pred = svm_classifier.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"SVM Classification Accuracy: {accuracy:.4f}")

    # Save the trained model and scaler
    joblib.dump(svm_classifier, "svm_bone_classifier.pkl")
    joblib.dump(scaler, "scaler.pkl")

    print("SVM Model and Scaler saved successfully!")


def visualize_hog_features(hog_features, labels, n_components=2, method="PCA"):
    """
    Visualizes HOG features in 2D or 3D using PCA or t-SNE.

    PCA (Principal Component Analysis): Finds directions of maximum variance.
    Method: Find the maximum eigenvalues of the covariance matrix, create a vector space using those eigenvalues and eigenvectors,
    and project the data on that vector space

    t-SNE (t-Distributed Stochastic Neighbor Embedding): Preserves pairwise similarities
    Method: Minimizing the pairwise distance error when project into a lower dimension space
    """
    if method == "PCA":
        reducer = PCA(n_components=n_components)
    elif method == "t-SNE":
        reducer = TSNE(n_components=n_components, perplexity=30, random_state=42)
    else:
        raise ValueError("Method must be 'PCA' or 't-SNE'")

    print(f"Reducing dimensions using {method} to {n_components}D...")
    reduced_features = reducer.fit_transform(hog_features)

    # Define colors for classes
    colors = ['red', 'blue']
    class_names = ["Tibia_Distal", "Radius_Proximal"]

    # Plot 2D
    if n_components == 2:
        plt.figure(figsize=(8, 6))
        for i, label in enumerate(np.unique(labels)):
            plt.scatter(reduced_features[labels == label, 0], reduced_features[labels == label, 1],
                        label=class_names[i], alpha=0.6, edgecolors='k')
        plt.xlabel("Component 1")
        plt.ylabel("Component 2")
        plt.title(f"HOG Feature Visualization using {method}")
        plt.legend()
        plt.show()

    # Plot 3D
    elif n_components == 3:
        fig = plt.figure(figsize=(10, 7))
        ax = fig.add_subplot(111, projection='3d')
        for i, label in enumerate(np.unique(labels)):
            ax.scatter(reduced_features[labels == label, 0], reduced_features[labels == label, 1],
                       reduced_features[labels == label, 2], label=class_names[i], alpha=0.6, edgecolors='k')
        ax.set_xlabel("Component 1")
        ax.set_ylabel("Component 2")
        ax.set_zlabel("Component 3")
        ax.set_title(f"HOG Feature Visualization using {method}")
        plt.legend()
        plt.show()

if __name__ == "__main__":
    train_svm()
