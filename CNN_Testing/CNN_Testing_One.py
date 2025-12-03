# from keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
# when u use keras.layers, it might give u error message, this is a bug when tensorflow version >= 2.8.0
# also, after keras 2.5.0, cannot use Adam directly, need use adam_v2.adam from keras library
# 神了 现在用的2.10 不需要wsl2版本


import tensorflow as tf
from pathlib import Path
import numpy as np
import random
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout
from tensorflow.keras.layers.experimental.preprocessing import RandomFlip, RandomRotation, RandomZoom
from tensorflow.keras.applications import VGG16
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.applications.vgg16 import preprocess_input
from tensorflow.keras.callbacks import Callback
import matplotlib
# Use non-interactive Agg backend to avoid threading issues
matplotlib.use('Agg')
import matplotlib.pyplot as plt

print("GPUs available:", tf.config.list_physical_devices("GPU"))

# Create results directory if it doesn't exist
results_dir = Path("CNN_Testing/results")
if not results_dir.exists():
    results_dir.mkdir(parents=True, exist_ok=True)

BASE_PATH = r"D:\BoneClassification_S25\CNN_Testing\Bone Renders"
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 100
LEARNING_RATE = 1e-4
VALID_EXTENSIONS = {".jpg", ".jpeg", ".png"}

# Custom callback to record validation accuracy every 10 epochs
class ValidationAccuracyRecorder(Callback):
    def __init__(self, filename, eval_dataset, split_type, split_name):
        super().__init__()
        self.filename = filename
        self.eval_dataset = eval_dataset
        self.split_type = split_type
        self.split_name = split_name
        
        # Create or clear the file
        with open(self.filename, 'w') as f:
            f.write(f"Split {self.split_type} ({self.split_name}) - Validation Accuracy Record\n")
            f.write("="*60 + "\n\n")
            f.write("Epoch\tValidation Accuracy\n")
    
    def on_epoch_end(self, epoch, logs=None):
        # Record validation accuracy every 10 epochs
        if (epoch + 1) % 10 == 0 or epoch == 0 or epoch == 29 or epoch == EPOCHS - 1:
            # Evaluate on validation set
            loss, acc = self.model.evaluate(self.eval_dataset, verbose=0)
            # Append to file
            with open(self.filename, 'a') as f:
                f.write(f"{epoch+1}\t{acc:.6f}\n")
                
            # Also print to console
            print(f"\nEpoch {epoch+1} - Recorded validation accuracy: {acc:.6f}")

# Function to load all folder paths from the base directory
def load_folder_paths():
    base_dir = Path(BASE_PATH)
    box_folders = []
    numbered_folders = []
    
    for folder in base_dir.iterdir():
        if not folder.is_dir():
            continue
            
        folder_name = folder.name
        folder_name_lower = folder_name.lower()
        
        # Skip folders that don't end with '- 0' or '- 1'
        if not (folder_name_lower.endswith("- 0") or folder_name_lower.endswith("- 1")):
            continue
            
        # Determine label (0 for Tibia, 1 for Radius)
        label = 1 if folder_name_lower.endswith("- 1") else 0
        
        # Categorize folder (Box or Numbered)
        if folder_name_lower.startswith("box"):
            box_folders.append((str(folder), label))
        else:
            numbered_folders.append((str(folder), label))
    
    return box_folders, numbered_folders

# Function to get image paths and labels from folders
def get_images_from_folders(folders):
    paths = []
    labels = []
    
    for folder_path, label in folders:
        folder = Path(folder_path)
        image_files = [
            str(img) for img in folder.iterdir()
            if img.suffix.lower() in VALID_EXTENSIONS
        ]
        paths.extend(image_files)
        labels.extend([label] * len(image_files))
        
    return paths, labels

# Get all folders categorized by type and label
box_folders, numbered_folders = load_folder_paths()

# Split folders by label
box_tibia = [f for f, l in box_folders if l == 0]
box_radius = [f for f, l in box_folders if l == 1]
numbered_tibia = [f for f, l in numbered_folders if l == 0]
numbered_radius = [f for f, l in numbered_folders if l == 1]

print(f"Box folders - Tibia: {len(box_tibia)}, Radius: {len(box_radius)}")
print(f"Numbered folders - Tibia: {len(numbered_tibia)}, Radius: {len(numbered_radius)}")

# Function to create dataset splits based on different strategies
def create_split(split_type):
    if split_type == 1:
        # Split 1: Only Box folders
        # 4 folders each for training, 1 each for testing
        random.seed(42)  # For reproducibility
        
        train_tibia = random.sample(box_tibia, min(4, len(box_tibia)))
        train_radius = random.sample(box_radius, min(4, len(box_radius)))
        
        test_tibia = random.sample([f for f in box_tibia if f not in train_tibia], 1) if len(box_tibia) > 4 else []
        test_radius = random.sample([f for f in box_radius if f not in train_radius], 1) if len(box_radius) > 4 else []
        
        train_folders = [(f, 0) for f in train_tibia] + [(f, 1) for f in train_radius]
        test_folders = [(f, 0) for f in test_tibia] + [(f, 1) for f in test_radius]
        
        split_name = "box_only"
        
    elif split_type == 2:
        # Split 2: Mix of Numbered and Box folders
        # 5 numbered + 4 box folders each for training, 1 numbered + 1 box each for testing
        random.seed(42)  # For reproducibility
        
        train_tibia_numbered = random.sample(numbered_tibia, min(5, len(numbered_tibia)))
        train_radius_numbered = random.sample(numbered_radius, min(5, len(numbered_radius)))
        train_tibia_box = random.sample(box_tibia, min(4, len(box_tibia)))
        train_radius_box = random.sample(box_radius, min(4, len(box_radius)))
        
        test_tibia_numbered = random.sample([f for f in numbered_tibia if f not in train_tibia_numbered], 1) if len(numbered_tibia) > 5 else []
        test_radius_numbered = random.sample([f for f in numbered_radius if f not in train_radius_numbered], 1) if len(numbered_radius) > 5 else []
        test_tibia_box = random.sample([f for f in box_tibia if f not in train_tibia_box], 1) if len(box_tibia) > 4 else []
        test_radius_box = random.sample([f for f in box_radius if f not in train_radius_box], 1) if len(box_radius) > 4 else []
        
        train_folders = [(f, 0) for f in train_tibia_numbered + train_tibia_box] + [(f, 1) for f in train_radius_numbered + train_radius_box]
        test_folders = [(f, 0) for f in test_tibia_numbered + test_tibia_box] + [(f, 1) for f in test_radius_numbered + test_radius_box]
        
        split_name = "mixed"
        
    else:  # split_type == 3
        # Split 3: All data, balanced classes
        # Randomly select 2 folders each from tibia and radius as testing set
        random.seed(42)  # For reproducibility
        
        all_tibia = numbered_tibia + box_tibia
        all_radius = numbered_radius + box_radius
        
        # Select 2 folders each for testing
        test_tibia = random.sample(all_tibia, min(2, len(all_tibia)))
        test_radius = random.sample(all_radius, min(2, len(all_radius)))
        
        # Remaining folders for training
        train_tibia = [f for f in all_tibia if f not in test_tibia]
        train_radius = [f for f in all_radius if f not in test_radius]
        
        # Balance training data by downsampling the majority class
        min_count = min(len(train_tibia), len(train_radius))
        if len(train_tibia) > min_count:
            train_tibia = random.sample(train_tibia, min_count)
        if len(train_radius) > min_count:
            train_radius = random.sample(train_radius, min_count)
        
        train_folders = [(f, 0) for f in train_tibia] + [(f, 1) for f in train_radius]
        test_folders = [(f, 0) for f in test_tibia] + [(f, 1) for f in test_radius]
        
        split_name = "all_balanced"
    
    # Get image paths from the selected folders
    train_paths, train_labels = get_images_from_folders(train_folders)
    test_paths, test_labels = get_images_from_folders(test_folders)
    
    # Further split training into train and validation
    indices = list(range(len(train_paths)))
    random.shuffle(indices)
    val_size = int(0.2 * len(indices))
    
    val_indices = indices[:val_size]
    train_indices = indices[val_size:]
    
    val_paths = [train_paths[i] for i in val_indices]
    val_labels = [train_labels[i] for i in val_indices]
    train_paths = [train_paths[i] for i in train_indices]
    train_labels = [train_labels[i] for i in train_indices]
    
    print(f"\nSplit {split_type} ({split_name}):")
    print(f"Training folders: {len(train_folders)} - Tibia: {len([f for f, l in train_folders if l == 0])}, Radius: {len([f for f, l in train_folders if l == 1])}")
    print(f"Testing folders: {len(test_folders)} - Tibia: {len([f for f, l in test_folders if l == 0])}, Radius: {len([f for f, l in test_folders if l == 1])}")
    print(f"Training images: {len(train_paths)} - Tibia: {train_labels.count(0)}, Radius: {train_labels.count(1)}")
    print(f"Validation images: {len(val_paths)} - Tibia: {val_labels.count(0)}, Radius: {val_labels.count(1)}")
    print(f"Testing images: {len(test_paths)} - Tibia: {test_labels.count(0)}, Radius: {test_labels.count(1)}")
    
    return train_paths, train_labels, val_paths, val_labels, test_paths, test_labels, split_name

# Enhanced dataset creation function
def parse_image(path, label):
    img = tf.io.read_file(path)
    img = tf.image.decode_image(img, channels=3)  # Read as RGB directly
    img.set_shape([None, None, 3])
    img = tf.image.resize(img, IMG_SIZE)
    
    # Apply random augmentations during training
    if tf.random.uniform(()) > 0.5:
        img = tf.image.random_contrast(img, lower=0.8, upper=1.2)
    
    if tf.random.uniform(()) > 0.5:
        img = tf.image.random_brightness(img, max_delta=0.2)
    
    img = preprocess_input(img * 255.0)
    return img, label

def create_dataset(paths, labels, augment=False, shuffle=True):
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    ds = ds.map(parse_image, num_parallel_calls=tf.data.AUTOTUNE)

    if shuffle:
        ds = ds.shuffle(buffer_size=len(paths))

    ds = ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

    if augment:
        # Enhanced augmentation
        aug_layers = Sequential([
            RandomFlip("horizontal_and_vertical"),
            RandomRotation(0.2),
            RandomZoom(0.2),
        ])
        ds = ds.map(lambda x, y: (aug_layers(x, training=True), y),
                    num_parallel_calls=tf.data.AUTOTUNE)

    return ds

# Function to visualize a few images from the dataset
def visualize_dataset(dataset, filename, num_images=4):
    # Get a batch of images
    for images, labels in dataset.take(1):  # Take only one batch
        plt.figure(figsize=(15, 4))
        
        # Display some images
        for i in range(min(num_images, len(images))):
            img = images[i].numpy()
            # Convert from preprocessed back to displayable
            img = (img - img.min()) / (img.max() - img.min() + 1e-7)
            
            plt.subplot(1, num_images, i+1)
            plt.imshow(img)
            plt.title(f"Class: {int(labels[i])}")
            plt.axis('off')
        
        plt.tight_layout()
        plt.savefig(filename)
        plt.close('all')  # Close all figures to clean up resources
        break  # Exit after processing one batch

# Main training function
def run_model(split_type):
    # Create data split
    train_paths, train_labels, val_paths, val_labels, test_paths, test_labels, split_name = create_split(split_type)
    
    # Create datasets
    train_ds = create_dataset(train_paths, train_labels, augment=True)
    val_ds = create_dataset(val_paths, val_labels, shuffle=False)
    test_ds = create_dataset(test_paths, test_labels, shuffle=False)
    
    # Create split-specific results directory
    split_results_dir = results_dir / f"split_{split_type}_{split_name}"
    if not split_results_dir.exists():
        split_results_dir.mkdir(parents=True, exist_ok=True)
    
    # Create a file path for validation accuracy records
    val_acc_file = str(split_results_dir / f'validation_accuracy_record.txt')
    
    try:
        # Visualize some processed images
        visualize_dataset(train_ds, str(split_results_dir / 'processed_images.png'), 8)
        print(f"Visualized examples saved to {split_results_dir / 'processed_images.png'}")
    except Exception as e:
        print(f"Warning: Could not visualize images: {e}")
    
    # Create model
    print("\n=== Creating model with VGG16 base ===")
    base_model = VGG16(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
    
    # Freeze base model
    base_model.trainable = False
    print(f"Base model contains {len(base_model.layers)} layers")
    
    # Create model with proper classification head
    model = Sequential([
        base_model,
        GlobalAveragePooling2D(),
        Dense(1024, activation='relu'),
        Dropout(0.5),
        Dense(512, activation='relu'),
        Dropout(0.3),
        Dense(2, activation='softmax')
    ])
    
    # First phase compilation
    initial_learning_rate = LEARNING_RATE
    model.compile(
        optimizer=Adam(learning_rate=initial_learning_rate),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    print("Model architecture:")
    model.summary()
    
    # Create the validation accuracy recorder callback
    val_acc_recorder = ValidationAccuracyRecorder(val_acc_file, val_ds, split_type, split_name)
    
    # First phase: train only the head
    print("\n=== Phase 1: Training with frozen base ===")
    history_frozen = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=30,
        verbose=1,
        callbacks=[val_acc_recorder]
    )
    
    # Evaluate after first phase
    val_loss, val_acc = model.evaluate(val_ds)
    print(f"After first phase - Validation Accuracy: {val_acc:.4f}")
    
    # Second phase: fine-tuning
    print("\n=== Phase 2: Fine-tuning last layers ===")
    # Unfreeze the last 4 convolutional layers of VGG16
    fine_tune_at = len(base_model.layers) - 4
    for layer in base_model.layers[fine_tune_at:]:
        layer.trainable = True
        print(f"Unfreezing layer: {layer.name}")
    
    # Recompile with lower learning rate for fine-tuning
    model.compile(
        optimizer=Adam(learning_rate=1e-5),  # Much lower learning rate
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    # Continue training
    history_fine = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        initial_epoch=30,
        verbose=1,
        callbacks=[val_acc_recorder]
    )
    
    # Combine histories
    history = {}
    for key in history_frozen.history:
        history[key] = history_frozen.history[key] + history_fine.history[key]
    
    # Evaluate final model
    test_loss, test_acc = model.evaluate(test_ds)
    print(f"\nSplit {split_type} ({split_name}) - Test Accuracy: {test_acc:.4f}")
    
    # Add final test accuracy to the validation accuracy record file
    with open(val_acc_file, 'a') as f:
        f.write("\n" + "="*60 + "\n")
        f.write(f"Final Test Accuracy: {test_acc:.6f}\n")
    
    # Plot training history
    try:
        plt.figure(figsize=(12, 5))
        
        # Loss plot
        plt.subplot(1, 2, 1)
        plt.plot(history['loss'], label='Train Loss')
        plt.plot(history['val_loss'], label='Validation Loss')
        plt.axvline(x=30, color='r', linestyle='--', label='Start Fine Tuning')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title(f'Split {split_type} ({split_name}) - Loss')
        plt.legend()
        
        # Accuracy plot
        plt.subplot(1, 2, 2)
        plt.plot(history['accuracy'], label='Train Accuracy')
        plt.plot(history['val_accuracy'], label='Validation Accuracy')
        plt.axvline(x=30, color='r', linestyle='--', label='Start Fine Tuning')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy')
        plt.title(f'Split {split_type} ({split_name}) - Accuracy')
        plt.legend()
        
        plt.tight_layout()
        plt.savefig(str(split_results_dir / 'training_history.png'))
        plt.close('all')  # Close all figures to clean up resources
    except Exception as e:
        print(f"Warning: Could not generate plots: {e}")
    
    # Save a results summary
    with open(str(split_results_dir / 'results_summary.txt'), 'w') as f:
        f.write(f"Split {split_type} ({split_name}) Results\n")
        f.write("="*40 + "\n\n")
        
        f.write("Dataset Statistics:\n")
        f.write(f"Training images: {len(train_paths)} - Tibia: {train_labels.count(0)}, Radius: {train_labels.count(1)}\n")
        f.write(f"Validation images: {len(val_paths)} - Tibia: {val_labels.count(0)}, Radius: {val_labels.count(1)}\n")
        f.write(f"Testing images: {len(test_paths)} - Tibia: {test_labels.count(0)}, Radius: {test_labels.count(1)}\n\n")
        
        f.write("Final Performance:\n")
        f.write(f"Test Loss: {test_loss:.4f}\n")
        f.write(f"Test Accuracy: {test_acc:.4f}\n")
    
    return model, history, test_acc

if __name__ == "__main__":
    # Run models for all three split types
    for split_type in [1, 2, 3]:
        print(f"\n{'='*50}")
        print(f"Running model with split type {split_type}")
        print(f"{'='*50}\n")
        run_model(split_type)
