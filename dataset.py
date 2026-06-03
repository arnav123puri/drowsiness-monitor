"""
dataset.py
Dataset handling, preprocessing, and augmentation for eye state classification.
Expected structure:
    dataset/
    ├── train/
    │   ├── closed/     # closed eye images
    │   └── open/       # open eye images
    ├── val/
    │   ├── closed/
    │   └── open/
    └── test/
        ├── closed/
        └── open/
"""
import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image

# Image preprocessing constants
IMG_SIZE = 64
MEAN = [0.5]
STD = [0.5]

# Training transforms with augmentation
train_transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=10),
    transforms.RandomAffine(degrees=0, translate=(0.05, 0.05)),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=MEAN, std=STD)
])

# Validation/Test transforms (no augmentation)
val_transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=MEAN, std=STD)
])

class EyeDataset(Dataset):
    """
    Custom Dataset for eye state classification.
    Supports both folder-based and CSV-based loading.
    """
    def __init__(self, root_dir, transform=None, class_names=None):
        """
        Args:
            root_dir: Path to dataset folder (e.g., 'dataset/train')
            transform: torchvision transforms
            class_names: List of class folder names ['closed', 'open']
        """
        self.root_dir = root_dir
        self.transform = transform
        self.samples = []
        self.labels = []

        # Auto-detect class folders if not provided
        if class_names is None:
            class_names = sorted([d for d in os.listdir(root_dir) 
                                  if os.path.isdir(os.path.join(root_dir, d))])

        self.class_names = class_names
        self.class_to_idx = {cls: idx for idx, cls in enumerate(class_names)}

        # Load all image paths and labels
        for class_name in class_names:
            class_dir = os.path.join(root_dir, class_name)
            if not os.path.exists(class_dir):
                continue

            for img_name in os.listdir(class_dir):
                if img_name.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff')):
                    img_path = os.path.join(class_dir, img_name)
                    self.samples.append(img_path)
                    self.labels.append(self.class_to_idx[class_name])

        print(f"[Dataset] Loaded {len(self.samples)} images from {root_dir}")
        print(f"[Dataset] Classes: {self.class_names}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path = self.samples[idx]
        label = self.labels[idx]

        # Load image
        image = Image.open(img_path).convert('L')  # Convert to grayscale

        if self.transform:
            image = self.transform(image)

        return image, label

    def get_class_distribution(self):
        """Return class distribution for analysis."""
        unique, counts = np.unique(self.labels, return_counts=True)
        return {self.class_names[i]: count for i, count in zip(unique, counts)}


def get_data_loaders(data_dir, batch_size=32, num_workers=4, pin_memory=True):
    """
    Create train/val/test DataLoaders from dataset directory.

    Args:
        data_dir: Root dataset directory containing train/val/test folders
        batch_size: Batch size for all loaders
        num_workers: Number of worker processes for data loading
        pin_memory: Speed up CPU->GPU transfer

    Returns:
        train_loader, val_loader, test_loader
    """
    train_dir = os.path.join(data_dir, 'train')
    val_dir = os.path.join(data_dir, 'val')
    test_dir = os.path.join(data_dir, 'test')

    # Detect class names from train folder
    class_names = sorted([d for d in os.listdir(train_dir) 
                          if os.path.isdir(os.path.join(train_dir, d))])

    # Create datasets
    train_dataset = EyeDataset(train_dir, transform=train_transform, class_names=class_names)
    val_dataset = EyeDataset(val_dir, transform=val_transform, class_names=class_names)
    test_dataset = EyeDataset(test_dir, transform=val_transform, class_names=class_names)

    # Print distributions
    print(f"\n[DataLoader] Train distribution: {train_dataset.get_class_distribution()}")
    print(f"[DataLoader] Val distribution: {val_dataset.get_class_distribution()}")
    print(f"[DataLoader] Test distribution: {test_dataset.get_class_distribution()}")

    # Create loaders
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=pin_memory, drop_last=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin_memory
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin_memory
    )

    return train_loader, val_loader, test_loader, class_names


def preprocess_eye_frame(frame, eye_coords=None):
    """
    Preprocess a single eye frame for model inference.

    Args:
        frame: numpy array (BGR from OpenCV) or grayscale
        eye_coords: (x, y, w, h) bounding box (optional)

    Returns:
        tensor: Preprocessed tensor ready for model (1, 1, 64, 64)
    """
    if eye_coords is not None:
        x, y, w, h = eye_coords
        frame = frame[y:y+h, x:x+w]

    # Convert to grayscale if needed
    if len(frame.shape) == 3:
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Resize and normalize
    frame = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))
    frame = frame.astype(np.float32) / 255.0
    frame = (frame - MEAN[0]) / STD[0]

    # Convert to tensor (1, 1, H, W)
    tensor = torch.from_numpy(frame).unsqueeze(0).unsqueeze(0)
    return tensor


if __name__ == "__main__":
    # Test dataset loading
    import sys
    if len(sys.argv) > 1:
        data_dir = sys.argv[1]
    else:
        data_dir = "dataset"

    if os.path.exists(data_dir):
        train_loader, val_loader, test_loader, classes = get_data_loaders(data_dir, batch_size=8)

        # Test one batch
        images, labels = next(iter(train_loader))
        print(f"\nBatch shape: {images.shape}")
        print(f"Labels: {labels}")
        print(f"Label meanings: {[classes[l] for l in labels.tolist()]}")
    else:
        print(f"Dataset directory '{data_dir}' not found. Create it first.")