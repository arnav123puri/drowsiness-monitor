"""
prepare_dataset.py
Utility to prepare and split dataset into train/val/test folders.
Usage:
    python prepare_dataset.py --source raw_data --output dataset --split 0.7 0.15 0.15

Expected source structure:
    raw_data/
    ├── closed/     # closed eye images
    └── open/       # open eye images
"""
import os
import shutil
import argparse
import random
from pathlib import Path

def split_dataset(source_dir, output_dir, split_ratios=(0.7, 0.15, 0.15), seed=42):
    """
    Split dataset into train/val/test folders.

    Args:
        source_dir: Directory containing class folders
        output_dir: Output directory
        split_ratios: (train, val, test) ratios
        seed: Random seed for reproducibility
    """
    random.seed(seed)

    splits = ['train', 'val', 'test']
    train_ratio, val_ratio, test_ratio = split_ratios

    # Create output structure
    for split in splits:
        os.makedirs(os.path.join(output_dir, split), exist_ok=True)

    # Process each class
    for class_name in sorted(os.listdir(source_dir)):
        class_path = os.path.join(source_dir, class_name)
        if not os.path.isdir(class_path):
            continue

        # Get all images
        images = [f for f in os.listdir(class_path) 
                  if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff'))]
        images.sort()
        random.shuffle(images)

        # Calculate split indices
        n = len(images)
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)
        # Test gets the remainder to avoid rounding issues

        train_images = images[:n_train]
        val_images = images[n_train:n_train + n_val]
        test_images = images[n_train + n_val:]

        # Copy files
        for split, split_images in zip(splits, [train_images, val_images, test_images]):
            split_class_dir = os.path.join(output_dir, split, class_name)
            os.makedirs(split_class_dir, exist_ok=True)

            for img in split_images:
                src = os.path.join(class_path, img)
                dst = os.path.join(split_class_dir, img)
                shutil.copy2(src, dst)

            print(f"[{split}] {class_name}: {len(split_images)} images")

    print(f"\n[INFO] Dataset prepared in '{output_dir}'")
    print(f"[INFO] Split ratios: Train={train_ratio}, Val={val_ratio}, Test={test_ratio}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Prepare dataset splits')
    parser.add_argument('--source', type=str, required=True, help='Source directory with class folders')
    parser.add_argument('--output', type=str, default='dataset', help='Output directory')
    parser.add_argument('--split', type=float, nargs=3, default=[0.7, 0.15, 0.15],
                       help='Train/Val/Test split ratios')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')

    args = parser.parse_args()
    split_dataset(args.source, args.output, tuple(args.split), args.seed)