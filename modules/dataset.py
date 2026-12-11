from pathlib import Path
import random

import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image, ImageEnhance


class AquaSentinelDataset(Dataset):

    def __init__(self, root_dir, split, image_size=256, augment=False):

        self.root_dir = Path(root_dir)
        self.split = split
        self.image_size = image_size
        self.augment = augment

        self.image_dir = (
            self.root_dir / split / "images"
        )

        self.mask_dir = (
            self.root_dir / split / "masks"
        )

        if not self.image_dir.exists():
            raise FileNotFoundError(
                f"Image folder not found: {self.image_dir}"
            )

        if not self.mask_dir.exists():
            raise FileNotFoundError(
                f"Mask folder not found: {self.mask_dir}"
            )

        self.image_paths = sorted(
            p for p in self.image_dir.iterdir()
            if p.suffix.lower() in {
                ".png", ".jpg", ".jpeg", ".bmp"
            }
        )

        self.samples = []

        for image_path in self.image_paths:

            mask_path = self.mask_dir / (
                image_path.stem + "_mask.png"
            )

            if not mask_path.exists():
                mask_path = self.mask_dir / (
                    image_path.stem + ".png"
                )

            if mask_path.exists():
                self.samples.append(
                    (image_path, mask_path)
                )

        if not self.samples:
            raise RuntimeError(
                f"No matching image-mask pairs in {split}"
            )

        print(
            f"{split.upper()} dataset loaded: "
            f"{len(self.samples)} pairs"
        )

    def __len__(self):
        return len(self.samples)

    def _apply_training_augmentation(self, image, mask):
        """Apply synchronized flips and gentle brightness/contrast jitter (train only)."""
        if random.random() < 0.5:
            image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            mask = mask.transpose(Image.Transpose.FLIP_LEFT_RIGHT)

        if random.random() < 0.5:
            image = image.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
            mask = mask.transpose(Image.Transpose.FLIP_TOP_BOTTOM)

        if random.random() < 0.5:
            image = ImageEnhance.Brightness(image).enhance(random.uniform(0.90, 1.10))
            image = ImageEnhance.Contrast(image).enhance(random.uniform(0.90, 1.10))

        return image, mask

    def __getitem__(self, index):

        image_path, mask_path = self.samples[index]

        # Load RGB image
        image = Image.open(image_path).convert("RGB")
        if image.size != (self.image_size, self.image_size):
            image = image.resize(
                (self.image_size, self.image_size),
                Image.Resampling.BILINEAR
            )

        # Load segmentation mask using nearest-neighbor resizing
        mask = Image.open(mask_path).convert("L")
        if mask.size != (self.image_size, self.image_size):
            mask = mask.resize(
                (self.image_size, self.image_size),
                Image.Resampling.NEAREST
            )

        if self.augment:
            image, mask = self._apply_training_augmentation(image, mask)

        image_array = np.array(
            image,
            dtype=np.float32
        ) / 255.0

        # Convert image to [C, H, W]
        image_array = np.transpose(
            image_array,
            (2, 0, 1)
        )

        mask_array = np.array(
            mask,
            dtype=np.int64
        )

        # Convert to PyTorch tensors
        image_tensor = torch.from_numpy(
            image_array.copy()
        ).float()

        mask_tensor = torch.from_numpy(
            mask_array.copy()
        ).long()

        return image_tensor, mask_tensor


# ==========================================
# QUICK DATASET TEST
# ==========================================

if __name__ == "__main__":

    BASE_DIR = Path(__file__).resolve().parent.parent

    DATASET_DIR = (
        BASE_DIR / "custom_dataset" / "processed"
    )

    train_dataset = AquaSentinelDataset(
        DATASET_DIR,
        "train",
        augment=True
    )

    image, mask = train_dataset[0]

    print("\nDataset test successful!")

    print("Image shape:", image.shape)
    print("Mask shape:", mask.shape)

    print(
        "Mask classes:",
        torch.unique(mask).tolist()
    )
