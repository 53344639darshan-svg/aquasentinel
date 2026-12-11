import argparse
import json
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from models.Unet_model import UNet
from modules.dataset import AquaSentinelDataset
from modules.evaluation import evaluate_model_on_loader, metrics_from_confusion_matrix


# ==========================================
# CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "custom_dataset" / "processed"
MODEL_DIR = BASE_DIR / "saved_models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "aquasentinel_unet.pth"
HISTORY_PATH = MODEL_DIR / "training_history.json"
EVAL_METRICS_PATH = MODEL_DIR / "evaluation_metrics.json"

DEVICE = torch.device("cpu")

IMAGE_SIZE = 256
BATCH_SIZE = 8
EPOCHS = 14
LEARNING_RATE = 0.0012
BASE_CHANNELS = 16
NUM_CLASSES = 4
RANDOM_SEED = 42

CLASS_NAMES = {
    0: "Background / Normal",
    1: "Corrosion",
    2: "Crack",
    3: "Coating Damage",
}


def set_seed(seed=RANDOM_SEED):
    """Set reproducible random seeds for Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class CombinedSegmentationLoss(nn.Module):
    """Weighted Cross-Entropy + Soft Dice Loss tuned for thin cracks and boundary precision."""

    def __init__(self, class_weights, num_classes=4, ce_weight=0.45, dice_weight=0.55):
        super().__init__()
        self.ce = nn.CrossEntropyLoss(weight=class_weights)
        self.num_classes = num_classes
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight

    def forward(self, logits, targets):
        ce_loss = self.ce(logits, targets)

        probs = F.softmax(logits, dim=1)
        targets_one_hot = F.one_hot(targets, num_classes=self.num_classes).permute(0, 3, 1, 2).float()

        dims = (0, 2, 3)
        intersection = torch.sum(probs * targets_one_hot, dims)
        cardinality = torch.sum(probs + targets_one_hot, dims)
        dice_per_class = (2.0 * intersection + 1e-5) / (cardinality + 1e-5)
        dice_weights = torch.tensor([0.5, 1.5, 2.2, 1.5], dtype=logits.dtype, device=logits.device)
        weighted_dice = torch.sum(dice_per_class * dice_weights) / torch.sum(dice_weights)
        dice_loss = 1.0 - weighted_dice

        return self.ce_weight * ce_loss + self.dice_weight * dice_loss


# ==========================================
# LOAD DATASETS
# ==========================================

def load_datasets(batch_size=BATCH_SIZE, image_size=IMAGE_SIZE):
    train_dataset = AquaSentinelDataset(DATASET_DIR, "train", image_size, augment=True)
    validation_dataset = AquaSentinelDataset(DATASET_DIR, "validation", image_size, augment=False)
    test_dataset = AquaSentinelDataset(DATASET_DIR, "test", image_size, augment=False)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    return train_loader, validation_loader, test_loader


# ==========================================
# TRAINING & VALIDATION FUNCTIONS
# ==========================================

def train_one_epoch(model, loader, criterion, optimizer, max_batches=None):
    model.train()
    total_loss = 0.0
    batches_run = 0

    for batch_idx, (images, masks) in enumerate(loader):
        images = images.to(DEVICE)
        masks = masks.to(DEVICE)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, masks)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        batches_run += 1

        if max_batches is not None and (batch_idx + 1) >= max_batches:
            break

    return total_loss / max(1, batches_run)


def validate(model, loader, criterion, max_batches=None):
    model.eval()
    total_loss = 0.0
    batches_run = 0
    cm = torch.zeros((NUM_CLASSES, NUM_CLASSES), dtype=torch.int64)

    with torch.no_grad():
        for batch_idx, (images, masks) in enumerate(loader):
            images = images.to(DEVICE)
            masks = masks.to(DEVICE)

            outputs = model(images)
            loss = criterion(outputs, masks)
            total_loss += loss.item()
            batches_run += 1

            preds = torch.argmax(outputs, dim=1).cpu().reshape(-1)
            targets = masks.cpu().reshape(-1)
            indices = targets * NUM_CLASSES + preds
            cm += torch.bincount(indices, minlength=NUM_CLASSES * NUM_CLASSES).reshape(NUM_CLASSES, NUM_CLASSES)

            if max_batches is not None and (batch_idx + 1) >= max_batches:
                break

    metrics = metrics_from_confusion_matrix(cm, num_classes=NUM_CLASSES)
    return total_loss / max(1, batches_run), metrics


# ==========================================
# MAIN TRAINING PROCESS
# ==========================================

def main(epochs=EPOCHS, batch_size=BATCH_SIZE, learning_rate=LEARNING_RATE, max_batches=None, save_artifacts=True):
    set_seed(RANDOM_SEED)

    print("\n================================")
    print(" AQUASENTINEL AI TRAINING")
    print("================================")

    if not DATASET_DIR.exists():
        raise FileNotFoundError(f"Dataset folder not found: {DATASET_DIR}")

    train_loader, validation_loader, test_loader = load_datasets(
        batch_size=batch_size,
        image_size=IMAGE_SIZE,
    )

    model = UNet(
        in_channels=3,
        num_classes=NUM_CLASSES,
        base_channels=BASE_CHANNELS,
    ).to(DEVICE)

    class_weights = torch.tensor([0.45, 2.8, 8.5, 3.0], dtype=torch.float32, device=DEVICE)
    criterion = CombinedSegmentationLoss(class_weights=class_weights, num_classes=NUM_CLASSES)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
        weight_decay=1e-5,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(1, epochs),
        eta_min=2e-5,
    )

    best_validation_loss = float("inf")
    best_val_dice = -1.0
    history = []

    print("\nDevice:", DEVICE)
    print("Model base channels:", BASE_CHANNELS)
    print("Total parameters:", sum(p.numel() for p in model.parameters()))
    print("Training samples:", len(train_loader.dataset))
    print("Validation samples:", len(validation_loader.dataset))
    print("Test samples:", len(test_loader.dataset))
    print("Epochs:", epochs)

    start_time = time.time()

    for epoch in range(epochs):
        epoch_start = time.time()
        train_loss = train_one_epoch(
            model, train_loader, criterion, optimizer, max_batches=max_batches
        )
        validation_loss, val_metrics = validate(
            model, validation_loader, criterion, max_batches=max_batches
        )
        scheduler.step()

        val_macro_dice = val_metrics["macro_defect_avg"]["dice"]
        val_macro_iou = val_metrics["macro_defect_avg"]["iou"]
        epoch_time = time.time() - epoch_start

        epoch_record = {
            "epoch": epoch + 1,
            "train_loss": round(float(train_loss), 5),
            "val_loss": round(float(validation_loss), 5),
            "val_pixel_accuracy": round(float(val_metrics["accuracy"]), 5),
            "val_macro_defect_dice": round(float(val_macro_dice), 5),
            "val_macro_defect_iou": round(float(val_macro_iou), 5),
            "learning_rate": round(float(optimizer.param_groups[0]["lr"]), 6),
            "duration_seconds": round(epoch_time, 2),
        }
        history.append(epoch_record)

        print(
            f"\nEpoch [{epoch + 1}/{epochs}] ({epoch_time:.1f}s) | "
            f"Train Loss: {train_loss:.4f} | Val Loss: {validation_loss:.4f} | "
            f"Val Defect Dice: {val_macro_dice:.4f} | Val Defect IoU: {val_macro_iou:.4f} | "
            f"LR: {optimizer.param_groups[0]['lr']:.6f}",
            flush=True,
        )

        improved = (val_macro_dice > best_val_dice) or (
            abs(val_macro_dice - best_val_dice) < 1e-6 and validation_loss < best_validation_loss
        )
        if improved and save_artifacts:
            best_val_dice = val_macro_dice
            best_validation_loss = validation_loss

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "in_channels": 3,
                    "num_classes": NUM_CLASSES,
                    "base_channels": BASE_CHANNELS,
                    "image_size": IMAGE_SIZE,
                    "epoch": epoch + 1,
                    "best_validation_loss": float(best_validation_loss),
                    "best_validation_macro_dice": float(best_val_dice),
                    "class_names": CLASS_NAMES,
                    "seed": RANDOM_SEED,
                    "trained_at": datetime.now().isoformat(timespec="seconds"),
                    "dataset_note": (
                        "Trained on 350 synthetic procedural images with training augmentation "
                        "(75 validation, 75 held-out test). Not validated on real underwater photographs."
                    ),
                },
                MODEL_PATH,
            )
            print("Best model checkpoint saved!", flush=True)

    total_time = time.time() - start_time
    print(f"\nTraining loop completed in {total_time:.1f}s.", flush=True)

    if save_artifacts and MODEL_PATH.exists() and MODEL_PATH.stat().st_size > 0:
        from modules.inference import load_segmentation_model
        best_model, meta = load_segmentation_model(MODEL_PATH, device="cpu")
        test_metrics = evaluate_model_on_loader(best_model, test_loader, device="cpu", num_classes=NUM_CLASSES)

        with open(HISTORY_PATH, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "seed": RANDOM_SEED,
                    "epochs": epochs,
                    "batch_size": batch_size,
                    "learning_rate": learning_rate,
                    "base_channels": BASE_CHANNELS,
                    "image_size": IMAGE_SIZE,
                    "total_training_seconds": round(total_time, 2),
                    "best_epoch": meta.get("epoch"),
                    "best_validation_loss": meta.get("best_validation_loss"),
                    "best_validation_macro_dice": meta.get("best_validation_macro_dice"),
                    "history": history,
                },
                f,
                indent=2,
            )

        eval_payload = {
            "evaluated_at": datetime.now().isoformat(timespec="seconds"),
            "checkpoint_path": str(MODEL_PATH),
            "checkpoint_size_bytes": MODEL_PATH.stat().st_size,
            "best_epoch": meta.get("epoch"),
            "split": "test",
            "num_test_samples": len(test_loader.dataset),
            "dataset_type": "Synthetic procedural pipeline images (AS_SYN_*)",
            "real_world_validation": False,
            "disclaimer": (
                "Measured on 75 held-out synthetic procedural test pairs. "
                "These metrics verify segmentation capability on the synthetic dataset only "
                "and do NOT represent accuracy on real underwater photographs."
            ),
            "metrics": test_metrics,
        }
        with open(EVAL_METRICS_PATH, "w", encoding="utf-8") as f:
            json.dump(eval_payload, f, indent=2)

        print("\n================================")
        print(" HELD-OUT TEST SPLIT EVALUATION")
        print("================================")
        print(f"Pixel Accuracy: {test_metrics['accuracy'] * 100:.2f}%")
        print(
            f"Macro Defect Avg -> Precision: {test_metrics['macro_defect_avg']['precision']:.4f}, "
            f"Recall: {test_metrics['macro_defect_avg']['recall']:.4f}, "
            f"F1/Dice: {test_metrics['macro_defect_avg']['dice']:.4f}, "
            f"IoU: {test_metrics['macro_defect_avg']['iou']:.4f}"
        )
        for cls_name in ("Corrosion", "Crack", "Coating Damage"):
            m = test_metrics[cls_name]
            print(
                f"  {cls_name}: Precision={m['precision']:.4f}, Recall={m['recall']:.4f}, "
                f"F1={m['f1']:.4f}, Dice={m['dice']:.4f}, IoU={m['iou']:.4f}"
            )
        print("Model saved at:", MODEL_PATH, f"({MODEL_PATH.stat().st_size:,} bytes)")
        print("History saved at:", HISTORY_PATH)
        print("Test metrics saved at:", EVAL_METRICS_PATH)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train AquaSentinel U-Net segmentation model.")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument("--max-batches", type=int, default=None, help="Limit batches per epoch for smoke tests.")
    parser.add_argument("--no-save", action="store_true", help="Do not overwrite checkpoint/metrics during smoke test.")
    args = parser.parse_args()

    main(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        max_batches=args.max_batches,
        save_artifacts=not args.no_save,
    )
