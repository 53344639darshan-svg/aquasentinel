from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from models.Unet_model import UNet


BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = BASE_DIR / "saved_models" / "aquasentinel_unet.pth"

DEFECT_CLASSES = {
    0: {
        "name": "Background / Normal",
        "key": "background",
        "bgr": (0, 0, 0),
        "rgb": (0, 0, 0),
        "hex": "#64748B",
    },
    1: {
        "name": "Corrosion",
        "key": "corrosion",
        "bgr": (34, 87, 255),
        "rgb": (255, 87, 34),
        "hex": "#FF5722",
    },
    2: {
        "name": "Crack",
        "key": "crack",
        "bgr": (0, 235, 255),
        "rgb": (255, 235, 0),
        "hex": "#FFEB00",
    },
    3: {
        "name": "Coating Damage",
        "key": "coating_damage",
        "bgr": (220, 50, 220),
        "rgb": (220, 50, 220),
        "hex": "#DC32DC",
    },
}


def inspect_checkpoint(checkpoint_path=None):
    """Return status metadata about a checkpoint file without trusting empty files."""
    path = Path(checkpoint_path) if checkpoint_path else DEFAULT_MODEL_PATH
    if not path.exists():
        return {"exists": False, "valid": False, "size_bytes": 0, "path": str(path), "reason": "Checkpoint file does not exist."}
    size_bytes = path.stat().st_size
    if size_bytes == 0:
        return {"exists": True, "valid": False, "size_bytes": 0, "path": str(path), "reason": "Checkpoint file is 0 bytes (untrained placeholder)."}
    return {"exists": True, "valid": True, "size_bytes": size_bytes, "path": str(path), "reason": "Checkpoint file found."}


def load_segmentation_model(checkpoint_path=None, device="cpu"):
    """Load a trained AquaSentinel U-Net checkpoint safely for CPU inference."""
    path = Path(checkpoint_path) if checkpoint_path else DEFAULT_MODEL_PATH
    status = inspect_checkpoint(path)
    if not status["valid"]:
        raise FileNotFoundError(status["reason"])

    checkpoint = torch.load(path, map_location=torch.device(device), weights_only=False)

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
        num_classes = int(checkpoint.get("num_classes", 4))
        in_channels = int(checkpoint.get("in_channels", 3))
        base_channels = int(checkpoint.get("base_channels", 16))
        image_size = int(checkpoint.get("image_size", 256))
        metadata = {k: v for k, v in checkpoint.items() if k != "model_state_dict"}
    else:
        state_dict = checkpoint
        num_classes = 4
        in_channels = 3
        first_weight = state_dict.get("encoder1.block.0.weight")
        base_channels = int(first_weight.shape[0]) if first_weight is not None else 16
        image_size = 256
        metadata = {}

    model = UNet(
        in_channels=in_channels,
        num_classes=num_classes,
        base_channels=base_channels,
    ).to(torch.device(device))

    model.load_state_dict(state_dict)
    model.eval()

    metadata.update({
        "checkpoint_path": str(path),
        "checkpoint_size_bytes": path.stat().st_size,
        "image_size": image_size,
        "base_channels": base_channels,
        "num_classes": num_classes,
    })
    return model, metadata


def preprocess_bgr_image(image_bgr, image_size=256):
    """Convert an OpenCV BGR image into a normalized [1, 3, H, W] float tensor."""
    if image_bgr is None or not isinstance(image_bgr, np.ndarray) or image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
        raise ValueError("Expected a valid 3-channel BGR image.")

    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb).resize((image_size, image_size), Image.Resampling.BILINEAR)
    arr = np.asarray(pil_img, dtype=np.float32) / 255.0
    arr = np.transpose(arr, (2, 0, 1))
    return torch.from_numpy(arr.copy()).unsqueeze(0).float()


def _remove_tiny_speckles(pred_mask):
    """Remove isolated single-pixel/tiny false-positive noise blobs while preserving thin cracks."""
    cleaned = pred_mask.copy()
    min_areas = {1: 8, 2: 3, 3: 8}
    for class_id, min_area in min_areas.items():
        binary = (cleaned == class_id).astype(np.uint8)
        if not np.any(binary):
            continue
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        for lbl_idx in range(1, num_labels):
            if stats[lbl_idx, cv2.CC_STAT_AREA] < min_area:
                cleaned[labels == lbl_idx] = 0
    return cleaned


def predict_defect_mask(
    model,
    image_bgr,
    image_size=256,
    device="cpu",
    use_tta=True,
    clean_speckles=True,
):
    """Run U-Net segmentation inference (with optional 2-view TTA) and return mask, confidence map, and statistics."""
    orig_h, orig_w = image_bgr.shape[:2]
    input_tensor = preprocess_bgr_image(image_bgr, image_size=image_size).to(torch.device(device))

    model.eval()
    with torch.no_grad():
        logits = model(input_tensor)
        probs = F.softmax(logits, dim=1)
        if use_tta:
            flipped_input = torch.flip(input_tensor, dims=[3])
            flipped_logits = model(flipped_input)
            flipped_probs = torch.flip(F.softmax(flipped_logits, dim=1), dims=[3])
            probs = 0.5 * (probs + flipped_probs)

        probs_resized = F.interpolate(
            probs,
            size=(orig_h, orig_w),
            mode="bilinear",
            align_corners=False,
        )
        probs_np = probs_resized.squeeze(0).cpu().numpy()

    pred_mask = np.argmax(probs_np, axis=0).astype(np.uint8)
    if clean_speckles:
        pred_mask = _remove_tiny_speckles(pred_mask)
    confidence_map = np.max(probs_np, axis=0).astype(np.float32)
    stats = compute_defect_statistics(pred_mask, confidence_map=confidence_map)

    return {
        "pred_mask": pred_mask,
        "confidence_map": confidence_map,
        "statistics": stats,
    }


def create_segmentation_overlay(image_bgr, pred_mask, alpha=0.50, draw_contours=True):
    """Create a colour-coded defect segmentation overlay (BGR) with optional crisp boundary contours."""
    if image_bgr.shape[:2] != pred_mask.shape[:2]:
        pred_mask = cv2.resize(
            pred_mask,
            (image_bgr.shape[1], image_bgr.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        )

    overlay = image_bgr.copy()
    color_layer = image_bgr.copy()

    defect_mask = pred_mask > 0
    for class_id in (1, 2, 3):
        color_layer[pred_mask == class_id] = DEFECT_CLASSES[class_id]["bgr"]

    blended = cv2.addWeighted(image_bgr, 1.0 - alpha, color_layer, alpha, 0)
    overlay[defect_mask] = blended[defect_mask]

    if draw_contours:
        for class_id in (1, 2, 3):
            binary = (pred_mask == class_id).astype(np.uint8)
            if np.any(binary):
                contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(overlay, contours, -1, DEFECT_CLASSES[class_id]["bgr"], 1)

    return overlay


def compute_defect_statistics(pred_mask, confidence_map=None):
    """Calculate pixel counts, area percentages, and softmax confidence per class."""
    total_pixels = int(pred_mask.size)
    if total_pixels == 0:
        raise ValueError("Predicted mask is empty.")

    class_stats = {}
    total_defect_pixels = 0
    detected_classes = []

    for class_id, info in DEFECT_CLASSES.items():
        mask_c = pred_mask == class_id
        pixel_count = int(np.count_nonzero(mask_c))
        area_pct = (pixel_count / total_pixels) * 100.0
        mean_conf = (
            float(np.mean(confidence_map[mask_c])) * 100.0
            if (confidence_map is not None and pixel_count > 0)
            else None
        )

        class_stats[info["key"]] = {
            "class_id": class_id,
            "name": info["name"],
            "pixels": pixel_count,
            "percentage": round(area_pct, 4),
            "detected": pixel_count > 0,
            "mean_confidence_pct": round(mean_conf, 2) if mean_conf is not None else None,
        }

        if class_id > 0 and pixel_count > 0:
            total_defect_pixels += pixel_count
            detected_classes.append(info["name"])

    total_defect_pct = (total_defect_pixels / total_pixels) * 100.0
    overall_mean_conf = (
        float(np.mean(confidence_map)) * 100.0
        if confidence_map is not None
        else None
    )
    defect_only_mask = pred_mask > 0
    defect_mean_conf = (
        float(np.mean(confidence_map[defect_only_mask])) * 100.0
        if (confidence_map is not None and np.any(defect_only_mask))
        else None
    )

    return {
        "total_pixels": total_pixels,
        "total_defect_pixels": total_defect_pixels,
        "total_defect_percentage": round(total_defect_pct, 4),
        "detected_classes": detected_classes,
        "overall_mean_confidence_pct": round(overall_mean_conf, 2) if overall_mean_conf is not None else None,
        "defect_mean_confidence_pct": round(defect_mean_conf, 2) if defect_mean_conf is not None else None,
        "classes": class_stats,
    }
