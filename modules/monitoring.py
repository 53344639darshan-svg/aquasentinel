import json
import uuid
from datetime import datetime
from pathlib import Path

import cv2

from modules.database import (
    get_inspection_by_code,
    init_db,
    insert_inspection,
    list_inspections,
)


BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "output"
ORIGINALS_DIR = OUTPUT_DIR / "originals"
ENHANCED_DIR = OUTPUT_DIR / "enhanced_images"
PREDICTIONS_DIR = OUTPUT_DIR / "predictions"
REPORTS_DIR = OUTPUT_DIR / "reports"


def ensure_output_directories():
    """Ensure local output directories exist."""
    for folder in (ORIGINALS_DIR, ENHANCED_DIR, PREDICTIONS_DIR, REPORTS_DIR):
        folder.mkdir(parents=True, exist_ok=True)


def generate_inspection_code():
    """Create a unique, human-readable inspection identifier."""
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    suffix = uuid.uuid4().hex[:4].upper()
    return f"AS-INSP-{stamp}-{suffix}"


def _resolve_stored_path(path_str):
    """Resolve stored relative or absolute image paths safely."""
    p = Path(path_str)
    if p.is_absolute():
        return p
    return BASE_DIR / p


def save_inspection_record(
    original_bgr,
    enhanced_bgr,
    pred_mask,
    overlay_bgr,
    defect_stats,
    original_quality,
    enhanced_quality,
    structure_name,
    surface_region,
    enhancement_mode,
    source_filename="",
    scale_note="",
    lighting_condition="",
    model_checkpoint="",
    notes="",
    db_path=None,
):
    """Persist inspection images and metrics locally and store metadata in SQLite."""
    ensure_output_directories()
    init_db(db_path)

    code = generate_inspection_code()
    created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    height, width = original_bgr.shape[:2]

    orig_rel = Path("output") / "originals" / f"{code}_original.png"
    enh_rel = Path("output") / "enhanced_images" / f"{code}_enhanced.png"
    mask_rel = Path("output") / "predictions" / f"{code}_mask.png"
    overlay_rel = Path("output") / "predictions" / f"{code}_overlay.png"

    cv2.imwrite(str(BASE_DIR / orig_rel), original_bgr)
    cv2.imwrite(str(BASE_DIR / enh_rel), enhanced_bgr)
    cv2.imwrite(str(BASE_DIR / mask_rel), pred_mask)
    cv2.imwrite(str(BASE_DIR / overlay_rel), overlay_bgr)

    classes = defect_stats["classes"]
    warnings_payload = {
        "original": original_quality.get("warnings", []),
        "enhanced": enhanced_quality.get("warnings", []),
    }

    record = {
        "inspection_code": code,
        "created_at": created_at,
        "structure_name": structure_name.strip() or "Unspecified Metallic Structure",
        "surface_region": surface_region.strip() or "General Surface",
        "scale_note": scale_note.strip(),
        "lighting_condition": lighting_condition.strip(),
        "enhancement_mode": enhancement_mode,
        "source_filename": source_filename,
        "image_width": int(width),
        "image_height": int(height),
        "original_image_path": str(orig_rel).replace("\\", "/"),
        "enhanced_image_path": str(enh_rel).replace("\\", "/"),
        "pred_mask_path": str(mask_rel).replace("\\", "/"),
        "overlay_image_path": str(overlay_rel).replace("\\", "/"),
        "original_blur_score": float(original_quality["blur_score"]),
        "original_contrast_score": float(original_quality["contrast_score"]),
        "enhanced_blur_score": float(enhanced_quality["blur_score"]),
        "enhanced_contrast_score": float(enhanced_quality["contrast_score"]),
        "quality_warnings_json": json.dumps(warnings_payload),
        "detected_classes_json": json.dumps(defect_stats["detected_classes"]),
        "corrosion_pixels": int(classes["corrosion"]["pixels"]),
        "corrosion_pct": float(classes["corrosion"]["percentage"]),
        "crack_pixels": int(classes["crack"]["pixels"]),
        "crack_pct": float(classes["crack"]["percentage"]),
        "coating_damage_pixels": int(classes["coating_damage"]["pixels"]),
        "coating_damage_pct": float(classes["coating_damage"]["percentage"]),
        "total_defect_pixels": int(defect_stats["total_defect_pixels"]),
        "total_defect_pct": float(defect_stats["total_defect_percentage"]),
        "overall_confidence_pct": defect_stats.get("overall_mean_confidence_pct"),
        "defect_confidence_pct": defect_stats.get("defect_mean_confidence_pct"),
        "model_checkpoint": str(model_checkpoint),
        "notes": notes.strip(),
    }

    insert_inspection(record, db_path=db_path)
    return get_inspection_by_code(code, db_path=db_path)


def assess_comparability(previous_record, current_record):
    """
    Determine whether two inspection records are directly comparable, approximate,
    or not directly comparable based on structure, region, resolution, scale, and image quality.
    """
    reasons = []
    severe_mismatch = False
    approximate_flag = False

    prev_struct = (previous_record.get("structure_name") or "").strip().lower()
    curr_struct = (current_record.get("structure_name") or "").strip().lower()
    if prev_struct != curr_struct:
        severe_mismatch = True
        reasons.append(
            f"Different structures ('{previous_record.get('structure_name')}' vs '{current_record.get('structure_name')}')."
        )

    prev_region = (previous_record.get("surface_region") or "").strip().lower()
    curr_region = (current_record.get("surface_region") or "").strip().lower()
    if prev_region != curr_region:
        severe_mismatch = True
        reasons.append(
            f"Different surface regions ('{previous_record.get('surface_region')}' vs '{current_record.get('surface_region')}')."
        )

    prev_dims = (previous_record.get("image_width"), previous_record.get("image_height"))
    curr_dims = (current_record.get("image_width"), current_record.get("image_height"))
    if prev_dims != curr_dims:
        approximate_flag = True
        reasons.append(
            f"Image dimensions differ ({prev_dims[0]}x{prev_dims[1]} vs {curr_dims[0]}x{curr_dims[1]})."
        )

    prev_scale = (previous_record.get("scale_note") or "").strip().lower()
    curr_scale = (current_record.get("scale_note") or "").strip().lower()
    if not prev_scale or not curr_scale:
        approximate_flag = True
        reasons.append("Camera scale/distance metadata is missing for one or both inspections.")
    elif prev_scale != curr_scale:
        severe_mismatch = True
        reasons.append(f"Inspection scale/standoff differs ('{prev_scale}' vs '{curr_scale}').")

    prev_light = (previous_record.get("lighting_condition") or "").strip().lower()
    curr_light = (current_record.get("lighting_condition") or "").strip().lower()
    if prev_light and curr_light and prev_light != curr_light:
        approximate_flag = True
        reasons.append(f"Lighting/visibility conditions differ ('{prev_light}' vs '{curr_light}').")

    for label, rec in (("Previous", previous_record), ("Current", current_record)):
        blur = rec.get("enhanced_blur_score") or 0
        contrast = rec.get("enhanced_contrast_score") or 0
        if blur < 50:
            approximate_flag = True
            reasons.append(f"{label} enhanced image has low sharpness (blur score {blur:.1f} < 50).")
        if contrast < 25:
            approximate_flag = True
            reasons.append(f"{label} enhanced image has low contrast (contrast score {contrast:.1f} < 25).")

    if severe_mismatch:
        status = "Not Directly Comparable"
    elif approximate_flag:
        status = "Approximate Comparison"
    else:
        status = "Directly Comparable"
        reasons.append(
            "Matching structure, surface region, resolution, scale tag, and acceptable image quality."
        )

    return {
        "status": status,
        "is_directly_comparable": status == "Directly Comparable",
        "reasons": reasons,
        "disclaimer": (
            "Pixel-area comparison reflects AI segmentation differences between images only. "
            "It does NOT establish physical corrosion rate, remaining structural life, or failure dates."
        ),
    }


def _classify_delta(delta_pct, tolerance=0.05):
    if delta_pct > tolerance:
        return "Increased"
    if delta_pct < -tolerance:
        return "Decreased"
    return "Unchanged"


def compare_inspections(previous_record, current_record):
    """Compare defect areas between a previous and current inspection record."""
    comparability = assess_comparability(previous_record, current_record)

    metrics_spec = [
        ("Corrosion", "corrosion_pct", "corrosion_pixels"),
        ("Crack", "crack_pct", "crack_pixels"),
        ("Coating Damage", "coating_damage_pct", "coating_damage_pixels"),
        ("Total Defect Area", "total_defect_pct", "total_defect_pixels"),
    ]

    changes = {}
    for label, pct_key, px_key in metrics_spec:
        prev_pct = float(previous_record.get(pct_key, 0.0))
        curr_pct = float(current_record.get(pct_key, 0.0))
        prev_px = int(previous_record.get(px_key, 0))
        curr_px = int(current_record.get(px_key, 0))
        delta_pct = round(curr_pct - prev_pct, 4)
        delta_px = curr_px - prev_px

        changes[label] = {
            "previous_pct": round(prev_pct, 4),
            "current_pct": round(curr_pct, 4),
            "delta_pct": delta_pct,
            "previous_pixels": prev_px,
            "current_pixels": curr_px,
            "delta_pixels": delta_px,
            "direction": _classify_delta(delta_pct),
        }

    return {
        "previous_code": previous_record["inspection_code"],
        "current_code": current_record["inspection_code"],
        "previous_date": previous_record["created_at"],
        "current_date": current_record["created_at"],
        "comparability": comparability,
        "changes": changes,
    }


def build_defect_trend(records):
    """Build chronological trend rows from inspection records."""
    ordered = sorted(records, key=lambda r: (r["created_at"], r["id"]))
    trend = []
    for idx, rec in enumerate(ordered):
        prev_rec = ordered[idx - 1] if idx > 0 else None
        if prev_rec is not None:
            comp = assess_comparability(prev_rec, rec)["status"]
            delta_total = round(rec["total_defect_pct"] - prev_rec["total_defect_pct"], 4)
        else:
            comp = "Baseline"
            delta_total = 0.0

        trend.append({
            "inspection_code": rec["inspection_code"],
            "created_at": rec["created_at"],
            "structure_name": rec["structure_name"],
            "surface_region": rec["surface_region"],
            "corrosion_pct": round(float(rec["corrosion_pct"]), 4),
            "crack_pct": round(float(rec["crack_pct"]), 4),
            "coating_damage_pct": round(float(rec["coating_damage_pct"]), 4),
            "total_defect_pct": round(float(rec["total_defect_pct"]), 4),
            "delta_from_previous_pct": delta_total,
            "comparability_to_previous": comp,
        })
    return trend


def load_inspection_images(record):
    """Load saved original, enhanced, mask, and overlay images (BGR) for an inspection."""
    paths = {
        "original": _resolve_stored_path(record["original_image_path"]),
        "enhanced": _resolve_stored_path(record["enhanced_image_path"]),
        "mask": _resolve_stored_path(record["pred_mask_path"]),
        "overlay": _resolve_stored_path(record["overlay_image_path"]),
    }
    images = {}
    for key, path in paths.items():
        if path.exists():
            flag = cv2.IMREAD_GRAYSCALE if key == "mask" else cv2.IMREAD_COLOR
            images[key] = cv2.imread(str(path), flag)
        else:
            images[key] = None
    return images
