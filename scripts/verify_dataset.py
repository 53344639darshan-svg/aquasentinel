
from pathlib import Path
from PIL import Image
import numpy as np

BASE = Path(__file__).resolve().parent.parent / "custom_dataset"

image_dir = BASE / "raw" / "synthetic_images"
mask_dir = BASE / "annotations" / "synthetic_masks"

images = sorted(image_dir.glob("*.png"))

matched = 0
missing = []
invalid = []

for image_path in images:
    sample_id = image_path.stem
    mask_path = mask_dir / f"{sample_id}_mask.png"

    if not mask_path.exists():
        missing.append(sample_id)
        continue

    try:
        with Image.open(image_path) as image, Image.open(mask_path) as mask:
            if image.size != mask.size:
                invalid.append(f"{sample_id}: size mismatch")
                continue

            mask_array = np.array(mask)

            if mask_array.ndim != 2:
                invalid.append(f"{sample_id}: mask is not grayscale")
                continue

            classes = set(np.unique(mask_array).tolist())

            if not classes.issubset({0, 1, 2, 3}):
                invalid.append(f"{sample_id}: invalid class IDs")
                continue

            matched += 1

    except Exception as error:
        invalid.append(f"{sample_id}: {error}")

print("\nAquaSentinel Dataset Verification")
print("---------------------------------")
print("Images found:", len(images))
print("Valid image-mask pairs:", matched)
print("Missing masks:", len(missing))
print("Invalid files:", len(invalid))

if matched == 500 and not missing and not invalid:
    print("\nSUCCESS: All 500 pairs passed verification!")
else:
    print("\nCHECK REQUIRED: Please review the errors.")
    print("Missing:", missing[:10])
    print("Invalid:", invalid[:10])
