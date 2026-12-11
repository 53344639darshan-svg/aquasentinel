
import random
import shutil
import csv
from pathlib import Path

# ==========================================
# AQUASENTINEL DATASET PREPARATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "custom_dataset"

SYNTHETIC_IMAGES = DATASET_DIR / "raw" / "synthetic_images"
SYNTHETIC_MASKS = DATASET_DIR / "annotations" / "synthetic_masks"

REAL_IMAGES = DATASET_DIR / "raw" / "real_images"
REAL_MASKS = DATASET_DIR / "annotations" / "real_masks"

OUTPUT_DIR = DATASET_DIR / "processed"

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp")

RANDOM_SEED = 42

# Dataset split
TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15
TEST_RATIO = 0.15


# ==========================================
# CREATE OUTPUT FOLDERS
# ==========================================

def create_output_folders(clean_existing=False):

    folders = [
        OUTPUT_DIR / "train" / "images",
        OUTPUT_DIR / "train" / "masks",

        OUTPUT_DIR / "validation" / "images",
        OUTPUT_DIR / "validation" / "masks",

        OUTPUT_DIR / "test" / "images",
        OUTPUT_DIR / "test" / "masks"
    ]

    for folder in folders:
        if clean_existing and folder.exists():
            for existing_file in folder.iterdir():
                if existing_file.is_file():
                    existing_file.unlink()
        folder.mkdir(parents=True, exist_ok=True)

    print("Output folders ready!")


# ==========================================
# FIND MATCHING IMAGE-MASK PAIRS
# ==========================================

def find_pairs(image_folder, mask_folder, source_name):

    pairs = []

    if not image_folder.exists():
        print(f"Missing image folder: {image_folder}")
        return pairs

    if not mask_folder.exists():
        print(f"Missing mask folder: {mask_folder}")
        return pairs

    images = sorted(
        p for p in image_folder.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )

    for image_path in images:

        possible_masks = [
            mask_folder / f"{image_path.stem}_mask{ext}"
            for ext in IMAGE_EXTENSIONS
        ]

        # Also support masks with the same filename
        possible_masks += [
            mask_folder / f"{image_path.stem}{ext}"
            for ext in IMAGE_EXTENSIONS
        ]

        mask_path = next(
            (p for p in possible_masks if p.is_file()),
            None
        )

        if mask_path is not None:
            pairs.append({
                "image": image_path,
                "mask": mask_path,
                "source": source_name
            })

    print(f"{source_name}: {len(pairs)} matching pairs found")

    return pairs


# ==========================================
# COLLECT ALL DATASET PAIRS
# ==========================================

def collect_dataset():

    all_pairs = []

    synthetic_pairs = find_pairs(
        SYNTHETIC_IMAGES,
        SYNTHETIC_MASKS,
        "Synthetic"
    )

    real_pairs = find_pairs(
        REAL_IMAGES,
        REAL_MASKS,
        "Real"
    )

    all_pairs.extend(synthetic_pairs)
    all_pairs.extend(real_pairs)

    return all_pairs


# ==========================================
# SPLIT DATASET
# ==========================================

def split_dataset(pairs):

    random.seed(RANDOM_SEED)

    random.shuffle(pairs)

    total = len(pairs)

    train_count = int(total * TRAIN_RATIO)
    validation_count = int(total * VALIDATION_RATIO)

    train_pairs = pairs[:train_count]

    validation_pairs = pairs[
        train_count:train_count + validation_count
    ]

    test_pairs = pairs[
        train_count + validation_count:
    ]

    return {
        "train": train_pairs,
        "validation": validation_pairs,
        "test": test_pairs
    }


# ==========================================
# COPY IMAGE AND MASK PAIRS
# ==========================================

def copy_dataset(split_data):

    successful = 0
    failed = 0

    manifest_path = OUTPUT_DIR / "dataset_manifest.csv"

    with open(
        manifest_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as csv_file:

        writer = csv.writer(csv_file)

        writer.writerow([
            "split",
            "image",
            "mask",
            "source"
        ])

        for split_name, pairs in split_data.items():

            image_output = OUTPUT_DIR / split_name / "images"
            mask_output = OUTPUT_DIR / split_name / "masks"

            # Create folders again immediately before copying
            image_output.mkdir(parents=True, exist_ok=True)
            mask_output.mkdir(parents=True, exist_ok=True)

            print(f"\nPreparing {split_name.upper()} dataset...")
            print(f"Pairs to copy: {len(pairs)}")

            for index, pair in enumerate(pairs, start=1):

                image_path = pair["image"]
                mask_path = pair["mask"]
                source = pair["source"]

                # Prefix prevents real/synthetic filename collisions
                prefix = "SYN" if source == "Synthetic" else "REAL"

                new_image_name = f"{prefix}_{image_path.name}"
                new_mask_name = f"{prefix}_{mask_path.name}"

                image_destination = image_output / new_image_name
                mask_destination = mask_output / new_mask_name

                try:

                    # Ensure destination folders exist
                    image_destination.parent.mkdir(
                        parents=True,
                        exist_ok=True
                    )

                    mask_destination.parent.mkdir(
                        parents=True,
                        exist_ok=True
                    )

                    shutil.copy2(
                        image_path,
                        image_destination
                    )

                    shutil.copy2(
                        mask_path,
                        mask_destination
                    )

                    # Confirm both copied files exist
                    if (
                        image_destination.is_file()
                        and mask_destination.is_file()
                    ):

                        successful += 1

                        writer.writerow([
                            split_name,
                            new_image_name,
                            new_mask_name,
                            source
                        ])

                    else:
                        failed += 1
                        print(
                            f"Copy verification failed: "
                            f"{image_path.name}"
                        )

                except Exception as error:

                    failed += 1

                    print(
                        f"Copy failed for {image_path.name}: {error}"
                    )

            print(
                f"{split_name.upper()} completed: "
                f"{len(list(image_output.iterdir()))} image files"
            )

    return successful, failed


# ==========================================
# FINAL VERIFICATION
# ==========================================

def verify_dataset():

    print("\n====================================")
    print(" FINAL DATASET VERIFICATION")
    print("====================================")

    total_images = 0
    total_masks = 0

    for split_name in ["train", "validation", "test"]:

        image_folder = OUTPUT_DIR / split_name / "images"
        mask_folder = OUTPUT_DIR / split_name / "masks"

        image_count = sum(
            1 for p in image_folder.iterdir() if p.is_file()
        ) if image_folder.exists() else 0

        mask_count = sum(
            1 for p in mask_folder.iterdir() if p.is_file()
        ) if mask_folder.exists() else 0

        total_images += image_count
        total_masks += mask_count

        print(
            f"{split_name.upper()}: "
            f"{image_count} images, {mask_count} masks"
        )

    print("------------------------------------")
    print(f"TOTAL IMAGES: {total_images}")
    print(f"TOTAL MASKS:  {total_masks}")
    print("------------------------------------")

    if total_images == total_masks and total_images > 0:
        print("SUCCESS: Image-mask counts match!")

    else:
        print("WARNING: Dataset verification needs attention.")

    print("====================================")


# ==========================================
# MAIN FUNCTION
# ==========================================

def prepare_dataset():

    print("\n====================================")
    print(" AQUASENTINEL DATASET PREPARATION")
    print("====================================\n")

    all_pairs = collect_dataset()

    print("\nTotal matching pairs:", len(all_pairs))

    if len(all_pairs) == 0:
        print("ERROR: No matching image-mask pairs found.")
        return

    create_output_folders(clean_existing=True)

    split_data = split_dataset(all_pairs)

    print("\nDataset split:")
    for name, pairs in split_data.items():
        print(f"{name.upper()}: {len(pairs)} pairs")

    successful, failed = copy_dataset(split_data)

    print("\nSuccessfully copied:", successful)
    print("Failed copies:", failed)

    verify_dataset()

    if successful == len(all_pairs) and failed == 0:
        print("\nDATASET PREPARATION COMPLETED SUCCESSFULLY!")

    else:
        print("\nDATASET PREPARATION INCOMPLETE.")
        print("Check the error messages above.")

    print("\nDataset location:", OUTPUT_DIR)


if __name__ == "__main__":
    prepare_dataset()
