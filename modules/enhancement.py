
import cv2
import numpy as np


# -----------------------------------------
# 1. UNDERWATER COLOUR CORRECTION
# -----------------------------------------

def color_correction(image, strength=0.35):
    """Apply controlled gray-world colour correction."""

    img = image.astype(np.float32)

    channel_means = np.mean(img, axis=(0, 1))
    target_mean = np.mean(channel_means)

    scale = target_mean / (channel_means + 1e-6)

    corrected = img * scale
    corrected = np.clip(corrected, 0, 255).astype(np.uint8)

    result = cv2.addWeighted(
        image, 1.0 - strength,
        corrected, strength,
        0
    )

    return result


# -----------------------------------------
# 2. GAMMA CORRECTION
# -----------------------------------------

def gamma_correction(image, gamma=0.85):
    """Improve visibility in darker image regions."""

    gamma = max(0.1, float(gamma))

    table = np.array([
        ((i / 255.0) ** gamma) * 255
        for i in range(256)
    ]).clip(0, 255).astype(np.uint8)

    return cv2.LUT(image, table)


# -----------------------------------------
# 3. MULTI-SCALE CLAHE
# -----------------------------------------

def clahe_enhancement(image, clip_limit=2.5):
    """Enhance local contrast at different scales."""

    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)

    l, a, b = cv2.split(lab)

    fine_clahe = cv2.createCLAHE(
        clipLimit=clip_limit,
        tileGridSize=(12, 12)
    )

    coarse_clahe = cv2.createCLAHE(
        clipLimit=1.5,
        tileGridSize=(6, 6)
    )

    fine = fine_clahe.apply(l)
    coarse = coarse_clahe.apply(l)

    combined = cv2.addWeighted(
        fine, 0.70,
        coarse, 0.30,
        0
    )

    result = cv2.merge((combined, a, b))

    return cv2.cvtColor(
        result,
        cv2.COLOR_LAB2BGR
    )


# -----------------------------------------
# 4. EDGE-PRESERVING DENOISING
# -----------------------------------------

def denoise_image(image, strength=35):
    """Reduce noise while attempting to preserve edges."""

    return cv2.bilateralFilter(
        image,
        d=5,
        sigmaColor=strength,
        sigmaSpace=35
    )


# -----------------------------------------
# 5. DETAIL ENHANCEMENT
# -----------------------------------------

def detail_enhancement(image, amount=0.8):
    """Sharpen visible details using unsharp masking."""

    blurred = cv2.GaussianBlur(
        image,
        (0, 0),
        sigmaX=1.0
    )

    sharpened = cv2.addWeighted(
        image,
        1.0 + amount,
        blurred,
        -amount,
        0
    )

    return np.clip(
        sharpened,
        0,
        255
    ).astype(np.uint8)


# -----------------------------------------
# 6. COMPLETE ENHANCEMENT PIPELINE
# -----------------------------------------

def enhance_underwater_image(
    image,
    color_strength=0.35,
    clip_limit=2.5,
    gamma=0.85,
    denoise_strength=35,
    detail_amount=0.8,
    use_color=True,
    use_gamma=True,
    use_clahe=True,
    use_denoising=True,
    use_detail=True
):
    """Run the AquaSentinel image-enhancement pipeline."""

    result = image.copy()

    if use_color:
        result = color_correction(
            result,
            strength=color_strength
        )

    if use_gamma:
        result = gamma_correction(
            result,
            gamma=gamma
        )

    if use_clahe:
        result = clahe_enhancement(
            result,
            clip_limit=clip_limit
        )

    if use_denoising:
        result = denoise_image(
            result,
            strength=denoise_strength
        )

    if use_detail:
        result = detail_enhancement(
            result,
            amount=detail_amount
        )

    return result


# -----------------------------------------
# 7. STRUCTURAL EDGE DETECTION
# -----------------------------------------

def detect_edges(image):
    """Detect visible structural boundaries."""

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    smooth = cv2.GaussianBlur(
        gray,
        (3, 3),
        0
    )

    median = np.median(smooth)

    lower = int(max(0, 0.66 * median))
    upper = int(min(255, 1.33 * median))

    if upper <= lower:
        upper = min(255, lower + 50)

    edges = cv2.Canny(
        smooth,
        lower,
        upper
    )

    return edges


def create_edge_overlay(image, edges):
    """Draw green outlines over visible image edges."""

    overlay = image.copy()

    overlay[edges > 0] = (0, 255, 0)

    return overlay


# -----------------------------------------
# 8. SUSPECTED CORROSION CANDIDATES
# -----------------------------------------

def detect_suspected_corrosion(
    image,
    saturation_threshold=65
):
    """
    Highlight rust-like colour candidates using HSV.

    This is a preliminary colour heuristic,
    not an AI corrosion classifier.
    """

    hsv = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2HSV
    )

    # Orange and reddish-brown colour ranges
    lower_rust_1 = np.array([0, saturation_threshold, 35])
    upper_rust_1 = np.array([25, 255, 255])

    lower_rust_2 = np.array([160, saturation_threshold, 35])
    upper_rust_2 = np.array([179, 255, 255])

    mask1 = cv2.inRange(
        hsv,
        lower_rust_1,
        upper_rust_1
    )

    mask2 = cv2.inRange(
        hsv,
        lower_rust_2,
        upper_rust_2
    )

    mask = cv2.bitwise_or(
        mask1,
        mask2
    )

    # Remove isolated small noise
    kernel = np.ones(
        (3, 3),
        np.uint8
    )

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        kernel
    )

    # Join nearby candidate pixels
    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        kernel
    )

    return mask


def create_corrosion_overlay(
    image,
    mask,
    min_area=30
):
    """Draw orange contours around candidate regions."""

    overlay = image.copy()

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    valid_contours = [
        contour for contour in contours
        if cv2.contourArea(contour) >= min_area
    ]

    cv2.drawContours(
        overlay,
        valid_contours,
        -1,
        (0, 140, 255),
        2
    )

    return overlay, len(valid_contours)


# -----------------------------------------
# 9. IMAGE QUALITY ASSESSMENT
# -----------------------------------------

def assess_image_quality(image):
    """Calculate basic blur and contrast indicators."""

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    blur_score = cv2.Laplacian(
        gray,
        cv2.CV_64F
    ).var()

    contrast_score = gray.std()

    warnings = []

    if blur_score < 50:
        warnings.append("Possible blur detected.")

    if contrast_score < 25:
        warnings.append("Low image contrast detected.")

    if not warnings:
        warnings.append(
            "No major blur or contrast warning detected."
        )

    return {
        "blur_score": round(float(blur_score), 2),
        "contrast_score": round(float(contrast_score), 2),
        "warnings": warnings
    }
