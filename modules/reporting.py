import io
from datetime import datetime
from pathlib import Path

import cv2
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    Image as RLImage,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from modules.monitoring import BASE_DIR, REPORTS_DIR, load_inspection_images


PROJECT_TITLE = (
    "AquaSentinel: An AI-Based Underwater Metallic Infrastructure "
    "Defect Detection and Condition Monitoring System"
)


def _bgr_to_rl_image(image_bgr, max_width=5.3 * cm, max_height=4.8 * cm):
    """Convert an OpenCV BGR array into an in-memory ReportLab Image flowable."""
    if image_bgr is None:
        return None
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    pil_img = PILImage.fromarray(rgb)
    w, h = pil_img.size
    scale = min(max_width / float(w), max_height / float(h))
    draw_w = w * scale
    draw_h = h * scale

    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    buf.seek(0)
    return RLImage(buf, width=draw_w, height=draw_h)


def build_precautions_and_followup(record):
    """Generate practical follow-up recommendations based on detected defects and quality."""
    recommendations = []
    detected = record.get("detected_classes") or []
    warnings = record.get("quality_warnings") or {}
    enh_warnings = warnings.get("enhanced", []) if isinstance(warnings, dict) else []

    if "Crack" in detected:
        recommendations.append(
            "Crack-like features were segmented by the model. Schedule a close-range, high-resolution visual or NDT (Non-Destructive Testing) check of the flagged region to confirm whether structural cracking is present."
        )
    if "Corrosion" in detected:
        recommendations.append(
            "Corrosion-like regions were detected. Document surface extent and plan a follow-up inspection under comparable standoff and lighting to monitor visible progression."
        )
    if "Coating Damage" in detected:
        recommendations.append(
            "Protective coating damage was flagged. Inspect coating integrity locally and assess whether localized touch-up or cathodic-protection checks are needed."
        )
    if not detected:
        recommendations.append(
            "No defect classes exceeded segmentation thresholds in this view. Retain this record as a baseline and continue routine scheduled inspections."
        )

    if any("blur" in w.lower() or "contrast" in w.lower() for w in enh_warnings):
        recommendations.append(
            "Image quality warning present after enhancement: recapture with reduced turbidity, steadier camera positioning, or supplementary illumination before relying on fine defect boundaries."
        )

    recommendations.append(
        "Standardize camera standoff distance, viewing angle, and lighting tags in subsequent inspections so pixel-area trends remain comparable."
    )
    return recommendations


def generate_inspection_pdf(record, comparison=None, save_to_disk=True):
    """Build a structured PDF inspection report and return (pdf_bytes, saved_path_or_none)."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    buffer = io.BytesIO()

    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=1.5 * cm,
        leftMargin=1.5 * cm,
        topMargin=1.5 * cm,
        bottomMargin=1.5 * cm,
        title=f"AquaSentinel Report - {record['inspection_code']}",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "AquaTitle",
        parent=styles["Title"],
        fontSize=15,
        leading=19,
        textColor=colors.HexColor("#0B3C5D"),
        spaceAfter=4,
    )
    subtitle_style = ParagraphStyle(
        "AquaSubtitle",
        parent=styles["Normal"],
        fontSize=9.5,
        leading=13,
        textColor=colors.HexColor("#325D79"),
        spaceAfter=10,
    )
    heading_style = ParagraphStyle(
        "AquaHeading",
        parent=styles["Heading2"],
        fontSize=11.5,
        leading=15,
        textColor=colors.HexColor("#0B3C5D"),
        spaceBefore=10,
        spaceAfter=5,
    )
    body_style = ParagraphStyle(
        "AquaBody",
        parent=styles["Normal"],
        fontSize=9,
        leading=13,
        textColor=colors.HexColor("#1F2933"),
    )
    disclaimer_style = ParagraphStyle(
        "AquaDisclaimer",
        parent=styles["Normal"],
        fontSize=8.5,
        leading=12,
        textColor=colors.HexColor("#4B5563"),
        backColor=colors.HexColor("#F3F4F6"),
        borderPadding=6,
    )

    story = []

    # Header
    story.append(Paragraph("AquaSentinel Inspection Report", title_style))
    story.append(Paragraph(PROJECT_TITLE, subtitle_style))

    # 1. Inspection Metadata
    story.append(Paragraph("1. Inspection Identification & Conditions", heading_style))
    meta_rows = [
        ["Inspection ID", record["inspection_code"], "Inspection Date", record["created_at"]],
        ["Structure", record["structure_name"], "Surface Region", record["surface_region"]],
        ["Enhancement Mode", record["enhancement_mode"], "Resolution", f"{record['image_width']} x {record['image_height']} px"],
        ["Scale / Standoff", record.get("scale_note") or "Not specified", "Lighting", record.get("lighting_condition") or "Not specified"],
        ["Source Filename", record.get("source_filename") or "Uploaded image", "Report Generated", datetime.now().strftime("%Y-%m-%d %H:%M:%S")],
    ]
    meta_table = Table(meta_rows, colWidths=[3.3 * cm, 5.7 * cm, 3.3 * cm, 5.7 * cm])
    meta_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#EBF4FA")),
            ("BACKGROUND", (2, 0), (2, -1), colors.HexColor("#EBF4FA")),
            ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
            ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 8.5),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ])
    )
    story.append(meta_table)

    # 2. Visual Evidence (Original, Enhanced, Segmentation Overlay)
    story.append(Paragraph("2. Visual Inspection & Defect Segmentation Overlay", heading_style))
    imgs = load_inspection_images(record)
    img_orig = _bgr_to_rl_image(imgs.get("original"))
    img_enh = _bgr_to_rl_image(imgs.get("enhanced"))
    img_ovl = _bgr_to_rl_image(imgs.get("overlay"))

    visual_rows = [
        [
            Paragraph("<b>Uploaded Original</b>", body_style),
            Paragraph("<b>Enhanced Image</b>", body_style),
            Paragraph("<b>AI Defect Overlay</b>", body_style),
        ],
        [
            img_orig or Paragraph("Unavailable", body_style),
            img_enh or Paragraph("Unavailable", body_style),
            img_ovl or Paragraph("Unavailable", body_style),
        ],
    ]
    visual_table = Table(visual_rows, colWidths=[6.0 * cm, 6.0 * cm, 6.0 * cm])
    visual_table.setStyle(
        TableStyle([
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#F8FAFC")),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ])
    )
    story.append(visual_table)
    story.append(Spacer(1, 4))
    story.append(
        Paragraph(
            "Overlay colour legend: <b>Orange-Red</b> = Corrosion (Class 1) | "
            "<b>Yellow</b> = Crack (Class 2) | <b>Magenta</b> = Coating Damage (Class 3) | "
            "<b>Unshaded</b> = Background / Normal Surface (Class 0).",
            body_style,
        )
    )

    # 3. Defect Area Measurements & Model Confidence
    story.append(Paragraph("3. AI Defect-Area Measurements & Model Confidence", heading_style))
    total_px = int(record["image_width"]) * int(record["image_height"])
    bg_px = max(0, total_px - int(record["total_defect_pixels"]))
    bg_pct = max(0.0, 100.0 - float(record["total_defect_pct"]))
    detected_str = ", ".join(record.get("detected_classes") or []) or "None (Normal / Background only)"

    story.append(Paragraph(f"<b>Detected Defect Categories:</b> {detected_str}", body_style))
    story.append(Spacer(1, 4))

    defect_rows = [
        ["Class", "Detected?", "Pixel Area", "Area (%)", "Model Reliability / Notes"],
        ["Corrosion (Class 1)", "Yes" if record["corrosion_pixels"] > 0 else "No", f"{record['corrosion_pixels']:,}", f"{record['corrosion_pct']:.2f}%", "Segmented by CPU U-Net"],
        ["Crack (Class 2)", "Yes" if record["crack_pixels"] > 0 else "No", f"{record['crack_pixels']:,}", f"{record['crack_pct']:.2f}%", "Segmented by CPU U-Net"],
        ["Coating Damage (Class 3)", "Yes" if record["coating_damage_pixels"] > 0 else "No", f"{record['coating_damage_pixels']:,}", f"{record['coating_damage_pct']:.2f}%", "Segmented by CPU U-Net"],
        ["Total Defect Area (Classes 1-3)", "Yes" if record["total_defect_pixels"] > 0 else "No", f"{record['total_defect_pixels']:,}", f"{record['total_defect_pct']:.2f}%", "Combined visible defect pixels"],
        ["Background / Normal (Class 0)", "-", f"{bg_px:,}", f"{bg_pct:.2f}%", "Non-defect surface / background"],
    ]
    defect_table = Table(defect_rows, colWidths=[4.8 * cm, 2.0 * cm, 2.6 * cm, 2.2 * cm, 6.4 * cm])
    defect_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0B3C5D")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTNAME", (0, 4), (-1, 4), "Helvetica-Bold"),
            ("BACKGROUND", (0, 4), (-1, 4), colors.HexColor("#F1F5F9")),
            ("FONTSIZE", (0, 0), (-1, -1), 8.5),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
            ("ALIGN", (1, 0), (3, -1), "CENTER"),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ])
    )
    story.append(defect_table)
    story.append(Spacer(1, 5))

    overall_conf = record.get("overall_confidence_pct")
    defect_conf = record.get("defect_confidence_pct")
    conf_text = (
        f"<b>Model Softmax Confidence (Un-calibrated):</b> Overall mean pixel confidence = "
        f"{overall_conf:.2f}% " if overall_conf is not None else "<b>Model Softmax Confidence:</b> Not available "
    )
    if defect_conf is not None:
        conf_text += f"| Mean confidence on flagged defect pixels = {defect_conf:.2f}%. "
    conf_text += (
        "Note: Softmax confidence reflects U-Net output probability on a model trained solely on "
        "synthetic procedural pipeline data; it is NOT calibrated real-world diagnostic accuracy."
    )
    story.append(Paragraph(conf_text, body_style))

    # 4. Image Quality Assessment & Warnings
    story.append(Paragraph("4. Image Quality Assessment & Warnings", heading_style))
    warnings_dict = record.get("quality_warnings") or {}
    orig_warn = "; ".join(warnings_dict.get("original", [])) if isinstance(warnings_dict, dict) else ""
    enh_warn = "; ".join(warnings_dict.get("enhanced", [])) if isinstance(warnings_dict, dict) else ""

    qual_rows = [
        ["Stage", "Blur Score (Laplacian Var)", "Contrast Score (Std Dev)", "Warnings"],
        [
            "Original",
            f"{record['original_blur_score']:.2f}",
            f"{record['original_contrast_score']:.2f}",
            Paragraph(orig_warn or "None", body_style),
        ],
        [
            "Enhanced",
            f"{record['enhanced_blur_score']:.2f}",
            f"{record['enhanced_contrast_score']:.2f}",
            Paragraph(enh_warn or "None", body_style),
        ],
    ]
    qual_table = Table(qual_rows, colWidths=[2.5 * cm, 3.8 * cm, 3.7 * cm, 8.0 * cm])
    qual_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#325D79")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 8.5),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ])
    )
    story.append(qual_table)

    # 5. Comparison with Previous Inspection (when available)
    story.append(Paragraph("5. Condition Monitoring Comparison", heading_style))
    if comparison is not None:
        comp_info = comparison["comparability"]
        story.append(
            Paragraph(
                f"<b>Compared Against:</b> {comparison['previous_code']} ({comparison['previous_date']}) "
                f"| <b>Comparability Rating:</b> {comp_info['status']}",
                body_style,
            )
        )
        for reason in comp_info["reasons"]:
            story.append(Paragraph(f"• {reason}", body_style))
        story.append(Spacer(1, 4))

        comp_rows = [["Category", "Previous (%)", "Current (%)", "Change (pp)", "Trend"]]
        for label, ch in comparison["changes"].items():
            sign = "+" if ch["delta_pct"] > 0 else ""
            comp_rows.append([
                label,
                f"{ch['previous_pct']:.2f}%",
                f"{ch['current_pct']:.2f}%",
                f"{sign}{ch['delta_pct']:.2f}%",
                ch["direction"],
            ])
        comp_table = Table(comp_rows, colWidths=[4.8 * cm, 3.2 * cm, 3.2 * cm, 3.3 * cm, 3.5 * cm])
        comp_table.setStyle(
            TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0B3C5D")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("ALIGN", (1, 0), (-1, -1), "CENTER"),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ])
        )
        story.append(comp_table)
    else:
        story.append(
            Paragraph(
                "No prior inspection was selected or available for comparison. "
                "This record serves as a baseline or standalone inspection.",
                body_style,
            )
        )

    # 6. Precautions and Suggested Follow-up
    story.append(Paragraph("6. Precautions & Suggested Follow-Up", heading_style))
    for item in build_precautions_and_followup(record):
        story.append(Paragraph(f"• {item}", body_style))

    # 7. Limitations & Disclaimer
    story.append(Paragraph("7. Limitations & Engineering Disclaimer", heading_style))
    story.append(
        Paragraph(
            "AquaSentinel is a software-only college mini-project prototype for underwater metallic "
            "infrastructure visual enhancement, preliminary AI defect segmentation, and inspection record "
            "tracking. The U-Net model in this prototype was trained on procedurally generated synthetic "
            "images and has NOT been validated on genuine annotated underwater inspection datasets. "
            "This report does NOT certify structural integrity, measure true physical corrosion speed, "
            "or predict remaining structural life or failure dates. All findings must be reviewed by a "
            "qualified inspection engineer.",
            disclaimer_style,
        )
    )

    doc.build(story)
    pdf_bytes = buffer.getvalue()

    saved_path = None
    if save_to_disk:
        saved_path = REPORTS_DIR / f"{record['inspection_code']}_report.pdf"
        saved_path.write_bytes(pdf_bytes)

    return pdf_bytes, saved_path
