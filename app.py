import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from frontend.theme import (
    clean_html,
    image_to_base64_uri,
    inject_custom_css,
    render_brand_header,
    render_detected_defect_pills,
    render_empty_state,
    render_feature_card,
    render_kpi_card,
    render_page_header,
)
from modules.database import delete_inspection, get_inspection_by_code, init_db, list_inspections
from modules.enhancement import (
    assess_image_quality,
    create_corrosion_overlay,
    create_edge_overlay,
    detect_edges,
    detect_suspected_corrosion,
    enhance_underwater_image,
)
from modules.inference import (
    DEFECT_CLASSES,
    create_segmentation_overlay,
    inspect_checkpoint,
    load_segmentation_model,
    predict_defect_mask,
)
from modules.monitoring import (
    build_defect_trend,
    compare_inspections,
    load_inspection_images,
    save_inspection_record,
)
from modules.reporting import build_precautions_and_followup, generate_inspection_pdf


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "saved_models" / "aquasentinel_unet.pth"
HISTORY_PATH = BASE_DIR / "saved_models" / "training_history.json"
EVAL_METRICS_PATH = BASE_DIR / "saved_models" / "evaluation_metrics.json"
TEST_IMAGES_DIR = BASE_DIR / "custom_dataset" / "processed" / "test" / "images"
HERO_IMAGE_PATH = BASE_DIR / "assets" / "hero_pipeline.jpg"

NAV_ITEMS = ["Home", "Dashboard", "Inspection", "History", "About"]


# =========================================================
# 1. PAGE CONFIGURATION & INITIALIZATION
# =========================================================

st.set_page_config(
    page_title="AquaSentinel | Underwater Infrastructure Inspection",
    layout="wide",
    initial_sidebar_state="expanded",
)

init_db()
inject_custom_css()

if "nav_page" not in st.session_state or st.session_state["nav_page"] not in NAV_ITEMS:
    st.session_state["nav_page"] = "Home"


# =========================================================
# 2. PRESERVED & SHARED HELPER FUNCTIONS
# =========================================================

def navigate_to(target_page):
    """Switch active top-level navigation page cleanly."""
    st.session_state["nav_page"] = target_page
    st.rerun()


def load_image_from_bytes(raw_bytes):
    file_bytes = np.frombuffer(raw_bytes, dtype=np.uint8)
    image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    if image is None or image.size == 0:
        raise ValueError("Unable to decode this image file. Please upload a valid PNG, JPG, BMP, or TIFF image.")
    return image


def make_download(image):
    success, encoded = cv2.imencode(".png", image)
    if not success:
        raise ValueError("Could not encode image.")
    return encoded.tobytes()


def zoom_image(image, zoom, x_position, y_position):
    height, width = image.shape[:2]
    if zoom <= 1:
        return image

    crop_width = max(1, int(width / zoom))
    crop_height = max(1, int(height / zoom))
    max_x = width - crop_width
    max_y = height - crop_height
    x_start = int(max_x * x_position / 100)
    y_start = int(max_y * y_position / 100)

    cropped = image[y_start:y_start + crop_height, x_start:x_start + crop_width]
    return cv2.resize(cropped, (width, height), interpolation=cv2.INTER_CUBIC)


def colorize_mask(pred_mask):
    """Convert class-ID mask (0..3) into a BGR visualization image."""
    vis = np.zeros((pred_mask.shape[0], pred_mask.shape[1], 3), dtype=np.uint8)
    for cid in (1, 2, 3):
        vis[pred_mask == cid] = DEFECT_CLASSES[cid]["bgr"]
    return vis


@st.cache_resource(show_spinner=False)
def get_cached_model(model_path_str, mtime):
    """Load trained U-Net checkpoint once and invalidate automatically if checkpoint updates."""
    return load_segmentation_model(model_path_str, device="cpu")


def get_enhancement_settings(mode):
    if mode == "Natural":
        return {
            "color_strength": 0.20,
            "gamma": 0.90,
            "clip_limit": 1.8,
            "denoise_strength": 25,
            "detail_amount": 0.4,
        }
    if mode == "Balanced":
        return {
            "color_strength": 0.35,
            "gamma": 0.85,
            "clip_limit": 2.5,
            "denoise_strength": 35,
            "detail_amount": 0.8,
        }
    return {
        "color_strength": 0.45,
        "gamma": 0.80,
        "clip_limit": 3.0,
        "denoise_strength": 40,
        "detail_amount": 1.0,
    }


def set_active_image(raw_bytes, filename):
    """Validate and activate an uploaded or sample inspection image."""
    _ = load_image_from_bytes(raw_bytes)
    st.session_state["active_image_bytes"] = raw_bytes
    st.session_state["active_filename"] = filename
    st.session_state["ai_result"] = None


def ensure_processed_state():
    """Run enhancement on the active uploaded/sample image whenever parameters change."""
    if "active_image_bytes" not in st.session_state or st.session_state["active_image_bytes"] is None:
        return None

    try:
        original = load_image_from_bytes(st.session_state["active_image_bytes"])
    except Exception as exc:
        st.error(f"Invalid image data: {exc}")
        return None

    mode = st.session_state.get("enh_mode", "Balanced")
    settings = get_enhancement_settings(mode)
    enhanced = enhance_underwater_image(
        original,
        color_strength=settings["color_strength"],
        gamma=settings["gamma"],
        clip_limit=settings["clip_limit"],
        denoise_strength=settings["denoise_strength"],
        detail_amount=settings["detail_amount"],
        use_color=st.session_state.get("use_color", True),
        use_gamma=st.session_state.get("use_gamma", True),
        use_clahe=st.session_state.get("use_clahe", True),
        use_denoising=st.session_state.get("use_denoise", True),
        use_detail=st.session_state.get("use_detail", True),
    )

    orig_quality = assess_image_quality(original)
    enh_quality = assess_image_quality(enhanced)
    st.session_state["original_bgr"] = original
    st.session_state["enhanced_bgr"] = enhanced
    st.session_state["original_quality"] = orig_quality
    st.session_state["enhanced_quality"] = enh_quality
    return original, enhanced, orig_quality, enh_quality


def render_pdf_export_block(records, key_prefix, default_code=None):
    """Shared report preview and ReportLab PDF download panel."""
    if not records:
        render_empty_state(
            "No Saved Inspections Available",
            "Save an inspection record in Condition Monitoring before generating a PDF report.",
        )
        return

    codes = [r["inspection_code"] for r in records]
    default_idx = codes.index(default_code) if default_code in codes else 0
    sel_col1, sel_col2 = st.columns(2)
    selected_code = sel_col1.selectbox(
        "Inspection Record",
        codes,
        index=default_idx,
        key=f"{key_prefix}_report_code",
    )
    rec = get_inspection_by_code(selected_code)

    other_codes = ["None"] + [c for c in codes if c != selected_code]
    compare_code = sel_col2.selectbox(
        "Baseline Inspection for Comparison (Optional)",
        other_codes,
        key=f"{key_prefix}_report_compare",
    )

    comparison = None
    if compare_code != "None":
        prev_rec = get_inspection_by_code(compare_code)
        comparison = compare_inspections(prev_rec, rec)

    st.markdown('<div class="aqua-panel">', unsafe_allow_html=True)
    st.markdown("#### Inspection Report Summary")
    p1, p2, p3, p4 = st.columns(4)
    p1.metric("Inspection ID", rec["inspection_code"])
    p2.metric("Date & Time", rec["created_at"])
    p3.metric("Structure", rec["structure_name"])
    p4.metric("Total Defect Area", f"{rec['total_defect_pct']:.2f}%")

    st.write(
        f"**Surface Region:** {rec['surface_region']} | "
        f"**Detected Categories:** {', '.join(rec['detected_classes']) or 'None'} | "
        f"**Breakdown:** Corrosion {rec['corrosion_pct']:.2f}%, "
        f"Crack {rec['crack_pct']:.2f}%, Coating Damage {rec['coating_damage_pct']:.2f}%"
    )
    with st.expander("Suggested Precautions & Follow-Up Guidance"):
        for tip in build_precautions_and_followup(rec):
            st.write("•", tip)
    st.markdown("</div>", unsafe_allow_html=True)

    act1, act2 = st.columns(2)
    if act1.button("Generate PDF Inspection Report", type="primary", width="stretch", key=f"{key_prefix}_gen_pdf"):
        pdf_bytes, saved_pdf_path = generate_inspection_pdf(rec, comparison=comparison, save_to_disk=True)
        st.session_state["generated_pdf_bytes"] = pdf_bytes
        st.session_state["generated_pdf_name"] = f"{rec['inspection_code']}_report.pdf"
        st.success(f"PDF report generated and saved to `{saved_pdf_path}`.")

    if st.session_state.get("generated_pdf_bytes"):
        act2.download_button(
            "Download PDF Report",
            data=st.session_state["generated_pdf_bytes"],
            file_name=st.session_state["generated_pdf_name"],
            mime="application/pdf",
            width="stretch",
            key=f"{key_prefix}_dl_pdf",
        )


# =========================================================
# 3. SIDEBAR CONTROLS & ACTIVE WORKSPACE INPUT
# =========================================================

ckpt_status = inspect_checkpoint(MODEL_PATH)

with st.sidebar:
    st.markdown("### AquaSentinel Controls")
    st.caption("Subsea Metallic Inspection")

    st.divider()
    st.markdown("**Active Inspection Input**")
    sidebar_upload = st.file_uploader(
        "Upload inspection image",
        type=["jpg", "jpeg", "png", "bmp", "tif", "tiff"],
        key="sidebar_uploader",
    )
    if sidebar_upload is not None:
        raw_sb = sidebar_upload.getvalue()
        if st.session_state.get("active_image_bytes") != raw_sb:
            try:
                set_active_image(raw_sb, sidebar_upload.name)
            except Exception as err:
                st.error(f"Invalid image upload: {err}")

    sample_files = sorted(TEST_IMAGES_DIR.glob("*.png")) if TEST_IMAGES_DIR.exists() else []
    if sample_files:
        with st.expander("Load Synthetic Test Sample"):
            sample_names = [p.name for p in sample_files[:20]]
            selected_sample = st.selectbox("Test image sample", sample_names, key="sb_sample_select")
            if st.button("Load Selected Sample", width="stretch", key="sb_sample_btn"):
                sample_path = TEST_IMAGES_DIR / selected_sample
                set_active_image(sample_path.read_bytes(), f"{selected_sample} (Synthetic Test)")
                st.rerun()

    if st.session_state.get("active_filename"):
        st.success(f"Active: {st.session_state['active_filename']}")
    else:
        st.info("No image loaded yet.")

    st.divider()
    st.markdown("**Enhancement Pipeline**")
    st.selectbox("Preset Mode", ["Natural", "Balanced", "Detail"], index=1, key="enh_mode")
    st.checkbox("Colour correction", value=True, key="use_color")
    st.checkbox("Gamma correction", value=True, key="use_gamma")
    st.checkbox("Multi-scale CLAHE", value=True, key="use_clahe")
    st.checkbox("Noise reduction", value=True, key="use_denoise")
    st.checkbox("Detail sharpening", value=True, key="use_detail")

    st.divider()
    if ckpt_status["valid"]:
        st.caption(
            f"U-Net Checkpoint Ready: `{MODEL_PATH.name}` "
            f"({ckpt_status['size_bytes'] / (1024 * 1024):.2f} MB)"
        )
    else:
        st.warning(f"Model unavailable: {ckpt_status['reason']}")


# =========================================================
# 4. CONSISTENT TOP HEADER & NAVIGATION BAR
# =========================================================

chip_text = "U-Net Model Ready" if ckpt_status["valid"] else "Model Checkpoint Unavailable"
render_brand_header(ckpt_status["valid"], chip_text)

nav_cols = st.columns(len(NAV_ITEMS))
active_page = st.session_state["nav_page"]
for idx, label in enumerate(NAV_ITEMS):
    btn_type = "primary" if active_page == label else "secondary"
    if nav_cols[idx].button(label, type=btn_type, width="stretch", key=f"top_nav_{label}"):
        navigate_to(label)

st.markdown("<div style='height: 0.45rem;'></div>", unsafe_allow_html=True)


# =========================================================
# 5. PAGE VIEWS
# =========================================================

if active_page == "Home":
    hero_uri = image_to_base64_uri(HERO_IMAGE_PATH)
    hero_img_html = (
        f'<div class="aqua-hero-img-frame"><img src="{hero_uri}" alt="Submerged metallic pipeline inspection"></div>'
        if hero_uri
        else ""
    )

    st.markdown(
        clean_html(f"""
        <div class="aqua-hero">
            <div class="aqua-hero-grid">
                <div>
                    <div class="aqua-hero-eyebrow">Underwater Metallic Infrastructure Platform</div>
                    <h1 class="aqua-hero-title">AquaSentinel</h1>
                    <div class="aqua-hero-subtitle">AI-Powered Underwater Infrastructure Inspection</div>
                    <p class="aqua-hero-desc">
                        An intelligent inspection platform designed to enhance underwater imagery,
                        identify visible defects in metallic infrastructure, and support condition
                        monitoring through AI-based analysis.
                    </p>
                </div>
                <div>
                    {hero_img_html}
                </div>
            </div>
        </div>
        """),
        unsafe_allow_html=True,
    )

    cta1, cta2, _ = st.columns([1.2, 1.2, 3.6])
    if cta1.button("Start Inspection", type="primary", width="stretch", key="hero_start_btn"):
        navigate_to("Inspection")
    if cta2.button("View Dashboard", type="secondary", width="stretch", key="hero_dash_btn"):
        navigate_to("Dashboard")

    st.markdown("<div style='height: 1.1rem;'></div>", unsafe_allow_html=True)

    f1, f2, f3, f4 = st.columns(4)
    with f1:
        render_feature_card(
            "enhance",
            "Image Enhancement",
            "Underwater colour correction, gamma balance, multi-scale CLAHE, denoising, and sharpening.",
        )
    with f2:
        render_feature_card(
            "detect",
            "AI Defect Detection",
            "Four-class U-Net semantic segmentation for corrosion, cracks, and protective coating damage.",
        )
    with f3:
        render_feature_card(
            "monitor",
            "Condition Monitoring",
            "SQLite inspection history, comparability verification, and longitudinal defect-area trends.",
        )
    with f4:
        render_feature_card(
            "report",
            "Inspection Reports",
            "Structured engineering PDF reports with overlays, area measurements, and quality warnings.",
        )


elif active_page == "Dashboard":
    render_page_header(
        "Infrastructure Monitoring Dashboard",
        "Operational summary computed directly from stored SQLite inspections and verified model artifacts.",
    )

    inspections = list_inspections(order_asc=False)
    eval_data = json.loads(EVAL_METRICS_PATH.read_text(encoding="utf-8")) if EVAL_METRICS_PATH.exists() else None
    active_loaded = st.session_state.get("active_image_bytes") is not None

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        unique_structs = len({r["structure_name"] for r in inspections}) if inspections else 0
        render_kpi_card(
            "Saved Inspections",
            len(inspections),
            f"{unique_structs} unique structures" if inspections else "No records stored yet",
        )
    with k2:
        ckpt_sub = (
            f"{MODEL_PATH.name} · {ckpt_status['size_bytes'] / (1024 * 1024):.2f} MB"
            if ckpt_status["valid"]
            else "Checkpoint missing or empty"
        )
        render_kpi_card("AI Model Status", "Ready" if ckpt_status["valid"] else "Unavailable", ckpt_sub)
    with k3:
        if inspections:
            latest = inspections[0]
            render_kpi_card(
                "Latest Defect Area",
                f"{latest['total_defect_pct']:.2f}%",
                f"{latest['inspection_code']}",
            )
        else:
            render_kpi_card(
                "Active Image",
                "Loaded" if active_loaded else "None",
                st.session_state.get("active_filename", "Upload an image to inspect"),
            )
    with k4:
        if eval_data:
            acc = eval_data["metrics"]["accuracy"] * 100
            render_kpi_card(
                "Synthetic Test Accuracy",
                f"{acc:.2f}%",
                f"{eval_data['num_test_samples']} held-out test images",
            )
        else:
            render_kpi_card("Synthetic Test Accuracy", "Not evaluated", "Run train.py to evaluate")

    st.markdown("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)

    if inspections:
        st.subheader("Defect Category Averages Across Stored Inspections")
        avg_corr = sum(r["corrosion_pct"] for r in inspections) / len(inspections)
        avg_crack = sum(r["crack_pct"] for r in inspections) / len(inspections)
        avg_coat = sum(r["coating_damage_pct"] for r in inspections) / len(inspections)
        avg_tot = sum(r["total_defect_pct"] for r in inspections) / len(inspections)

        d1, d2, d3, d4 = st.columns(4)
        d1.metric("Avg Corrosion Area", f"{avg_corr:.2f}%")
        d2.metric("Avg Crack Area", f"{avg_crack:.2f}%")
        d3.metric("Avg Coating Damage", f"{avg_coat:.2f}%")
        d4.metric("Avg Total Defect Area", f"{avg_tot:.2f}%")
        st.markdown("<div style='height: 0.65rem;'></div>", unsafe_allow_html=True)

    left_col, right_col = st.columns([1.45, 1.0])

    with left_col:
        st.subheader("Recent Inspection Records")
        if not inspections:
            render_empty_state(
                "No Inspection Records Found",
                "Upload an image in the Inspection workspace, run AI defect detection, and save an inspection to populate monitoring metrics.",
            )
            if st.button("Start First Inspection", type="primary", key="dash_start_btn"):
                navigate_to("Inspection")
        else:
            recent_df = pd.DataFrame([
                {
                    "Inspection ID": r["inspection_code"],
                    "Timestamp": r["created_at"],
                    "Structure": r["structure_name"],
                    "Region": r["surface_region"],
                    "Corrosion (%)": round(r["corrosion_pct"], 2),
                    "Crack (%)": round(r["crack_pct"], 2),
                    "Coating Dmg (%)": round(r["coating_damage_pct"], 2),
                    "Total Defect (%)": round(r["total_defect_pct"], 2),
                }
                for r in inspections[:8]
            ])
            st.dataframe(recent_df, width="stretch", hide_index=True)

    with right_col:
        st.subheader("Image Quality Indicators")
        if inspections:
            avg_orig_blur = sum(r["original_blur_score"] or 0 for r in inspections) / len(inspections)
            avg_enh_blur = sum(r["enhanced_blur_score"] or 0 for r in inspections) / len(inspections)
            avg_orig_con = sum(r["original_contrast_score"] or 0 for r in inspections) / len(inspections)
            avg_enh_con = sum(r["enhanced_contrast_score"] or 0 for r in inspections) / len(inspections)

            q1, q2 = st.columns(2)
            q1.metric(
                "Mean Blur Score (Enh.)",
                f"{avg_enh_blur:.1f}",
                delta=round(avg_enh_blur - avg_orig_blur, 1),
            )
            q2.metric(
                "Mean Contrast (Enh.)",
                f"{avg_enh_con:.1f}",
                delta=round(avg_enh_con - avg_orig_con, 1),
            )
            latest_warn = inspections[0]["quality_warnings"].get("enhanced", [])
            st.caption(f"Latest enhanced quality check ({inspections[0]['inspection_code']}): " + ("; ".join(latest_warn) or "None"))
        elif active_loaded and "enhanced_quality" in st.session_state:
            oq = st.session_state["original_quality"]
            eq = st.session_state["enhanced_quality"]
            q1, q2 = st.columns(2)
            q1.metric("Active Blur Score", f"{eq['blur_score']:.1f}", delta=round(eq["blur_score"] - oq["blur_score"], 1))
            q2.metric("Active Contrast", f"{eq['contrast_score']:.1f}", delta=round(eq["contrast_score"] - oq["contrast_score"], 1))
        else:
            render_empty_state(
                "No Quality Indicators Yet",
                "Load an image or store an inspection to view blur and contrast metrics.",
            )

        st.subheader("Model Evaluation Summary")
        if eval_data:
            metrics = eval_data["metrics"]
            m_df = pd.DataFrame([
                {
                    "Class": c,
                    "Precision": round(metrics[c]["precision"], 4),
                    "Recall": round(metrics[c]["recall"], 4),
                    "F1 / Dice": round(metrics[c]["dice"], 4),
                    "IoU": round(metrics[c]["iou"], 4),
                }
                for c in ("Corrosion", "Crack", "Coating Damage")
            ])
            st.dataframe(m_df, width="stretch", hide_index=True)
            st.caption(
                f"Best Epoch: {eval_data.get('best_epoch')} · Macro Defect F1: "
                f"{metrics['macro_defect_avg']['dice']:.4f} · Measured on {eval_data['num_test_samples']} synthetic test images."
            )
        else:
            render_empty_state(
                "No Evaluation Metrics Found",
                "Run train.py to produce saved_models/evaluation_metrics.json.",
            )


elif active_page == "Inspection":
    render_page_header(
        "Underwater Surface Inspection Workspace",
        "Upload imagery, run visibility enhancement, segment metallic defects, record condition data, and export PDF reports.",
    )

    with st.container():
        up_col1, up_col2 = st.columns([1.8, 1.0])
        with up_col1:
            main_upload = st.file_uploader(
                "Upload underwater metallic inspection image (PNG, JPG, BMP, TIFF)",
                type=["jpg", "jpeg", "png", "bmp", "tif", "tiff"],
                key="main_uploader",
            )
            if main_upload is not None:
                raw_main = main_upload.getvalue()
                if st.session_state.get("active_image_bytes") != raw_main:
                    try:
                        set_active_image(raw_main, main_upload.name)
                    except Exception as err:
                        st.error(f"Invalid image upload: {err}")
        with up_col2:
            sample_files = sorted(TEST_IMAGES_DIR.glob("*.png")) if TEST_IMAGES_DIR.exists() else []
            if sample_files:
                sample_names = [p.name for p in sample_files[:20]]
                sel_sample = st.selectbox("Or load synthetic test image", sample_names, key="main_sample_select")
                if st.button("Load Sample Image", width="stretch", key="main_sample_btn"):
                    sample_path = TEST_IMAGES_DIR / sel_sample
                    set_active_image(sample_path.read_bytes(), f"{sel_sample} (Synthetic Test)")
                    st.rerun()

    processed = ensure_processed_state()
    if processed is None:
        render_empty_state(
            "Ready for Image Input",
            "Upload an underwater metallic image above or select a test sample to start enhancement and AI defect segmentation.",
        )
        st.stop()

    original, enhanced, original_quality, enhanced_quality = processed
    mode = st.session_state.get("enh_mode", "Balanced")
    height, width = original.shape[:2]

    active_fname = st.session_state.get("active_filename") or "Uploaded"
    short_fname = active_fname.split(" (")[0]

    info1, info2, info3, info4 = st.columns(4)
    with info1:
        render_kpi_card("Active Image", short_fname)
    with info2:
        render_kpi_card("Resolution", f"{width} × {height} px")
    with info3:
        render_kpi_card("Total Pixels", f"{width * height:,}")
    with info4:
        render_kpi_card("Enhancement Mode", mode)

    tab_enh, tab_ai, tab_save, tab_pdf = st.tabs([
        "1. Image Enhancement & Quality",
        "2. AI Defect Detection",
        "3. Save to Condition Monitoring",
        "4. Export Inspection Report",
    ])

    with tab_enh:
        st.subheader("Original vs. Enhanced Comparison")
        left, right = st.columns(2)
        with left:
            st.image(original, caption="Original Image", channels="BGR", width="stretch")
        with right:
            st.image(enhanced, caption=f"Enhanced Image ({mode} Preset)", channels="BGR", width="stretch")

        st.subheader("Image Quality Assessment & Warnings")
        qa1, qa2 = st.columns(2)
        qa1.metric(
            "Blur Score (Laplacian Var)",
            f"{enhanced_quality['blur_score']:.2f}",
            delta=round(enhanced_quality["blur_score"] - original_quality["blur_score"], 2),
        )
        qa2.metric(
            "Contrast Score (Std Dev)",
            f"{enhanced_quality['contrast_score']:.2f}",
            delta=round(enhanced_quality["contrast_score"] - original_quality["contrast_score"], 2),
        )
        st.caption("Image-quality indicators measure sharpness and contrast only; they do not reflect AI classification accuracy.")

        wq1, wq2 = st.columns(2)
        with wq1:
            with st.expander("Original Quality Warnings", expanded=True):
                for warning in original_quality["warnings"]:
                    st.write("•", warning)
        with wq2:
            with st.expander("Enhanced Quality Warnings", expanded=True):
                for warning in enhanced_quality["warnings"]:
                    st.write("•", warning)

        st.divider()
        st.subheader("Preliminary Visual Inspection Tools")
        opt1, opt2, opt3 = st.columns(3)
        show_edges = opt1.checkbox("Structural edge detection", value=False, key="insp_edges")
        show_candidates = opt2.checkbox("HSV corrosion-colour candidates", value=False, key="insp_cand")
        saturation_threshold = opt3.slider("Colour candidate sensitivity", min_value=20, max_value=150, value=65, key="insp_sat")

        edges = None
        candidate_mask = None

        if show_edges:
            edges = detect_edges(enhanced)
            edge_overlay = create_edge_overlay(enhanced, edges)
            ec1, ec2 = st.columns(2)
            ec1.image(edges, caption="Detected Edges", clamp=True, width="stretch")
            ec2.image(edge_overlay, caption="Edge Overlay (visual boundaries only)", channels="BGR", width="stretch")

        if show_candidates:
            candidate_mask = detect_suspected_corrosion(enhanced, saturation_threshold=saturation_threshold)
            candidate_overlay, candidate_count = create_corrosion_overlay(enhanced, candidate_mask)
            cc1, cc2 = st.columns(2)
            cc1.image(candidate_mask, caption="HSV Colour Candidate Mask", clamp=True, width="stretch")
            cc2.image(candidate_overlay, caption=f"Candidate Regions ({candidate_count} contours)", channels="BGR", width="stretch")
            st.warning("HSV colour candidates are preliminary visual highlights, not AI-confirmed corrosion.")

        with st.expander("Region Zoom & Surface Inspection"):
            zc1, zc2, zc3 = st.columns(3)
            zoom = zc1.slider("Zoom Level", min_value=1.0, max_value=4.0, value=1.0, step=0.5, key="insp_zoom")
            x_pos = zc2.slider("Horizontal Position (%)", min_value=0, max_value=100, value=50, key="insp_xpos")
            y_pos = zc3.slider("Vertical Position (%)", min_value=0, max_value=100, value=50, key="insp_ypos")

            z_orig = zoom_image(original, zoom, x_pos, y_pos)
            z_enh = zoom_image(enhanced, zoom, x_pos, y_pos)
            zv1, zv2 = st.columns(2)
            zv1.image(z_orig, caption="Original Zoom", channels="BGR", width="stretch")
            zv2.image(z_enh, caption="Enhanced Zoom", channels="BGR", width="stretch")
            st.caption("Zoom enlarges the selected image region; it cannot recover details absent from the original capture.")

        st.subheader("Download Outputs")
        d1, d2, d3, d4 = st.columns(4)
        d1.download_button("Download Enhanced PNG", data=make_download(enhanced), file_name="aquasentinel_enhanced.png", mime="image/png", width="stretch")
        d2.download_button("Download Original PNG", data=make_download(original), file_name="aquasentinel_original.png", mime="image/png", width="stretch")
        if edges is not None:
            d3.download_button("Download Edge Map", data=make_download(edges), file_name="aquasentinel_edges.png", mime="image/png", width="stretch")
        if candidate_mask is not None:
            d4.download_button("Download Candidate Mask", data=make_download(candidate_mask), file_name="aquasentinel_candidate_mask.png", mime="image/png", width="stretch")

    with tab_ai:
        if not ckpt_status["valid"]:
            st.error(
                f"Trained U-Net checkpoint unavailable: {ckpt_status['reason']} "
                "Run `python train.py` to generate `saved_models/aquasentinel_unet.pth`."
            )
        else:
            ctrl1, ctrl2, ctrl3, ctrl4 = st.columns([1.8, 0.9, 0.9, 1.0])
            input_choice = ctrl1.radio(
                "Segmentation input image",
                ["Enhanced Image (Recommended)", "Original Image"],
                horizontal=True,
                key="ai_input_choice",
            )
            overlay_alpha = ctrl2.slider("Overlay Opacity", min_value=0.2, max_value=0.8, value=0.5, step=0.05, key="ai_alpha")
            draw_contours = ctrl3.checkbox("Highlight boundaries", value=True, key="ai_contours")
            run_btn = ctrl4.button("Run AI Defect Detection", type="primary", width="stretch", key="ai_run_btn")

            target_bgr = enhanced if input_choice.startswith("Enhanced") else original

            if run_btn or st.session_state.get("ai_result") is None:
                try:
                    mtime = MODEL_PATH.stat().st_mtime
                    model, model_meta = get_cached_model(str(MODEL_PATH), mtime)
                    with st.spinner("Running 4-class U-Net segmentation..."):
                        res = predict_defect_mask(
                            model,
                            target_bgr,
                            image_size=model_meta.get("image_size", 256),
                            device="cpu",
                        )
                    overlay_bgr = create_segmentation_overlay(
                        target_bgr, res["pred_mask"], alpha=overlay_alpha, draw_contours=draw_contours
                    )
                    st.session_state["ai_result"] = {
                        "pred_mask": res["pred_mask"],
                        "confidence_map": res["confidence_map"],
                        "statistics": res["statistics"],
                        "overlay_bgr": overlay_bgr,
                        "input_used": input_choice,
                        "model_meta": model_meta,
                    }
                except Exception as exc:
                    st.error(f"AI inference failed: {exc}")
                    st.stop()
            else:
                res = st.session_state["ai_result"]
                res["overlay_bgr"] = create_segmentation_overlay(
                    target_bgr, res["pred_mask"], alpha=overlay_alpha, draw_contours=draw_contours
                )

            ai_res = st.session_state["ai_result"]
            stats = ai_res["statistics"]
            pred_mask = ai_res["pred_mask"]
            overlay_bgr = ai_res["overlay_bgr"]
            mask_vis_bgr = colorize_mask(pred_mask)

            v1, v2, v3 = st.columns(3)
            v1.image(target_bgr, caption=f"Input ({ai_res['input_used']})", channels="BGR", width="stretch")
            v2.image(overlay_bgr, caption="Colour-Coded Defect Overlay", channels="BGR", width="stretch")
            v3.image(mask_vis_bgr, caption="Predicted 4-Class Mask", channels="BGR", width="stretch")

            st.markdown(
                "**Defect Legend:** "
                "<span style='color:#FF5722; font-weight:600;'>■ Corrosion (Class 1)</span> &nbsp;&nbsp;|&nbsp;&nbsp; "
                "<span style='color:#CA8A04; font-weight:600;'>■ Crack (Class 2)</span> &nbsp;&nbsp;|&nbsp;&nbsp; "
                "<span style='color:#C026D3; font-weight:600;'>■ Coating Damage (Class 3)</span> &nbsp;&nbsp;|&nbsp;&nbsp; "
                "<span style='color:#64748B; font-weight:600;'>■ Background / Normal (Class 0)</span>",
                unsafe_allow_html=True,
            )

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Detected Categories", f"{len(stats['detected_classes'])} / 3")
            m2.metric("Total Defect Area", f"{stats['total_defect_percentage']:.2f}%")
            m3.metric("Defect Pixels", f"{stats['total_defect_pixels']:,}")
            conf_val = stats.get("defect_mean_confidence_pct") or stats.get("overall_mean_confidence_pct")
            m4.metric("Softmax Confidence*", f"{conf_val:.2f}%" if conf_val is not None else "N/A")

            render_detected_defect_pills(stats["detected_classes"])

            cls_c1, cls_c2, cls_c3 = st.columns(3)
            for col_w, ckey in zip((cls_c1, cls_c2, cls_c3), ("corrosion", "crack", "coating_damage")):
                cinfo = stats["classes"][ckey]
                conf_sub = (
                    f"{cinfo['pixels']:,} px · {cinfo['mean_confidence_pct']:.1f}% conf."
                    if cinfo["mean_confidence_pct"] is not None
                    else "Not detected in active view"
                )
                with col_w:
                    render_kpi_card(cinfo["name"], f"{cinfo['percentage']:.2f}%", conf_sub)

            st.caption(
                "*Softmax Confidence represents raw un-calibrated U-Net output probabilities on the active image "
                "(not calibrated real-world diagnostic accuracy)."
            )

            rows = []
            for key in ("corrosion", "crack", "coating_damage", "background"):
                c = stats["classes"][key]
                rows.append({
                    "Class ID": c["class_id"],
                    "Category": c["name"],
                    "Detected": "Yes" if (c["class_id"] > 0 and c["detected"]) else ("No" if c["class_id"] > 0 else "Baseline"),
                    "Pixel Area": c["pixels"],
                    "Area (%)": round(c["percentage"], 3),
                    "Mean Softmax Confidence (%)": c["mean_confidence_pct"],
                })
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

            dl1, dl2 = st.columns(2)
            dl1.download_button("Download Defect Overlay PNG", data=make_download(overlay_bgr), file_name="aquasentinel_defect_overlay.png", mime="image/png", width="stretch")
            dl2.download_button("Download Raw Class Mask PNG", data=make_download(pred_mask), file_name="aquasentinel_pred_mask.png", mime="image/png", width="stretch")

    with tab_save:
        if st.session_state.get("ai_result") is None:
            st.info("Run AI Defect Detection in Tab 2 first to attach segmentation results before saving.")
        else:
            ai_res = st.session_state["ai_result"]
            with st.form("save_inspection_form"):
                st.subheader("Store Inspection Record in Local SQLite")
                fc1, fc2 = st.columns(2)
                structure_name = fc1.text_input("Structure Name *", value="Submerged Pipeline Segment A")
                surface_region = fc2.text_input("Surface Region / Weld ID *", value="Region R-01")
                fc3, fc4 = st.columns(2)
                scale_note = fc3.text_input("Scale / Standoff Tag (for comparability)", value="0.5m camera standoff")
                lighting_condition = fc4.text_input("Lighting / Water Condition", value="Moderate turbidity")
                notes = st.text_area("Inspector Notes (optional)", value="")
                submitted = st.form_submit_button("Save Inspection Record", type="primary")

                if submitted:
                    saved = save_inspection_record(
                        original_bgr=original,
                        enhanced_bgr=enhanced,
                        pred_mask=ai_res["pred_mask"],
                        overlay_bgr=ai_res["overlay_bgr"],
                        defect_stats=ai_res["statistics"],
                        original_quality=original_quality,
                        enhanced_quality=enhanced_quality,
                        structure_name=structure_name,
                        surface_region=surface_region,
                        enhancement_mode=mode,
                        source_filename=st.session_state.get("active_filename", ""),
                        scale_note=scale_note,
                        lighting_condition=lighting_condition,
                        model_checkpoint=MODEL_PATH.name,
                        notes=notes,
                    )
                    st.session_state["last_saved_code"] = saved["inspection_code"]
                    st.success(f"Saved inspection `{saved['inspection_code']}` to SQLite.")

    with tab_pdf:
        records = list_inspections(order_asc=False)
        render_pdf_export_block(records, key_prefix="insp_tab", default_code=st.session_state.get("last_saved_code"))


elif active_page == "History":
    render_page_header(
        "Inspection History, Comparison & Reporting",
        "Review stored inspection records, compare baseline vs. current surface states, track defect trends, and export PDFs.",
    )

    records_desc = list_inspections(order_asc=False)
    records_asc = list_inspections(order_asc=True)

    tab_hist, tab_comp, tab_trend, tab_rep = st.tabs([
        "Inspection Records",
        "Side-by-Side Comparison",
        "Defect Area Trends",
        "PDF Reports",
    ])

    with tab_hist:
        if not records_desc:
            render_empty_state(
                "No Inspections Recorded",
                "Save inspections from the Inspection workspace to browse historical images and measurements.",
            )
        else:
            summary_df = pd.DataFrame([
                {
                    "Inspection ID": r["inspection_code"],
                    "Timestamp": r["created_at"],
                    "Structure": r["structure_name"],
                    "Region": r["surface_region"],
                    "Mode": r["enhancement_mode"],
                    "Detected": ", ".join(r["detected_classes"]) or "None",
                    "Total Defect (%)": round(r["total_defect_pct"], 2),
                }
                for r in records_desc
            ])
            st.dataframe(summary_df, width="stretch", hide_index=True)

            codes = [r["inspection_code"] for r in records_desc]
            selected_code = st.selectbox("Select Record to Inspect", codes, key="hist_select")
            rec = get_inspection_by_code(selected_code)

            if rec:
                imgs = load_inspection_images(rec)
                ic1, ic2, ic3 = st.columns(3)
                if imgs.get("original") is not None:
                    ic1.image(imgs["original"], caption="Stored Original", channels="BGR", width="stretch")
                if imgs.get("enhanced") is not None:
                    ic2.image(imgs["enhanced"], caption="Stored Enhanced", channels="BGR", width="stretch")
                if imgs.get("overlay") is not None:
                    ic3.image(imgs["overlay"], caption="Stored AI Overlay", channels="BGR", width="stretch")

                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Corrosion", f"{rec['corrosion_pct']:.2f}%")
                m2.metric("Crack", f"{rec['crack_pct']:.2f}%")
                m3.metric("Coating Damage", f"{rec['coating_damage_pct']:.2f}%")
                m4.metric("Total Defect", f"{rec['total_defect_pct']:.2f}%")

                st.write(
                    "**Scale / Standoff:**", rec.get("scale_note") or "Not specified",
                    "| **Lighting:**", rec.get("lighting_condition") or "Not specified",
                )
                st.write("**Enhanced Quality Warnings:**", "; ".join(rec["quality_warnings"].get("enhanced", [])))
                if rec.get("notes"):
                    st.write("**Inspector Notes:**", rec["notes"])

                if st.button("Delete Selected Record", type="secondary", key="hist_del_btn"):
                    delete_inspection(selected_code)
                    st.success(f"Deleted record `{selected_code}`.")
                    st.rerun()

    with tab_comp:
        if len(records_asc) < 2:
            render_empty_state(
                "At Least Two Inspections Needed",
                "Store at least two inspection records to compare defect-area changes over time.",
            )
        else:
            labels = {
                r["inspection_code"]: f"{r['inspection_code']} | {r['created_at']} | {r['structure_name']} ({r['surface_region']})"
                for r in records_asc
            }
            code_list = [r["inspection_code"] for r in records_asc]

            sc1, sc2 = st.columns(2)
            prev_code = sc1.selectbox("Baseline Inspection", code_list, index=0, format_func=lambda c: labels[c], key="comp_prev")
            curr_code = sc2.selectbox("Current Inspection", code_list, index=len(code_list) - 1, format_func=lambda c: labels[c], key="comp_curr")

            if prev_code == curr_code:
                st.warning("Select two distinct inspections to compare changes.")
            else:
                prev_rec = get_inspection_by_code(prev_code)
                curr_rec = get_inspection_by_code(curr_code)
                comparison = compare_inspections(prev_rec, curr_rec)
                comp_status = comparison["comparability"]

                if comp_status["status"] == "Directly Comparable":
                    st.success(f"Comparability Status: **{comp_status['status']}**")
                elif comp_status["status"] == "Approximate Comparison":
                    st.warning(f"Comparability Status: **{comp_status['status']}**")
                else:
                    st.error(f"Comparability Status: **{comp_status['status']}** — interpret numeric differences with caution.")

                for reason in comp_status["reasons"]:
                    st.write("•", reason)

                cols = st.columns(4)
                for idx, (label, ch) in enumerate(comparison["changes"].items()):
                    sign = "+" if ch["delta_pct"] > 0 else ""
                    cols[idx].metric(
                        label,
                        f"{ch['current_pct']:.2f}%",
                        delta=f"{sign}{ch['delta_pct']:.2f} pp ({ch['direction']})",
                        delta_color="inverse",
                    )

                comp_rows = [
                    {
                        "Defect Category": label,
                        "Previous (%)": ch["previous_pct"],
                        "Current (%)": ch["current_pct"],
                        "Change (pp)": ch["delta_pct"],
                        "Previous Pixels": ch["previous_pixels"],
                        "Current Pixels": ch["current_pixels"],
                        "Direction": ch["direction"],
                    }
                    for label, ch in comparison["changes"].items()
                ]
                st.dataframe(pd.DataFrame(comp_rows), width="stretch", hide_index=True)

                prev_imgs = load_inspection_images(prev_rec)
                curr_imgs = load_inspection_images(curr_rec)
                v1, v2 = st.columns(2)
                with v1:
                    if prev_imgs.get("overlay") is not None:
                        st.image(prev_imgs["overlay"], caption=f"Baseline ({prev_code})", channels="BGR", width="stretch")
                with v2:
                    if curr_imgs.get("overlay") is not None:
                        st.image(curr_imgs["overlay"], caption=f"Current ({curr_code})", channels="BGR", width="stretch")

                st.info(comp_status["disclaimer"])

    with tab_trend:
        if not records_asc:
            render_empty_state("No Trend Data Available", "Store inspection records to chart chronological defect-area changes.")
        else:
            structures = ["All Structures"] + sorted({r["structure_name"] for r in records_asc})
            selected_struct = st.selectbox("Filter by Structure", structures, key="trend_struct")
            filtered = (
                records_asc
                if selected_struct == "All Structures"
                else [r for r in records_asc if r["structure_name"] == selected_struct]
            )
            trend_rows = build_defect_trend(filtered)
            trend_df = pd.DataFrame(trend_rows)

            if len(trend_df) >= 1:
                chart_df = trend_df.set_index("inspection_code")[
                    ["corrosion_pct", "crack_pct", "coating_damage_pct", "total_defect_pct"]
                ]
                chart_df.columns = ["Corrosion (%)", "Crack (%)", "Coating Damage (%)", "Total Defect (%)"]
                st.line_chart(chart_df)

            st.dataframe(trend_df, width="stretch", hide_index=True)
            st.warning(
                "Trend Disclaimer: AquaSentinel tracks visible segmented defect-area percentages across stored images. "
                "It does not calculate physical corrosion speed, remaining structural life, or failure dates."
            )

    with tab_rep:
        render_pdf_export_block(records_desc, key_prefix="hist_tab")


elif active_page == "About":
    render_page_header(
        "Model Evaluation & System Architecture",
        "Measured test-set segmentation performance, training history, and platform architecture overview.",
    )

    tab_eval, tab_arch = st.tabs(["Model Evaluation Metrics", "System Architecture"])

    with tab_eval:
        if not EVAL_METRICS_PATH.exists():
            render_empty_state(
                "No Evaluation Metrics Found",
                "Run `python train.py` to train the U-Net and generate `saved_models/evaluation_metrics.json`.",
            )
        else:
            eval_data = json.loads(EVAL_METRICS_PATH.read_text(encoding="utf-8"))
            metrics = eval_data["metrics"]

            st.warning(eval_data.get("disclaimer", "Measured on synthetic test split only."))

            top1, top2, top3, top4, top5 = st.columns(5)
            top1.metric("Pixel Accuracy", f"{metrics['accuracy'] * 100:.2f}%")
            top2.metric("Macro Precision", f"{metrics['macro_defect_avg']['precision']:.4f}")
            top3.metric("Macro Recall", f"{metrics['macro_defect_avg']['recall']:.4f}")
            top4.metric("Macro F1 / Dice", f"{metrics['macro_defect_avg']['dice']:.4f}")
            top5.metric("Macro IoU", f"{metrics['macro_defect_avg']['iou']:.4f}")

            st.caption(
                f"Evaluated on {eval_data['num_test_samples']} held-out `{eval_data['split']}` images "
                f"| Best Epoch: {eval_data.get('best_epoch')} "
                f"| Dataset: {eval_data.get('dataset_type')} "
                f"| Evaluated At: {eval_data.get('evaluated_at')}"
            )

            per_class_rows = []
            for cls_name in ("Background", "Corrosion", "Crack", "Coating Damage"):
                m = metrics[cls_name]
                per_class_rows.append({
                    "Class": cls_name,
                    "Precision": round(m["precision"], 4),
                    "Recall": round(m["recall"], 4),
                    "F1-Score": round(m["f1"], 4),
                    "Dice Coefficient": round(m["dice"], 4),
                    "IoU": round(m["iou"], 4),
                    "Ground-Truth Pixels": m["support_pixels"],
                    "Predicted Pixels": m["predicted_pixels"],
                })
            st.subheader("Per-Class Held-Out Test Metrics")
            st.dataframe(pd.DataFrame(per_class_rows), width="stretch", hide_index=True)

            if HISTORY_PATH.exists():
                hist_data = json.loads(HISTORY_PATH.read_text(encoding="utf-8"))
                hist_df = pd.DataFrame(hist_data["history"])
                st.subheader("Training & Validation Curves")
                c_left, c_right = st.columns(2)
                with c_left:
                    loss_df = hist_df.set_index("epoch")[["train_loss", "val_loss"]]
                    loss_df.columns = ["Training Loss", "Validation Loss"]
                    st.line_chart(loss_df)
                with c_right:
                    dice_df = hist_df.set_index("epoch")[["val_macro_defect_dice", "val_macro_defect_iou"]]
                    dice_df.columns = ["Val Macro Defect Dice", "Val Macro Defect IoU"]
                    st.line_chart(dice_df)
                st.dataframe(hist_df, width="stretch", hide_index=True)

    with tab_arch:
        st.markdown(
            """
            ### System Architecture
            - **Enhancement Engine:** Gray-world colour correction, gamma adjustment, multi-scale LAB CLAHE, edge-preserving bilateral denoising, and unsharp masking.
            - **Segmentation Network:** Lightweight CPU-compatible PyTorch U-Net (`1.94M` parameters, `256 × 256` input) segmenting `Background / Normal`, `Corrosion`, `Crack`, and `Protective Coating Damage`.
            - **Condition Persistence:** Local SQLite database (`database/aquasentinel.db`) storing inspection metadata, image artifacts, comparability assessments, and ReportLab PDF export.
            """
        )
