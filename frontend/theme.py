import base64
import html
from pathlib import Path

import streamlit as st


def clean_html(markup: str) -> str:
    """Strip leading indentation per line so Streamlit Markdown never parses HTML as <pre><code>."""
    return "\n".join(line.lstrip() for line in markup.strip().splitlines() if line.strip())


SVG_ICONS = {
    "logo": clean_html("""
        <svg width="28" height="28" viewBox="0 0 28 28" fill="none" xmlns="http://www.w3.org/2000/svg">
            <rect x="1.5" y="1.5" width="25" height="25" rx="6" fill="#0B243E" stroke="#14B8A6" stroke-width="1.5"/>
            <path d="M6 15.5C8.5 13 11 13 14 15.5C17 18 19.5 18 22 15.5" stroke="#38BDF8" stroke-width="1.8" stroke-linecap="round"/>
            <path d="M6 10.5C8.5 8 11 8 14 10.5C17 13 19.5 13 22 10.5" stroke="#14B8A6" stroke-width="1.8" stroke-linecap="round"/>
            <circle cx="14" cy="20.2" r="1.5" fill="#38BDF8"/>
        </svg>
    """),
    "enhance": clean_html("""
        <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#0EA5A4" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
            <circle cx="12" cy="12" r="3"></circle>
            <path d="M12 2v2m0 16v2M4.93 4.93l1.41 1.41m11.32 11.32l1.41 1.41M2 12h2m16 0h2M4.93 19.07l1.41-1.41m11.32-11.32l1.41-1.41"></path>
        </svg>
    """),
    "detect": clean_html("""
        <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#0EA5A4" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
            <path d="M3 7V5a2 2 0 0 1 2-2h2M17 3h2a2 2 0 0 1 2 2v2M21 17v2a2 2 0 0 1-2 2h-2M7 21H5a2 2 0 0 1-2-2v-2"></path>
            <circle cx="12" cy="12" r="4"></circle>
        </svg>
    """),
    "monitor": clean_html("""
        <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#0EA5A4" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
            <path d="M3 3v18h18"></path>
            <path d="m19 9-5 5-4-4-3 3"></path>
        </svg>
    """),
    "report": clean_html("""
        <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#0EA5A4" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
            <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"></path>
            <path d="M14 2v6h6"></path>
            <path d="M8 13h8M8 17h5"></path>
        </svg>
    """),
}


def inject_custom_css():
    """Inject refined marine-tech theme styling across the Streamlit app."""
    st.markdown(
        clean_html("""
        <style>
        :root {
            --aqua-navy-950: #061322;
            --aqua-navy-900: #0A1D33;
            --aqua-navy-800: #0F2B46;
            --aqua-teal-500: #0EA5A4;
            --aqua-teal-600: #0D9488;
            --aqua-cyan-400: #38BDF8;
            --aqua-surface: #FFFFFF;
            --aqua-canvas: #F4F7FA;
            --aqua-border: #E2E8F0;
            --aqua-text: #0F172A;
            --aqua-muted: #475569;
        }

        html, body {
            font-family: "Inter", "Segoe UI", system-ui, -apple-system, sans-serif;
        }

        .stApp {
            background-color: var(--aqua-canvas);
            color: var(--aqua-text);
            font-family: "Inter", "Segoe UI", system-ui, -apple-system, sans-serif;
        }

        header[data-testid="stHeader"] {
            background: rgba(244, 247, 250, 0.88);
            backdrop-filter: blur(8px);
            border-bottom: 1px solid #E2E8F0;
        }

        .block-container {
            padding-top: 4.25rem !important;
            padding-bottom: 2.8rem !important;
            max-width: 1320px;
        }

        /* Dark Ocean Sidebar */
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #061322 0%, #091E34 100%);
            border-right: 1px solid rgba(56, 189, 248, 0.14);
        }

        section[data-testid="stSidebar"] h1,
        section[data-testid="stSidebar"] h2,
        section[data-testid="stSidebar"] h3,
        section[data-testid="stSidebar"] p,
        section[data-testid="stSidebar"] label,
        section[data-testid="stSidebar"] .stMarkdown {
            color: #E2E8F0 !important;
        }

        section[data-testid="stSidebar"] .stCaption,
        section[data-testid="stSidebar"] small {
            color: #94A3B8 !important;
        }

        section[data-testid="stSidebar"] hr {
            border-color: rgba(148, 163, 184, 0.20) !important;
        }

        section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {
            background-color: rgba(15, 43, 70, 0.72);
            border: 1px dashed rgba(56, 189, 248, 0.38);
            border-radius: 10px;
        }

        section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] span,
        section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] small {
            color: #CBD5E1 !important;
        }

        section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button {
            background-color: #0F2B46 !important;
            color: #F8FAFC !important;
            border: 1px solid rgba(56, 189, 248, 0.35) !important;
        }

        section[data-testid="stSidebar"] .stSelectbox div[data-baseweb="select"] > div {
            background-color: #0F2B46 !important;
            border: 1px solid rgba(56, 189, 248, 0.32) !important;
        }

        section[data-testid="stSidebar"] .stSelectbox div[data-baseweb="select"] span,
        section[data-testid="stSidebar"] .stSelectbox div[data-baseweb="select"] div,
        section[data-testid="stSidebar"] .stSelectbox div[data-baseweb="select"] svg {
            color: #F8FAFC !important;
            fill: #CBD5E1 !important;
        }

        section[data-testid="stSidebar"] [data-testid="stExpander"] summary,
        section[data-testid="stSidebar"] [data-testid="stExpander"] summary span,
        section[data-testid="stSidebar"] [data-testid="stExpander"] summary svg {
            color: #E2E8F0 !important;
            fill: #CBD5E1 !important;
        }

        section[data-testid="stSidebar"] button[kind="secondary"] {
            background-color: #0F2B46 !important;
            border: 1px solid rgba(56, 189, 248, 0.30) !important;
            color: #F8FAFC !important;
        }

        section[data-testid="stSidebar"] button[kind="secondary"]:hover {
            border-color: #0EA5A4 !important;
            background-color: #133759 !important;
        }

        /* High-contrast popover list items across light/dark controls */
        div[data-baseweb="popover"] ul[role="listbox"] {
            background-color: #FFFFFF !important;
        }
        div[data-baseweb="popover"] ul[role="listbox"] li {
            color: #0F172A !important;
        }

        /* Top Navigation Brand Shell */
        .stApp .aqua-topbar-shell {
            background: #061322;
            border: 1px solid #133252;
            border-radius: 14px;
            padding: 0.8rem 1.2rem;
            margin-bottom: 1.05rem;
            display: flex;
            align-items: center;
            justify-content: space-between;
            box-shadow: 0 4px 18px rgba(6, 19, 34, 0.10);
        }

        .stApp .aqua-brand-wrap {
            display: flex;
            align-items: center;
            gap: 0.78rem;
        }

        .stApp .aqua-brand-name {
            font-size: 1.12rem;
            font-weight: 700;
            letter-spacing: -0.015em;
            color: #F8FAFC !important;
            line-height: 1.15;
        }

        .stApp .aqua-brand-tag {
            font-size: 0.72rem;
            color: #7DD3FC !important;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            font-weight: 600;
        }

        .stApp .aqua-status-chip {
            display: inline-flex;
            align-items: center;
            gap: 0.42rem;
            padding: 0.3rem 0.75rem;
            border-radius: 999px;
            font-size: 0.76rem;
            font-weight: 600;
            background: rgba(14, 165, 164, 0.16);
            color: #5EEAD4 !important;
            border: 1px solid rgba(20, 184, 166, 0.40);
            white-space: nowrap;
        }

        .stApp .aqua-status-chip.warn {
            background: rgba(245, 158, 11, 0.16);
            color: #FCD34D !important;
            border-color: rgba(245, 158, 11, 0.40);
        }

        /* Buttons */
        .stButton > button {
            border-radius: 9px;
            font-weight: 600;
            border: 1px solid #CBD5E1;
            padding: 0.48rem 0.95rem;
            transition: all 0.18s ease;
        }

        .stButton > button[kind="primary"] {
            background-color: #0EA5A4 !important;
            border-color: #0EA5A4 !important;
            color: #FFFFFF !important;
            box-shadow: 0 2px 8px rgba(14, 165, 164, 0.25);
        }

        .stButton > button[kind="primary"]:hover {
            background-color: #0D9488 !important;
            border-color: #0D9488 !important;
            transform: translateY(-1px);
        }

        .stButton > button[kind="secondary"]:hover {
            border-color: #0EA5A4 !important;
            color: #0F2B46 !important;
        }

        .stDownloadButton > button {
            border-radius: 9px;
            font-weight: 600;
            border: 1px solid #CBD5E1;
            transition: all 0.18s ease;
        }

        .stDownloadButton > button:hover {
            border-color: #0EA5A4;
        }

        /* Hero Section */
        .stApp .aqua-hero {
            background: linear-gradient(135deg, #061322 0%, #0A223B 60%, #0E2F4F 100%);
            border: 1px solid #163B61;
            border-radius: 16px;
            padding: 2.2rem 2.25rem;
            margin-bottom: 1.35rem;
            box-shadow: 0 12px 32px rgba(6, 19, 34, 0.14);
        }

        .stApp .aqua-hero-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
            gap: 2rem;
            align-items: center;
        }

        .stApp .aqua-hero-eyebrow {
            display: inline-block;
            font-size: 0.74rem;
            font-weight: 700;
            letter-spacing: 0.1em;
            text-transform: uppercase;
            color: #38BDF8 !important;
            background: rgba(56, 189, 248, 0.12);
            border: 1px solid rgba(56, 189, 248, 0.30);
            padding: 0.28rem 0.75rem;
            border-radius: 999px;
            margin-bottom: 0.9rem;
        }

        .stApp .aqua-hero h1.aqua-hero-title {
            font-size: 2.6rem;
            font-weight: 800;
            letter-spacing: -0.025em;
            color: #FFFFFF !important;
            margin: 0 0 0.35rem 0;
            padding: 0;
            line-height: 1.1;
        }

        .stApp .aqua-hero .aqua-hero-subtitle {
            font-size: 1.22rem;
            font-weight: 600;
            color: #5EEAD4 !important;
            margin: 0 0 1rem 0;
            line-height: 1.35;
        }

        .stApp .aqua-hero p.aqua-hero-desc {
            font-size: 0.98rem;
            line-height: 1.65;
            color: #CBD5E1 !important;
            margin: 0;
            max-width: 540px;
        }

        .stApp .aqua-hero-img-frame {
            border-radius: 12px;
            overflow: hidden;
            border: 1px solid rgba(56, 189, 248, 0.28);
            box-shadow: 0 10px 26px rgba(2, 8, 17, 0.45);
            background: #040D18;
        }

        .stApp .aqua-hero-img-frame img {
            width: 100%;
            display: block;
            object-fit: cover;
        }

        /* Compact Feature Cards */
        .stApp .aqua-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 1.15rem 1.2rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04), 0 4px 12px rgba(15, 23, 42, 0.03);
            transition: transform 0.18s ease, box-shadow 0.18s ease, border-color 0.18s ease;
            height: 100%;
        }

        .stApp .aqua-card:hover {
            transform: translateY(-2px);
            border-color: #99F6E4;
            box-shadow: 0 6px 20px rgba(14, 165, 164, 0.09);
        }

        .stApp .aqua-card-icon {
            width: 38px;
            height: 38px;
            border-radius: 9px;
            background: #F0FDFA;
            border: 1px solid #CCFBF1;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            margin-bottom: 0.7rem;
        }

        .stApp .aqua-card-title {
            font-size: 0.98rem;
            font-weight: 700;
            color: #0F172A !important;
            margin: 0 0 0.32rem 0;
        }

        .stApp .aqua-card-text {
            font-size: 0.85rem;
            line-height: 1.5;
            color: #475569 !important;
            margin: 0;
        }

        /* Page Header & KPI Cards */
        .stApp .aqua-page-header {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-left: 4px solid #0EA5A4;
            border-radius: 12px;
            padding: 1rem 1.25rem;
            margin-bottom: 1.15rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.03);
        }

        .stApp .aqua-page-title {
            font-size: 1.42rem;
            font-weight: 700;
            color: #0F172A !important;
            margin: 0 0 0.2rem 0;
            letter-spacing: -0.015em;
        }

        .stApp .aqua-page-sub {
            font-size: 0.88rem;
            color: #475569 !important;
            margin: 0;
        }

        .stApp .aqua-kpi-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 0.95rem 1.05rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        }

        .stApp .aqua-kpi-label {
            font-size: 0.74rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #64748B !important;
            margin-bottom: 0.3rem;
        }

        .stApp .aqua-kpi-val {
            font-size: clamp(1.02rem, 1.45vw, 1.32rem);
            font-weight: 700;
            color: #0F172A !important;
            font-variant-numeric: tabular-nums;
            line-height: 1.25;
            overflow-wrap: anywhere;
        }

        .stApp .aqua-kpi-sub {
            font-size: 0.78rem;
            color: #64748B !important;
            margin-top: 0.22rem;
        }

        .stApp .aqua-empty-state {
            background: #FFFFFF;
            border: 1px dashed #CBD5E1;
            border-radius: 12px;
            padding: 1.85rem 1.4rem;
            text-align: center;
            color: #475569 !important;
            margin: 0.75rem 0;
        }

        .stApp .aqua-empty-title {
            font-size: 1rem;
            font-weight: 700;
            color: #0F172A !important;
            margin-bottom: 0.35rem;
        }

        .stApp .aqua-panel {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 1rem 1.15rem;
            margin-bottom: 1rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.03);
        }

        .stApp .aqua-badge-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.5rem;
            margin: 0.5rem 0 0.75rem 0;
        }

        .stApp .aqua-defect-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.38rem;
            padding: 0.28rem 0.7rem;
            border-radius: 999px;
            font-size: 0.8rem;
            font-weight: 600;
            background: #FFFFFF;
            border: 1px solid #CBD5E1;
            color: #0F172A !important;
        }

        div[data-testid="stMetric"] {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 0.75rem 0.95rem;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
        }

        button[data-baseweb="tab"] {
            font-weight: 600;
            font-size: 0.9rem;
            padding: 0.55rem 0.95rem;
        }

        button[data-baseweb="tab"][aria-selected="true"] {
            color: #0D9488 !important;
        }

        @media (max-width: 768px) {
            .block-container {
                padding-top: 4.35rem !important;
                padding-left: 0.85rem !important;
                padding-right: 0.85rem !important;
            }
            .stApp .aqua-hero {
                padding: 1.35rem 1.15rem;
            }
            .stApp .aqua-hero h1.aqua-hero-title {
                font-size: 1.9rem;
            }
            .stApp .aqua-hero .aqua-hero-subtitle {
                font-size: 1.02rem;
            }
            .stApp .aqua-topbar-shell {
                flex-direction: column;
                align-items: flex-start;
                gap: 0.55rem;
            }
        }
        </style>
        """),
        unsafe_allow_html=True,
    )


def render_brand_header(checkpoint_valid, checkpoint_label):
    """Render consistent top brand bar with SVG emblem and live model status chip."""
    chip_cls = "aqua-status-chip" if checkpoint_valid else "aqua-status-chip warn"
    safe_label = html.escape(checkpoint_label)
    markup = clean_html(f"""
        <div class="aqua-topbar-shell">
            <div class="aqua-brand-wrap">
                {SVG_ICONS["logo"]}
                <div>
                    <div class="aqua-brand-name">AquaSentinel</div>
                    <div class="aqua-brand-tag">Underwater Metallic Infrastructure Inspection</div>
                </div>
            </div>
            <div class="{chip_cls}">
                <span>●</span>
                <span>{safe_label}</span>
            </div>
        </div>
    """)
    st.markdown(markup, unsafe_allow_html=True)


def render_page_header(title, subtitle):
    """Render a clean section header card."""
    markup = clean_html(f"""
        <div class="aqua-page-header">
            <div class="aqua-page-title">{html.escape(title)}</div>
            <p class="aqua-page-sub">{html.escape(subtitle)}</p>
        </div>
    """)
    st.markdown(markup, unsafe_allow_html=True)


def render_kpi_card(label, value, subtext=""):
    """Render a clean KPI card with tabular numbers."""
    sub_html = f'<div class="aqua-kpi-sub">{html.escape(subtext)}</div>' if subtext else ""
    markup = clean_html(f"""
        <div class="aqua-kpi-card">
            <div class="aqua-kpi-label">{html.escape(label)}</div>
            <div class="aqua-kpi-val">{html.escape(str(value))}</div>
            {sub_html}
        </div>
    """)
    st.markdown(markup, unsafe_allow_html=True)


def render_feature_card(icon_key, title, description):
    """Render a compact platform capability card for the homepage."""
    icon_svg = SVG_ICONS.get(icon_key, "")
    markup = clean_html(f"""
        <div class="aqua-card">
            <div class="aqua-card-icon">{icon_svg}</div>
            <div class="aqua-card-title">{html.escape(title)}</div>
            <p class="aqua-card-text">{html.escape(description)}</p>
        </div>
    """)
    st.markdown(markup, unsafe_allow_html=True)


def render_empty_state(title, message):
    """Render a clean empty-state card when no data is present."""
    markup = clean_html(f"""
        <div class="aqua-empty-state">
            <div class="aqua-empty-title">{html.escape(title)}</div>
            <div>{html.escape(message)}</div>
        </div>
    """)
    st.markdown(markup, unsafe_allow_html=True)


def render_detected_defect_pills(detected_classes):
    """Render crisp color-coded status pills for detected defect classes."""
    color_map = {
        "Corrosion": "#FF5722",
        "Crack": "#CA8A04",
        "Coating Damage": "#C026D3",
    }
    if not detected_classes:
        pills = '<span class="aqua-defect-pill"><span style="color:#0EA5A4;">●</span> No Surface Defects Flagged</span>'
    else:
        pills = "".join(
            f'<span class="aqua-defect-pill"><span style="color:{color_map.get(cls, "#0EA5A4")};">■</span> {html.escape(cls)}</span>'
            for cls in detected_classes
        )
    st.markdown(clean_html(f'<div class="aqua-badge-row">{pills}</div>'), unsafe_allow_html=True)


def image_to_base64_uri(image_path: Path):
    """Return a data URI for local PNG/JPG image assets so HTML embeds work offline."""
    if not image_path.exists():
        return None
    raw = image_path.read_bytes()
    b64 = base64.b64encode(raw).decode("ascii")
    mime = "image/jpeg" if image_path.suffix.lower() in {".jpg", ".jpeg"} else "image/png"
    return f"data:{mime};base64,{b64}"
