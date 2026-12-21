"""
HỆ THỐNG ĐÁNH GIÁ BẤT ĐỐI XỨNG KHUÔN MẶT 3D - MVP 1.2
Streamlit entry point. See README.md for architecture notes.
"""

from __future__ import annotations

import base64
import hashlib
import json
from io import BytesIO

import numpy as np
import plotly.graph_objects as go
import streamlit as st
import textwrap

# Safe wrapper: Ensure HTML blocks passed to st.markdown are never mangled into <pre><code> by CommonMark
_orig_st_markdown = st.markdown

def _safe_st_markdown(body, *args, **kwargs):
    if isinstance(body, str) and kwargs.get("unsafe_allow_html", False):
        body = textwrap.dedent(body).strip()
    return _orig_st_markdown(body, *args, **kwargs)

st.markdown = _safe_st_markdown

from streamlit_javascript import st_javascript

import importlib
from modules import colormap, geometry as geo, io_utils, report, viewer
importlib.reload(viewer)
importlib.reload(geo)

st.set_page_config(
    layout="wide",
    page_title="3D Facial Asymmetry Assessment",
    initial_sidebar_state="expanded",
)

# --------------------------------------------------------------------------- #
# Dark theme (clinical cyberpunk)
# --------------------------------------------------------------------------- #
st.markdown(
    """
    <link href="https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=Inter:wght@300;400;500;600&family=JetBrains+Mono:wght@400;500;600&display=swap" rel="stylesheet">
    <style>
    /* ── BASE ── */
    header[data-testid="stHeader"], footer { display:none !important; }
    .block-container { padding:0.6rem 1.2rem 1rem !important; max-width:100% !important; }
    .stApp {
        background: radial-gradient(ellipse at 18% 0%, #0a1830 0%, #060c14 65%) fixed !important;
        color: #cbd5e1;
        font-family: 'Inter', sans-serif;
    }
    section[data-testid="stSidebar"] {
        background: #07101d !important;
        border-right: 1px solid rgba(0,194,255,0.09) !important;
    }
    h1,h2,h3,h4,h5,h6 {
        font-family: 'Space Grotesk', sans-serif !important;
        color: #f1f5f9 !important;
        font-weight: 600 !important;
        letter-spacing: -0.02em !important;
    }
    /* ── TOPBAR ── */
    .topbar {
        display:flex; align-items:center; justify-content:space-between;
        padding:7px 14px; background:rgba(255,255,255,0.02);
        border:1px solid rgba(255,255,255,0.06); border-radius:7px;
        margin-bottom:10px;
    }
    .topbar-brand {
        font-family:'Space Grotesk',sans-serif; font-size:13px; font-weight:700;
        color:#00c2ff; letter-spacing:0.06em; text-transform:uppercase;
    }
    .topbar-file {
        font-family:'JetBrains Mono',monospace; font-size:11px; color:#64748b;
        background:rgba(255,255,255,0.03); padding:2px 8px;
        border-radius:4px; border:1px solid rgba(255,255,255,0.06);
    }
    .topbar-meta { font-family:'Inter',sans-serif; font-size:10px; color:#334155; letter-spacing:0.04em; }
    /* ── METRIC CARDS ── */
    .metric-box {
        background:rgba(255,255,255,0.02); border:1px solid rgba(255,255,255,0.06);
        border-left:3px solid #00c2ff; border-radius:7px;
        padding:11px 14px; margin-bottom:7px;
    }
    .metric-label {
        font-family:'Inter',sans-serif; font-size:9px; letter-spacing:0.12em;
        text-transform:uppercase; color:#94a3b8; font-weight:600; margin-bottom:1px;
    }
    .metric-value {
        font-family:'JetBrains Mono',monospace; font-size:26px;
        font-weight:600; color:#00c2ff; line-height:1.1;
    }
    .metric-sub { font-family:'Inter',sans-serif; font-size:10px; color:#94a3b8; margin-top:2px; }
    /* ── FAS HERO (signature animated element) ── */
    .fas-hero-box {
        background:rgba(0,194,255,0.04); border:1px solid rgba(0,194,255,0.1);
        border-radius:9px; padding:14px 16px 10px; text-align:center;
        margin-bottom:7px; position:relative; overflow:hidden;
    }
    .fas-hero-box::before {
        content:''; position:absolute; inset:0;
        background:radial-gradient(ellipse at 50% 0%, rgba(0,194,255,0.06) 0%, transparent 70%);
        pointer-events:none;
    }
    .fas-hero {
        font-family:'Space Grotesk',sans-serif; font-size:50px; font-weight:700;
        line-height:1; letter-spacing:-0.03em; display:block; text-align:center;
        animation:fasGlow 3s ease-in-out infinite;
    }
    @keyframes fasGlow {
        0%,100% { filter:drop-shadow(0 0 6px currentColor); }
        50%      { filter:drop-shadow(0 0 22px currentColor) drop-shadow(0 0 44px currentColor); }
    }
    /* ── STAT MINI CARDS ── */
    .stat-mini {
        background:rgba(255,255,255,0.025); border:1px solid rgba(255,255,255,0.06);
        border-radius:6px; padding:7px 5px; text-align:center;
    }
    .stat-mini-label {
        font-family:'Inter',sans-serif; font-size:8px; letter-spacing:0.1em;
        text-transform:uppercase; color:#94a3b8; margin-bottom:1px;
    }
    .stat-mini-value { font-family:'JetBrains Mono',monospace; font-size:15px; font-weight:600; color:#e2e8f0; }
    .stat-mini-unit { font-family:'Inter',sans-serif; font-size:8px; color:#64748b; }
    /* ── ICP STATUS BAR ── */
    .icp-bar {
        background:rgba(255,255,255,0.02); border:1px solid rgba(255,255,255,0.05);
        border-radius:6px; padding:7px 10px; display:flex; align-items:center;
        gap:8px; font-family:'JetBrains Mono',monospace; font-size:10px; color:#cbd5e1;
        margin-bottom:7px;
    }
    .icp-dot { width:6px; height:6px; border-radius:50%; flex-shrink:0; }
    .icp-dot.ok  { background:#10b981; box-shadow:0 0 5px #10b981; }
    .icp-dot.warn{ background:#f59e0b; box-shadow:0 0 5px #f59e0b; }
    /* ── REGION BAR GAUGES ── */
    .region-bar-wrap { margin-bottom:5px; }
    .region-bar-label {
        display:flex; justify-content:space-between;
        font-family:'Inter',sans-serif; font-size:10px; color:#cbd5e1; margin-bottom:3px;
    }
    .region-bar-track { height:5px; background:rgba(255,255,255,0.05); border-radius:3px; overflow:hidden; }
    .region-bar-fill  { height:100%; border-radius:3px; }
    /* ── LANDMARK WIZARD ── */
    .lm-list { margin:6px 0; }
    .lm-item {
        display:flex; align-items:center; gap:9px; padding:4px 7px;
        border-radius:5px; margin-bottom:2px; font-family:'Inter',sans-serif;
        font-size:11px; font-weight:500; transition:background 0.15s;
    }
    .lm-dot { width:7px; height:7px; border-radius:50%; flex-shrink:0; }
    .lm-item.active { background:rgba(0,194,255,0.1); color:#00c2ff; }
    .lm-item.active .lm-dot { background:#00c2ff; box-shadow:0 0 5px #00c2ff; }
    .lm-item.done { color:#10b981; }
    .lm-item.done .lm-dot { background:#10b981; }
    .lm-item.pending { color:#1e293b; }
    .lm-item.pending .lm-dot { background:transparent; border:1px solid #1e293b; }
    .lm-hint {
        font-family:'Inter',sans-serif; font-size:11px; color:#94a3b8;
        padding:6px 10px; background:rgba(0,194,255,0.03);
        border-left:2px solid rgba(0,194,255,0.25); border-radius:0 4px 4px 0;
        margin:4px 0 7px; line-height:1.5;
    }
    /* ── BUTTONS ── */
    div.stButton > button {
        background:rgba(0,194,255,0.07) !important; color:#00c2ff !important;
        border:1px solid rgba(0,194,255,0.2) !important; border-radius:6px !important;
        font-family:'Space Grotesk',sans-serif !important; font-weight:600 !important;
        font-size:11px !important; letter-spacing:0.07em !important;
        text-transform:uppercase !important; padding:7px 12px !important;
        box-shadow:none !important; transition:all 0.18s ease !important; width:100%;
    }
    div.stButton > button:hover {
        background:rgba(0,194,255,0.14) !important;
        border-color:rgba(0,194,255,0.45) !important;
        box-shadow:0 0 16px rgba(0,194,255,0.12) !important;
    }
    div.stButton > button[kind="primary"] {
        background:linear-gradient(135deg, rgba(0,52,160,0.7) 0%, rgba(0,194,255,0.35) 100%) !important;
        border-color:rgba(0,194,255,0.35) !important;
        box-shadow:0 2px 10px rgba(0,194,255,0.18) !important;
    }
    div.stButton > button[kind="primary"]:hover {
        box-shadow:0 4px 18px rgba(0,194,255,0.32) !important;
    }
    /* ── FORM CONTROLS ── */
    div.stNumberInput input, div.stTextInput input,
    div[data-testid="stNumberInput"] input, div[data-testid="stTextInput"] input {
        background-color: #0a111e !important;
        background: #0a111e !important;
        border: 1px solid rgba(0,194,255,0.2) !important;
        color: #ffffff !important;
        font-family: 'JetBrains Mono', monospace !important;
        font-size: 13px !important;
        border-radius: 5px !important;
    }
    div.stNumberInput input:focus, div.stTextInput input:focus,
    div[data-testid="stNumberInput"] input:focus, div[data-testid="stTextInput"] input:focus {
        border-color: rgba(0,194,255,0.6) !important;
        box-shadow: 0 0 0 1px rgba(0,194,255,0.3) !important;
        background-color: #0a111e !important;
        color: #ffffff !important;
    }
    div.stNumberInput label, div.stTextInput label {
        font-family:'Inter',sans-serif !important; font-size:11px !important;
        color:#cbd5e1 !important; letter-spacing:0.05em !important;
    }
    div.stProgress > div > div > div {
        background:linear-gradient(90deg, #0040b0, #00c2ff) !important; border-radius:2px !important;
    }
    div.stProgress > div { background:rgba(255,255,255,0.04) !important; border-radius:2px !important; }
    hr { border-color:rgba(255,255,255,0.05) !important; margin:10px 0 !important; }
    div.stExpander {
        border:1px solid rgba(255,255,255,0.05) !important;
        border-radius:6px !important; background:rgba(255,255,255,0.01) !important;
    }
    div.stExpander > details > summary {
        font-family:'Space Grotesk',sans-serif !important;
        font-size:11.5px !important; color:#cbd5e1 !important; letter-spacing:0.04em !important;
    }
    /* Global sidebar legibility improvements */
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] span,
    section[data-testid="stSidebar"] summary,
    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3,
    section[data-testid="stSidebar"] h4,
    section[data-testid="stSidebar"] h5,
    section[data-testid="stSidebar"] h6,
    section[data-testid="stSidebar"] div[data-testid="stMarkdownContainer"] {
        color: #cbd5e1 !important;
    }
    div.stAlert { border-radius:6px !important; font-family:'Inter',sans-serif !important; font-size:11px !important; }
    div[data-testid="stFileUploader"] {
        border:1px dashed rgba(0,194,255,0.3) !important;
        border-radius:8px !important; background:rgba(0,194,255,0.03) !important;
    }
    div[data-testid="stFileUploader"] section {
        background: transparent !important;
        padding: 15px !important;
    }
    div[data-testid="stFileUploader"] div[data-testid="stMarkdownContainer"] p {
        color: #94a3b8 !important;
    }
    div[data-testid="stFileUploader"] span {
        color: #64748b !important;
    }
    .glass-card {
        background: radial-gradient(circle at 50% 50%, rgba(13, 25, 41, 0.65) 0%, rgba(8, 15, 28, 0.8) 100%);
        backdrop-filter: blur(20px);
        border: 1px solid rgba(0, 194, 255, 0.2);
        border-radius: 16px;
        padding: 40px 35px;
        text-align: center;
        box-shadow: 0 20px 50px rgba(0, 0, 0, 0.8), 0 0 30px rgba(0, 194, 255, 0.05);
        max-width: 600px;
        margin: 6vh auto 20px;
        position: relative;
    }
    .glass-card::after {
        content: '';
        position: absolute;
        inset: 0;
        border-radius: 16px;
        padding: 1px;
        background: linear-gradient(135deg, rgba(0, 194, 255, 0.3), transparent 40%, transparent 60%, rgba(0, 255, 204, 0.2));
        -webkit-mask: linear-gradient(#fff 0 0) content-box, linear-gradient(#fff 0 0);
        -webkit-mask-composite: xor;
        mask-composite: exclude;
        pointer-events: none;
    }
    .logo-container {
        position: relative;
        width: 320px;
        height: 307px;
        margin: 0 auto 25px;
        overflow: hidden;
        border-radius: 12px;
        box-shadow: 0 8px 32px rgba(0, 194, 255, 0.25);
        border: 1px solid rgba(0, 194, 255, 0.15);
        background: rgba(10, 24, 48, 0.4);
    }
    .startup-logo {
        width: 100%;
        height: 100%;
        object-fit: cover;
        display: block;
        filter: drop-shadow(0 0 10px rgba(0, 194, 255, 0.2));
        transition: transform 0.5s ease;
    }
    .logo-container:hover .startup-logo {
        transform: scale(1.03);
    }
    .scanner-line {
        position: absolute;
        top: 0;
        left: 0;
        width: 100%;
        height: 4px;
        background: linear-gradient(90deg, transparent, #00c2ff, #00ffcc, #00c2ff, transparent);
        box-shadow: 0 0 12px #00c2ff, 0 0 20px #00ffcc;
        animation: scanAnimation 4s linear infinite;
        opacity: 0.8;
        pointer-events: none;
    }
    @keyframes scanAnimation {
        0% { top: 0%; }
        50% { top: 100%; }
        100% { top: 0%; }
    }
    .caduceus-icon {
        font-size: 60px;
        margin-bottom: 20px;
        color: #00c2ff;
        text-shadow: 0 0 20px rgba(0, 194, 255, 0.4);
        display: inline-block;
    }
    .card-title {
        margin-bottom: 12px;
        font-size: 26px;
        font-weight: 700;
        letter-spacing: -0.02em;
    }
    .card-subtitle {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 13px;
        font-weight: 600;
        letter-spacing: 0.15em;
        color: #00c2ff;
        text-transform: uppercase;
        margin-top: 10px;
        margin-bottom: 8px;
    }
    .card-desc {
        font-size: 12.5px;
        color: #94a3b8;
        line-height: 1.6;
        margin-bottom: 20px;
    }
    .demo-btn-container div.stButton > button {
        background: linear-gradient(135deg, rgba(0, 194, 255, 0.1) 0%, rgba(0, 255, 204, 0.15) 100%) !important;
        border-color: rgba(0, 194, 255, 0.3) !important;
        color: #00ffcc !important;
        box-shadow: 0 4px 15px rgba(0, 194, 255, 0.08) !important;
        animation: pulseGlow 2.5s infinite alternate;
    }
    .demo-btn-container div.stButton > button:hover {
        background: linear-gradient(135deg, rgba(0, 194, 255, 0.18) 0%, rgba(0, 255, 204, 0.25) 100%) !important;
        border-color: rgba(0, 255, 204, 0.6) !important;
        box-shadow: 0 6px 22px rgba(0, 255, 204, 0.25) !important;
        transform: translateY(-1px);
    }
    @keyframes pulseGlow {
        0% {
            box-shadow: 0 4px 12px rgba(0, 194, 255, 0.08);
            border-color: rgba(0, 194, 255, 0.25);
        }
        100% {
            box-shadow: 0 4px 20px rgba(0, 255, 204, 0.22);
            border-color: rgba(0, 255, 204, 0.55);
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

_scan_name = st.session_state.get("_uploaded_name", "Chưa tải file")
st.markdown(
    f"""
    <div class="topbar">
        <span class="topbar-brand">🦋 Facial Asymmetry 3D</span>
        <span class="topbar-file">📁 {_scan_name}</span>
        <span class="topbar-meta">DMFR Q1 · Protocol v3.0 · Two-Stage ICP</span>
    </div>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------------------------------- #
# Session state init
# --------------------------------------------------------------------------- #
def _robust_vmax(d_values: "np.ndarray", threshold: float, percentile: float = 95.0,
                 vertices: np.ndarray = None, landmarks: dict = None, rotation: np.ndarray = None, origin: np.ndarray = None) -> float:
    """
    Compute a robust colormap maximum using a high percentile of |d|
    within a facial ROI (distance-based mask around facial landmarks)
    instead of the raw max, which is dominated by boundary outliers.

    percentile=90/95/99 → clips outlier vertices.
    If vertices and landmarks are provided, it only computes the percentile on vertices
    within a 110 mm radius of the center of landmarks to ignore neck, ears, and hair boundaries.
    """
    abs_d = np.abs(d_values)
    
    # Apply facial ROI mask if geometry is available
    if vertices is not None and landmarks is not None and rotation is not None and origin is not None:
        try:
            # Gather valid landmark coordinates
            lm_pts = [np.array(pt) for pt in landmarks.values() if pt is not None]
            if lm_pts:
                # Transform landmarks to orthogonal coordinate frame
                lm_t = (np.array(lm_pts) - origin) @ rotation.T
                # Compute center of the landmarks
                center_pt = lm_t.mean(axis=0)
                # Compute distances of all vertices to the center of landmarks
                dists = np.linalg.norm(vertices - center_pt, axis=1)
                # Filter to facial region (110 mm covers the entire face but excludes ears, neck, hair)
                face_mask = dists < 110.0
                roi_d = abs_d[face_mask]
                if len(roi_d) > 0:
                    abs_d = roi_d
        except Exception:
            pass

    p = float(np.percentile(abs_d, percentile))
    return max(p, threshold * 2.0, 0.5)


def _init_state():
    defaults = {
        "scan": None,
        "landmarks": {name: None for name in geo.LANDMARK_NAMES},
        "current_landmark": geo.LANDMARK_NAMES[0],
        "clinical_threshold": 1.5,
        "alignment_mode": "global",
        "result": None,
        "vertex_colors": None,
        "mag_colors": None,
        "sync_counter": 0,
        "proxy_target": 25000,
        "icp_max_corr": 4.0,
        "icp_max_iter": 200,
        "clear_local_storage": False,
        "write_local_storage": False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


_init_state()


def reset_case():
    st.session_state.landmarks = {name: None for name in geo.LANDMARK_NAMES}
    st.session_state.current_landmark = geo.LANDMARK_NAMES[0]
    st.session_state.result = None
    st.session_state.vertex_colors = None
    st.session_state.mag_colors = None
    st.session_state.sync_counter += 1
    st.session_state.clear_local_storage = True


# Clear localStorage on state reset (no rerun — viewer handles via $clear_storage)
if st.session_state.get("clear_local_storage"):
    st_javascript("window.parent.localStorage.removeItem('fa_landmarks_picked');")
    st_javascript("window.parent.localStorage.setItem('fa_active_landmark', 'Glabella');")
    st.session_state.clear_local_storage = False
# Write to localStorage if coordinates updated in python side
if st.session_state.get("write_local_storage"):
    cleaned_landmarks = {
        name: coords for name, coords in st.session_state.landmarks.items() if coords is not None
    }
    st_javascript(f"window.parent.localStorage.setItem('fa_landmarks_picked', '{json.dumps(cleaned_landmarks)}');")
    st_javascript(f"window.parent.localStorage.setItem('fa_active_landmark', '{st.session_state.current_landmark}');")
    st.session_state.write_local_storage = False

# --------------------------------------------------------------------------- #
# Upload Processing & Sidebar
# --------------------------------------------------------------------------- #
def process_upload(uploaded_file):
    file_bytes = uploaded_file.getvalue()
    current_hash = hashlib.md5(file_bytes).hexdigest()[:16]
    last_hash = st.session_state.get("_uploaded_hash")

    if st.session_state.scan is None or current_hash != last_hash:
        with st.spinner("Đang tải mô hình 3D..."):
            try:
                st.session_state.scan = io_utils.load_scan_from_zip(BytesIO(file_bytes))
                st.session_state["_uploaded_hash"] = current_hash
                st.session_state["_uploaded_name"] = uploaded_file.name
                reset_case()
                st.success(f"✓ Đã tải: {len(st.session_state.scan['mesh'].vertices):,} đỉnh")
            except Exception as e:
                st.error(f"Lỗi: {type(e).__name__}: {e}")
                st.session_state.scan = None
                st.session_state["_uploaded_hash"] = None


if st.session_state.scan is None:
    # Load startup logo (optimized webp)
    logo_base64 = ""
    try:
        import os
        logo_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logo_web.webp")
        if os.path.exists(logo_path):
            with open(logo_path, "rb") as f:
                logo_base64 = base64.b64encode(f.read()).decode()
    except Exception:
        pass

    if logo_base64:
        logo_html = f'<div class="logo-container"><img src="data:image/webp;base64,{logo_base64}" class="startup-logo" /><div class="scanner-line"></div></div>'
    else:
        logo_html = '<div class="caduceus-icon">⚕</div>'

    startup_html = f"""
    <div class="glass-card">
        {logo_html}
        <div class="card-subtitle">Hệ thống đánh giá chuyên sâu</div>
        <p class="card-desc">Tải lên tệp quét <code>.zip</code> xuất từ Scaniverse (chứa các tệp .obj, .mtl và texture) để thực hiện lượng hóa độ bất đối xứng và phân tích vùng mặt 3D.</p>
    </div>
    """.replace("\n", "").strip()

    st.markdown(startup_html, unsafe_allow_html=True)
    col1, col2, col3 = st.columns([1.2, 2.0, 1.2])
    with col2:
        uploaded = st.file_uploader("", type="zip", label_visibility="collapsed")
        if uploaded is not None:
            process_upload(uploaded)
            if st.session_state.scan is not None:
                st.rerun()
        else:
            import os
            demo_path = r"d:\Desktop\New folder\demo scaniverse.zip"
            if os.path.exists(demo_path):
                st.write("")
                st.markdown('<div class="demo-btn-container">', unsafe_allow_html=True)
                if st.button("🚀 Nạp mô hình thử nghiệm (Demo Scan)", use_container_width=True):
                    class DummyUploadedFile:
                        def __init__(self, path):
                            self.path = path
                            self.name = os.path.basename(path)
                        def getvalue(self):
                            with open(self.path, "rb") as f:
                                return f.read()
                    process_upload(DummyUploadedFile(demo_path))
                    st.rerun()
                st.markdown('</div>', unsafe_allow_html=True)
    st.stop()



# --------------------------------------------------------------------------- #
# Layout: Viewport (Main) - Controls (Control)
# --------------------------------------------------------------------------- #
col_main, col_control = st.columns([3.0, 1.0], gap="large")

result = st.session_state.result
landmarks = st.session_state.landmarks
landmarks_complete = all(landmarks[n] is not None for n in geo.LANDMARK_NAMES)
current_landmark = st.session_state.current_landmark

# --------------------------------------------------------------------------- #
# CỘT CHÍNH - 3D Viewport
# --------------------------------------------------------------------------- #
with col_main:
    st.markdown("### 🧠 3D Viewport")

    if result is None:
        scan = st.session_state.scan
        # Build texture data-URI so the 3D viewer can display the textured model
        _tex_uri = None
        if scan.get("texture_b64") and scan.get("texture_mime"):
            _tex_uri = f"data:{scan['texture_mime']};base64,{scan['texture_b64']}"
        # Prepare raycast geometry buffers
        vertices_b64 = io_utils.array_to_b64(scan["mesh"].vertices, np.float32)
        faces_b64 = io_utils.array_to_b64(scan["mesh"].faces, np.uint32)

        viewer.render_landmark_picker(
            vertices_b64=vertices_b64,
            faces_b64=faces_b64,
            obj_b64=scan["obj_b64"],
            mtl_b64=scan["mtl_b64"],
            landmarks=landmarks,
            current_landmark=current_landmark,
            landmark_names=geo.LANDMARK_NAMES,
            texture_uri=_tex_uri,
            height=720,
        )
    else:
        vcolors = st.session_state.vertex_colors
        # Robust vmax (P95 by default) — overridable by user slider
        _vmax_auto = _robust_vmax(
            result.d_values,
            result.threshold,
            percentile=float(st.session_state.get("vmax_pct", 95)),
            vertices=result.vertices,
            landmarks=landmarks,
            rotation=result.rotation,
            origin=result.origin
        )
        _vmax_hard = float(np.max(np.abs(result.d_values)))
        vmax_override = st.session_state.get("vmax_override", None)
        vmax = vmax_override if vmax_override else _vmax_auto

        # Recompute colors if vmax changed (user moved slider)
        _vmax_prev = st.session_state.get("_vmax_prev", None)
        if _vmax_prev != vmax:
            st.session_state.vertex_colors = colormap.signed_distance_to_rgb(result.d_values, vmax)
            st.session_state.mag_colors = colormap.magnitude_to_rgb(result.d_values, vmax)
            vcolors = st.session_state.vertex_colors
            st.session_state["_vmax_prev"] = vmax

        vertices_b64 = io_utils.array_to_b64(result.vertices, np.float32)
        faces_b64 = io_utils.array_to_b64(result.faces, np.uint32)
        colors_b64 = io_utils.array_to_b64(vcolors, np.uint8)
        d_b64 = io_utils.array_to_b64(result.d_values, np.float32)

        # Magnitude colors (|d| Hausdorff-style)
        mag_colors = st.session_state.get("mag_colors")
        if mag_colors is None:
            mag_colors = colormap.magnitude_to_rgb(result.d_values, vmax)
            st.session_state.mag_colors = mag_colors
        mag_colors_b64 = io_utils.array_to_b64(mag_colors, np.uint8)

        uv_b64 = None
        texture_uri = None
        scan = st.session_state.scan
        if result.uv is not None and scan.get("texture_b64"):
            uv = result.uv.copy()
            uv_b64 = io_utils.array_to_b64(uv, np.float32)
            texture_uri = f"data:{scan['texture_mime']};base64,{scan['texture_b64']}"
        elif result.uv is not None:
            uv = result.uv.copy()
            uv_b64 = io_utils.array_to_b64(uv, np.float32)

        # Prepare vector field data for 3D viewer (showing spaced-out vectors in most deviated regions)
        mags = np.linalg.norm(result.d_vectors, axis=1)
        valid_indices = np.where(mags > result.threshold)[0]
        
        # Sort valid indices by magnitude descending (largest deviations first)
        sorted_indices = valid_indices[np.argsort(mags[valid_indices])[::-1]]
        
        vector_field = []
        selected_positions = []
        v_normals = result.extra.get("vertex_normals")
        
        for idx in sorted_indices:
            if len(vector_field) >= 30:  # Limit to 30 vectors max to avoid clutter
                break
            pt = result.vertices[idx]
            vec = result.d_vectors[idx]
            d_val = result.d_values[idx]
            mag = float(mags[idx])
            norm = v_normals[idx].tolist() if v_normals is not None else [0.0, 0.0, 1.0]
            
            # Enforce spatial pruning (minimum 28mm distance between arrows for clean distribution)
            if len(selected_positions) == 0 or np.all(np.linalg.norm(np.array(selected_positions) - pt, axis=1) > 28.0):
                vector_field.append({
                    "origin": pt.tolist(),
                    "vector": vec.tolist(),
                    "normal": norm,
                    "d_value": float(d_val),
                    "magnitude": mag
                })
                selected_positions.append(pt.tolist())
                
        vector_field_json = json.dumps(vector_field)

        # Prepare landmark vectors
        lm_t = {
            n: geo.transform_points(np.array(landmarks[n]), result.rotation, result.origin)[0]
            for n in geo.LANDMARK_NAMES if landmarks[n] is not None
        }
        landmark_vectors = {}
        for name, pt in lm_t.items():
            dists = np.linalg.norm(result.vertices - pt, axis=1)
            closest_idx = np.argmin(dists)
            vec = result.d_vectors[closest_idx]
            mag = float(np.linalg.norm(vec))
            norm = v_normals[closest_idx].tolist() if v_normals is not None else [0.0, 0.0, 1.0]
            landmark_vectors[name] = {
                "origin": pt.tolist(),
                "vector": vec.tolist(),
                "normal": norm,
                "magnitude": mag
            }
        landmark_vectors_json = json.dumps(landmark_vectors)

        # Prepare regional summary vectors
        regional_vectors = {}
        if result.regional_stats:
            for rname, rs in result.regional_stats.items():
                if "vector" in rs and "origin" in rs:
                    pt = np.array(rs["origin"])
                    dists = np.linalg.norm(result.vertices - pt, axis=1)
                    closest_idx = np.argmin(dists)
                    norm = v_normals[closest_idx].tolist() if v_normals is not None else [0.0, 0.0, 1.0]
                    regional_vectors[rname] = {
                        "origin": rs["origin"],
                        "vector": rs["vector"],
                        "normal": norm,
                        "magnitude": rs["vector_magnitude"]
                    }
        regional_vectors_json = json.dumps(regional_vectors)

        viewer.render_heatmap_viewer(
            vertices_b64=vertices_b64,
            faces_b64=faces_b64,
            colors_b64=colors_b64,
            d_values_b64=d_b64,
            uv_b64=uv_b64,
            texture_uri=texture_uri,
            vmax=vmax,
            threshold=result.threshold,
            fas=result.fas,
            rmse=result.rmse,
            mag_colors_b64=mag_colors_b64,
            mean_abs_d=result.mean_abs_d,
            median_abs_d=result.median_abs_d,
            vector_field_json=vector_field_json,
            landmark_vectors_json=landmark_vectors_json,
            regional_vectors_json=regional_vectors_json,
            height=720,
        )

# --------------------------------------------------------------------------- #
# CỘT ĐIỀU KHIỂN - Landmarks & Dashboard
# --------------------------------------------------------------------------- #
with col_control:
    if result is None:
        st.markdown("### 🎯 Điểm mốc Giải phẫu")

        # Wizard progress
        n_done = sum(1 for n in geo.LANDMARK_NAMES if landmarks[n] is not None)
        st.progress(n_done / len(geo.LANDMARK_NAMES), text=f"Đã chọn {n_done}/6 điểm mốc")

        # Compact landmark list with dot indicators
        lm_html = '<div class="lm-list">'
        for name in geo.LANDMARK_NAMES:
            if name == current_landmark:
                cls = "active"
            elif landmarks[name] is not None:
                cls = "done"
            else:
                cls = "pending"
            coords = landmarks[name]
            coord_str = (
                f'<span style="font-family:\'JetBrains Mono\',monospace;font-size:9px;'
                f'opacity:0.55;margin-left:auto">({coords[0]:.0f},{coords[1]:.0f},{coords[2]:.0f})</span>'
                if coords else ""
            )
            lm_html += (
                f'<div class="lm-item {cls}">'
                f'<span class="lm-dot"></span>'
                f'<span style="flex:1">{name}</span>'
                f'{coord_str}</div>'
            )
        lm_html += '</div>'
        st.markdown(lm_html, unsafe_allow_html=True)

        hint = geo.LANDMARK_HINTS.get(current_landmark, "")
        if hint:
            st.markdown(f'<div class="lm-hint">ℹ {hint}</div>', unsafe_allow_html=True)

        # Sync / Undo / Reset buttons
        c_sync, c_undo, c_reset = st.columns(3)
        if c_sync.button("🔄 Đồng bộ", width="stretch"):
            st.session_state.sync_counter += 1
        last_picked = next((n for n in reversed(geo.LANDMARK_NAMES) if landmarks[n] is not None), None)
        if c_undo.button("↩️ Hoàn tác", width="stretch", disabled=last_picked is None):
            st.session_state.landmarks[last_picked] = None
            for axis in "xyz":
                st.session_state.pop(f"{axis}_{last_picked}", None)
            st.session_state.write_local_storage = True
            st.rerun()
        if c_reset.button("🗑️ Reset", width="stretch", disabled=n_done == 0):
            st.session_state.landmarks = {name: None for name in geo.LANDMARK_NAMES}
            st.session_state.current_landmark = geo.LANDMARK_NAMES[0]
            st.session_state.sync_counter += 1
            for name in geo.LANDMARK_NAMES:
                for axis in "xyz":
                    st.session_state.pop(f"{axis}_{name}", None)
            st.session_state.clear_local_storage = True
            st.rerun()

        sync_key = f"sync_{st.session_state.sync_counter}"
        raw = st_javascript(
            "window.parent.localStorage.getItem('fa_landmarks_picked')",
            key=sync_key,
        )

        if isinstance(raw, str) and raw not in ("", "null"):
            try:
                picked = json.loads(raw)
                changed = False
                for name, pt in picked.items():
                    if name in st.session_state.landmarks:
                        pt = [float(p) for p in pt]
                        if st.session_state.landmarks[name] != pt:
                            changed = True
                        st.session_state.landmarks[name] = pt
                        for axis, val in zip("xyz", pt):
                            st.session_state[f"{axis}_{name}"] = val

                if changed:
                    curr = st.session_state.current_landmark
                    if st.session_state.landmarks[curr] is not None:
                        next_lm = next((n for n in geo.LANDMARK_NAMES if st.session_state.landmarks[n] is None), None)
                        if next_lm:
                            st.session_state.current_landmark = next_lm
                    st.rerun()
            except Exception:
                pass

        st.divider()
        st.markdown("##### ⚖️ Ngưỡng Lâm sàng")
        st.session_state.clinical_threshold = st.number_input(
            "Ngưỡng (mm)", min_value=0.1, max_value=10.0,
            value=st.session_state.clinical_threshold, step=0.1,
        )

        st.markdown("##### ⚙️ Chế độ Tham chiếu")
        mode_label = st.selectbox(
            "Chế độ căn chỉnh",
            options=["Cân bằng toàn cầu (Global)", "Nửa Trái làm chuẩn (Left Ref)", "Nửa Phải làm chuẩn (Right Ref)", "Mốc giải phẫu (Landmark Only)"],
            index=["global", "left_ref", "right_ref", "landmark"].index(st.session_state.get("alignment_mode", "global")),
            label_visibility="collapsed",
        )
        mode_map = {
            "Cân bằng toàn cầu (Global)": "global",
            "Nửa Trái làm chuẩn (Left Ref)": "left_ref",
            "Nửa Phải làm chuẩn (Right Ref)": "right_ref",
            "Mốc giải phẫu (Landmark Only)": "landmark",
        }
        st.session_state.alignment_mode = mode_map[mode_label]

        if landmarks_complete:
            if st.button("🚀 TÍNH TOÁN BẤT ĐỐI XỰNG", width="stretch", type="primary"):
                progress_bar = st.progress(0.0, text="Khởi tạo...")

                def _on_progress(step, total, label):
                    progress_bar.progress(step / total, text=label)

                try:
                    lm_arrays = {n: np.array(landmarks[n], dtype=float) for n in geo.LANDMARK_NAMES}
                    res = geo.run_pipeline(
                        st.session_state.scan["mesh"],
                        lm_arrays,
                        clinical_threshold=st.session_state.clinical_threshold,
                        proxy_target_vertices=st.session_state.proxy_target,
                        icp_max_correspondence=st.session_state.icp_max_corr,
                        icp_max_iteration=st.session_state.icp_max_iter,
                        alignment_mode=st.session_state.alignment_mode,
                        progress_callback=_on_progress,
                    )
                    progress_bar.progress(1.0, text="Hoàn tất ✓")
                    st.session_state.result = res
                    vmax = _robust_vmax(
                        res.d_values,
                        res.threshold,
                        percentile=float(st.session_state.get("vmax_pct", 95)),
                        vertices=res.vertices,
                        landmarks=landmarks,
                        rotation=res.rotation,
                        origin=res.origin
                    )
                    st.session_state.vertex_colors = colormap.signed_distance_to_rgb(res.d_values, vmax)
                    st.session_state.mag_colors = colormap.magnitude_to_rgb(res.d_values, vmax)
                    st.rerun()
                except ValueError as e:
                    progress_bar.empty()
                    st.error(str(e))
        else:
            st.warning("Vui lòng chọn đủ 6 điểm mốc trước khi tính toán.")

    else:
        st.markdown("### 📊 Dashboard")
        if not result.icp_ok:
            st.warning(
                f"⚠ ICP fitness = {result.icp_fitness:.2f} < 0.70. "
                "Căn chỉnh kém — kiểm tra điểm mốc hoặc vùng quét thiếu. PDF bị khóa."
            )

        # ── FAS hero (signature animated element) ──────────────────────────
        fas_color = "#ef4444" if result.fas > 30 else ("#f59e0b" if result.fas > 15 else "#10b981")
        st.markdown(
            f'<div class="fas-hero-box">'
            f'<div class="metric-label">FACIAL ASYMMETRY SCORE</div>'
            f'<div class="fas-hero" style="color:{fas_color}">'
            f'{result.fas:.1f}<span style="font-size:22px;font-weight:500">%</span></div>'
            f'<div class="metric-sub">ngưỡng ±{result.threshold:.1f}mm &nbsp;·&nbsp; RMSE {result.rmse:.3f}mm</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

        # ── Heatmap colormap range control ─────────────────────────────────
        st.markdown(
            '<div style="font-family:\'Inter\',sans-serif;font-size:9px;'
            'letter-spacing:0.1em;text-transform:uppercase;color:#cbd5e1;'
            'margin-bottom:4px;margin-top:14px;font-weight:600;">🎨 Thang màu Heatmap</div>',
            unsafe_allow_html=True,
        )
        _vmax_auto_disp = _robust_vmax(
            result.d_values,
            result.threshold,
            percentile=float(st.session_state.get("vmax_pct", 95)),
            vertices=result.vertices,
            landmarks=landmarks,
            rotation=result.rotation,
            origin=result.origin
        )
        _vmax_hard_disp = float(np.max(np.abs(result.d_values)))

        # Percentile selector
        pct_choice = st.select_slider(
            "Clipping percentile",
            options=[90, 95, 97, 99, 100],
            value=st.session_state.get("vmax_pct", 95),
            key="vmax_pct_slider",
            help="P95/P90 loại bỏ outlier biên mesh. P100 = raw max (thường quá rộng).",
            label_visibility="collapsed",
        )
        if pct_choice != st.session_state.get("vmax_pct"):
            st.session_state["vmax_pct"] = pct_choice
            if pct_choice == 100:
                st.session_state["vmax_override"] = _vmax_hard_disp
            else:
                st.session_state["vmax_override"] = float(
                    _robust_vmax(
                        result.d_values,
                        result.threshold,
                        percentile=pct_choice,
                        vertices=result.vertices,
                        landmarks=landmarks,
                        rotation=result.rotation,
                        origin=result.origin
                    )
                )
            st.rerun()

        # Manual override slider
        vmax_slider = st.slider(
            "vmax (mm)",
            min_value=0.5,
            max_value=round(_vmax_hard_disp + 1.0, 1),
            value=round(vmax, 1),
            step=0.1,
            key="vmax_manual_slider",
            help=f"Auto P{pct_choice}: {_vmax_auto_disp:.1f}mm · Raw max: {_vmax_hard_disp:.1f}mm",
            label_visibility="collapsed",
        )
        if abs(vmax_slider - vmax) > 0.05:
            st.session_state["vmax_override"] = float(vmax_slider)
            st.rerun()

        st.markdown(
            f'<div style="font-family:\'JetBrains Mono\',monospace;font-size:10px;'
            f'color:#cbd5e1;margin-top:2px;margin-bottom:12px;opacity:0.85;">'
            f'P{pct_choice}: <span style="color:#64748b">{_vmax_auto_disp:.1f}mm</span>'
            f' &nbsp;·&nbsp; Raw max: <span style="color:#cbd5e1">{_vmax_hard_disp:.1f}mm</span>'
            f' &nbsp;·&nbsp; Hiện tại: <span style="color:#00c2ff;font-weight:600">{vmax:.1f}mm</span>'
            f'</div>',
            unsafe_allow_html=True,
        )

        st.divider()

        # ── Reference mode label ─────────────────────────────────────────────
        mode_display_map = {
            "global": "Cân bằng toàn cầu (Global)",
            "left_ref": "Nửa Trái làm chuẩn (Left Ref)",
            "right_ref": "Nửa Phải làm chuẩn (Right Ref)",
            "landmark": "Mốc giải phẫu (Landmark Only)",
        }
        curr_mode = st.session_state.get("alignment_mode", "global")
        st.markdown(
            f'<div style="font-family:\'Space Grotesk\',\'Inter\',sans-serif;font-size:9px;'
            f'letter-spacing:0.08em;text-transform:uppercase;color:#cbd5e1;'
            f'margin-bottom:8px;font-weight:700;">⚖️ Chế độ: <span style="color:#00c2ff">{mode_display_map.get(curr_mode, "Global")}</span></div>',
            unsafe_allow_html=True,
        )

        # ── ICP alignment bar ───────────────────────────────────────────────
        if curr_mode == "landmark":
            st.markdown(
                f'<div class="icp-bar">'
                f'<span class="icp-dot ok"></span>'
                f'<span>CĂN CHỈNH MỐC</span>'
                f'<span style="color:#10b981;font-weight:600">Khớp 100%</span>'
                f'<div style="flex:1;height:3px;background:rgba(255,255,255,0.05);'
                f'border-radius:2px;overflow:hidden">'
                f'<div style="width:100%;height:100%;background:#10b981"></div></div>'
                f'<span>Không dùng ICP</span>'
                f'</div>',
                unsafe_allow_html=True,
            )
        else:
            icp_ok = result.icp_ok
            icp_color = "#10b981" if icp_ok else "#f59e0b"
            icp_pct = f"{min(result.icp_fitness * 100, 100):.0f}%"
            st.markdown(
                f'<div class="icp-bar">'
                f'<span class="icp-dot {"ok" if icp_ok else "warn"}"></span>'
                f'<span>ICP</span>'
                f'<span style="color:{icp_color};font-weight:600">fit&nbsp;{result.icp_fitness:.3f}</span>'
                f'<div style="flex:1;height:3px;background:rgba(255,255,255,0.05);'
                f'border-radius:2px;overflow:hidden">'
                f'<div style="width:{icp_pct};height:100%;background:{icp_color}"></div></div>'
                f'<span>RMSE&nbsp;{result.icp_rmse:.3f}mm</span>'
                f'</div>',
                unsafe_allow_html=True,
            )

        # ── 2×2 stat mini cards ─────────────────────────────────────────────
        def _mini(label, val, accent="#e2e8f0"):
            return (f'<div class="stat-mini"><div class="stat-mini-label">{label}</div>'
                    f'<div class="stat-mini-value" style="color:{accent}">{val}</div>'
                    f'<div class="stat-mini-unit">mm</div></div>')

        st.markdown(
            '<div style="display:grid;grid-template-columns:1fr 1fr;gap:4px;margin-bottom:7px;">'
            + _mini("Mean |d|",   f"{result.mean_abs_d:.2f}")
            + _mini("Median |d|", f"{result.median_abs_d:.2f}")
            + _mini("Std |d|",    f"{result.std_abs_d:.2f}")
            + _mini("P95 |d|",    f"{result.p95_abs_d:.2f}", "#f59e0b")
            + '</div>',
            unsafe_allow_html=True,
        )

        # ── Histogram ───────────────────────────────────────────────────────
        face_mask = result.extra.get("face_mask") if (hasattr(result, "extra") and result.extra) else None
        if face_mask is not None:
            d = result.d_values[face_mask]
        else:
            d = result.d_values[result.d_values != 0.0]
        counts, bin_edges = np.histogram(d, bins=50, range=(-vmax, vmax))
        bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
        bar_colors = colormap.signed_distance_to_rgb(bin_centers, vmax)
        bar_colors_hex = [f"rgb({r},{g},{b})" for r, g, b in bar_colors]
        fig = go.Figure(go.Bar(
            x=bin_centers, y=counts,
            marker_color=bar_colors_hex,
            width=(bin_edges[1] - bin_edges[0]),
        ))
        fig.add_vline(x=result.threshold,  line_dash="dash", line_color="rgba(245,158,11,0.7)", line_width=1)
        fig.add_vline(x=-result.threshold, line_dash="dash", line_color="rgba(245,158,11,0.7)", line_width=1)
        fig.add_vline(x=result.mean_abs_d, line_dash="dot",  line_color="rgba(16,185,129,0.6)", line_width=1)
        fig.add_vline(x=-result.mean_abs_d,line_dash="dot",  line_color="rgba(16,185,129,0.6)", line_width=1)
        fig.update_layout(
            height=130, margin=dict(l=4, r=4, t=4, b=4),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#cbd5e1", family="Inter", size=9),
            xaxis=dict(title=dict(text="d (mm)", font=dict(size=9)),
                       showgrid=True, gridcolor="rgba(255,255,255,0.04)"),
            yaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.04)"),
            bargap=0,
        )
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

        # ── Regional bar gauges ─────────────────────────────────────────────
        if result.regional_stats:
            st.markdown(
                '<div style="font-family:\'Inter\',sans-serif;font-size:9px;'
                'letter-spacing:0.1em;text-transform:uppercase;color:#334155;'
                'margin:2px 0 5px;">Facial Thirds</div>',
                unsafe_allow_html=True,
            )
            _region_cfg = [("upper","Trán"), ("middle","Giữa"), ("lower","Hàm")]
            reg_html = ""
            for rkey, rlabel in _region_cfg:
                rs  = result.regional_stats.get(rkey, {})
                fas_r  = rs.get("fas", 0.0)
                mean_r = rs.get("mean", 0.0)
                bc = "#ef4444" if fas_r > 30 else ("#f59e0b" if fas_r > 15 else "#10b981")
                reg_html += (
                    f'<div class="region-bar-wrap">'
                    f'<div class="region-bar-label">'
                    f'<span style="color:#64748b">{rlabel}</span>'
                    f'<span style="color:{bc};font-family:\'JetBrains Mono\',monospace;font-size:10px">'
                    f'{fas_r:.1f}%&nbsp;&nbsp;{mean_r:.2f}mm</span>'
                    f'</div><div class="region-bar-track">'
                    f'<div class="region-bar-fill" style="width:{min(fas_r,100):.1f}%;background:{bc}"></div>'
                    f'</div></div>'
                )
            st.markdown(reg_html, unsafe_allow_html=True)

        st.divider()
        st.markdown("##### ⚙️ Thiết lập & Báo cáo")
        new_threshold = st.number_input(
            "Ngưỡng (mm)", min_value=0.1, max_value=10.0,
            value=float(result.threshold), step=0.1, key="threshold_post",
        )
        if st.button("🔁 Tính toán lại FAS", width="stretch"):
            face_areas = result.extra.get("face_areas")
            if face_areas is None:
                import trimesh as _tm
                face_areas = _tm.Trimesh(vertices=result.vertices, faces=result.faces, process=False).area_faces
                result.extra["face_areas"] = face_areas
            result.fas = geo.compute_fas(result.faces, face_areas, result.d_values, new_threshold)
            result.threshold = new_threshold
            st.rerun()

        patient_id = st.text_input("Mã hồ sơ bệnh nhân (tùy chọn)", value="")

        if result.icp_ok:
            if st.button("📄 Xuất Báo cáo PDF", width="stretch", type="primary"):
                with st.spinner("Đang tạo báo cáo PDF (render 3 góc + histogram)..."):
                    lm_t = {
                        n: geo.transform_points(np.array(landmarks[n]), result.rotation, result.origin)[0]
                        for n in geo.LANDMARK_NAMES
                    }
                    pdf_bytes = report.build_pdf_report(
                        result=result,
                        landmarks=lm_t,
                        vertex_colors=st.session_state.vertex_colors,
                        patient_info={"patient_id": patient_id},
                    )
                st.download_button(
                    "⬇️ Tải PDF Báo cáo",
                    data=pdf_bytes,
                    file_name="facial_asymmetry_report.pdf",
                    mime="application/pdf",
                    width="stretch",
                )
        else:
            st.button("📄 Xuất Báo cáo PDF (bị khóa)", width="stretch", disabled=True)

        if st.button("🔄 Chọn lại điểm mốc / Ca mới", width="stretch"):
            reset_case()
            st.rerun()

    st.divider()
    st.markdown("##### ⚙️ Hệ thống & Tệp dữ liệu")
    
    # Calibration
    with st.expander("📏 Hiệu chỉnh Kích thước (Calibration)"):
        max_dim = st.session_state.scan['mesh'].bounding_box.extents.max()
        st.info(f"Kích thước lớn nhất: **{max_dim:.2f} mm**")
        st.markdown(
            "Đo khoảng cách thực tế bằng công cụ **Đo điểm**, sau đó nhập hệ số nhân "
            "để phóng to/thu nhỏ mô hình về đúng tỷ lệ 1:1."
        )
        scale = st.number_input("Hệ số nhân (Scale)", value=1.0, min_value=0.001, max_value=1000.0, step=0.1)
        if st.button("Áp dụng Hệ số", width="stretch"):
            st.session_state.scan['mesh'].apply_scale(scale)
            obj_str = st.session_state.scan['mesh'].export(file_type="obj")
            if isinstance(obj_str, bytes):
                obj_str = obj_str.decode("utf-8")
            st.session_state.scan['obj_b64'] = base64.b64encode(obj_str.encode("utf-8")).decode()
            
            for k in st.session_state.landmarks:
                if st.session_state.landmarks[k] is not None:
                    st.session_state.landmarks[k] = [c * scale for c in st.session_state.landmarks[k]]
            
            # Cập nhật kết quả tính toán nếu đã chạy
            if st.session_state.result is not None:
                st.session_state.result = None
                st.session_state.vertex_colors = None
                
            st.session_state.clear_local_storage = True
            st.rerun()

    # Advanced Settings
    with st.expander("⚙️ Tham số nâng cao (Proxy / ICP)"):
        st.session_state.proxy_target = st.number_input(
            "Số đỉnh Proxy Mesh", min_value=5000, max_value=50000,
            value=st.session_state.proxy_target, step=1000,
        )
        st.session_state.icp_max_corr = st.number_input(
            "ICP max_correspondence_distance (mm)", min_value=0.5, max_value=5.0,
            value=st.session_state.icp_max_corr, step=0.1,
        )
        st.session_state.icp_max_iter = st.number_input(
            "ICP max_iteration", min_value=20, max_value=300,
            value=st.session_state.icp_max_iter, step=10,
        )
        
    if st.button("🗑️ Đóng ca hiện tại (Tải file mới)", width="stretch", type="primary"):
        st.session_state.clear()
        st_javascript("window.parent.location.reload();")
        st.stop()

