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
from streamlit_javascript import st_javascript

import importlib
from modules import colormap, geometry as geo, io_utils, report, viewer
importlib.reload(viewer)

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
    <link href="https://fonts.googleapis.com/css2?family=Rajdhani:wght@500;600;700&family=Outfit:wght@300;400;600&display=swap" rel="stylesheet">
    <style>
    /* Ẩn header trắng mặc định của Streamlit và giảm padding trên/dưới */
    header[data-testid="stHeader"] { display: none !important; }
    .block-container { padding-top: 1rem !important; padding-bottom: 1rem !important; max-width: 95% !important; }
    
    .stApp { background-color: #0d111a; color: #e2e8f0; font-family: 'Outfit', sans-serif; }
    section[data-testid="stSidebar"] { 
        background-color: #080b11; 
        border-right: 1px solid rgba(0, 242, 254, 0.15);
    }
    h1, h2, h3, h4, h5, h6 { 
        color: #ffffff !important; 
        font-family: 'Rajdhani', sans-serif !important; 
        font-weight: 700 !important;
    }
    .metric-box {
        background: rgba(13, 25, 41, 0.7); 
        backdrop-filter: blur(10px); 
        border-radius: 12px; 
        padding: 14px 18px;
        border: 1px solid rgba(0, 242, 254, 0.18); 
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.4), inset 0 0 12px rgba(0, 242, 254, 0.05); 
        margin-bottom: 10px;
    }
    .metric-label { 
        font-family: 'Rajdhani', sans-serif; 
        font-size: 12px; 
        letter-spacing: 1.5px; 
        text-transform: uppercase; 
        color: #8ef2ff; 
        font-weight: 600; 
    }
    .metric-value { 
        font-family: 'Rajdhani', sans-serif; 
        font-size: 32px; 
        font-weight: 700; 
        color: #00f2fe; 
        text-shadow: 0 0 10px rgba(0, 242, 254, 0.4); 
    }
    .metric-sub { 
        font-size: 11px; 
        color: #94a3b8; 
    }
    .wizard-step { 
        padding: 8px 12px; 
        border-radius: 8px; 
        margin-bottom: 6px; 
        font-size: 13px; 
        font-weight: 500;
        border: 1px solid transparent;
        transition: all 0.3s ease;
    }
    .wizard-step.active { 
        background: linear-gradient(135deg, rgba(0, 198, 255, 0.2), rgba(0, 114, 255, 0.2)); 
        color: #00f2fe; 
        border-color: rgba(0, 242, 254, 0.5); 
        box-shadow: 0 0 12px rgba(0, 242, 254, 0.25); 
        font-weight: 700; 
    }
    .wizard-step.done { 
        background: rgba(0, 255, 136, 0.08); 
        color: #00ff88; 
        border-color: rgba(0, 255, 136, 0.3); 
    }
    .wizard-step.pending { 
        background: rgba(255, 255, 255, 0.02); 
        color: #64748b; 
        border-color: rgba(255, 255, 255, 0.05); 
    }
    div.stButton > button {
        background: linear-gradient(135deg, #0052d4 0%, #4364f7 50%, #6fb1fc 100%) !important;
        color: white !important; 
        border: none !important; 
        border-radius: 8px !important;
        font-weight: 700 !important; 
        font-family: 'Rajdhani', sans-serif !important;
        letter-spacing: 1px !important; 
        text-transform: uppercase !important;
        box-shadow: 0 4px 15px rgba(67, 100, 247, 0.4) !important;
        transition: all 0.3s ease !important;
        width: 100%;
    }
    div.stButton > button:hover {
        box-shadow: 0 6px 20px rgba(67, 100, 247, 0.6) !important;
        transform: translateY(-1px) !important;
        border-color: #00f2fe !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div style="text-align: center; margin-bottom: 25px; padding: 15px 10px; background: rgba(13, 25, 41, 0.6); border-radius: 12px; border: 1px solid rgba(0, 242, 254, 0.2); box-shadow: 0 4px 20px rgba(0,0,0,0.3);">
        <h2 style="margin: 0; color: #00f2fe; text-shadow: 0 0 10px rgba(0, 242, 254, 0.4); font-family: 'Rajdhani', sans-serif; font-weight: 700; letter-spacing: 0.5px;">⚕️ HỆ THỐNG ĐÁNH GIÁ BẤT ĐỐI XỨNG KHUÔN MẶT 3D</h2>
        <span style="font-size: 11px; color: #94a3b8; font-family: 'Outfit', sans-serif; letter-spacing: 1px; text-transform: uppercase;"> Hidu created 1st version · PROXY MESH + MIRROR/ICP + SIGNED DISTANCE + IDW</span>
    </div>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------------------------------- #
# Session state init
# --------------------------------------------------------------------------- #
def _init_state():
    defaults = {
        "scan": None,
        "landmarks": {name: None for name in geo.LANDMARK_NAMES},
        "current_landmark": geo.LANDMARK_NAMES[0],
        "clinical_threshold": 1.5,
        "result": None,
        "vertex_colors": None,
        "mag_colors": None,
        "sync_counter": 0,
        "proxy_target": 25000,
        "icp_max_corr": 1.5,
        "icp_max_iter": 100,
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
    st.write("---")
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.markdown(
            '<div style="text-align: center; padding: 20px; background: rgba(13, 25, 41, 0.6); border-radius: 12px; border: 1px dashed rgba(0, 242, 254, 0.4); margin-bottom: 20px;">'
            '<h3 style="color: #00f2fe; margin-top: 0;">TẢI LÊN MÔ HÌNH 3D</h3>'
            '<p style="color: #94a3b8; font-size: 14px;">Chấp nhận file .zip xuất từ Scaniverse (chứa .obj, .mtl, texture).</p>'
            '</div>', 
            unsafe_allow_html=True
        )
        uploaded = st.file_uploader("", type="zip", label_visibility="collapsed")
        if uploaded is not None:
            process_upload(uploaded)
            if st.session_state.scan is not None:
                st.rerun()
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
        vmax = max(float(np.max(np.abs(result.d_values))), result.threshold * 1.5, 0.5)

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

        for name in geo.LANDMARK_NAMES:
            if name == current_landmark:
                cls, mark = "active", "👉"
            elif landmarks[name] is not None:
                cls, mark = "done", "✓"
            else:
                cls, mark = "pending", "•"
            st.markdown(f'<div class="wizard-step {cls}">{mark} {name}</div>', unsafe_allow_html=True)

        hint = geo.LANDMARK_HINTS.get(current_landmark, "")
        st.caption(hint)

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
                        progress_callback=_on_progress,
                    )
                    progress_bar.progress(1.0, text="Hoàn tất ✓")
                    st.session_state.result = res
                    vmax = max(float(np.max(np.abs(res.d_values))), res.threshold * 1.5, 0.5)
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
                f"⚠ ICP fitness = {result.icp_fitness:.2f} < 0.70.\n\n"
                "Căn chỉnh không chính xác, kiểm tra lại điểm mốc hoặc vùng quét bị thiếu. "
                "Xuất PDF đã bị khóa."
            )

        c1, c2 = st.columns(2)
        with c1:
            st.markdown(
                f'<div class="metric-box"><div class="metric-label">FAS</div>'
                f'<div class="metric-value">{result.fas:.2f}%</div>'
                f'<div class="metric-sub">Vượt ±{result.threshold:.1f}mm</div></div>',
                unsafe_allow_html=True,
            )
        with c2:
            st.markdown(
                f'<div class="metric-box"><div class="metric-label">RMSE</div>'
                f'<div class="metric-value">{result.rmse:.3f}</div>'
                f'<div class="metric-sub">mm (tổng thể)</div></div>',
                unsafe_allow_html=True,
            )

        st.markdown(
            f'<div class="metric-box"><div class="metric-label">ICP Alignment</div>'
            f'<div class="metric-value" style="font-size:18px; color:{"#4caf50" if result.icp_ok else "#ff9800"};">'
            f'fitness = {result.icp_fitness:.3f}</div>'
            f'<div class="metric-sub">inlier RMSE = {result.icp_rmse:.3f} mm &nbsp;|&nbsp; Two-Stage ICP (P2P→P2Plane)</div></div>',
            unsafe_allow_html=True,
        )

        # ── Statistical summary (paper Table 3 equivalent) ──────────────────
        st.markdown("##### 📐 Phân phối |d| (Hausdorff Proxy)")
        s1, s2, s3, s4 = st.columns(4)
        _stat_style = "font-family:'Rajdhani',sans-serif; text-align:center; padding:8px 4px; background:rgba(13,25,41,0.6); border-radius:8px; border:1px solid rgba(0,242,254,0.15);"
        s1.markdown(
            f'<div style="{_stat_style}"><div style="font-size:10px;color:#8ef2ff;letter-spacing:1px;">MEAN |d|</div>'
            f'<div style="font-size:20px;font-weight:700;color:#00f2fe;">{result.mean_abs_d:.2f}</div>'
            f'<div style="font-size:10px;color:#94a3b8;">mm</div></div>', unsafe_allow_html=True)
        s2.markdown(
            f'<div style="{_stat_style}"><div style="font-size:10px;color:#8ef2ff;letter-spacing:1px;">MEDIAN |d|</div>'
            f'<div style="font-size:20px;font-weight:700;color:#00f2fe;">{result.median_abs_d:.2f}</div>'
            f'<div style="font-size:10px;color:#94a3b8;">mm</div></div>', unsafe_allow_html=True)
        s3.markdown(
            f'<div style="{_stat_style}"><div style="font-size:10px;color:#8ef2ff;letter-spacing:1px;">STD |d|</div>'
            f'<div style="font-size:20px;font-weight:700;color:#00f2fe;">{result.std_abs_d:.2f}</div>'
            f'<div style="font-size:10px;color:#94a3b8;">mm</div></div>', unsafe_allow_html=True)
        s4.markdown(
            f'<div style="{_stat_style}"><div style="font-size:10px;color:#8ef2ff;letter-spacing:1px;">P95 |d|</div>'
            f'<div style="font-size:20px;font-weight:700;color:#ff9800;">{result.p95_abs_d:.2f}</div>'
            f'<div style="font-size:10px;color:#94a3b8;">mm</div></div>', unsafe_allow_html=True)

        # Histogram (Plotly, gradient blue→red)
        st.markdown("##### Phân phối Signed Distance")
        d = result.d_values
        counts, bin_edges = np.histogram(d, bins=50, range=(-vmax, vmax))
        bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
        bar_colors = colormap.signed_distance_to_rgb(bin_centers, vmax)
        bar_colors_hex = [f"rgb({r},{g},{b})" for r, g, b in bar_colors]

        fig = go.Figure(
            go.Bar(x=bin_centers, y=counts, marker_color=bar_colors_hex, width=(bin_edges[1] - bin_edges[0]))
        )
        fig.add_vline(x=result.threshold, line_dash="dash", line_color="#ffeb3b")
        fig.add_vline(x=-result.threshold, line_dash="dash", line_color="#ffeb3b")
        fig.add_vline(x=result.mean_abs_d, line_dash="dot", line_color="#00ff88",
                      annotation_text="mean", annotation_position="top right")
        fig.add_vline(x=-result.mean_abs_d, line_dash="dot", line_color="#00ff88")
        fig.update_layout(
            height=155,
            margin=dict(l=5, r=5, t=5, b=5),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font_color="#e2e8f0",
            font_family="Outfit",
            xaxis_title="d (mm)",
            yaxis_title="Đỉnh",
            xaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.05)"),
            yaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.05)"),
        )
        st.plotly_chart(fig, use_container_width=True)

        # ── Regional breakdown (facial thirds) ──────────────────────────────
        if result.regional_stats:
            st.markdown("##### 🗂️ Phân tích theo vùng mặt (Facial Thirds)")
            _region_labels = {
                "upper":  "🔝 Trán (Upper)",
                "middle": "👃 Giữa (Middle)",
                "lower":  "🦷 Hàm (Lower)",
            }
            _reg_cols = st.columns(3)
            for i, (region_key, label) in enumerate(_region_labels.items()):
                rs = result.regional_stats.get(region_key, {})
                fas_r = rs.get("fas", 0.0)
                mean_r = rs.get("mean", 0.0)
                med_r = rs.get("median", 0.0)
                # Color FAS red if > 30%, orange if > 15%, green otherwise
                fas_color = "#ff4444" if fas_r > 30 else ("#ff9800" if fas_r > 15 else "#4caf50")
                _reg_cols[i].markdown(
                    f'<div style="{_stat_style}; padding:10px 6px;">'
                    f'<div style="font-size:11px;color:#8ef2ff;font-weight:700;">{label}</div>'
                    f'<div style="font-size:18px;font-weight:700;color:{fas_color};">{fas_r:.1f}%</div>'
                    f'<div style="font-size:10px;color:#94a3b8;">FAS</div>'
                    f'<div style="font-size:11px;color:#e2e8f0;margin-top:4px;">Mean: {mean_r:.2f}mm</div>'
                    f'<div style="font-size:11px;color:#e2e8f0;">Med: {med_r:.2f}mm</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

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
        reset_case()
        st.rerun()

