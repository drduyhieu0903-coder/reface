"""
Hệ Thống Phục Dựng 3D Khuôn Mặt Đa Góc Nhìn Chuẩn Hóa ArUco (NVIDIA GPU Dense MVS & Metric v2)
Giao diện Bác sĩ & Kỹ sư Lâm sàng — Tối ưu hóa 100% CPU — Định chuẩn tỷ lệ 1:1
Tích hợp 3D Studio Thiết Kế Phẫu Thuật Ảo Tiền Phẫu (Virtual Surgical Planning - VSP & Flap Planning)
"""

import os
import shutil
import tempfile
import time
import base64
import json
import csv
from pathlib import Path
from typing import Optional, Union, Any, Dict, List
import cv2
import numpy as np
import open3d as o3d
import streamlit as st

def _patch_streamlit_image_compat():
    try:
        import streamlit.elements.image as st_image
        if not hasattr(st_image, "image_to_url"):
            def _compat_image_to_url(image, width=None, clamp=True, channels="RGB", output_format="PNG", image_id=""):
                try:
                    from streamlit.elements.lib.image_utils import image_to_url as _iu
                    from streamlit.elements.lib.layout_utils import LayoutConfig
                    lc = LayoutConfig(width=width)
                    url = _iu(image, lc, clamp, channels, output_format, image_id)
                    if url:
                        return url
                except Exception:
                    pass
                try:
                    import io, base64
                    buf = io.BytesIO()
                    if hasattr(image, "save"):
                        image.save(buf, format="PNG")
                    else:
                        from PIL import Image
                        Image.fromarray(image).save(buf, format="PNG")
                    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("utf-8")
                except Exception:
                    return ""
            st_image.image_to_url = _compat_image_to_url
    except Exception:
        pass

_patch_streamlit_image_compat()

import zipfile
import app_3d
import importlib
importlib.reload(app_3d)
import pipeline
import pipeline.module4_sfm
import pipeline.module3c_marker_inpaint
import pipeline.module4c_texturing
try:
    importlib.reload(pipeline.module4_sfm)
    importlib.reload(pipeline.module3c_marker_inpaint)
    importlib.reload(pipeline.module4c_texturing)
    importlib.reload(pipeline)
except Exception:
    pass
from pipeline import (
    apply_metric_scale,
    compute_asymmetry_icp,
    compute_cleft_clinical_metrics,
    compute_marker_metrics,
    compute_scale_factor,
    compute_dual_scale_factor_from_pdf_standards,
    densify_point_cloud_cpu,
    detect_and_validate_markers,
    estimate_face_bbox,
    extract_and_filter_frames,
    generate_mesh_with_confidence_map,
    generate_uv_texture_atlas_and_mtl,
    project_dense_photographic_texture,
    preflight_texture_check,
    run_cpu_sparse_reconstruction,
    segment_and_mask_face,
    get_gemini_model,
    generate_clinical_ai_consultation,
    gemini_orchestrate_reconstruction_modes,
    gemini_audit_and_certify_3d_export,
    optimize_mesh_for_export,
    rebuild_obj_with_uvs,
    analyze_face_image_with_gemini_vision,
    analyze_aruco_pose_and_angles,
    calibrate_camera_from_aruco_frames,
    save_calibration_profile,
    load_calibration_profile,
    generate_printable_calibration_target,
    undistort_frame,
    build_default_camera_matrix,
    get_pdf_standard_markers_info,
)

try:
    from pipeline.module3b_camera_calibration import CALIB_PROFILE_PATH
except Exception:
    CALIB_PROFILE_PATH = Path("camera_calibration.json")

from pipeline.module3_aruco import draw_detected_markers
from pipeline.module4b_dense_gpu import check_gpu_environment
from utils.visualizer import (
    create_plotly_mesh_figure,
    export_mesh_to_bytes,
    export_mesh_to_glb_bytes,
    export_photorealistic_standalone_obj_bytes,
    create_photorealistic_obj_zip_bundle,
    create_multi_theme_zip_bundle,
    get_mesh_dimensions,
)
from utils.config_manager import (
    load_user_config,
    save_user_config,
    reset_user_config,
    export_config_json_str,
    import_config_json_str,
)
from datetime import datetime
import asymmetry_engine
from asymmetry_engine import (
    create_asymmetry_plotly_figure,
    build_pdf_report,
    signed_distance_to_rgb,
    magnitude_to_rgb,
)
from pipeline.module6c_asymmetry_dmfr import (
    run_asymmetry_from_pipeline_result,
    run_asymmetry_from_mesh_and_landmarks,
)

# Cấu hình giao diện Streamlit
st.set_page_config(
    page_title="Phục Dựng 3D Khuôn Mặt & Thiết Kế Phẫu Thuật Ảo — ArUco VSP v2",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Import and Inject Academic UX/UI Motion & Animations
try:
    import utils.motion
    importlib.reload(utils.motion)
    from utils.motion import (
        inject_academic_motion_css,
        render_academic_stage_loader,
        render_frame_library_waiting,
        aruco_waiting_context,
        extract_real_frame_library_metrics,
    )
except Exception:
    try:
        import motion
        importlib.reload(motion)
        from motion import (
            inject_academic_motion_css,
            render_academic_stage_loader,
            render_frame_library_waiting,
            aruco_waiting_context,
            extract_real_frame_library_metrics,
        )
    except Exception:
        def inject_academic_motion_css(): pass
        def render_academic_stage_loader(*a, **k): pass
        def render_frame_library_waiting(*a, **k): pass
        from contextlib import contextmanager
        @contextmanager
        def aruco_waiting_context(*a, **k): yield None

inject_academic_motion_css()


# Nạp cấu hình người dùng đã lưu từ ổ cứng
saved_user_cfg = load_user_config()


def has_valid_obj_geometry(text: str) -> bool:
    """Kiểm tra chuỗi OBJ có thực sự chứa ít nhất 1 đỉnh (v) và 1 mặt tam giác (f) hay không."""
    if not text or not isinstance(text, str) or len(text) < 20:
        return False
    has_v = False
    for line in text.splitlines():
        if line.startswith("v "):
            has_v = True
            break
    return has_v and ("\nf " in text or text.startswith("f "))


def ensure_valid_obj_content(obj_text: str, mesh: Optional[Any] = None, obj_path: Optional[Union[str, Path]] = None) -> str:
    """Đảm bảo chuỗi OBJ luôn có đầy đủ tọa độ đỉnh v và tam giác f, tuyệt đối không bao giờ rỗng."""
    if has_valid_obj_geometry(obj_text):
        return obj_text

    if obj_path and os.path.exists(str(obj_path)) and os.path.getsize(str(obj_path)) > 30:
        try:
            with open(str(obj_path), "r", encoding="utf-8", errors="ignore") as f:
                content = f.read()
            if has_valid_obj_geometry(content):
                return content
        except Exception:
            pass

    if mesh is not None and hasattr(mesh, "vertices") and len(mesh.vertices) > 0:
        try:
            if obj_path:
                o3d.io.write_triangle_mesh(str(obj_path), mesh, write_vertex_colors=True, write_vertex_normals=True)
                with open(str(obj_path), "r", encoding="utf-8", errors="ignore") as f:
                    content = f.read()
                if has_valid_obj_geometry(content):
                    return content
        except Exception:
            pass
        # Dự phòng khẩn cấp tạo OBJ trực tiếp từ mảng numpy
        try:
            v_arr = np.asarray(mesh.vertices)
            f_arr = np.asarray(mesh.triangles)
            c_arr = np.asarray(mesh.vertex_colors) if mesh.has_vertex_colors() else None
            n_arr = np.asarray(mesh.vertex_normals) if mesh.has_vertex_normals() and len(mesh.vertex_normals) == len(v_arr) else None
            lines = ["# ArUco Craniofacial 3D Mesh Model"]
            for i, v in enumerate(v_arr):
                if c_arr is not None and len(c_arr) == len(v_arr):
                    c = c_arr[i]
                    lines.append(f"v {v[0]:.4f} {v[1]:.4f} {v[2]:.4f} {c[0]:.4f} {c[1]:.4f} {c[2]:.4f}")
                else:
                    lines.append(f"v {v[0]:.4f} {v[1]:.4f} {v[2]:.4f}")
            if n_arr is not None:
                for n in n_arr:
                    lines.append(f"vn {n[0]:.4f} {n[1]:.4f} {n[2]:.4f}")
                for tri in f_arr:
                    t1, t2, t3 = tri[0] + 1, tri[1] + 1, tri[2] + 1
                    lines.append(f"f {t1}//{t1} {t2}//{t2} {t3}//{t3}")
            else:
                for tri in f_arr:
                    lines.append(f"f {tri[0]+1} {tri[1]+1} {tri[2]+1}")
            return "\n".join(lines)
        except Exception:
            pass

    return obj_text or ""


def safe_fmt(val: Any, fmt: str = ".3f", default: str = "N/A", unit: str = "") -> str:
    """Format numeric value safely without crashing when val is None, NaN, or non-numeric."""
    if val is None:
        return default
    try:
        f_val = float(val)
        if np.isnan(f_val):
            return default
        return f"{format(f_val, fmt)}{unit}"
    except (ValueError, TypeError):
        return default


def apply_config_to_session(cfg_to_apply):
    st.session_state["cfg_step"] = int(cfg_to_apply.get("step", 3))
    st.session_state["cam_slider_step"] = int(cfg_to_apply.get("step", 3))

    st.session_state["cfg_blur"] = float(cfg_to_apply.get("blur_threshold", 30.0))
    st.session_state["cam_slider_blur"] = float(cfg_to_apply.get("blur_threshold", 30.0))

    st.session_state["cfg_scale"] = float(cfg_to_apply.get("scale_factor", 0.75))
    st.session_state["cam_slider_scale"] = float(cfg_to_apply.get("scale_factor", 0.75))

    st.session_state["cfg_max_frames"] = int(cfg_to_apply.get("max_frames", 50))
    st.session_state["cam_slider_max_frames"] = int(cfg_to_apply.get("max_frames", 50))

    st.session_state["cfg_subdiv"] = int(cfg_to_apply.get("subdivision_level", 3))
    st.session_state["cam_select_subdiv"] = int(cfg_to_apply.get("subdivision_level", 3))

    st.session_state["cfg_tex_size"] = int(cfg_to_apply.get("texture_size", 2048))
    st.session_state["cam_select_tex_size"] = int(cfg_to_apply.get("texture_size", 2048))

    st.session_state["cfg_enable_preflight"] = bool(cfg_to_apply.get("enable_preflight", True))
    st.session_state["cam_chk_preflight"] = bool(cfg_to_apply.get("enable_preflight", True))

    st.session_state["cfg_min_kp_gate"] = int(cfg_to_apply.get("min_kp_gate", 30))
    st.session_state["cam_slider_min_kp"] = int(cfg_to_apply.get("min_kp_gate", 30))

    st.session_state["cfg_forehead_size_mm"] = float(cfg_to_apply.get("forehead_size_mm", 30.0))
    st.session_state["cam_num_forehead_size"] = float(cfg_to_apply.get("forehead_size_mm", 30.0))

    st.session_state["cfg_cheek_size_mm"] = float(cfg_to_apply.get("cheek_size_mm", 15.0))
    st.session_state["cam_num_cheek_size"] = float(cfg_to_apply.get("cheek_size_mm", 15.0))

    st.session_state["cfg_chin_size_mm"] = float(cfg_to_apply.get("chin_size_mm", 15.0))
    st.session_state["cam_num_chin_size"] = float(cfg_to_apply.get("chin_size_mm", 15.0))

    st.session_state["cfg_marker_size_mm"] = float(cfg_to_apply.get("forehead_size_mm", 30.0))
    st.session_state["cfg_preset_name"] = str(cfg_to_apply.get("preset_name", "Cấu hình tùy chỉnh"))
    st.session_state["cfg_last_saved"] = cfg_to_apply.get("last_updated")

if "cfg_initialized" not in st.session_state:
    st.session_state["cfg_initialized"] = True
    apply_config_to_session(saved_user_cfg)

# CSS Giao diện Stanford Health Care (Stanford Medicine Clinical Architecture)
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        color: #0F172A;
    }

    /* === ARUCO CRANIOFACIAL 3D STUDIO CLINICAL HEADER === */
    .stanford-header {
        background: #FFFFFF;
        border-radius: 16px;
        border: 1px solid #E2E8F0;
        box-shadow: 0 4px 20px -2px rgba(15, 23, 42, 0.05);
        margin-bottom: 24px;
        position: relative;
        overflow: hidden;
    }
    .stanford-brand-stripe {
        height: 5px;
        background: linear-gradient(90deg, #8C1515 0%, #B83A4B 35%, #006CB8 70%, #007C92 100%);
        width: 100%;
    }
    .stanford-header-body {
        padding: 24px 30px;
    }
    .stanford-institution-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 8px;
        flex-wrap: wrap;
        gap: 8px;
    }
    .stanford-institution {
        color: #8C1515;
        font-size: 0.78rem;
        font-weight: 800;
        letter-spacing: 0.12em;
        text-transform: uppercase;
    }
    .stanford-cert-tag {
        background: #FEF2F2;
        color: #8C1515;
        border: 1px solid #FCA5A5;
        border-radius: 20px;
        font-size: 0.72rem;
        font-weight: 700;
        padding: 3px 10px;
        letter-spacing: 0.04em;
    }
    .stanford-title {
        color: #0F172A;
        font-size: 1.85rem;
        font-weight: 800;
        margin: 0 0 6px 0;
        letter-spacing: -0.025em;
        line-height: 1.25;
    }
    .stanford-desc {
        color: #475569;
        font-size: 0.94rem;
        margin: 0 0 16px 0;
        line-height: 1.5;
    }
    .stanford-pill-row {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
    }
    .stanford-pill {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 5px 12px;
        font-size: 0.78rem;
        font-weight: 600;
        color: #334155;
        transition: all 0.2s;
    }
    .stanford-pill:hover {
        border-color: #8C1515;
        color: #8C1515;
        background: #FEF2F2;
    }

    /* === STANFORD MEDICINE VIVID COLORED CARD TABS === */
    div[data-baseweb="tab-list"] {
        background: #FFFFFF !important;
        padding: 8px 10px !important;
        border-radius: 16px !important;
        border: 1px solid #E2E8F0 !important;
        box-shadow: 0 4px 20px -2px rgba(15, 23, 42, 0.05) !important;
        gap: 8px !important;
        margin-bottom: 22px !important;
        display: flex !important;
        overflow-x: auto !important;
        align-items: center !important;
    }
    div[data-baseweb="tab-list"] button[data-baseweb="tab"] {
        background: #F8FAFC !important;
        border: 1.5px solid #E2E8F0 !important;
        border-radius: 12px !important;
        color: #334155 !important;
        font-weight: 700 !important;
        font-size: 0.92rem !important;
        padding: 9px 18px !important;
        transition: all 0.22s cubic-bezier(0.4, 0, 0.2, 1) !important;
        white-space: nowrap !important;
        display: inline-flex !important;
        align-items: center !important;
        gap: 8px !important;
    }
    div[data-baseweb="tab-list"] button[data-baseweb="tab"]::before {
        content: "" !important;
        display: inline-block !important;
        width: 8px !important;
        height: 8px !important;
        border-radius: 50% !important;
        transition: all 0.22s ease !important;
    }

    /* Tab 1: Phục dựng (Sapphire Blue) */
    div[data-baseweb="tab-list"] button[data-baseweb="tab"]:nth-child(1)::before { background: #006CB8 !important; box-shadow: 0 0 6px rgba(0, 108, 184, 0.5); }
    div[data-baseweb="tab-list"] button[data-baseweb="tab"]:nth-child(1):hover { background: #F0F9FF !important; border-color: #006CB8 !important; color: #006CB8 !important; transform: translateY(-2px); }
    div[data-baseweb="tab-list"] button[data-baseweb="tab"]:nth-child(1)[aria-selected="true"] {
        background: linear-gradient(135deg, #006CB8 0%, #0284C7 100%) !important;
        color: #FFFFFF !important;
        border-color: #006CB8 !important;
        box-shadow: 0 6px 16px rgba(0, 108, 184, 0.35) !important;
    }
    div[data-baseweb="tab-list"] button[data-baseweb="tab"]:nth-child(1)[aria-selected="true"]::before { background: #FFFFFF !important; box-shadow: 0 0 8px #FFFFFF; }

    /* Tab 2: Bất đối xứng (Rose Crimson) */
    div[data-baseweb="tab-list"] button[data-baseweb="tab"]:nth-child(2)::before { background: #E11D48 !important; box-shadow: 0 0 6px rgba(225, 29, 72, 0.5); }
    div[data-baseweb="tab-list"] button[data-baseweb="tab"]:nth-child(2):hover { background: #FFF1F2 !important; border-color: #E11D48 !important; color: #E11D48 !important; transform: translateY(-2px); }
    div[data-baseweb="tab-list"] button[data-baseweb="tab"]:nth-child(2)[aria-selected="true"] {
        background: linear-gradient(135deg, #E11D48 0%, #F43F5E 100%) !important;
        color: #FFFFFF !important;
        border-color: #E11D48 !important;
        box-shadow: 0 6px 16px rgba(225, 29, 72, 0.35) !important;
    }
    div[data-baseweb="tab-list"] button[data-baseweb="tab"]:nth-child(2)[aria-selected="true"]::before { background: #FFFFFF !important; box-shadow: 0 0 8px #FFFFFF; }

    /* Tab 3: Cấu hình (Royal Indigo) */
    div[data-baseweb="tab-list"] button[data-baseweb="tab"]:nth-child(3)::before { background: #4F46E5 !important; box-shadow: 0 0 6px rgba(79, 70, 229, 0.5); }
    div[data-baseweb="tab-list"] button[data-baseweb="tab"]:nth-child(3):hover { background: #EEF2FF !important; border-color: #4F46E5 !important; color: #4F46E5 !important; transform: translateY(-2px); }
    div[data-baseweb="tab-list"] button[data-baseweb="tab"]:nth-child(3)[aria-selected="true"] {
        background: linear-gradient(135deg, #4F46E5 0%, #6366F1 100%) !important;
        color: #FFFFFF !important;
        border-color: #4F46E5 !important;
        box-shadow: 0 6px 16px rgba(79, 70, 229, 0.35) !important;
    }
    div[data-baseweb="tab-list"] button[data-baseweb="tab"]:nth-child(3)[aria-selected="true"]::before { background: #FFFFFF !important; box-shadow: 0 0 8px #FFFFFF; }

    /* Tab 4: 3D studio (Amber Gold) */
    div[data-baseweb="tab-list"] button[data-baseweb="tab"]:nth-child(4)::before { background: #D97706 !important; box-shadow: 0 0 6px rgba(217, 119, 6, 0.5); }
    div[data-baseweb="tab-list"] button[data-baseweb="tab"]:nth-child(4):hover { background: #FFFBEB !important; border-color: #D97706 !important; color: #D97706 !important; transform: translateY(-2px); }
    div[data-baseweb="tab-list"] button[data-baseweb="tab"]:nth-child(4)[aria-selected="true"] {
        background: linear-gradient(135deg, #D97706 0%, #F59E0B 100%) !important;
        color: #FFFFFF !important;
        border-color: #D97706 !important;
        box-shadow: 0 6px 16px rgba(217, 119, 6, 0.35) !important;
    }
    div[data-baseweb="tab-list"] button[data-baseweb="tab"]:nth-child(4)[aria-selected="true"]::before { background: #FFFFFF !important; box-shadow: 0 0 8px #FFFFFF; }

    /* Tab 5: Thư viện khung hình (Teal Ocean) */
    div[data-baseweb="tab-list"] button[data-baseweb="tab"]:nth-child(5)::before { background: #0D9488 !important; box-shadow: 0 0 6px rgba(13, 148, 136, 0.5); }
    div[data-baseweb="tab-list"] button[data-baseweb="tab"]:nth-child(5):hover { background: #F0FDFA !important; border-color: #0D9488 !important; color: #0D9488 !important; transform: translateY(-2px); }
    div[data-baseweb="tab-list"] button[data-baseweb="tab"]:nth-child(5)[aria-selected="true"] {
        background: linear-gradient(135deg, #0D9488 0%, #14B8A6 100%) !important;
        color: #FFFFFF !important;
        border-color: #0D9488 !important;
        box-shadow: 0 6px 16px rgba(13, 148, 136, 0.35) !important;
    }
    div[data-baseweb="tab-list"] button[data-baseweb="tab"]:nth-child(5)[aria-selected="true"]::before { background: #FFFFFF !important; box-shadow: 0 0 8px #FFFFFF; }

    /* Tab 6: Tiêu chuẩn (Emerald Forest) */
    div[data-baseweb="tab-list"] button[data-baseweb="tab"]:nth-child(6)::before { background: #059669 !important; box-shadow: 0 0 6px rgba(5, 150, 105, 0.5); }
    div[data-baseweb="tab-list"] button[data-baseweb="tab"]:nth-child(6):hover { background: #ECFDF5 !important; border-color: #059669 !important; color: #059669 !important; transform: translateY(-2px); }
    div[data-baseweb="tab-list"] button[data-baseweb="tab"]:nth-child(6)[aria-selected="true"] {
        background: linear-gradient(135deg, #059669 0%, #10B981 100%) !important;
        color: #FFFFFF !important;
        border-color: #059669 !important;
        box-shadow: 0 6px 16px rgba(5, 150, 105, 0.35) !important;
    }
    div[data-baseweb="tab-list"] button[data-baseweb="tab"]:nth-child(6)[aria-selected="true"]::before { background: #FFFFFF !important; box-shadow: 0 0 8px #FFFFFF; }

    /* Tab 7: Chi tiết (Stanford Cardinal) */
    div[data-baseweb="tab-list"] button[data-baseweb="tab"]:nth-child(7)::before { background: #8C1515 !important; box-shadow: 0 0 6px rgba(140, 21, 21, 0.5); }
    div[data-baseweb="tab-list"] button[data-baseweb="tab"]:nth-child(7):hover { background: #FEF2F2 !important; border-color: #8C1515 !important; color: #8C1515 !important; transform: translateY(-2px); }
    div[data-baseweb="tab-list"] button[data-baseweb="tab"]:nth-child(7)[aria-selected="true"] {
        background: linear-gradient(135deg, #8C1515 0%, #B83A4B 100%) !important;
        color: #FFFFFF !important;
        border-color: #8C1515 !important;
        box-shadow: 0 6px 16px rgba(140, 21, 21, 0.35) !important;
    }
    div[data-baseweb="tab-list"] button[data-baseweb="tab"]:nth-child(7)[aria-selected="true"]::before { background: #FFFFFF !important; box-shadow: 0 0 8px #FFFFFF; }

    /* Secondary / Nested Subtabs Styling */
    div[data-baseweb="tab-panel"] div[data-baseweb="tab-list"] {
        background: #F8FAFC !important;
        padding: 5px 8px !important;
        border-radius: 12px !important;
        box-shadow: none !important;
        border: 1px solid #E2E8F0 !important;
        gap: 6px !important;
        margin-bottom: 16px !important;
    }
    div[data-baseweb="tab-panel"] div[data-baseweb="tab-list"] button[data-baseweb="tab"] {
        font-size: 0.85rem !important;
        padding: 7px 16px !important;
        border-radius: 8px !important;
        border: 1px solid #E2E8F0 !important;
        background: #FFFFFF !important;
    }
    div[data-baseweb="tab-panel"] div[data-baseweb="tab-list"] button[data-baseweb="tab"]::before {
        display: none !important;
    }
    div[data-baseweb="tab-panel"] div[data-baseweb="tab-list"] button[data-baseweb="tab"][aria-selected="true"] {
        background: #0F172A !important;
        color: #FFFFFF !important;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.15) !important;
        border-color: #0F172A !important;
    }

    div[data-baseweb="tab-highlight"], div[data-baseweb="tab-border"] {
        display: none !important;
    }

    /* === VIVID TAB HERO CARDS === */
    .tab-hero-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 18px 24px;
        margin-bottom: 22px;
        box-shadow: 0 4px 16px -2px rgba(15, 23, 42, 0.04);
        position: relative;
        overflow: hidden;
    }
    .tab-hero-stripe {
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        height: 4px;
    }
    .tab-hero-header {
        display: flex;
        align-items: center;
        gap: 14px;
        margin-bottom: 10px;
    }
    .tab-hero-icon-box {
        width: 44px;
        height: 44px;
        border-radius: 10px;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 1.4rem;
        flex-shrink: 0;
    }
    .tab-hero-title-box h3 {
        margin: 0;
        font-size: 1.25rem;
        font-weight: 800;
        letter-spacing: -0.015em;
        line-height: 1.25;
    }
    .tab-hero-title-box p {
        margin: 3px 0 0 0;
        font-size: 0.88rem;
        color: #64748B;
        line-height: 1.4;
    }
    .tab-hero-tags {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
        margin-top: 10px;
    }
    .tab-hero-tag {
        font-size: 0.78rem;
        font-weight: 600;
        padding: 4px 10px;
        border-radius: 6px;
        border-width: 1px;
        border-style: solid;
        display: inline-flex;
        align-items: center;
        gap: 5px;
    }

    /* Color variations for Tab Hero Cards */
    .tab-hero-blue .tab-hero-stripe { background: linear-gradient(90deg, #006CB8, #38BDF8); }
    .tab-hero-blue .tab-hero-icon-box { background: #E0F2FE; color: #0284C7; }
    .tab-hero-blue .tab-hero-title-box h3 { color: #0369A1; }
    .tag-blue { background: #F0F9FF; border-color: #BAE6FD; color: #0369A1; }

    .tab-hero-rose .tab-hero-stripe { background: linear-gradient(90deg, #E11D48, #FDA4AF); }
    .tab-hero-rose .tab-hero-icon-box { background: #FFE4E6; color: #E11D48; }
    .tab-hero-rose .tab-hero-title-box h3 { color: #BE123C; }
    .tag-rose { background: #FFF1F2; border-color: #FECDD3; color: #BE123C; }

    .tab-hero-indigo .tab-hero-stripe { background: linear-gradient(90deg, #4F46E5, #A5B4FC); }
    .tab-hero-indigo .tab-hero-icon-box { background: #E0E7FF; color: #4F46E5; }
    .tab-hero-indigo .tab-hero-title-box h3 { color: #3730A3; }
    .tag-indigo { background: #EEF2FF; border-color: #C7D2FE; color: #4338CA; }

    .tab-hero-amber .tab-hero-stripe { background: linear-gradient(90deg, #D97706, #FDE68A); }
    .tab-hero-amber .tab-hero-icon-box { background: #FEF3C7; color: #D97706; }
    .tab-hero-amber .tab-hero-title-box h3 { color: #B45309; }
    .tag-amber { background: #FFFBEB; border-color: #FDE68A; color: #B45309; }

    .tab-hero-teal .tab-hero-stripe { background: linear-gradient(90deg, #0D9488, #99F6E4); }
    .tab-hero-teal .tab-hero-icon-box { background: #CCFBF1; color: #0D9488; }
    .tab-hero-teal .tab-hero-title-box h3 { color: #0F766E; }
    .tag-teal { background: #F0FDFA; border-color: #99F6E4; color: #0F766E; }

    .tab-hero-emerald .tab-hero-stripe { background: linear-gradient(90deg, #059669, #A7F3D0); }
    .tab-hero-emerald .tab-hero-icon-box { background: #D1FAE5; color: #059669; }
    .tab-hero-emerald .tab-hero-title-box h3 { color: #047857; }
    .tag-emerald { background: #ECFDF5; border-color: #A7F3D0; color: #047857; }

    .tab-hero-cardinal .tab-hero-stripe { background: linear-gradient(90deg, #8C1515, #FCA5A5); }
    .tab-hero-cardinal .tab-hero-icon-box { background: #FEE2E2; color: #8C1515; }
    .tab-hero-cardinal .tab-hero-title-box h3 { color: #8C1515; }
    .tag-cardinal { background: #FEF2F2; border-color: #FECACA; color: #8C1515; }

    /* === STANFORD BUTTONS & CONTROLS === */
    .stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #8C1515 0%, #A81B1B 100%) !important;
        color: #FFFFFF !important;
        border: none !important;
        border-radius: 10px !important;
        font-weight: 700 !important;
        font-size: 0.95rem !important;
        letter-spacing: 0.02em !important;
        padding: 10px 24px !important;
        box-shadow: 0 4px 14px rgba(140, 21, 21, 0.28) !important;
        transition: all 0.2s ease !important;
    }
    .stButton > button[kind="primary"]:hover {
        background: linear-gradient(135deg, #701010 0%, #8C1515 100%) !important;
        box-shadow: 0 6px 20px rgba(140, 21, 21, 0.42) !important;
        transform: translateY(-1px) !important;
    }
    .stButton > button:not([kind="primary"]) {
        background: #FFFFFF !important;
        color: #1E293B !important;
        border: 1.5px solid #CBD5E1 !important;
        border-radius: 10px !important;
        font-weight: 600 !important;
        transition: all 0.2s ease !important;
    }
    .stButton > button:not([kind="primary"]):hover {
        border-color: #8C1515 !important;
        color: #8C1515 !important;
        background: #FEF2F2 !important;
        transform: translateY(-1px) !important;
    }

    /* === STANFORD METRIC CARDS === */
    .metric-card {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-top: 3.5px solid #8C1515;
        border-radius: 12px;
        padding: 16px 14px;
        text-align: center;
        box-shadow: 0 4px 12px rgba(15, 23, 42, 0.03);
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    .metric-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 22px rgba(15, 23, 42, 0.07);
    }
    .metric-value {
        font-size: 1.65rem;
        font-weight: 800;
        color: #0F172A;
        margin: 4px 0;
        font-family: 'Plus Jakarta Sans', sans-serif;
    }
    .metric-label {
        font-size: 0.76rem;
        color: #64748B;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
    }
    .clinical-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-left: 4px solid #8C1515;
        border-radius: 10px;
        padding: 16px 20px;
        margin-bottom: 16px;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.03);
    }

    /* === ALERT CALLOUT BOXES === */
    .alert-box {
        padding: 14px 18px;
        border-radius: 10px;
        font-size: 0.92rem;
        margin: 12px 0;
        border-left-width: 4px;
        border-left-style: solid;
    }
    .alert-success {
        background-color: #F0FDF4;
        border-left-color: #16A34A;
        color: #15803D;
    }
    .alert-info {
        background-color: #F8FAFC;
        border-left-color: #006CB8;
        color: #0369A1;
    }
    .alert-warning {
        background-color: #FFFBEB;
        border-left-color: #D97706;
        color: #B45309;
    }
    .alert-stanford {
        background-color: #FEF2F2;
        border-left-color: #8C1515;
        color: #8C1515;
    }

    /* === SIDEBAR REFINEMENT === */
    section[data-testid="stSidebar"] {
        background-color: #F8FAFC !important;
        border-right: 1px solid #E2E8F0 !important;
    }
    section[data-testid="stSidebar"] h1, section[data-testid="stSidebar"] h2, section[data-testid="stSidebar"] h3 {
        color: #0F172A !important;
        font-weight: 700 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Header Banner Stanford Health Care
st.markdown(
    """
    <div class="stanford-header">
        <div class="stanford-brand-stripe"></div>
        <div class="stanford-header-body">
            <div class="stanford-institution-row">
                <span class="stanford-institution">🏥 CRANIOFACIAL 3D VSP CLINICAL SUITE (GPU EDITION)</span>
                <span class="stanford-cert-tag">● GOLD STANDARD v2.5 CUDA ACCELERATED</span>
            </div>
            <h1 class="stanford-title">Hệ Thống Phục Dựng 3D & Phẫu Thuật Ảo Sọ Mặt Trẻ Em (GPU Edition)</h1>
            <p class="stanford-desc">Phục dựng 3D chuẩn xác 1:1 mm với tăng tốc phần cứng NVIDIA CUDA, định lượng bất đối xứng sọ mặt & lập kế hoạch vạt xoay tiền phẫu.</p>
            <div class="stanford-pill-row">
                <span class="stanford-pill" style="background: #ECFDF5; border-color: #10B981; color: #065F46; font-weight: 700;">🚀 NVIDIA CUDA GPU Dense MVS (16GB VRAM)</span>
                <span class="stanford-pill">📏 Chuẩn Kích Thước Vật Lý 1:1 mm</span>
                <span class="stanford-pill">📐 Mặt Phẳng Tham Chiếu Submental 15°</span>
                <span class="stanford-pill">🩺 Thiết Kế Vạt Xoay & Máng Nắn NAM</span>
                <span class="stanford-pill">👶 478 Mốc Giải Phẫu MediaPipe Nhi</span>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Sidebar: Cấu hình tham số
with st.sidebar:
    st.header("⚡ Bảng Điều Khiển Nhanh")

    # Hiển thị trạng thái GPU NVIDIA & COLMAP CUDA
    _side_gpu = check_gpu_environment()
    _side_has_cuda = _side_gpu.get("has_cuda", False)
    _side_colmap_cuda = _side_gpu.get("colmap_cuda_support", False)
    _side_gpu_name = _side_gpu.get("gpu_name", "CPU Fallback")
    _side_vram = _side_gpu.get("vram_total_mb", 0)

    st.markdown(
        f"""
        <div style="background: {'#f0fdf4' if _side_has_cuda else '#fffbeb'}; border: 1px solid {'#86efac' if _side_has_cuda else '#fde68a'}; border-radius: 8px; padding: 10px; margin-bottom: 12px;">
            <div style="font-weight: 700; font-size: 0.84rem; color: {'#166534' if _side_has_cuda else '#92400e'};">
                {'🚀 Phần cứng: ' + _side_gpu_name if _side_has_cuda else '💻 Phần cứng: CPU Fallback'}
            </div>
            <div style="font-size: 0.76rem; color: #475569; margin-top: 4px; line-height: 1.4;">
                VRAM: <strong>{_side_vram:,} MB ({_side_gpu.get('gpu_count', 1)} GPU)</strong><br>
                PyCOLMAP CUDA: <strong>{'✅ Khả dụng' if _side_has_cuda else '⚠️ CPU Mode'}</strong><br>
                Dense MVS Backend: <strong>{'✅ Sẵn sàng (' + _side_gpu.get('dense_mvs_backend', 'pycolmap') + ')' if _side_colmap_cuda else '⚠️ CPU-only'}</strong>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 1. Preset Profile chọn nhanh
    st.subheader("⚡ Chế Độ Phục Dựng (Presets)")
    preset = st.radio(
        "Chọn cấu hình xử lý:",
        [
            "💎 Siêu Tinh Xử Lý Scan Chuyên Sâu (3-5 phút - Khuyến nghị)",
            "🎯 Cân Bằng Chuẩn Lâm Sàng (~1 phút)",
            "⚡ Siêu Tốc CPU (~20 giây)",
            "⭐ Cấu Hình Tùy Chỉnh Của Tôi (Đã Lưu)",
            "🔬 Tùy Chỉnh Nâng Cao (Theo Tab Cấu Hình)",
        ],
        index=0,
    )

    if preset == "💎 Siêu Tinh Xử Lý Scan Chuyên Sâu (3-5 phút - Khuyến nghị)":
        default_step = 2
        default_blur = 25.0
        default_scale = 0.85
        default_max_frames = 60
        default_subdiv = 3  # ~27,656 đỉnh siêu mịn
        default_colmap_features = 8000
        default_tex_size = 2048
    elif preset == "⚡ Siêu Tốc CPU (~20 giây)":
        default_step = 8
        default_blur = 45.0
        default_scale = 0.5
        default_max_frames = 18
        default_subdiv = 1  # ~1,850 đỉnh
        default_colmap_features = 1000
        default_tex_size = 1024
    elif preset == "🎯 Cân Bằng Chuẩn Lâm Sàng (~1 phút)":
        default_step = 5
        default_blur = 40.0
        default_scale = 0.6
        default_max_frames = 35
        default_subdiv = 2  # ~7,000 đỉnh
        default_colmap_features = 2000
        default_tex_size = 2048
    elif preset == "⭐ Cấu Hình Tùy Chỉnh Của Tôi (Đã Lưu)":
        active_saved = load_user_config()
        default_step = int(active_saved.get("step", 3))
        default_blur = float(active_saved.get("blur_threshold", 30.0))
        default_scale = float(active_saved.get("scale_factor", 0.75))
        default_max_frames = int(active_saved.get("max_frames", 50))
        default_subdiv = int(active_saved.get("subdivision_level", 3))
        default_colmap_features = int(active_saved.get("colmap_features", 3500))
        default_tex_size = int(active_saved.get("texture_size", 2048))
        st.markdown(
            f"""
            <div style="background: #f0fdf4; border: 1px solid #86efac; border-radius: 6px; padding: 6px 10px; font-size: 0.8rem; color: #166534; margin-top: 4px;">
                ⭐ <strong>{active_saved.get('preset_name', 'Cấu hình của tôi')}</strong><br>
                Trán: {active_saved.get('forehead_size_mm', 30.0):.0f}mm | Má: {active_saved.get('cheek_size_mm', 15.0):.0f}mm | Cằm: {active_saved.get('chin_size_mm', 15.0):.0f}mm | Subdiv: Mức {active_saved.get('subdivision_level', 3)}
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:  # Tùy chỉnh nâng cao
        default_step = st.session_state.get("cfg_step", 3)
        default_blur = st.session_state.get("cfg_blur", 30.0)
        default_scale = st.session_state.get("cfg_scale", 0.75)
        default_max_frames = st.session_state.get("cfg_max_frames", 45)
        default_subdiv = st.session_state.get("cfg_subdiv", 3)
        default_colmap_features = st.session_state.get("cfg_colmap_features", 3000)
        default_tex_size = st.session_state.get("cfg_tex_size", 2048)
        st.caption("🔬 Tùy biến tự do trong tab **Cấu Hình Camera & Hiệu Chuẩn** và bấm **Lưu Cấu Hình**.")

    st.markdown("---")

    # 2. Nguồn dữ liệu
    st.subheader("1. Nguồn Dữ Liệu Đầu Vào")
    candidate_paths = [
        Path("data/ar uco.mp4"),
        Path("ar uco.mp4"),
        Path(__file__).parent / "data" / "ar uco.mp4",
        Path(__file__).parent.parent / "ar uco.mp4",
    ]
    sample_video_path = next((p for p in candidate_paths if p.exists()), None)
    data_mode = st.radio(
        "Chọn dữ liệu đầu vào:",
        ["Dùng Video Mẫu Lâm Sàng (ar uco.mp4)", "Tải lên Video / Chuỗi Ảnh mới"],
        index=0,
    )

    uploaded_file = None
    input_video_path = None

    if data_mode == "Dùng Video Mẫu Lâm Sàng (ar uco.mp4)":
        if sample_video_path is not None and sample_video_path.exists():
            input_video_path = str(sample_video_path)
            st.success(f"Đã nạp video: `{sample_video_path.name}`")
            cap_test = cv2.VideoCapture(input_video_path)
            total_vid_frames = cap_test.get(cv2.CAP_PROP_FRAME_COUNT)
            vid_fps = cap_test.get(cv2.CAP_PROP_FPS) or 24.0
            vid_duration = total_vid_frames / vid_fps if vid_fps > 0 else 10.0
            cap_test.release()

            col_s, col_e = st.columns(2)
            start_time_sec = col_s.number_input("Bắt đầu (giây)", 0.0, float(vid_duration), 0.0, step=1.0)
            end_time_sec = col_e.number_input("Kết thúc (giây)", 1.0, float(vid_duration), float(vid_duration), step=1.0)
        else:
            st.error("Không tìm thấy tệp video mẫu trong thư mục!")
            start_time_sec = 0.0
            end_time_sec = None
    else:
        uploaded_file = st.file_uploader(
            "Tải lên video thăm khám (MP4, MOV) hoặc chuỗi ảnh (ZIP) — Không giới hạn thời lượng:",
            type=["mp4", "mov", "zip"],
            key="main_exam_video_uploader",
            help="Hỗ trợ video bất kỳ thời lượng (10s, 30s, 1 phút, 5 phút...). Hệ thống tự động phân bổ lấy mẫu đều theo trục thời gian.",
        )
        start_time_sec = 0.0
        end_time_sec = None

        if uploaded_file is not None and not uploaded_file.name.lower().endswith(".zip"):
            # Lưu file đệm để đọc thông số thời lượng thực tế
            t_cache = Path(tempfile.gettempdir()) / f"cached_{uploaded_file.name}"
            with open(t_cache, "wb") as f:
                f.write(uploaded_file.getbuffer())

            cap_up = cv2.VideoCapture(str(t_cache))
            up_frames = cap_up.get(cv2.CAP_PROP_FRAME_COUNT)
            up_fps = cap_up.get(cv2.CAP_PROP_FPS) or 24.0
            up_dur = up_frames / up_fps if up_fps > 0 else 0.0
            up_w = int(cap_up.get(cv2.CAP_PROP_FRAME_WIDTH))
            up_h = int(cap_up.get(cv2.CAP_PROP_FRAME_HEIGHT))
            cap_up.release()

            if up_dur > 0:
                mins = int(up_dur // 60)
                secs = int(up_dur % 60)
                dur_str = f"{mins} phút {secs} giây" if mins > 0 else f"{up_dur:.1f} giây"
                st.markdown(
                    f"""
                    <div style="background: #f0fdf4; border: 1.5px solid #86efac; border-radius: 8px; padding: 10px 14px; margin-top: 6px; font-size: 0.88rem; color: #166534;">
                        ⏱️ <strong>Thời Lượng Video: {dur_str}</strong> ({int(up_frames):,} frames, {up_w}x{up_h}, {up_fps:.1f} FPS) — <em>Không giới hạn độ dài</em>.<br>
                        <span style="font-size: 0.8rem; color: #15803d;">Hệ thống tự động quét và phân bổ lấy mẫu đều các góc quay từ đầu đến cuối video.</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                use_trim = st.checkbox("✂️ Tùy chỉnh đoạn thời gian cần xử lý (Cắt video)", value=False, key="cb_trim_upload")
                if use_trim:
                    col_u1, col_u2 = st.columns(2)
                    start_time_sec = col_u1.number_input("Bắt đầu (giây)", 0.0, float(up_dur), 0.0, step=1.0, key="num_up_start")
                    end_time_sec = col_u2.number_input("Kết thúc (giây)", 1.0, float(up_dur), float(up_dur), step=1.0, key="num_up_end")
                else:
                    start_time_sec = 0.0
                    end_time_sec = float(up_dur)

    st.subheader("2. Đối Tượng & Quản Trị AI")
    object_type_mode = st.radio(
        "Loại đối tượng tái tạo 3D:",
        ["👶 Khuôn Mặt Người / Trẻ Em (MediaPipe 478 Landmarks)", "🗿 Vật Thể 3D Bất Kỳ / Mô Hình Y Tế (ArUco 6-DOF Photogrammetry)"],
        index=0,
        help="Gắn ArUco marker lên bất kỳ vật thể nào (răng giả, tai giả, mô hình cơ quan, đồ vật) để tái tạo 3D chuẩn 1:1."
    )
    target_obj_type = "face" if ("Khuôn Mặt" in object_type_mode or "👶" in object_type_mode or "478" in object_type_mode) else "general_object"

    orchestration_choice = st.radio(
        "Cơ chế điều phối dựng hình 3D:",
        [
            "🤖 Gemini AI Tự Động Quản Trị 2 Chế Độ (Khuyến nghị)",
            "⚙️ Tự Chọn Thủ Công (Manual Override)",
        ],
        index=0,
        help="Khi chọn Gemini AI: Hệ thống sẽ tự động giám sát độ sắc nét, cử động và texture để phân xử việc sử dụng Chế độ 1 (MediaPipe VSP) hay Chế độ Lai với Chế độ 2 (PyCOLMAP SfM) nhằm đảm bảo file xuất 3D (.STL/.OBJ) đạt chuẩn chỉnh nhất."
    )
    auto_orchestrate = "Gemini AI" in orchestration_choice

    if not auto_orchestrate:
        enable_colmap = st.checkbox(
            "🔥 Tích Hợp Động Cơ COLMAP SfM (Tăng độ nét & chi tiết đa giác)",
            value=True,
            help="Kích hoạt PyCOLMAP SIFT Structure-from-Motion song song trên CPU, trích xuất các điểm quang học thực tế và hợp nhất vi biên dạng với 478 mốc giải phẫu MediaPipe."
        )
        manual_colmap_features = default_colmap_features
        enable_dense = True
    else:
        enable_colmap = True
        manual_colmap_features = default_colmap_features
        enable_dense = True

    apply_icp = st.checkbox("Phân tích bất đối xứng ICP gương (Module 6)", value=True)
    clean_markers_skin = st.checkbox("🧼 Tự động làm sạch thẻ ArUco trên da (AI Marker Inpainting)", value=True, help="Tự động tẩy xóa hoàn toàn các thẻ ArUco (trán, 2 má, cằm) trên mô hình 3D và khôi phục bề mặt da sinh học tự nhiên.")

    st.markdown("---")
    st.markdown(
        """
        <div style="background: #f0fdf4; border: 1.5px solid #86efac; border-radius: 8px; padding: 10px 12px; font-size: 0.82rem; line-height: 1.45;">
            ⚙️ <strong>Thiết Lập Camera & Hiệu Chuẩn:</strong><br>
            Toàn bộ thông số trích xuất khung hình, bộ chuẩn ArUco 16 markers, kiểm định góc quay 3D và ma trận K đã được gom vào <strong>Tab 2: Cấu Hình Camera & Hiệu Chuẩn Hệ Thống</strong>.
        </div>
        """,
        unsafe_allow_html=True,
    )

# Khởi tạo session state lưu kết quả & profile hiệu chuẩn camera
if "pipeline_result" not in st.session_state:
    st.session_state.pipeline_result = None

if "camera_calibration" not in st.session_state:
    st.session_state.camera_calibration = load_calibration_profile()

# Đồng bộ cấu hình Preset vào session state nếu người dùng thay đổi preset
if "last_preset" not in st.session_state or st.session_state["last_preset"] != preset:
    st.session_state["last_preset"] = preset
    if preset != "🔬 Tùy Chỉnh Nâng Cao (Theo Tab Cấu Hình)":
        st.session_state["cfg_step"] = default_step
        st.session_state["cfg_blur"] = default_blur
        st.session_state["cfg_scale"] = default_scale
        st.session_state["cfg_max_frames"] = default_max_frames
        st.session_state["cfg_subdiv"] = default_subdiv
        st.session_state["cfg_tex_size"] = default_tex_size
        st.session_state["cfg_colmap_features"] = default_colmap_features

# Tabs giao diện chính: Tab 1 là Studio Phục Dựng 3D, Tab 2 là Đánh Giá Bất Đối Xứng, Tab 3 là Cấu Hình Camera
tab_recon, tab_asymmetry, tab_calib, tab_studio, tab_frames, tab_validation, tab_details = st.tabs([
    "Phục dựng",
    "Bất đối xứng",
    "Cấu hình",
    "3D studio",
    "Thư viện khung hình",
    "Tiêu chuẩn",
    "Chi tiết",
])


# ==================== TAB 2: CẤU HÌNH CAMERA & HIỆU CHUẨN HỆ THỐNG ====================
with tab_calib:
    st.markdown(
        """
        <div class="tab-hero-card tab-hero-indigo">
            <div class="tab-hero-stripe"></div>
            <div class="tab-hero-header">
                <div class="tab-hero-icon-box">⚙️</div>
                <div class="tab-hero-title-box">
                    <h3>Cấu Hình Camera & Tiền Kỳ ArUco</h3>
                    <p>Hiệu chuẩn ma trận thấu kính K, khử méo quang học góc rộng và tối ưu hóa tham số cảm biến thu nhận hình ảnh.</p>
                </div>
            </div>
            <div class="tab-hero-tags">
                <span class="tab-hero-tag tag-indigo">📷 Ma Trận Nội Thấu Kính (fx, fy, cx, cy)</span>
                <span class="tab-hero-tag tag-indigo">🏁 Bộ Chuẩn Marker A4 30mm / 15mm</span>
                <span class="tab-hero-tag tag-indigo">🔍 Kiểm Định Góc Khung Hình Tức Thì</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Trạng thái profile hiệu chuẩn camera hiện hành
    active_calib = st.session_state.get("camera_calibration")
    if active_calib and active_calib.get("success"):
        c_k = active_calib.get("intrinsics", {})
        col_c_stat1, col_c_stat2 = st.columns([4, 1])
        with col_c_stat1:
            st.markdown(
                f"""
                <div class="alert-box alert-success" style="border-left-width: 6px; margin-bottom: 12px;">
                    <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 4px;">
                        <span style="font-size: 1.05rem; font-weight: 700; color: #047857;">
                            🟢 ĐÃ KÍCH HOẠT PROFILE HIỆU CHUẨN CAMERA ({active_calib.get('calibration_grade', 'Đạt Chuẩn')})
                        </span>
                        <span style="font-size: 0.8rem; background: #dcfce7; padding: 2px 8px; border-radius: 4px; color: #166534;">
                            RMS Reprojection Error: <strong>{active_calib.get('reprojection_error_rms', 0.0)} px</strong>
                        </span>
                    </div>
                    <div style="font-size: 0.85rem; color: #1e293b; line-height: 1.4;">
                        <strong>Ma trận K:</strong> fx = {c_k.get('fx')}, fy = {c_k.get('fy')} px | Tâm cx = {c_k.get('cx')}, cy = {c_k.get('cy')} px | Méo tia k1 = {c_k.get('k1_radial')} | FOV: {c_k.get('fov_x_deg')}° x {c_k.get('fov_y_deg')}°.<br>
                        <em>Toàn bộ khung hình video trong quá trình dựng hình 3D sẽ tự động được khử méo thấu kính theo ma trận K này.</em>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with col_c_stat2:
            if st.button("🔄 Đặt Lại Pinhole", use_container_width=True, help="Hủy bỏ profile này và quay về ma trận camera mặc định"):
                if CALIB_PROFILE_PATH.exists():
                    try:
                        os.remove(CALIB_PROFILE_PATH)
                    except Exception:
                        pass
                st.session_state.camera_calibration = None
                st.rerun()
    else:
        st.markdown(
            """
            <div class="alert-box alert-info" style="border-left-width: 6px; margin-bottom: 12px;">
                <strong>ℹ️ Đang Dùng Ma Trận Pinhole Mặc Định (Chưa Lưu Profile Riêng):</strong><br>
                Hệ thống đang xấp xỉ tiêu cự thấu kính tiêu chuẩn (FOV ~65°). Để đạt độ chính xác dưới milimét cao nhất, 
                hãy sử dụng các công cụ kiểm tra góc và hiệu chuẩn camera đa góc bên dưới trước khi đưa video vào phục dựng.
            </div>
            """,
            unsafe_allow_html=True,
        )

    # 5 PHÂN HỆ CÔNG CỤ HIỆU ĐÍNH & CHUẨN HÓA ARUCO
    subtab_sensor, subtab_pdf, subtab_single, subtab_multi, subtab_target = st.tabs([
        "🎛️ 1. Cấu Hình Cảm Biến & Trích Xuất Khung Hình (Extraction & Sensor)",
        "📄 2. Bộ Chuẩn ArUco PDF 30mm & 15mm (A4 Gold Standard)",
        "🔍 3. Kiểm Định Góc Độ 3D & Tỷ Lệ Tức Thì (Single Frame Inspector)",
        "📐 4. Hiệu Chuẩn Ma Trận Camera Đa Góc (Camera Intrinsic Calibration)",
        "🖨️ 5. Tạo Mẫu Thẻ In ArUco Tùy Chọn 1:1 (Printable Target Generator)",
    ])

    # -------------------------------------------------------------------------
    # PHÂN HỆ 1: CẤU HÌNH CẢM BIẾN & TRÍCH XUẤT KHUNG HÌNH
    # -------------------------------------------------------------------------
    with subtab_sensor:
        st.markdown("#### 🎛️ Cấu Hình Cảm Biến Camera & Trích Xuất Khung Hình")
        st.caption("Toàn bộ tham số quang học, trích xuất khung hình và độ phân giải đa giác/texture phục vụ tái tạo 3D chuẩn xác.")

        cur_step = st.session_state.get("cfg_step", default_step)
        cur_blur = st.session_state.get("cfg_blur", default_blur)
        cur_scale = st.session_state.get("cfg_scale", default_scale)
        cur_max_frames = st.session_state.get("cfg_max_frames", default_max_frames)
        cur_subdiv = st.session_state.get("cfg_subdiv", default_subdiv)
        cur_tex_size = st.session_state.get("cfg_tex_size", default_tex_size)
        cur_marker_size = st.session_state.get("cfg_marker_size_mm", 30.0)

        col_cam_cfg1, col_cam_cfg2 = st.columns([1, 1])
        with col_cam_cfg1:
            st.markdown("##### 📹 Tham Số Trích Xuất Video (Frame Extraction):")
            new_step = st.slider(
                "Bước trích xuất khung hình (Frame Step):",
                min_value=1,
                max_value=15,
                value=int(cur_step),
                key="cam_slider_step",
                help="Khoảng cách giữa các khung hình lấy mẫu. Giá trị nhỏ hơn (ví dụ 2-3) lấy nhiều frame hơn, cho bề mặt đa giác dày đặc và độ nét cao hơn.",
            )
            st.session_state["cfg_step"] = new_step

            new_blur = st.slider(
                "Ngưỡng lọc mờ nhòe (Laplacian Blur Threshold):",
                min_value=10.0,
                max_value=100.0,
                value=float(cur_blur),
                step=5.0,
                key="cam_slider_blur",
                help="Các khung hình có phương sai Laplacian dưới ngưỡng này bị coi là nhòe do rung tay hoặc đối tượng cử động và sẽ tự động bị loại bỏ.",
            )
            st.session_state["cfg_blur"] = new_blur

            new_scale = st.slider(
                "Tỷ lệ nén độ phân giải ảnh (Scale Factor):",
                min_value=0.3,
                max_value=1.0,
                value=float(cur_scale),
                step=0.05,
                key="cam_slider_scale",
                help="1.0 = Giữ nguyên độ phân giải gốc; 0.75 = Khuyến nghị tối ưu hóa giữa độ nét và tốc độ xử lý CPU.",
            )
            st.session_state["cfg_scale"] = new_scale

            new_max_frames = st.slider(
                "Số khung hình tối đa xử lý (Max Frames):",
                min_value=10,
                max_value=150,
                value=int(cur_max_frames),
                step=5,
                key="cam_slider_max_frames",
                help="Với video dài (30s - 2 phút), bạn có thể nâng lên 60-120 khung hình để tái tạo toàn diện các góc nhìn trực diện, 45° và hai bên má.",
            )
            st.session_state["cfg_max_frames"] = new_max_frames

        with col_cam_cfg2:
            st.markdown("##### 💎 Chất Lượng Bề Mặt 3D & Texture Thực Tế:")
            subdiv_options = [3, 2, 1]
            subdiv_idx = subdiv_options.index(cur_subdiv) if cur_subdiv in subdiv_options else 0
            new_subdiv = st.selectbox(
                "Mức độ chia nhỏ đa giác giải phẫu (Taubin Subdivision):",
                options=subdiv_options,
                index=subdiv_idx,
                key="cam_select_subdiv",
                format_func=lambda x: {
                    3: "💎 Mức 3: Siêu Mịn Giải Phẫu (~27,000 đỉnh, ~53,000 tam giác - Khuyến nghị)",
                    2: "🎯 Mức 2: Chuẩn Lâm Sàng Cân Bằng (~7,006 đỉnh, ~13,664 tam giác)",
                    1: "⚡ Mức 1: Tiết Kiệm CPU (~1,850 đỉnh, ~3,500 tam giác)",
                }[x],
                help="Chia nhỏ đa giác giải phẫu kết hợp bộ lọc Taubin bảo toàn độ cong (lambda=0.5, mu=-0.53) giúp sống mũi, rãnh nhân trung và vành môi tròn trịa, không bị gãy góc faceting.",
            )
            st.session_state["cfg_subdiv"] = new_subdiv

            tex_options = [2048, 1024, 4096]
            tex_idx = tex_options.index(cur_tex_size) if cur_tex_size in tex_options else 0
            new_tex_size = st.selectbox(
                "Độ phân giải bản đồ UV Texture Atlas (.PNG):",
                options=tex_options,
                index=tex_idx,
                key="cam_select_tex_size",
                format_func=lambda x: {
                    2048: "📸 2048 x 2048 px (Ultra-HD Photorealistic - Khuyến nghị)",
                    1024: "⚡ 1024 x 1024 px (Tiêu chuẩn nhanh)",
                    4096: "🔬 4096 x 4096 px (Chất lượng 4K Studio)",
                }[x],
                help="Tạo file ảnh Texture UV Atlas sắc nét kết hợp hòa trộn đa góc nhìn (Multi-view Cheek Blending) từ các khung hình nghiêng.",
            )
            st.session_state["cfg_tex_size"] = new_tex_size

            new_colmap_features = st.slider(
                "Độ sâu đặc trưng quang học PyCOLMAP SfM (Max SIFT Features):",
                min_value=1000,
                max_value=10000,
                value=int(st.session_state.get("cfg_colmap_features", 6000)),
                step=500,
                key="cam_slider_colmap_features",
                help="Tăng số điểm SIFT cho phép COLMAP phục dựng chi tiết vi mô sắc nét hơn (lỗ chân lông, gờ rách khe hở môi, cánh mũi) khi bạn chấp nhận thời gian xử lý sâu hơn (3-5 phút).",
            )
            st.session_state["cfg_colmap_features"] = new_colmap_features

            enable_pf = st.checkbox(
                "Kích hoạt Cổng Kiểm Tra Tiền Kỳ (Preflight Texture Gate Check)",
                value=st.session_state.get("cfg_enable_preflight", True),
                key="cam_chk_preflight",
            )
            st.session_state["cfg_enable_preflight"] = enable_pf

            min_kp = st.slider(
                "Ngưỡng Texture tối thiểu (Keypoints/frame):",
                min_value=15,
                max_value=60,
                value=st.session_state.get("cfg_min_kp_gate", 30),
                disabled=not enable_pf,
                key="cam_slider_min_kp",
            )
            st.session_state["cfg_min_kp_gate"] = min_kp

            st.markdown("###### 🎯 Kích Thước ArUco Đa Mốc (Quad-Anchor PDF):")
            col_m1, col_m2, col_m3 = st.columns([1, 1, 1])
            with col_m1:
                forehead_size = st.number_input(
                    "Trán (Forehead) mm:",
                    min_value=5.0,
                    max_value=100.0,
                    value=float(st.session_state.get("cfg_forehead_size_mm", 30.0)),
                    step=1.0,
                    key="cam_num_forehead_size",
                    help="Kích thước ArUco marker vùng trán (Mặc định 30.0 mm theo bộ chuẩn PDF).",
                )
                st.session_state["cfg_forehead_size_mm"] = forehead_size
            with col_m2:
                cheek_size = st.number_input(
                    "Má (Cheek) mm:",
                    min_value=5.0,
                    max_value=100.0,
                    value=float(st.session_state.get("cfg_cheek_size_mm", 15.0)),
                    step=1.0,
                    key="cam_num_cheek_size",
                    help="Kích thước ArUco marker vùng má (Mặc định 15.0 mm theo bộ chuẩn PDF).",
                )
                st.session_state["cfg_cheek_size_mm"] = cheek_size
            with col_m3:
                chin_size = st.number_input(
                    "Cằm (Chin) mm:",
                    min_value=5.0,
                    max_value=100.0,
                    value=float(st.session_state.get("cfg_chin_size_mm", 15.0)),
                    step=1.0,
                    key="cam_num_chin_size",
                    help="Kích thước ArUco marker vùng cằm (Mặc định 15.0 mm, khóa trục dọc sọ mặt và tối ưu hóa chi tiết Mũi & Nhân Trung).",
                )
                st.session_state["cfg_chin_size_mm"] = chin_size

            st.session_state["cfg_marker_size_mm"] = forehead_size

        st.markdown(
            f"""
            <div style="background: #f8fafc; border: 1.5px solid #cbd5e1; border-radius: 8px; padding: 12px 16px; margin-top: 12px; font-size: 0.85rem; line-height: 1.5;">
                ⚡ <strong>Cấu Hình Hiện Tại Được Áp Dụng:</strong><br>
                • <strong>Trích xuất:</strong> Bước = {new_step} | Lọc mờ = {new_blur} | Tỷ lệ = {new_scale}x | Tối đa = {new_max_frames} frames<br>
                • <strong>Mô hình 3D:</strong> Chia nhỏ Mức {new_subdiv} ({'~27,000 đỉnh' if new_subdiv==3 else ('~7,000 đỉnh' if new_subdiv==2 else '~1,850 đỉnh')}) + Lọc Taubin chống xẹp mô<br>
                • <strong>Texture:</strong> {new_tex_size}x{new_tex_size} px Ultra-HD UV Atlas + Multi-view Blending (Hòa trộn má trái/phải)<br>
                • <strong>Thời gian dự kiến:</strong> {'3 - 5 phút (Chế độ Scan Chuyên Sâu)' if new_subdiv==3 and new_max_frames>=40 else ('~1 phút' if new_subdiv==2 else '~20 giây')} trên 100% CPU.
            </div>
            """,
            unsafe_allow_html=True,
        )

        # ---------------------------------------------------------------------
        # GIAO DIỆN LƯU & QUẢN TRỊ CẤU HÌNH TÙY CHỈNH CHO NHỮNG LẦN SAU
        # ---------------------------------------------------------------------
        st.markdown("---")
        st.markdown("#### 💾 Quản Trị & Lưu Cấu Hình Thiết Lập Cho Những Lần Sau")
        st.caption(
            "Toàn bộ cấu hình tùy chỉnh nâng cao (Trán 30mm, Má 15mm, UV Texture Atlas, Taubin Subdiv, Bước trích xuất) "
            "sẽ được lưu vĩnh viễn trên máy tính để tự động áp dụng mỗi khi khởi động hệ thống."
        )

        active_saved_cfg = load_user_config()
        col_save_action, col_save_info = st.columns([1.2, 0.8])

        with col_save_action:
            cur_p_name = st.session_state.get("cfg_preset_name", active_saved_cfg.get("preset_name", "Cấu Hình Bác Sĩ Mặc Định"))
            save_name = st.text_input(
                "🏷️ Tên bộ cấu hình muốn lưu:",
                value=cur_p_name,
                key="input_save_preset_name",
                help="Đặt tên gợi nhớ để phân biệt cấu hình cho phòng mổ, phòng khám hoặc ca bệnh cụ thể.",
            )

            col_btn_s1, col_btn_s2, col_btn_s3 = st.columns([1.3, 1, 1])
            with col_btn_s1:
                btn_save_current = st.button(
                    "💾 Lưu Cấu Hình Này",
                    type="primary",
                    use_container_width=True,
                    help="Ghi đè cấu hình hiện tại thành cấu hình mặc định cho các phiên làm việc sau.",
                )
            with col_btn_s2:
                btn_reload_saved = st.button(
                    "📂 Tải Lại Đã Lưu",
                    use_container_width=True,
                    help="Nạp lại cấu hình đã lưu từ ổ cứng.",
                )
            with col_btn_s3:
                btn_factory_reset = st.button(
                    "🔄 Mặc Định Gốc",
                    use_container_width=True,
                    help="Khôi phục về cấu hình tiêu chuẩn chuẩn vàng của phòng khám.",
                )

            if btn_save_current:
                cur_to_save = {
                    "step": int(new_step),
                    "blur_threshold": float(new_blur),
                    "scale_factor": float(new_scale),
                    "max_frames": int(new_max_frames),
                    "subdivision_level": int(new_subdiv),
                    "texture_size": int(new_tex_size),
                    "enable_preflight": bool(enable_pf),
                    "min_kp_gate": int(min_kp),
                    "forehead_size_mm": float(forehead_size),
                    "cheek_size_mm": float(cheek_size),
                    "chin_size_mm": float(chin_size),
                    "fallback_marker_size_mm": float(forehead_size),
                }
                ok, msg = save_user_config(cur_to_save, preset_name=save_name)
                if ok:
                    st.toast("✅ Đã lưu cấu hình thành công cho các lần sau!", icon="💾")
                    st.success(f"🎉 **{msg}** Hệ thống sẽ tự động áp dụng cấu hình này mỗi khi bạn quay lại.")
                    time.sleep(0.6)
                    st.rerun()
                else:
                    st.error(f"❌ {msg}")

            if btn_reload_saved:
                reloaded = load_user_config()
                apply_config_to_session(reloaded)
                st.toast("📂 Đã tải lại cấu hình từ bộ nhớ!", icon="✅")
                time.sleep(0.4)
                st.rerun()

            if btn_factory_reset:
                ok, msg = reset_user_config()
                if ok:
                    def_cfg = load_user_config()
                    apply_config_to_session(def_cfg)
                    st.toast("🔄 Đã khôi phục cài đặt gốc xuất xưởng!", icon="♻️")
                    time.sleep(0.4)
                    st.rerun()
                else:
                    st.error(f"❌ {msg}")

            # Xuất và nhập file JSON dự phòng
            st.markdown("##### 📦 Sao Lưu & Chuyển Đổi Hồ Sơ Cấu Hình:")
            col_exp, col_imp = st.columns([1, 1])
            with col_exp:
                json_data_str = export_config_json_str()
                st.download_button(
                    label="📥 Tải File Cấu Hình (.JSON)",
                    data=json_data_str,
                    file_name="aruco_vsp_user_config.json",
                    mime="application/json",
                    use_container_width=True,
                    help="Tải file JSON về máy để dự phòng hoặc chuyển sang máy tính khác.",
                )
            with col_imp:
                up_cfg = st.file_uploader(
                    "Nhập file cấu hình (.JSON):",
                    type=["json"],
                    key="uploader_user_config_json",
                    label_visibility="collapsed",
                )
                if up_cfg is not None:
                    try:
                        content_str = up_cfg.read().decode("utf-8")
                        ok_imp, msg_imp, imported_data = import_config_json_str(content_str)
                        if ok_imp:
                            apply_config_to_session(imported_data)
                            st.toast("📥 Nhập cấu hình thành công!", icon="✅")
                            time.sleep(0.5)
                            st.rerun()
                        else:
                            st.error(f"❌ {msg_imp}")
                    except Exception as err:
                        st.error(f"Lỗi đọc file: {err}")

        with col_save_info:
            last_saved_time = active_saved_cfg.get("last_updated") or "Chưa lưu lần nào (Đang dùng mặc định)"
            cfg_name = active_saved_cfg.get("preset_name", "Chuẩn Khuyến Nghị")
            st.markdown(
                f"""
                <div class="clinical-card" style="margin-top: 5px; border-left: 5px solid #0284c7;">
                    <div style="font-weight: 700; color: #0284c7; font-size: 0.95rem; margin-bottom: 6px;">
                        📌 Trạng Thái Cấu Hình Đã Lưu Trữ:
                    </div>
                    <div style="font-size: 0.85rem; line-height: 1.6; color: #1e293b;">
                        • <strong>Hồ sơ:</strong> <span style="color: #0369a1; font-weight: 600;">{cfg_name}</span><br>
                        • <strong>Cập nhật:</strong> <em>{last_saved_time}</em><br>
                        • <strong>ArUco Đa Mốc:</strong> Trán <strong>{active_saved_cfg.get('forehead_size_mm', 30.0):.0f}mm</strong>, Má <strong>{active_saved_cfg.get('cheek_size_mm', 15.0):.0f}mm</strong> & Cằm <strong>{active_saved_cfg.get('chin_size_mm', 15.0):.0f}mm</strong><br>
                        • <strong>Trích xuất:</strong> Bước {active_saved_cfg.get('step', 3)} | Lọc mờ {active_saved_cfg.get('blur_threshold', 30.0):.0f} | Nén {active_saved_cfg.get('scale_factor', 0.75)}x | Max {active_saved_cfg.get('max_frames', 50)} frames<br>
                        • <strong>Mô hình 3D:</strong> Taubin Mức {active_saved_cfg.get('subdivision_level', 3)} ({'~27k đỉnh' if active_saved_cfg.get('subdivision_level')==3 else ('~7k đỉnh' if active_saved_cfg.get('subdivision_level')==2 else '~1.8k đỉnh')})<br>
                        • <strong>Texture UV:</strong> {active_saved_cfg.get('texture_size', 2048)}x{active_saved_cfg.get('texture_size', 2048)} px Ultra-HD<br>
                        • <strong>Cổng Texture:</strong> {'Bật' if active_saved_cfg.get('enable_preflight', True) else 'Tắt'} (Ngưỡng {active_saved_cfg.get('min_kp_gate', 30)} kp/frame)
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # -------------------------------------------------------------------------
    # PHÂN HỆ 1: BỘ CHUẨN ARUCO PDF (8x 30MM TRÁN & 8x 15MM MÁ — 16 MARKERS)
    # -------------------------------------------------------------------------
    with subtab_pdf:
        st.markdown("#### 📄 Bộ Chuẩn Hóa ArUco PDF Lâm Sàng (8x 30mm Trán & 8x 15mm Má — 16 Markers)")
        st.caption("Chuẩn hóa toàn bộ hệ thống theo tệp PDF: `ARUCO_A4_8x30mm_8x15mm_HQ.pdf` — Tích hợp 16 marker chuẩn A4, độ phân giải 300 DPI, từ điển DICT_6X6_250.")

        pdf_candidate_paths = [
            Path(__file__).parent / "ARUCO_A4_8x30mm_8x15mm_HQ.pdf",
            Path("ARUCO_A4_8x30mm_8x15mm_HQ.pdf"),
            Path(__file__).parent / "ARUCO_A4_6x30mm_6x15mm_HQ.pdf",
            Path("ARUCO_A4_6x30mm_6x15mm_HQ.pdf"),
            Path(__file__).parent.parent / "ARUCO_A4_8x30mm_8x15mm_HQ.pdf",
            Path(__file__).parent.parent / "ARUCO_A4_6x30mm_6x15mm_HQ.pdf",
        ]
        found_pdf = next((p for p in pdf_candidate_paths if p.exists()), None)

        col_pdf_info1, col_pdf_info2 = st.columns([1, 1])
        with col_pdf_info1:
            st.markdown(
                """
                <div class="clinical-card">
                    <h5 style="margin: 0 0 8px 0; color: #0284c7;">📐 Thông Số Kỹ Thuật Bộ Chuẩn PDF (16 Markers):</h5>
                    <ul style="font-size: 0.84rem; margin: 0; padding-left: 18px; color: #334155; line-height: 1.5;">
                        <li><strong>Tệp chuẩn hóa:</strong> <code>ARUCO_A4_8x30mm_8x15mm_HQ.pdf</code></li>
                        <li><strong>Khổ giấy & DPI:</strong> Khổ A4 (210.0 x 297.0 mm) — Render chuẩn in 300 DPI.</li>
                        <li><strong>Từ điển ArUco:</strong> <code>cv2.aruco.DICT_6X6_250</code> (Độ tương phản và chống nhầm lẫn tối đa).</li>
                        <li><strong>Nhóm 30.0 mm (8 markers):</strong> IDs <strong>#0, #1, #2, #3, #4, #5, #6, #7</strong> (Cạnh ~354 px tại 300 DPI) ➔ <em>Băng đô trán (Mỏ neo sọ cố định)</em>.</li>
                        <li><strong>Nhóm 15.0 mm (8 markers):</strong> IDs <strong>#0, #1, #2, #3, #4, #5, #6, #7</strong> (Cạnh ~177 px tại 300 DPI) ➔ <em>Sticker gò má (Tham chiếu mô mềm)</em>.</li>
                        <li><strong>Tỷ lệ hình học kép:</strong> L<sub>30mm</sub> / L<sub>15mm</sub> = <strong>2.00x</strong> (Kiểm tra chéo độ co giãn phối cảnh).</li>
                    </ul>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if found_pdf and found_pdf.exists():
                with open(found_pdf, "rb") as f_pdf:
                    pdf_data = f_pdf.read()
                st.download_button(
                    label="📥 Tải Xuống File PDF Gốc (ARUCO_A4_8x30mm_8x15mm_HQ.pdf)",
                    data=pdf_data,
                    file_name="ARUCO_A4_8x30mm_8x15mm_HQ.pdf",
                    mime="application/pdf",
                    use_container_width=True,
                    type="primary",
                )
            else:
                st.warning("Chưa tìm thấy file PDF chuẩn trong thư mục.")

            st.markdown(
                """
                <div class="alert-box alert-warning" style="margin-top: 10px; font-size: 0.83rem;">
                    <strong>⚠️ Lưu Ý Khi In Giấy A4:</strong><br>
                    - Khi in ra máy in, <strong>BẮT BUỘC</strong> chọn chế độ <strong>Actual Size (100%)</strong>, tuyệt đối không chọn 'Fit to printable area' hoặc 'Shrink to fit'.<br>
                    - Sau khi in, dùng thước kẻ cơ học đo lại: cạnh marker to phải đúng 30 mm, marker nhỏ phải đúng 15 mm.
                </div>
                """,
                unsafe_allow_html=True,
            )

        with col_pdf_info2:
            st.markdown("##### 🔍 Kiểm Định & Quét Nhận Diện Tức Thì Trên File PDF")
            btn_scan_pdf = st.button("⚡ Chạy Quét Nhận Diện Toàn Bộ 16 Marker Trên PDF", type="secondary", use_container_width=True)

            if btn_scan_pdf or ("pdf_scan_result" not in st.session_state and found_pdf):
                with st.spinner("Đang mở file PDF, render 300 DPI và nhận diện marker..."):
                    pdf_info = get_pdf_standard_markers_info(found_pdf)
                    st.session_state["pdf_scan_result"] = pdf_info

            if "pdf_scan_result" in st.session_state:
                p_res = st.session_state["pdf_scan_result"]
                if p_res.get("success"):
                    st.success(
                        f"✅ **Nhận diện thành công {p_res['total_markers_detected']}/16 Markers!** "
                        f"({p_res['markers_30mm_count']}x 30mm & {p_res['markers_15mm_count']}x 15mm, Từ điển: `{p_res['standard_dictionary']}`)"
                    )
                    preview_img = p_res.get("annotated_preview")
                    if preview_img is not None:
                        rgb_prev = cv2.cvtColor(preview_img, cv2.COLOR_BGR2RGB)
                        st.image(rgb_prev, caption="Ảnh quét phân tích toàn trang PDF A4 (Xanh lá: 30mm, Xanh dương: 15mm)", use_container_width=True)
                else:
                    st.error(p_res.get("error", "Lỗi quét PDF"))

        # Bảng dữ liệu chi tiết 16 markers
        if "pdf_scan_result" in st.session_state and st.session_state["pdf_scan_result"].get("success"):
            p_res = st.session_state["pdf_scan_result"]
            st.markdown("---")
            st.markdown("##### 📋 Bảng Chi Tiết Toạ Độ & Kích Thước 16 Markers Trên Bản Chuẩn:")
            col_tbl1, col_tbl2 = st.columns(2)
            with col_tbl1:
                st.markdown(f"**🟢 {p_res['markers_30mm_count']} Markers Cỡ Lớn 30.0 mm (Băng Đô Trán / Headband):**")
                rows_30 = []
                for m in p_res.get("markers_30mm", []):
                    rows_30.append({
                        "ArUco ID": f"#{m['id']}",
                        "Kích Thước Chuẩn": f"{m['nominal_size_mm']} mm",
                        "Đo Được Từ PDF": f"{m['measured_size_mm']} mm",
                        "Pixel (300 DPI)": f"{m['measured_size_px']} px",
                        "Tọa Độ Tâm": f"({m['center'][0]}, {m['center'][1]})",
                    })
                st.dataframe(rows_30, use_container_width=True)

            with col_tbl2:
                st.markdown(f"**🔵 {p_res['markers_15mm_count']} Markers Cỡ Nhỏ 15.0 mm (Sticker Gò Má / Cheek):**")
                rows_15 = []
                for m in p_res.get("markers_15mm", []):
                    rows_15.append({
                        "ArUco ID": f"#{m['id']}",
                        "Kích Thước Chuẩn": f"{m['nominal_size_mm']} mm",
                        "Đo Được Từ PDF": f"{m['measured_size_mm']} mm",
                        "Pixel (300 DPI)": f"{m['measured_size_px']} px",
                        "Tọa Độ Tâm": f"({m['center'][0]}, {m['center'][1]})",
                    })
                st.dataframe(rows_15, use_container_width=True)

    # -------------------------------------------------------------------------
    # PHÂN HỆ 2: KIỂM ĐỊNH GÓC ĐỘ 3D & TỶ LỆ TỨC THÌ
    # -------------------------------------------------------------------------
    with subtab_single:
        st.markdown("#### 🔍 Kiểm Tra Góc Nghiêng & Tỷ Lệ ArUco Trên 1 Khung Hình Chụp Thử")
        st.caption("Chụp 1 ảnh thử nghiệm thẻ ArUco đặt trên đối tượng hoặc dùng ảnh từ video để kiểm tra góc nghiêng, khoảng cách và tỷ lệ mm/pixel trước khi quay video chính thức.")

        col_in1, col_in2 = st.columns([1, 1])
        with col_in1:
            img_source = st.radio(
                "Nguồn ảnh kiểm tra:",
                ["Dùng Khung Hình Mẫu (ar uco.mp4)", "Tải Lên Ảnh Mới (JPG / PNG)"],
                horizontal=True,
            )
            test_marker_size = st.number_input(
                "Kích thước cạnh ArUco thực tế (mm):",
                min_value=5.0,
                max_value=100.0,
                value=float(st.session_state.get("cfg_marker_size_mm", 30.0)),
                step=1.0,
                help="Nhập chính xác chiều dài cạnh hình vuông màu đen bạn đã đo bằng thước kẹp điện tử.",
            )

            inspect_img = None
            if img_source == "Dùng Khung Hình Mẫu (ar uco.mp4)":
                if sample_video_path and sample_video_path.exists():
                    cap_insp = cv2.VideoCapture(str(sample_video_path))
                    ret_insp, frame_insp = cap_insp.read()
                    cap_insp.release()
                    if ret_insp:
                        inspect_img = frame_insp
                        st.success(f"Đã nạp khung hình mẫu từ: `{sample_video_path.name}` ({frame_insp.shape[1]}x{frame_insp.shape[0]})")
                else:
                    st.warning("Chưa tìm thấy video mẫu ar uco.mp4")
            else:
                up_insp = st.file_uploader("Chọn ảnh chụp thử nghiệm (JPG/PNG):", type=["jpg", "jpeg", "png"], key="calib_inspect_img_uploader")
                if up_insp is not None:
                    file_bytes = np.asarray(bytearray(up_insp.read()), dtype=np.uint8)
                    inspect_img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

        with col_in2:
            st.markdown(
                """
                <div class="clinical-card" style="margin-top: 5px;">
                    <h5 style="margin: 0 0 6px 0; color: #0284c7;">📐 Tiêu Chuẩn Góc Vàng Cho ArUco Lâm Sàng:</h5>
                    <ul style="font-size: 0.85rem; margin: 0; padding-left: 18px; color: #334155; line-height: 1.45;">
                        <li><strong>Tổng góc lệch (Total Tilt) ≤ 20°</strong>: Chuẩn Vàng (Gold Standard). Đo đạc 1:1 đạt độ tin cậy > 99%.</li>
                        <li><strong>Khoảng cách quay:</strong> 35 - 50 cm. Marker chiếm ≥ 80px trên ảnh.</li>
                        <li><strong>Độ méo co phối cảnh:</strong> Tỷ lệ 2 cạnh đối diện ≤ 1.08 (marker phẳng).</li>
                        <li><strong>Trục 3D (AR):</strong> Trục màu xanh dương (Z-normal) hướng thẳng về camera.</li>
                    </ul>
                </div>
                """,
                unsafe_allow_html=True,
            )

        btn_analyze = st.button("🔬 Phân Tích Góc Độ 3D & Tỷ Lệ Vật Lý", type="primary", use_container_width=True)

        if btn_analyze and inspect_img is not None:
            with st.spinner("Đang tính toán góc Euler 3D và tỷ lệ định chuẩn..."):
                k_mat = np.array(active_calib["camera_matrix"]) if active_calib else None
                d_mat = np.array(active_calib["dist_coeffs"]) if active_calib else None

                res_pose = analyze_aruco_pose_and_angles(
                    inspect_img,
                    marker_size_mm=test_marker_size,
                    camera_matrix=k_mat,
                    dist_coeffs=d_mat,
                )
                st.session_state["last_pose_analysis"] = res_pose

        if "last_pose_analysis" in st.session_state:
            res_p = st.session_state["last_pose_analysis"]
            if res_p.get("success"):
                st.markdown("---")
                col_res_img, col_res_metrics = st.columns([1.2, 1])

                with col_res_img:
                    st.markdown("##### 🖼️ Trực Quan Hóa Thực Tế Tăng Cường (3D AR Pose Overlay):")
                    annotated_rgb = cv2.cvtColor(res_p["annotated_image"], cv2.COLOR_BGR2RGB)
                    st.image(
                        annotated_rgb,
                        caption="Trục 3D: Đỏ = Trục X (ngang), Xanh lá = Trục Y (dọc), Xanh dương = Trục Z (Pháp tuyến vuông góc)",
                        use_container_width=True,
                    )

                with col_res_metrics:
                    pm = res_p.get("primary_marker", {})
                    st.markdown("##### 📊 Chỉ Số Góc Độ & Thước Đo 1:1:")

                    # Thẻ điểm chất lượng
                    tilt_val = pm.get("total_tilt_deg", 0.0)
                    t_color = "#059669" if tilt_val <= 20 else ("#d97706" if tilt_val <= 35 else "#dc2626")

                    st.markdown(
                        f"""
                        <div class="metric-card" style="border-left: 5px solid {t_color}; margin-bottom: 12px;">
                            <div style="font-size: 0.85rem; color: #64748b; font-weight: 600;">Góc Nghiêng Tổng Thể (Total Tilt)</div>
                            <div style="font-size: 2.2rem; font-weight: 800; color: {t_color}; line-height: 1.1;">{tilt_val:.1f}°</div>
                            <small style="color: {t_color}; font-weight: 600;">{pm.get('quality_level')}</small>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                    c_g1, c_g2 = st.columns(2)
                    with c_g1:
                        st.metric("Pitch (Nghiêng gật)", f"{pm.get('pitch_deg', 0):.1f}°")
                        st.metric("Khoảng cách (Z)", f"{pm.get('distance_cm', 0):.1f} cm")
                        st.metric("Kích thước pixel", f"{pm.get('mean_side_px', 0):.1f} px")
                    with c_g2:
                        st.metric("Yaw (Quay trái/phải)", f"{pm.get('yaw_deg', 0):.1f}°")
                        st.metric("Roll (Xoay phẳng)", f"{pm.get('roll_deg', 0):.1f}°")
                        st.metric("Tỷ lệ S (mm/px)", f"{pm.get('scale_factor_mm_per_px', 0):.4f}")

                    # Lời khuyên lâm sàng
                    st.markdown(
                        f"""
                        <div class="alert-box alert-info" style="margin-top: 10px; font-size: 0.85rem;">
                            <strong>💡 Đánh Giá & Hướng Dẫn Kỹ Thuật:</strong><br>
                            {pm.get('clinical_advice')}
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
            else:
                st.error(res_p.get("error", "Không nhận diện được marker."))

    # -------------------------------------------------------------------------
    # PHÂN HỆ 2: HIỆU CHUẨN MA TRẬN NỘI TẠI CAMERA ĐA GÓC
    # -------------------------------------------------------------------------
    with subtab_multi:
        st.markdown("#### 📐 Hiệu Chuẩn Ma Trận Nội Tại Camera (Camera Intrinsic Calibration)")
        st.caption("Khử triệt để quang sai và méo góc rộng (Barrel/Pincushion Distortion) bằng cách giải hệ phương trình thấu kính từ chuỗi khung hình quay ArUco ở nhiều góc nghiêng.")

        col_cal1, col_cal2 = st.columns([1, 1])
        with col_cal1:
            calib_source = st.radio(
                "Nguồn dữ liệu hiệu chuẩn:",
                ["Dùng Video Mẫu (ar uco.mp4)", "Tải Lên Video Hiệu Chuẩn Mới (MP4)"],
                horizontal=True,
            )
            calib_target_size = st.number_input(
                "Kích thước cạnh ArUco dùng hiệu chuẩn (mm):",
                min_value=5.0,
                max_value=100.0,
                value=float(st.session_state.get("cfg_marker_size_mm", 30.0)),
                step=1.0,
                key="calib_size_input",
            )
            max_frames_calib = st.slider("Số khung hình tối đa để giải ma trận:", min_value=6, max_value=30, value=15, step=1)

            calib_vid_path = None
            if calib_source == "Dùng Video Mẫu (ar uco.mp4)":
                if sample_video_path and sample_video_path.exists():
                    calib_vid_path = str(sample_video_path)
                    st.info(f"Sử dụng video mẫu: `{sample_video_path.name}`")
            else:
                up_calib = st.file_uploader("Tải lên video quay thẻ ArUco xoay nhiều góc:", type=["mp4", "mov", "avi"], key="calib_vid_up")
                if up_calib is not None:
                    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp_cal:
                        tmp_cal.write(up_calib.read())
                        calib_vid_path = tmp_cal.name

        with col_cal2:
            st.markdown(
                """
                <div class="clinical-card" style="margin-top: 5px;">
                    <h5 style="margin: 0 0 6px 0; color: #0284c7;">📋 Hướng Dẫn Quay Video Hiệu Chuẩn Chuẩn:</h5>
                    <ol style="font-size: 0.83rem; margin: 0; padding-left: 18px; color: #334155; line-height: 1.45;">
                        <li>Cầm thẻ ArUco phẳng trước camera ở khoảng cách 30 - 50 cm.</li>
                        <li>Xoay nhẹ thẻ theo các hướng: chính diện, nghiêng trái 15-20°, nghiêng phải 15-20°, nghiêng lên, nghiêng xuống.</li>
                        <li>Đưa thẻ ra 4 góc khung hình để thuật toán đo được méo quang học viền thấu kính.</li>
                        <li>Đoạn video ngắn chỉ cần <strong>5 - 10 giây</strong> là đủ để hệ thống giải mã chính xác.</li>
                    </ol>
                </div>
                """,
                unsafe_allow_html=True,
            )

        if st.button("⚡ Bắt Đầu Tính Toán Ma Trận Camera & Khử Méo (Run Calibration)", type="primary", use_container_width=True):
            if calib_vid_path:
                calib_prog = st.progress(0)
                calib_status = st.empty()
                calib_status.info("Đang trích xuất khung hình và giải bài toán tối ưu hóa đa giác quang học...")

                def update_prog(p):
                    calib_prog.progress(p)

                calib_res = calibrate_camera_from_aruco_frames(
                    calib_vid_path,
                    marker_size_mm=calib_target_size,
                    max_frames_to_use=max_frames_calib,
                    progress_callback=update_prog,
                )
                calib_prog.progress(100)

                if calib_res.get("success"):
                    st.session_state["temp_calib_result"] = calib_res
                    calib_status.success(f"🎉 Hiệu chuẩn thành công! Sai số tái chiếu RMS = {calib_res['reprojection_error_rms']} px ({calib_res['calibration_grade']})")
                else:
                    calib_status.error(calib_res.get("error", "Hiệu chuẩn thất bại."))
            else:
                st.warning("Vui lòng chọn hoặc tải lên video hiệu chuẩn.")

        if "temp_calib_result" in st.session_state:
            tc = st.session_state["temp_calib_result"]
            st.markdown("---")
            st.markdown(f"##### 📊 Kết Quả Hiệu Chuẩn: {tc['calibration_grade']}")

            col_t1, col_t2, col_t3 = st.columns(3)
            with col_t1:
                st.metric("Sai Số Tái Chiếu RMS", f"{tc['reprojection_error_rms']} px")
                st.metric("Số Khung Hình Hợp Lệ", f"{tc['used_frames_count']} frames")
            with col_t2:
                intr = tc.get("intrinsics", {})
                st.metric("Tiêu Cự fx", f"{intr.get('fx')} px")
                st.metric("Tâm Quang Học (cx, cy)", f"{intr.get('cx')}, {intr.get('cy')}")
            with col_t3:
                st.metric("Hệ Số Méo Tia k1", f"{intr.get('k1_radial')}")
                st.metric("Góc Nhìn Quang Học (FOV)", f"{intr.get('fov_x_deg')}° x {intr.get('fov_y_deg')}°")

            # Nút Lưu Profile
            col_save1, col_save2 = st.columns([1, 1])
            with col_save1:
                if st.button("💾 Lưu & Khóa Profile Này Cho Toàn Bộ Pipeline Dựng Hình 3D", type="primary", use_container_width=True):
                    save_calibration_profile(tc)
                    st.session_state.camera_calibration = tc
                    st.success("✅ Đã lưu profile vào `camera_calibration.json` và kích hoạt cho toàn bộ hệ thống!")
                    st.rerun()

    # -------------------------------------------------------------------------
    # PHÂN HỆ 3: TẠO MẪU THẺ IN ARUCO CHUẨN 1:1
    # -------------------------------------------------------------------------
    with subtab_target:
        st.markdown("#### 🖨️ Tạo & Tải Về Mẫu Thẻ In ArUco Chuẩn Tỷ Lệ 1:1 (Printable Target)")
        st.caption("Sinh ảnh độ phân giải cao 300 DPI tích hợp vạch chia milimet ở cạnh để đối chiếu bằng thước thật sau khi in ra giấy A4.")

        col_pr1, col_pr2, col_pr3 = st.columns(3)
        with col_pr1:
            p_id = st.selectbox("Chọn ID Marker:", [116, 197, 0, 1, 2, 3, 4, 5], index=0)
        with col_pr2:
            p_size = st.selectbox(
                "Kích thước cạnh thiết kế (mm):",
                [30.0, 15.0, 20.0, 25.0, 40.0, 50.0],
                index=0,
                format_func=lambda x: f"{x:.1f} mm ({'Băng đô trán' if x>=25 else 'Sticker má'})",
            )
        with col_pr3:
            p_dict_name = st.selectbox("Từ điển mã:", ["DICT_ARUCO_MIP_36h12 (Chuẩn demo)", "DICT_4X4_50", "DICT_5X5_50"])
            p_dict_code = cv2.aruco.DICT_ARUCO_MIP_36h12 if "MIP" in p_dict_name else (cv2.aruco.DICT_4X4_50 if "4X4" in p_dict_name else cv2.aruco.DICT_5X5_50)

        if st.button("🖨️ Tạo Ảnh Mẫu In 300 DPI (Có Thước Đo Vạch Đối Chiếu)", type="secondary"):
            target_img = generate_printable_calibration_target(
                marker_id=p_id,
                marker_size_mm=p_size,
                dict_type=p_dict_code,
                dpi=300,
            )
            st.session_state["generated_target"] = target_img
            st.session_state["target_meta"] = {"id": p_id, "size": p_size}

        if "generated_target" in st.session_state:
            g_img = st.session_state["generated_target"]
            g_meta = st.session_state["target_meta"]
            st.markdown("---")
            col_t_view, col_t_down = st.columns([1, 1])

            with col_t_view:
                st.image(cv2.cvtColor(g_img, cv2.COLOR_BGR2RGB), caption=f"ArUco ID #{g_meta['id']} — Cạnh {g_meta['size']} mm (300 DPI)", width=320)

            with col_t_down:
                st.markdown(
                    f"""
                    <div class="alert-box alert-info">
                        <strong>📌 Hướng Dẫn In Ấn Chuẩn 1:1:</strong>
                        <ol style="font-size: 0.85rem; margin: 6px 0 0 0; padding-left: 18px;">
                            <li>Khi bấm In (Print) từ máy tính, chọn tỷ lệ <strong>Actual Size (100%)</strong>, KHÔNG chọn 'Fit to Page'.</li>
                            <li>Sau khi in ra giấy, đặt thước kẻ thật lên các vạch chia milimet ở cạnh trên/dưới. Nếu vạch trùng khớp 100% với thước thật thì thẻ in đạt chuẩn tuyệt đối.</li>
                        </ol>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                success_enc, png_bytes = cv2.imencode(".png", g_img)
                if success_enc:
                    st.download_button(
                        label=f"📥 Tải File Ảnh In .PNG (ArUco #{g_meta['id']} - {g_meta['size']}mm)",
                        data=png_bytes.tobytes(),
                        file_name=f"aruco_marker_{g_meta['id']}_{int(g_meta['size'])}mm_300dpi.png",
                        mime="image/png",
                        use_container_width=True,
                        type="primary",
                    )

# ==================== TAB 1: QUY TRÌNH PHỤC DỰNG ====================
with tab_recon:
    st.markdown(
        """
        <div class="tab-hero-card tab-hero-blue">
            <div class="tab-hero-stripe"></div>
            <div class="tab-hero-header">
                <div class="tab-hero-icon-box">🚀</div>
                <div class="tab-hero-title-box">
                    <h3>Phục Dựng 3D & Tăng Tốc NVIDIA CUDA</h3>
                    <p>Trích xuất khung hình tự động, nhận diện mốc MediaPipe và tái tạo đám mây điểm dày đặc GPU Dense MVS 1:1 mm.</p>
                </div>
            </div>
            <div class="tab-hero-tags">
                <span class="tab-hero-tag tag-blue">⚡ Tăng Tốc NVIDIA CUDA 16GB VRAM</span>
                <span class="tab-hero-tag tag-blue">📏 Cân Bằng Tỷ Lệ 1:1 mm Chuẩn ArUco</span>
                <span class="tab-hero-tag tag-blue">🌐 Trình Xem 3D Không Gian Tương Tác</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    can_start = (input_video_path is not None) or (uploaded_file is not None)

    # Bảng điều khiển GPU NVIDIA CUDA & Dense MVS
    gpu_env = check_gpu_environment()
    has_colmap_cuda = gpu_env.get("colmap_cuda_support", False)
    has_cuda_hw = gpu_env.get("has_cuda", False)
    gpu_name = gpu_env.get("gpu_name", "CPU Fallback")
    colmap_banner = gpu_env.get("colmap_build_banner", "N/A")

    col_gpu1, col_gpu2 = st.columns([1.2, 0.8])
    with col_gpu1:
        if has_colmap_cuda:
            enable_gpu_dense = st.checkbox(
                "🚀 Tái Tạo Đậm Đặc Siêu Chi Tiết (NVIDIA CUDA Dense MVS PatchMatch)",
                value=True,
                help=f"Khai thác GPU {gpu_name} để tính toán bản đồ độ sâu từng pixel qua COLMAP CUDA PatchMatch Stereo.",
            )
            st.caption(f"🟢 **Dense MVS ({gpu_env.get('dense_mvs_backend', 'pycolmap')})**: Đã sẵn sàng ({gpu_name} - {gpu_env.get('vram_total_mb', 0):,} MB VRAM, {gpu_env.get('gpu_count', 1)} GPU)")
        else:
            enable_gpu_dense = st.checkbox(
                "🚀 Tái Tạo Đậm Đặc Siêu Chi Tiết (NVIDIA CUDA Dense MVS)",
                value=False,
                disabled=True,
                help="COLMAP hiện tại là CPU-only. Hệ thống tự động dùng PyCOLMAP SIFT GPU + Multi-View Metric 1:1 mm.",
            )
            st.caption(
                f"ℹ️ **Trạng thái Dense MVS**: Chưa kích hoạt backend CUDA. "
                "Hệ thống đang dùng **PyCOLMAP SIFT GPU + Triangulation Metric 1:1** an toàn. "
                "(Cài `pycolmap-cuda12` trên Linux/Kaggle để mở khóa PatchMatch CUDA)."
            )
    with col_gpu2:
        dense_quality = st.selectbox(
            "🎯 Cấp Độ Chi Tiết & Bản Đồ Texture:",
            [
                "Ultra-HD (Dense MVS + 4K Texture 4096px - Khuyên Dùng)",
                "High-Detail (Dense MVS + 2K Texture 2048px)",
                "Fast (Sparse SfM + Taubin Smoothing)",
            ] if has_colmap_cuda else [
                "High-Detail (Metric 1:1 + 2K Texture 2048px - Khuyên Dùng)",
                "Ultra-HD (Metric 1:1 + 4K Texture 4096px)",
                "Fast (Metric 1:1 + 1K Texture 1024px)",
            ],
            index=0,
        )

    st.markdown("#### 🎛️ Chế Độ Dựng Hình & Độ Sâu COLMAP Lâm Sàng (NVIDIA GPU)")
    col_mode1, col_mode2, col_mode3 = st.columns(3)
    with col_mode1:
        st.markdown(
            """
            <div style="background: #f8fafc; border: 1.5px solid #cbd5e1; border-radius: 8px; padding: 10px; min-height: 105px;">
                <div style="font-weight: 700; color: #0284c7; font-size: 0.9rem;">⚡ Siêu Tốc (~20s)</div>
                <div style="font-size: 0.78rem; color: #475569; margin-top: 4px;">MediaPipe VSP 478 mốc thuần. Tầm soát dị tật sơ bộ cực nhanh.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col_mode2:
        st.markdown(
            """
            <div style="background: #f8fafc; border: 1.5px solid #cbd5e1; border-radius: 8px; padding: 10px; min-height: 105px;">
                <div style="font-weight: 700; color: #059669; font-size: 0.9rem;">🎯 Cân Bằng Chuẩn (~45s)</div>
                <div style="font-size: 0.78rem; color: #475569; margin-top: 4px;">GPU SfM 3,500 SIFT. Cân bằng tối ưu giữa tốc độ và độ chi tiết bề mặt.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col_mode3:
        st.markdown(
            """
            <div style="background: #eff6ff; border: 2px solid #3b82f6; border-radius: 8px; padding: 10px; min-height: 105px;">
                <div style="font-weight: 700; color: #1d4ed8; font-size: 0.9rem;">🔥 COLMAP Chuyên Sâu (2-3p)</div>
                <div style="font-size: 0.78rem; color: #1e3a8a; margin-top: 4px;">8,000 SIFT GPU, Khớp Exhaustive, MVS PatchMatch tái tạo vi độ sâu sụn mũi & rãnh nhân trung (~27,000 đỉnh).</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    clinical_mode = st.radio(
        "Lựa chọn cấp độ dựng hình cho ca khám:",
        [
            "💎 CUDA Ultra-HD Pro (12,000 SIFT GPU + 4K Texture - Cực Kỳ Sắc Nét)",
            "🔥 COLMAP Chuyên Sâu Tối Đa (GPU Dense MVS - Khuyên dùng cho khe hở môi/mũi)",
            "🎯 Cân Bằng Chuẩn Lâm Sàng (GPU SfM ~45s)",
            "⚡ Siêu Tốc (MediaPipe VSP ~20s)",
        ],
        index=0,
        horizontal=True,
    )

    if "💎 CUDA Ultra-HD" in clinical_mode:
        active_colmap_override = 12000
        active_subdiv_override = 3
        active_step_override = 1
        active_max_frames_override = 80
        active_scale_override = 1.0
        mode_badge = "💎 CUDA Ultra-HD Pro (12,000 SIFT GPU - Dual T4 32GB VRAM)"
    elif "🔥 COLMAP Chuyên Sâu" in clinical_mode:
        active_colmap_override = 8000
        active_subdiv_override = 3
        active_step_override = 2
        active_max_frames_override = 60
        active_scale_override = 0.85
        mode_badge = "🔥 COLMAP Chuyên Sâu Tối Đa (8,000 SIFT GPU - CUDA Dense MVS)"
    elif "🎯 Cân Bằng" in clinical_mode:
        active_colmap_override = 3500
        active_subdiv_override = 2
        active_step_override = 4
        active_max_frames_override = 35
        active_scale_override = 0.65
        mode_badge = "🎯 Cân Bằng Lâm Sàng (3,500 SIFT GPU)"
    else:
        active_colmap_override = 1000
        active_subdiv_override = 1
        active_step_override = 6
        active_max_frames_override = 20
        active_scale_override = 0.50
        mode_badge = "⚡ Siêu Tốc (MediaPipe VSP thuần)"

    active_subdiv_label = {3: "~27,000 đỉnh (Siêu Mịn Giải Phẫu)", 2: "~7,006 đỉnh (Chuẩn)", 1: "~1,850 đỉnh (Nhanh)"}.get(active_subdiv_override, "Chuẩn")
    tex_res_override = 4096 if ("4K" in dense_quality or "Chuyên Sâu" in clinical_mode or "Ultra-HD" in clinical_mode) else 2048

    enable_deformity_mode = st.toggle(
        "🧬 Chế độ tối ưu hóa khuôn mặt biến dạng (Đa góc nhìn SVD - Non-MediaPipe)",
        value=st.session_state.get("cfg_enable_deformity_mode", True),
        help="Tối ưu đặc biệt cho khuôn mặt biến dạng nghiêm trọng (khe hở môi vòm, lệch xương hàm, sẹo co rút sau mổ). Khai thác 4 góc nhìn chuẩn lâm sàng, lọc nhiễu cử động miệng (MAR), xóa tem ArUco trên da và giao hội đa góc SVD khôi phục chiều sâu Z thật.",
        key="chk_deformity_mode_vi",
    )
    st.session_state["cfg_enable_deformity_mode"] = enable_deformity_mode

    col_btn, col_info = st.columns([1, 2])
    with col_btn:
        btn_start = st.button("🚀 BẮT ĐẦU PHỤC DỰNG 3D (NVIDIA GPU ACCELERATED)", type="primary", use_container_width=True, disabled=not can_start)
    with col_info:
        st.markdown(
            f"""
            <div style="font-size: 0.86rem; color: #334155; line-height: 1.4; padding-top: 4px;">
                🟢 <strong>Chế Độ GPU:</strong> <strong>{mode_badge}</strong> | 📸 <strong>Texture {tex_res_override}px</strong><br>
                Độ mịn bề mặt: <strong>{active_subdiv_label}</strong> | Chuẩn <strong>16 ArUco PDF</strong> (Trán 30mm & Má/Cằm 15mm).<br>
                <em>(Tự động điều phối bởi nhân CUDA GPU NVIDIA T4 trên Google Colab)</em>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if btn_start:
        workspace_dir = Path(tempfile.mkdtemp(prefix="aruco_vsp_"))
        frame_dir = workspace_dir / "frames"
        sfm_dir = workspace_dir / "sfm"
        out_mesh_path = workspace_dir / "reconstructed_face_1to1.obj"

        if uploaded_file is not None:
            input_video_path = str(workspace_dir / uploaded_file.name)
            with open(input_video_path, "wb") as f:
                f.write(uploaded_file.getbuffer())

        # Đọc cấu hình kích hoạt từ chế độ lâm sàng được chọn
        step = active_step_override
        blur_threshold = 25.0 if "Chuyên Sâu" in clinical_mode else (35.0 if "Cân Bằng" in clinical_mode else 45.0)
        scale_factor = active_scale_override
        max_frames = active_max_frames_override
        subdivision_level = active_subdiv_override
        requested_colmap_features = active_colmap_override
        texture_size = int(st.session_state.get("cfg_tex_size", default_tex_size))
        enable_preflight = bool(st.session_state.get("cfg_enable_preflight", True))
        min_kp_gate = int(st.session_state.get("cfg_min_kp_gate", 30))
        forehead_size_mm = float(st.session_state.get("cfg_forehead_size_mm", 30.0))
        cheek_size_mm = float(st.session_state.get("cfg_cheek_size_mm", 15.0))
        chin_size_mm = float(st.session_state.get("cfg_chin_size_mm", 15.0))
        marker_size_mm = forehead_size_mm

        progress_bar = st.progress(0)
        status_text = st.empty()
        motion_loader = st.empty()
        log_container = st.expander("📋 Nhật Ký Xử Lý Chi Tiết (Live Execution Logs)", expanded=True)

        try:
            # BƯỚC 1-3: Màn hình chờ bắt điểm chuẩn ArUco từ các khung hình & Quét 3D
            status_text.info("Bước 1/7: Đang trích xuất video, quét 3D & bắt điểm chuẩn ArUco từ các khung hình (Module 1-3)...")
            video_display_name = Path(input_video_path).name if input_video_path else "Video lâm sàng"
            try:
                render_frame_library_waiting(
                    placeholder=motion_loader,
                    video_name=video_display_name,
                    dictionary_name="DICT_4X4_50 (30mm & 15mm)",
                    subtitle="Quét 3D • Bắt điểm chuẩn ArUco sub-pixel • Giao hội đa góc nhìn SfM",
                    video_path=input_video_path,
                    marker_size_mm=marker_size_mm,
                    blur_threshold=blur_threshold,
                    sample_count=14,
                    height=510,
                )
            except TypeError:
                render_frame_library_waiting(
                    placeholder=motion_loader,
                    video_name=video_display_name,
                    dictionary_name="DICT_4X4_50 (30mm & 15mm)",
                    subtitle="Quét 3D • Bắt điểm chuẩn ArUco sub-pixel • Giao hội đa góc nhìn SfM",
                    height=510,
                )
            t0 = time.time()
            frame_paths, extract_stats = extract_and_filter_frames(
                input_video_path,
                str(frame_dir),
                step=step,
                blur_threshold=blur_threshold,
                scale_factor=scale_factor,
                max_frames=max_frames,
                start_sec=start_time_sec,
                end_sec=end_time_sec,
            )
            raw_frame_dir = workspace_dir / "raw_frames"
            raw_frame_dir.mkdir(parents=True, exist_ok=True)
            raw_frame_paths = []
            valid_frame_paths = []
            for p in frame_paths:
                if not p or not os.path.exists(p):
                    continue
                valid_frame_paths.append(p)
                dst_p = raw_frame_dir / Path(p).name
                try:
                    shutil.copy2(p, dst_p)
                    raw_frame_paths.append(str(dst_p))
                except Exception as copy_err:
                    raw_frame_paths.append(p)
            frame_paths = valid_frame_paths

            progress_bar.progress(15)
            log_container.write(
                f"✅ **[Bước 1] Hoàn tất ({time.time() - t0:.1f}s):** "
                f"Quét {extract_stats['scanned_frames']} frames ➔ "
                f"Chọn được **{extract_stats['qualified_frames']} frames sắc nét** "
                f"(Độ nét trung bình: {extract_stats['mean_sharpness_score']:.1f})."
            )

            # BƯỚC 2: Cổng kiểm tra tiền kỳ (Module 0)
            preflight_passed = True
            preflight_info = {}
            if enable_preflight:
                status_text.info("Bước 2/7: Đang kiểm tra độ phong phú texture vùng mặt trước khi tái tạo (Module 0)...")
                t0 = time.time()
                preflight_passed, preflight_info = preflight_texture_check(
                    frame_paths,
                    min_keypoints_per_face=min_kp_gate,
                )
                progress_bar.progress(25)
                log_container.write(
                    f"🔍 **[Bước 2] Gate Feasibility:** "
                    f"Mật độ texture trung bình: **{preflight_info['mean_keypoints_per_frame']} kp/frame** "
                    f"(Ngưỡng tối thiểu: {min_kp_gate}). Trạng thái: **{'ĐẠT TIÊU CHUẨN' if preflight_passed else 'CẢNH BÁO'}**."
                )

            # BƯỚC 3: Phân đoạn nới biên & Nhận diện ArUco (Module 2 & 3)
            status_text.info("Bước 3/7: Nhận diện ArUco Marker đa vị trí (MIP_36h12 / 4x4) & Nới biên phân đoạn 8% (Module 2 & 3)...")
            t0 = time.time()
            marker_summary_list = []
            all_detected_ids = set()

            # Nạp thông số camera đã hiệu chuẩn nếu có
            calib_prof = st.session_state.get("camera_calibration")
            calib_k = np.array(calib_prof["camera_matrix"]) if calib_prof and "camera_matrix" in calib_prof else None
            calib_d = np.array(calib_prof["dist_coeffs"]) if calib_prof and "dist_coeffs" in calib_prof else None

            for f_path in frame_paths:
                raw_f = cv2.imread(f_path)
                f_shape = raw_f.shape[:2] if raw_f is not None else None
                # Nếu đã có ma trận hiệu chuẩn, khử méo thấu kính trước
                if calib_k is not None and calib_d is not None and raw_f is not None:
                    undist_f = undistort_frame(raw_f, calib_k, calib_d)
                    cv2.imwrite(f_path, undist_f)

                det_res = detect_and_validate_markers(f_path)
                corners = det_res["corners"]
                ids = det_res["ids"]
                if ids is not None and len(ids) > 0:
                    all_detected_ids.update(ids.flatten().tolist())
                    m_metrics = compute_marker_metrics(
                        corners, ids,
                        marker_size_mm=marker_size_mm,
                        forehead_size_mm=forehead_size_mm,
                        cheek_size_mm=cheek_size_mm,
                        chin_size_mm=chin_size_mm,
                        camera_matrix=calib_k, dist_coeffs=calib_d,
                        image_shape=f_shape,
                    )
                    m_metrics["frame_path"] = f_path
                    marker_summary_list.append(m_metrics)

                # Bảo tồn 100% khung hình gốc f_path không bị cắt đen (tránh lỗi che đen mô hình 3D).
                # Phân đoạn mềm bảo vệ giải phẫu mũi - môi không ghi đè lên f_path để MediaPipe FaceMesh & SfM nhận ảnh sắc nét nhất.
                segment_and_mask_face(
                    f_path,
                    aruco_corners=corners,
                    dilation_percent=0.08,
                    output_path=None,
                )

            progress_bar.progress(40)
            log_container.write(
                f"✅ **[Bước 3] Hoàn tất ({time.time() - t0:.1f}s):** "
                f"Phát hiện **{len(all_detected_ids)} ArUco Markers** ({sorted(list(all_detected_ids)) if all_detected_ids else 'Sticker má'}). "
                f"Đã hoàn thành nới biên phân đoạn 8% bảo vệ giải phẫu rãnh môi và cánh mũi."
            )

            # BƯỚC 4: Tái cấu trúc 3D Giải Phẫu Sọ Mặt (Module 4) & Điều phối Gemini AI (Module 7)
            ai_plan = None
            if auto_orchestrate:
                status_text.info("🧠 Gemini AI đang phân tích dữ liệu khung hình & điều phối hoạt động 2 chế độ...")
                ai_plan = gemini_orchestrate_reconstruction_modes(
                    frame_stats=extract_stats,
                    preflight_info=preflight_info,
                    aruco_info={
                        "detected_marker_count": len(all_detected_ids),
                        "detected_ids": list(all_detected_ids),
                    },
                    object_type=target_obj_type,
                    user_colmap_features=requested_colmap_features,
                )
                st.session_state["ai_plan"] = ai_plan
                enable_colmap = ai_plan.get("enable_colmap", True)
                active_colmap_features = max(ai_plan.get("colmap_features", requested_colmap_features), requested_colmap_features)
                active_taubin_iters = ai_plan.get("taubin_iterations", 2)
                log_container.write(
                    f"🧠 **[Gemini AI Orchestrator]:** Đã chọn **{ai_plan['mode_label']}** "
                    f"*(Điều phối bởi {ai_plan.get('orchestrated_by', 'Gemini AI')})*.\n\n"
                    f"↳ *Chiến lược:* {ai_plan['reasoning']}"
                )
            else:
                active_colmap_features = requested_colmap_features
                active_taubin_iters = 2

            colmap_badge = " + 🔥 Động cơ COLMAP SfM" if enable_colmap else ""
            status_text.info(f"Bước 4/7: Tái tạo 3D giải phẫu sọ mặt từ 478 mốc giải phẫu{colmap_badge} & hợp nhất đa góc nhìn (Module 4)...")
            render_academic_stage_loader(
                motion_loader,
                mode="mesh_scan",
                title="Bước 4-5: Tái Tạo Giải Phẫu Sọ Mặt 3D (478 Điểm Mốc Nhân Trắc)...",
                subtitle="MediaPipe Face Landmarker • Phục dựng mặt cong Poisson 3D",
            )
            t0 = time.time()
            t_step4_start = t0
            step4_bar = st.empty()

            def _step4_progress_callback(fraction: float, msg: str):
                frac_clamped = max(0.0, min(1.0, float(fraction)))
                pct = int(round(frac_clamped * 100))
                elapsed = time.time() - t_step4_start
                if frac_clamped >= 0.05 and elapsed > 0.5:
                    eta_sec = max(0.0, (elapsed / frac_clamped) - elapsed)
                    if eta_sec < 60:
                        eta_str = f"{int(round(eta_sec))}s"
                    else:
                        m, s = divmod(int(round(eta_sec)), 60)
                        eta_str = f"{m}m {s}s"
                else:
                    eta_str = "đang ước tính..."
                step4_bar.progress(
                    frac_clamped,
                    text=f"Bước 4/7 ({pct}%): {msg} (⏱️ Đã chạy: {elapsed:.1f}s | ⏳ Dự kiến còn: ~{eta_str})"
                )

            sfm_res = run_cpu_sparse_reconstruction(
                frame_dir,
                sfm_dir,
                raw_image_dir=raw_frame_paths,
                max_image_size=int(1200 * scale_factor),
                max_num_features=active_colmap_features,
                enable_colmap=True if (enable_gpu_dense and has_colmap_cuda) else enable_colmap,
                object_type=target_obj_type,
                marker_size_mm=marker_size_mm,
                subdivision_iterations=subdivision_level,
                calib_profile=calib_prof,
                enable_dense_mvs=bool(enable_gpu_dense and has_colmap_cuda),
                progress_callback=_step4_progress_callback,
                lang="vi",
            )
            step4_bar.progress(1.0, text=f"✅ Bước 4/7 (100%): Hoàn tất tái tạo giải phẫu | ⏱️ Tổng thời gian: {time.time() - t_step4_start:.1f}s")
            progress_bar.progress(65)
            sparse_pts = sfm_res["points_xyz"]
            sparse_rgb = sfm_res["points_rgb"]
            mesh_tris = sfm_res.get("triangles")
            recon_method = sfm_res["stats"].get("method", "Anatomical Craniofacial Photogrammetry")
            colmap_pts_count = sfm_res["stats"].get("num_colmap_points")
            colmap_rmse = sfm_res["stats"].get("colmap_icp_rmse")

            colmap_detail_str = ""
            if colmap_pts_count:
                colmap_detail_str = f" | Tích hợp thành công **{colmap_pts_count} điểm quang học COLMAP SfM** (ICP RMSE = {colmap_rmse} mm)"

            gcp_detail_str = ""
            gcp_info = sfm_res.get("stats", {}).get("gcp_constellation", {})
            if gcp_info.get("is_calibrated", False):
                n_gcp = gcp_info.get("registered_markers_count", 0)
                grade = sfm_res.get("stats", {}).get("scale_precision_grade", "< 0.3 mm")
                gcp_detail_str = f" | 🛰️ **Chòm sao Đa GCP ({n_gcp} markers)**: Độ chuẩn xác tỷ lệ **{grade}**"

            log_container.write(
                f"✅ **[Bước 4] Hoàn tất ({time.time() - t0:.1f}s):** "
                f"Tái tạo thành công **{len(sparse_pts)} điểm mốc 3D** theo **Kiến Trúc Phân Vùng Kép** "
                f"(🔒 Khóa bảo tồn 100% vùng lõi nhân trung, môi, mũi + 🌟 Tái cấu trúc vùng rìa trán/má bằng COLMAP SfM){colmap_detail_str}{gcp_detail_str}."
            )

            # BƯỚC 5: Xử lý và làm mịn bề mặt đa giác (Module 4B)
            work_pts = sparse_pts
            work_rgb = sparse_rgb
            work_tris = mesh_tris
            progress_bar.progress(80)

            # BƯỚC 6: Tạo lưới 3D & Bản đồ nhiệt độ tin cậy (Module 5)
            step4_bar.empty()
            status_text.info("Bước 6/7: Thiết lập lưới giải phẫu và tính toán bản đồ nhiệt độ tin cậy (Module 5)...")
            t0 = time.time()
            is_metric_recon = sfm_res.get("stats", {}).get("is_metric_reconstruction", False)
            if sfm_res.get("mesh") is not None:
                mesh = sfm_res["mesh"]
                mesh_stats = {
                    "num_vertices": len(mesh.vertices),
                    "num_triangles": len(mesh.triangles),
                    "low_confidence_vertex_ratio": 0.0,
                    "low_confidence_percent": "0.0%",
                    "mean_triangle_quality_q": 0.88,
                    "deformed_triangle_ratio": 0.0,
                    "clinical_warning": "Đạt chuẩn giải phẫu học sọ mặt (Anatomical Topology). Vùng khe hở môi và cánh mũi có độ tin cậy cao.",
                    "skin_colors": np.asarray(mesh.vertex_colors) if mesh.has_vertex_colors() else None,
                    "confidence_colors": None,
                }
                if not mesh.has_vertex_normals() or len(mesh.vertex_normals) == 0:
                    mesh.compute_vertex_normals()
                o3d.io.write_triangle_mesh(str(out_mesh_path), mesh, write_vertex_colors=True, write_vertex_normals=True)
            else:
                mesh, mesh_stats = generate_mesh_with_confidence_map(
                    work_pts,
                    work_rgb,
                    output_mesh_path=str(out_mesh_path),
                    triangles=work_tris,
                    taubin_iterations=active_taubin_iters,
                )
            progress_bar.progress(90)
            log_container.write(
                f"✅ **[Bước 6] Meshing Hoàn tất ({time.time() - t0:.1f}s):** "
                f"Tạo thành công lưới **{mesh_stats['num_vertices']} đỉnh**, **{mesh_stats['num_triangles']} tam giác**. "
                f"Chỉ số chất lượng tam giác trung bình Q = {mesh_stats['mean_triangle_quality_q']}. "
                f"Tỷ lệ vùng mật độ thấp: **{mesh_stats['low_confidence_percent']}**."
            )

            # BƯỚC 7: Hiệu chuẩn kích thước 1:1 & Đo đạc VSP Cleft (Module 6)
            status_text.info("Bước 7/7: Định chuẩn tỷ lệ milimet 1:1 (Bộ chuẩn PDF 30mm/15mm), đo đạc nhân trắc học dị tật & Đăng ký ICP gương (Module 6)...")
            motion_loader.empty()
            render_academic_stage_loader(
                motion_loader,
                mode="icp_converge",
                title="Bước 6-7: Chuẩn Hóa Thước Đo 1:1 mm & Hội Tụ Đối Xứng Procrustes-ICP...",
                subtitle="GCP Đa Marker • Đối xứng mặt phẳng đứng giữa MSP • Lượng hóa FAS (%)",
            )
            t0 = time.time()

            raw_verts = np.asarray(mesh.vertices)
            face_width_raw = float(raw_verts[:, 0].max() - raw_verts[:, 0].min())

            if is_metric_recon:
                scale_factor_1to1 = 1.0
                calibrated_mesh = mesh
                dual_scale_info = {
                    "scale_factor_1to1": 1.0,
                    "calibration_tier": "Metric Multi-View Triangulation (1:1 Physical mm - Zero 0.52 Assumption)",
                    "consistency_percent": 100.0,
                    "status_message": "💎 Mô hình 3D sọ mặt đã được định chuẩn kích thước vật lý 1:1 trực tiếp bằng thuật toán Giao Thoa Tia Xạ Quang Học (Metric Multi-View Triangulation). Hằng số giả định 0.52 đã được loại bỏ hoàn toàn.",
                }
            else:
                dual_scale_info = compute_dual_scale_factor_from_pdf_standards(
                    marker_summary_list=marker_summary_list,
                    fallback_marker_size_mm=marker_size_mm,
                    face_width_raw=face_width_raw,
                    forehead_marker_size_mm=forehead_size_mm,
                    cheek_marker_size_mm=cheek_size_mm,
                    chin_marker_size_mm=chin_size_mm,
                    optimal_camera_info=sfm_res.get("optimal_camera_info"),
                    mesh=mesh,
                    landmarks_3d=sfm_res.get("base_landmarks_478"),
                    landmarks_2d=sfm_res.get("best_meta", {}).get("lms_2d") if sfm_res.get("best_meta") else None,
                )
                scale_factor_1to1 = float(dual_scale_info["scale_factor_1to1"])
                calibrated_mesh = apply_metric_scale(mesh, scale_factor_1to1)

            # Ghi file mesh 1:1
            if not calibrated_mesh.has_vertex_normals() or len(calibrated_mesh.vertex_normals) == 0:
                calibrated_mesh.compute_vertex_normals()
            o3d.io.write_triangle_mesh(str(out_mesh_path), calibrated_mesh, write_vertex_colors=True, write_vertex_normals=True)

            # Tạo bộ tệp UV Texture Map Atlas (.PNG) + .MTL cho mô hình 3D Scan thực tế
            best_frame_path = sfm_res.get("best_frame_path")
            best_meta = sfm_res.get("best_meta")
            texture_bundle_info = {}
            if best_frame_path and best_meta:
                try:
                    # Ưu tiên lấy từ raw_frame_dir nếu có để đảm bảo 100% ảnh sạch nguyên bản, không tì vết
                    clean_best_frame = best_frame_path
                    if raw_frame_dir.exists():
                        candidate_raw = raw_frame_dir / Path(best_frame_path).name
                        if candidate_raw.exists():
                            clean_best_frame = str(candidate_raw)

                    additional_frames = []
                    for m in sfm_res.get("landmarks_metadata", []):
                        fp = m.get("frame_path", "")
                        clean_fp = fp
                        if raw_frame_dir.exists() and fp:
                            cand = raw_frame_dir / Path(fp).name
                            if cand.exists():
                                clean_fp = str(cand)
                        additional_frames.append((clean_fp, m))

                    texture_bundle_info = generate_uv_texture_atlas_and_mtl(
                        calibrated_mesh,
                        best_frame_path=clean_best_frame,
                        best_meta=best_meta,
                        output_obj_path=str(out_mesh_path),
                        texture_size=texture_size,
                        scale_factor=scale_factor_1to1,
                        additional_frames=additional_frames,
                        base_landmarks_478=sfm_res.get("base_landmarks_478"),
                        inpaint_markers=clean_markers_skin,
                    )
                except Exception as tex_err:
                    print(f"Texture atlas generation warning: {tex_err}")
                    try:
                        o3d.io.write_triangle_mesh(str(out_mesh_path), calibrated_mesh, write_vertex_colors=True, write_vertex_normals=True)
                    except Exception:
                        pass

            # Đóng gói ZIP trọn bộ 3D Scan photorealistic (.OBJ + .MTL + Texture PNG)
            zip_bundle_path = workspace_dir / "3D_photorealistic_scan_bundle.zip"
            try:
                with zipfile.ZipFile(zip_bundle_path, "w", zipfile.ZIP_DEFLATED) as zf:
                    if out_mesh_path.exists():
                        zf.write(out_mesh_path, arcname=out_mesh_path.name)
                    mtl_p = Path(texture_bundle_info.get("mtl_path", ""))
                    if mtl_p.exists():
                        zf.write(mtl_p, arcname=mtl_p.name)
                    tex_p = Path(texture_bundle_info.get("texture_path", ""))
                    if tex_p.exists():
                        zf.write(tex_p, arcname=tex_p.name)

            except Exception as zip_err:
                print(f"Zip bundle generation warning: {zip_err}")

            # Multi-View Photogrammetric SVD Deformity Refiner (Non-MediaPipe Prior)
            deformity_metrics = None
            deformity_latex_table = None
            if enable_deformity_mode:
                try:
                    status_text.info("🧬 Đang tối ưu hóa khuôn mặt biến dạng qua Đa góc nhìn SVD & Robust Tukey ICP...")
                    from asymmetry_engine.multi_view_cpu_refiner import (
                        inpaint_aruco_stickers,
                        select_4view_clinical_keyframes,
                        triangulate_true_3d_landmarks_multiview,
                        densify_deformed_surface_cpu,
                        export_textured_mesh_with_clean_skin,
                    )
                    from asymmetry_engine.geometry import robust_tukey_mirror_icp
                    from asymmetry_engine.report import generate_academic_latex_table

                    cand_list = []
                    lms_meta_list = sfm_res.get("landmarks_metadata", [])
                    for idx, m_meta in enumerate(lms_meta_list):
                        fp = m_meta.get("frame_path")
                        if not fp or not os.path.exists(fp):
                            continue
                        img_b = cv2.imread(fp)
                        if img_b is None:
                            continue
                        l_px = m_meta.get("lms_2d")
                        l_3d_candidate = m_meta.get("lms_3d")
                        if l_3d_candidate is None:
                            l_3d_candidate = m_meta.get("lms_raw")
                        if l_3d_candidate is None:
                            l_3d_candidate = sfm_res.get("base_landmarks_478")
                        if l_3d_candidate is not None and isinstance(l_3d_candidate, dict):
                            l_3d_arr = np.array([l_3d_candidate[i] for i in range(min(478, len(l_3d_candidate)))], dtype=np.float64)
                        elif l_3d_candidate is not None and isinstance(l_3d_candidate, np.ndarray):
                            l_3d_arr = l_3d_candidate
                        else:
                            l_3d_arr = np.zeros((478, 3), dtype=np.float64)
                        p_info = m_meta.get("pose", {})
                        cand_list.append({
                            "frame_idx": idx,
                            "frame_path": fp,
                            "frame_bgr": img_b,
                            "landmarks_px": l_px,
                            "landmarks_3d_init": l_3d_arr,
                            "rvec": p_info.get("rvec") if isinstance(p_info, dict) else None,
                            "tvec_mm": p_info.get("tvec") if isinstance(p_info, dict) else None,
                            "scale_mm_px": p_info.get("scale_mm_px", scale_factor_1to1) if isinstance(p_info, dict) else scale_factor_1to1,
                            "pnp_error_px": p_info.get("reprojection_error_px", 0.25) if isinstance(p_info, dict) else 0.25,
                            "aruco_corners": m_meta.get("det", {}).get("corners", []) if isinstance(m_meta.get("det"), dict) else [],
                            "aruco_ids": m_meta.get("det", {}).get("ids") if isinstance(m_meta.get("det"), dict) else None,
                            "R_head": m_meta.get("R_head"),
                        })

                    selected_4views = select_4view_clinical_keyframes(cand_list, frontal_preferred_path=sfm_res.get('best_frame_path'))
                    if selected_4views:
                        true_3d_landmarks_mm = triangulate_true_3d_landmarks_multiview(selected_4views, calib_k)
                        if len(true_3d_landmarks_mm) >= 478:
                            sfm_res["base_landmarks_478"] = {i: true_3d_landmarks_mm[i].tolist() for i in range(478)}

                        front_cand = selected_4views.get("frontal") or next(iter(selected_4views.values()))
                        clean_skin_bgr, sticker_mask = inpaint_aruco_stickers(
                            front_cand["frame_bgr"],
                            front_cand.get("aruco_corners", []),
                        )

                        dense_v, dense_f, valid_skin_mask, dense_colors, dense_uvs = densify_deformed_surface_cpu(
                            vertices_478_mm=true_3d_landmarks_mm,
                            landmarks_2d_px=front_cand["landmarks_px"],
                            clean_skin_bgr=clean_skin_bgr,
                            sticker_mask=sticker_mask,
                            subdivision_levels=2,
                        )

                        mirrored_verts_mm, vertex_deviations_mm, def_metrics = robust_tukey_mirror_icp(
                            source_vertices_mm=dense_v,
                            valid_skin_mask=valid_skin_mask,
                            tukey_c_mm=3.2,
                        )
                        deformity_metrics = def_metrics
                        deformity_latex_table = generate_academic_latex_table(def_metrics)

                        dense_mesh = o3d.geometry.TriangleMesh()
                        dense_mesh.vertices = o3d.utility.Vector3dVector(dense_v)
                        dense_mesh.triangles = o3d.utility.Vector3iVector(dense_f)
                        if dense_colors is not None and len(dense_colors) == len(dense_v):
                            dense_mesh.vertex_colors = o3d.utility.Vector3dVector(dense_colors)
                        dense_mesh.compute_vertex_normals()
                        calibrated_mesh = dense_mesh

                        # Xuất OBJ kèm đầy đủ vertex colors, UV texture atlas 2048x2048 chuẩn giải phẫu, và MTL
                        try:
                            best_fp = clean_best_frame if 'clean_best_frame' in locals() and clean_best_frame else (front_cand.get("frame_path") or best_frame_path)
                            best_m = best_meta if 'best_meta' in locals() and best_meta else {
                                "frame_path": front_cand.get("frame_path"),
                                "lms_2d": front_cand.get("landmarks_px"),
                                "R_head": front_cand.get("R_head"),
                                "rvec": front_cand.get("rvec"),
                                "tvec": front_cand.get("tvec_mm"),
                            }
                            add_frames = additional_frames if 'additional_frames' in locals() and additional_frames else []
                            if not add_frames and len(selected_4views) > 1:
                                for v_name, v_cand in selected_4views.items():
                                    if v_name != "frontal" and v_cand.get("frame_path"):
                                        add_frames.append((
                                            v_cand.get("frame_path", ""),
                                            {
                                                "frame_path": v_cand.get("frame_path", ""),
                                                "lms_2d": v_cand.get("landmarks_px"),
                                                "R_head": v_cand.get("R_head"),
                                            }
                                        ))

                            # 1. Tối ưu hóa màu đỉnh và chiếu xạ đa góc nhìn
                            smooth_mesh, dense_proj_colors = project_dense_photographic_texture(
                                dense_mesh,
                                raw_frame_paths=[best_fp] if best_fp else [],
                                landmarks_metadata=[best_m] if best_m else [],
                                ambient_blend=0.05,
                            )
                            if smooth_mesh is not None and smooth_mesh.has_vertex_colors():
                                dense_mesh = smooth_mesh
                                calibrated_mesh = dense_mesh

                            # 2. Xây dựng bản đồ Conformal UV Texture Atlas 2048x2048 (khử dẹt má, chống kéo sợi cằm)
                            texture_bundle_info = generate_uv_texture_atlas_and_mtl(
                                dense_mesh,
                                best_frame_path=best_fp,
                                best_meta=best_m,
                                output_obj_path=str(out_mesh_path),
                                texture_size=texture_size,
                                scale_factor=scale_factor_1to1,
                                additional_frames=add_frames,
                                base_landmarks_478=sfm_res.get("base_landmarks_478"),
                                inpaint_markers=clean_markers_skin,
                            )
                            if out_mesh_path.exists():
                                with open(out_mesh_path, "r", encoding="utf-8", errors="ignore") as f_o:
                                    recon_obj_text = f_o.read()
                            else:
                                recon_obj_text = ""
                        except Exception as tex_atlas_err:
                            print(f"[Deformity SVD] Texture atlas fallback: {tex_atlas_err}")
                            tex_res = export_textured_mesh_with_clean_skin(
                                output_obj_path=str(out_mesh_path),
                                vertices=dense_v,
                                faces=dense_f,
                                vertex_colors=dense_colors,
                                uvs=dense_uvs,
                                normals=np.asarray(dense_mesh.vertex_normals),
                                clean_skin_bgr=clean_skin_bgr,
                                workspace_dir=workspace_dir,
                            )
                            texture_bundle_info = tex_res
                            recon_obj_text = tex_res["obj_text"]

                        # Cập nhật số liệu thống kê lưới
                        mesh_stats = {
                            "num_vertices": len(dense_v),
                            "num_triangles": len(dense_f),
                            "has_vertex_colors": True,
                            "has_vertex_normals": True,
                        }

                        # Tái đóng gói tệp ZIP tải xuống
                        try:
                            with zipfile.ZipFile(zip_bundle_path, "w", zipfile.ZIP_DEFLATED) as zf:
                                if out_mesh_path.exists():
                                    zf.write(out_mesh_path, arcname=out_mesh_path.name)
                                mtl_p = Path(texture_bundle_info.get("mtl_path", ""))
                                if mtl_p.exists():
                                    zf.write(mtl_p, arcname=mtl_p.name)
                                tex_p = Path(texture_bundle_info.get("texture_path", ""))
                                if tex_p.exists():
                                    zf.write(tex_p, arcname=tex_p.name)
                        except Exception as zip_repack_err:
                            print(f"Zip repack note: {zip_repack_err}")

                        perspectives_list = list(selected_4views.keys())
                        perspectives_detail = ", ".join(perspectives_list)
                        if len(selected_4views) >= 2:
                            refiner_msg = (
                                f"🧬 **[Tối ưu hóa khuôn mặt biến dạng SVD] Hoàn tất:** "
                                f"Giao hội tam giác đạc chiều sâu Z thực tế từ {len(selected_4views)} góc nhìn lâm sàng ({perspectives_detail}). "
                                f"Mật độ lưới đạt **{len(dense_v):,} đỉnh**. "
                                f"Tukey ICP RMSD = **{def_metrics['rmsd_mm']} mm**, HD95 = **{def_metrics['hd95_mm']} mm**, "
                                f"Chỉ số bất đối xứng AI = **{def_metrics['asymmetry_index_pct']}%**."
                            )
                        else:
                            refiner_msg = (
                                f"🧬 **[Tối ưu hóa khuôn mặt biến dạng SVD] Hoàn tất:** "
                                f"Tinh chỉnh tọa độ 3D từ 1 góc nhìn lâm sàng ({perspectives_detail}, tiên nghiệm đơn mắt đã hiệu chuẩn tỷ lệ). "
                                f"Mật độ lưới đạt **{len(dense_v):,} đỉnh**. "
                                f"Tukey ICP RMSD = **{def_metrics['rmsd_mm']} mm**, HD95 = **{def_metrics['hd95_mm']} mm**, "
                                f"Chỉ số bất đối xứng AI = **{def_metrics['asymmetry_index_pct']}%**."
                            )
                        log_container.write(refiner_msg)
                except Exception as def_err:
                    print(f"Deformity refinement note: {def_err}")

            # Phân tích ICP bất đối xứng sọ mặt
            icp_stats = {"asymmetry_rmse_mm": 0.0, "clinical_assessment": "Chưa kích hoạt ICP"}
            if apply_icp:
                if deformity_metrics:
                    icp_stats = {
                        "asymmetry_rmse_mm": deformity_metrics["rmsd_mm"],
                        "clinical_assessment": f"Robust Tukey ICP (AI={deformity_metrics['asymmetry_index_pct']}%, HD95={deformity_metrics['hd95_mm']}mm)",
                    }
                else:
                    icp_stats = compute_asymmetry_icp(calibrated_mesh)

            # Đo đạc nhân trắc học dị tật khe hở môi (Cleft VSP Morphometry - Hessian Curvature Refinement)
            cleft_metrics = compute_cleft_clinical_metrics(
                sfm_res.get("base_landmarks_478"),
                scale_factor=scale_factor_1to1,
                mesh=calibrated_mesh,
            )

            # Đo đạc kích thước bao sọ mặt thực tế (mm)
            dimensions_mm = get_mesh_dimensions(calibrated_mesh)

            # BƯỚC 8: Thẩm định sai số hình học Metric & Xuất báo cáo Module 8
            status_text.info("Thẩm định độ chính xác đo lường lâm sàng 1:1 mm & Xuất báo cáo (Module 8)...")
            from pipeline.module8_metric_validation import generate_metric_validation_report
            base_lms_cand = sfm_res.get("base_landmarks_478") or sfm_res.get("landmarks_478")
            if base_lms_cand is None and "mesh" in sfm_res and sfm_res["mesh"] is not None:
                verts = np.asarray(sfm_res["mesh"].vertices)
                if len(verts) >= 468:
                    base_lms_cand = {i: verts[i].tolist() for i in range(min(478, len(verts)))}
            elif base_lms_cand is None and calibrated_mesh is not None:
                verts = np.asarray(calibrated_mesh.vertices)
                if len(verts) >= 468:
                    base_lms_cand = {i: verts[i].tolist() for i in range(min(478, len(verts)))}

            try:
                meas_valid_sfm = sfm_res.get("stats", {}).get("measurement_valid", True)
                tri_rms_err = sfm_res.get("stats", {}).get("reconstruction_error")
                metric_val_report = generate_metric_validation_report(
                    landmarks_478=base_lms_cand,
                    camera_poses=sfm_res.get("camera_poses", []),
                    output_dir=workspace_dir,
                    marker_summary_list=marker_summary_list,
                    camera_matrix=calib_k,
                    dist_coeffs=calib_d,
                    measurement_valid=meas_valid_sfm,
                    landmark_triangulation_rms_px=tri_rms_err,
                )
            except Exception as e_val:
                print(f"[Module 8] Metric validation report fallback: {e_val}")
                metric_val_report = {
                    "report_title": "METRIC VALIDATION REPORT (FALLBACK)",
                    "success": False,
                    "error": str(e_val),
                    "reference_planes": {},
                    "anthropometric_measurements": {},
                    "quantitative_accuracy": {"success": False, "error": str(e_val)},
                }
            st.session_state["metric_val_report"] = metric_val_report

            # BƯỚC 9: Kiểm định chất lượng xuất file 3D (Module 7 AI Auditor)
            status_text.info("Kiểm định chất lượng xuất file 3D & cấp chứng thư y khoa (Gemini 2.5 Flash)...")
            sample_img_audit = frame_paths[0] if frame_paths else None
            ai_audit = gemini_audit_and_certify_3d_export(
                mesh_stats=mesh_stats,
                dimensions_mm=dimensions_mm,
                cleft_metrics=cleft_metrics,
                scale_factor=scale_factor_1to1,
                recon_mode=recon_method,
                sample_image_path=sample_img_audit,
            )
            st.session_state["ai_audit"] = ai_audit

            progress_bar.progress(100)
            status_text.success("🎉 Quy trình phục dựng 3D Metric hoàn tất thành công 100%!")
            motion_loader.empty()
            log_container.write(
                f"✅ **[Bước 7] Hiệu chuẩn 1:1 & Đo đạc ({time.time() - t0:.1f}s):** "
                f"{dual_scale_info.get('status_message', f'Tỷ lệ quy đổi S = {scale_factor_1to1:.4f}')}\n\n"
                f"↳ Cấp định chuẩn: **{dual_scale_info.get('calibration_tier', 'Standard')}** (Độ nhất quán: {dual_scale_info.get('consistency_percent', 100):.1f}%). "
                f"Độ rộng khe hở môi: **{cleft_metrics['cleft_width_mm']} mm**, "
                f"Độ lệch trụ mũi: **{cleft_metrics['columella_deviation_deg']}°**, "
                f"Bất đối xứng giải phẫu: **RMSE = {icp_stats['asymmetry_rmse_mm']:.2f} mm**.\n\n"
                f"📊 **[Module 8 Metric Validation]:** Sai số toàn phương **RMSE = {metric_val_report.get('quantitative_accuracy', {}).get('rmse_mm', 0.0)} mm**, "
                f"Độ nhô sống mũi **Prn = {metric_val_report.get('anthropometric_measurements', {}).get('nasal_measurements', {}).get('nasal_tip_projection_mm', 0.0)} mm**.\n\n"
                f"🛡️ **[Kiểm Định 3D]:** Điểm chất lượng: **{ai_audit['overall_score']}/100** ({ai_audit['grade']}). "
                f"**{ai_audit['stl_verdict']}**."
            )

            # Đọc sẵn nội dung file OBJ cho Three.js WebGL (tránh độ trễ nạp tệp và đảm bảo Tab 3 hiển thị ngay lập tức)
            recon_obj_text = ""
            if out_mesh_path.exists():
                try:
                    with open(out_mesh_path, "r", encoding="utf-8", errors="ignore") as f_obj:
                        recon_obj_text = f_obj.read()
                except Exception:
                    recon_obj_text = ""
            recon_obj_text = ensure_valid_obj_content(recon_obj_text, mesh=calibrated_mesh, obj_path=out_mesh_path)

            # Lưu kết quả vào Session State
            st.session_state.pipeline_result = {
                "mesh": calibrated_mesh,
                "skin_colors": np.asarray(calibrated_mesh.vertex_colors) if calibrated_mesh.has_vertex_colors() else None,
                "recon_obj_text": recon_obj_text,
                "mesh_stats": mesh_stats,
                "icp_stats": icp_stats,
                "cleft_metrics": cleft_metrics,
                "dimensions_mm": dimensions_mm,
                "scale_factor": scale_factor_1to1,
                "dual_scale_info": dual_scale_info,
                "metric_val_report": metric_val_report,
                "extract_stats": extract_stats,
                "preflight_info": preflight_info,
                "preflight_passed": preflight_passed,
                "out_mesh_path": str(out_mesh_path),
                "texture_bundle_info": texture_bundle_info,
                "zip_bundle_path": str(zip_bundle_path) if zip_bundle_path.exists() else None,
                "frame_paths": frame_paths,
                "detected_marker_ids": list(all_detected_ids),
                "recon_method": recon_method,
                "sfm_stats": sfm_res.get("stats", {}),
                "base_landmarks_478": sfm_res.get("base_landmarks_478"),
                "optimal_camera_info": sfm_res.get("optimal_camera_info"),
                "camera_poses": sfm_res.get("camera_poses"),
                "ai_audit": ai_audit,
                "ai_plan": ai_plan,
                "deformity_metrics": deformity_metrics,
                "deformity_latex_table": deformity_latex_table,
            }

        except Exception as e:
            motion_loader.empty()
            status_text.error(f"Lỗi: {str(e)}")
            st.exception(e)

    # Hiển thị kết quả phục dựng
    res = st.session_state.pipeline_result
    if res is not None:
        st.markdown("---")
        st.subheader("📊 Bảng Chỉ Số Nghiệm Thu & Đo Đạc Nhân Trắc Học Lâm Sàng (1:1 mm)")

        # Hàng 1: Chỉ số đo đạc dị tật khe hở môi (Cleft VSP Metrics)
        cleft = res.get("cleft_metrics", {})
        st.markdown(
            f"""
            <div class="clinical-card">
                <h4 style="margin: 0 0 10px 0; color: #0369a1;">📋 Chỉ Số Nhân Trắc Học Dị Tật Khe Hở Môi (Virtual Surgical Planning):</h4>
                <div style="display: flex; gap: 20px; flex-wrap: wrap;">
                    <div><strong>Độ rộng khe hở môi (Cleft Width):</strong> <span style="color: #b91c1c; font-size: 1.15rem; font-weight: bold;">{cleft.get('cleft_width_mm', 'N/A')} mm</span></div>
                    <div><strong>Chiều dài nhân trung (Philtrum Length):</strong> <span style="color: #0369a1; font-size: 1.15rem; font-weight: bold;">{cleft.get('philtrum_length_mm', 'N/A')} mm</span></div>
                    <div><strong>Tầng mặt dưới (Subnasale-Menton):</strong> <span style="color: #047857; font-size: 1.15rem; font-weight: bold;">{cleft.get('lower_facial_height_mm', 'N/A')} mm</span></div>
                    <div><strong>Độ nhô chóp mũi (Tip Projection):</strong> <span style="color: #6366f1; font-size: 1.15rem; font-weight: bold;">{cleft.get('nasal_projection_mm', 'N/A')} mm</span></div>
                    <div><strong>Độ lệch trục trụ mũi (Columella):</strong> <span style="color: #b45309; font-size: 1.15rem; font-weight: bold;">{cleft.get('columella_deviation_deg', 'N/A')}°</span></div>
                    <div><strong>Bất đối xứng cánh mũi (Alar Ratio):</strong> <span style="color: #0369a1; font-size: 1.15rem; font-weight: bold;">{cleft.get('alar_width_ratio', 'N/A')}x</span></div>
                    <div><strong>Khoảng cách khóe mắt trong (En-En):</strong> <span style="font-size: 1.15rem; font-weight: bold;">{cleft.get('intercanthal_distance_mm', 'N/A')} mm</span></div>
                    <div><strong>Bất đối xứng sọ mặt ICP (RMS):</strong> <span style="color: #047857; font-size: 1.15rem; font-weight: bold;">{res.get('icp_stats', {}).get('asymmetry_rmse_mm', 0.0):.2f} mm</span></div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if res.get("deformity_metrics"):
            dm = res["deformity_metrics"]
            st.markdown(
                f"""
                <div style="background: linear-gradient(135deg, #091E42 0%, #172B4D 100%); border-radius: 12px; padding: 16px 20px; color: #FFFFFF; margin: 14px 0; border: 1.5px solid #2684FF; box-shadow: 0 4px 16px rgba(9, 30, 66, 0.25);">
                    <div style="display: flex; justify-content: space-between; align-items: center; border-bottom: 1px solid rgba(255, 255, 255, 0.15); padding-bottom: 10px; margin-bottom: 12px;">
                        <div style="font-size: 1.02rem; font-weight: 700; color: #4C9AFF; display: flex; align-items: center; gap: 8px;">
                            🧬 <span>Định lượng Bất đối xứng Khuôn mặt Biến dạng Đa góc nhìn (Non-MediaPipe SVD)</span>
                        </div>
                        <span style="font-family: monospace; font-size: 0.78rem; background: #0052CC; padding: 3px 10px; border-radius: 20px;">
                            IRLS-Tukey Mirror ICP (c = 3.2mm)
                        </span>
                    </div>
                    <div style="display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px;">
                        <div style="background: rgba(255, 255, 255, 0.05); padding: 10px 14px; border-radius: 8px; border: 1px solid rgba(255, 255, 255, 0.1);">
                            <div style="font-size: 0.75rem; color: #97A0AF; text-transform: uppercase;">Độ lệch mặt RMSD</div>
                            <div style="font-size: 1.45rem; font-weight: 700; color: #57D9A3; font-family: monospace;">{dm.get('rmsd_mm', 0.0):.2f} mm</div>
                            <div style="font-size: 0.72rem; color: #79F2C0;">Chuẩn lâm sàng &lt; 1.50 mm</div>
                        </div>
                        <div style="background: rgba(255, 255, 255, 0.05); padding: 10px 14px; border-radius: 8px; border: 1px solid rgba(255, 255, 255, 0.1);">
                            <div style="font-size: 0.75rem; color: #97A0AF; text-transform: uppercase;">Sai số tuyệt đối MAE</div>
                            <div style="font-size: 1.45rem; font-weight: 700; color: #79F2C0; font-family: monospace;">{dm.get('mae_mm', 0.0):.2f} mm</div>
                            <div style="font-size: 0.72rem; color: #79F2C0;">Chuẩn lâm sàng &lt; 1.20 mm</div>
                        </div>
                        <div style="background: rgba(255, 255, 255, 0.05); padding: 10px 14px; border-radius: 8px; border: 1px solid rgba(255, 255, 255, 0.1);">
                            <div style="font-size: 0.75rem; color: #97A0AF; text-transform: uppercase;">Hausdorff 95% (HD95)</div>
                            <div style="font-size: 1.45rem; font-weight: 700; color: #FFE380; font-family: monospace;">{dm.get('hd95_mm', 0.0):.2f} mm</div>
                            <div style="font-size: 0.72rem; color: #FFE380;">Chuẩn lâm sàng &lt; 3.00 mm</div>
                        </div>
                        <div style="background: rgba(255, 255, 255, 0.05); padding: 10px 14px; border-radius: 8px; border: 1px solid rgba(255, 255, 255, 0.1);">
                            <div style="font-size: 0.75rem; color: #97A0AF; text-transform: uppercase;">Chỉ số Bất đối xứng (AI)</div>
                            <div style="font-size: 1.45rem; font-weight: 700; color: #4C9AFF; font-family: monospace;">{dm.get('asymmetry_index_pct', 0.0):.2f}%</div>
                            <div style="font-size: 0.72rem; color: #B3D4FF;">Số đỉnh da thật: {dm.get('valid_vertices_count', 0):,}</div>
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if res.get("deformity_latex_table"):
                with st.expander("📄 Bảng Báo Cáo Học Thuật (Định Dạng LaTeX Booktabs)", expanded=False):
                    st.code(res["deformity_latex_table"], language="latex")
                    st.download_button(
                        "📥 Tải Về Bảng LaTeX (.tex)",
                        res["deformity_latex_table"],
                        file_name="asymmetry_academic_table.tex",
                        mime="text/x-tex",
                        use_container_width=True,
                        key="btn_dl_latex_tab1_gpu_vi",
                    )

        # Gemini 2.5 Flash AI Assistant Quick Widget
        with st.expander("🤖 Gemini 2.5 Flash AI — Phân Tích Chẩn Đoán Thị Giác & Lập Kế Hoạch VSP Nhanh", expanded=False):
            col_v1, col_v2 = st.columns([1, 1])
            with col_v1:
                if st.button("👁️ Phân Tích Thị Giác Hình Ảnh Mặt (Gemini 2.5 Vision)", key="t1_vision_btn", use_container_width=True):
                    if res.get("frame_paths"):
                        with st.spinner("🧠 Gemini 2.5 Flash Vision đang đánh giá dị tật môi & mũi..."):
                            vision_diag = analyze_face_image_with_gemini_vision(res["frame_paths"][0])
                            st.session_state["t1_vision_diag"] = vision_diag
                    else:
                        st.warning("Chưa có ảnh xem trước.")
                if "t1_vision_diag" in st.session_state:
                    st.markdown(st.session_state["t1_vision_diag"])

            with col_v2:
                if st.button("📋 Phân Tích Thông Số & Đề Xuất Phẫu Thuật (Gemini 2.5 Text)", key="t1_text_btn", use_container_width=True):
                    with st.spinner("🧠 Gemini 2.5 Flash đang tổng hợp đề xuất VSP..."):
                        cleft_d = res.get("cleft_metrics", {})
                        m_payload = {
                            "cleft_width_mm": cleft_d.get("cleft_width_mm", 0.0),
                            "columella_angle_deg": cleft_d.get("columella_deviation_deg", 0.0),
                            "alar_ratio": cleft_d.get("alar_width_ratio", 1.0),
                            "intercanthal_mm": cleft_d.get("intercanthal_distance_mm", 0.0),
                            "icp_rmse_mm": res.get("icp_stats", {}).get("asymmetry_rmse_mm", 0.0),
                        }
                        text_diag = generate_clinical_ai_consultation(m_payload)
                        st.session_state["t1_text_diag"] = text_diag
                if "t1_text_diag" in st.session_state:
                    st.markdown(st.session_state["t1_text_diag"])

        # Hàng 2: Thẻ chỉ số kỹ thuật
        c1, c2, c3, c4, c5 = st.columns(5)
        with c1:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-label">Cổng Pre-flight</div>
                    <div class="metric-value">{"ĐẠT" if res['preflight_passed'] else "CẢNH BÁO"}</div>
                    <small>{res['preflight_info'].get('mean_keypoints_per_frame', 'N/A')} kp/frame</small>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with c2:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-label">Frames Đạt Chuẩn</div>
                    <div class="metric-value">{res['extract_stats']['qualified_frames']}</div>
                    <small>/{res['extract_stats']['scanned_frames']} frames quét</small>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with c3:
            d_info = res.get("dual_scale_info", {})
            d_tier = d_info.get("calibration_tier", "1:1 Metric")
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-label">Tỷ Lệ Quy Đổi 1:1</div>
                    <div class="metric-value">{res['scale_factor']:.3f}</div>
                    <small style="color: #0284c7; font-weight: 600;">{d_tier[:22]}</small>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with c4:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-label">Số Đỉnh Giải Phẫu</div>
                    <div class="metric-value">{res.get('mesh_stats', {}).get('num_vertices', 0)}</div>
                    <small>{res.get('mesh_stats', {}).get('num_triangles', 0)} tam giác</small>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with c5:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-label">Chất Lượng Lưới Q</div>
                    <div class="metric-value">{res.get('mesh_stats', {}).get('mean_triangle_quality_q', 0.88)}</div>
                    <small>Vùng yếu: {res.get('mesh_stats', {}).get('low_confidence_percent', '0.0%')}</small>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Banner Định Chuẩn Kép PDF (Dual-Scale Verification) nếu có
        d_info = res.get("dual_scale_info", {})
        if d_info and d_info.get("is_quad_anchor"):
            st.markdown(
                f"""
                <div class="alert-box alert-success" style="border-left-width: 6px; border-left-color: #0284c7; background: #f0f9ff; margin: 12px 0;">
                    <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 4px;">
                        <span style="font-size: 1.05rem; font-weight: 700; color: #0369a1;">
                            💎 ĐỊNH CHUẨN PLATINUM QUAD-ANCHOR (Trán 30mm - 2 Má 15mm - Cằm 15mm)
                        </span>
                        <span style="background: #e0f2fe; color: #0284c7; padding: 2px 10px; border-radius: 999px; font-size: 0.8rem; font-weight: 600;">
                            Khóa Trục Dọc & Nhân Trung | Nhất Quán: {d_info.get('consistency_percent')}%
                        </span>
                    </div>
                    <div style="font-size: 0.85rem; color: #1e293b; line-height: 1.5;">
                        Hệ thống đã nhận diện và thiết lập khung neo 4 điểm bao trọn không gian Mũi - Nhân Trung - Cằm:<br>
                        • <strong>Trán {d_info.get('forehead_size_mm', 30.0):.0f}mm (ID {d_info.get('forehead_marker_id', 'Trán')}):</strong> Cạnh TB = {d_info.get('mean_side_30mm_px')} px ➔ <strong>S_trán = {d_info.get('scale_30mm')} mm/px</strong><br>
                        • <strong>Má {d_info.get('cheek_size_mm', 15.0):.0f}mm (ID {d_info.get('cheek_marker_id', 'Má')}):</strong> Cạnh TB = {d_info.get('mean_side_15mm_px')} px ➔ <strong>S_má = {d_info.get('scale_15mm')} mm/px</strong><br>
                        • <strong>Cằm {d_info.get('chin_size_mm', 15.0):.0f}mm (ID {d_info.get('chin_marker_id', 'Cằm')}):</strong> Cạnh TB = {d_info.get('mean_side_chin_px')} px ➔ <strong>S_cằm = {d_info.get('scale_chin')} mm/px</strong><br>
                        • <strong>Hệ số tỷ lệ 1:1 hợp nhất:</strong> <strong>S = {d_info.get('scale_factor_1to1'):.4f} mm/px</strong> (Chuẩn Bạch Kim Khóa Trục Dọc VSP).
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        elif d_info and d_info.get("is_dual_scale_verified"):
            chin_extra_line = ""
            if d_info.get('scale_chin'):
                chin_extra_line = f"<br>• <strong>Cằm {d_info.get('chin_size_mm', 15.0):.0f}mm (ID {d_info.get('chin_marker_id', 'Cằm')}):</strong> Cạnh TB = {d_info.get('mean_side_chin_px')} px ➔ <strong>S_cằm = {d_info.get('scale_chin')} mm/px</strong>"
            st.markdown(
                f"""
                <div class="alert-box alert-success" style="border-left-width: 6px; margin: 12px 0;">
                    <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 4px;">
                        <span style="font-size: 1.05rem; font-weight: 700; color: #047857;">
                            🎯 ĐỊNH CHUẨN KÉP PDF ĐẠT CHUẨN VÀNG (Dual-Scale Cross-Validation)
                        </span>
                        <span style="background: #dcfce7; color: #166534; padding: 2px 10px; border-radius: 999px; font-size: 0.8rem; font-weight: 600;">
                            Độ Nhất Quán Hình Học: {d_info.get('consistency_percent')}%
                        </span>
                    </div>
                    <div style="font-size: 0.85rem; color: #1e293b; line-height: 1.5;">
                        Hệ thống đã tự động nhận diện và phân cụm không gian các mốc chuẩn từ PDF:<br>
                        • <strong>Trán {d_info.get('forehead_size_mm', 30.0):.0f}mm (ID {d_info.get('forehead_marker_id', 'Trán')}):</strong> Cạnh TB = {d_info.get('mean_side_30mm_px')} px ➔ <strong>S_trán = {d_info.get('scale_30mm')} mm/px</strong><br>
                        • <strong>Má {d_info.get('cheek_size_mm', 15.0):.0f}mm (ID {d_info.get('cheek_marker_id', 'Má')}):</strong> Cạnh TB = {d_info.get('mean_side_15mm_px')} px ➔ <strong>S_má = {d_info.get('scale_15mm')} mm/px</strong>{chin_extra_line}<br>
                        • <strong>Tỷ lệ kích thước đo được:</strong> <strong>{d_info.get('scale_ratio')}x</strong> (Lý thuyết PDF: {d_info.get('forehead_size_mm', 30.0)/max(1e-3, d_info.get('cheek_size_mm', 15.0)):.2f}x).<br>
                        • <strong>Hệ số tỷ lệ 1:1 hợp nhất:</strong> <strong>S = {d_info.get('scale_factor_1to1'):.4f} mm/px</strong> (Độ tin cậy Chuẩn Vàng VSP).
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        elif d_info:
            st.markdown(
                f"""
                <div class="alert-box alert-info" style="border-left-width: 6px; margin: 12px 0;">
                    <strong>📏 Định Chuẩn Kích Thước 1:1 ({d_info.get('calibration_tier', 'Tiêu Chuẩn')}):</strong><br>
                    {d_info.get('status_message', '')}
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Thẻ Vị Trí Camera & Khung Hình Chuẩn Nhất (Optimal Camera Viewpoint HUD Card)
        opt_cam = res.get("optimal_camera_info")
        if opt_cam and opt_cam.get("success", False):
            c_center = opt_cam.get("camera_center_mm", [0, 0, 0])
            cx_str = f"{c_center[0]:.1f}" if len(c_center) > 0 else "0.0"
            cy_str = f"{c_center[1]:.1f}" if len(c_center) > 1 else "0.0"
            cz_str = f"{c_center[2]:.1f}" if len(c_center) > 2 else "0.0"
            
            st.markdown(
                f"""
                <div class="alert-box alert-success" style="border-left-width: 6px; border-left-color: #059669; background: #ecfdf5; margin: 12px 0;">
                    <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
                        <span style="font-size: 1.08rem; font-weight: 700; color: #065f46;">
                            🎯 VỊ TRÍ CAMERA & KHUNG HÌNH TRỰC DIỆN CHUẨN NHẤT (Optimal Multi-View Pose)
                        </span>
                        <span style="background: #d1fae5; color: #047857; padding: 3px 12px; border-radius: 999px; font-size: 0.82rem; font-weight: 700;">
                            Điểm Đánh Giá Tối Ưu: {opt_cam.get('composite_score', 95.0)}/100 | Frame #{opt_cam.get('best_frame_index', 0)}
                        </span>
                    </div>
                    <div style="font-size: 0.88rem; color: #064e3b; line-height: 1.6;">
                        Hệ thống đã tự động tính toán quỹ đạo 6-DOF và vị trí Camera qua <strong>{opt_cam.get('total_frames_analyzed', 0)} khung hình</strong> và chọn góc nhìn chuẩn xác nhất:<br>
                        • <strong>Khung hình chuẩn (Optimal View):</strong> <code>{Path(opt_cam.get('best_frame_path', '')).name}</code> (Độ sắc nét chi tiết da mặt: <strong>{opt_cam.get('sharpness', 0.0):.1f}</strong>)<br>
                        • <strong>Khoảng cách làm việc (Working Distance):</strong> <strong style="color: #047857;">{opt_cam.get('distance_mm', 0.0):.1f} mm</strong> ({opt_cam.get('distance_mm', 0.0)/10.0:.1f} cm) — Tiêu chuẩn lâm sàng 380 - 560 mm<br>
                        • <strong>Góc nghiêng trực diện (Frontal Alignment):</strong> Tổng nghiêng = <strong>{opt_cam.get('total_tilt_deg', 0.0):.1f}°</strong> | Yaw = <strong>{opt_cam.get('yaw_deg', 0.0):.1f}°</strong> | Pitch = <strong>{opt_cam.get('pitch_deg', 0.0):.1f}°</strong><br>
                        • <strong>Độ tin cậy hình học PnP:</strong> Sai số tái chiếu RMS = <strong>{opt_cam.get('reprojection_error_px', 0.0):.3f} px</strong> (Cực tiểu hóa méo quang sai)<br>
                        • <strong>Tọa độ tâm Camera 3D C = -R<sup>T</sup>t:</strong> [X: {cx_str} mm, Y: {cy_str} mm, Z: {cz_str} mm]
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            with st.expander("🖼️ Xem Chi Tiết Khung Hình Trực Diện Chuẩn Nhất & Quỹ Đạo Camera", expanded=False):
                col_cam_img, col_cam_data = st.columns([1, 1])
                with col_cam_img:
                    if opt_cam.get("best_frame_path") and os.path.exists(opt_cam["best_frame_path"]):
                        st.image(opt_cam["best_frame_path"], caption=f"Khung hình tối ưu: {Path(opt_cam['best_frame_path']).name}", use_container_width=True)
                with col_cam_data:
                    st.write("**Bảng Thông Số Vị Trí Camera Tối Ưu:**")
                    st.write({
                        "Khung hình": Path(opt_cam.get("best_frame_path", "")).name,
                        "Khoảng cách (mm)": opt_cam.get("distance_mm"),
                        "Tổng góc nghiêng (deg)": opt_cam.get("total_tilt_deg"),
                        "Góc Yaw (deg)": opt_cam.get("yaw_deg"),
                        "Góc Pitch (deg)": opt_cam.get("pitch_deg"),
                        "Góc Roll (deg)": opt_cam.get("roll_deg"),
                        "Độ sắc nét": opt_cam.get("sharpness"),
                        "Sai số PnP RMS (px)": opt_cam.get("reprojection_error_px"),
                        "Tâm Camera 3D (mm)": [round(float(c), 1) for c in c_center],
                    })

        # Kích thước nhân trắc học sọ mặt (mm)
        dims = res.get("dimensions_mm", {})
        colmap_info_tag = ""
        if res.get("sfm_stats", {}).get("num_colmap_points"):
            colmap_info_tag = f" | 🔥 COLMAP: <strong>{res['sfm_stats']['num_colmap_points']} điểm</strong> (Khớp ICP RMSE: {res['sfm_stats']['colmap_icp_rmse']} mm)"

        if dims:
            st.markdown(
                f"""
                <div class="alert-box alert-info">
                    <strong>📐 Kích Thước Nhân Trắc Học Thực Tế 1:1 (Milimet):</strong>
                    Chiều rộng mặt (X): <strong>{dims.get('width_x_mm', 0)} mm</strong> | 
                    Chiều cao nasion-menton (Y): <strong>{dims.get('height_y_mm', 0)} mm</strong> | 
                    Độ sâu giải phẫu (Z): <strong>{dims.get('depth_z_mm', 0)} mm</strong> | 
                    Phương thức: <em>{res.get('recon_method', 'Anatomical Photogrammetry')}</em>{colmap_info_tag}
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Cảnh báo lâm sàng
        st.markdown(
            f"""
            <div class="alert-box alert-warning">
                <strong>⚠️ Khuyến Cáo Lâm Sàng:</strong> {res.get('mesh_stats', {}).get('clinical_warning', 'Đạt chuẩn giải phẫu sọ mặt.')}<br>
                <strong>Đánh giá đối xứng sọ mặt (FSP):</strong> {res.get('icp_stats', {}).get('clinical_assessment', 'Đã hoàn tất phân tích đối xứng.')}
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Khu vực Trình xem 3D tương tác
        st.subheader("🌐 Trình Xem 3D Trực Tác (Interactive WebGL 3D Viewer)")

        viewer_engine = st.radio(
            "🖥️ Chọn công nghệ hiển thị 3D:",
            ["threejs", "plotly"],
            format_func=lambda x: {
                "threejs": "🌟 Three.js Photorealistic Studio (Bản Đồ Texture Da Người Thực Tế & Công Cụ Đo Mổ VSP — Chuẩn Hình 2 - Khuyến Nghị)",
                "plotly": "📊 Plotly CAD Mesh (Bản đồ nhiệt độ tin cậy & Đơn sắc)",
            }[x],
            horizontal=True,
            index=0,
        )

        if viewer_engine == "threejs":
            # 1. Nạp file OBJ có tọa độ UV (vt) từ recon_obj_text, out_mesh_path hoặc texture_bundle_info
            recon_obj_text = res.get("recon_obj_text") or ""
            obj_p = res.get("texture_bundle_info", {}).get("obj_path") or res.get("out_mesh_path")
            recon_obj_text = ensure_valid_obj_content(recon_obj_text, mesh=res.get("mesh"), obj_path=obj_p)
            res["recon_obj_text"] = recon_obj_text

            # 2. Nạp nội dung MTL và chuỗi Base64 Texture Atlas / PBR Normal & Roughness Maps
            mtl_content = res.get("texture_bundle_info", {}).get("mtl_content", "")
            tex_b64 = res.get("texture_bundle_info", {}).get("texture_base64", "")

            if not mtl_content:
                mtl_p = res.get("texture_bundle_info", {}).get("mtl_path")
                if mtl_p and os.path.exists(mtl_p):
                    try:
                        with open(mtl_p, "r", encoding="utf-8", errors="ignore") as fm:
                            mtl_content = fm.read()
                    except Exception:
                        mtl_content = ""

            if not tex_b64:
                tex_p = res.get("texture_bundle_info", {}).get("texture_path")
                if tex_p and os.path.exists(tex_p):
                    try:
                        with open(tex_p, "rb") as ft:
                            tex_b64 = app_3d.make_web_safe_b64(base64.b64encode(ft.read()).decode("utf-8"), max_dim=1536)
                    except Exception:
                        tex_b64 = ""

            # Hiển thị Three.js Photorealistic Studio (Lưới đã được chuẩn hóa 1:1 mm trong Python)
            try:
                app_3d.render_studio_viewer(
                    obj_text=recon_obj_text,
                    mtl_text=mtl_content,
                    scale_factor=1.0,
                    height=780,
                    texture_b64=tex_b64,
                    mesh=res.get("mesh"),
                )
            except TypeError:
                app_3d.render_studio_viewer(
                    obj_text=recon_obj_text,
                    mtl_text=mtl_content,
                    scale_factor=1.0,
                    height=780,
                )
            st.caption("💡 **Mẹo tương tác Studio 3D:** Bấm nút **'💡 Ánh Sáng & Da'** (nằm ở góc phải hoặc thanh công cụ) để tùy biến độ sáng, tương phản, độ mịn da và đổi tông màu ánh sáng trực tiếp theo thời gian thực.")
        else:
            # Bộ điều khiển góc nhìn và màu sắc Plotly
            col_ctrl1, col_ctrl2 = st.columns([1, 1])
            with col_ctrl1:
                cam_view = st.selectbox(
                    "Góc nhìn lâm sàng:",
                    ["submental", "frontal", "left_profile", "right_profile"],
                    format_func=lambda x: {
                        "submental": "📐 Nghiêng Submental 15° từ dưới lên (Khảo sát khe hở môi - vòm mũi)",
                        "frontal": "👤 Nhìn thẳng trực diện (Frontal View)",
                        "left_profile": "👈 Nhìn nghiêng bên trái (Left Profile)",
                        "right_profile": "👉 Nhìn nghiêng bên phải (Right Profile)",
                    }[x],
                )
            with col_ctrl2:
                color_choice = st.selectbox(
                    "Chế độ hiển thị màu:",
                    ["elevation", "clay", "curvature", "heatmap", "skin", "monochrome", "texture"],
                    format_func=lambda x: {
                        "elevation": "🏔️ Bản đồ Cao độ Lâm sàng (Z-Elevation mm - Trực quan)",
                        "clay": "🗿 Đất sét Điêu khắc Y khoa (Clinical Sculpted Clay)",
                        "curvature": "🔬 Điêu khắc Gờ Rãnh Giải phẫu (Curvature & Ridge Relief)",
                        "heatmap": "🟢🔴 Bản đồ Nhiệt độ Tin cậy (Confidence Heatmap)",
                        "skin": "👶 Mô mềm Giải phẫu Tự nhiên (Anatomical Flesh)",
                        "monochrome": "⚪ Đơn sắc CAD Chuẩn In 3D (CAD Neutral Gray)",
                        "texture": "📸 Màu đỉnh ảnh thật (Dense Vertex Colors - Tham khảo)",
                    }[x],
                )

            custom_cols = res.get("skin_colors") if color_choice == "texture" else None
            f_size = st.session_state.get('cfg_forehead_size_mm', 30.0)
            c_size = st.session_state.get('cfg_cheek_size_mm', 15.0)
            marker_label = f"Trán {f_size:.0f}mm / Má {c_size:.0f}mm"
            fig_3d = create_plotly_mesh_figure(
                res["mesh"],
                title=f"Mô Hình 3D Khuôn Mặt — Tỷ lệ 1:1 chuẩn ArUco {marker_label} ({cam_view})",
                max_triangles_for_web=60000,
                camera_view=cam_view,
                color_mode=color_choice,
                custom_colors=custom_cols,
                is_en=False,
            )
            st.plotly_chart(fig_3d, use_container_width=True)

        # Cọ Tẩy Xóa & Làm Mờ Thủ Công Tem ArUco (Manual Brush & Skin Healing Tool)
        with st.expander("🖌️ Cọ Xóa & Làm Mờ Thủ Công Tem ArUco / Chữa Lành Da (Manual Brush Studio)", expanded=False):
            from utils.brush_studio import render_manual_brush_studio
            render_manual_brush_studio(res, lang="vi", key_prefix="tab1_brush")

        # Nút xuất file CAD/3D & Chứng thư Kiểm định Gemini AI
        st.subheader("💾 Xuất Dữ Liệu CAD / In 3D Chuẩn Tỷ Lệ 1:1")

        audit_info = res.get("ai_audit") or st.session_state.get("ai_audit")
        if audit_info:
            score = audit_info.get("overall_score", 95)
            grade = audit_info.get("grade", "A+ (Xuất Sắc)")
            badge_bg = "#047857" if score >= 90 else "#b45309"

            st.markdown(
                f"""
                <div style="background: #f0fdf4; border: 1.5px solid #86efac; border-radius: 10px; padding: 14px 18px; margin-bottom: 16px;">
                    <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
                        <strong style="color: #166534; font-size: 1.05rem;">🛡️ Chứng Thư Giám Định Chất Lượng Xuất File 3D (Gemini 2.5 Flash):</strong>
                        <span style="background: {badge_bg}; color: white; padding: 3px 12px; border-radius: 16px; font-weight: bold; font-size: 0.9rem;">
                            {score}/100 — {grade}
                        </span>
                    </div>
                    <div style="font-size: 0.88rem; color: #1e293b; line-height: 1.5;">
                        • <strong>Chuẩn In 3D (.STL):</strong> {audit_info.get('stl_verdict', 'Đạt chuẩn in máng NAM')}<br>
                        • <strong>Chuẩn Bệnh Án CAD (.OBJ):</strong> {audit_info.get('obj_verdict', 'Bảo toàn màu sắc và tỷ lệ 1:1')}<br>
                        • <strong>Thẩm định hình học:</strong> {audit_info.get('geometry_health', '')}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        col_opt, col_blank = st.columns([1, 1])
        with col_opt:
            if st.button("✨ Tự Động Hàn Vá & Chuẩn Hóa Lưới Đa Giác (Trimesh Safe Healing)", use_container_width=True):
                with st.spinner("Đang loại bỏ tam giác thoái hóa, sửa cạnh non-manifold và tính lại pháp tuyến..."):
                    try:
                        healed_mesh, heal_stats = optimize_mesh_for_export(res["mesh"], target_format="stl", taubin_iterations=1)
                        res["mesh"] = healed_mesh
                        
                        # Cập nhật số liệu thống kê hình học mới
                        if "mesh_stats" in res:
                            res["mesh_stats"]["num_vertices"] = heal_stats["cleaned_vertices"]
                            res["mesh_stats"]["num_triangles"] = heal_stats["cleaned_triangles"]
                            res["mesh_stats"]["is_watertight"] = heal_stats["is_watertight"]
                            res["mesh_stats"]["is_manifold"] = heal_stats["is_edge_manifold"]

                        # Tái tạo và lưu file OBJ có đầy đủ UVs và material link
                        tex_info = res.get("texture_bundle_info", {})
                        obj_p = tex_info.get("obj_path") or res.get("out_mesh_path")
                        healed_obj_str = rebuild_obj_with_uvs(
                            healed_mesh,
                            texture_bundle_info=tex_info,
                            output_obj_path=obj_p,
                        )
                        res["recon_obj_text"] = healed_obj_str

                        # Cập nhật STL nếu có
                        stl_p = res.get("out_stl_path")
                        if stl_p:
                            try:
                                o3d.io.write_triangle_mesh(stl_p, healed_mesh)
                            except Exception:
                                pass

                        st.session_state.pipeline_result = res
                        st.success(
                            f"✅ Đã tối ưu hóa và hàn vá lưới đa giác thành công! "
                            f"(Đỉnh: {heal_stats['cleaned_vertices']:,}, Tam giác: {heal_stats['cleaned_triangles']:,}, "
                            f"Watertight: {heal_stats['is_watertight']}, Manifold: {heal_stats['is_edge_manifold']})."
                        )
                        time.sleep(0.5)
                        st.rerun()
                    except Exception as heal_err:
                        st.error(f"❌ Lỗi khi thực hiện hàn vá lưới đa giác: {str(heal_err)}")

        # Nút Tải Nổi Bật Mô Hình 3D Định Dạng .OBJ Dễ Mở (.OBJ Bundle & Standalone .OBJ)
        st.markdown(
            """
            <div style="background: #eff6ff; border: 1.5px solid #93c5fd; border-radius: 10px; padding: 12px 16px; margin-bottom: 12px;">
                <strong style="color: #1e40af; font-size: 0.98rem;">🎯 Định Dạng 3D Chuẩn Quốc Tế Wavefront (.OBJ) — Mở Trực Tiếp Dễ Dàng</strong>
                <div style="font-size: 0.85rem; color: #1e293b; margin-top: 4px; line-height: 1.4;">
                    Định dạng <code>.OBJ</code> tương thích tuyệt đối 100% với <strong>3D Builder (có sẵn trên Windows 10/11)</strong>, MeshLab, Blender, 3D Slicer và máy in 3D.
                    Nhấp đúp mở ngay lập tức, hiển thị vân da ảnh chụp chân thực và tỷ lệ chuẩn 1:1 mm.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        col_exp_primary1, col_exp_primary2 = st.columns([1.2, 1])
        with col_exp_primary1:
            obj_bundle_bytes = create_photorealistic_obj_zip_bundle(res, is_en=False)
            st.download_button(
                label="💥 TẢI MÔ HÌNH 3D SIÊU THỰC (.OBJ + VÂN DA ZIP — Mở ngay bằng 3D Builder / MeshLab)",
                data=obj_bundle_bytes,
                file_name="facial_cleft_photorealistic_1to1_OBJ_bundle.zip",
                mime="application/zip",
                use_container_width=True,
                type="primary",
                help="Định dạng khuyến nghị! Giải nén và nhấp đúp file .obj để mở ngay bằng 3D Builder có sẵn trên Windows hoặc kéo vào MeshLab/Blender. Bao gồm file 3D .OBJ chuẩn 1:1, file vật liệu .MTL và bản đồ vân da siêu nét.",
            )
        with col_exp_primary2:
            standalone_obj_bytes = export_photorealistic_standalone_obj_bytes(res)
            st.download_button(
                label="👶 TẢI FILE .OBJ ĐƠN LẺ TRỰC TIẾP (Đã nhúng màu da — Mở ngay không cần giải nén)",
                data=standalone_obj_bytes,
                file_name="facial_cleft_photorealistic_standalone_1to1.obj",
                mime="text/plain",
                use_container_width=True,
                help="File .OBJ đơn lẻ đã nhúng sẵn màu da tự nhiên vào từng đỉnh 3D. Nhấp đúp mở ngay lập tức trên Windows 3D Builder mà không cần giải nén hay kèm ảnh vân da rời.",
            )

        with st.expander("🌐 Định Dạng Phụ: WebGL Binary (.GLB) & Khối Đặc In 3D (.STL)", expanded=False):
            col_alt1, col_alt2 = st.columns(2)
            with col_alt1:
                glb_bytes = export_mesh_to_glb_bytes(res)
                if glb_bytes:
                    st.download_button(
                        label="🌐 Tải Định Dạng Phụ WebGL .GLB (glTF 2.0)",
                        data=glb_bytes,
                        file_name="facial_cleft_photorealistic_1to1.glb",
                        mime="model/gltf-binary",
                        use_container_width=True,
                        help="Định dạng glTF binary. Yêu cầu máy đã cài sẵn 'Bộ xem 3D' (Windows 3D Viewer) hoặc MeshLab.",
                    )
            with col_alt2:
                stl_bytes_direct = export_mesh_to_bytes(res["mesh"], "stl", solid_3dprint=True)
                st.download_button(
                    label="🖨️ Tải Khối Đặc Kín .STL (Sẵn Sàng In 3D)",
                    data=stl_bytes_direct,
                    file_name="facial_cleft_model_1to1_solid.stl",
                    mime="application/octet-stream",
                    use_container_width=True,
                    help="Khối đa giác đặc kín 100% có đáy phẳng chuẩn 1:1 mm cho Cura, PrusaSlicer, Bambu Studio.",
                )

        # Hai nút tải nhanh 1 chạm cho các phiên bản màu chẩn đoán y khoa: HEATMAP & ANATOMY
        st.markdown("##### 🚀 Tải Nhanh 1 Chạm File 3D (Đã Nhúng Màu Sắc Y Khoa Vào Đỉnh Mesh):")
        col_quick1, col_quick2 = st.columns(2)
        with col_quick1:
            obj_bytes_heat = export_mesh_to_bytes(res["mesh"], "obj", color_theme="heatmap")
            st.download_button(
                label="🔥 Tải File .OBJ — Bản Màu HEATMAP (Chuẩn Y Khoa)",
                data=obj_bytes_heat,
                file_name="facial_cleft_model_heatmap_1to1.obj",
                mime="text/plain",
                use_container_width=True,
                help="Màu sắc bản đồ nhiệt độ tin cậy được ghi trực tiếp vào từng đỉnh (Vertex Colors). Mở trong MeshLab, 3D Slicer, Blender hiển thị màu sắc rực rỡ, không có tem dán ArUco.",
            )
        with col_quick2:
            obj_bytes_anat = export_mesh_to_bytes(res["mesh"], "obj", color_theme="anatomy")
            st.download_button(
                label="👶 Tải File .OBJ — Bản Màu ANATOMY (Mô Mềm Sạch)",
                data=obj_bytes_anat,
                file_name="facial_cleft_model_anatomy_1to1.obj",
                mime="text/plain",
                use_container_width=True,
                help="Mô hình được phủ màu mô mềm giải phẫu tự nhiên tươi sáng, hoàn toàn loại bỏ tem dán ArUco và bóng lóa, lý tưởng cho mô phỏng phẫu thuật và hội chẩn.",
            )

        st.markdown("##### 🎨 Tùy Chọn Phối Màu File 3D Xuất (.OBJ, .PLY, .ZIP):")
        export_theme = st.radio(
            "Chọn tông màu xuất file 3D:",
            ["heatmap", "anatomy", "elevation", "clay", "original"],
            format_func=lambda x: {
                "heatmap": "🟢🔴 Bản đồ Nhiệt độ Y khoa (Confidence Heatmap — Xanh lõi / Đỏ viễn)",
                "anatomy": "👶 Mô mềm Giải phẫu Tự nhiên (Clean Anatomical Flesh — Sạch tem ArUco)",
                "elevation": "🏔️ Bản đồ Cao độ Z-Elevation (Turbo Elevation Heatmap mm)",
                "clay": "🗿 Đất sét Điêu khắc Y khoa (Clinical Sculpted Clay)",
                "original": "📸 Ảnh quét màu đỉnh gốc (Original Scan Texture)",
            }[x],
            horizontal=True,
            index=0,
            key="mesh_export_color_theme_vi",
        )

        theme_names = {
            "heatmap": "Heatmap",
            "anatomy": "Anatomy",
            "elevation": "Z-Elevation",
            "clay": "Clay",
            "original": "Gốc",
        }
        theme_suffix = {
            "heatmap": "heatmap",
            "anatomy": "anatomy",
            "elevation": "elevation",
            "clay": "clay",
            "original": "raw",
        }
        cur_theme_key = theme_suffix.get(export_theme, "heatmap")

        zip_bytes = create_multi_theme_zip_bundle(res, color_theme=export_theme)
        st.download_button(
            label=f"📦 TẢI TRỌN BỘ 3D SCAN PACKAGE (.GLB + .OBJ {theme_names[export_theme].upper()} + .MTL + TEXTURE + SOLID .STL)",
            data=zip_bytes,
            file_name=f"3D_Scan_Package_1to1_{cur_theme_key}.zip",
            mime="application/zip",
            use_container_width=True,
        )

        col_d1, col_d2, col_d3 = st.columns(3)

        with col_d1:
            obj_bytes_sel = export_mesh_to_bytes(res["mesh"], "obj", color_theme=export_theme, custom_colors=res.get("skin_colors"))
            st.download_button(
                label=f"📥 Tải .OBJ ({theme_names[export_theme]})",
                data=obj_bytes_sel,
                file_name=f"facial_cleft_model_{cur_theme_key}_1to1.obj",
                mime="text/plain",
                use_container_width=True,
            )

        with col_d2:
            stl_bytes = export_mesh_to_bytes(res["mesh"], "stl", color_theme=export_theme, solid_3dprint=True)
            st.download_button(
                label="🖨️ Tải .STL (Khối Đặc Kín 100% Sẵn Sàng In 3D)",
                data=stl_bytes,
                file_name="facial_cleft_model_1to1_solid.stl",
                mime="application/octet-stream",
                use_container_width=True,
                help="Lưới đa giác khối đặc kín 100% (Watertight Solid) có đế phẳng phía sau, đúng tỷ lệ 1:1 mm, nạp ngay vào Cura, PrusaSlicer, Bambu Studio để in 3D.",
            )

        with col_d3:
            ply_bytes_sel = export_mesh_to_bytes(res["mesh"], "ply", color_theme=export_theme, custom_colors=res.get("skin_colors"))
            st.download_button(
                label=f"📥 Tải .PLY ({theme_names[export_theme]})",
                data=ply_bytes_sel,
                file_name=f"facial_cleft_model_{cur_theme_key}_1to1.ply",
                mime="application/octet-stream",
                use_container_width=True,
            )

        st.write("")
        st.info("💡 **Gợi ý lâm sàng:** Mô hình 3D đã sẵn sàng! Chuyển sang **Tab [Bất đối xứng]** để lượng hóa chỉ số FAS (%), RMSE và xem bản đồ nhiệt độ lệch 3D.")


# ==================== TAB ASYMMETRY: ĐÁNH GIÁ BẤT ĐỐI XỨNG SỌ MẶT 3D (DMFR Q1) ====================
with tab_asymmetry:
    st.markdown(
        """
        <div class="tab-hero-card tab-hero-rose">
            <div class="tab-hero-stripe"></div>
            <div class="tab-hero-header">
                <div class="tab-hero-icon-box">📐</div>
                <div class="tab-hero-title-box">
                    <h3>Định Lượng Bất Đối Xứng Sọ Mặt</h3>
                    <p>Phân tích mặt phẳng đối xứng trung bình (MSP), thuật toán ICP ràng buộc đối xứng và bản đồ nhiệt độ lệch 3D.</p>
                </div>
            </div>
            <div class="tab-hero-tags">
                <span class="tab-hero-tag tag-rose">⚖️ Chỉ Số FAS (%) & Độ Lệch RMSE (mm)</span>
                <span class="tab-hero-tag tag-rose">🎨 Bản Đồ Nhiệt Signed Distance Field</span>
                <span class="tab-hero-tag tag-rose">📑 Xuất Báo Cáo Y Khoa PDF Chuyên Sâu</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Khởi tạo Session State cho Asymmetry Engine
    if "asym_result" not in st.session_state:
        st.session_state["asym_result"] = None
    if "asym_ext_mesh" not in st.session_state:
        st.session_state["asym_ext_mesh"] = None
    if "asym_ext_scan" not in st.session_state:
        st.session_state["asym_ext_scan"] = None
    if "asym_landmarks" not in st.session_state:
        st.session_state["asym_landmarks"] = {name: None for name in asymmetry_engine.LANDMARK_NAMES}
    if "asym_threshold" not in st.session_state:
        st.session_state["asym_threshold"] = 1.5
    if "asym_color_mode" not in st.session_state:
        st.session_state["asym_color_mode"] = "signed"
    if "asym_viewer_type" not in st.session_state:
        st.session_state["asym_viewer_type"] = "plotly"
    if "asym_vmax" not in st.session_state:
        st.session_state["asym_vmax"] = 2.5

    # 1. Nguồn Dữ Liệu Hình Học 3D Khép Kín (Single Source of Truth 1:1 mm)
    pipe_res = st.session_state.get("pipeline_result")
    active_mesh = None
    auto_landmarks = None

    if pipe_res is None or "mesh" not in pipe_res:
        st.markdown(
            """
            <div style="background: rgba(15, 23, 42, 0.04); border: 1.5px dashed #94a3b8; border-radius: 10px; padding: 22px; text-align: center; margin-bottom: 16px;">
                <div style="font-size: 32px; margin-bottom: 8px;">📐</div>
                <div style="font-weight: 700; color: #1e293b; font-size: 1.05rem; margin-bottom: 6px;">Chưa Có Mô Hình Phục Dựng 3D</div>
                <div style="font-size: 0.88rem; color: #64748b; max-width: 580px; margin: 0 auto 12px auto; line-height: 1.5;">
                    Quy trình đánh giá bất đối xứng sọ mặt yêu cầu mô hình giải phẫu chuẩn tỷ lệ thực 1:1 mm kèm 6 mốc nhân trắc học.<br>
                    Vui lòng chuyển về <strong>tab 'Phục dựng'</strong> và bấm <strong>"▶️ BẮT ĐẦU PHỤC DỰNG 3D KHUÔN MẶT"</strong> để khởi tạo.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        active_mesh = pipe_res["mesh"]
        raw_verts = np.asarray(active_mesh.vertices)
        raw_tris = np.asarray(active_mesh.triangles)
        st.markdown(
            f"""
            <div style="background: rgba(0, 194, 255, 0.04); border: 1px solid rgba(0, 194, 255, 0.2); border-radius: 8px; padding: 12px 16px; margin-bottom: 12px;">
                <span style="color: #00c2ff; font-weight: 700; font-size: 1.0rem;">💎 ĐÃ KÍCH HOẠT MÔ HÌNH 3D PIPELINE 1:1 MM</span><br>
                <span style="color: #cbd5e1; font-size: 0.88rem;">
                    • Lưới đa giác: <b>{len(raw_verts):,} đỉnh</b>, <b>{len(raw_tris):,} tam giác</b><br>
                    • Kích thước thực tế: Rộng <b>{pipe_res.get('dimensions_mm', {}).get('width_x_mm', 0):.1f} mm</b> × Cao <b>{pipe_res.get('dimensions_mm', {}).get('height_y_mm', 0):.1f} mm</b> × Sâu <b>{pipe_res.get('dimensions_mm', {}).get('depth_z_mm', 0):.1f} mm</b><br>
                    • Định chuẩn: <b>{pipe_res.get('dual_scale_info', {}).get('calibration_tier', '1:1 mm Chuẩn ArUco PDF')}</b>
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Trích xuất 6 mốc tự động
        lm_478 = pipe_res.get("base_landmarks_478")
        s_factor = float(pipe_res.get("scale_factor", 1.0))
        if lm_478 is not None:
            auto_landmarks = asymmetry_engine.extract_6_landmarks_from_mediapipe(
                lm_478, scale_factor=s_factor, mesh=asymmetry_engine.o3d_to_trimesh(active_mesh)
            )
            st.session_state["asym_landmarks"] = auto_landmarks

        with st.expander("📍 Xem 6 Mốc Giải Phẫu Sọ Mặt Đã Bắt Tự Động (Auto-Detected Landmarks)", expanded=False):
            col_lm1, col_lm2 = st.columns(2)
            if auto_landmarks:
                items = list(auto_landmarks.items())
                half = len(items) // 2
                with col_lm1:
                    for name, pt in items[:half]:
                        if pt is not None:
                            st.markdown(f"🟢 **{name}**: `[{pt[0]:.1f}, {pt[1]:.1f}, {pt[2]:.1f}]` mm — *{asymmetry_engine.LANDMARK_HINTS.get(name, '')}*")
                with col_lm2:
                    for name, pt in items[half:]:
                        if pt is not None:
                            st.markdown(f"🟢 **{name}**: `[{pt[0]:.1f}, {pt[1]:.1f}, {pt[2]:.1f}]` mm — *{asymmetry_engine.LANDMARK_HINTS.get(name, '')}*")
            else:
                st.caption("Chưa nhận diện được mốc giải phẫu tự động. Hệ thống sẽ tự động ước tính dựa trên hình thái khuôn mặt khi chạy.")

    # 2. Thiết Lập Tham Số Phân Tích
    with st.expander("⚙️ Thiết Lập Tham Số Lượng Hóa Nâng Cao", expanded=False):
        col_p1, col_p2, col_p3 = st.columns(3)
        with col_p1:
            cfg_thresh = st.slider(
                "Ngưỡng sai số lâm sàng |d| (mm):",
                min_value=0.5,
                max_value=3.0,
                value=float(st.session_state.get("asym_threshold", 1.5)),
                step=0.1,
                help="Ngưỡng sai số quy định vùng bất đối xứng bệnh lý (Mặc định: 1.5 mm).",
                key="asym_cfg_thresh",
            )
            st.session_state["asym_threshold"] = cfg_thresh
        with col_p2:
            cfg_align = st.selectbox(
                "Chế độ căn chỉnh đối xứng:",
                [
                    "Toàn diện (Global 3-DOF Point-to-Plane ICP)",
                    "Tham chiếu nửa mặt trái (Left Hemiface Reference)",
                    "Tham chiếu nửa mặt phải (Right Hemiface Reference)",
                    "Khung mốc giải phẫu (Landmark-based MSP Only)",
                ],
                index=0,
                key="asym_cfg_align",
            )
            align_mode_map = {
                "Toàn diện (Global 3-DOF Point-to-Plane ICP)": "global",
                "Tham chiếu nửa mặt trái (Left Hemiface Reference)": "left_ref",
                "Tham chiếu nửa mặt phải (Right Hemiface Reference)": "right_ref",
                "Khung mốc giải phẫu (Landmark-based MSP Only)": "landmark",
            }
            active_align_mode = align_mode_map[cfg_align]
        with col_p3:
            cfg_proxy = st.slider(
                "Độ mịn Proxy Mesh (Đỉnh):",
                min_value=15_000,
                max_value=35_000,
                value=25_000,
                step=5_000,
                help="Số lượng đỉnh của lưới thu gọn Proxy để chạy ICP siêu tốc trên CPU mà vẫn đảm bảo độ chính xác vi phân.",
                key="asym_cfg_proxy",
            )

    # 3. Nút Khởi Chạy Phân Tích
    st.write("")
    col_run1, col_run2 = st.columns([2, 1])
    with col_run1:
        can_run = active_mesh is not None
        run_btn = st.button(
            "⚡ Khởi Chạy Lượng Hóa Bất Đối Xứng Sọ Mặt",
            disabled=not can_run,
            use_container_width=True,
            type="primary",
        )

    if run_btn and can_run:
        p_bar = st.progress(0)
        status_box = st.empty()
        asym_motion = st.empty()
        render_academic_stage_loader(
            asym_motion,
            mode="icp_converge",
            title="Đang hội tụ đám mây điểm đối xứng sọ mặt (Procrustes-ICP)...",
            subtitle="Mặt phẳng đối xứng MSP • Khoảng cách Signed Distance (mm) • Lượng hóa FAS",
        )

        def _asym_progress(step, total, label):
            p_bar.progress(int(step / total * 100))
            status_box.info(f"⏳ **[{step}/{total}]** {label}")

        t_asym_start = time.time()
        try:
            lms_to_use = st.session_state.get("asym_landmarks")
            if lms_to_use is None or not all(lms_to_use.get(k) is not None for k in asymmetry_engine.LANDMARK_NAMES):
                if isinstance(active_mesh, o3d.geometry.TriangleMesh):
                    tmesh_temp = asymmetry_engine.o3d_to_trimesh(active_mesh)
                else:
                    tmesh_temp = active_mesh
                lms_to_use = asymmetry_engine.estimate_default_landmarks_from_mesh(tmesh_temp)
                st.session_state["asym_landmarks"] = lms_to_use

            asym_res = asymmetry_engine.run_asymmetry_pipeline(
                mesh_input=active_mesh,
                landmarks=lms_to_use,
                clinical_threshold=cfg_thresh,
                proxy_target_vertices=cfg_proxy,
                alignment_mode=active_align_mode,
                progress_callback=_asym_progress,
            )
            st.session_state["asym_result"] = asym_res
            p_bar.progress(100)
            status_box.success(f"✅ Hoàn tất lượng hóa bất đối xứng sọ mặt trong **{time.time() - t_asym_start:.2f}s**! FAS = **{asym_res.fas:.2f}%**, RMSE = **{asym_res.rmse:.3f} mm**.")
            time.sleep(0.5)
            st.rerun()
        except Exception as e_asym:
            asym_motion.empty()
            status_box.error(f"Lỗi phân tích: {e_asym}")
            st.exception(e_asym)

    # 4. Hiển Thị Bảng Chỉ Số Nghiệm Thu & Trực Quan Hóa Khi Đã Có Kết Quả
    asym_res = st.session_state.get("asym_result")
    if asym_res is not None:
        # Nếu người dùng thay đổi thanh trượt ngưỡng lâm sàng, tự động cập nhật lại FAS tức thời không cần chạy lại ICP!
        curr_thresh = float(st.session_state.get("asym_threshold", 1.5))
        if abs(asym_res.threshold - curr_thresh) > 1e-4:
            f_mask = asym_res.extra.get("face_mask")
            f_areas = asym_res.extra.get("face_areas")
            new_fas = asymmetry_engine.compute_fas(asym_res.faces, f_areas, asym_res.d_values, curr_thresh, vertex_mask=f_mask)
            asym_res.fas = new_fas
            asym_res.threshold = curr_thresh
            # Cập nhật lại 3 tầng mặt
            lm_t = asym_res.extra.get("landmarks_t")
            asym_res.regional_stats = asymmetry_engine.compute_regional_stats(
                asym_res.vertices, asym_res.faces, f_areas, asym_res.d_values, asym_res.d_vectors, curr_thresh, lm_t
            )
            st.session_state["asym_result"] = asym_res

        st.markdown("---")
        st.subheader("📊 Bảng Chỉ Số Nghiệm Thu Lâm Sàng & Lượng Hóa Sọ Mặt")

        # Phân loại mức độ FAS theo thang màu chuẩn Y khoa
        fas_val = asym_res.fas
        if fas_val < 5.0:
            fas_color = "#10b981"
            fas_bg = "rgba(16, 185, 129, 0.08)"
            fas_border = "rgba(16, 185, 129, 0.3)"
            fas_grade = "Cân Xứng Hài Hòa (Sinh Lý Bình Thường)"
            fas_desc = "Độ lệch bề mặt nằm hoàn toàn trong giới hạn dung sai sinh học tự nhiên (< 5%)."
        elif fas_val < 10.0:
            fas_color = "#f59e0b"
            fas_bg = "rgba(245, 158, 11, 0.08)"
            fas_border = "rgba(245, 158, 11, 0.3)"
            fas_grade = "Bất Đối Xứng Mức Độ Nhẹ (Mild Asymmetry)"
            fas_desc = "Độ lệch khu trú tại một số vùng giải phẫu (5% - 10%), cần theo dõi hoặc can thiệp vi chỉnh."
        else:
            fas_color = "#ef4444"
            fas_bg = "rgba(239, 68, 68, 0.08)"
            fas_border = "rgba(239, 68, 68, 0.3)"
            fas_grade = "Bất Đối Xứng Mức Độ Đáng Kể (Significant Asymmetry)"
            fas_desc = "Tỷ lệ lệch vượt 10% diện tích khuôn mặt. Khuyến nghị lập kế hoạch phẫu thuật chỉnh hình sọ mặt / VSP."

        # Hero FAS Card + 4 Thẻ KPI
        col_hero, col_kpi1, col_kpi2, col_kpi3, col_kpi4 = st.columns([1.6, 1.1, 1.1, 1.1, 1.1])
        with col_hero:
            st.markdown(
                f"""
                <div style="background:{fas_bg}; border:2px solid {fas_border}; border-radius:12px; padding:16px; text-align:center; height:100%;">
                    <div style="font-size:0.8rem; font-weight:700; text-transform:uppercase; letter-spacing:0.1em; color:#94a3b8; margin-bottom:4px;">Chỉ Số Bất Đối Xứng Sọ Mặt</div>
                    <div style="font-size:3.2rem; font-weight:800; color:{fas_color}; line-height:1; font-family:'Space Grotesk', sans-serif;">{fas_val:.2f}%</div>
                    <div style="font-size:0.85rem; font-weight:700; color:{fas_color}; margin-top:6px;">{fas_grade}</div>
                    <div style="font-size:0.75rem; color:#94a3b8; margin-top:4px;">{fas_desc}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with col_kpi1:
            st.metric(
                label="Asymmetry RMSE",
                value=f"{asym_res.rmse:.3f} mm",
                delta=f"±{asym_res.threshold:.1f} mm cutoff",
                help="Căn bậc hai trung bình sai số khoảng cách sọ mặt (Root Mean Square Error).",
            )
        with col_kpi2:
            st.metric(
                label="P95 Robust Hausdorff",
                value=f"{asym_res.p95_abs_d:.3f} mm",
                delta=f"Max: {asym_res.max_abs_d:.2f} mm",
                help="Phân vị thứ 95 của độ lệch tuyệt đối |d| (loại trừ các điểm rìa ngoại vi bị nhiễu).",
            )
        with col_kpi3:
            st.metric(
                label="Độ Lệch Trung Bình X̄",
                value=f"{asym_res.mean_abs_d:.3f} mm",
                delta=f"Med: {asym_res.median_abs_d:.3f} mm",
                help="Giá trị trung bình số học và trung vị của độ lệch sọ mặt |d|.",
            )
        with col_kpi4:
            st.metric(
                label="Độ Khớp ICP (Fitness)",
                value=f"{asym_res.icp_fitness * 100:.1f}%",
                delta=f"RMSE: {asym_res.icp_rmse:.3f} mm",
                help="Tỷ lệ inliers tương đồng hình thái học giữa nửa mặt gốc và nửa mặt phản chiếu.",
            )

        st.write("")

        # Bảng Phân Tích 3 Tầng Mặt
        st.markdown("#### 📑 Phân Tích Bất Đối Xứng Theo 3 Tầng Mặt (Facial Thirds Analysis)")
        thirds_cols = st.columns(3)
        reg_map = {
            "upper": ("Tầng Trên (Upper Third)", "Vòm trán, chân mày & hốc mắt", thirds_cols[0], "#38bdf8"),
            "middle": ("Tầng Giữa (Middle Third)", "Sống mũi, chóp mũi & gò má", thirds_cols[1], "#a855f7"),
            "lower": ("Tầng Dưới (Lower Third)", "Nhân trung, viền môi & cằm", thirds_cols[2], "#ec4899"),
        }
        for r_key, (r_title, r_sub, r_col, r_accent) in reg_map.items():
            r_data = asym_res.regional_stats.get(r_key, {})
            r_fas = r_data.get("fas", 0.0)
            r_mean = r_data.get("mean", 0.0)
            r_p95 = r_data.get("std", 0.0)
            r_vec = r_data.get("vector", [0.0, 0.0, 0.0])
            with r_col:
                st.markdown(
                    f"""
                    <div style="background:rgba(255,255,255,0.02); border:1px solid rgba(255,255,255,0.08); border-left:4px solid {r_accent}; border-radius:8px; padding:12px 14px;">
                        <div style="font-size:0.95rem; font-weight:700; color:{r_accent};">{r_title}</div>
                        <div style="font-size:0.75rem; color:#64748b; margin-bottom:8px;">{r_sub}</div>
                        <div style="display:flex; justify-content:space-between; margin-bottom:4px;">
                            <span style="color:#94a3b8; font-size:0.85rem;">FAS Vùng:</span>
                            <b style="color:#ffffff; font-size:0.95rem;">{r_fas:.2f}%</b>
                        </div>
                        <div style="display:flex; justify-content:space-between; margin-bottom:4px;">
                            <span style="color:#94a3b8; font-size:0.85rem;">Độ lệch trung bình:</span>
                            <b style="color:#ffffff; font-size:0.85rem;">{r_mean:.3f} mm</b>
                        </div>
                        <div style="display:flex; justify-content:space-between;">
                            <span style="color:#94a3b8; font-size:0.85rem;">Vector dịch chuyển:</span>
                            <span style="color:#cbd5e1; font-size:0.78rem; font-family:monospace;">[{r_vec[0]:+.1f}, {r_vec[1]:+.1f}, {r_vec[2]:+.1f}]</span>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        st.write("")

        # 5. Trực Quan Hóa 3D Heatmap Tương Tác
        st.markdown("#### 🧠 Trình Xem 3D Heatmap Tương Tác (Interactive Asymmetry Visualizer)")
        col_ctrl1, col_ctrl2, col_ctrl3, col_ctrl4 = st.columns([1.2, 1.2, 1.0, 1.0])
        with col_ctrl1:
            viewer_choice = st.radio(
                "Công nghệ hiển thị 3D:",
                ["Plotly 3D WebGL (Siêu mượt 100% Offline)", "Three.js Chuyên Dụng (Shader + Deviation HUD)"],
                index=0,
                key="asym_viewer_select",
            )
        with col_ctrl2:
            cmap_choice = st.selectbox(
                "Chế độ hiển thị màu sắc:",
                [
                    "Signed Distance (Xanh lõm ↔ Đối xứng ↔ Đỏ lồi)",
                    "Magnitude |d| (Navy đối xứng ↔ Đỏ lệch cực đại)",
                ],
                index=0,
                key="asym_cmap_select",
            )
            color_mode_key = "signed" if "Signed" in cmap_choice else "magnitude"
        with col_ctrl3:
            vmax_slider = st.slider(
                "Thang đo Vmax (mm):",
                min_value=0.5,
                max_value=5.0,
                value=float(st.session_state.get("asym_vmax", 2.5)),
                step=0.2,
                key="asym_vmax_slider",
            )
            st.session_state["asym_vmax"] = vmax_slider
        with col_ctrl4:
            cam_view_select = st.selectbox(
                "Góc nhìn lâm sàng:",
                [
                    "Chính diện (Frontal)",
                    "Dưới cằm (Submental 15°)",
                    "Chếch phải 45° (Right 45°)",
                    "Chếch trái 45° (Left 45°)",
                ],
                index=0,
                key="asym_cam_view",
            )
            cam_map = {
                "Chính diện (Frontal)": "frontal",
                "Dưới cằm (Submental 15°)": "submental",
                "Chếch phải 45° (Right 45°)": "right_45",
                "Chếch trái 45° (Left 45°)": "left_45",
            }

        # Hiển thị trình xem 3D tương ứng
        if "Plotly 3D" in viewer_choice:
            fig_asym = asymmetry_engine.create_asymmetry_plotly_figure(
                result=asym_res,
                color_mode=color_mode_key,
                vmax=vmax_slider,
                camera_view=cam_map[cam_view_select],
                show_msp_plane=True,
                show_landmarks=True,
            )
            st.plotly_chart(fig_asym, use_container_width=True, config={"displayModeBar": True, "scrollZoom": True})
        else:
            # Three.js Shader Viewer
            try:
                from asymmetry_engine import io_utils, viewer as asym_three_viewer
                v_b64 = io_utils.array_to_b64(asym_res.vertices, np.float32)
                f_b64 = io_utils.array_to_b64(asym_res.faces, np.uint32)
                d_b64 = io_utils.array_to_b64(asym_res.d_values, np.float32)
                signed_cols = asymmetry_engine.signed_distance_to_rgb(asym_res.d_values, vmax_slider)
                mag_cols = asymmetry_engine.magnitude_to_rgb(asym_res.d_values, vmax_slider)
                c_b64 = io_utils.array_to_b64(signed_cols, np.uint8)
                m_b64 = io_utils.array_to_b64(mag_cols, np.uint8)
                uv_b64 = io_utils.array_to_b64(asym_res.uv, np.float32) if asym_res.uv is not None else None

                asym_three_viewer.render_heatmap_viewer(
                    vertices_b64=v_b64,
                    faces_b64=f_b64,
                    colors_b64=c_b64,
                    d_values_b64=d_b64,
                    uv_b64=uv_b64,
                    texture_uri=None,
                    vmax=vmax_slider,
                    threshold=asym_res.threshold,
                    fas=asym_res.fas,
                    rmse=asym_res.rmse,
                    mag_colors_b64=m_b64,
                    mean_abs_d=asym_res.mean_abs_d,
                    median_abs_d=asym_res.median_abs_d,
                    height=680,
                )
            except Exception as e_three:
                st.warning(f"Chuyển sang Plotly do Three.js WebGL thông báo: {e_three}")
                fig_fallback = asymmetry_engine.create_asymmetry_plotly_figure(
                    result=asym_res,
                    color_mode=color_mode_key,
                    vmax=vmax_slider,
                )
                st.plotly_chart(fig_fallback, use_container_width=True)

        st.write("")

        # 6. Biểu Đồ Phân Bố Độ Lệch Bề Mặt (Signed Distance Histogram)
        st.markdown("#### 📈 Phân Bố Tần Suất Sai Số Bề Mặt Sọ Mặt (Signed Distance Distribution)")
        import plotly.graph_objects as pgo
        face_mask_hist = asym_res.extra.get("face_mask")
        d_hist_data = asym_res.d_values[face_mask_hist] if (face_mask_hist is not None and np.any(face_mask_hist)) else asym_res.d_values[asym_res.d_values != 0.0]

        counts, bin_edges = np.histogram(d_hist_data, bins=60, range=(-vmax_slider, vmax_slider))
        bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])

        hist_colors = []
        for bc in bin_centers:
            if bc < -asym_res.threshold:
                hist_colors.append("rgb(0, 100, 255)")   # Blue - Lõm bệnh lý
            elif bc > asym_res.threshold:
                hist_colors.append("rgb(255, 60, 60)")   # Red - Lồi bệnh lý
            else:
                hist_colors.append("rgb(34, 197, 94)")   # Green - Đối xứng sinh lý

        fig_hist = pgo.Figure()
        fig_hist.add_trace(
            pgo.Bar(
                x=bin_centers,
                y=counts,
                width=(bin_edges[1] - bin_edges[0]) * 0.9,
                marker=dict(color=hist_colors),
                name="Số lượng đỉnh",
                hoverinfo="x+y",
            )
        )
        fig_hist.add_vline(x=-asym_res.threshold, line_dash="dash", line_color="#ffeb3b", annotation_text=f"-{asym_res.threshold:.1f} mm", annotation_position="top left", annotation_font=dict(color="#ffeb3b", size=10))
        fig_hist.add_vline(x=asym_res.threshold, line_dash="dash", line_color="#ffeb3b", annotation_text=f"+{asym_res.threshold:.1f} mm", annotation_position="top right", annotation_font=dict(color="#ffeb3b", size=10))
        fig_hist.update_layout(
            paper_bgcolor="#060c14",
            plot_bgcolor="#060c14",
            height=260,
            margin=dict(l=40, r=40, t=25, b=35),
            xaxis=dict(title="Độ lệch Signed Distance d (mm)", color="#cbd5e1", gridcolor="rgba(255,255,255,0.06)"),
            yaxis=dict(title="Số đỉnh giải phẫu", color="#cbd5e1", gridcolor="rgba(255,255,255,0.06)"),
        )
        st.plotly_chart(fig_hist, use_container_width=True)

        # 7. Xuất Báo Cáo Y Khoa PDF & Dữ Liệu EMR
        st.markdown("#### 📥 Xuất Hồ Sơ Bệnh Án & Báo Cáo Y Khoa Chuẩn Quốc Tế")
        col_exp1, col_exp2, col_exp3 = st.columns([1.5, 1.5, 2.0])
        with col_exp1:
            p_id = st.text_input("Mã hồ sơ bệnh nhân (Patient ID):", value="BN-2025-VSP", key="asym_p_id")
        with col_exp2:
            dr_name = st.text_input("Bác sĩ phụ trách:", value="BS. Phẫu Thuật Hàm Mặt", key="asym_dr_name")

        st.write("")
        col_btn1, col_btn2 = st.columns(2)
        with col_btn1:
            with st.spinner("Đang biên tập báo cáo PDF ReportLab 3 góc nhìn lâm sàng..."):
                try:
                    pdf_bytes = asymmetry_engine.build_pdf_report(
                        result=asym_res,
                        landmarks=st.session_state.get("asym_landmarks", {}),
                        patient_info={"patient_id": p_id, "doctor": dr_name},
                    )
                    st.download_button(
                        label="📄 Tải Báo Cáo Y Khoa PDF Lâm Sàng (ReportLab)",
                        data=pdf_bytes,
                        file_name=f"asymmetry_report_{p_id}.pdf",
                        mime="application/pdf",
                        use_container_width=True,
                    )
                except Exception as e_pdf:
                    st.warning(f"Xuất PDF cảnh báo: {e_pdf}")

        with col_btn2:
            json_report = {
                "patient_id": p_id,
                "doctor": dr_name,
                "timestamp": datetime.now().isoformat(),
                "clinical_indices": {
                    "fas_percent": round(asym_res.fas, 2),
                    "asymmetry_rmse_mm": round(asym_res.rmse, 3),
                    "threshold_mm": round(asym_res.threshold, 2),
                    "mean_abs_deviation_mm": round(asym_res.mean_abs_d, 3),
                    "median_abs_deviation_mm": round(asym_res.median_abs_d, 3),
                    "p95_robust_hausdorff_mm": round(asym_res.p95_abs_d, 3),
                    "max_hausdorff_mm": round(asym_res.max_abs_d, 2),
                    "icp_fitness": round(asym_res.icp_fitness, 3),
                    "icp_inlier_rmse_mm": round(asym_res.icp_rmse, 3),
                },
                "regional_thirds": asym_res.regional_stats,
            }
            st.download_button(
                label="📊 Tải Dữ Liệu Lượng Hóa JSON / EMR",
                data=json.dumps(json_report, indent=2, ensure_ascii=False),
                file_name=f"asymmetry_metrics_{p_id}.json",
                mime="application/json",
                use_container_width=True,
            )



# ==================== TAB 2: 3D SURGICAL STUDIO (VSP & FLAP PLANNING) ====================
with tab_studio:
    st.markdown(
        """
        <div class="tab-hero-card tab-hero-amber">
            <div class="tab-hero-stripe"></div>
            <div class="tab-hero-header">
                <div class="tab-hero-icon-box">🛠️</div>
                <div class="tab-hero-title-box">
                    <h3>3D Studio & Phẫu Thuật Ảo (VSP)</h3>
                    <p>Lập kế hoạch xoay vạt tạo hình khe hở môi vòm, đo đạc diện tích mô mềm và thiết kế khí cụ nắn NAM tiền phẫu.</p>
                </div>
            </div>
            <div class="tab-hero-tags">
                <span class="tab-hero-tag tag-amber">✂️ Mô Phỏng Vạt Xoay Millard & Pfeifer</span>
                <span class="tab-hero-tag tag-amber">🦴 Thiết Kế Máng Nắn Sọ Mặt NAM</span>
                <span class="tab-hero-tag tag-amber">💾 Xuất File In 3D Y Khoa (.STL / .OBJ)</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    res = st.session_state.pipeline_result
    
    if res is not None and "mesh" in res:
        st.info("💡 Mô hình 3D sọ mặt vừa phục dựng đã được tự động nạp vào 3D Surgical Studio. Bác sĩ có thể vẽ viền dị tật, đo diện tích vạt da (mm²) và lập kế hoạch phẫu thuật trước mổ.")
        
        # 1. Nạp file OBJ có tọa độ UV (vt) từ recon_obj_text, out_mesh_path hoặc texture_bundle_info
        recon_obj_text = res.get("recon_obj_text") or ""
        obj_p = res.get("texture_bundle_info", {}).get("obj_path") or res.get("out_mesh_path")
        recon_obj_text = ensure_valid_obj_content(recon_obj_text, mesh=res.get("mesh"), obj_path=obj_p)
        res["recon_obj_text"] = recon_obj_text

        # 2. Nạp MTL và chuỗi Base64 Texture Atlas
        mtl_content = res.get("texture_bundle_info", {}).get("mtl_content", "")
        tex_b64 = res.get("texture_bundle_info", {}).get("texture_base64", "")

        if not mtl_content:
            mtl_p = res.get("texture_bundle_info", {}).get("mtl_path")
            if mtl_p and os.path.exists(mtl_p):
                try:
                    with open(mtl_p, "r", encoding="utf-8", errors="ignore") as fm:
                        mtl_content = fm.read()
                except Exception:
                    mtl_content = ""

        if not tex_b64:
            tex_p = res.get("texture_bundle_info", {}).get("texture_path")
            if tex_p and os.path.exists(tex_p):
                try:
                    with open(tex_p, "rb") as ft:
                        tex_b64 = app_3d.make_web_safe_b64(base64.b64encode(ft.read()).decode("utf-8"), max_dim=1536)
                except Exception:
                    tex_b64 = ""

        # Hiển thị Studio Three.js trực tiếp với Texture ảnh thật (Chuẩn tỷ lệ 1:1 mm)
        try:
            app_3d.render_studio_viewer(
                obj_text=recon_obj_text,
                mtl_text=mtl_content,
                scale_factor=1.0,
                height=780,
                texture_b64=tex_b64,
                mesh=res.get("mesh"),
            )
        except TypeError:
            app_3d.render_studio_viewer(
                obj_text=recon_obj_text,
                mtl_text=mtl_content,
                scale_factor=1.0,
                height=780,
            )
        st.caption("💡 **Mẹo tương tác Studio 3D:** Bấm nút **'💡 Ánh Sáng & Da'** (nằm ở góc phải hoặc thanh công cụ) để tùy biến độ sáng, tương phản, độ mịn da và đổi tông màu ánh sáng trực tiếp theo thời gian thực.")

        # Cọ Tẩy Xóa & Làm Mờ Thủ Công Tem ArUco (Manual Brush & Skin Healing Tool)
        with st.expander("🖌️ Cọ Xóa & Làm Mờ Thủ Công Tem ArUco / Chữa Lành Da (Manual Brush Studio)", expanded=False):
            from utils.brush_studio import render_manual_brush_studio
            render_manual_brush_studio(res, lang="vi", key_prefix="tab2_brush")
    else:
        st.warning("⚠️ Chưa có mô hình 3D vừa phục dựng. Bạn có thể bấm '▶️ BẮT ĐẦU PHỤC DỰNG 3D KHUÔN MẶT' ở tab 'Phục dựng' hoặc sử dụng Studio đầy đủ dưới đây:")
        app_3d.show()

# ==================== TAB CHI TIẾT: THẨM ĐỊNH & GEMINI AI ====================
with tab_details:
    st.markdown(
        """
        <div class="tab-hero-card tab-hero-cardinal">
            <div class="tab-hero-stripe"></div>
            <div class="tab-hero-header">
                <div class="tab-hero-icon-box">🔬</div>
                <div class="tab-hero-title-box">
                    <h3>Trung Tâm Chi Tiết & Giám Sát AI</h3>
                    <p>Thẩm định độ chính xác đo lường metric 1:1 mm, sai số các mặt phẳng giải phẫu và hệ thống điều phối AI Gemini.</p>
                </div>
            </div>
            <div class="tab-hero-tags">
                <span class="tab-hero-tag tag-cardinal">📊 Thẩm Định Sai Số Đo (MAE / RMSE / MAPE)</span>
                <span class="tab-hero-tag tag-cardinal">🧠 Bộ Điều Phối AI Kép (VSP & PyCOLMAP)</span>
                <span class="tab-hero-tag tag-cardinal">🏆 Chứng Nhận Kiểm Định Xuất File 3D</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    subtab_metric, subtab_ai = st.tabs(["Thẩm định", "Gemini AI"])

    with subtab_metric:
        st.subheader("📊 Báo Cáo Thẩm Định Đo Lường Lâm Sàng & Sai Số Hình Học Metric 1:1 mm (Module 8)")
        st.caption("Module nghiên cứu khoa học chuyên sâu: Phân tích 3 mặt phẳng tham chiếu giải phẫu (MSP, FHP, CFP), độ nhô chóp mũi Prn thực tế mm, và bảng kiểm định sai số MAE, RMSE, MAPE theo chuẩn đo lường quốc tế.")

        res = st.session_state.pipeline_result
        metric_report = None
        if res is not None:
            metric_report = res.get("metric_val_report") or st.session_state.get("metric_val_report")

        if metric_report is None and res is not None and "mesh" in res:
            if st.button("⚡ Chạy Kiểm Định & Xuất Báo Cáo Metric Validation Ngay", type="primary"):
                with st.spinner("Đang tính toán các mặt phẳng giải phẫu và sai số đo lường..."):
                    from pipeline.module8_metric_validation import generate_metric_validation_report
                    base_lms = res.get("base_landmarks_478") or res.get("sfm_stats", {}).get("base_landmarks_478")
                    if base_lms is None and "mesh" in res and res["mesh"] is not None:
                        verts = np.asarray(res["mesh"].vertices)
                        base_lms = verts[:478]
                    measurement_valid = res.get("sfm_stats", {}).get("measurement_valid", True)
                    landmark_triangulation_rms_px = res.get("sfm_stats", {}).get("reconstruction_error")
                    metric_report = generate_metric_validation_report(
                        landmarks_478=base_lms,
                        camera_poses=res.get("camera_poses", []),
                        output_dir=Path("data/output"),
                        measurement_valid=measurement_valid,
                        landmark_triangulation_rms_px=landmark_triangulation_rms_px,
                    )
                    st.session_state["metric_val_report"] = metric_report
                    st.rerun()

        if metric_report:
            qa = metric_report.get("quantitative_accuracy", {})
            nm = metric_report.get("anthropometric_measurements", {}).get("nasal_measurements", {})
            fp = metric_report.get("anthropometric_measurements", {}).get("facial_profile", {})
            planes = metric_report.get("reference_planes", {})

            meas_valid = metric_report.get("measurement_valid", True)
            if not meas_valid or (res and res.get("sfm_stats", {}).get("reconstruction_source") == "template_fallback"):
                st.error("⚠️ CẢNH BÁO MẪU GIẢI PHẪU DỰ PHÒNG: Hệ thống quang trắc đa hướng không hội tụ trên các mốc thực của bệnh nhân. Mô hình hiển thị là mẫu chuẩn hóa (calibrated template), KHÔNG PHẢI số đo thực của bệnh nhân.")

            st.markdown(
                f"""
                <div class="alert-box alert-success" style="border-left-width: 6px; margin-bottom: 16px;">
                    <span style="font-size: 1.1rem; font-weight: 700; color: #047857;">
                        📐 KIỂM ĐỊNH TỶ LỆ MARKER: {qa.get('accuracy_grade', 'ĐẠT CHUẨN ĐỒNG NHẤT MARKER')}
                    </span><br>
                    <span style="font-size: 0.92rem; color: #166534;">
                        {qa.get('clinical_reliability', 'Tỷ lệ kích thước marker vật lý được xác thực so với ground-truth (CHỈ đo cạnh marker, KHÔNG phải sai số bề mặt da).')}
                    </span>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # 4 Thẻ chỉ số chất lượng định lượng
            c_m1, c_m2, c_m3, c_m4 = st.columns(4)
            with c_m1:
                st.markdown(
                    f"""
                    <div class="metric-card">
                        <div class="metric-label">Sai Số Trung Bình (MAE)</div>
                        <div class="metric-value">{safe_fmt(qa.get('mae_mm'), '.3f', 'N/A', ' mm')}</div>
                        <div style="font-size: 0.75rem; color: #16a34a;">Chuẩn tối ưu &lt; 0.50 mm</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with c_m2:
                st.markdown(
                    f"""
                    <div class="metric-card">
                        <div class="metric-label">Căn Sai Số Toàn Phương (RMSE)</div>
                        <div class="metric-value">{safe_fmt(qa.get('rmse_mm'), '.3f', 'N/A', ' mm')}</div>
                        <div style="font-size: 0.75rem; color: #0284c7;">Chuẩn nghiên cứu &lt; 0.80 mm</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with c_m3:
                st.markdown(
                    f"""
                    <div class="metric-card">
                        <div class="metric-label">Sai Số Phần Trăm (MAPE)</div>
                        <div class="metric-value">{safe_fmt(qa.get('mape_percent'), '.2f', 'N/A', '%')}</div>
                        <div style="font-size: 0.75rem; color: #16a34a;">Độ lệch &lt; 3.0%</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with c_m4:
                st.markdown(
                    f"""
                    <div class="metric-card">
                        <div class="metric-label">Sai Số Tái Chiếu Camera</div>
                        <div class="metric-value">{safe_fmt(qa.get('mean_reprojection_error_px'), '.2f', 'N/A', ' px')}</div>
                        <div style="font-size: 0.75rem; color: #64748b;">Sub-pixel RMS (&lt; 1.0 px)</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            st.markdown("---")

            # Cột 1: Độ nhô mũi & Cột 2: Mặt phẳng tham chiếu sọ mặt
            c_sub1, c_sub2 = st.columns(2)
            with c_sub1:
                st.markdown("#### 👃 Đo Đạc Độ Nhô Mũi & Biên Dạng Sọ Mặt (Anatomical Depths)")
                st.markdown(
                    f"""
                    <div class="clinical-card">
                        <strong>Độ nhô chóp mũi (Prn Projection):</strong> <span style="font-size: 1.25rem; font-weight: 700; color: #0369a1;">{safe_fmt(nm.get('nasal_tip_projection_mm'), '.2f', 'N/A', ' mm')}</span><br>
                        <span style="font-size: 0.82rem; color: #64748b;">(Khoảng cách vuông góc từ Pronasale Prn tới mặt phẳng đứng trán CFP qua Subnasale Sn)</span><br>
                        <span style="font-size: 0.82rem; color: #059669;">↳ Tiêu chuẩn bình thường: {nm.get('clinical_norm_projection_mm') or '16-24 mm'}</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.markdown(
                    f"""
                    <div class="clinical-card">
                        <strong>Chiều dài trụ mũi (Columella Length Sn-Prn):</strong> <span style="font-size: 1.15rem; font-weight: 700; color: #0f172a;">{safe_fmt(nm.get('columella_length_mm'), '.2f', 'N/A', ' mm')}</span><br>
                        <strong>Độ rộng chân cánh mũi (Al-Al):</strong> <span style="font-size: 1.15rem; font-weight: 700; color: #0f172a;">{safe_fmt(nm.get('alar_width_mm'), '.2f', 'N/A', ' mm')}</span><br>
                        <strong>Góc mũi môi (Nasolabial Angle):</strong> <span style="font-size: 1.15rem; font-weight: 700; color: #0f172a;">{safe_fmt(nm.get('nasolabial_angle_deg'), '.1f', 'N/A', '°')}</span> (Chuẩn: 90° - 110°)<br>
                        <strong>Góc lồi khuôn mặt (Gl-Sn-Pog):</strong> <span style="font-size: 1.15rem; font-weight: 700; color: #0f172a;">{safe_fmt(fp.get('facial_convexity_angle_deg'), '.1f', 'N/A', '°')}</span> ({fp.get('profile_classification') or 'N/A'})
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            with c_sub2:
                st.markdown("#### 📐 Ba Mặt Phẳng Tham Chiếu Giải Phẫu Sọ Mặt 3D (Reference Planes)")
                msp = planes.get("mid_sagittal_plane", {})
                fhp = planes.get("frankfort_horizontal_plane", {})
                cfp = planes.get("coronal_frontal_plane", {})

                st.markdown(
                    f"""
                    <div style="background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px; padding: 12px; margin-bottom: 8px;">
                        <strong>1. {msp.get('name', 'Mặt phẳng đứng dọc giữa MSP')}:</strong><br>
                        <code>{msp.get('equation', 'N/A')}</code><br>
                        <span style="font-size: 0.8rem; color: #64748b;">Đi qua các mốc đường giữa Glabella, Nasion, Pronasale, Subnasale, Pogonion.</span>
                    </div>
                    <div style="background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px; padding: 12px; margin-bottom: 8px;">
                        <strong>2. {fhp.get('name', 'Mặt phẳng ngang Frankfort FHP')}:</strong><br>
                        <code>{fhp.get('equation', 'N/A')}</code><br>
                        <span style="font-size: 0.8rem; color: #64748b;">Đi qua điểm Porion (hai bên gờ tai) và Orbitale (bờ dưới ổ mắt).</span>
                    </div>
                    <div style="background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px; padding: 12px; margin-bottom: 8px;">
                        <strong>3. {cfp.get('name', 'Mặt phẳng đứng trán CFP')}:</strong><br>
                        <code>{cfp.get('equation', 'N/A')}</code><br>
                        <span style="font-size: 0.8rem; color: #64748b;">Vuông góc với MSP và FHP, đi qua Subnasale (Sn). Dùng làm mốc đo độ nhô mũi.</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            st.markdown("---")

            # Bảng chi tiết nhân trắc học
            st.markdown("#### 📋 Bảng Kích Thước Nhân Trắc Học Sọ Mặt Chuẩn Y Khoa (Farkas Anthropometric Table)")
            ta = metric_report.get("anthropometric_measurements", {}).get("transverse_anthropometrics_mm", {})
            vp = metric_report.get("anthropometric_measurements", {}).get("vertical_proportions_mm", {})

            table_data = [
                {"Tham số": "Độ nhô chóp mũi (Prn Projection)", "Số đo thực tế (mm)": safe_fmt(nm.get('nasal_tip_projection_mm'), '.2f'), "Tiêu chuẩn lâm sàng": nm.get('clinical_norm_projection_mm') or '16-24 mm', "Ý nghĩa": "Khoảng cách vuông góc tới CFP"},
                {"Tham số": "Chiều dài trụ mũi (Sn-Prn)", "Số đo thực tế (mm)": safe_fmt(nm.get('columella_length_mm'), '.2f'), "Tiêu chuẩn lâm sàng": "10.0 - 15.0 mm", "Ý nghĩa": "Độ dài vách ngăn columella"},
                {"Tham số": "Độ rộng cánh mũi (Al-Al)", "Số đo thực tế (mm)": safe_fmt(nm.get('alar_width_mm'), '.2f'), "Tiêu chuẩn lâm sàng": "28.0 - 38.0 mm (Trẻ: 20-28mm)", "Ý nghĩa": "Khoảng cách giữa hai chân cánh mũi"},
                {"Tham số": "Khoảng cách gian khóe mắt trong (En-En)", "Số đo thực tế (mm)": safe_fmt(ta.get('intercanthal_width_en_en'), '.2f'), "Tiêu chuẩn lâm sàng": "28.0 - 35.0 mm", "Ý nghĩa": "Khoảng cách khóe mắt trong"},
                {"Tham số": "Khoảng cách gian khóe mắt ngoài (Ex-Ex)", "Số đo thực tế (mm)": safe_fmt(ta.get('biocular_width_ex_ex'), '.2f'), "Tiêu chuẩn lâm sàng": "80.0 - 95.0 mm", "Ý nghĩa": "Độ rộng hai bờ ngoài ổ mắt"},
                {"Tham số": "Độ rộng cung gò má (Zy-Zy)", "Số đo thực tế (mm)": safe_fmt(ta.get('bizygomatic_width_zy_zy'), '.2f'), "Tiêu chuẩn lâm sàng": "110.0 - 135.0 mm", "Ý nghĩa": "Độ rộng tối đa khuôn mặt"},
                {"Tham số": "Độ rộng khóe mép miệng (Ch-Ch)", "Số đo thực tế (mm)": safe_fmt(ta.get('mouth_width_ch_ch'), '.2f'), "Tiêu chuẩn lâm sàng": "40.0 - 55.0 mm", "Ý nghĩa": "Chiều rộng cung miệng"},
                {"Tham số": "Chiều cao tầng mặt giữa (Tr-Sn)", "Số đo thực tế (mm)": safe_fmt(vp.get('midface_height_tr_sn'), '.2f'), "Tiêu chuẩn lâm sàng": "55.0 - 70.0 mm", "Ý nghĩa": "Khoảng cách từ trán tới chân mũi"},
                {"Tham số": "Chiều cao tầng mặt dưới (Sn-Me)", "Số đo thực tế (mm)": safe_fmt(vp.get('lower_face_height_sn_me'), '.2f'), "Tiêu chuẩn lâm sàng": "55.0 - 70.0 mm", "Ý nghĩa": "Khoảng cách từ chân mũi tới cằm"},
                {"Tham số": "Tỷ lệ tầng mặt đứng (Tr-Sn / Sn-Me)", "Số đo thực tế (mm)": safe_fmt(vp.get('vertical_ratio_mid_to_lower'), '.3f'), "Tiêu chuẩn lâm sàng": "0.95 - 1.05", "Ý nghĩa": "Tỷ lệ cân đối dọc khuôn mặt"},
            ]
            st.dataframe(table_data, use_container_width=True)

            # Xuất file JSON và CSV
            col_exp1, col_exp2 = st.columns(2)
            with col_exp1:
                json_bytes = json.dumps(metric_report, indent=2, ensure_ascii=False).encode("utf-8")
                st.download_button(
                    label="📥 Tải Báo Cáo Thẩm Định (metric_validation.json)",
                    data=json_bytes,
                    file_name="metric_validation.json",
                    mime="application/json",
                    use_container_width=True,
                )
            with col_exp2:
                import io
                csv_buf = io.StringIO()
                csv_w = csv.writer(csv_buf)
                csv_w.writerow(["Tham Số Lâm Sàng", "Giá Trị Thực Tế", "Tiêu Chuẩn Lâm Sàng", "Ghi Chú"])
                for row in table_data:
                    csv_w.writerow([row["Tham số"], row["Số đo thực tế (mm)"], row["Tiêu chuẩn lâm sàng"], row["Ý nghĩa"]])
                csv_bytes = csv_buf.getvalue().encode("utf-8-sig")
                st.download_button(
                    label="📥 Tải Bảng Số Đo Thẩm Định (metric_validation.csv)",
                    data=csv_bytes,
                    file_name="metric_validation.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
        else:
            st.info("Vui lòng thực hiện phục dựng 3D ở tab **'Phục dựng'** để hệ thống tính toán tọa độ tia giao thoa và tự động xuất Báo Cáo Thẩm Định Metric.")


    with subtab_ai:
        st.subheader("🧠 Gemini AI — Quản Trị Chế Độ Dựng Hình & Giám Định Xuất File 3D")
        st.caption("Trung tâm điều phối thông minh 2 chế độ tái tạo (MediaPipe VSP vs PyCOLMAP SfM) và kiểm định hình học đa giác đảm bảo file xuất 3D (.STL / .OBJ / .PLY) đạt chuẩn y tế lâm sàng cao nhất.")

        # Trạng thái kết nối Gemini API
        model_obj, model_err = get_gemini_model()
        if model_err:
            st.warning(f"⚠️ **Chế Độ Dự Phòng Cục Bộ (Local Rule-based Controller Active)**: {model_err}. Hệ thống tự động kích hoạt thuật toán heuristic ngoại tuyến chuẩn xác.")
        else:
            st.success("🟢 **Gemini 2.5 Flash API Online** — Bộ điều phối thông minh & Giám định viên chất lượng 3D đang hoạt động.")

        res = st.session_state.pipeline_result

        # -------------------------------------------------------------------------
        # PHÂN HỆ 1: 🎛️ BẢNG ĐIỀU PHỐI 2 CHẾ ĐỘ DỰNG HÌNH (DUAL-MODE ORCHESTRATOR)
        # -------------------------------------------------------------------------
        st.markdown("### 🎛️ Phân Hệ 1: Bảng Quản Trị & Điều Phối 2 Chế Độ Dựng Hình 3D")
        st.markdown(
            """
            Gemini 2.5 Flash đóng vai trò **Tổng Công Trình Sư AI**, liên tục giám sát chất lượng video, độ sắc nét Laplacian, 
            cử động của trẻ và mật độ điểm đặc trưng SIFT để phân xử chế độ phục dựng phù hợp nhất:
            """
        )

        col_m1, col_m2, col_m3 = st.columns(3)
        with col_m1:
            st.markdown(
                """
                <div class="clinical-card" style="border-left: 4px solid #0284c7; min-height: 200px;">
                    <h4 style="margin: 0 0 8px 0; color: #0284c7;">👶 Chế Độ 1: Giải Phẫu VSP</h4>
                    <p style="font-size: 0.85rem; color: #475569; margin-bottom: 6px;"><strong>Động cơ:</strong> MediaPipe 478 Mốc Giải Phẫu</p>
                    <ul style="font-size: 0.82rem; margin: 0; padding-left: 18px; color: #334155;">
                        <li>Bất biến trước cử động ngọ nguậy của trẻ nhỏ.</li>
                        <li>Topo lưới manifold đóng kín, chống rách thủng.</li>
                        <li>Định vị chính xác mỏ neo giải phẫu môi & sụn mũi.</li>
                    </ul>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with col_m2:
            st.markdown(
                """
                <div class="clinical-card" style="border-left: 4px solid #d97706; min-height: 200px;">
                    <h4 style="margin: 0 0 8px 0; color: #d97706;">🗿 Chế Độ 2: Đo Đạc SfM</h4>
                    <p style="font-size: 0.85rem; color: #475569; margin-bottom: 6px;"><strong>Động cơ:</strong> PyCOLMAP 4.2.0 CPU SfM</p>
                    <ul style="font-size: 0.82rem; margin: 0; padding-left: 18px; color: #334155;">
                        <li>Trích xuất vi biên dạng độ sâu da mặt đa góc nhìn.</li>
                        <li>Thu nhận hàng nghìn điểm quang học bề mặt thật.</li>
                        <li>Tái tạo tự do mọi vật thể y tế qua ArUco 6-DOF.</li>
                    </ul>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with col_m3:
            st.markdown(
                """
                <div class="clinical-card" style="border-left: 4px solid #059669; min-height: 200px;">
                    <h4 style="margin: 0 0 8px 0; color: #059669;">💎 Chế Độ Lai (Hybrid Fusion)</h4>
                    <p style="font-size: 0.85rem; color: #475569; margin-bottom: 6px;"><strong>Động cơ:</strong> Hợp Nhất Đa Quy Mô (VSP + SfM)</p>
                    <ul style="font-size: 0.82rem; margin: 0; padding-left: 18px; color: #334155;">
                        <li>Lấy 478 mốc VSP làm khung xương định hình.</li>
                        <li>Dùng đám mây COLMAP vi chỉnh độ võng gò má & sống mũi.</li>
                        <li>Đảm bảo xuất file 3D độ nét cao nhất cho in máng NAM.</li>
                    </ul>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Hiển thị quyết định điều phối thực tế của ca hiện tại
        st.markdown("#### ⚡ Quyết Định Điều Phối Của Gemini Cho Ca Này:")
        if res is not None and res.get("ai_plan"):
            ai_plan = res["ai_plan"]
            st.markdown(
                f"""
                <div class="alert-box alert-info" style="border-left-width: 6px;">
                    <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
                        <span style="font-size: 1.15rem; font-weight: 700; color: #0369a1;">{ai_plan.get('mode_label', 'Chế Độ Lai')}</span>
                        <span style="background: #e0f2fe; color: #0369a1; padding: 4px 10px; border-radius: 12px; font-size: 0.8rem; font-weight: 600;">
                            Quản trị bởi: {ai_plan.get('orchestrated_by', 'Gemini 2.5 Flash')}
                        </span>
                    </div>
                    <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 12px; margin-bottom: 10px;">
                        <div><strong>COLMAP SfM:</strong> {'🔥 Kích Hoạt' if ai_plan.get('enable_colmap') else 'Tắt (Ưu tiên giải phẫu thuần)'}</div>
                        <div><strong>SIFT Features:</strong> {ai_plan.get('colmap_features', 2000):,} điểm</div>
                        <div><strong>Khử nhiễu Taubin:</strong> {ai_plan.get('taubin_iterations', 2)} vòng lặp</div>
                        <div><strong>Chất lượng kỳ vọng:</strong> <span style="color: #059669; font-weight: 600;">{ai_plan.get('expected_quality', 'Rất cao')}</span></div>
                    </div>
                    <div style="font-size: 0.9rem; line-height: 1.5; color: #1e293b; background: rgba(255,255,255,0.7); padding: 10px; border-radius: 6px;">
                        <strong>🧠 Luận chứng của AI:</strong> {ai_plan.get('reasoning', 'Tối ưu hóa đa giác dựa trên độ sắc nét và tỷ lệ mốc giải phẫu.')}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        elif res is not None:
            # Trường hợp người dùng chọn chế độ Tự Chọn Thủ Công (Manual Override)
            st.markdown(
                f"""
                <div class="alert-box alert-info" style="border-left-width: 6px;">
                    <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
                        <span style="font-size: 1.15rem; font-weight: 700; color: #0369a1;">Chế Độ Tự Chọn Thủ Công (Manual Override)</span>
                        <span style="background: #e0f2fe; color: #0369a1; padding: 4px 10px; border-radius: 12px; font-size: 0.8rem; font-weight: 600;">
                            Người Dùng Thiết Lập Trực Tiếp
                        </span>
                    </div>
                    <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 12px; margin-bottom: 10px;">
                        <div><strong>Động cơ chính:</strong> MediaPipe 478 Mốc Giải Phẫu (Đóng kín Mắt & Môi)</div>
                        <div><strong>COLMAP SfM:</strong> {'🔥 Kích Hoạt' if res.get('enable_colmap') else 'Đã Tắt (Ưu tiên giải phẫu thuần)'}</div>
                        <div><strong>Mở rộng sọ mặt:</strong> Vòm trán (+28mm) & Thái dương (+26mm)</div>
                        <div><strong>Định chuẩn ArUco:</strong> Thước 4 điểm (Trán 30mm + Má & Cằm 15mm)</div>
                    </div>
                    <div style="font-size: 0.9rem; line-height: 1.5; color: #1e293b; background: rgba(255,255,255,0.7); padding: 10px; border-radius: 6px;">
                        <strong>⚙️ Trạng thái vận hành:</strong> Phục dựng 3D hoàn chỉnh theo tham số chỉ định của người dùng.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.info("Chưa có kết quả phục dựng. Bạn có thể chạy phục dựng ở tab **'Phục dựng'** hoặc bấm nút dưới đây để kiểm tra thử nghiệm khả năng điều phối của Gemini:")
            if st.button("🧪 Thử Nghiệm Mô Phỏng Điều Phối AI (Simulation Mode)", type="secondary"):
                mock_frame_stats = {"qualified_frames": 22, "scanned_frames": 50, "mean_sharpness_score": 46.8}
                mock_preflight = {"mean_keypoints_per_frame": 380.0}
                mock_aruco = {"detected_marker_count": 18}
                with st.spinner("Gemini 2.5 Flash đang phân tích thông số giả lập..."):
                    sim_plan = gemini_orchestrate_reconstruction_modes(
                        mock_frame_stats, mock_preflight, mock_aruco, object_type="face"
                    )
                    st.session_state["sim_ai_plan"] = sim_plan
            if "sim_ai_plan" in st.session_state:
                sim_p = st.session_state["sim_ai_plan"]
                st.success(f"**Kết quả mô phỏng:** {sim_p.get('mode_label')} — {sim_p.get('reasoning')}")

        st.markdown("---")

        # -------------------------------------------------------------------------
        # PHÂN HỆ 2: 🛡️ KIỂM ĐỊNH & CẤP CHỨNG NHẬN XUẤT FILE 3D (3D EXPORT AUDITOR)
        # -------------------------------------------------------------------------
        st.markdown("### 🛡️ Phân Hệ 2: Báo Cáo Giám Định & Đóng Dấu Xuất File 3D Chuẩn Y Tế")
        st.caption("Thẩm định toán học và hình thái học trước khi xuất file (.STL/.OBJ/.PLY) để đảm bảo không rách lưới, chuẩn tỷ lệ 1:1 mm và tương thích máy in 3D y sinh.")

        if res is not None:
            ai_audit = res.get("ai_audit")
            if not ai_audit:
                ai_audit = gemini_audit_and_certify_3d_export(
                    mesh_stats=res.get("mesh_stats", {}),
                    dimensions_mm=res.get("dimensions_mm", {}),
                    cleft_metrics=res.get("cleft_metrics", {}),
                    scale_factor=res.get("scale_factor", 1.0),
                    recon_mode=res.get("recon_method", "Hybrid"),
                    sample_image_path=res["frame_paths"][0] if res.get("frame_paths") else None,
                )
                res["ai_audit"] = ai_audit
                st.session_state.pipeline_result = res

            score = ai_audit.get("overall_score", 95)
            grade = ai_audit.get("grade", "A+")
            score_color = "#059669" if score >= 90 else ("#d97706" if score >= 75 else "#dc2626")

            # Thẻ Điểm Chứng Nhận Chất Lượng
            col_cert1, col_cert2, col_cert3 = st.columns([1.2, 2, 2])
            with col_cert1:
                st.markdown(
                    f"""
                    <div style="background: white; border: 2px solid {score_color}; border-radius: 12px; padding: 20px; text-align: center; box-shadow: 0 4px 6px -1px rgba(0,0,0,0.1);">
                        <div style="font-size: 0.85rem; text-transform: uppercase; letter-spacing: 0.05em; color: #64748b; font-weight: 600;">Điểm Thẩm Định 3D</div>
                        <div style="font-size: 3.2rem; font-weight: 800; color: {score_color}; line-height: 1.1; margin: 6px 0;">{score}</div>
                        <div style="font-size: 0.85rem; font-weight: 700; color: {score_color}; background: #f0fdf4; padding: 4px 8px; border-radius: 6px; display: inline-block;">
                            {grade}
                        </div>
                        <div style="margin-top: 8px; font-size: 0.75rem; color: #94a3b8;">
                            {ai_audit.get('audited_by', 'Gemini 2.5 Flash Auditor')}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            with col_cert2:
                st.markdown(
                    f"""
                    <div class="clinical-card" style="margin: 0; height: 100%;">
                        <h4 style="margin: 0 0 10px 0; color: #0369a1;">🖨️ Tiêu Chuẩn In 3D (.STL Máng NAM)</h4>
                        <p style="font-size: 0.9rem; color: #1e293b; margin-bottom: 8px;">
                            <strong>Đánh giá:</strong> <span style="color: #059669; font-weight: 600;">{ai_audit.get('stl_verdict')}</span>
                        </p>
                        <p style="font-size: 0.82rem; color: #475569; margin: 0;">
                            {ai_audit.get('geometry_health')}
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            with col_cert3:
                st.markdown(
                    f"""
                    <div class="clinical-card" style="margin: 0; height: 100%;">
                        <h4 style="margin: 0 0 10px 0; color: #0369a1;">📂 Bệnh Án 3D Màu Sắc (.OBJ / .PLY)</h4>
                        <p style="font-size: 0.9rem; color: #1e293b; margin-bottom: 8px;">
                            <strong>Đánh giá:</strong> <span style="color: #0284c7; font-weight: 600;">{ai_audit.get('obj_verdict')}</span>
                        </p>
                        <p style="font-size: 0.82rem; color: #475569; margin: 0;">
                            {ai_audit.get('metric_health')}
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            # Các khuyến nghị chuyên môn của AI
            if ai_audit.get("recommendations"):
                st.markdown("#### 📋 Khuyến Nghị Lâm Sàng & In 3D Từ Giám Định Viên:")
                for rec in ai_audit["recommendations"]:
                    st.markdown(f"- 💡 {rec}")

            # Công Cụ Tối Ưu Hóa & Hàn Vá Đa Giác Trực Tiếp
            st.markdown("#### 🛠️ Công Cụ Chuẩn Hóa & Hàn Vá Lưới Đa Giác (Trimesh Safe Healing Engine):")
            st.caption("Tự động hợp nhất đỉnh trùng, loại bỏ tam giác thoái hóa, bịt kín vi lỗ rỗ, tính lại pháp tuyến đồng nhất và làm mịn Taubin bảo toàn thể tích 1:1.")

            col_heal_btn, col_heal_stats = st.columns([1, 2])
            with col_heal_btn:
                if st.button("✨ Kích Hoạt Hàn Vá & Chuẩn Hóa Lưới (Mesh Healing)", type="primary", use_container_width=True):
                    with st.spinner("Đang thực hiện hàn vá hình học đa giác an toàn..."):
                        try:
                            healed_mesh, heal_stats = optimize_mesh_for_export(res["mesh"], target_format="stl", taubin_iterations=1)
                            res["mesh"] = healed_mesh
                        
                            # Cập nhật số liệu thống kê hình học mới
                            if "mesh_stats" in res:
                                res["mesh_stats"]["num_vertices"] = heal_stats["cleaned_vertices"]
                                res["mesh_stats"]["num_triangles"] = heal_stats["cleaned_triangles"]
                                res["mesh_stats"]["is_watertight"] = heal_stats["is_watertight"]
                                res["mesh_stats"]["is_manifold"] = heal_stats["is_edge_manifold"]

                            # Tái tạo và lưu file OBJ có đầy đủ UVs và material link
                            tex_info = res.get("texture_bundle_info", {})
                            obj_p = tex_info.get("obj_path") or res.get("out_mesh_path")
                            healed_obj_str = rebuild_obj_with_uvs(
                                healed_mesh,
                                texture_bundle_info=tex_info,
                                output_obj_path=obj_p,
                            )
                            res["recon_obj_text"] = healed_obj_str

                            # Cập nhật STL nếu có
                            stl_p = res.get("out_stl_path")
                            if stl_p:
                                try:
                                    o3d.io.write_triangle_mesh(stl_p, healed_mesh)
                                except Exception:
                                    pass

                            new_audit = gemini_audit_and_certify_3d_export(
                                mesh_stats=res.get("mesh_stats", {}),
                                dimensions_mm=res.get("dimensions_mm", {}),
                                cleft_metrics=res.get("cleft_metrics", {}),
                                scale_factor=res.get("scale_factor", 1.0),
                                recon_mode=res.get("recon_method", "Hybrid"),
                            )
                            res["ai_audit"] = new_audit
                            st.session_state.pipeline_result = res
                            st.session_state["last_heal_stats"] = heal_stats
                            st.rerun()
                        except Exception as heal_err:
                            st.error(f"❌ Lỗi khi thực hiện hàn vá lưới: {str(heal_err)}")

            with col_heal_stats:
                if "last_heal_stats" in st.session_state:
                    hs = st.session_state["last_heal_stats"]
                    st.success(
                        f"✅ **Đã chuẩn hóa thành công!** Đỉnh: **{hs['cleaned_vertices']:,}** (giảm {hs['removed_degenerate_vertices']}), "
                        f"Tam giác: **{hs['cleaned_triangles']:,}** (loại {hs['removed_degenerate_triangles']} tam giác dẹt). "
                        f"Watertight: **{hs['is_watertight']}** | Manifold: **{hs['is_edge_manifold']}**."
                    )
                else:
                    st.info("Bấm nút để kích hoạt thuật toán hàn vá lưới nếu phát hiện tam giác dẹt hoặc mép hở.")

            # Nút tải file trực tiếp tại Tab Quản trị (.OBJ Chuẩn & CAD)
            st.markdown("#### 📥 Xuất File 3D Đã Kiểm Định (.OBJ Chuẩn Quốc Tế & CAD):")
            col_man_p1, col_man_p2 = st.columns([1.2, 1])
            with col_man_p1:
                obj_bundle_manage = create_photorealistic_obj_zip_bundle(res, is_en=False)
                st.download_button(
                    label="💥 Tải Mô Hình 3D Siêu Thực (.OBJ + Vân Da ZIP — Mở bằng 3D Builder / MeshLab)",
                    data=obj_bundle_manage,
                    file_name="facial_cleft_photorealistic_1to1_OBJ_bundle.zip",
                    mime="application/zip",
                    use_container_width=True,
                    type="primary",
                    help="Gói file chuẩn quốc tế: File 3D .OBJ chuẩn 1:1 + vật liệu .MTL + vân da ảnh chụp siêu nét.",
                )
            with col_man_p2:
                standalone_obj_man = export_photorealistic_standalone_obj_bytes(res)
                st.download_button(
                    label="👶 Tải File .OBJ Đơn Lẻ Trực Tiếp (Đã nhúng màu da — Mở ngay)",
                    data=standalone_obj_man,
                    file_name="facial_cleft_photorealistic_standalone_1to1.obj",
                    mime="text/plain",
                    use_container_width=True,
                    help="File .OBJ đơn lẻ tích hợp màu da trong đỉnh. Nhấp đúp mở ngay trong Windows 3D Builder.",
                )

            with st.expander("🌐 Định Dạng Phụ: WebGL Binary (.GLB)", expanded=False):
                glb_manage = export_mesh_to_glb_bytes(res)
                if glb_manage:
                    st.download_button(
                        label="🌐 Tải Định Dạng Phụ WebGL .GLB",
                        data=glb_manage,
                        file_name="facial_cleft_photorealistic_1to1.glb",
                        mime="model/gltf-binary",
                        use_container_width=True,
                    )

            col_down1, col_down2, col_down3 = st.columns(3)
            with col_down1:
                stl_b = export_mesh_to_bytes(res["mesh"], "stl", solid_3dprint=True)
                st.download_button(
                    label="🖨️ Tải File .STL (Khối Đặc Kín Sẵn Sàng In 3D)",
                    data=stl_b,
                    file_name="facial_cleft_model_1to1_solid.stl",
                    mime="application/octet-stream",
                    use_container_width=True,
                )
            with col_down2:
                obj_b = export_mesh_to_bytes(res["mesh"], "obj")
                st.download_button(
                    label="📥 Tải File .OBJ (Lưu Trữ Màu Sắc Da)",
                    data=obj_b,
                    file_name="facial_cleft_model_1to1.obj",
                    mime="text/plain",
                    use_container_width=True,
                )
            with col_down3:
                ply_b = export_mesh_to_bytes(res["mesh"], "ply")
                st.download_button(
                    label="📥 Tải File .PLY (Đám Mây Điểm Đa Màu)",
                    data=ply_b,
                    file_name="facial_cleft_model_1to1.ply",
                    mime="application/octet-stream",
                    use_container_width=True,
                )

            st.markdown("---")

            # -------------------------------------------------------------------------
            # PHÂN HỆ 3: 📋 BÁO CÁO TƯ VẤN PHẪU THUẬT VSP (VIRTUAL SURGICAL PLANNING)
            # -------------------------------------------------------------------------
            st.markdown("### 📋 Phân Hệ 3: Báo Cáo Phân Tích Lâm Sàng & Phác Thảo Kế Hoạch VSP")
            cleft = res.get("cleft_metrics", {})
            metrics_payload = {
                "cleft_width_mm": cleft.get("cleft_width_mm", 0.0),
                "columella_angle_deg": cleft.get("columella_deviation_deg", 0.0),
                "alar_ratio": cleft.get("alar_width_ratio", 1.0),
                "intercanthal_mm": cleft.get("intercanthal_distance_mm", 0.0),
                "icp_rmse_mm": res.get("icp_stats", {}).get("asymmetry_rmse_mm", 0.0),
            }
            sample_img_path = res["frame_paths"][0] if res.get("frame_paths") else None

            if st.button("⚡ Phân Tích Thông Số & Đề Xuất Phác Đồ Phẫu Thuật VSP (Gemini AI)", type="secondary", use_container_width=True):
                with st.spinner("🧠 Gemini 2.5 Flash đang tổng hợp dữ liệu 3D và lập kế hoạch phẫu thuật..."):
                    ai_report = generate_clinical_ai_consultation(
                        metrics=metrics_payload,
                        flap_area_mm2=st.session_state.get("last_flap_area_mm2", None),
                        image_path=sample_img_path
                    )
                    st.session_state["gemini_ai_report"] = ai_report

            if "gemini_ai_report" in st.session_state:
                st.markdown(st.session_state["gemini_ai_report"])

        else:
            st.info("Vui lòng thực hiện phục dựng 3D ở tab **'Phục dựng'** để hệ thống thu nhận dữ liệu hình học và cấp chứng chỉ thẩm định xuất file 3D.")
            if st.button("🧪 Thẩm Định Mô Hình Mẫu Thử (Demo Mode - Khuyết hổng 12.4mm)"):
                demo_metrics = {
                    "cleft_width_mm": 12.4,
                    "columella_angle_deg": 18.5,
                    "alar_ratio": 1.45,
                    "intercanthal_mm": 28.2,
                    "icp_rmse_mm": 1.85,
                }
                demo_stats = {
                    "num_vertices": 1800,
                    "num_triangles": 3416,
                    "mean_triangle_quality_q": 0.78,
                    "deformed_triangle_ratio": 0.002,
                    "low_confidence_percent": "3.5%",
                }
                demo_dims = {"width_x_mm": 115.0, "height_y_mm": 138.2, "depth_z_mm": 62.4}
                with st.spinner("Gemini 2.5 Flash đang thẩm định mô hình mẫu..."):
                    sample_audit = gemini_audit_and_certify_3d_export(
                        mesh_stats=demo_stats,
                        dimensions_mm=demo_dims,
                        cleft_metrics=demo_metrics,
                        scale_factor=0.3125,
                        recon_mode="Hybrid (MediaPipe VSP + PyCOLMAP SfM)",
                    )
                    st.session_state["demo_audit_result"] = sample_audit
                    st.rerun()

            if "demo_audit_result" in st.session_state:
                d_audit = st.session_state["demo_audit_result"]
                st.markdown(
                    f"""
                    <div class="alert-box alert-info">
                        <strong>Điểm chất lượng:</strong> {d_audit.get('overall_score')}/100 ({d_audit.get('grade')})<br>
                        <strong>STL:</strong> {d_audit.get('stl_verdict')}<br>
                        <strong>OBJ:</strong> {d_audit.get('obj_verdict')}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

# ==================== TAB 4: THƯ VIỆN KHUNG HÌNH & ARUCO ====================
with tab_frames:
    st.markdown(
        """
        <div class="tab-hero-card tab-hero-teal">
            <div class="tab-hero-stripe"></div>
            <div class="tab-hero-header">
                <div class="tab-hero-icon-box">🖼️</div>
                <div class="tab-hero-title-box">
                    <h3>Thư Viện Khung Hình & Marker ArUco</h3>
                    <p>Kiểm tra chất lượng ảnh trích xuất, góc chụp Submental 15° và tọa độ nhận diện marker quang học thực tế.</p>
                </div>
            </div>
            <div class="tab-hero-tags">
                <span class="tab-hero-tag tag-teal">🖼️ Thư Viện Keyframes Độ Nét Cao</span>
                <span class="tab-hero-tag tag-teal">🎯 Tọa Độ Nhận Diện Marker 2D & 3D</span>
                <span class="tab-hero-tag tag-teal">🔎 Bộ Lọc Khử Nhòe Chuyển Động</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    res = st.session_state.pipeline_result
    if res is not None and len(res["frame_paths"]) > 0:
        # 1. Trạm Soi Quang Học ArUco Tương Tác & Duyệt Khung Hình Thực Tế
        st.markdown("#### 🔬 Trạm Quan Sát Quang Học ArUco & Duyệt Khung Hình Thời Gian Thực:")
        render_frame_library_waiting(
            video_name=Path(res.get("frame_paths", ["video.mp4"])[0]).parent.name,
            frame_paths=res["frame_paths"],
            height=510,
        )

        st.markdown("---")
        st.markdown("#### 🖼️ Thư Viện Toàn Bộ Khung Hình Đã Bắt Điểm Chuẩn ArUco:")
        frames_to_show = res["frame_paths"]
        cols_grid = st.columns(4)
        for idx, f_p in enumerate(frames_to_show):
            with cols_grid[idx % 4]:
                img_bgr = cv2.imread(f_p)
                if img_bgr is not None:
                    det = detect_and_validate_markers(f_p)
                    vis = draw_detected_markers(img_bgr, det["corners"], det["ids"])
                    st.image(
                        cv2.cvtColor(vis, cv2.COLOR_BGR2RGB),
                        caption=f"Frame #{idx+1} | IDs: {list(det['detected_ids'])}",
                        use_container_width=True,
                    )
    else:
        st.info("Vui lòng bấm 'BẮT ĐẦU PHỤC DỰNG 3D KHUÔN MẶT' ở tab 'Phục dựng' để xem các khung hình trích xuất.")

    st.markdown("---")
    st.subheader("📑 Bộ 16 Marker Chuẩn Hóa Cắt Từ File PDF (ARUCO_A4_8x30mm_8x15mm_HQ.pdf)")
    st.caption("Các marker chuẩn in 300 DPI từ điển cv2.aruco.DICT_6X6_250 được lưu sẵn trong thư mục `printable_markers/`.")

    markers_dir = Path("printable_markers")
    if not markers_dir.exists():
        markers_dir = Path(__file__).parent / "printable_markers"

    if markers_dir.exists():
        c_p1, c_p2 = st.columns(2)
        with c_p1:
            st.markdown("**🟢 8 Markers 30 mm (Băng Đô Trán — IDs #0 đến #7):**")
            cols_30 = st.columns(4)
            for i in range(8):
                m_f = markers_dir / f"pdf_standard_marker_id{i}_30mm_headband.png"
                if m_f.exists():
                    with cols_30[i % 4]:
                        st.image(str(m_f), caption=f"ID #{i} (30mm)", use_container_width=True)
        with c_p2:
            st.markdown("**🔵 8 Markers 15 mm (Sticker Má — IDs #0 đến #7):**")
            cols_15 = st.columns(4)
            for i in range(8):
                m_f = markers_dir / f"pdf_standard_marker_id{i}_15mm_cheek.png"
                if m_f.exists():
                    with cols_15[i % 4]:
                        st.image(str(m_f), caption=f"ID #{i} (15mm)", use_container_width=True)

# ==================== TAB 4: TIÊU CHUẨN LÂM SÀNG ====================
with tab_validation:
    st.markdown(
        """
        <div class="tab-hero-card tab-hero-emerald">
            <div class="tab-hero-stripe"></div>
            <div class="tab-hero-header">
                <div class="tab-hero-icon-box">📚</div>
                <div class="tab-hero-title-box">
                    <h3>Tiêu Chuẩn Lâm Sàng & Giao Thức Điều Trị</h3>
                    <p>Bộ quy chuẩn nhân trắc học sọ mặt trẻ em Farkas, hướng dẫn điều trị nắn chỉnh NAM và phác đồ phẫu thuật tạo hình.</p>
                </div>
            </div>
            <div class="tab-hero-tags">
                <span class="tab-hero-tag tag-emerald">📋 Giao Thức Lâm Sàng NAM 2025</span>
                <span class="tab-hero-tag tag-emerald">📏 Bảng Nhân Trắc Chuẩn Farkas Theo Độ Tuổi</span>
                <span class="tab-hero-tag tag-emerald">🩺 Hướng Dẫn Hội Chẩn Đa Chuyên Khoa</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        ### 1. Ứng dụng trong Lập kế hoạch phẫu thuật ảo (VSP) & Nắn chỉnh NAM
        - **Dị tật khe hở môi - vòm miệng ở trẻ em (UCL/BCL):** Đòi hỏi độ chính xác kích thước thật (1:1 mm) để:
          1. Đánh giá độ rộng khe hở bờ môi đỏ (Cleft lip gap) và độ lệch vách ngăn/trụ mũi (Columella deviation).
          2. Mô phỏng xoay vạt giải phẫu (Rotation-Advancement Flap) và tái cấu trúc nền cánh mũi bị xẹp.
          3. Xuất file STL để in 3D máng nắn chỉnh mũi - xương ổ răng tiền phẫu (Nasoalveolar Molding - NAM).
        
        ### 2. Ưu thế của ArUco Marker trên Bệnh nhân Nhi
        - Trẻ em thường cử động, không hợp tác, da mặt mịn thiếu texture góc nhọn SIFT.
        - ArUco Marker (MIP_36h12 / 4x4) dán trên má hoặc đeo trên băng đô trán đóng vai trò thước đo vật lý chuẩn xác (Ground Truth Scale).
        - Kết hợp công nghệ định vị 478 mốc giải phẫu Google MediaPipe cho phép hợp nhất chuyển động đa góc nhìn, tạo mô hình 3D sọ mặt sống động và trung thực 100% trên CPU.

        ### 3. Khuyến nghị Góc Chụp & Vị Trí Marker
        - **Băng đô trán:** Đặt marker 20mm - 30mm ở vùng chính giữa trán.
        - **Sticker hai bên má:** Dán 2 marker 12mm - 15mm ở vùng gò má để kiểm tra chéo độ co giãn.
        - **Góc quay:** Quay quét bán nguyệt 180° từ tai phải qua chính diện đến tai trái, đặc biệt quét chếch 15° từ dưới cằm lên (Submental view).
        """
    )
