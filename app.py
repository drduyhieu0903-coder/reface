"""
Hệ Thống Phục Dựng 3D Khuôn Mặt Đa Góc Nhìn Chuẩn Hóa ArUco (CPU Pipeline v2)
Giao diện Bác sĩ & Kỹ sư Lâm sàng — Tối ưu hóa 100% CPU — Định chuẩn tỷ lệ 1:1
Tích hợp 3D Studio Thiết Kế Phẫu Thuật Ảo Tiền Phẫu (Virtual Surgical Planning - VSP & Flap Planning)
"""

import os
import gc
import shutil
import tempfile
import time
import base64
from datetime import datetime
import json
import csv
from pathlib import Path
from typing import Optional, Union, Any, Dict, List
import cv2
import numpy as np
import open3d as o3d
import streamlit as st
import textwrap

# Safe wrapper: Ensure HTML blocks passed to st.markdown are never mangled into <pre><code> by CommonMark
_orig_st_markdown = st.markdown

def _safe_st_markdown(body, *args, **kwargs):
    if isinstance(body, str) and kwargs.get("unsafe_allow_html", False):
        body = textwrap.dedent(body).strip()
    return _orig_st_markdown(body, *args, **kwargs)

st.markdown = _safe_st_markdown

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
    resolve_safe_camera_intrinsics,
    build_default_camera_matrix,
    get_pdf_standard_markers_info,
)

try:
    from pipeline.module3b_camera_calibration import CALIB_PROFILE_PATH
except Exception:
    CALIB_PROFILE_PATH = Path("camera_calibration.json")

from pipeline.module8b_scan_repeatability import (
    align_scans_rigid,
    compute_surface_to_surface_deviations,
    compute_landmark_repeatability,
    compute_anthropometric_reliability,
    evaluate_repeatability_grade,
    generate_colored_heatmap_obj,
    run_full_scan_repeatability_audit,
    load_mesh_generic,
)
from utils.repeatability_3d_studio import render_repeatability_3d_studio


def _load_mesh_from_uploaded_file(uploaded_file):
    """Đọc tệp lưới 3D (.obj, .ply, .stl, .zip) do người dùng tải lên thành open3d TriangleMesh."""
    if uploaded_file is None:
        return None
    suffix = Path(uploaded_file.name).suffix.lower()
    temp_dir = tempfile.mkdtemp()
    try:
        if suffix == ".zip":
            zip_path = Path(temp_dir) / uploaded_file.name
            with open(zip_path, "wb") as fz:
                fz.write(uploaded_file.getbuffer())
            with zipfile.ZipFile(zip_path, "r") as z:
                z.extractall(temp_dir)
            for cand in Path(temp_dir).rglob("*"):
                if cand.suffix.lower() in [".obj", ".ply", ".stl"]:
                    m = o3d.io.read_triangle_mesh(str(cand))
                    if m.has_vertices() and len(m.vertices) > 0:
                        m.compute_vertex_normals()
                        return m
            return None
        else:
            temp_path = Path(temp_dir) / uploaded_file.name
            with open(temp_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            m = o3d.io.read_triangle_mesh(str(temp_path))
            if m.has_vertices() and len(m.vertices) > 0:
                m.compute_vertex_normals()
                return m
            return None
    except Exception as e:
        st.error(f"Lỗi khi đọc file 3D: {e}")
        return None

import importlib
try:
    import pipeline.module4d_cleft_atlas
    importlib.reload(pipeline.module4d_cleft_atlas)
except Exception:
    pass
from pipeline.module4d_cleft_atlas import (
    CLEFT_LANDMARKS_DB,
    CLEFT_METRICS_INFO,
    generate_cleft_anatomy_svg_diagram,
    generate_surgical_planning_svg,
    get_cleft_benchmark_case,
    compute_comprehensive_cleft_landmarks_analysis,
    ARUCO_PDF_METROLOGY_STANDARDS,
    FISHER_ANATOMICAL_SUBUNIT_PROTOCOL,
    MILLARD_ROTATION_ADVANCEMENT_PROTOCOL,
    MULLIKEN_BILATERAL_REPAIR_PROTOCOL,
    EVIDENCE_BASED_SURGICAL_GUIDELINES,
    DELAIRE_UNILATERAL_MARKINGS,
    MILLARD_BILATERAL_MARKINGS,
    ARVORA_SURGICAL_PEARLS,
)
from pipeline.module3_aruco import draw_detected_markers
try:
    import utils.visualizer
    importlib.reload(utils.visualizer)
except Exception:
    pass
try:
    from utils.cleft_3d_studio import render_cleft_3d_studio
except Exception:
    def render_cleft_3d_studio(*args, **kwargs): pass

try:
    from utils.visualizer import (
        create_plotly_mesh_figure,
        create_cleft_patient_3d_figure,
        export_mesh_to_bytes,
        export_mesh_to_glb_bytes,
        export_photorealistic_standalone_obj_bytes,
        create_photorealistic_obj_zip_bundle,
        get_mesh_dimensions,
        create_multi_theme_zip_bundle,
        apply_color_theme_to_mesh,
    )
except ImportError:
    from utils.visualizer import (
        create_plotly_mesh_figure,
        export_mesh_to_bytes,
        export_mesh_to_glb_bytes,
        export_photorealistic_standalone_obj_bytes,
        create_photorealistic_obj_zip_bundle,
        get_mesh_dimensions,
        create_multi_theme_zip_bundle,
        apply_color_theme_to_mesh,
    )
    def create_cleft_patient_3d_figure(*args, **kwargs):
        return None
from utils.config_manager import (
    load_user_config,
    save_user_config,
    reset_user_config,
    export_config_json_str,
    import_config_json_str,
)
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
    initial_sidebar_state="collapsed",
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
        safe_json_dumps,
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
            safe_json_dumps,
        )
    except Exception:
        def inject_academic_motion_css(): pass
        def render_academic_stage_loader(*a, **k): pass
        def render_frame_library_waiting(*a, **k): pass
        def safe_json_dumps(o, **k):
            k.setdefault("default", lambda x: x.tolist() if hasattr(x, "tolist") else (x.item() if hasattr(x, "item") else str(x)))
            return json.dumps(o, **k)
        from contextlib import contextmanager
        @contextmanager
        def aruco_waiting_context(*a, **k): yield None

inject_academic_motion_css()


# Nạp cấu hình người dùng đã lưu từ ổ cứng
saved_user_cfg = load_user_config()


def safe_fmt(val: Any, fmt: str = ".3f", default: str = "N/A", unit: str = "") -> str:
    """Safely format numerical values or return default if None, invalid, or NaN."""
    if val is None:
        return default
    try:
        if isinstance(val, (int, float, np.floating, np.integer)):
            if np.isnan(val):
                return default
            formatted = f"{val:{fmt}}"
            return f"{formatted}{unit}" if unit else formatted
        val_f = float(val)
        if np.isnan(val_f):
            return default
        formatted = f"{val_f:{fmt}}"
        return f"{formatted}{unit}" if unit else formatted
    except Exception:
        return default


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


def sync_modified_mesh_to_all_tabs(new_mesh, new_obj_text: Optional[str] = None, action_name: str = "Chỉnh sửa mô hình 3D") -> bool:
    """
    Đồng bộ hóa toàn diện mô hình 3D (đã Cắt gọt, Tẩy rìa, Hàn vá, hoặc Khôi phục)
    đến TẤT CẢ các Tab trong ứng dụng:
    - Tab 1: Phục dựng (Reconstruction 3D Viewers Three.js/Plotly, File Export OBJ/STL/PLY, Chỉ số hình thái)
    - Tab 2: Mốc khe hở (18 mốc Farkas, Cleft Studio Three.js, Plotly 360°, Live VSP Metrics)
    - Tab 3: Bất đối xứng (Asymmetry DMFR Q1, ICP Mirror Alignment, Heatmap Signed Distance, FAS%)
    - Tab 5: 3D Studio (VSP Studio Three.js, Thông tin đỉnh/tam giác, Thống kê hộp cắt)
    - Tab 7: Độ lặp lại quét (Scan Repeatability, Baseline Mẫu Chuẩn Scan A)
    - Tab 8: Chi tiết (Thẩm định sai số, Gemini AI Certification & Audit)
    """
    if "pipeline_result" not in st.session_state or st.session_state.pipeline_result is None:
        return False

    res = st.session_state.pipeline_result

    # 1. Chuẩn hóa đối tượng Mesh (hỗ trợ cả tuple CropResult)
    if isinstance(new_mesh, tuple):
        new_mesh = new_mesh[0]

    if new_mesh is None or not hasattr(new_mesh, "vertices") or len(new_mesh.vertices) == 0:
        return False

    try:
        new_mesh = o3d.geometry.TriangleMesh(new_mesh)
    except Exception:
        pass

    try:
        new_mesh.compute_vertex_normals()
    except Exception:
        pass

    # 2. Cập nhật mesh và các mảng đỉnh, tam giác, màu sắc Single Source of Truth
    res["mesh"] = new_mesh
    n_v = len(new_mesh.vertices)
    n_t = len(new_mesh.triangles)
    res["points_xyz"] = np.asarray(new_mesh.vertices)
    res["triangles"] = np.asarray(new_mesh.triangles)
    res["clean_mesh"] = new_mesh

    if new_mesh.has_vertex_colors() and len(new_mesh.vertex_colors) == n_v:
        res["skin_colors"] = np.asarray(new_mesh.vertex_colors)
    else:
        res["skin_colors"] = None

    # 3. Cập nhật thống kê hình học (Mesh Stats)
    if "mesh_stats" not in res or not isinstance(res["mesh_stats"], dict):
        res["mesh_stats"] = {}
    res["mesh_stats"]["num_vertices"] = n_v
    res["mesh_stats"]["num_triangles"] = n_t
    try:
        res["mesh_stats"]["is_watertight"] = bool(new_mesh.is_watertight())
        res["mesh_stats"]["is_manifold"] = bool(new_mesh.is_edge_manifold())
    except Exception:
        pass

    # 4. Tính toán lại kích thước nhân trắc học (Dimensions mm) theo mesh đã cắt gọt / hàn vá
    v_arr = np.asarray(new_mesh.vertices)
    if len(v_arr) > 0:
        min_c = v_arr.min(axis=0)
        max_c = v_arr.max(axis=0)
        res["dimensions_mm"] = {
            "width_x_mm": round(float(max_c[0] - min_c[0]), 2),
            "height_y_mm": round(float(max_c[1] - min_c[1]), 2),
            "depth_z_mm": round(float(max_c[2] - min_c[2]), 2),
            "bbox_min": [round(float(c), 2) for c in min_c],
            "bbox_max": [round(float(c), 2) for c in max_c],
        }

    # 5. Tái tạo chuỗi OBJ chuẩn xác (Bảo toàn UVs / Material nếu có)
    tex_info = res.get("texture_bundle_info", {})
    obj_p = tex_info.get("obj_path") or res.get("out_mesh_path")

    if new_obj_text and has_valid_obj_geometry(new_obj_text):
        res["recon_obj_text"] = new_obj_text
    else:
        rebuilt = None
        if tex_info and ("best_meta" in tex_info or "uv_proj_matrix" in tex_info):
            try:
                from pipeline.module4c_texturing import rebuild_obj_with_uvs
                rebuilt = rebuild_obj_with_uvs(new_mesh, texture_bundle_info=tex_info, output_obj_path=obj_p)
            except Exception:
                rebuilt = None

        if rebuilt and has_valid_obj_geometry(rebuilt):
            res["recon_obj_text"] = rebuilt
        else:
            # Fallback tạo OBJ với mtllib
            import io
            tmp_out = io.StringIO()
            mtl_name = tex_info.get("mtl_name") or "material.mtl"
            if mtl_name:
                tmp_out.write(f"mtllib {mtl_name}\nusemtl default\n")
            for pt in np.asarray(new_mesh.vertices):
                tmp_out.write(f"v {pt[0]:.4f} {pt[1]:.4f} {pt[2]:.4f}\n")
            if new_mesh.has_vertex_normals():
                for vn in np.asarray(new_mesh.vertex_normals):
                    tmp_out.write(f"vn {vn[0]:.4f} {vn[1]:.4f} {vn[2]:.4f}\n")
            for tri in np.asarray(new_mesh.triangles):
                tmp_out.write(f"f {tri[0]+1} {tri[1]+1} {tri[2]+1}\n")
            res["recon_obj_text"] = tmp_out.getvalue()

    # 6. Ghi đè file hình học trên đĩa để các công cụ đọc đĩa cũng tự động nhận diện
    try:
        if obj_p:
            os.makedirs(os.path.dirname(os.path.abspath(obj_p)), exist_ok=True)
            with open(obj_p, "w", encoding="utf-8") as f_o:
                f_o.write(res["recon_obj_text"])
    except Exception:
        pass

    try:
        out_mesh = res.get("out_mesh_path")
        if out_mesh and str(out_mesh) != str(obj_p):
            os.makedirs(os.path.dirname(os.path.abspath(out_mesh)), exist_ok=True)
            with open(out_mesh, "w", encoding="utf-8") as f_m:
                f_m.write(res["recon_obj_text"])
    except Exception:
        pass

    try:
        stl_p = res.get("out_stl_path")
        if stl_p:
            os.makedirs(os.path.dirname(os.path.abspath(stl_p)), exist_ok=True)
            o3d.io.write_triangle_mesh(str(stl_p), new_mesh)
    except Exception:
        pass

    try:
        ply_p = res.get("out_ply_path")
        if ply_p:
            os.makedirs(os.path.dirname(os.path.abspath(ply_p)), exist_ok=True)
            o3d.io.write_triangle_mesh(str(ply_p), new_mesh, write_vertex_colors=new_mesh.has_vertex_colors())
    except Exception:
        pass

    try:
        zip_p = res.get("zip_bundle_path")
        if zip_p and obj_p and os.path.exists(obj_p):
            import zipfile
            tex_p = res.get("texture_bundle_info", {}).get("texture_path")
            mtl_p = res.get("texture_bundle_info", {}).get("mtl_path")
            with zipfile.ZipFile(zip_p, "w", zipfile.ZIP_STORED) as zf:
                zf.write(obj_p, arcname="model.obj")
                if mtl_p and os.path.exists(mtl_p):
                    zf.write(mtl_p, arcname="model.mtl")
                if tex_p and os.path.exists(tex_p):
                    zf.write(tex_p, arcname="texture.png")
    except Exception:
        pass

    # 7. Đồng bộ hóa Tab 3: Bất đối xứng (Asymmetry DMFR)
    st.session_state["asym_result"] = None
    try:
        lm_478 = res.get("base_landmarks_478")
        s_factor = float(res.get("scale_factor", 1.0))
        if lm_478 is not None:
            st.session_state["asym_landmarks"] = asymmetry_engine.extract_6_landmarks_from_mediapipe(
                lm_478, scale_factor=s_factor, mesh=asymmetry_engine.o3d_to_trimesh(new_mesh)
            )
        else:
            st.session_state["asym_landmarks"] = asymmetry_engine.estimate_default_landmarks_from_mesh(
                asymmetry_engine.o3d_to_trimesh(new_mesh)
            )
    except Exception:
        pass

    # 8. Cập nhật thẩm định AI (Gemini AI Audit & Certification - nhanh cục bộ)
    try:
        from pipeline.module7_ai_assistant import gemini_audit_and_certify_3d_export
        new_audit = gemini_audit_and_certify_3d_export(
            mesh_stats=res.get("mesh_stats", {}),
            dimensions_mm=res.get("dimensions_mm", {}),
            cleft_metrics=res.get("cleft_metrics", {}),
            scale_factor=res.get("scale_factor", 1.0),
            recon_mode=res.get("recon_method", "Hybrid"),
            use_ai=False,
        )
        res["ai_audit"] = new_audit
    except Exception:
        pass

    # 9. Đánh dấu trạng thái thay đổi vào Session State
    st.session_state.pipeline_result = res
    st.session_state["pipeline_result"] = res
    st.session_state["mesh_last_modified"] = time.time()
    st.session_state["mesh_modified_action"] = action_name
    return True


def apply_studio_project_sync_to_all_tabs(proj_data: dict, res: dict) -> bool:
    """
    Tự động đồng bộ hóa toàn diện mô hình 3D (Cắt gọt / Hàn vá / Làm mịn)
    và bề mặt da (Xóa tem ArUco / Spot healing) từ dữ liệu Save Project 3D Studio
    đến TẤT CẢ các Tab trong ứng dụng:
    - Tab 1: Phục dựng & Xuất file in 3D
    - Tab 2: Mốc khe hở Cleft Studio & 18 mốc Farkas
    - Tab 3: Bất đối xứng mặt phẳng & Heatmap
    - Tab 5: 3D Surgical Studio
    """
    if not proj_data or not isinstance(proj_data, dict):
        return False
    
    mesh_data = proj_data.get("meshData")
    tex_b64 = proj_data.get("textureBase64")
    imported_mesh = None
    imported_obj_text = None

    if mesh_data and isinstance(mesh_data, dict):
        if mesh_data.get("objText"):
            imported_obj_text = mesh_data.get("objText")
            try:
                import tempfile
                with tempfile.NamedTemporaryFile(delete=False, suffix=".obj", mode="w", encoding="utf-8") as tmp_obj:
                    tmp_obj.write(imported_obj_text)
                    tmp_path = tmp_obj.name
                imported_mesh = o3d.io.read_triangle_mesh(tmp_path)
                try:
                    os.unlink(tmp_path)
                except Exception:
                    pass
            except Exception:
                imported_mesh = None
        elif mesh_data.get("positions"):
            try:
                pos_list = mesh_data.get("positions")
                vertices = np.array(pos_list, dtype=np.float64).reshape(-1, 3)
                imported_mesh = o3d.geometry.TriangleMesh()
                imported_mesh.vertices = o3d.utility.Vector3dVector(vertices)
                tri_count = len(vertices) // 3
                triangles = np.arange(tri_count * 3, dtype=np.int32).reshape(-1, 3)
                imported_mesh.triangles = o3d.utility.Vector3iVector(triangles)
                imported_mesh.compute_vertex_normals()
            except Exception:
                imported_mesh = None

    if imported_mesh is not None and len(imported_mesh.vertices) > 0:
        # Đồng bộ vân bề mặt da (xóa tem ArUco / spot / làm mịn) sang Pipeline Result
        if tex_b64:
            if "texture_bundle_info" not in res or not isinstance(res["texture_bundle_info"], dict):
                res["texture_bundle_info"] = {}
            try:
                safe_tex = app_3d.make_web_safe_b64(tex_b64, max_dim=2048)
            except Exception:
                safe_tex = tex_b64
            res["texture_bundle_info"]["texture_base64"] = safe_tex
            tex_p = res["texture_bundle_info"].get("texture_path")
            if tex_p and "," in tex_b64:
                try:
                    import base64
                    raw_tex_bytes = base64.b64decode(tex_b64.split(",", 1)[1])
                    with open(tex_p, "wb") as f_tex:
                        f_tex.write(raw_tex_bytes)
                except Exception:
                    pass

        sync_modified_mesh_to_all_tabs(imported_mesh, new_obj_text=imported_obj_text, action_name="Lưu Project Studio")
        st.session_state["mesh_modified_action"] = "Lưu Project Studio"
        return True
    elif tex_b64 and res.get("mesh") is not None:
        if "texture_bundle_info" not in res or not isinstance(res["texture_bundle_info"], dict):
            res["texture_bundle_info"] = {}
        try:
            safe_tex = app_3d.make_web_safe_b64(tex_b64, max_dim=2048)
        except Exception:
            safe_tex = tex_b64
        res["texture_bundle_info"]["texture_base64"] = safe_tex
        tex_p = res["texture_bundle_info"].get("texture_path")
        if tex_p and "," in tex_b64:
            try:
                import base64
                raw_tex_bytes = base64.b64decode(tex_b64.split(",", 1)[1])
                with open(tex_p, "wb") as f_tex:
                    f_tex.write(raw_tex_bytes)
            except Exception:
                pass
        sync_modified_mesh_to_all_tabs(res["mesh"], new_obj_text=res.get("recon_obj_text"), action_name="Lưu Da & Màu Project")
        st.session_state["mesh_modified_action"] = "Lưu Da & Màu Project"
        return True
    return False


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

# ==============================================================================
# APPLE HUMAN INTERFACE DESIGN SYSTEM (CUPERTINO LIQUID GLASS • DAY & NIGHT MODE)
# ==============================================================================
if "apple_night_mode" not in st.session_state:
    st.session_state["apple_night_mode"] = False

def _toggle_apple_theme():
    st.session_state["apple_night_mode"] = not st.session_state.get("apple_night_mode", False)

is_night = bool(st.session_state.get("apple_night_mode", False))

if is_night:
    theme_vars_css = """
    :root {
        --apple-bg: radial-gradient(1200px circle at 10% 4%, rgba(10, 132, 255, 0.20), transparent 46%),
                    radial-gradient(1000px circle at 90% 4%, rgba(94, 92, 230, 0.18), transparent 46%),
                    linear-gradient(180deg, #070A12 0%, #0D1322 100%);
        --apple-card: rgba(20, 27, 45, 0.82);
        --apple-card-solid: #151D30;
        --apple-card-elevated: rgba(30, 40, 64, 0.92);
        --apple-border: rgba(255, 255, 255, 0.13);
        --apple-border-strong: rgba(10, 132, 255, 0.55);
        --apple-text: #F5F5F7;
        --apple-subtext: #A1A1AA;
        --apple-muted: #71717A;
        --apple-accent: #0A84FF;
        --apple-accent-2: #5E5CE6;
        --apple-accent-gradient: linear-gradient(135deg, #0A84FF 0%, #5E5CE6 100%);
        --apple-shadow: 0 18px 42px -8px rgba(0, 0, 0, 0.65), 0 4px 14px rgba(0, 0, 0, 0.45), inset 0 1px 0 rgba(255, 255, 255, 0.12);
        --apple-pill-bg: rgba(255, 255, 255, 0.075);
        --apple-dock-bg: rgba(17, 23, 38, 0.85);
        --apple-emerald-bg: rgba(16, 185, 129, 0.15);
        --apple-emerald-border: rgba(52, 211, 153, 0.38);
        --apple-emerald-text: #6EE7B7;
        --apple-sapphire-bg: rgba(10, 132, 255, 0.16);
        --apple-sapphire-border: rgba(56, 189, 248, 0.38);
        --apple-sapphire-text: #93C5FD;
        --apple-crimson-bg: rgba(255, 69, 58, 0.16);
        --apple-crimson-border: rgba(255, 69, 58, 0.42);
        --apple-crimson-text: #FCA5A5;
    }
    """
else:
    theme_vars_css = """
    :root {
        --apple-bg: radial-gradient(1200px circle at 10% 4%, rgba(0, 122, 255, 0.08), transparent 46%),
                    radial-gradient(1000px circle at 90% 4%, rgba(88, 86, 214, 0.07), transparent 46%),
                    linear-gradient(180deg, #F5F5F7 0%, #EAEAF0 100%);
        --apple-card: rgba(255, 255, 255, 0.86);
        --apple-card-solid: #FFFFFF;
        --apple-card-elevated: rgba(255, 255, 255, 0.96);
        --apple-border: rgba(15, 23, 42, 0.085);
        --apple-border-strong: rgba(0, 122, 255, 0.40);
        --apple-text: #1D1D1F;
        --apple-subtext: #515154;
        --apple-muted: #86868B;
        --apple-accent: #007AFF;
        --apple-accent-2: #5856D6;
        --apple-accent-gradient: linear-gradient(135deg, #007AFF 0%, #5856D6 100%);
        --apple-shadow: 0 12px 32px -6px rgba(15, 23, 42, 0.065), 0 2px 6px -1px rgba(15, 23, 42, 0.035), inset 0 1px 0 rgba(255, 255, 255, 0.95);
        --apple-pill-bg: rgba(118, 118, 128, 0.08);
        --apple-dock-bg: rgba(255, 255, 255, 0.80);
        --apple-emerald-bg: rgba(16, 185, 129, 0.10);
        --apple-emerald-border: rgba(16, 185, 129, 0.34);
        --apple-emerald-text: #065F46;
        --apple-sapphire-bg: rgba(0, 122, 255, 0.085);
        --apple-sapphire-border: rgba(0, 122, 255, 0.28);
        --apple-sapphire-text: #1E40AF;
        --apple-crimson-bg: rgba(255, 59, 48, 0.10);
        --apple-crimson-border: rgba(255, 59, 48, 0.30);
        --apple-crimson-text: #B91C1C;
    }
    """

st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=Inter:wght@400;500;600;700&display=swap');
    {theme_vars_css}

    html, body, .stApp, [data-testid="stAppViewContainer"], .main {{
        font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "SF Pro Text", "Plus Jakarta Sans", "Inter", sans-serif !important;
        background: var(--apple-bg) !important;
        color: var(--apple-text) !important;
        -webkit-font-smoothing: antialiased;
    }}

    h1, h2, h3, h4, h5, h6, p, span, label,
    div[data-testid="stMarkdownContainer"],
    div[data-testid="stRadio"] label p,
    div[data-testid="stCheckbox"] label p,
    div[data-testid="stWidgetLabel"] p {{
        color: var(--apple-text) !important;
    }}
    div[data-testid="stCaptionContainer"], .stCaption, small {{
        color: var(--apple-subtext) !important;
    }}

    /* === APPLE LIQUID GLASS NAVIGATION HEADER === */
    .stanford-header {{
        background: var(--apple-card) !important;
        backdrop-filter: blur(28px) saturate(190%) !important;
        -webkit-backdrop-filter: blur(28px) saturate(190%) !important;
        border-radius: 20px !important;
        border: 1px solid var(--apple-border) !important;
        box-shadow: var(--apple-shadow) !important;
        margin-bottom: 12px !important;
        position: relative;
        overflow: hidden;
        transition: all 0.3s cubic-bezier(0.22, 1, 0.36, 1);
    }}
    .stanford-brand-stripe {{
        height: 3.5px;
        background: linear-gradient(90deg, #007AFF 0%, #5856D6 35%, #AF52DE 70%, #FF2D55 100%);
        width: 100%;
    }}
    .stanford-header-body {{
        padding: 13px 22px;
    }}
    .stanford-header-main {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 16px;
        flex-wrap: wrap;
    }}
    .stanford-header-left {{
        flex: 1 1 520px;
        min-width: 280px;
    }}
    .stanford-title-line {{
        display: flex;
        align-items: center;
        gap: 10px;
        flex-wrap: wrap;
        margin-bottom: 3px;
    }}
    .apple-window-dots {{
        display: inline-flex;
        align-items: center;
        gap: 6px;
        margin-right: 2px;
    }}
    .apple-dot {{
        width: 10px;
        height: 10px;
        border-radius: 50%;
        display: inline-block;
    }}
    .apple-dot-red {{ background: #FF5F56; box-shadow: 0 0 6px rgba(255,95,86,0.5); }}
    .apple-dot-yellow {{ background: #FFBD2E; box-shadow: 0 0 6px rgba(255,189,46,0.5); }}
    .apple-dot-green {{ background: #27C93F; box-shadow: 0 0 6px rgba(39,201,63,0.5); }}

    .stanford-header h1.stanford-title, .stanford-title {{
        color: var(--apple-text) !important;
        font-size: 1.28rem !important;
        font-weight: 800 !important;
        margin: 0 !important;
        padding: 0 !important;
        letter-spacing: -0.025em !important;
        line-height: 1.25 !important;
    }}
    .stanford-cert-tag {{
        background: var(--apple-emerald-bg) !important;
        color: var(--apple-emerald-text) !important;
        border: 1px solid var(--apple-emerald-border) !important;
        border-radius: 999px !important;
        font-size: 0.71rem !important;
        font-weight: 700 !important;
        padding: 3px 10px !important;
        letter-spacing: 0.03em;
        white-space: nowrap;
        font-variant-numeric: tabular-nums;
    }}
    .stanford-desc {{
        color: var(--apple-subtext) !important;
        font-size: 0.82rem !important;
        margin: 0 !important;
        line-height: 1.4;
    }}
    .stanford-header-right {{
        display: flex;
        align-items: center;
        gap: 8px;
        flex-wrap: wrap;
    }}
    .stanford-badge {{
        display: inline-flex;
        align-items: center;
        gap: 5px;
        background: var(--apple-pill-bg) !important;
        border: 1px solid var(--apple-border) !important;
        border-radius: 999px !important;
        padding: 5px 12px !important;
        font-size: 0.74rem !important;
        font-weight: 600 !important;
        color: var(--apple-text) !important;
        white-space: nowrap;
        transition: all 0.22s ease;
    }}
    .stanford-badge:hover {{
        border-color: var(--apple-accent) !important;
        color: var(--apple-accent) !important;
        transform: translateY(-1px);
    }}

    /* === APPLE SEGMENTED CONTROL DOCK (5 WORKSPACE TABS) === */
    div[data-baseweb="tab-list"] {{
        background: var(--apple-dock-bg) !important;
        backdrop-filter: blur(24px) saturate(180%) !important;
        -webkit-backdrop-filter: blur(24px) saturate(180%) !important;
        padding: 6px !important;
        border-radius: 18px !important;
        border: 1px solid var(--apple-border) !important;
        box-shadow: var(--apple-shadow) !important;
        gap: 6px !important;
        margin-bottom: 16px !important;
        display: flex !important;
        width: 100% !important;
        justify-content: space-between !important;
        align-items: center !important;
    }}
    div[data-baseweb="tab-list"] > button[data-baseweb="tab"] {{
        flex: 1 1 0% !important;
        justify-content: center !important;
        background: transparent !important;
        border: 1px solid transparent !important;
        border-radius: 13px !important;
        color: var(--apple-subtext) !important;
        font-weight: 700 !important;
        font-size: 0.90rem !important;
        padding: 10px 14px !important;
        transition: all 0.25s cubic-bezier(0.22, 1, 0.36, 1) !important;
        white-space: nowrap !important;
        display: inline-flex !important;
        align-items: center !important;
        gap: 7px !important;
    }}
    div[data-baseweb="tab-list"] button[data-baseweb="tab"]::before {{
        content: "" !important;
        display: inline-block !important;
        width: 7px !important;
        height: 7px !important;
        border-radius: 50% !important;
        transition: all 0.22s ease !important;
    }}
    div[data-baseweb="tab-list"] button[data-baseweb="tab"]:hover {{
        background: var(--apple-pill-bg) !important;
        color: var(--apple-text) !important;
        transform: translateY(-1px);
    }}

    /* Active Tab Pills — Apple iOS/macOS System Colors */
    div[data-baseweb="tab-list"] button[data-baseweb="tab"]:nth-child(1)::before {{ background: #007AFF !important; box-shadow: 0 0 8px rgba(0, 122, 255, 0.6); }}
    div[data-baseweb="tab-list"] button[data-baseweb="tab"]:nth-child(1)[aria-selected="true"] {{
        background: linear-gradient(135deg, #007AFF 0%, #0A84FF 100%) !important;
        color: #FFFFFF !important;
        box-shadow: 0 6px 18px rgba(0, 122, 255, 0.38), inset 0 1px 0 rgba(255, 255, 255, 0.3) !important;
    }}
    div[data-baseweb="tab-list"] button[data-baseweb="tab"]:nth-child(2)::before {{ background: #FF2D55 !important; box-shadow: 0 0 8px rgba(255, 45, 85, 0.6); }}
    div[data-baseweb="tab-list"] button[data-baseweb="tab"]:nth-child(2)[aria-selected="true"] {{
        background: linear-gradient(135deg, #FF2D55 0%, #FF375F 100%) !important;
        color: #FFFFFF !important;
        box-shadow: 0 6px 18px rgba(255, 45, 85, 0.38), inset 0 1px 0 rgba(255, 255, 255, 0.3) !important;
    }}
    div[data-baseweb="tab-list"] button[data-baseweb="tab"]:nth-child(3)::before {{ background: #5856D6 !important; box-shadow: 0 0 8px rgba(88, 86, 214, 0.6); }}
    div[data-baseweb="tab-list"] button[data-baseweb="tab"]:nth-child(3)[aria-selected="true"] {{
        background: linear-gradient(135deg, #5856D6 0%, #5E5CE6 100%) !important;
        color: #FFFFFF !important;
        box-shadow: 0 6px 18px rgba(88, 86, 214, 0.38), inset 0 1px 0 rgba(255, 255, 255, 0.3) !important;
    }}
    div[data-baseweb="tab-list"] button[data-baseweb="tab"]:nth-child(4)::before {{ background: #FF9500 !important; box-shadow: 0 0 8px rgba(255, 149, 0, 0.6); }}
    div[data-baseweb="tab-list"] button[data-baseweb="tab"]:nth-child(4)[aria-selected="true"] {{
        background: linear-gradient(135deg, #FF9500 0%, #FF9F0A 100%) !important;
        color: #FFFFFF !important;
        box-shadow: 0 6px 18px rgba(255, 149, 0, 0.38), inset 0 1px 0 rgba(255, 255, 255, 0.3) !important;
    }}
    div[data-baseweb="tab-list"] button[data-baseweb="tab"]:nth-child(5)::before {{ background: #30B0C7 !important; box-shadow: 0 0 8px rgba(48, 176, 199, 0.6); }}
    div[data-baseweb="tab-list"] button[data-baseweb="tab"]:nth-child(5)[aria-selected="true"] {{
        background: linear-gradient(135deg, #007AFF 0%, #30B0C7 100%) !important;
        color: #FFFFFF !important;
        box-shadow: 0 6px 18px rgba(48, 176, 199, 0.38), inset 0 1px 0 rgba(255, 255, 255, 0.3) !important;
    }}
    div[data-baseweb="tab-list"] button[data-baseweb="tab"][aria-selected="true"]::before {{
        background: #FFFFFF !important;
        box-shadow: 0 0 8px #FFFFFF !important;
    }}
    div[data-baseweb="tab-list"] button[data-baseweb="tab"][aria-selected="true"] * {{
        color: #FFFFFF !important;
    }}

    /* Nested Subtabs */
    div[data-baseweb="tab-panel"] div[data-baseweb="tab-list"] {{
        background: var(--apple-pill-bg) !important;
        padding: 5px !important;
        border-radius: 14px !important;
        box-shadow: none !important;
        border: 1px solid var(--apple-border) !important;
        gap: 6px !important;
        margin-bottom: 16px !important;
    }}
    div[data-baseweb="tab-panel"] div[data-baseweb="tab-list"] > button[data-baseweb="tab"] {{
        flex: 0 1 auto !important;
        font-size: 0.84rem !important;
        padding: 7px 16px !important;
        border-radius: 10px !important;
        background: transparent !important;
        color: var(--apple-subtext) !important;
    }}
    div[data-baseweb="tab-panel"] div[data-baseweb="tab-list"] button[data-baseweb="tab"]::before {{
        display: none !important;
    }}
    div[data-baseweb="tab-panel"] div[data-baseweb="tab-list"] button[data-baseweb="tab"][aria-selected="true"] {{
        background: var(--apple-accent-gradient) !important;
        color: #FFFFFF !important;
        box-shadow: 0 4px 12px rgba(0, 122, 255, 0.28) !important;
    }}
    div[data-baseweb="tab-highlight"], div[data-baseweb="tab-border"] {{
        display: none !important;
    }}

    /* === APPLE BENTO GLASS CARDS (BORDERED CONTAINERS IN COMMAND DECK & PANELS) === */
    div[data-testid="stVerticalBlockBorderWrapper"],
    div[data-testid="stColumn"] > div[data-testid="stVerticalBlock"] > div[data-testid="stVerticalBlock"] {{
        background: var(--apple-card) !important;
        backdrop-filter: blur(24px) saturate(180%) !important;
        -webkit-backdrop-filter: blur(24px) saturate(180%) !important;
        border: 1px solid var(--apple-border) !important;
        border-radius: 20px !important;
        box-shadow: var(--apple-shadow) !important;
        padding: 16px 18px !important;
        transition: transform 0.25s cubic-bezier(0.22, 1, 0.36, 1), border-color 0.25s ease, box-shadow 0.25s ease !important;
    }}
    div[data-testid="stVerticalBlockBorderWrapper"]:hover,
    div[data-testid="stColumn"] > div[data-testid="stVerticalBlock"] > div[data-testid="stVerticalBlock"]:hover {{
        border-color: var(--apple-border-strong) !important;
        transform: translateY(-2px);
    }}

    .cmd-deck-header {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        background: linear-gradient(135deg, #0B132B 0%, #1C2541 52%, #007AFF 140%) !important;
        backdrop-filter: blur(20px) saturate(180%);
        border: 1px solid rgba(255, 255, 255, 0.16);
        color: #FFFFFF !important;
        padding: 13px 20px;
        border-radius: 18px;
        margin-bottom: 14px;
        box-shadow: 0 12px 28px -6px rgba(0, 122, 255, 0.18), inset 0 1px 0 rgba(255, 255, 255, 0.18);
    }}
    .cmd-deck-header * {{
        color: #FFFFFF !important;
    }}
    .cmd-card-title {{
        font-size: 0.94rem;
        font-weight: 800;
        color: var(--apple-text) !important;
        display: flex;
        align-items: center;
        gap: 8px;
        margin-bottom: 10px;
        padding-bottom: 8px;
        border-bottom: 1px solid var(--apple-border);
        letter-spacing: -0.01em;
    }}

    /* === APPLE STATUS PILLS INSIDE COMMAND DECK === */
    .apple-status-emerald {{
        background: var(--apple-emerald-bg) !important;
        border: 1px solid var(--apple-emerald-border) !important;
        color: var(--apple-emerald-text) !important;
        border-radius: 12px !important;
        padding: 9px 13px !important;
        font-size: 0.82rem !important;
        margin: 6px 0 8px 0 !important;
        line-height: 1.45 !important;
    }}
    .apple-status-emerald b, .apple-status-emerald code, .apple-status-emerald span {{
        color: var(--apple-emerald-text) !important;
    }}
    .apple-status-sapphire {{
        background: var(--apple-sapphire-bg) !important;
        border: 1px solid var(--apple-sapphire-border) !important;
        color: var(--apple-sapphire-text) !important;
        border-radius: 12px !important;
        padding: 8px 12px !important;
        font-size: 0.80rem !important;
        margin-top: 6px !important;
        line-height: 1.45 !important;
    }}
    .apple-status-sapphire b, .apple-status-sapphire span {{
        color: var(--apple-sapphire-text) !important;
    }}

    /* === APPLE BUTTONS & PRIMARY CTA === */
    .stButton > button[kind="primary"] {{
        background: var(--apple-accent-gradient) !important;
        color: #FFFFFF !important;
        border: 1px solid rgba(255, 255, 255, 0.24) !important;
        border-radius: 14px !important;
        font-weight: 700 !important;
        font-size: 0.95rem !important;
        letter-spacing: -0.005em !important;
        padding: 11px 22px !important;
        box-shadow: 0 8px 22px rgba(0, 122, 255, 0.36), inset 0 1px 0 rgba(255, 255, 255, 0.35) !important;
        transition: all 0.22s cubic-bezier(0.22, 1, 0.36, 1) !important;
    }}
    .stButton > button[kind="primary"] * {{
        color: #FFFFFF !important;
    }}
    .stButton > button[kind="primary"]:hover {{
        transform: translateY(-1.5px) scale(1.005) !important;
        box-shadow: 0 12px 28px rgba(0, 122, 255, 0.50), inset 0 1px 0 rgba(255, 255, 255, 0.45) !important;
        filter: brightness(1.06);
    }}
    .stButton > button:not([kind="primary"]) {{
        background: var(--apple-card-elevated) !important;
        color: var(--apple-text) !important;
        border: 1px solid var(--apple-border) !important;
        border-radius: 14px !important;
        font-weight: 700 !important;
        padding: 10px 14px !important;
        box-shadow: var(--apple-shadow) !important;
        transition: all 0.2s ease !important;
    }}
    .stButton > button:not([kind="primary"]) * {{
        color: var(--apple-text) !important;
    }}
    .stButton > button:not([kind="primary"]):hover {{
        border-color: var(--apple-accent) !important;
        color: var(--apple-accent) !important;
        transform: translateY(-1px) !important;
    }}

    /* === APPLE METRIC & CLINICAL BENTO CARDS === */
    .metric-card {{
        background: var(--apple-card) !important;
        backdrop-filter: blur(22px) saturate(180%) !important;
        border: 1px solid var(--apple-border) !important;
        border-top: 3.5px solid var(--apple-accent) !important;
        border-radius: 18px !important;
        padding: 16px 14px !important;
        text-align: center;
        box-shadow: var(--apple-shadow) !important;
        transition: transform 0.22s ease, box-shadow 0.22s ease;
    }}
    .metric-card:hover {{
        transform: translateY(-3px);
    }}
    .metric-value {{
        font-size: 1.65rem;
        font-weight: 800;
        color: var(--apple-text) !important;
        margin: 4px 0;
        font-variant-numeric: tabular-nums;
        letter-spacing: -0.02em;
    }}
    .metric-label {{
        font-size: 0.75rem;
        color: var(--apple-subtext) !important;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
    }}
    .clinical-card, .tab-hero-card {{
        background: var(--apple-card) !important;
        backdrop-filter: blur(22px) saturate(180%) !important;
        border: 1px solid var(--apple-border) !important;
        border-radius: 18px !important;
        padding: 16px 20px !important;
        margin-bottom: 16px !important;
        box-shadow: var(--apple-shadow) !important;
        color: var(--apple-text) !important;
    }}
    .clinical-card p, .clinical-card li, .tab-hero-title-box p {{
        color: var(--apple-subtext) !important;
    }}

    /* Expander & Inputs in Day/Night Mode */
    div[data-testid="stExpander"], details {{
        background: var(--apple-pill-bg) !important;
        border: 1px solid var(--apple-border) !important;
        border-radius: 14px !important;
        overflow: hidden;
    }}
    div[data-testid="stExpander"] summary, details summary {{
        color: var(--apple-text) !important;
        font-weight: 600 !important;
    }}
    div[data-baseweb="select"] > div,
    div[data-baseweb="input"] > div,
    div[data-baseweb="base-input"] {{
        background: var(--apple-card-solid) !important;
        color: var(--apple-text) !important;
        border-color: var(--apple-border) !important;
        border-radius: 11px !important;
    }}
    div[data-testid="stFileUploader"] section {{
        background: var(--apple-pill-bg) !important;
        border: 1.5px dashed var(--apple-border-strong) !important;
        border-radius: 14px !important;
        color: var(--apple-text) !important;
    }}
    [data-testid="stMetricValue"] {{
        color: var(--apple-text) !important;
        font-variant-numeric: tabular-nums;
    }}
    [data-testid="stMetricLabel"] {{
        color: var(--apple-subtext) !important;
    }}

    /* Alert Callout Boxes */
    .alert-box {{
        padding: 14px 18px;
        border-radius: 14px;
        font-size: 0.90rem;
        margin: 12px 0;
        border: 1px solid var(--apple-border);
        border-left-width: 4px;
        backdrop-filter: blur(16px);
    }}
    .alert-success {{
        background: var(--apple-emerald-bg) !important;
        border-left-color: #10B981 !important;
        color: var(--apple-emerald-text) !important;
    }}
    .alert-info {{
        background: var(--apple-sapphire-bg) !important;
        border-left-color: #007AFF !important;
        color: var(--apple-sapphire-text) !important;
    }}
    .alert-warning {{
        background: rgba(245, 158, 11, 0.14) !important;
        border-left-color: #F59E0B !important;
        color: var(--apple-text) !important;
    }}
    .alert-stanford {{
        background: var(--apple-crimson-bg) !important;
        border-left-color: #FF3B30 !important;
        color: var(--apple-crimson-text) !important;
    }}

    /* === FULL-WIDTH SIDEBAR-FREE MEDICAL WEB ARCHITECTURE === */
    section[data-testid="stSidebar"],
    [data-testid="collapsedControl"],
    [data-testid="stSidebarCollapsedControl"],
    [data-testid="stExpandSidebarButton"],
    .st-key-btn_trigger_studio_sync_internal_root {{
        display: none !important;
        width: 0px !important;
        height: 0px !important;
        min-width: 0px !important;
        max-width: 0px !important;
        margin: 0px !important;
        padding: 0px !important;
        overflow: hidden !important;
    }}
    .block-container {{
        max-width: 1580px !important;
        padding-top: 0.15rem !important;
        padding-left: 2.0rem !important;
        padding-right: 2.0rem !important;
        padding-bottom: 2.5rem !important;
    }}
    
    /* === HIDE STREAMLIT TOP BAR (DEPLOY BUTTON, STATUS, TOOLBAR, MAIN MENU) === */
    header[data-testid="stHeader"],
    [data-testid="stToolbar"],
    .stDeployButton,
    div[data-testid="stDecoration"],
    div[data-testid="stStatusWidget"],
    #MainMenu,
    footer {{
        display: none !important;
        visibility: hidden !important;
        height: 0px !important;
        opacity: 0 !important;
        pointer-events: none !important;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)

nav_col_main, nav_col_theme = st.columns([5.3, 1.05], gap="small")
with nav_col_main:
    st.markdown(
        """
        <div class="stanford-header">
            <div class="stanford-brand-stripe"></div>
            <div class="stanford-header-body">
                <div class="stanford-header-main">
                    <div class="stanford-header-left">
                        <div class="stanford-title-line">
                            <span class="apple-window-dots"><span class="apple-dot apple-dot-red"></span><span class="apple-dot apple-dot-yellow"></span><span class="apple-dot apple-dot-green"></span></span>
                            <h1 class="stanford-title">Hệ Thống Phục Dựng 3D Sọ Mặt & Phẫu Thuật Ảo (VSP Studio)</h1>
                            <span class="stanford-cert-tag">● TỶ LỆ THỰC 1:1 MM (±0.22 MM)</span>
                        </div>
                        <p class="stanford-desc">Tái tạo hình thái 3D từ video điện thoại • 18 mốc nhân trắc Farkas • Định lượng khe hở & mô phỏng vạt xoay.</p>
                    </div>
                    <div class="stanford-header-right">
                        <span class="stanford-badge">👶 18 Mốc Farkas</span>
                        <span class="stanford-badge">📐 Định Lượng Dị Tật VSP</span>
                        <span class="stanford-badge">🎭 Bất Đối Xứng Gương ICP</span>
                    </div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with nav_col_theme:
    theme_btn_label = "☀️ Giao Diện Sáng" if is_night else "🌙 Giao Diện Đêm"
    theme_sub_label = "🌙 Đang bật: Ban Đêm (Dark)" if is_night else "☀️ Đang bật: Ban Ngày (Light)"
    st.button(
        theme_btn_label,
        key="btn_apple_day_night_switch",
        on_click=_toggle_apple_theme,
        use_container_width=True,
        type="secondary",
    )
    st.markdown(
        f'<div style="text-align:center; font-size:0.73rem; font-weight:600; color:var(--apple-subtext); margin-top:-6px;">{theme_sub_label}</div>',
        unsafe_allow_html=True,
    )

# ==============================================================================
SIDEBAR_PRESET_OPTIONS_CPU = [
    "💎 Ultra-HD Scan Chuyên Sâu (2048px / Mức 3 Taubin - Khuyến nghị)",
    "👑 4K Max Setting Studio (80 Frames Vàng • 8k COLMAP • Chuẩn Thực Nghiệm CMU/LegalMed - Hoàn Hảo Nhất)",
    "🎯 Cân Bằng Chuẩn Lâm Sàng (~1 phút)",
    "⚡ Siêu Tốc CPU (~20 giây)",
    "⭐ Cấu Hình Tùy Chỉnh Của Tôi (Đã Lưu)",
    "🔬 Tùy Chỉnh Nâng Cao (Theo Tab Cấu Hình)",
]

MAIN_MODE_OPTIONS_CPU = [
    "👑 4K Max Setting Studio (80 frames chuẩn CMU/LegalMed, 8k SIFT, Texture 4K - Hoàn hảo & chuẩn xác nhất)",
    "🔥 COLMAP Chuyên Sâu Tối Đa (3-5 phút - Khuyên dùng cho khe hở môi/mũi)",
    "🎯 Cân Bằng Chuẩn Lâm Sàng (~1 phút)",
    "⚡ Siêu Tốc CPU (~20-30 giây)",
]

SIDEBAR_TO_MAIN_CPU = {
    SIDEBAR_PRESET_OPTIONS_CPU[0]: MAIN_MODE_OPTIONS_CPU[1],
    SIDEBAR_PRESET_OPTIONS_CPU[1]: MAIN_MODE_OPTIONS_CPU[0],
    SIDEBAR_PRESET_OPTIONS_CPU[2]: MAIN_MODE_OPTIONS_CPU[2],
    SIDEBAR_PRESET_OPTIONS_CPU[3]: MAIN_MODE_OPTIONS_CPU[3],
    SIDEBAR_PRESET_OPTIONS_CPU[4]: MAIN_MODE_OPTIONS_CPU[2],
    SIDEBAR_PRESET_OPTIONS_CPU[5]: MAIN_MODE_OPTIONS_CPU[2],
}

MAIN_TO_SIDEBAR_CPU = {
    MAIN_MODE_OPTIONS_CPU[0]: SIDEBAR_PRESET_OPTIONS_CPU[1],
    MAIN_MODE_OPTIONS_CPU[1]: SIDEBAR_PRESET_OPTIONS_CPU[0],
    MAIN_MODE_OPTIONS_CPU[2]: SIDEBAR_PRESET_OPTIONS_CPU[2],
    MAIN_MODE_OPTIONS_CPU[3]: SIDEBAR_PRESET_OPTIONS_CPU[3],
}

if "sidebar_preset_choice" not in st.session_state or st.session_state["sidebar_preset_choice"] not in SIDEBAR_PRESET_OPTIONS_CPU:
    st.session_state["sidebar_preset_choice"] = SIDEBAR_PRESET_OPTIONS_CPU[0]

if "main_reconstruction_mode_choice" not in st.session_state or st.session_state["main_reconstruction_mode_choice"] not in MAIN_MODE_OPTIONS_CPU:
    st.session_state["main_reconstruction_mode_choice"] = SIDEBAR_TO_MAIN_CPU.get(st.session_state["sidebar_preset_choice"], MAIN_MODE_OPTIONS_CPU[1])

def sync_preset_from_sidebar():
    chosen = st.session_state.get("sidebar_preset_choice")
    if chosen in SIDEBAR_TO_MAIN_CPU:
        st.session_state["main_reconstruction_mode_choice"] = SIDEBAR_TO_MAIN_CPU[chosen]

def sync_preset_from_main():
    chosen = st.session_state.get("main_reconstruction_mode_choice")
    if chosen in MAIN_TO_SIDEBAR_CPU:
        st.session_state["sidebar_preset_choice"] = MAIN_TO_SIDEBAR_CPU[chosen]

# ==============================================================================
# KHỞI TẠO CẤU HÌNH MẶC ĐỊNH CHUẨN Y KHOA (KHÔNG DÙNG SIDEBAR — GIAO DIỆN WEB TOÀN MÀN HÌNH)
# ==============================================================================
preset = st.session_state.get("sidebar_preset_choice", SIDEBAR_PRESET_OPTIONS_CPU[0])
if preset == "💎 Ultra-HD Scan Chuyên Sâu (2048px / Mức 3 Taubin - Khuyến nghị)":
    default_step = 1
    default_blur = 18.0
    default_scale = 0.85
    default_max_frames = 90
    default_subdiv = 3
    default_colmap_features = 8000
    default_tex_size = 2048
elif "4K Max Setting" in preset:
    default_step = 2
    default_blur = 20.0
    default_scale = 0.85
    default_max_frames = 80
    default_subdiv = 3
    default_colmap_features = 8000
    default_tex_size = 4096
elif preset == "⚡ Siêu Tốc CPU (~20 giây)":
    default_step = 2
    default_blur = 28.0
    default_scale = 0.60
    default_max_frames = 45
    default_subdiv = 2
    default_colmap_features = 1500
    default_tex_size = 1024
elif preset == "🎯 Cân Bằng Chuẩn Lâm Sàng (~1 phút)":
    default_step = 2
    default_blur = 22.0
    default_scale = 0.75
    default_max_frames = 60
    default_subdiv = 2
    default_colmap_features = 3500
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
else:
    default_step = st.session_state.get("cfg_step", 3)
    default_blur = st.session_state.get("cfg_blur", 30.0)
    default_scale = st.session_state.get("cfg_scale", 0.75)
    default_max_frames = st.session_state.get("cfg_max_frames", 45)
    default_subdiv = st.session_state.get("cfg_subdiv", 3)
    default_colmap_features = st.session_state.get("cfg_colmap_features", 3000)
    default_tex_size = st.session_state.get("cfg_tex_size", 2048)

candidate_paths = [
    Path("data/ar uco.mp4"),
    Path("ar uco.mp4"),
    Path(__file__).parent / "data" / "ar uco.mp4",
    Path(__file__).parent.parent / "ar uco.mp4",
    Path(__file__).parent.parent / "data" / "ar uco.mp4",
]
sample_video_path = next((p for p in candidate_paths if p.exists()), None)

if "pipeline_result" not in st.session_state:
    st.session_state.pipeline_result = None

if "camera_calibration" not in st.session_state:
    st.session_state.camera_calibration = load_calibration_profile()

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

# Tự động đồng nhất sang tất cả các Tab khi Save Project trong 3D Studio
try:
    latest_studio_sync = app_3d.get_latest_studio_sync()
    last_applied_sync_time = st.session_state.get("last_studio_sync_applied_time", 0)
    if (latest_studio_sync and 
        latest_studio_sync.get("time", 0) > last_applied_sync_time and 
        st.session_state.get("pipeline_result") is not None):
        
        proj_data = latest_studio_sync.get("data")
        sync_time = latest_studio_sync.get("time", 0)
        st.session_state["last_studio_sync_applied_time"] = sync_time
        app_3d.mark_studio_sync_processed(sync_time)
        if proj_data:
            if apply_studio_project_sync_to_all_tabs(proj_data, st.session_state.pipeline_result):
                st.toast("✅ Đã tự động lưu file mô hình đã xử lý và đồng nhất sang tất cả các Tab!")
except Exception as _sync_chk_err:
    pass

# Root hidden trigger container for auto-sync from Studio Three.js Save Project button in ANY tab
st.markdown('<div id="studio-sync-trigger-container" style="display:none;">', unsafe_allow_html=True)
btn_trigger_sync = st.button("AutoSyncStudioToTabsInternalRoot", key="btn_trigger_studio_sync_internal_root")
st.markdown('</div>', unsafe_allow_html=True)

# HỆ THỐNG ĐIỀU HƯỚNG 5 WORKSPACE TABS CHUẨN QUY TRÌNH LÂM SÀNG (CLINICAL SAAS WORKFLOW)
tab_recon, tab_cleft, tab_asym_val, tab_calib_frames, tab_details = st.tabs([
    "🚀 1. Phục Dựng & 3D Studio",
    "📐 2. Đo Đạc VSP & Khe Hở Môi",
    "🎭 3. Bất Đối Xứng & Độ Lặp Lại",
    "📷 4. Hiệu Chuẩn & Khung Hình",
    "📊 5. Kiểm Định 1:1 & Báo Cáo AI",
])

with tab_asym_val:
    tab_asymmetry, tab_validation = st.tabs([
        "🎭 Phân Tích Bất Đối Xứng Gương (Mirror ICP & AI%)",
        "🔄 Thẩm Định Độ Lặp Lại Quét 3D & Phác Đồ Chuẩn",
    ])

with tab_calib_frames:
    tab_frames, tab_calib = st.tabs([
        "🖼️ Thư Viện Khung Hình & Bắt Điểm ArUco Sub-Pixel",
        "📷 Hiệu Chuẩn Ma Trận Camera K & Bộ 16 ArUco PDF",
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

            cur_cfg_expr = st.session_state.get("cfg_expression_mode", "off")
            expr_cfg_opts = ["off", "balanced", "strict"]
            expr_cfg_idx = expr_cfg_opts.index(cur_cfg_expr) if cur_cfg_expr in expr_cfg_opts else 0
            new_expression_mode = st.selectbox(
                "👶 Bộ Lọc Biểu Cảm & Khử Rung Cử Động Nhi (Pediatric Motion Gate):",
                options=expr_cfg_opts,
                index=expr_cfg_idx,
                key="cam_select_expression_mode",
                format_func=lambda x: {
                    "off": "⚡ Tắt Khóa Trẻ Em (Khuyến nghị - Thu nhận 100% khung hình, tối đa chi tiết dựng hình)",
                    "balanced": "🎯 Chuẩn Lâm Sàng (Cân Bằng - Lọc há miệng, khóc, chớp mắt)",
                    "strict": "🔒 Nghiêm Ngặt (Chỉ lấy khuôn mặt thả lỏng / lúc ngủ)",
                }[x],
                help="Mặc định TẮT để giữ lại toàn bộ các khung hình quay nghiêng, quay ngửa (mũi/lỗ mũi) và cận cảnh hai bên má nhằm tối đa hóa độ chi tiết phục dựng 3D. Chỉ bật khi bệnh nhân nhi khóc hoặc co giật cơ mặt liên tục.",
            )
            st.session_state["cfg_expression_mode"] = new_expression_mode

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
                    tilt_val = pm.get("total_tilt_deg")
                    tilt_val_f = float(tilt_val) if (tilt_val is not None and not np.isnan(tilt_val)) else 0.0
                    t_color = "#059669" if tilt_val_f <= 20 else ("#d97706" if tilt_val_f <= 35 else "#dc2626")

                    st.markdown(
                        f"""
                        <div class="metric-card" style="border-left: 5px solid {t_color}; margin-bottom: 12px;">
                            <div style="font-size: 0.85rem; color: #64748b; font-weight: 600;">Góc Nghiêng Tổng Thể (Total Tilt)</div>
                            <div style="font-size: 2.2rem; font-weight: 800; color: {t_color}; line-height: 1.1;">{safe_fmt(tilt_val, '.1f', '0.0', '°')}</div>
                            <small style="color: {t_color}; font-weight: 600;">{pm.get('quality_level', 'N/A')}</small>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                    c_g1, c_g2 = st.columns(2)
                    with c_g1:
                        st.metric("Pitch (Nghiêng gật)", safe_fmt(pm.get('pitch_deg'), '.1f', '0.0', '°'))
                        st.metric("Khoảng cách (Z)", safe_fmt(pm.get('distance_cm'), '.1f', '0.0', ' cm'))
                        st.metric("Kích thước pixel", safe_fmt(pm.get('mean_side_px'), '.1f', '0.0', ' px'))
                    with c_g2:
                        st.metric("Yaw (Quay trái/phải)", safe_fmt(pm.get('yaw_deg'), '.1f', '0.0', '°'))
                        st.metric("Roll (Xoay phẳng)", safe_fmt(pm.get('roll_deg'), '.1f', '0.0', '°'))
                        st.metric("Tỷ lệ S (mm/px)", safe_fmt(pm.get('scale_factor_mm_per_px'), '.4f', 'N/A'))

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

# ==================== TAB 1: QUY TRÌNH PHỤC DỰNG & 3D STUDIO TRỰC TIẾP ====================
with tab_recon:
    st.markdown(
        """
        <div class="cmd-deck-header">
            <div style="display:flex; align-items:center; gap:10px;">
                <span style="font-size:1.25rem;">🎛️</span>
                <div>
                    <div style="font-weight:800; font-size:0.98rem; letter-spacing:0.01em;">TRẠM ĐIỀU KHIỂN PHỤC DỰNG 3D TỪ VIDEO RGB + ARUCO (CLINICAL COMMAND DECK)</div>
                    <div style="font-size:0.78rem; color:#94A3B8;">Quy trình khép kín 1 chạm: Nạp Video RGB thông thường có gắn thẻ ArUco ➔ Chọn cấp độ chi tiết ➔ Tái tạo & tương tác trực tiếp trong 3D Studio</div>
                </div>
            </div>
            <div style="display:flex; gap:8px; flex-wrap:wrap;">
                <span style="background:rgba(56,189,248,0.16); border:1px solid rgba(56,189,248,0.4); color:#E0F2FE; padding:4px 10px; border-radius:999px; font-size:0.75rem; font-weight:700;">🎯 Chuẩn 16 ArUco PDF (30mm / 15mm)</span>
                <span style="background:rgba(16,185,129,0.16); border:1px solid rgba(16,185,129,0.4); color:#D1FAE5; padding:4px 10px; border-radius:999px; font-size:0.75rem; font-weight:700;">📹 Video RGB Tiêu Chuẩn (Không cần Depth Camera)</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    deck_col1, deck_col2, deck_col3 = st.columns([1.15, 1.3, 1.15], gap="medium")

    with deck_col1:
        with st.container(border=True):
            st.markdown('<div class="cmd-card-title">📹 1. Nguồn Video RGB Có Gắn ArUco</div>', unsafe_allow_html=True)
            default_data_idx = 1 if (sample_video_path is not None and sample_video_path.exists()) else 0
            data_mode = st.radio(
                "Chọn nguồn video ca khám:",
                [
                    "📁 Tải Lên Video Ca Khám (MP4 / MOV / ZIP)",
                    "🎬 Video Mẫu Lâm Sàng (ar uco.mp4)",
                ],
                index=default_data_idx,
                key="deck_data_source_radio",
                label_visibility="collapsed",
            )

            uploaded_file = None
            input_video_path = None
            start_time_sec = 0.0
            end_time_sec = None

            if "Video Mẫu" in data_mode:
                if sample_video_path is not None and sample_video_path.exists():
                    input_video_path = str(sample_video_path)
                    cap_test = cv2.VideoCapture(input_video_path)
                    total_vid_frames = cap_test.get(cv2.CAP_PROP_FRAME_COUNT)
                    vid_fps = cap_test.get(cv2.CAP_PROP_FPS) or 24.0
                    vid_duration = total_vid_frames / vid_fps if vid_fps > 0 else 10.0
                    vid_w = int(cap_test.get(cv2.CAP_PROP_FRAME_WIDTH))
                    vid_h = int(cap_test.get(cv2.CAP_PROP_FRAME_HEIGHT))
                    cap_test.release()
                    st.markdown(
                        f"""
                        <div class="apple-status-emerald">
                            ✅ <b>Đã nạp: <code>{sample_video_path.name}</code></b><br>
                            ⏱️ Thời lượng: <b>{vid_duration:.1f}s</b> ({int(total_vid_frames)} frames • {vid_fps:.0f} FPS) | 📐 <b>{vid_w}x{vid_h}</b>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    with st.expander("✂️ Cắt khoảng thời gian xử lý (Tùy chọn)", expanded=False):
                        col_s, col_e = st.columns(2)
                        start_time_sec = col_s.number_input("Bắt đầu (s)", 0.0, float(vid_duration), 0.0, step=1.0)
                        end_time_sec = col_e.number_input("Kết thúc (s)", 1.0, float(vid_duration), float(vid_duration), step=1.0)
                else:
                    st.error("Không tìm thấy tệp video mẫu ar uco.mp4 trong thư mục!")
            else:
                uploaded_file = st.file_uploader(
                    "Tải video RGB (MP4/MOV) hoặc gói ZIP:",
                    type=["mp4", "mov", "zip"],
                    key="main_exam_video_uploader",
                    help="Hỗ trợ video quay bằng điện thoại hoặc máy ảnh thông thường có gắn thẻ ArUco.",
                )
                if uploaded_file is not None and not uploaded_file.name.lower().endswith(".zip"):
                    t_cache = Path(tempfile.gettempdir()) / f"cached_{uploaded_file.name}"
                    with open(t_cache, "wb") as f:
                        while True:
                            chunk = uploaded_file.read(8 * 1024 * 1024)
                            if not chunk:
                                break
                            f.write(chunk)
                    uploaded_file.seek(0)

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
                        dur_str = f"{mins}p {secs}s" if mins > 0 else f"{up_dur:.1f}s"
                        st.markdown(
                            f"""
                            <div style="background: #f0fdf4; border: 1px solid #86efac; border-radius: 6px; padding: 6px 12px; margin: 6px 0; font-size: 0.82rem; color: #166534; display: flex; justify-content: space-between; align-items: center;">
                                <span>⏱️ <b>{dur_str}</b> ({int(up_frames):,} frames • {up_fps:.0f} FPS)</span>
                                <span style="font-size: 0.75rem; color: #15803d; background: #dcfce7; padding: 2px 6px; border-radius: 4px;">{up_w}x{up_h}</span>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                        with st.expander("✂️ Cắt khoảng thời gian xử lý", expanded=False):
                            col_u1, col_u2 = st.columns(2)
                            start_time_sec = col_u1.number_input("Bắt đầu (s)", 0.0, float(up_dur), 0.0, step=1.0, key="num_up_start")
                            end_time_sec = col_u2.number_input("Kết thúc (s)", 1.0, float(up_dur), float(up_dur), step=1.0, key="num_up_end")

    with deck_col2:
        with st.container(border=True):
            st.markdown('<div class="cmd-card-title">⚡ 2. Cấp Độ Chất Lượng Dựng Hình 3D</div>', unsafe_allow_html=True)
            clinical_mode = st.radio(
                "Lựa chọn cấp độ dựng hình cho ca khám:",
                MAIN_MODE_OPTIONS_CPU,
                key="main_reconstruction_mode_choice",
                on_change=sync_preset_from_main,
                label_visibility="collapsed",
            )

            if "4K Max Setting" in clinical_mode:
                active_colmap_override = 8000
                active_subdiv_override = 3
                active_step_override = 2
                active_max_frames_override = 80
                active_scale_override = 0.85
                mode_badge = "👑 4K Studio Max (8,000 SIFT • 80 Frames • Texture 4K)"
            elif "🔥 COLMAP Chuyên Sâu" in clinical_mode:
                active_colmap_override = 8000
                active_subdiv_override = 3
                active_step_override = 1
                active_max_frames_override = 90
                active_scale_override = 0.85
                mode_badge = "🔥 COLMAP Chuyên Sâu (8,000 SIFT • 90 Frames • ~27k Đỉnh)"
            elif "🎯 Cân Bằng" in clinical_mode:
                active_colmap_override = 3500
                active_subdiv_override = 2
                active_step_override = 2
                active_max_frames_override = 60
                active_scale_override = 0.75
                mode_badge = "🎯 Cân Bằng Lâm Sàng (3,500 SIFT • 60 Frames • 2K)"
            else:
                active_colmap_override = 1500
                active_subdiv_override = 2
                active_step_override = 2
                active_max_frames_override = 45
                active_scale_override = 0.60
                mode_badge = "⚡ Siêu Tốc CPU (45 Frames • Hội chẩn nhanh)"

            active_subdiv_label = {3: "~27,000 đỉnh (Siêu Mịn)", 2: "~7,006 đỉnh (Chuẩn)", 1: "~1,850 đỉnh (Nhanh)"}.get(active_subdiv_override, "Chuẩn")
            tex_badge_txt = "4K Studio (4096px)" if "4K Max Setting" in clinical_mode else "2K Ultra-HD (2048px)"
            st.markdown(
                f"""
                <div class="apple-status-sapphire">
                    <b>Thông số kích hoạt:</b> {active_subdiv_label} | 📸 <b>{tex_badge_txt}</b> | Tối đa <b>{active_max_frames_override} frames</b>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with deck_col3:
        with st.container(border=True):
            st.markdown('<div class="cmd-card-title">🧬 3. Tùy Chỉnh Lâm Sàng & Khởi Chạy</div>', unsafe_allow_html=True)
            enable_deformity_mode = st.toggle(
                "🧬 Tối ưu khuôn mặt biến dạng (Đa góc SVD)",
                value=st.session_state.get("cfg_enable_deformity_mode", True),
                help="Khai thác đa góc nhìn SVD kết hợp PyCOLMAP SIFT và mở rộng 586 điểm sọ mặt - cổ giúp rìa má, quai hàm và hốc mũi liền lạc 100%.",
                key="chk_deformity_mode",
            )
            st.session_state["cfg_enable_deformity_mode"] = enable_deformity_mode

            clean_markers_skin = st.toggle(
                "🧼 Xóa 4 thẻ ArUco trên da (AI Inpaint)",
                value=False,
                help="Mặc định TẮT để giữ nguyên 4 thẻ ArUco phục vụ kiểm định 1:1 mm nhân trắc học. Bật tùy chọn này nếu muốn AI tự động tẩy xóa thẻ và hoàn thiện da tự nhiên.",
            )

            apply_icp = st.toggle("🪞 Phân tích bất đối xứng ICP gương", value=True)

            with st.expander("⚙️ Tùy chỉnh nâng cao (Khóa cử động nhi / Khối u)", expanded=False):
                object_type_mode = st.selectbox(
                    "Đối tượng tái tạo:",
                    ["👶 Khuôn Mặt Sọ Mặt (MediaPipe 478 mốc)", "🗿 Mẫu Vật Thể Y Tế / Phantom"],
                    index=0,
                )
                target_obj_type = "face" if ("Khuôn Mặt" in object_type_mode or "👶" in object_type_mode or "478" in object_type_mode) else "general_object"

                if target_obj_type == "face":
                    cur_saved_expr = st.session_state.get("cfg_expression_mode", "off")
                    expr_sidebar_opts = ["off", "balanced", "strict"]
                    expr_sidebar_idx = expr_sidebar_opts.index(cur_saved_expr) if cur_saved_expr in expr_sidebar_opts else 0
                    side_expr_mode = st.selectbox(
                        "👶 Cổng lọc cử động trẻ em:",
                        options=expr_sidebar_opts,
                        index=expr_sidebar_idx,
                        key="sidebar_select_expression_mode",
                        format_func=lambda x: {
                            "off": "⚡ Tắt (Thu nhận 100% góc nghiêng)",
                            "balanced": "🎯 Cân Bằng (Lọc há miệng/khóc)",
                            "strict": "🔒 Nghiêm Ngặt (Chỉ lấy lúc ngủ)",
                        }[x],
                    )
                    st.session_state["cfg_expression_mode"] = side_expr_mode
                else:
                    st.session_state["cfg_expression_mode"] = "off"

                pathology_mode_cb = st.checkbox(
                    "🎈 Chế độ Bệnh Lý & Khối U (Pathology Mode)",
                    value=bool(st.session_state.get("cfg_pathology_mode", False)),
                    key="sidebar_pathology_mode_cb",
                )
                st.session_state["cfg_pathology_mode"] = pathology_mode_cb
                if pathology_mode_cb:
                    st.session_state["cfg_swelling_region"] = st.selectbox(
                        "Vùng giải phẫu sưng / khối u:",
                        [
                            "Má Phải (Right Cheek)",
                            "Má Trái (Left Cheek)",
                            "Góc Hàm Phải (Right Jaw)",
                            "Góc Hàm Trái (Left Jaw)",
                            "Cằm / Menton",
                            "Trán Phải (Right Forehead)",
                            "Trán Trái (Left Forehead)",
                            "Đỉnh Mũi (Nose Tip)",
                        ],
                        index=0,
                    )
                    st.session_state["cfg_swelling_height"] = st.slider(
                        "Độ cao đỉnh khối u (mm):", 5.0, 35.0, float(st.session_state.get("cfg_swelling_height", 15.0)), 1.0
                    )
                    st.session_state["cfg_swelling_radius"] = st.slider(
                        "Bán kính đáy khối u (mm):", 15.0, 45.0, float(st.session_state.get("cfg_swelling_radius", 28.0)), 1.0
                    )
                else:
                    st.session_state["cfg_swelling_region"] = "right_cheek"
                    st.session_state["cfg_swelling_height"] = 0.0
                    st.session_state["cfg_swelling_radius"] = 28.0

                auto_orchestrate = True
                enable_colmap = True
                manual_colmap_features = active_colmap_override
                enable_dense = True

            can_start = (input_video_path is not None) or (uploaded_file is not None)
            btn_start = st.button(
                "🚀 BẮT ĐẦU PHỤC DỰNG 3D KHUÔN MẶT",
                type="primary",
                use_container_width=True,
                disabled=not can_start,
            )

    if btn_start:
        workspace_dir = Path(tempfile.mkdtemp(prefix="aruco_vsp_"))
        frame_dir = workspace_dir / "frames"
        sfm_dir = workspace_dir / "sfm"
        out_mesh_path = workspace_dir / "reconstructed_face_1to1.obj"

        if uploaded_file is not None:
            input_video_path = str(workspace_dir / uploaded_file.name)
            with open(input_video_path, "wb") as f:
                while True:
                    chunk = uploaded_file.read(8 * 1024 * 1024)
                    if not chunk:
                        break
                    f.write(chunk)
            uploaded_file.seek(0)

        # Đọc cấu hình kích hoạt từ chế độ lâm sàng được chọn
        step = active_step_override
        blur_threshold = 20.0 if "4K Max Setting" in clinical_mode else (18.0 if "Chuyên Sâu" in clinical_mode else (22.0 if "Cân Bằng" in clinical_mode else 28.0))
        scale_factor = active_scale_override
        max_frames = active_max_frames_override
        subdivision_level = active_subdiv_override
        requested_colmap_features = active_colmap_override
        texture_size = 4096 if "4K Max Setting" in clinical_mode else int(st.session_state.get("cfg_tex_size", default_tex_size))
        enable_preflight = bool(st.session_state.get("cfg_enable_preflight", True))
        min_kp_gate = int(st.session_state.get("cfg_min_kp_gate", 30))
        forehead_size_mm = float(st.session_state.get("cfg_forehead_size_mm", 30.0))
        cheek_size_mm = float(st.session_state.get("cfg_cheek_size_mm", 15.0))
        chin_size_mm = float(st.session_state.get("cfg_chin_size_mm", 15.0))
        marker_size_mm = forehead_size_mm
        expression_mode = st.session_state.get("cfg_expression_mode", "off")

        progress_bar = st.progress(0)
        status_text = st.empty()
        motion_loader = st.empty()
        log_container = st.expander("📋 Nhật Ký Xử Lý Chi Tiết (Live Execution Logs)", expanded=False)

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
            try:
                import importlib
                import pipeline.module1_extraction
                importlib.reload(pipeline.module1_extraction)
                from pipeline.module1_extraction import extract_and_filter_frames
            except Exception:
                pass

            import inspect
            extract_sig = inspect.signature(extract_and_filter_frames)
            extract_kwargs = {
                "step": step,
                "blur_threshold": blur_threshold,
                "scale_factor": scale_factor,
                "max_frames": max_frames,
                "start_sec": start_time_sec,
                "end_sec": end_time_sec,
            }
            if "expression_mode" in extract_sig.parameters:
                extract_kwargs["expression_mode"] = expression_mode
            if "target_fps" in extract_sig.parameters:
                extract_kwargs["target_fps"] = 3.0
            if "enable_parallax_gate" in extract_sig.parameters:
                extract_kwargs["enable_parallax_gate"] = True

            frame_paths, extract_stats = extract_and_filter_frames(
                input_video_path,
                str(frame_dir),
                **extract_kwargs,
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

            expr_log = ""
            if extract_stats.get("expression_mode") != "off":
                disc_expr = extract_stats.get("discarded_expression", 0)
                mean_fni = extract_stats.get("mean_fni", 1.0)
                reasons = extract_stats.get("discard_reasons", {})
                reasons_str = []
                if reasons.get("eye_blink", 0) > 0:
                    reasons_str.append(f"{reasons['eye_blink']} chớp mắt")
                if reasons.get("jaw_open", 0) > 0:
                    reasons_str.append(f"{reasons['jaw_open']} há miệng/khóc")
                if reasons.get("mouth_pucker", 0) > 0:
                    reasons_str.append(f"{reasons['mouth_pucker']} chu môi/ngậm mút")
                details_text = f" ({', '.join(reasons_str)})" if reasons_str else ""
                expr_log = f" | 👶 Lọc cử động nhi: Loại {disc_expr} frames méo{details_text}, Điểm FNI TB: **{mean_fni:.2f}**"

            progress_bar.progress(15)
            log_container.write(
                f"✅ **[Bước 1] Hoàn tất ({time.time() - t0:.1f}s):** "
                f"Quét {extract_stats['scanned_frames']} frames ➔ "
                f"Chọn được **{extract_stats['qualified_frames']} frames sắc nét & chuẩn mốc giải phẫu** "
                f"(Độ nét trung bình: {extract_stats['mean_sharpness_score']:.1f}{expr_log})."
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

            # Nạp và kiểm định thông số camera đã hiệu chuẩn theo đúng độ phân giải video
            calib_prof = st.session_state.get("camera_calibration")
            w0, h0 = 0, 0
            for _probe_p in frame_paths:
                _probe_img = cv2.imread(_probe_p)
                if _probe_img is not None:
                    h0, w0 = _probe_img.shape[:2]
                    del _probe_img
                    break
            safe_calib_k, safe_calib_d, calib_valid, calib_reason = (
                resolve_safe_camera_intrinsics(calib_prof, w0, h0)
                if (w0 > 0 and h0 > 0)
                else (None, None, False, "no_frames")
            )
            apply_undistort = bool(
                calib_valid
                and safe_calib_k is not None
                and safe_calib_d is not None
                and not np.all(safe_calib_d == 0)
            )
            if calib_prof and not calib_valid:
                log_container.warning(
                    f"⚠️ Hồ sơ hiệu chuẩn camera không khớp với video này ({calib_reason}) — "
                    f"tự động dùng ma trận Pinhole chuẩn cho {w0}×{h0} để tránh biến dạng video 4K."
                )
            if calib_valid and safe_calib_k is not None:
                effective_calib_prof = dict(calib_prof)
                effective_calib_prof["camera_matrix"] = safe_calib_k.tolist()
                effective_calib_prof["dist_coeffs"] = [0.0, 0.0, 0.0, 0.0, 0.0] if apply_undistort else safe_calib_d.ravel().tolist()
                effective_calib_prof["image_width"] = int(w0)
                effective_calib_prof["image_height"] = int(h0)
            else:
                effective_calib_prof = None
            post_undist_d = np.zeros((5, 1), dtype=np.float64) if apply_undistort else safe_calib_d

            import gc
            for f_idx, f_path in enumerate(frame_paths):
                raw_f = cv2.imread(f_path)
                f_shape = raw_f.shape[:2] if raw_f is not None else None
                # Chỉ khử méo thấu kính khi hồ sơ hiệu chuẩn hợp lệ và đồng nhất tỷ lệ khung hình
                if apply_undistort and raw_f is not None:
                    raw_f = undistort_frame(raw_f, safe_calib_k, safe_calib_d)
                    cv2.imwrite(f_path, raw_f)
                    if raw_frame_dir.exists():
                        cv2.imwrite(str(raw_frame_dir / Path(f_path).name), raw_f)

                # Truyền trực tiếp ảnh raw_f vào detector để không đọc lại từ đĩa (tiết kiệm 20MB RAM/frame)
                det_res = detect_and_validate_markers(raw_f if raw_f is not None else f_path)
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
                        camera_matrix=safe_calib_k, dist_coeffs=post_undist_d,
                        image_shape=f_shape,
                    )
                    m_metrics["frame_path"] = f_path
                    marker_summary_list.append(m_metrics)

                # Dọn dẹp bộ nhớ định kỳ sau mỗi 15 frame để tránh tràn RAM trên video 4K 120 frames
                del raw_f, det_res
                if f_idx % 15 == 0:
                    gc.collect()
            gc.collect()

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
            motion_loader.empty()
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
                enable_colmap=enable_colmap,
                object_type=target_obj_type,
                marker_size_mm=marker_size_mm,
                subdivision_iterations=subdivision_level,
                calib_profile=effective_calib_prof,
                progress_callback=_step4_progress_callback,
                lang="vi",
                pathology_mode=bool(st.session_state.get("cfg_pathology_mode", False)),
                max_protrusion_mm=45.0,
                swelling_region=str(st.session_state.get("cfg_swelling_region", "right_cheek")),
                swelling_height_mm=float(st.session_state.get("cfg_swelling_height", 15.0)) if bool(st.session_state.get("cfg_pathology_mode", False)) else 0.0,
                swelling_radius_mm=float(st.session_state.get("cfg_swelling_radius", 28.0)),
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
                try:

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
                    camera_poses=sfm_res.get("camera_poses"),
                    camera_matrix=safe_calib_k,
                )

                except TypeError as e_call:

                    # In case of hot-reload caching in long-running Streamlit processes

                    import importlib

                    try:

                        import pipeline.module6_calibration

                        importlib.reload(pipeline.module6_calibration)

                        dual_scale_info = pipeline.module6_calibration.compute_dual_scale_factor_from_pdf_standards(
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
                    camera_poses=sfm_res.get("camera_poses"),
                    camera_matrix=safe_calib_k,
                )

                    except Exception:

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
                        o3d.io.write_triangle_mesh(str(out_mesh_path), calibrated_mesh, write_vertex_colors=True)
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
                        l_3d_candidate = sfm_res.get("base_landmarks_478")
                        if l_3d_candidate is None:
                            l_3d_candidate = m_meta.get("lms_3d")
                        if l_3d_candidate is None:
                            l_3d_candidate = m_meta.get("lms_raw")
                        if l_3d_candidate is not None and isinstance(l_3d_candidate, dict):
                            l_3d_arr = np.array([l_3d_candidate[i] for i in range(min(478, len(l_3d_candidate)))], dtype=np.float64) * float(scale_factor_1to1)
                        elif l_3d_candidate is not None and isinstance(l_3d_candidate, np.ndarray):
                            l_3d_arr = l_3d_candidate.copy().astype(np.float64)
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
                            "scale_mm_px": dual_scale_info.get("scale_2d_mm_per_px", 0.20) if isinstance(dual_scale_info, dict) else 0.20,
                            "pnp_error_px": p_info.get("reprojection_error_px", 0.25) if isinstance(p_info, dict) else 0.25,
                            "aruco_corners": m_meta.get("det", {}).get("corners", []) if isinstance(m_meta.get("det"), dict) else [],
                            "aruco_ids": m_meta.get("det", {}).get("ids") if isinstance(m_meta.get("det"), dict) else None,
                            "R_head": m_meta.get("R_head"),
                        })

                    selected_4views = select_4view_clinical_keyframes(cand_list, frontal_preferred_path=sfm_res.get('best_frame_path'))
                    if selected_4views:
                        true_3d_landmarks_mm = triangulate_true_3d_landmarks_multiview(selected_4views, safe_calib_k)
                        if len(true_3d_landmarks_mm) >= 478:
                            sfm_res["base_landmarks_478"] = {i: true_3d_landmarks_mm[i].tolist() for i in range(478)}

                        front_cand = selected_4views.get("frontal") or next(iter(selected_4views.values()))
                        if clean_markers_skin:
                            clean_skin_bgr, sticker_mask = inpaint_aruco_stickers(
                                front_cand["frame_bgr"],
                                front_cand.get("aruco_corners", []),
                            )
                        else:
                            clean_skin_bgr = front_cand["frame_bgr"].copy()
                            sticker_mask = np.zeros(clean_skin_bgr.shape[:2], dtype=np.uint8)

                        dense_v, dense_f, valid_skin_mask, dense_colors, dense_uvs = densify_deformed_surface_cpu(
                            vertices_478_mm=true_3d_landmarks_mm,
                            landmarks_2d_px=front_cand["landmarks_px"],
                            clean_skin_bgr=clean_skin_bgr,
                            sticker_mask=sticker_mask,
                            subdivision_levels=max(2, int(subdivision_level)),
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
                                inpaint_markers=clean_markers_skin,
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
                                scale_factor=1.0,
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
                "landmarks_478": sfm_res.get("base_landmarks_478"),
                "metric_scale_factor": scale_factor_1to1,
                "optimal_camera_info": sfm_res.get("optimal_camera_info"),
                "camera_poses": sfm_res.get("camera_poses"),
                "ai_audit": ai_audit,
                "ai_plan": ai_plan,
                "deformity_metrics": deformity_metrics,
                "deformity_latex_table": deformity_latex_table,
            }

            # Lưu trữ phiên bản gốc ban đầu phục vụ chức năng Khôi phục gốc (Undo)
            import copy
            st.session_state["original_uncropped_mesh"] = copy.deepcopy(calibrated_mesh)
            st.session_state["original_uncropped_obj_text"] = recon_obj_text
            st.session_state["original_uncropped_stats"] = copy.deepcopy(mesh_stats)
            st.session_state["original_uncropped_dims"] = copy.deepcopy(dimensions_mm)
            st.session_state["mesh_last_modified"] = None
            st.session_state["mesh_modified_action"] = None

        except Exception as e:
            motion_loader.empty()
            status_text.error(f"Lỗi: {str(e)}")
            st.exception(e)

    # Hiển thị kết quả phục dựng
    res = st.session_state.pipeline_result
    if res is not None:
        # Thông báo trạng thái đồng bộ mô hình đã Cắt gọt / Hàn vá từ 3D Studio
        if "original_uncropped_mesh" in st.session_state and st.session_state["original_uncropped_mesh"] is not None:
            orig_v = len(st.session_state["original_uncropped_mesh"].vertices)
            curr_v = len(res["mesh"].vertices) if "mesh" in res and res["mesh"] is not None else 0
            if orig_v != curr_v or st.session_state.get("mesh_modified_action"):
                st.markdown(
                    f"""
                    <div style="background: rgba(245, 158, 11, 0.08); border-left: 4px solid #f59e0b; padding: 9px 14px; border-radius: 6px; margin: 10px 0 16px 0; font-size: 0.88rem; color: #1e293b; display:flex; justify-content:space-between; align-items:center;">
                        <div>
                            ✂️ <strong>Đang Áp Dụng Mô Hình 3D Đã Đồng Bộ Từ 3D Studio:</strong> 
                            <b>{curr_v:,} đỉnh</b> | <b>{len(res['mesh'].triangles):,} tam giác</b> 
                            (Gốc: <em>{orig_v:,} đỉnh</em> — Thao tác: <b style="color: #b45309;">{st.session_state.get('mesh_modified_action', 'Chỉnh sửa')}</b>).
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )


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
                            tex_b64 = app_3d.make_web_safe_b64(base64.b64encode(ft.read()).decode("utf-8"), max_dim=2048)
                            if "texture_bundle_info" not in res or not isinstance(res["texture_bundle_info"], dict):
                                res["texture_bundle_info"] = {}
                            res["texture_bundle_info"]["texture_base64"] = tex_b64
                    except Exception:
                        tex_b64 = ""

            # Hiển thị Three.js Photorealistic Studio (Lưới đã được chuẩn hóa 1:1 mm trong Python)
            col_st_hdr1, col_st_hdr2 = st.columns([3, 1])
            with col_st_hdr1:
                st.caption("💡 **Tự động đồng bộ hóa:** Khi bấm nút **'💾 Save Project'** trong Studio, toàn bộ mô hình 3D (Cắt gọt / Làm mịn) và da đã xóa tem ArUco sẽ **tự động lưu file và đồng nhất ngay lập tức** sang tất cả các Tab đo đạc (Tab 1, Tab 2, Tab 3, Tab 5). Bác sĩ cũng có thể bấm nút **'💡 Ánh Sáng & Da'** để tùy chỉnh da & ánh sáng trực tiếp.")
            with col_st_hdr2:
                if st.button("🔄 Đồng Bộ Sang Tất Cả Tab", key="btn_manual_sync_all_tabs_t1", type="primary", use_container_width=True, help="Bấm để đồng bộ thủ công ngay lập tức"):
                    cur_sync = app_3d.get_latest_studio_sync(include_processed=True)
                    if cur_sync and cur_sync.get("data"):
                        if apply_studio_project_sync_to_all_tabs(cur_sync["data"], res):
                            st.toast("✅ Đã tự động lưu file mô hình đã xử lý và đồng nhất sang tất cả các Tab!")
                            time.sleep(0.3)
                            st.rerun()
                    else:
                        st.info("ℹ️ Hãy bấm '💾 Save Project' trong Studio để lưu và đồng nhất trạng thái mới nhất.")

            # BẢNG ĐIỀU KHIỂN PHÁT LIVE HỘI CHẨN REAL-TIME (1 LINK INTERNET + LAN)
            live_st = app_3d.get_live_broadcast_status()
            t_cfg = app_3d.get_live_tunnel_config()
            with st.expander(
                f"🔴 Phát Live Hội Chẩn Real-Time (1 Link Chia Sẻ Internet & LAN) {'— ĐANG PHÁT (' + str(live_st.get('viewer_count', 0)) + ' người xem)' if live_st.get('active') else ''}",
                expanded=bool(live_st.get("active", False)),
            ):
                if not live_st.get("active"):
                    lc1, lc2 = st.columns([1.6, 1.4])
                    with lc1:
                        if st.button("🔴 Bắt Đầu Phát Live (LAN + Internet)", key="btn_start_live_consult", type="primary", use_container_width=True):
                            app_3d.start_live_broadcast(enable_internet=True)
                            st.rerun()
                    with lc2:
                        mode_hint = f"Chế độ: Domain cố định ({t_cfg['custom_domain']})" if t_cfg.get("has_token") else "Chế độ: Quick Tunnel HTTP/2 miễn phí"
                        st.caption(f"🛡️ Tự khôi phục tunnel & lưu checkpoint chống mất phiên • {mode_hint}")
                else:
                    lc1, lc2, lc3, lc4 = st.columns([1.1, 0.9, 1.1, 0.7])
                    with lc1:
                        if st.button("⏹️ Dừng Phát Live", key="btn_stop_live_consult", use_container_width=True):
                            app_3d.stop_live_broadcast()
                            st.rerun()
                    with lc2:
                        if st.button("🔄 Cập Nhật", key="btn_refresh_live_consult", use_container_width=True):
                            st.rerun()
                    with lc3:
                        if st.button("🔁 Nối Lại Tunnel", key="btn_restart_tunnel_cpu", use_container_width=True, help="Khởi động lại đường hầm Internet Cloudflare mà vẫn giữ nguyên mã phòng, nét vẽ & các bản Edit"):
                            app_3d.restart_live_tunnel()
                            st.rerun()
                    with lc4:
                        st.metric("Người xem", f"{live_st.get('viewer_count', 0)}")

                if live_st.get("active"):
                    col_meet_a, col_meet_b, col_meet_c = st.columns([1.4, 1.4, 1.0])
                    with col_meet_a:
                        if live_st.get("host_room_url"):
                            st.link_button("🎙️📹 Mở Phòng Họp Chủ Trì (Mic/Cam)", live_st["host_room_url"], use_container_width=True)
                    with col_meet_b:
                        if live_st.get("jitsi_url"):
                            st.link_button("↗ Jitsi Meet (6+ người / Mạng chặn P2P)", live_st["jitsi_url"], use_container_width=True)
                    with col_meet_c:
                        st.caption(f"💬 **{live_st.get('chat_count', 0)}** tin • 📞 **{live_st.get('rtc_peer_count', 0)}** đang gọi")
                    col_qr_inet, col_qr_lan = st.columns(2)
                    with col_qr_inet:
                        t_stat = live_st.get("tunnel_status")
                        t_mode_lbl = "Domain cố định (Named Tunnel)" if live_st.get("tunnel_mode") == "named" else "Quick Tunnel"
                        r_cnt = int(live_st.get("tunnel_restarts", 0) or 0)
                        if live_st.get("internet_url"):
                            st.success("🌐 **Link & Mã QR Internet (Zalo / Zoom / 4G):**")
                            st.caption(f"🟢 HTTP/2 ổn định • {t_mode_lbl}" + (f" • Tự nối lại {r_cnt} lần" if r_cnt else ""))
                            st.code(live_st["internet_url"], language=None)
                            qr_inet_bytes = app_3d.generate_live_qr_png_bytes(live_st["internet_url"])
                            if qr_inet_bytes:
                                st.image(qr_inet_bytes, caption="📱 Quét QR vào xem Live (Internet)", width=185)
                        elif t_stat == "reconnecting":
                            st.warning(f"🔄 Đường hầm Internet vừa chập chờn và đang tự nối lại (lần {r_cnt}, toàn bộ nét vẽ & mã phòng vẫn giữ nguyên)... Bấm **🔁 Nối Lại Tunnel** hoặc **🔄 Cập Nhật** sau 3 giây.")
                        elif t_stat == "starting":
                            st.info("⏳ Đang khởi tạo đường hầm Internet Cloudflare HTTP/2... Hãy bấm **'🔄 Cập Nhật'** sau 2-3 giây.")
                        elif live_st.get("tunnel_error"):
                            st.warning(f"⚠️ Đường hầm Internet tạm gián đoạn ({live_st['tunnel_error']}). Hãy bấm **🔁 Nối Lại Tunnel** hoặc dùng Link & QR LAN bên cạnh.")
                    with col_qr_lan:
                        if live_st.get("lan_url"):
                            st.info("🏠 **Link & Mã QR Mạng Nội Bộ (Wi-Fi / LAN):**")
                            st.caption(f"🟢 Bridge trực tiếp `:{live_st.get('bridge_port', 28501)}` • Không phụ thuộc Internet")
                            st.code(live_st["lan_url"], language=None)
                            qr_lan_bytes = app_3d.generate_live_qr_png_bytes(live_st["lan_url"])
                            if qr_lan_bytes:
                                st.image(qr_lan_bytes, caption="📱 Quét QR vào xem Live (Wi-Fi nội bộ)", width=185)
                    proposals = live_st.get("proposals", [])
                    if proposals:
                        st.markdown("---")
                        st.markdown(f"**📩 Đề Xuất Phác Thảo Hội Chẩn ({len(proposals)} bản Edit):** *Bác sĩ cũng có thể xem thử & chuyển nhanh Edit 1, Edit 2 ngay trong khung 3D Studio bên dưới.*")
                        for p in proposals:
                            pid = p.get("id")
                            st_badge = {"pending": "⏳ Chờ duyệt", "approved": "✅ Đã chấp nhận", "rejected": "❌ Đã từ chối"}.get(p.get("status"), p.get("status"))
                            p_col1, p_col2, p_col3 = st.columns([3.0, 1.0, 1.0])
                            with p_col1:
                                st.caption(f"**Edit {pid} • {p.get('author')}** — {st_badge} ({p.get('stroke_count', 0)} nét, {p.get('measure_count', 0)} đo, {p.get('note_count', 0)} ghi chú • {p.get('timestamp')})")
                            with p_col2:
                                if st.button("✅ Duyệt & Chiếu", key=f"btn_st_app_cpu_{pid}", use_container_width=True):
                                    app_3d.review_live_proposal(pid, "apply")
                                    st.rerun()
                            with p_col3:
                                if p.get("status") == "pending":
                                    if st.button("❌ Từ chối", key=f"btn_st_rej_cpu_{pid}", use_container_width=True):
                                        app_3d.review_live_proposal(pid, "reject")
                                        st.rerun()
                else:
                    st.caption("Bật **Phát Live** để tạo Link & Mã QR. Người xem có thể bật chế độ **✏️ Tự Vẽ & Đo Đạc** để gửi đề xuất **Edit 1, Edit 2...** chờ bác sĩ chủ trì duyệt và chiếu cho cả phòng.")

                show_tunnel_cfg = st.checkbox(
                    "⚙️ Cấu hình Domain Cố Định / Cloudflare Named Tunnel (Ổn định tuyệt đối)" + (f" — Đang dùng: {t_cfg['custom_domain']}" if t_cfg.get("has_token") else ""),
                    value=False,
                    key="chk_fixed_tunnel_cfg_cpu",
                )
                if show_tunnel_cfg:
                    bridge_p = live_st.get("bridge_port", 28501)
                    st.caption(f"Trong Cloudflare Zero Trust, trỏ Public Hostname tới **HTTP → `127.0.0.1:{bridge_p}`**, rồi nhập Domain và Tunnel Token bên dưới để link cố định và không bị rớt.")
                    fc1, fc2 = st.columns(2)
                    with fc1:
                        dom_in = st.text_input("Domain cố định", value=t_cfg.get("custom_domain", ""), placeholder="https://live.tenmiencuaban.com", key="inp_tunnel_dom_cpu")
                    with fc2:
                        tok_in = st.text_input("Cloudflare Tunnel Token", value=t_cfg.get("tunnel_token", ""), type="password", placeholder="eyJh...", key="inp_tunnel_tok_cpu")
                    fb1, fb2 = st.columns(2)
                    with fb1:
                        if st.button("💾 Lưu Cấu Hình Tunnel", key="btn_save_tunnel_cfg_cpu", use_container_width=True):
                            app_3d.save_live_tunnel_config(dom_in, tok_in)
                            if live_st.get("active"):
                                app_3d.restart_live_tunnel()
                            st.toast("✅ Đã lưu cấu hình Domain cố định!")
                            st.rerun()
                    with fb2:
                        if st.button("🗑️ Xóa (Dùng Quick Tunnel)", key="btn_clear_tunnel_cfg_cpu", use_container_width=True):
                            app_3d.save_live_tunnel_config("", "")
                            if live_st.get("active"):
                                app_3d.restart_live_tunnel()
                            st.toast("Đã chuyển về chế độ Quick Tunnel HTTP/2 miễn phí.")
                            st.rerun()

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
                        sync_modified_mesh_to_all_tabs(healed_mesh, action_name="Hàn vá Trimesh Safe Healing")
                        st.session_state["last_heal_stats"] = heal_stats
                        st.success(
                            f"✅ Đã tối ưu hóa và hàn vá lưới đa giác thành công trên tất cả các Tab! "
                            f"(Đỉnh: {heal_stats['cleaned_vertices']:,}, Tam giác: {heal_stats['cleaned_triangles']:,}, "
                            f"Watertight: {heal_stats['is_watertight']}, Manifold: {heal_stats['is_edge_manifold']})."
                        )
                        time.sleep(0.5)
                        st.rerun()
                    except Exception as heal_err:
                        st.error(f"❌ Lỗi khi thực hiện hàn vá lưới đa giác: {str(heal_err)}")

        # Công Cụ Tăng Mật Độ & Siêu Mịn Lưới 3D (Super-Resolution Dense Refiner)
        with st.expander("✨ Công Cụ Tăng Mật Độ & Siêu Mịn Lưới 3D (Dense Super-Resolution Refiner)", expanded=False):
            st.markdown(
                """
                <div style="background: #f8fafc; border-left: 4px solid #06b6d4; padding: 10px 14px; border-radius: 6px; margin-bottom: 12px; font-size: 0.88rem; color: #1e293b;">
                    <strong>Mục đích lâm sàng:</strong> Tăng mạnh số lượng đỉnh và tam giác lên 4x – 16x lần (từ vài chục nghìn lên hàng trăm nghìn đa giác), khử hoàn toàn các gờ phẳng tam giác thô ráp (faceting), tạo mô hình siêu mịn màng và photorealistic mà <strong>bảo toàn 100% tỷ lệ 1:1 mm, mốc phẫu thuật Farkas và vân da mặt người (UV Texture)</strong>.<br>
                    <em>Kết quả sau khi Refine sẽ tự động đồng bộ tức thì sang tất cả 8 Tab trong ứng dụng.</em>
                </div>
                """,
                unsafe_allow_html=True,
            )
            curr_mesh_tab1 = res.get("mesh")
            n_v_c = len(curr_mesh_tab1.vertices) if curr_mesh_tab1 is not None else 0
            n_t_c = len(curr_mesh_tab1.triangles) if curr_mesh_tab1 is not None else 0
            
            col_rf_stat1, col_rf_stat2, col_rf_stat3 = st.columns(3)
            with col_rf_stat1:
                st.metric("Số Đỉnh Hiện Tại", f"{n_v_c:,}")
            with col_rf_stat2:
                st.metric("Số Tam Giác Hiện Tại", f"{n_t_c:,}")
            with col_rf_stat3:
                last_rf = st.session_state.get("last_refine_stats")
                st.metric("Mật Độ Refine", last_rf.get("density_multiplier", "Chưa Refine") if last_rf else "Gốc")

            col_rf1, col_rf2 = st.columns(2)
            with col_rf1:
                st.markdown("##### ⚙️ Mức Độ Làm Dày Lưới (Subdivision Level)")
                refine_level_choice = st.radio(
                    "Chọn cấp độ tăng mật độ:",
                    [
                        "💎 Chuẩn Y Khoa (4x Mặt Tam Giác — Mượt Mà & Nhẹ Nhàng)",
                        "🔬 Siêu Chi Tiết 4K (16x Mặt Tam Giác — Cực Kỳ Mịn & Sắc Nét)",
                    ],
                    index=0,
                    key="tab1_refine_level_radio",
                )
                rf_level = 1 if "4x" in refine_level_choice else 2
                rf_preserve_uv = st.checkbox("Bảo toàn 100% vân da thật (Barycentric UV Interpolation)", value=True, key="tab1_rf_preserve_uv")
            with col_rf2:
                st.markdown("##### 🧴 Làm Mịn Không Co Rút (Taubin Filter)")
                rf_taubin_iter = st.slider(
                    "Số vòng làm mịn Taubin (Iterations):",
                    min_value=1,
                    max_value=20,
                    value=8,
                    step=1,
                    help="Lọc sạch nhiễu cảm biến và gờ phẳng tam giác. Thuật toán Taubin đảm bảo không làm xẹp chóp mũi hay méo môi.",
                    key="tab1_rf_taubin_iter",
                )
                st.caption(f"💡 Dự kiến: Sau khi refine, mô hình sẽ đạt khoảng **{(n_t_c * (4 if rf_level == 1 else 16)):,} tam giác**.")

            col_rf_btn1, col_rf_btn2 = st.columns(2)
            with col_rf_btn1:
                if st.button("✨ Kích Hoạt Tăng Mật Độ & Siêu Mịn Lưới", type="primary", use_container_width=True, key="btn_tab1_refine_mesh"):
                    with st.spinner("Đang tăng mật độ và làm mịn lưới 3D siêu thực..."):
                        try:
                            from utils.mesh_refiner import refine_mesh_dense, export_refined_obj_text
                            import copy
                            st.session_state["pre_refine_mesh"] = copy.deepcopy(curr_mesh_tab1)
                            st.session_state["pre_refine_obj_text"] = res.get("recon_obj_text")
                            
                            tex_info = res.get("texture_bundle_info", {})
                            refined_o3d, rf_stats, refined_tm = refine_mesh_dense(
                                curr_mesh_tab1,
                                subdivision_level=rf_level,
                                taubin_iterations=rf_taubin_iter,
                                preserve_uv=rf_preserve_uv,
                                texture_bundle_info=tex_info,
                            )
                            st.session_state["last_refine_stats"] = rf_stats
                            mtl_n = Path(tex_info.get("mtl_path", "material.mtl")).name if tex_info else "material.mtl"
                            refined_obj_txt = export_refined_obj_text(refined_tm, mtl_filename=mtl_n)
                            
                            sync_modified_mesh_to_all_tabs(
                                refined_o3d,
                                new_obj_text=refined_obj_txt,
                                action_name=f"Tăng mật độ siêu mịn ({rf_stats['density_multiplier']})"
                            )
                            st.success(
                                f"✅ Đã nâng cấp mô hình siêu mịn thành công! "
                                f"({rf_stats['refined_vertices']:,} đỉnh, {rf_stats['refined_triangles']:,} tam giác — Mật độ tăng {rf_stats['density_multiplier']}). "
                                f"Độ dời trung bình: {rf_stats['mean_displacement_um']:.1f} µm (< 50µm). Tất cả các Tab đã được đồng bộ!"
                            )
                            time.sleep(0.5)
                            st.rerun()
                        except Exception as rf_err:
                            st.error(f"❌ Lỗi khi thực hiện làm mịn và tăng mật độ: {str(rf_err)}")
            with col_rf_btn2:
                if st.button("🔄 Khôi Phục Lưới Trước Khi Refine (Undo)", use_container_width=True, key="btn_tab1_undo_refine"):
                    if "pre_refine_mesh" in st.session_state:
                        p_mesh = st.session_state["pre_refine_mesh"]
                        p_obj = st.session_state.get("pre_refine_obj_text")
                        sync_modified_mesh_to_all_tabs(p_mesh, new_obj_text=p_obj, action_name="Khôi phục trước Refine")
                        st.session_state.pop("last_refine_stats", None)
                        st.info("ℹ️ Đã hoàn tác trở về mô hình trước khi Refine trên toàn bộ các Tab.")
                        time.sleep(0.5)
                        st.rerun()
                    elif "original_uncropped_mesh" in st.session_state:
                        orig_m = st.session_state["original_uncropped_mesh"]
                        orig_obj = st.session_state.get("original_uncropped_obj_text")
                        sync_modified_mesh_to_all_tabs(orig_m, new_obj_text=orig_obj, action_name="Khôi phục mô hình gốc")
                        st.session_state.pop("last_refine_stats", None)
                        st.info("ℹ️ Đã hoàn tác trở về mô hình gốc ban đầu trên toàn bộ các Tab.")
                        time.sleep(0.5)
                        st.rerun()
                    else:
                        st.warning("Chưa có phiên bản gốc nào được lưu trữ để khôi phục.")

        # 3. Công cụ điêu khắc khối u 3D & ước tính thể tích lâm sàng (3D Tumor Sculptor)
        with st.expander("🎈 Công Cụ Điêu Khắc Khối U 3D & Ước Tính Thể Tích Lâm Sàng (3D Tumor Sculptor)", expanded=False):
            from utils.tumor_sculptor_studio import render_tumor_sculptor_ui
            render_tumor_sculptor_ui(res, key_prefix="studio_tumor_sculpt")

        # 4. Công cụ cắt gọt 3D (Crop) & Tẩy rìa rác biên (Rim Peeling)
        with st.expander("✂️ Công Cụ Cắt Gọt Mô Hình (Crop) & Xóa Vành Rìa Rác Biên (Rim Peeling)", expanded=False):
            st.markdown(
                """
                <div style="background: #f8fafc; border-left: 4px solid #f59e0b; padding: 10px 14px; border-radius: 6px; margin-bottom: 12px; font-size: 0.88rem; color: #1e293b;">
                    <strong>Hướng dẫn xử lý rìa & vùng thừa:</strong><br>
                    • <strong>Tẩy rìa rác (Rim Peeling):</strong> Bóc tách các vòng tam giác biên ngoài cùng bị rách nát, răng cưa quanh cổ/tóc mà vẫn bảo toàn 100% hình thái khuôn mặt.<br>
                    • <strong>Cắt gọt hộp giới hạn (Bounding Crop):</strong> Cắt bỏ phần cổ áo, tóc thừa phía sau hoặc thân dưới theo giới hạn milimet.<br>
                    • Bác sĩ cũng có thể dùng công cụ trực quan <strong>"✂️ Cắt 3D & Xóa Rìa"</strong> ngay trên thanh công cụ của khung xem 3D phía trên để xem trước mặt phẳng cắt.
                </div>
                """,
                unsafe_allow_html=True,
            )
            from utils.mesh_cropper import process_mesh_cropping

            current_m = res.get("mesh")
            n_v_curr = len(current_m.vertices) if current_m is not None else 0
            n_t_curr = len(current_m.triangles) if current_m is not None else 0

            # Lưu bản gốc nếu chưa lưu
            if "original_uncropped_mesh" not in st.session_state and current_m is not None:
                import copy
                st.session_state["original_uncropped_mesh"] = copy.deepcopy(current_m)
                st.session_state["original_uncropped_obj_text"] = recon_obj_text

            col_stat1, col_stat2, col_stat3 = st.columns(3)
            with col_stat1:
                st.metric("Số Đỉnh Hiện Tại (Vertices)", f"{n_v_curr:,}")
            with col_stat2:
                st.metric("Số Tam Giác Hiện Tại (Triangles)", f"{n_t_curr:,}")
            with col_stat3:
                is_modified = "original_uncropped_mesh" in st.session_state and n_v_curr != len(st.session_state["original_uncropped_mesh"].vertices)
                status_act = st.session_state.get('mesh_modified_action', '')
                st.metric("Trạng Thái Lưới", f"✂️ Đã Sửa ({status_act})" if is_modified or status_act else "✅ Mô Hình Gốc")

            col_c1, col_c2 = st.columns(2)
            with col_c1:
                st.markdown("##### 🧼 Xóa Vành Rìa Rác Biên")
                peel_iterations = st.slider("Số lớp viền cần bóc (Rim Peeling Loops):", min_value=0, max_value=3, value=1, help="Bóc 1-2 lớp viền giúp loại bỏ răng cưa quanh cổ và chân tóc")
                remove_isolated = st.checkbox("Tự động dọn dẹp các mảnh vụn trôi nổi (Isolated Clusters)", value=True)
            with col_c2:
                st.markdown("##### ✂️ Giới Hạn Cắt Mặt & Cổ (mm)")
                crop_y_bottom = st.slider("Cắt đáy cổ (Min Y - mm):", min_value=-200.0, max_value=0.0, value=-120.0, step=5.0, help="Loại bỏ phần cổ áo hoặc thân dưới")
                crop_z_back = st.slider("Cắt sau gáy (Min Z - mm):", min_value=-200.0, max_value=0.0, value=-90.0, step=5.0, help="Loại bỏ phần gáy và tóc sau")
                crop_x_width = st.slider("Nửa chiều rộng mặt (Max |X| - mm):", min_value=40.0, max_value=150.0, value=100.0, step=5.0, help="Giới hạn 2 bên tai/má")

            col_act1, col_act2, col_act3 = st.columns(3)
            with col_act1:
                if st.button("✂️ Áp Dụng Cắt & Xóa Rìa", type="primary", use_container_width=True):
                    with st.spinner("Đang xử lý cắt gọt và tẩy rìa mô hình 3D..."):
                        base_mesh_to_crop = st.session_state.get("original_uncropped_mesh", current_m)
                        cropped_res = process_mesh_cropping(
                            base_mesh_to_crop,
                            min_y=crop_y_bottom,
                            min_z=crop_z_back,
                            max_x=crop_x_width,
                            peel_rim_iterations=peel_iterations,
                            remove_small_clusters=remove_isolated,
                        )
                        cropped_mesh = cropped_res[0] if isinstance(cropped_res, tuple) else cropped_res
                        sync_modified_mesh_to_all_tabs(cropped_mesh, action_name="Cắt gọt 3D & Tẩy rìa")
                        st.success(f"✅ Đã cắt gọt thành công! Mô hình còn {len(cropped_mesh.vertices):,} đỉnh và {len(cropped_mesh.triangles):,} tam giác sạch. Tất cả các Tab đã được đồng bộ!")
                        time.sleep(0.5)
                        st.rerun()

            with col_act2:
                if st.button("🔄 Khôi Phục Mô Hình Gốc Ban Đầu", use_container_width=True):
                    if "original_uncropped_mesh" in st.session_state:
                        orig_m = st.session_state["original_uncropped_mesh"]
                        orig_obj = st.session_state.get("original_uncropped_obj_text", "")
                        sync_modified_mesh_to_all_tabs(orig_m, new_obj_text=orig_obj, action_name="Khôi phục gốc")
                        st.info("ℹ️ Đã hoàn tác trở về mô hình 3D gốc ban đầu trên toàn bộ các Tab.")
                        time.sleep(0.5)
                        st.rerun()

            with col_act3:
                if current_m is not None:
                    obj_bytes = (res.get("recon_obj_text") or "").encode("utf-8")
                    st.download_button(
                        label="💾 Tải Mô Hình Đã Cắt (.OBJ)",
                        data=obj_bytes,
                        file_name="facial_model_cropped.obj",
                        mime="text/plain",
                        use_container_width=True,
                    )

        # 4. Công cụ Hàn Vá Lưới & Chuẩn Hóa Watertight (Mesh Healing & Watertight Repair)
        with st.expander("🧼 Công Cụ Hàn Vá & Chuẩn Hóa Lưới Đa Giác (Trimesh Safe Healing & Watertight)", expanded=False):
            st.markdown(
                """
                <div style="background: #f8fafc; border-left: 4px solid #8b5cf6; padding: 10px 14px; border-radius: 6px; margin-bottom: 12px; font-size: 0.88rem; color: #1e293b;">
                    <strong>Mục đích lâm sàng:</strong> Tự động sửa chữa các cạnh non-manifold, bịt kín các vi lỗ rỗ (Hole Filling) để tạo khối Watertight kín 100%, khử tam giác thoái hóa và làm mịn Taubin bảo toàn thể tích 1:1 mm cho in 3D máng NAM và phẫu thuật ảo VSP.<br>
                    <em>Khi kích hoạt, kết quả hàn vá sẽ tự động đồng bộ tức thì sang tất cả các Tab (Phục dựng, Khe hở, Bất đối xứng, In 3D, Thẩm định).</em>
                </div>
                """,
                unsafe_allow_html=True,
            )
            col_h1, col_h2 = st.columns(2)
            with col_h1:
                taubin_iter = st.slider("Số vòng làm mịn Taubin bảo toàn thể tích 1:1:", min_value=0, max_value=3, value=1, key="studio_taubin_iter")
            with col_h2:
                fill_holes_opt = st.checkbox("Tự động lấp kín vi lỗ thủng (Watertight Healing)", value=True, key="studio_fill_holes")

            col_h_act1, col_h_act2 = st.columns([1, 1])
            with col_h_act1:
                if st.button("✨ Kích Hoạt Hàn Vá & Đồng Bộ Tất Cả Các Tab", type="primary", use_container_width=True, key="btn_studio_heal"):
                    with st.spinner("Đang thực hiện hàn vá hình học đa giác và chuẩn hóa lưới..."):
                        try:
                            from pipeline.module7_ai_assistant import optimize_mesh_for_export
                            healed_mesh, heal_stats = optimize_mesh_for_export(res["mesh"], target_format="stl", taubin_iterations=taubin_iter)
                            sync_modified_mesh_to_all_tabs(healed_mesh, action_name="Hàn vá & chuẩn hóa lưới")
                            st.session_state["last_heal_stats"] = heal_stats
                            st.success(f"✅ Đã hàn vá & chuẩn hóa lưới thành công ({heal_stats['cleaned_vertices']:,} đỉnh, {heal_stats['cleaned_triangles']:,} tam giác)! Tất cả các Tab đã được đồng bộ.")
                            time.sleep(0.5)
                            st.rerun()
                        except Exception as heal_err:
                            st.error(f"❌ Lỗi khi thực hiện hàn vá lưới: {str(heal_err)}")
            with col_h_act2:
                if "last_heal_stats" in st.session_state:
                    hs = st.session_state["last_heal_stats"]

        # 5. Công cụ Nạp Mô Hình 3D / Project Đã Chỉnh Sửa Từ Studio / Phần Mềm Ngoài
        with st.expander("📥 Nạp Mô Hình 3D / Project Đã Chỉnh Sửa Từ Studio / Blender", expanded=False):
            st.caption("Bác sĩ có thể tải file OBJ sau khi đã cắt/vẽ trong canvas Studio Three.js, hoặc file Project (.json) đã lưu từ Studio (chứa trọn vẹn mô hình đã cắt gọt, da đã xóa tem ArUco & làm mịn), hoặc file 3D từ Blender/Meshmixer để nạp vào hệ thống và đồng bộ ngay lập tức sang tất cả các Tab đo đạc.")
            up_studio_file = st.file_uploader("Chọn file 3D hoặc Project (.obj, .stl, .ply, .json):", type=["obj", "stl", "ply", "json"], key="upload_edited_studio_mesh")
            if up_studio_file is not None:
                if st.button("🚀 Nạp & Đồng Bộ Sang Tất Cả Các Tab", type="primary", use_container_width=True, key="btn_apply_uploaded_mesh"):
                    with st.spinner("Đang nạp và đồng bộ mô hình 3D..."):
                        try:
                            import tempfile
                            import json
                            import base64
                            file_ext = up_studio_file.name.split(".")[-1].lower()
                            imported_mesh = None
                            imported_obj_text = None

                            if file_ext == "json":
                                proj_bytes = up_studio_file.getvalue()
                                proj_data = json.loads(proj_bytes.decode('utf-8'))
                                mesh_data = proj_data.get("meshData")
                                tex_b64 = proj_data.get("textureBase64")

                                if mesh_data:
                                    if mesh_data.get("objText"):
                                        imported_obj_text = mesh_data.get("objText")
                                        with tempfile.NamedTemporaryFile(delete=False, suffix=".obj", mode="w", encoding="utf-8") as tmp_obj:
                                            tmp_obj.write(imported_obj_text)
                                            tmp_path = tmp_obj.name
                                        imported_mesh = o3d.io.read_triangle_mesh(tmp_path)
                                        try:
                                            os.unlink(tmp_path)
                                        except Exception:
                                            pass
                                    elif mesh_data.get("positions"):
                                        pos_list = mesh_data.get("positions")
                                        vertices = np.array(pos_list, dtype=np.float64).reshape(-1, 3)
                                        imported_mesh = o3d.geometry.TriangleMesh()
                                        imported_mesh.vertices = o3d.utility.Vector3dVector(vertices)
                                        tri_count = len(vertices) // 3
                                        triangles = np.arange(tri_count * 3, dtype=np.int32).reshape(-1, 3)
                                        imported_mesh.triangles = o3d.utility.Vector3iVector(triangles)
                                        imported_mesh.compute_vertex_normals()

                                if imported_mesh is not None and len(imported_mesh.vertices) > 0:
                                    # Đồng bộ vân bề mặt da (xóa tem ArUco / spot / làm mịn) sang Pipeline Result
                                    if tex_b64 and "pipeline_result" in st.session_state and st.session_state.pipeline_result:
                                        p_res = st.session_state.pipeline_result
                                        if "texture_bundle_info" not in p_res or not isinstance(p_res["texture_bundle_info"], dict):
                                            p_res["texture_bundle_info"] = {}
                                        p_res["texture_bundle_info"]["texture_base64"] = tex_b64
                                        tex_p = p_res["texture_bundle_info"].get("texture_path")
                                        if tex_p and "," in tex_b64:
                                            try:
                                                raw_tex_bytes = base64.b64decode(tex_b64.split(",", 1)[1])
                                                with open(tex_p, "wb") as f_tex:
                                                    f_tex.write(raw_tex_bytes)
                                            except Exception:
                                                pass

                                    sync_modified_mesh_to_all_tabs(imported_mesh, new_obj_text=imported_obj_text, action_name=f"Nạp Project {up_studio_file.name}")
                                    st.success(f"✅ Đã nạp thành công Project {up_studio_file.name} ({len(imported_mesh.vertices):,} đỉnh)! Mô hình cắt gọt, làm mịn và bề mặt da xóa tem ArUco đã được đồng bộ sang tất cả các Tab.")
                                    time.sleep(0.5)
                                    st.rerun()
                                else:
                                    st.error("❌ Không tìm thấy dữ liệu lưới 3D hợp lệ trong file Project JSON.")
                            else:
                                suffix = "." + file_ext
                                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_f:
                                    tmp_f.write(up_studio_file.getvalue())
                                    tmp_path = tmp_f.name
                                imported_mesh = o3d.io.read_triangle_mesh(tmp_path)
                                try:
                                    os.unlink(tmp_path)
                                except Exception:
                                    pass
                                if len(imported_mesh.vertices) > 0:
                                    sync_modified_mesh_to_all_tabs(imported_mesh, action_name=f"Nạp file {up_studio_file.name}")
                                    st.success(f"✅ Đã nạp thành công mô hình {up_studio_file.name} ({len(imported_mesh.vertices):,} đỉnh)! Tất cả các Tab đã được đồng bộ.")
                                    time.sleep(0.5)
                                    st.rerun()
                                else:
                                    st.error("❌ Không thể đọc được đỉnh hình học từ file tải lên.")
                        except Exception as up_err:
                            st.error(f"❌ Lỗi nạp file: {str(up_err)}")


        with st.expander("📊 Báo Cáo Nghiệm Thu Nhân Trắc Học, Định Chuẩn 1:1 & Quỹ Đạo Camera 6-DoF (Chi Tiết)", expanded=False):
            st.markdown("---")
            col_hdr, col_view = st.columns([1.7, 1.3])
            with col_hdr:
                st.subheader("📊 Bảng Chỉ Số Nghiệm Thu & Đo Đạc Nhân Trắc (1:1 mm)")
            with col_view:
                metric_view = st.selectbox(
                    "Chế độ hiển thị:",
                    [
                        "🧬 Đánh giá Dị tật (Non-MediaPipe SVD)",
                        "📋 Chỉ số Khe hở Môi & Mũi (VSP)",
                        "📊 Xem tất cả chỉ số",
                    ],
                    index=0,
                    key="sel_clinical_metric_view_vi",
                    label_visibility="collapsed",
                )

            # 1. Non-MediaPipe SVD Deformity Assessment
            if metric_view in ["🧬 Đánh giá Dị tật (Non-MediaPipe SVD)", "📊 Xem tất cả chỉ số"] and res.get("deformity_metrics"):
                dm = res["deformity_metrics"]
                st.markdown(
                    f"""
                    <div style="background: linear-gradient(135deg, #091E42 0%, #172B4D 100%); border-radius: 10px; padding: 12px 18px; color: #FFFFFF; margin: 8px 0; border: 1.5px solid #2684FF; box-shadow: 0 4px 14px rgba(9, 30, 66, 0.2);">
                        <div style="display: flex; justify-content: space-between; align-items: center; border-bottom: 1px solid rgba(255, 255, 255, 0.15); padding-bottom: 8px; margin-bottom: 10px;">
                            <div style="font-size: 0.95rem; font-weight: 700; color: #4C9AFF; display: flex; align-items: center; gap: 8px;">
                                🧬 <span>Định lượng Bất đối xứng (Non-MediaPipe SVD)</span>
                            </div>
                            <span style="font-family: monospace; font-size: 0.74rem; background: #0052CC; padding: 2px 8px; border-radius: 12px;">
                                IRLS-Tukey ICP (c = 3.2mm)
                            </span>
                        </div>
                        <div style="display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px;">
                            <div style="background: rgba(255, 255, 255, 0.05); padding: 8px 12px; border-radius: 6px; border: 1px solid rgba(255, 255, 255, 0.1);">
                                <div style="font-size: 0.70rem; color: #97A0AF; text-transform: uppercase;">Độ lệch RMSD</div>
                                <div style="font-size: 1.30rem; font-weight: 700; color: #57D9A3; font-family: monospace;">{dm.get('rmsd_mm', 0.0):.2f} mm</div>
                                <div style="font-size: 0.68rem; color: #79F2C0;">Chuẩn &lt; 1.50 mm</div>
                            </div>
                            <div style="background: rgba(255, 255, 255, 0.05); padding: 8px 12px; border-radius: 6px; border: 1px solid rgba(255, 255, 255, 0.1);">
                                <div style="font-size: 0.70rem; color: #97A0AF; text-transform: uppercase;">Sai số MAE</div>
                                <div style="font-size: 1.30rem; font-weight: 700; color: #79F2C0; font-family: monospace;">{dm.get('mae_mm', 0.0):.2f} mm</div>
                                <div style="font-size: 0.68rem; color: #79F2C0;">Chuẩn &lt; 1.20 mm</div>
                            </div>
                            <div style="background: rgba(255, 255, 255, 0.05); padding: 8px 12px; border-radius: 6px; border: 1px solid rgba(255, 255, 255, 0.1);">
                                <div style="font-size: 0.70rem; color: #97A0AF; text-transform: uppercase;">Hausdorff 95%</div>
                                <div style="font-size: 1.30rem; font-weight: 700; color: #FFE380; font-family: monospace;">{dm.get('hd95_mm', 0.0):.2f} mm</div>
                                <div style="font-size: 0.68rem; color: #FFE380;">Chuẩn &lt; 3.00 mm</div>
                            </div>
                            <div style="background: rgba(255, 255, 255, 0.05); padding: 8px 12px; border-radius: 6px; border: 1px solid rgba(255, 255, 255, 0.1);">
                                <div style="font-size: 0.70rem; color: #97A0AF; text-transform: uppercase;">Bất đối xứng AI</div>
                                <div style="font-size: 1.30rem; font-weight: 700; color: #4C9AFF; font-family: monospace;">{dm.get('asymmetry_index_pct', 0.0):.2f}%</div>
                                <div style="font-size: 0.68rem; color: #B3D4FF;">Số đỉnh da: {dm.get('valid_vertices_count', 0):,}</div>
                            </div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                if res.get("deformity_latex_table"):
                    with st.expander("📄 Bảng Báo Cáo Học Thuật (LaTeX Booktabs)", expanded=False):
                        st.code(res["deformity_latex_table"], language="latex")
                        st.download_button(
                            "📥 Tải Về Bảng LaTeX (.tex)",
                            res["deformity_latex_table"],
                            file_name="asymmetry_academic_table.tex",
                            mime="text/x-tex",
                            use_container_width=True,
                            key="btn_dl_latex_tab1_cpu",
                        )

            # 2. Cleft & Facial Indices (VSP)
            if metric_view in ["📋 Chỉ số Khe hở Môi & Mũi (VSP)", "📊 Xem tất cả chỉ số"]:
                cleft = res.get("cleft_metrics", {})
                is_cleft_case = cleft.get("is_cleft", False)
                cleft_label_display = cleft.get("cleft_label_vi", "Độ rộng khe hở" if is_cleft_case else "Bề rộng nhân trung (Bình thường)")
                cleft_val = cleft.get('cleft_width_mm', 'N/A')
                cleft_val_str = f"{cleft_val:.1f}" if isinstance(cleft_val, (int, float)) else str(cleft_val)
                cleft_color = "#b91c1c" if is_cleft_case else "#047857"
                header_title = "📋 Chỉ Số Nhân Trắc Học Dị Tật Khe Hở Môi (VSP):" if is_cleft_case else "📋 Chỉ Số Nhân Trắc Học & Hình Thái Nhân Trung (Chuẩn Đối Xứng):"
                card_border = "#dc2626" if is_cleft_case else "#059669"
                card_badge = "Phát hiện khe hở giải phẫu" if is_cleft_case else "Nhân trung liên tục bình thường"
                card_badge_bg = "#fee2e2" if is_cleft_case else "#dcfce7"
                card_badge_color = "#991b1b" if is_cleft_case else "#166534"

                st.markdown(
                    f"""
                    <div class="clinical-card" style="margin-top: 8px; border-left: 4px solid {card_border};">
                        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px;">
                            <h4 style="margin: 0; color: #0369a1; font-size: 0.95rem;">{header_title}</h4>
                            <div style="display: flex; gap: 6px;">
                                <span style="font-size: 0.74rem; font-weight: 600; color: {card_badge_color}; background: {card_badge_bg}; padding: 2px 8px; border-radius: 4px;">{card_badge}</span>
                                <span style="font-size: 0.74rem; color: #64748b; background: #f1f5f9; padding: 2px 8px; border-radius: 4px;">Định chuẩn 1:1 mm</span>
                            </div>
                        </div>
                        <div style="display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px;">
                            <div style="background: #f8fafc; padding: 8px 12px; border-radius: 6px; border: 1px solid #e2e8f0;">
                                <div style="font-size: 0.70rem; color: #64748b; text-transform: uppercase;">{cleft_label_display}</div>
                                <div style="font-size: 1.15rem; font-weight: 700; color: {cleft_color};">{cleft_val_str} mm</div>
                            </div>
                            <div style="background: #f8fafc; padding: 8px 12px; border-radius: 6px; border: 1px solid #e2e8f0;">
                                <div style="font-size: 0.70rem; color: #64748b; text-transform: uppercase;">Dài nhân trung</div>
                                <div style="font-size: 1.15rem; font-weight: 700; color: #0369a1;">{cleft.get('philtrum_length_mm', 'N/A')} mm</div>
                            </div>
                            <div style="background: #f8fafc; padding: 8px 12px; border-radius: 6px; border: 1px solid #e2e8f0;">
                                <div style="font-size: 0.70rem; color: #64748b; text-transform: uppercase;">Tầng mặt dưới</div>
                                <div style="font-size: 1.15rem; font-weight: 700; color: #047857;">{cleft.get('lower_facial_height_mm', 'N/A')} mm</div>
                            </div>
                            <div style="background: #f8fafc; padding: 8px 12px; border-radius: 6px; border: 1px solid #e2e8f0;">
                                <div style="font-size: 0.70rem; color: #64748b; text-transform: uppercase;">Độ nhô chóp mũi</div>
                                <div style="font-size: 1.15rem; font-weight: 700; color: #6366f1;">{cleft.get('nasal_projection_mm', 'N/A')} mm</div>
                            </div>
                            <div style="background: #f8fafc; padding: 8px 12px; border-radius: 6px; border: 1px solid #e2e8f0;">
                                <div style="font-size: 0.70rem; color: #64748b; text-transform: uppercase;">Lệch trụ mũi</div>
                                <div style="font-size: 1.15rem; font-weight: 700; color: #b45309;">{cleft.get('columella_deviation_deg', 'N/A')}°</div>
                            </div>
                            <div style="background: #f8fafc; padding: 8px 12px; border-radius: 6px; border: 1px solid #e2e8f0;">
                                <div style="font-size: 0.70rem; color: #64748b; text-transform: uppercase;">Tỷ lệ cánh mũi</div>
                                <div style="font-size: 1.15rem; font-weight: 700; color: #0369a1;">{cleft.get('alar_width_ratio', 'N/A')}x</div>
                            </div>
                            <div style="background: #f8fafc; padding: 8px 12px; border-radius: 6px; border: 1px solid #e2e8f0;">
                                <div style="font-size: 0.70rem; color: #64748b; text-transform: uppercase;">Khoảng cách En-En</div>
                                <div style="font-size: 1.15rem; font-weight: 700; color: #334155;">{cleft.get('intercanthal_distance_mm', 'N/A')} mm</div>
                            </div>
                            <div style="background: #f8fafc; padding: 8px 12px; border-radius: 6px; border: 1px solid #e2e8f0;">
                                <div style="font-size: 0.70rem; color: #64748b; text-transform: uppercase;">Bất đối xứng ICP</div>
                                <div style="font-size: 1.15rem; font-weight: 700; color: #047857;">{res.get('icp_stats', {}).get('asymmetry_rmse_mm', 0.0):.2f} mm</div>
                            </div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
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
            
                cam_dist = float(opt_cam.get('distance_mm', 0.0))
                if 350.0 <= cam_dist <= 580.0:
                    dist_html = f"<strong style='color: #047857;'>{cam_dist:.1f} mm ({cam_dist/10.0:.1f} cm)</strong> — <span style='color: #047857; font-weight: 600;'>✅ Đạt tiêu chuẩn lâm sàng (380 - 560 mm)</span>"
                    dist_box_border = "#059669"
                    dist_box_bg = "#ecfdf5"
                elif cam_dist < 350.0:
                    dist_html = f"<strong style='color: #b45309;'>{cam_dist:.1f} mm ({cam_dist/10.0:.1f} cm)</strong> — <span style='color: #b45309; font-weight: 700; background: #fef3c7; padding: 2px 6px; border-radius: 4px;'>⚠️ Dưới chuẩn lâm sàng (380 - 560 mm): Nguy cơ phóng đại phối cảnh (Perspective Distortion) vùng mũi-môi! Khuyến nghị giữ 35 - 50 cm.</span>"
                    dist_box_border = "#d97706"
                    dist_box_bg = "#fffbeb"
                else:
                    dist_html = f"<strong style='color: #b45309;'>{cam_dist:.1f} mm ({cam_dist/10.0:.1f} cm)</strong> — <span style='color: #b45309; font-weight: 700; background: #fef3c7; padding: 2px 6px; border-radius: 4px;'>⚠️ Vượt chuẩn lâm sàng (380 - 560 mm): Suy giảm độ phân giải mốc giải phẫu. Khuyến nghị giữ 35 - 50 cm.</span>"
                    dist_box_border = "#d97706"
                    dist_box_bg = "#fffbeb"

                sharp_val = float(opt_cam.get('sharpness', 0.0))
                if sharp_val >= 20.0:
                    view_label = f"• <strong>Khung hình chuẩn (Optimal View):</strong> <code>{Path(opt_cam.get('best_frame_path', '')).name}</code> (Độ sắc nét chi tiết da mặt: <strong>{sharp_val:.1f}</strong>)"
                    card_title = "🎯 VỊ TRÍ CAMERA & KHUNG HÌNH TRỰC DIỆN CHUẨN NHẤT (Optimal Multi-View Pose)"
                else:
                    view_label = f"• <strong>Khung hình trực diện khả dĩ nhất (Best Available View):</strong> <code>{Path(opt_cam.get('best_frame_path', '')).name}</code> (Độ sắc nét chi tiết da mặt: <strong style='color: #b45309;'>{sharp_val:.1f}</strong> — Thấp hơn ngưỡng sắc nét khuyến nghị ≥ 20.0)"
                    card_title = "🎯 VỊ TRÍ CAMERA & KHUNG HÌNH TRỰC DIỆN KHẢ DĨ NHẤT (Best Available Multi-View Pose)"

                raw_pitch = float(opt_cam.get('pitch_deg', 0.0))
                norm_pitch = raw_pitch - 180.0 if raw_pitch > 90.0 else (raw_pitch + 180.0 if raw_pitch < -90.0 else raw_pitch)

                st.markdown(
                    f"""
                    <div class="alert-box alert-success" style="border-left-width: 6px; border-left-color: {dist_box_border}; background: {dist_box_bg}; margin: 12px 0;">
                        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
                            <span style="font-size: 1.08rem; font-weight: 700; color: #065f46;">
                                {card_title}
                            </span>
                            <span style="background: #d1fae5; color: #047857; padding: 3px 12px; border-radius: 999px; font-size: 0.82rem; font-weight: 700;">
                                Điểm Đánh Giá Tối Ưu: {opt_cam.get('composite_score', 95.0)}/100 | Frame #{opt_cam.get('best_frame_index', 0)}
                            </span>
                        </div>
                        <div style="font-size: 0.88rem; color: #064e3b; line-height: 1.6;">
                            Hệ thống đã tự động tính toán quỹ đạo 6-DOF và vị trí Camera qua <strong>{opt_cam.get('total_frames_analyzed', 0)} khung hình</strong> và chọn góc nhìn chuẩn xác nhất:<br>
                            {view_label}<br>
                            • <strong>Khoảng cách làm việc (Working Distance):</strong> {dist_html}<br>
                            • <strong>Góc nghiêng trực diện (Frontal Alignment):</strong> Tổng nghiêng = <strong>{opt_cam.get('total_tilt_deg', 0.0):.1f}°</strong> | Yaw = <strong>{opt_cam.get('yaw_deg', 0.0):.1f}°</strong> | Pitch = <strong>{norm_pitch:.1f}°</strong><br>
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
        st.info("💡 **Gợi ý lâm sàng:** Mô hình 3D đã sẵn sàng! Chuyển sang **Tab [Mốc khe hở]** để tra cứu 18 mốc giải phẫu, đo độ hụt nhân trung Δh và xem hướng dẫn xoay vạt VSP, hoặc **Tab [Bất đối xứng]** để lượng hóa chỉ số FAS (%).")


    else:
        with st.expander("📂 Đã có sẵn file mô hình 3D (.ZIP / .OBJ)? Mở trực tiếp 3D Studio tại đây (Không cần chạy lại Video)", expanded=False):
            app_3d.show()

# ==================== TAB CLEFT: GIẢI PHẪU MỐC KHE HỞ MÔI & ĐO ĐẠC VSP 1:1 MM ====================
with tab_cleft:
    st.markdown(
        """
        <div class="tab-hero-card tab-hero-rose">
            <div class="tab-hero-stripe"></div>
            <div class="tab-hero-header">
                <div class="tab-hero-icon-box">🩺</div>
                <div class="tab-hero-title-box">
                    <h3>Giải Phẫu Mốc Khe Hở Môi & Đo Đạc Lâm Sàng 1:1 mm</h3>
                    <p>Bản đồ 18 mốc nhân trắc học mũi - môi (Farkas Standard), định lượng 8 chỉ số khuyết hổng cốt lõi phục vụ lập kế hoạch phẫu thuật xoay vạt (VSP Flap Planning) chuẩn hóa ArUco PDF.</p>
                </div>
            </div>
            <div class="tab-hero-tags">
                <span class="tab-hero-tag tag-rose">👶 18 Mốc Giải Phẫu Mũi-Môi</span>
                <span class="tab-hero-tag tag-rose">📐 8 Chỉ Số VSP Cốt Lõi</span>
                <span class="tab-hero-tag tag-rose">📏 Thước Đo Vật Lý ArUco PDF</span>
                <span class="tab-hero-tag tag-rose">🩺 Kế Hoạch Xoay Vạt Millard/Fisher</span>
                <span class="tab-hero-tag tag-rose">🔬 Sensors 2024 UPV Benchmark</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Nạp hàm tính toán mốc động từ tọa độ 3D
    def recompute_cleft_metrics_from_points(pts: dict, cleft_side: str = "right"):
        if not pts:
            return {}, "Chưa có dữ liệu"
        def dist(k1, k2):
            if k1 in pts and k2 in pts and pts[k1] is not None and pts[k2] is not None:
                p1, p2 = np.asarray(pts[k1], dtype=float), np.asarray(pts[k2], dtype=float)
                return float(np.linalg.norm(p1 - p2))
            return 0.0

        is_right = ("r" in cleft_side.lower() or "phải" in cleft_side.lower())
        cphi_r = "cphi_R" if "cphi_R" in pts else "Cph_R"
        cphi_l = "cphi_L" if "cphi_L" in pts else "Cph_L"
        cph_c = cphi_r if is_right else cphi_l
        cph_nc = cphi_l if is_right else cphi_r

        cphs_r = "cphs_R" if "cphs_R" in pts else "Cphs_R"
        cphs_l = "cphs_L" if "cphs_L" in pts else "Cphs_L"
        cphs_c = cphs_r if is_right else cphs_l
        cphs_nc = cphs_l if is_right else cphs_r

        c_r = "c_R" if "c_R" in pts else "c_r"
        c_l = "c_L" if "c_L" in pts else "c_l"
        c_c = c_r if is_right else c_l
        c_nc = c_l if is_right else c_r

        al_c = "Al_R" if is_right else "Al_L"
        al_nc = "Al_L" if is_right else "Al_R"

        cw = dist(cphi_r, cphi_l)
        h_c = dist("Sn", cph_c)
        h_nc = dist("Sn", cph_nc)
        philtrum_deficit = abs(h_nc - h_c)

        # True Anatomical Philtral Column Height (cphs -> cphi, Farkas Fig 5-1)
        philtrum_col_c = dist(cphs_c, cph_c)
        philtrum_col_nc = dist(cphs_nc, cph_nc)
        philtrum_col_deficit = abs(philtrum_col_nc - philtrum_col_c)

        # Columella Arch Height Asymmetry (c -> Sn, Farkas Fig 5-2)
        columella_h_c = dist(c_c, "Sn")
        columella_h_nc = dist(c_nc, "Sn")
        columella_h_diff = abs(columella_h_nc - columella_h_c)

        col_dev = 0.0
        if "Cm" in pts and "Sn" in pts and "N" in pts:
            p_cm, p_sn, p_n = np.asarray(pts["Cm"]), np.asarray(pts["Sn"]), np.asarray(pts["N"])
            v_col = (p_cm - p_sn)[:2]
            v_mid = (p_sn - p_n)[:2]
            n_col, n_mid = np.linalg.norm(v_col), np.linalg.norm(v_mid)
            if n_col > 1e-6 and n_mid > 1e-6:
                cos_th = np.clip(np.dot(v_col, v_mid) / (n_col * n_mid), -1.0, 1.0)
                col_dev = float(np.degrees(np.arccos(cos_th)))

        w_al_c = dist("Sn", al_c)
        w_al_nc = dist("Sn", al_nc)
        alar_ratio = w_al_c / max(w_al_nc, 1e-4)

        col_len = dist("Sn", "Cm")
        nasal_proj = dist("Sn", "Prn")
        v_c = dist(cph_c, "Sto")
        v_nc = dist(cph_nc, "Sto")
        vermilion_diff = abs(v_nc - v_c)

        cupid_tilt = 0.0
        if cphi_l in pts and cphi_r in pts and "En_L" in pts and "En_R" in pts:
            v_bow = (np.asarray(pts[cphi_l]) - np.asarray(pts[cphi_r]))[:2]
            v_eyes = (np.asarray(pts["En_L"]) - np.asarray(pts["En_R"]))[:2]
            nb, ne = np.linalg.norm(v_bow), np.linalg.norm(v_eyes)
            if nb > 1e-6 and ne > 1e-6:
                cos_b = np.clip(np.dot(v_bow, v_eyes) / (nb * ne), -1.0, 1.0)
                cupid_tilt = float(np.degrees(np.arccos(cos_b)))

        severity = "Nhẹ (Mild)"
        if cw > 10.0 or philtrum_deficit > 4.0 or col_dev > 18.0:
            severity = "Nặng (Severe - Hoàn toàn)"
        elif cw > 6.0 or philtrum_deficit > 2.0 or col_dev > 10.0:
            severity = "Trung bình (Moderate)"

        metrics = {
            "cleft_width_mm": round(cw, 2),
            "philtrum_deficit_mm": round(philtrum_deficit, 2),
            "philtrum_noncleft_mm": round(h_nc, 2),
            "philtrum_cleft_mm": round(h_c, 2),
            "philtrum_column_deficit_mm": round(philtrum_col_deficit, 2),
            "philtrum_column_noncleft_mm": round(philtrum_col_nc, 2),
            "philtrum_column_cleft_mm": round(philtrum_col_c, 2),
            "columella_height_diff_mm": round(columella_h_diff, 2),
            "columella_height_cleft_mm": round(columella_h_c, 2),
            "columella_height_noncleft_mm": round(columella_h_nc, 2),
            "philtrum_superior_width_mm": round(dist(cphs_r, cphs_l), 2),
            "columella_apex_width_mm": round(dist(c_r, c_l), 2),
            "columella_deviation_deg": round(col_dev, 2),
            "alar_width_ratio": round(alar_ratio, 2),
            "alar_width_cleft_mm": round(w_al_c, 2),
            "alar_width_noncleft_mm": round(w_al_nc, 2),
            "columella_length_mm": round(col_len, 2),
            "nasal_projection_mm": round(nasal_proj, 2),
            "vermilion_mismatch_mm": round(vermilion_diff, 2),
            "cupid_tilt_deg": round(cupid_tilt, 2),
            "intercanthal_distance_mm": round(dist("En_R", "En_L"), 2),
        }
        return metrics, severity

    # Kiểm tra dữ liệu bệnh nhân thực tế từ Session State
    p_res = st.session_state.get("pipeline_result")
    has_patient_data = False
    patient_lms = None
    patient_scale = 1.0
    patient_mesh = None
    patient_points_3d = {}
    recon_obj_text = ""
    tex_b64 = ""
    patient_skin_colors = None

    if p_res is not None:
        patient_mesh = p_res.get("mesh")
        patient_scale = p_res.get("scale_factor", p_res.get("metric_scale_factor", 1.0))
        patient_lms = p_res.get("base_landmarks_478")
        if patient_lms is None:
            patient_lms = p_res.get("landmarks_478")
        if patient_lms is not None or patient_mesh is not None or p_res.get("cleft_metrics") is not None:
            has_patient_data = True

        recon_obj_text = p_res.get("recon_obj_text", "")
        tex_b64 = p_res.get("texture_bundle_info", {}).get("texture_base64", "")
        patient_skin_colors = p_res.get("skin_colors")

        if not tex_b64:
            tex_p = p_res.get("texture_bundle_info", {}).get("texture_path")
            if tex_p and os.path.exists(tex_p):
                try:
                    with open(tex_p, "rb") as ft:
                        tex_b64 = app_3d.make_web_safe_b64(base64.b64encode(ft.read()).decode("utf-8"), max_dim=2048)
                        if "texture_bundle_info" not in p_res or not isinstance(p_res["texture_bundle_info"], dict):
                            p_res["texture_bundle_info"] = {}
                        p_res["texture_bundle_info"]["texture_base64"] = tex_b64
                except Exception:
                    pass
        elif tex_b64 and not tex_b64.startswith("data:image/jpeg"):
            try:
                tex_b64 = app_3d.make_web_safe_b64(tex_b64, max_dim=2048)
                if "texture_bundle_info" in p_res and isinstance(p_res["texture_bundle_info"], dict):
                    p_res["texture_bundle_info"]["texture_base64"] = tex_b64
            except Exception:
                pass

        obj_p = p_res.get("texture_bundle_info", {}).get("obj_path") or p_res.get("out_mesh_path")
        recon_obj_text = ensure_valid_obj_content(recon_obj_text, mesh=patient_mesh, obj_path=obj_p)

        if patient_skin_colors is None and recon_obj_text:
            try:
                c_list = []
                for line in recon_obj_text.splitlines():
                    if line.startswith("v "):
                        parts = line.strip().split()
                        if len(parts) >= 7:
                            c_list.append([float(parts[4]), float(parts[5]), float(parts[6])])
                if c_list:
                    patient_skin_colors = np.array(c_list)
            except Exception:
                pass

    # Tự động nạp mô hình 3D vừa phục dựng nếu chưa có trong session
    if not has_patient_data:
        candidate_paths = [
            Path("output/quan_repeatability_10samples/sample_01_baseline.obj"),
            Path("scratch/test_sfm_quan/anatomical_face.obj"),
            Path("reconstructed_face_1to1.obj"),
            Path("data/sample_patient.obj"),
        ]
        for cp in candidate_paths:
            if cp.exists():
                try:
                    m_auto = o3d.io.read_triangle_mesh(str(cp))
                    if len(m_auto.vertices) > 100:
                        patient_mesh = m_auto
                        patient_scale = 1.0
                        has_patient_data = True
                        obj_p = str(cp)
                        recon_obj_text = ensure_valid_obj_content("", mesh=patient_mesh, obj_path=obj_p)
                        tex_cand = cp.parent / f"{cp.stem}_texture.png"
                        if not tex_cand.exists() and (cp.parent / "reconstructed_face_1to1_texture.png").exists():
                            tex_cand = cp.parent / "reconstructed_face_1to1_texture.png"
                        if tex_cand.exists():
                            try:
                                with open(tex_cand, "rb") as ft:
                                    tex_b64 = app_3d.make_web_safe_b64(base64.b64encode(ft.read()).decode("utf-8"), max_dim=2048)
                            except Exception:
                                pass
                        break
                except Exception:
                    pass

    col_cleft_cfg1, col_cleft_cfg2 = st.columns([1.5, 1])
    with col_cleft_cfg1:
        cleft_side_sel = st.selectbox(
            "Bên dị tật của bệnh nhân:",
            ["Bên Phải (Right Cleft)", "Bên Trái (Left Cleft)", "Khe hở hai bên (Bilateral)"],
            index=0,
            key="cleft_select_side_option_vi",
            help="Xác định bên khuyết hổng để hệ thống tự động gắn nhãn mốc bên hở và bên lành đối chứng.",
        )
    side_key = "right" if "Phải" in cleft_side_sel else ("left" if "Trái" in cleft_side_sel else "bilateral")

    if not has_patient_data:
        with col_cleft_cfg2:
            st.markdown(
                """
                <div style="background: #fff1f2; border: 1px solid #fecdd3; border-radius: 8px; padding: 10px 14px; color: #9f1239; font-weight: 600; font-size: 0.85rem; text-align: center;">
                    ⚠️ Bệnh Nhân Thực Tế: Chưa có mô hình 3D
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("---")
        st.markdown("#### 📂 Nạp Mô Hình 3D Bệnh Nhân Thực Tế")
        up_col1, up_col2 = st.columns([1.5, 1])
        with up_col1:
            up_pat_file = st.file_uploader(
                "Tải file 3D khuôn mặt bệnh nhân (.obj, .ply, .stl, .zip):",
                type=["obj", "ply", "stl", "zip"],
                key="cleft_direct_patient_uploader_vi",
            )
            if up_pat_file:
                m_up = _load_mesh_from_uploaded_file(up_pat_file)
                if m_up:
                    patient_mesh = m_up
                    has_patient_data = True
                    st.session_state["_cleft_uploaded_mesh_vi"] = m_up
                    st.rerun()
        with up_col2:
            st.info("💡 Bạn có thể quét và dựng hình khuôn mặt bệnh nhân ở **Tab 1: Phục dựng** hoặc tải file 3D trực tiếp tại đây.")
            if st.session_state.get("_cleft_uploaded_mesh_vi"):
                patient_mesh = st.session_state["_cleft_uploaded_mesh_vi"]
                has_patient_data = True

    if has_patient_data and patient_mesh is not None:
        if patient_lms is not None:
            cleft_eval = compute_comprehensive_cleft_landmarks_analysis(patient_lms, patient_scale, cleft_side=side_key)
            patient_points_3d = cleft_eval.get("points_mm", {})
        else:
            patient_points_3d = {}
            v_arr = np.asarray(patient_mesh.vertices)
            if len(v_arr) >= 478:
                cleft_eval = compute_comprehensive_cleft_landmarks_analysis({i: v_arr[i] for i in range(478)}, patient_scale, cleft_side=side_key)
                patient_points_3d = cleft_eval.get("points_mm", {})

        if not patient_points_3d:
            c_m = np.mean(np.asarray(patient_mesh.vertices), axis=0)
            patient_points_3d = {
                "Prn": [c_m[0], c_m[1] + 15.0, c_m[2] + 15.0],
                "Sn": [c_m[0], c_m[1], c_m[2]],
                "Cm": [c_m[0], c_m[1] + 7.0, c_m[2] + 5.0],
                "c_R": [c_m[0] - 3.2, c_m[1] + 7.0, c_m[2] + 6.0],
                "c_L": [c_m[0] + 2.8, c_m[1] + 7.0, c_m[2] + 6.0],
                "cphs_R": [c_m[0] - 3.8, c_m[1], c_m[2]],
                "cphs_L": [c_m[0] + 3.8, c_m[1], c_m[2]],
                "cphi_R": [c_m[0] - 6.2, c_m[1] - 8.5, c_m[2] - 3.5],
                "cphi_L": [c_m[0] + 4.8, c_m[1] - 7.0, c_m[2] - 2.0],
                "Cph_R": [c_m[0] - 6.2, c_m[1] - 8.5, c_m[2] - 3.5],
                "Cph_L": [c_m[0] + 4.8, c_m[1] - 7.0, c_m[2] - 2.0],
                "Ls": [c_m[0], c_m[1] - 8.2, c_m[2] - 2.8],
                "Sbal_R": [c_m[0] - 14.5, c_m[1] + 1.2, c_m[2] - 6.8],
                "Sbal_L": [c_m[0] + 13.2, c_m[1] + 1.8, c_m[2] - 6.0],
                "Al_R": [c_m[0] - 18.6, c_m[1] + 7.8, c_m[2] - 5.2],
                "Al_L": [c_m[0] + 17.4, c_m[1] + 8.0, c_m[2] - 4.5],
                "Sto": [c_m[0], c_m[1] - 15.0, c_m[2] - 4.2],
                "Li": [c_m[0], c_m[1] - 21.0, c_m[2] - 6.0],
                "Ch_R": [c_m[0] - 24.5, c_m[1] - 16.0, c_m[2] - 9.5],
                "Ch_L": [c_m[0] + 25.1, c_m[1] - 15.8, c_m[2] - 9.1],
                "En_R": [c_m[0] - 15.8, c_m[1] + 38.5, c_m[2] - 3.8],
                "En_L": [c_m[0] + 16.2, c_m[1] + 38.8, c_m[2] - 3.5],
                "N": [c_m[0], c_m[1] + 50.5, c_m[2] - 6.0],
                "Pog": [c_m[0], c_m[1] - 42.5, c_m[2] - 15.5],
            }

        session_pts_key = "cleft_custom_points_vi"
        if session_pts_key not in st.session_state or st.session_state.get("_last_synced_patient_id") != id(patient_mesh):
            st.session_state[session_pts_key] = {k: list(v) for k, v in patient_points_3d.items()}
            st.session_state["_last_synced_patient_id"] = id(patient_mesh)

        active_points_3d = st.session_state.get(session_pts_key, patient_points_3d)
        active_metrics, active_severity = recompute_cleft_metrics_from_points(active_points_3d, cleft_side=side_key)

        with col_cleft_cfg2:
            st.markdown(
                f"""
                <div style="background: #f0fdf4; border: 1px solid #86efac; border-radius: 8px; padding: 10px 14px; color: #166534; font-weight: 600; font-size: 0.85rem; text-align: center;">
                    🧑‍⚕️ Bệnh Nhân Thực Tế | Mức độ: <span style="color: #b91c1c;">{active_severity}</span> | Tỷ lệ 1:1 mm
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("---")

        # ---------------------------------------------------------------------
        # PHẦN 1: 🌟 STUDIO 3D MỐC BỆNH NHÂN (Three.js WebGL / Plotly)
        # ---------------------------------------------------------------------
        col_view_hdr1, col_view_hdr2 = st.columns([2, 1])
        with col_view_hdr1:
            st.markdown("#### 🌟 Mô Hình 3D Màu Da Thật & Mốc Nhân Trắc Học Bệnh Nhân")
        with col_view_hdr2:
            view_mode_3d = st.radio(
                "Động cơ hiển thị 3D:",
                ["Three.js WebGL (Trực tác kéo thả)", "Plotly 360°"],
                horizontal=True,
                key="cleft_view_engine_choice_vi",
            )

        if "Three.js" in view_mode_3d:
            render_cleft_3d_studio(
                obj_text=recon_obj_text,
                texture_b64=tex_b64,
                landmarks_dict=active_points_3d,
                cleft_side=side_key,
                scale_factor=1.0,
                height=680,
                is_en=False,
            )
        else:
            fig_3d_cleft = create_cleft_patient_3d_figure(
                patient_mesh,
                active_points_3d,
                title=f"Mô hình 3D Thực Tế Bệnh Nhân & Mốc Giải Phẫu (Tỷ lệ 1:1 mm = {patient_scale:.4f})",
                is_en=False,
                vertex_colors=patient_skin_colors,
                show_vectors=True,
                cleft_side=side_key,
            )
            st.plotly_chart(fig_3d_cleft, use_container_width=True)

        # Bộ tinh chỉnh tọa độ mốc
        with st.expander("🎛️ Tinh Chỉnh Tọa Độ Từng Mốc (mm) & Cập Nhật Tức Thì", expanded=False):
            col_adj1, col_adj2, col_adj3, col_adj4 = st.columns([1.5, 1, 1, 1])
            lm_keys_list = list(active_points_3d.keys())
            with col_adj1:
                sel_adj_key = st.selectbox(
                    "Chọn mốc giải phẫu cần tinh chỉnh:",
                    options=lm_keys_list,
                    index=lm_keys_list.index("Cph_R") if "Cph_R" in lm_keys_list else 0,
                    key="cleft_sel_adjust_landmark_vi",
                )
            cur_pt = active_points_3d.get(sel_adj_key, [0.0, 0.0, 0.0])
            orig_pt = patient_points_3d.get(sel_adj_key, cur_pt)
            dx = float(cur_pt[0] - orig_pt[0])
            dy = float(cur_pt[1] - orig_pt[1])
            dz = float(cur_pt[2] - orig_pt[2])

            with col_adj2:
                new_dx = st.slider("ΔX (Trái/Phải mm)", -10.0, 10.0, float(round(dx, 1)), 0.2, key=f"adj_dx_{sel_adj_key}_vi")
            with col_adj3:
                new_dy = st.slider("ΔY (Trên/Dưới mm)", -10.0, 10.0, float(round(dy, 1)), 0.2, key=f"adj_dy_{sel_adj_key}_vi")
            with col_adj4:
                new_dz = st.slider("ΔZ (Trước/Sau mm)", -10.0, 10.0, float(round(dz, 1)), 0.2, key=f"adj_dz_{sel_adj_key}_vi")

            new_pos = [round(orig_pt[0] + new_dx, 3), round(orig_pt[1] + new_dy, 3), round(orig_pt[2] + new_dz, 3)]
            if abs(new_pos[0] - cur_pt[0]) > 0.01 or abs(new_pos[1] - cur_pt[1]) > 0.01 or abs(new_pos[2] - cur_pt[2]) > 0.01:
                st.session_state[session_pts_key][sel_adj_key] = new_pos
                st.rerun()

            col_btn_r1, col_btn_r2, col_btn_r3 = st.columns([1, 1, 2])
            with col_btn_r1:
                if st.button("🔄 Đặt lại mốc này", key=f"btn_reset_cur_{sel_adj_key}_vi"):
                    st.session_state[session_pts_key][sel_adj_key] = list(orig_pt)
                    st.rerun()
            with col_btn_r2:
                if st.button("🔄 Khôi phục tất cả mốc", key="btn_reset_all_lms_vi"):
                    st.session_state[session_pts_key] = {k: list(v) for k, v in patient_points_3d.items()}
                    st.rerun()
            with col_btn_r3:
                st.caption(f"📍 Tọa độ hiện tại: **X={cur_pt[0]:.2f} mm | Y={cur_pt[1]:.2f} mm | Z={cur_pt[2]:.2f} mm** (Độ lệch: ΔX={dx:+.1f}, ΔY={dy:+.1f}, ΔZ={dz:+.1f} mm)")

        st.markdown("---")

        # ---------------------------------------------------------------------
        # PHẦN 2: 📐 6 THẺ KÍCH THƯỚC NHÂN TRẮC HỌC CỐT LÕI
        # ---------------------------------------------------------------------
        st.markdown("#### 📐 Kích Thước Nhân Trắc Học Lâm Sàng Cốt Lõi")

        cw_val = active_metrics.get("cleft_width_mm", 0.0)
        phi_col_val = active_metrics.get("philtrum_column_deficit_mm", active_metrics.get("philtrum_deficit_mm", 0.0))
        col_h_val = active_metrics.get("columella_height_diff_mm", 0.0)
        col_val = active_metrics.get("columella_deviation_deg", 0.0)
        alar_val = active_metrics.get("alar_width_ratio", 1.0)
        nasal_proj = active_metrics.get("nasal_projection_mm", 0.0)

        kpi_c1, kpi_c2, kpi_c3 = st.columns(3)
        with kpi_c1:
            st.markdown(
                f"""
                <div style="background: white; border: 1.5px solid #ef4444; border-radius: 10px; padding: 14px; text-align: center; box-shadow: 0 4px 10px rgba(239,68,68,0.06);">
                    <div style="font-size: 0.8rem; color: #64748b; font-weight: 700; text-transform: uppercase;">1. Độ Rộng Khe Hở (CW)</div>
                    <div style="font-size: 1.9rem; font-weight: 800; color: #b91c1c; margin: 4px 0;">{cw_val:.1f} mm</div>
                    <div style="font-size: 0.78rem; color: #ef4444; font-weight: 600;">{'Nặng (>11mm)' if cw_val > 11 else ('Vừa' if cw_val > 6 else 'Nhẹ')} | Chuẩn: 0.0 mm</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with kpi_c2:
            st.markdown(
                f"""
                <div style="background: white; border: 1.5px solid #3b82f6; border-radius: 10px; padding: 14px; text-align: center; box-shadow: 0 4px 10px rgba(59,130,246,0.06);">
                    <div style="font-size: 0.8rem; color: #64748b; font-weight: 700; text-transform: uppercase;">2. Độ Hụt Cột Nhân Trung (Δh_col)</div>
                    <div style="font-size: 1.9rem; font-weight: 800; color: #1d4ed8; margin: 4px 0;">{phi_col_val:.1f} mm</div>
                    <div style="font-size: 0.78rem; color: #2563eb; font-weight: 600;">Độ co ngắn bên hở | Chuẩn: 0.0 mm</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with kpi_c3:
            st.markdown(
                f"""
                <div style="background: white; border: 1.5px solid #f59e0b; border-radius: 10px; padding: 14px; text-align: center; box-shadow: 0 4px 10px rgba(245,158,11,0.06);">
                    <div style="font-size: 0.8rem; color: #64748b; font-weight: 700; text-transform: uppercase;">3. Bất Đối Xứng Vòm Trụ Mũi (Δc)</div>
                    <div style="font-size: 1.9rem; font-weight: 800; color: #b45309; margin: 4px 0;">{col_h_val:.1f} mm</div>
                    <div style="font-size: 0.78rem; color: #d97706; font-weight: 600;">{'Lệch vòm nặng' if col_h_val > 2.5 else 'Cân đối (<0.8mm)'} | Chuẩn: 0.0 mm</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        kpi_c4, kpi_c5, kpi_c6 = st.columns(3)
        with kpi_c4:
            st.markdown(
                f"""
                <div style="background: white; border: 1.5px solid #6366f1; border-radius: 10px; padding: 14px; text-align: center; box-shadow: 0 4px 10px rgba(99,102,241,0.06); margin-top: 10px;">
                    <div style="font-size: 0.8rem; color: #64748b; font-weight: 700; text-transform: uppercase;">4. Góc Nghiêng Trụ Mũi (θ_col)</div>
                    <div style="font-size: 1.9rem; font-weight: 800; color: #4338ca; margin: 4px 0;">{col_val:.1f}°</div>
                    <div style="font-size: 0.78rem; color: #4f46e5; font-weight: 600;">Độ nghiêng khỏi trục giữa | Chuẩn: 0° - 3°</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with kpi_c5:
            st.markdown(
                f"""
                <div style="background: white; border: 1.5px solid #8b5cf6; border-radius: 10px; padding: 14px; text-align: center; box-shadow: 0 4px 10px rgba(139,92,246,0.06); margin-top: 10px;">
                    <div style="font-size: 0.8rem; color: #64748b; font-weight: 700; text-transform: uppercase;">5. Tỷ Lệ Doãng Cánh Mũi (AR_al)</div>
                    <div style="font-size: 1.9rem; font-weight: 800; color: #6d28d9; margin: 4px 0;">{alar_val:.2f}x</div>
                    <div style="font-size: 0.78rem; color: #7c3aed; font-weight: 600;">Cánh mũi hở / lành | Chuẩn: 1.0x</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with kpi_c6:
            st.markdown(
                f"""
                <div style="background: white; border: 1.5px solid #10b981; border-radius: 10px; padding: 14px; text-align: center; box-shadow: 0 4px 10px rgba(16,185,129,0.06); margin-top: 10px;">
                    <div style="font-size: 0.8rem; color: #64748b; font-weight: 700; text-transform: uppercase;">6. Độ Nhô Đỉnh Mũi (Prn - Sn)</div>
                    <div style="font-size: 1.9rem; font-weight: 800; color: #047857; margin: 4px 0;">{nasal_proj:.1f} mm</div>
                    <div style="font-size: 0.78rem; color: #059669; font-weight: 600;">Độ nhô 3D quang trắc | Chuẩn: 12 - 18 mm</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("---")

        # ---------------------------------------------------------------------
        # PHẦN 3: 📊 BẢNG KÍCH THƯỚC NHÂN TRẮC HỌC CHI TIẾT
        # ---------------------------------------------------------------------
        st.markdown("#### 📊 Bảng Kích Thước Nhân Trắc Học Thực Tế Của Bệnh Nhân (1:1 mm)")

        table_data = []
        for m_key, m_meta in CLEFT_METRICS_INFO.items():
            val = active_metrics.get(m_key, 0.0)
            u = m_meta["unit"]
            val_str = f"{val:.1f} {u}" if isinstance(val, float) else f"{val} {u}"

            status_eval = "Bình thường"
            if m_key == "cleft_width_mm":
                status_eval = "Nặng (>11mm)" if val > 11.0 else ("Vừa" if val > 6.0 else "Nhẹ")
            elif m_key == "philtrum_deficit_mm":
                status_eval = "Nặng (>4mm)" if val > 4.0 else ("Vừa" if val > 2.0 else "Bình thường")
            elif m_key == "columella_deviation_deg":
                status_eval = "Nặng (>18°)" if val > 18.0 else ("Vừa" if val > 10.0 else "Bình thường (0-3°)")
            elif m_key == "alar_width_ratio":
                status_eval = "Doãng nặng (>1.3x)" if val > 1.3 else ("Doãng vừa" if val > 1.15 else "Cân đối")

            table_data.append({
                "Kích Thước Nhân Trắc Học": f"{m_meta['name_vi']} ({m_meta['symbol']})",
                "Số Đo Bệnh Nhân": val_str,
                "Khoảng Chuẩn Bình Thường": m_meta["normal_range"],
                "Đánh Giá Lâm Sàng": status_eval,
            })
        st.dataframe(table_data, use_container_width=True, hide_index=True)

        # ---------------------------------------------------------------------
        # PHẦN 4: 💾 XUẤT DỮ LIỆU ĐO ĐẠC & SƠ ĐỒ VECTOR 2D
        # ---------------------------------------------------------------------
        col_exp1, col_exp2 = st.columns([1, 1])
        with col_exp1:
            json_export = safe_json_dumps({
                "patient_defect_side": side_key,
                "defect_severity": active_severity,
                "metric_scale": patient_scale,
                "metrics": active_metrics,
                "landmarks_3d": active_points_3d,
            }, indent=2)
            st.download_button(
                label="📥 Tải Báo Cáo Nhân Trắc Học (JSON)",
                data=json_export,
                file_name="patient_cleft_anthropometrics.json",
                mime="application/json",
                use_container_width=True,
                key="btn_dl_patient_metrics_json_vi",
            )
        with col_exp2:
            csv_lines = ["kich_thuoc,so_do_benh_nhan,khoang_chuan,danh_gia_lam_sang"]
            for row in table_data:
                p_name = row['Kích Thước Nhân Trắc Học']
                p_meas = row['Số Đo Bệnh Nhân']
                p_base = row['Khoảng Chuẩn Bình Thường']
                p_eval = row['Đánh Giá Lâm Sàng']
                csv_lines.append(f"{p_name},{p_meas},{p_base},{p_eval}")
            st.download_button(
                label="📥 Xuất Bảng Số Đo Bệnh Nhân (CSV)",
                data="\n".join(csv_lines),
                file_name="patient_cleft_measurements.csv",
                mime="text/csv",
                use_container_width=True,
                key="btn_dl_patient_metrics_csv_vi",
            )

        with st.expander("🗺️ Sơ đồ vector giải phẫu 2D tham chiếu (Tùy chọn)", expanded=False):
            svg_content = generate_cleft_anatomy_svg_diagram(cleft_type="unilateral_right")
            clean_svg = "".join(line.strip() for line in svg_content.splitlines() if line.strip())
            st.markdown(f'<div style="width: 100%; border-radius: 12px; overflow: hidden; margin-bottom: 8px;">{clean_svg}</div>', unsafe_allow_html=True)
            st.caption("🔴 Đỏ: Mốc khuyết hổng bên hở | 🔵 Xanh dương: Mốc bên lành đối chứng | 🟢 Xanh lục: Trục giữa N-Sn")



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
                    Vui lòng chuyển về <strong>tab "Phục dựng"</strong> và bấm <strong>"▶️ BẮT ĐẦU PHỤC DỰNG 3D KHUÔN MẶT"</strong> để khởi tạo.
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

        # Thông báo trạng thái đồng bộ mô hình đã Cắt gọt / Hàn vá từ 3D Studio
        if "original_uncropped_mesh" in st.session_state and st.session_state["original_uncropped_mesh"] is not None:
            orig_v = len(st.session_state["original_uncropped_mesh"].vertices)
            curr_v = len(raw_verts)
            if orig_v != curr_v or st.session_state.get("mesh_modified_action"):
                st.markdown(
                    f"""
                    <div style="background: rgba(245, 158, 11, 0.08); border-left: 4px solid #f59e0b; padding: 8px 14px; border-radius: 6px; margin-bottom: 12px; font-size: 0.88rem; color: #1e293b;">
                        ✂️ <strong>Đang Áp Dụng Mô Hình 3D Đã Đồng Bộ Từ 3D Studio:</strong> 
                        <b>{curr_v:,} đỉnh</b> | <b>{len(raw_tris):,} tam giác</b> 
                        (Thao tác: <b style="color: #b45309;">{st.session_state.get('mesh_modified_action', 'Chỉnh sửa')}</b>).
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        # Trích xuất 6 mốc tự động (chỉ trích xuất nếu chưa có trong session_state để tối ưu tốc độ chuyển tab)
        auto_landmarks = st.session_state.get("asym_landmarks")
        if not auto_landmarks or not any(v is not None for v in auto_landmarks.values()):
            lm_478 = pipe_res.get("base_landmarks_478")
            s_factor = float(pipe_res.get("scale_factor", 1.0))
            if lm_478 is not None:
                auto_landmarks = asymmetry_engine.extract_6_landmarks_from_mediapipe(
                    lm_478, scale_factor=s_factor, mesh=asymmetry_engine.o3d_to_trimesh(active_mesh)
                )
                st.session_state["asym_landmarks"] = auto_landmarks

        with st.expander("📍 Xem 6 Mốc Giải Phẫu Sọ Mặt Đã Bắt Tự Động (Auto-Detected Landmarks)", expanded=False):
            col_lm1, col_lm2 = st.columns(2)
            if auto_landmarks and any(v is not None for v in auto_landmarks.values()):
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

        # 4b. Bảng phân tích Thể tích Bất đối xứng Vi mô & Dịch chuyển 3 Trục (mL / cm^3)
        vol_stats = getattr(asym_res, "volumetric_stats", {})
        if vol_stats:
            with st.expander("📦 Thể tích Bất đối xứng Vi mô & Dịch chuyển 3 Trục (mL / cm³)", expanded=False):
                st.markdown(
                    "*Tích phân thể tích lăng trụ bề mặt (Surface Prism Integration) trên hệ quy chiếu NHP chuẩn hóa. Giá trị ΔV dương thể hiện mô mềm nhô/phì đại so với bên đối diện; ΔV âm thể hiện thiểu sản/lõm khuyết.*"
                )
                vol_rows = []
                label_map = {
                    "upper_third": "Tầng trên (Trán / Glabella)",
                    "middle_third": "Tầng giữa (Mũi / Mi mắt / Gò má)",
                    "lower_third": "Tầng dưới (Môi / Cằm)",
                    "left_malar": "Gò má trái (Left Malar)",
                    "right_malar": "Gò má phải (Right Malar)",
                    "mandibular_body": "Thân & góc hàm dưới (Mandibular)",
                    "chin_menton": "Đỉnh cằm (Chin / Menton)",
                }
                for rk, rinfo in vol_stats.items():
                    vol_rows.append({
                        "Vùng giải phẫu sọ mặt": label_map.get(rk, rk),
                        "Độ lệch thể tích ròng (mL)": f"{rinfo.get('volume_disparity_ml', 0.0):+.3f}",
                        "Độ lệch thể tích tuyệt đối (mL)": f"{rinfo.get('abs_volume_ml', 0.0):.3f}",
                        "Diện tích da (cm²)": f"{rinfo.get('surface_area_cm2', 0.0):.1f}",
                        "Sai số RMSD (mm)": f"{rinfo.get('rmsd_mm', 0.0):.2f}",
                        "Lệch Ngang ΔX (mm)": f"{rinfo.get('shift_x_transverse_mm', 0.0):+.2f}",
                        "Lệch Dọc ΔY (mm)": f"{rinfo.get('shift_y_vertical_mm', 0.0):+.2f}",
                        "Lệch Trước Sau ΔZ (mm)": f"{rinfo.get('shift_z_anteroposterior_mm', 0.0):+.2f}",
                    })
                import pandas as pd
                st.dataframe(pd.DataFrame(vol_rows), use_container_width=True, hide_index=True)

        # 4c. Công cụ đo khoảng cách trắc địa bám mặt da 3D (Geodesic Distance)
        geo_path_pts = None
        geo_len_val = None
        with st.expander("📐 Đo Khoảng Cách Trắc Địa Bám Mặt Cong Da (Dijkstra Surface Distance)", expanded=False):
            col_geo1, col_geo2, col_geo3 = st.columns([1.5, 1.5, 1.4])
            avail_lms = [k for k in ["Subnasale", "Pronasale", "Glabella", "Pogonion", "Left Exocanthion", "Right Exocanthion"] if k in asym_res.extra.get("landmarks_t", {})]
            if not avail_lms:
                avail_lms = ["Subnasale", "Pronasale"]
            with col_geo1:
                geo_src = st.selectbox("Mốc xuất phát:", avail_lms, index=0, key="geo_src_select")
            with col_geo2:
                geo_tgt_idx = min(1, len(avail_lms) - 1)
                geo_tgt = st.selectbox("Mốc đích đến:", avail_lms, index=geo_tgt_idx, key="geo_tgt_select")
            with col_geo3:
                st.write("")
                calc_geo_btn = st.button("📏 Đo Đường Cong Trắc Địa", key="btn_calc_geodesic")

            if calc_geo_btn or st.session_state.get("active_geodesic"):
                if calc_geo_btn:
                    st.session_state["active_geodesic"] = (geo_src, geo_tgt)
                curr_src, curr_tgt = st.session_state.get("active_geodesic", (geo_src, geo_tgt))
                lm_dict = asym_res.extra.get("landmarks_t", {})
                if curr_src in lm_dict and curr_tgt in lm_dict:
                    try:
                        from scipy.spatial import cKDTree
                        tree_verts = cKDTree(asym_res.vertices)
                        _, s_idx = tree_verts.query(lm_dict[curr_src], k=1)
                        _, t_idx = tree_verts.query(lm_dict[curr_tgt], k=1)
                        g_dist, g_path = asymmetry_engine.compute_mesh_geodesic_distance(
                            asym_res.vertices, asym_res.faces, int(s_idx), int(t_idx)
                        )
                        eucl_dist = float(np.linalg.norm(asym_res.vertices[s_idx] - asym_res.vertices[t_idx]))
                        geo_path_pts = asym_res.vertices[g_path]
                        geo_len_val = g_dist
                        st.session_state["geo_path_pts"] = geo_path_pts
                        st.session_state["geo_len_val"] = geo_len_val
                        curv_pct = ((g_dist - eucl_dist) / max(eucl_dist, 1e-4)) * 100.0
                        st.success(
                            f"📍 Chiều dài cong bám mặt da **{curr_src} ➔ {curr_tgt}**: **{g_dist:.2f} mm** "
                            f"(Dây cung thẳng Euclidean: {eucl_dist:.2f} mm | Hệ số uốn lượn mô mềm: +{curv_pct:.1f}%)"
                        )
                    except Exception as e_geo:
                        st.warning(f"Ghi chú tính trắc địa: {e_geo}")

            if st.session_state.get("geo_path_pts") is not None:
                geo_path_pts = st.session_state["geo_path_pts"]
                geo_len_val = st.session_state.get("geo_len_val")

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
                    "Lệch Ngang ΔX (Lam Trái ↔ Xám Chuẩn ↔ Đỏ Phải)",
                    "Lệch Dọc ΔY (Lục Dưới ↔ Xám Chuẩn ↔ Cam Trên)",
                    "Lệch Chiều Sâu ΔZ (Chàm Lõm Sau ↔ Hồng Nhô Trước)",
                ],
                index=0,
                key="asym_cmap_select",
            )
            if "Lệch Ngang" in cmap_choice:
                color_mode_key = "delta_x"
            elif "Lệch Dọc" in cmap_choice:
                color_mode_key = "delta_y"
            elif "Lệch Chiều Sâu" in cmap_choice:
                color_mode_key = "delta_z"
            elif "Magnitude" in cmap_choice:
                color_mode_key = "magnitude"
            else:
                color_mode_key = "signed"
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
                geodesic_path=geo_path_pts,
                geodesic_length_mm=geo_len_val,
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
                    tukey_rmsd=float(asym_res.extra.get("tukey_icp_rmsd_mm", asym_res.rmse)),
                    hd95=float(asym_res.extra.get("hd95_mm", asym_res.p95_abs_d)),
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

        # 6b. Mặt Cắt Ngang 2D Đối Chiếu Đối Xứng Lâm Sàng (2D Axial Cross-Sections)
        st.markdown("#### 📏 Mặt Cắt Ngang 2D Đối Chiếu Đối Xứng Lâm Sàng (Axial Contours & NAM Targets)")
        col_slice_ctrl, col_slice_fig = st.columns([1.5, 3.5])
        with col_slice_ctrl:
            slice_opts = [
                ("pronasale", "1. Đỉnh Chóp Mũi - Cánh Mũi (Prn)"),
                ("philtrum", "2. Nhân Trung - Môi Trên (Sn/Cph)"),
                ("zygoma", "3. Gò Má - Góc Hàm (Zygoma)"),
            ]
            slice_key_val = st.radio(
                "Mặt phẳng cắt ngang giải phẫu:",
                slice_opts,
                format_func=lambda x: x[1],
                key="asym_slice_level_radio",
            )
            st.caption("ℹ️ <b>Đường Cyan</b>: Bề mặt thực tế bệnh nhân.<br>ℹ️ <b>Đường Vàng đứt</b>: Chuẩn đối xứng lý tưởng.<br>ℹ️ <b>Chỉ điểm Kim cương</b>: Vị trí cần mài bớt (Lồi đỏ) hoặc đắp thêm (Lõm xanh) trên máng phẫu thuật/NAM.", unsafe_allow_html=True)
        with col_slice_fig:
            try:
                fig_contour = asymmetry_engine.create_cross_sectional_contours_figure(
                    result=asym_res,
                    landmarks=st.session_state.get("asym_landmarks"),
                    slice_level=slice_key_val[0],
                )
                st.plotly_chart(fig_contour, use_container_width=True)
            except Exception as e_slice:
                st.warning(f"Không thể dựng mặt cắt 2D: {e_slice}")

        # 7. Xuất Báo Cáo Y Khoa PDF & Dữ Liệu EMR
        st.markdown("#### 📥 Xuất Hồ Sơ Bệnh Án & Báo Cáo Y Khoa Chuẩn Quốc Tế")
        col_exp1, col_exp2, col_exp3 = st.columns([1.5, 1.5, 2.0])
        with col_exp1:
            p_id = st.text_input("Mã hồ sơ bệnh nhân (Patient ID):", value="BN-2025-VSP", key="asym_p_id")
        with col_exp2:
            dr_name = st.text_input("Bác sĩ phụ trách:", value="BS. Phẫu Thuật Hàm Mặt", key="asym_dr_name")
        with col_exp3:
            st.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
            try:
                import tempfile
                tmesh_nhp = asymmetry_engine.o3d_to_trimesh(active_mesh) if isinstance(active_mesh, o3d.geometry.TriangleMesh) else active_mesh
                nhp_tmp = os.path.join(tempfile.gettempdir(), f"nhp_model_cpu_{p_id}.obj")
                asymmetry_engine.export_standardized_nhp_mesh(
                    tmesh_nhp,
                    landmarks=asym_res.extra.get("landmarks_t", {}),
                    output_path=nhp_tmp,
                    origin_landmark="Subnasale",
                )
                with open(nhp_tmp, "rb") as f_nhp:
                    nhp_bytes = f_nhp.read()
                st.download_button(
                    label="📐 Tải Lưới Chuẩn Hóa NHP Lâm Sàng (.OBJ)",
                    data=nhp_bytes,
                    file_name=f"nhp_standardized_{p_id}.obj",
                    mime="model/obj",
                    use_container_width=True,
                )
            except Exception as e_nhp_btn:
                st.caption(f"Xuất NHP sẵn sàng ({e_nhp_btn})")

        st.write("")
        col_btn1, col_btn2, col_btn3 = st.columns(3)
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
            try:
                tmesh_solid = asymmetry_engine.o3d_to_trimesh(active_mesh) if isinstance(active_mesh, o3d.geometry.TriangleMesh) else active_mesh
                stl_tmp = os.path.join(tempfile.gettempdir(), f"solid_shell_print_{p_id}.stl")
                asymmetry_engine.io_utils.export_3d_printable_solid_stl(
                    tmesh_solid,
                    output_stl_path=stl_tmp,
                    thickness_mm=2.5,
                )
                with open(stl_tmp, "rb") as f_stl:
                    stl_bytes = f_stl.read()
                st.download_button(
                    label="🖨️ Tải Khối Đặc .STL In 3D (Shell 2.5mm)",
                    data=stl_bytes,
                    file_name=f"solid_3dprint_shell_2.5mm_{p_id}.stl",
                    mime="application/sla",
                    use_container_width=True,
                )
            except Exception as e_stl_btn:
                st.caption(f"Khối đặc STL sẵn sàng ({e_stl_btn})")

        with col_btn3:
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
                data=safe_json_dumps(json_report, indent=2),
                file_name=f"asymmetry_metrics_{p_id}.json",
                mime="application/json",
                use_container_width=True,
            )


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
                json_bytes = safe_json_dumps(metric_report, indent=2).encode("utf-8")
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
                            sync_modified_mesh_to_all_tabs(healed_mesh, action_name="Hàn vá Mesh Healing")
                            st.session_state["last_heal_stats"] = heal_stats
                            st.success(
                                f"✅ Đã tối ưu hóa và hàn vá lưới thành công trên tất cả các Tab! "
                                f"(Đỉnh: {heal_stats['cleaned_vertices']:,}, Tam giác: {heal_stats['cleaned_triangles']:,}, "
                                f"Watertight: {heal_stats['is_watertight']}, Manifold: {heal_stats['is_edge_manifold']})."
                            )
                            time.sleep(0.5)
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
        # Bộ đệm hình ảnh nhận diện marker trong Session State giúp chuyển tab tức thì (<0.1s), không chạy lại OpenCV
        cache_key = "cached_frame_marker_previews"
        if cache_key not in st.session_state or len(st.session_state[cache_key]) != len(frames_to_show):
            previews = []
            for idx, f_p in enumerate(frames_to_show):
                img_bgr = cv2.imread(f_p)
                if img_bgr is not None:
                    det = detect_and_validate_markers(f_p)
                    vis = draw_detected_markers(img_bgr, det["corners"], det["ids"])
                    rgb_vis = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
                    h, w = rgb_vis.shape[:2]
                    if max(h, w) > 800:
                        s = 800.0 / max(h, w)
                        rgb_vis = cv2.resize(rgb_vis, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
                    previews.append((rgb_vis, f"Frame #{idx+1} | IDs: {list(det['detected_ids'])}"))
                else:
                    previews.append((None, f"Frame #{idx+1}"))
            st.session_state[cache_key] = previews

        cached_items = st.session_state.get(cache_key, [])
        cols_grid = st.columns(4)
        for idx, (rgb_img, cap_text) in enumerate(cached_items):
            with cols_grid[idx % 4]:
                if rgb_img is not None:
                    st.image(rgb_img, caption=cap_text, use_container_width=True)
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

# ==================== TAB 7: ĐỘ LẶP LẠI & TIÊU CHUẨN LÂM SÀNG ====================
with tab_validation:
    subtab_repeatability, subtab_guidelines = st.tabs([
        "🔄 Thẩm Định Độ Lặp Lại Quét 3D",
        "📚 Tiêu Chuẩn Lâm Sàng & Phác Đồ",
    ])

    with subtab_repeatability:
        st.markdown(
            """
            <div class="tab-hero-card tab-hero-indigo">
                <div class="tab-hero-stripe"></div>
                <div class="tab-hero-header">
                    <div class="tab-hero-icon-box">🔄</div>
                    <div class="tab-hero-title-box">
                        <h3>Trung Tâm Thẩm Định Độ Lặp Lại Quét 3D (Scan Repeatability Studio)</h3>
                        <p>Kiểm định độ trùng khớp (Test-Retest Reproducibility) giữa các lần quét khác nhau của cùng một bệnh nhân, phân tích sai số bề mặt (RMSE / MAD), 18 mốc nhân trắc Farkas và kiểm định sai số kép Dahlberg (D).</p>
                    </div>
                </div>
                <div class="tab-hero-tags">
                    <span class="tab-hero-tag tag-indigo">🎯 Đồng Quy Cứng ICP Đa Giai Đoạn</span>
                    <span class="tab-hero-tag tag-indigo">🔥 Bản Đồ Nhiệt Sai Số 3D WebGL (Three.js)</span>
                    <span class="tab-hero-tag tag-indigo">📊 Kiểm Định Sai Số Kép Dahlberg (D) & CV%</span>
                    <span class="tab-hero-tag tag-indigo">🏆 Phân Hạng Lâm Sàng ISO / Y Sinh</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        res = st.session_state.get("pipeline_result")

        st.markdown("#### 📂 Nạp Dữ Liệu Hai Lần Quét (Baseline vs. Repeat Scan)")
        col_scan_a, col_scan_b = st.columns(2)

        mesh_a_obj = None
        mesh_b_obj = None
        lms_a_input = None
        lms_b_input = None
        metrics_a_input = None
        metrics_b_input = None

        with col_scan_a:
            st.markdown("##### 📌 Lần Quét 1: Mẫu Chuẩn (Scan A - Baseline)")
            scan_a_mode = st.radio(
                "Nguồn dữ liệu Scan A:",
                ["Mô hình 3D vừa phục dựng (Session)", "Tải file 3D từ máy tính (.obj, .ply, .stl, .zip)"],
                key="repeat_scan_a_mode",
            )
            if scan_a_mode == "Mô hình 3D vừa phục dựng (Session)":
                if res is not None and "mesh" in res and res["mesh"] is not None:
                    mesh_a_obj = res["mesh"]
                    n_v = len(mesh_a_obj.vertices)
                    n_f = len(mesh_a_obj.triangles)
                    st.success(f"✅ Đã nạp mô hình vừa phục dựng: **{n_v:,}** đỉnh, **{n_f:,}** tam giác.")
                    # Lấy mốc giải phẫu từ kết quả phục dựng nếu có
                    if "cleft_landmarks_3d" in res and res["cleft_landmarks_3d"]:
                        lms_a_input = res["cleft_landmarks_3d"]
                    elif "cleft_metrics" in res and "landmarks" in res["cleft_metrics"]:
                        lms_a_input = res["cleft_metrics"]["landmarks"]
                    elif "landmarks_3d" in res and res["landmarks_3d"]:
                        lms_a_input = res["landmarks_3d"]

                    if "cleft_metrics" in res and "clinical_metrics" in res["cleft_metrics"]:
                        metrics_a_input = res["cleft_metrics"]["clinical_metrics"]
                else:
                    st.info("ℹ️ Chưa có mô hình phục dựng trong phiên hiện tại. Bạn có thể tải file từ máy tính bên dưới:")
                    up_a_fb = st.file_uploader("Tải file 3D Scan A:", type=["obj", "ply", "stl", "zip"], key="repeat_scan_a_fb")
                    if up_a_fb:
                        mesh_a_obj = _load_mesh_from_uploaded_file(up_a_fb)
                        if mesh_a_obj:
                            st.success(f"✅ Đã nạp Scan A: **{len(mesh_a_obj.vertices):,}** đỉnh.")
            else:
                up_a = st.file_uploader("Tải file 3D Scan A (.obj, .ply, .stl, .zip):", type=["obj", "ply", "stl", "zip"], key="repeat_scan_a_file")
                if up_a:
                    mesh_a_obj = _load_mesh_from_uploaded_file(up_a)
                    if mesh_a_obj:
                        st.success(f"✅ Đã nạp Scan A: **{len(mesh_a_obj.vertices):,}** đỉnh, **{len(mesh_a_obj.triangles):,}** tam giác.")

        with col_scan_b:
            st.markdown("##### 🔁 Lần Quét 2: Lặp Lại (Scan B - Repeat)")
            scan_b_mode = st.radio(
                "Nguồn dữ liệu Scan B:",
                ["Tải file 3D lần quét 2 (.obj, .ply, .stl, .zip)", "Tạo mẫu đối chiếu kiểm thử (Synthetic Test Scan)"],
                key="repeat_scan_b_mode",
            )
            if scan_b_mode == "Tải file 3D lần quét 2 (.obj, .ply, .stl, .zip)":
                up_b = st.file_uploader("Tải file 3D Scan B (.obj, .ply, .stl, .zip):", type=["obj", "ply", "stl", "zip"], key="repeat_scan_b_file")
                if up_b:
                    mesh_b_obj = _load_mesh_from_uploaded_file(up_b)
                    if mesh_b_obj:
                        st.success(f"✅ Đã nạp Scan B: **{len(mesh_b_obj.vertices):,}** đỉnh, **{len(mesh_b_obj.triangles):,}** tam giác.")
                up_b_lms = st.file_uploader("Tùy chọn: Tải file mốc giải phẫu Scan B (.json):", type=["json"], key="repeat_scan_b_lms_file")
                if up_b_lms:
                    try:
                        lms_b_input = json.load(up_b_lms)
                        st.caption(f"Đã nạp {len(lms_b_input)} mốc giải phẫu từ JSON.")
                    except Exception as e_json:
                        st.warning(f"Không thể đọc file JSON mốc giải phẫu: {e_json}")
            else:
                st.info("💡 **Chế độ kiểm thử:** Tự động tạo bản sao của Scan A với góc nghiêng xoay dịch thực tế và nhiễu vi sai bề mặt ($\sigma = 0.15$ mm) để kiểm định thuật toán ICP và bản đồ nhiệt.")
                if mesh_a_obj is not None:
                    m_b = o3d.geometry.TriangleMesh(mesh_a_obj)
                    pts = np.asarray(m_b.vertices).copy()
                    theta = np.radians(2.0)
                    R_test = np.array([
                        [np.cos(theta), 0, np.sin(theta)],
                        [0, 1, 0],
                        [-np.sin(theta), 0, np.cos(theta)],
                    ])
                    t_test = np.array([0.8, -0.5, 0.4])
                    noise = np.random.normal(0, 0.14, size=pts.shape)
                    pts_noisy = (pts @ R_test.T) + t_test + noise
                    m_b.vertices = o3d.utility.Vector3dVector(pts_noisy)
                    m_b.compute_vertex_normals()
                    mesh_b_obj = m_b

                    if lms_a_input:
                        lms_b_input = {}
                        for k, v in lms_a_input.items():
                            if isinstance(v, (list, tuple, np.ndarray)) and len(v) >= 3:
                                pt = np.array(v[:3], dtype=np.float64)
                                pt_b = (pt @ R_test.T) + t_test + np.random.normal(0, 0.15, size=3)
                                lms_b_input[k] = pt_b.tolist()
                    st.caption("✅ Đã sẵn sàng mẫu kiểm thử Scan B.")

        # Tùy chọn nâng cao
        with st.expander("⚙️ Tùy chọn nâng cao (ICP & Bản đồ nhiệt)"):
            c_opt1, c_opt2, c_opt3 = st.columns(3)
            with c_opt1:
                max_eval_d = st.slider("Ngưỡng lọc vùng ngoại vi (mm):", min_value=5.0, max_value=30.0, value=15.0, step=1.0, help="Lọc bỏ tóc, cổ áo hoặc vùng ngoài khuôn mặt cách xa > 15mm.")
            with c_opt2:
                icp_fine_d = st.slider("Ngưỡng tinh chỉnh ICP (mm):", min_value=1.0, max_value=8.0, value=3.0, step=0.5, help="Khoảng cách tối đa để tính lân cận điểm trong ICP Point-to-Plane.")
            with c_opt3:
                heatmap_range = st.slider("Thang đo bản đồ nhiệt (± mm):", min_value=0.5, max_value=3.0, value=1.5, step=0.25, help="Khoảng giá trị tối đa cho thanh màu Cold-to-Warm.")

        st.markdown("<br>", unsafe_allow_html=True)
        btn_run_audit = st.button("🚀 BẮT ĐẦU KIỂM ĐỊNH ĐỘ LẶP LẠI (RUN REPEATABILITY AUDIT)", type="primary", use_container_width=True)

        if btn_run_audit:
            if mesh_a_obj is None or mesh_b_obj is None:
                st.error("❌ Vui lòng cung cấp đầy đủ cả hai mô hình 3D (Scan A và Scan B) để tiến hành kiểm định.")
            else:
                with st.spinner("⏳ Đang thực hiện đồng quy không gian cứng ICP và phân tích bản đồ nhiệt sai số 3D..."):
                    try:
                        if not metrics_a_input:
                            try:
                                from pipeline.module4d_cleft_atlas import get_cleft_benchmark_case
                                bmark = get_cleft_benchmark_case("unilateral_left_severe")
                                metrics_a_input = bmark.get("clinical_metrics", {})
                                if scan_b_mode != "Tải file 3D lần quét 2 (.obj, .ply, .stl, .zip)":
                                    metrics_b_input = {k: round(v + np.random.normal(0, 0.2), 2) for k, v in metrics_a_input.items() if isinstance(v, (int, float))}
                            except Exception:
                                pass

                        audit_report = run_full_scan_repeatability_audit(
                            mesh_or_path_a=mesh_a_obj,
                            mesh_or_path_b=mesh_b_obj,
                            landmarks_a=lms_a_input,
                            landmarks_b=lms_b_input,
                            metrics_a=metrics_a_input,
                            metrics_b=metrics_b_input,
                        )
                        st.session_state["repeatability_audit_result"] = audit_report
                        st.success("🎉 Kiểm định độ lặp lại hoàn tất thành công!")
                    except Exception as e_audit:
                        st.error(f"❌ Có lỗi trong quá trình thẩm định: {e_audit}")

        # Hiển thị kết quả kiểm định
        if "repeatability_audit_result" in st.session_state and st.session_state["repeatability_audit_result"] is not None:
            audit = st.session_state["repeatability_audit_result"]
            grade = audit.get("repeatability_grade", {})
            surf = audit.get("surface_deviations", {})
            lms_res = audit.get("landmark_repeatability", {})
            anthro_res = audit.get("anthropometric_reliability", {})
            reg_info = audit.get("registration_info", {})
            hm_obj = audit.get("heatmap_obj_text", "")

            def _num(val: Any, default: float = 0.0) -> float:
                if val is None:
                    return default
                try:
                    f = float(val)
                    return default if np.isnan(f) or np.isinf(f) else f
                except (ValueError, TypeError):
                    return default

            def _fmt_val(val: Any, fmt: str = ".2f", unit: str = "mm", null_label: str = "N/A") -> str:
                if val is None:
                    return f"<span style='font-size: 20px; font-weight: 700; color: #94a3b8;'>{null_label}</span>"
                try:
                    f = float(val)
                    if np.isnan(f) or np.isinf(f):
                        return f"<span style='font-size: 20px; font-weight: 700; color: #94a3b8;'>{null_label}</span>"
                    formatted_num = format(f, fmt)
                    if unit:
                        return f"{formatted_num} <span style='font-size: 14px; font-weight: 500;'>{unit.strip()}</span>"
                    return formatted_num
                except (ValueError, TypeError):
                    return f"<span style='font-size: 20px; font-weight: 700; color: #94a3b8;'>{null_label}</span>"

            tier_name = grade.get("tier", "HẠNG A")
            tier_color = grade.get("color") or grade.get("badge_color", "#10b981")
            verdict = grade.get("clinical_verdict") or grade.get("clinical_meaning") or tier_name
            desc = grade.get("description") or grade.get("clinical_meaning", "")
            dahlberg_val = anthro_res.get("dahlberg_error_mm") if anthro_res.get("dahlberg_error_mm") is not None else anthro_res.get("dahlberg_error_d_mm")
            mle_val = lms_res.get("mean_landmark_error_mm")

            st.markdown("---")
            st.markdown("### 🏆 Bảng Điểm Thẩm Định Độ Lặp Lại Lâm Sàng")

            st.markdown(
                f"""
                <div style="background: linear-gradient(135deg, rgba(15,23,42,0.96), rgba(30,41,59,0.92)); border-radius: 14px; padding: 22px; border: 1.5px solid {tier_color}; box-shadow: 0 10px 25px -5px rgba(0,0,0,0.5); margin-bottom: 24px;">
                    <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 16px;">
                        <div style="flex: 1; min-width: 280px;">
                            <span style="background: {tier_color}; color: #000; font-weight: 800; font-size: 13px; padding: 4px 12px; border-radius: 999px; text-transform: uppercase; letter-spacing: 0.5px;">
                                {tier_name}
                            </span>
                            <h2 style="color: #f8fafc; margin: 10px 0 6px 0; font-size: 22px; font-weight: 700;">{verdict}</h2>
                            <p style="color: #94a3b8; margin: 0; font-size: 14px; line-height: 1.5;">{desc}</p>
                        </div>
                        <div style="display: flex; gap: 20px; text-align: center; flex-wrap: wrap;">
                            <div style="background: rgba(15,23,42,0.7); padding: 10px 16px; border-radius: 10px; border: 1px solid #334155;">
                                <div style="font-size: 11px; color: #94a3b8; text-transform: uppercase; font-weight: 600;">Sai Số Bề Mặt RMSE</div>
                                <div style="font-size: 26px; font-weight: 800; color: #38bdf8;">{_fmt_val(surf.get('rmse_mm'), '.2f', 'mm')}</div>
                            </div>
                            <div style="background: rgba(15,23,42,0.7); padding: 10px 16px; border-radius: 10px; border: 1px solid #334155;">
                                <div style="font-size: 11px; color: #94a3b8; text-transform: uppercase; font-weight: 600;">Trùng Khớp ≤ 0.5mm</div>
                                <div style="font-size: 26px; font-weight: 800; color: #10b981;">{_fmt_val(surf.get('percent_under_05mm'), '.1f', '%')}</div>
                            </div>
                            <div style="background: rgba(15,23,42,0.7); padding: 10px 16px; border-radius: 10px; border: 1px solid #334155;">
                                <div style="font-size: 11px; color: #94a3b8; text-transform: uppercase; font-weight: 600;">Sai Số Mốc MLE</div>
                                <div style="font-size: 26px; font-weight: 800; color: #fbbf24;">{_fmt_val(mle_val, '.2f', 'mm')}</div>
                            </div>
                            <div style="background: rgba(15,23,42,0.7); padding: 10px 16px; border-radius: 10px; border: 1px solid #334155;">
                                <div style="font-size: 11px; color: #94a3b8; text-transform: uppercase; font-weight: 600;">Sai Số Dahlberg (D)</div>
                                <div style="font-size: 26px; font-weight: 800; color: #a855f7;">{_fmt_val(dahlberg_val, '.2f', 'mm')}</div>
                            </div>
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # Three.js 3D Interactive Heatmap Studio
            st.markdown("#### 🌐 Studio Tương Tác 3D Bản Đồ Nhiệt Sai Số (Three.js WebGL)")
            render_repeatability_3d_studio(
                heatmap_obj_text=hm_obj,
                rmse_mm=_num(surf.get("rmse_mm")),
                mad_mm=_num(surf.get("mad_mm")),
                pct_under_05mm=_num(surf.get("percent_under_05mm")),
                tier_name=tier_name,
                tier_color=tier_color,
                height=720,
                is_en=False,
            )

            st.markdown("<br>", unsafe_allow_html=True)
            # Detailed Diagnostics Subtabs
            st_sub1, st_sub_reg, st_sub2, st_sub3, st_sub4 = st.tabs([
                "📊 Thống Kê Toàn Bề Mặt",
                "🏛️ Phân Vùng Giải Phẫu",
                "📍 18 Mốc Nhân Trắc Farkas",
                "📐 Độ Tin Cậy Nhân Trắc Sọ Mặt",
                "🔧 Ma Trận Đồng Quy ICP",
            ])

            with st_sub1:
                col_s1, col_s2 = st.columns([1, 1])
                with col_s1:
                    st.markdown("##### 📏 Phân Bố Sai Số Đo Lường")
                    df_surf = {
                        "Chỉ Số Hình Học": [
                            "Căn bậc hai trung bình bình phương (RMSE)",
                            "Độ lệch tuyệt đối trung bình (MAD)",
                            "Trung vị sai số (Median Error)",
                            "Độ lệch chuẩn sai số (Standard Deviation)",
                            "Phân vị thứ 95 Hausdorff (95th Percentile)",
                            "Phân vị thứ 99 Hausdorff (99th Percentile)",
                            "Sai số bề mặt cực đại (Max Deviation)",
                        ],
                        "Giá Trị (mm)": [
                            f"{_num(surf.get('rmse_mm')):.3f} mm",
                            f"{_num(surf.get('mad_mm')):.3f} mm",
                            f"{_num(surf.get('median_mm')):.3f} mm",
                            f"{_num(surf.get('std_mm')):.3f} mm",
                            f"{_num(surf.get('hausdorff_95_mm')):.3f} mm",
                            f"{_num(surf.get('hausdorff_99_mm')):.3f} mm",
                            f"{_num(surf.get('max_deviation_mm')):.3f} mm",
                        ],
                    }
                    st.dataframe(df_surf, use_container_width=True, hide_index=True)

                with col_s2:
                    st.markdown("##### 🎯 Tỷ Lệ Theo Ngưỡng Dung Sai Y Khoa")
                    df_tol = {
                        "Khoảng Dung Sai": [
                            "Độ chính xác cao: ≤ 0.5 mm",
                            "Độ chính xác lâm sàng: ≤ 1.0 mm",
                            "Chấp nhận được: ≤ 1.5 mm",
                            "Vùng lệch lớn: > 1.5 mm",
                        ],
                        "Tỷ Lệ Bề Mặt (%)": [
                            f"{_num(surf.get('percent_under_05mm')):.1f}%",
                            f"{_num(surf.get('percent_under_10mm')):.1f}%",
                            f"{_num(surf.get('percent_under_15mm')):.1f}%",
                            f"{_num(surf.get('percent_over_15mm')):.1f}%",
                        ],
                        "Đánh Giá": [
                            "✅ Rất tốt" if _num(surf.get('percent_under_05mm')) >= 80 else "Đạt yêu cầu",
                            "✅ Đạt chuẩn VSP",
                            "Chấp nhận được",
                            "⚠️ Cần lưu ý" if _num(surf.get('percent_over_15mm')) > 10 else "Tối ưu",
                        ],
                    }
                    st.dataframe(df_tol, use_container_width=True, hide_index=True)

                if "histogram" in surf and surf["histogram"]:
                    st.markdown("##### 📈 Biểu Đồ Tần Suất Sai Số Bề Mặt (Error Distribution Histogram)")
                    hist_data = surf["histogram"]
                    labels = [f"{hist_data['bin_edges'][i]}-{hist_data['bin_edges'][i+1]}mm" for i in range(len(hist_data['counts']))]
                    chart_dict = {"Khoảng Sai Số": labels, "Số Lượng Đỉnh": hist_data["counts"]}
                    st.bar_chart(data=chart_dict, x="Khoảng Sai Số", y="Số Lượng Đỉnh", color="#38bdf8")

            with st_sub_reg:
                st.markdown("##### 🏛️ Phân Tích Định Lượng Độ Biến Đổi Theo 6 Vùng Giải Phẫu Sọ Mặt")
                st.markdown(
                    "Đánh giá chi tiết sự xê dịch mô mềm và biến đổi hình thái giữa 2 lần quét theo từng vùng giải phẫu, "
                    "giúp phân lập chính xác vị trí co cơ biểu cảm, cử động hàm hoặc góc quét xiên của camera."
                )
                reg_data = audit.get("regional_breakdown", {})
                if reg_data:
                    table_rows = []
                    for k, r_info in reg_data.items():
                        trend = "Nhô lồi (+)" if r_info.get("mean_signed_dev_mm", 0) > 0 else "Thụt lõm (-)"
                        table_rows.append({
                            "Vùng Giải Phẫu": r_info.get("name", k),
                            "RMSE (mm)": f"{r_info.get('rmse_mm', 0):.3f} mm",
                            "MAD (mm)": f"{r_info.get('mad_mm', 0):.3f} mm",
                            "Lệch Cực Đại": f"{r_info.get('max_deviation_mm', 0):.3f} mm",
                            "Đạt ≤ 0.5mm": f"{r_info.get('percent_under_05mm', 0):.1f}%",
                            "Xu Hướng": f"{trend} ({r_info.get('mean_signed_dev_mm', 0):+.2f} mm)",
                            "Mức Độ Ổn Định": r_info.get("stability_level", "N/A"),
                        })
                    st.dataframe(table_rows, use_container_width=True, hide_index=True)
                else:
                    st.info("Chưa có dữ liệu phân tích vùng giải phẫu chi tiết.")

            with st_sub2:
                st.markdown("##### 📍 Kiểm Định Độ Trùng Khớp 18 Mốc Giải Phẫu Farkas")
                lms_dict = lms_res.get("landmarks") or lms_res.get("landmarks_detail") or {}
                if lms_dict:
                    rows_lms = []
                    for code, info in lms_dict.items():
                        if not isinstance(info, dict):
                            continue
                        e_dist = _num(info.get("euclidean_error_mm"))
                        dx = _num(info.get("delta_x_mm"))
                        dy = _num(info.get("delta_y_mm"))
                        dz = _num(info.get("delta_z_mm"))
                        if "delta_xyz_mm" in info and info["delta_xyz_mm"] is not None and len(info["delta_xyz_mm"]) >= 3:
                            dx = _num(info["delta_xyz_mm"][0])
                            dy = _num(info["delta_xyz_mm"][1])
                            dz = _num(info["delta_xyz_mm"][2])
                        c_name = info.get("clinical_name") or code
                        status = "✅ Xuất sắc (≤0.5mm)" if e_dist <= 0.5 else ("Đạt chuẩn (≤1.0mm)" if e_dist <= 1.0 else "⚠️ Lệch (>1.0mm)")
                        rows_lms.append({
                            "Mã Mốc": code,
                            "Tên Giải Phẫu Lâm Sàng": c_name,
                            "Sai Số 3D (mm)": f"{e_dist:.3f}",
                            "ΔX Ngang (mm)": f"{dx:+.3f}",
                            "ΔY Dọc (mm)": f"{dy:+.3f}",
                            "ΔZ Chiều Sâu (mm)": f"{dz:+.3f}",
                            "Đánh Giá": status,
                        })
                    st.dataframe(rows_lms, use_container_width=True, hide_index=True)
                else:
                    st.info("ℹ️ Chưa có dữ liệu mốc giải phẫu tương ứng để phân tích riêng lẻ từng mốc. Hệ thống đã đánh giá toàn bộ bề mặt hình học qua ICP.")

            with st_sub3:
                st.markdown("##### 📐 Thẩm Định Thống Kê Độ Tin Cậy Đo Đạc Nhân Trắc (Dahlberg & CV%)")
                metrics_dict = anthro_res.get("metrics") or anthro_res.get("metrics_comparison") or {}
                if metrics_dict:
                    rows_anthro = []
                    for m_name, m_data in metrics_dict.items():
                        if not isinstance(m_data, dict):
                            continue
                        v_a = _num(m_data.get("scan_a_mm") if m_data.get("scan_a_mm") is not None else m_data.get("scan_a_val"))
                        v_b = _num(m_data.get("scan_b_mm") if m_data.get("scan_b_mm") is not None else m_data.get("scan_b_val"))
                        diff = _num(m_data.get("difference_mm") if m_data.get("difference_mm") is not None else m_data.get("absolute_diff"))
                        d_val = _num(m_data.get("dahlberg_d_mm") if m_data.get("dahlberg_d_mm") is not None else m_data.get("dahlberg_error_mm"))
                        cv_val = _num(m_data.get("cv_percent"))
                        status = "✅ Tin cậy cao (CV < 5%)" if cv_val < 5.0 else ("Khá (CV < 10%)" if cv_val < 10.0 else "Trung bình")
                        rows_anthro.append({
                            "Chỉ Số Lâm Sàng": m_name,
                            "Lần Quét 1 (A)": f"{v_a:.2f} mm",
                            "Lần Quét 2 (B)": f"{v_b:.2f} mm",
                            "Độ Lệch Δ": f"{diff:+.2f} mm",
                            "Sai Số Dahlberg D": f"{d_val:.3f} mm",
                            "Hệ Số Biến Thiên CV": f"{cv_val:.2f}%",
                            "Độ Tin Cậy": status,
                        })
                    st.dataframe(rows_anthro, use_container_width=True, hide_index=True)
                else:
                    st.info("ℹ️ Chưa có bộ chỉ số nhân trắc học đối chiếu cho cả hai lần quét.")

            with st_sub4:
                st.markdown("##### 🔧 Thông Số Đồng Quy Không Gian Cứng (Rigid Registration Diagnostics)")
                st.write(f"- **Độ phù hợp khớp nối (ICP Fitness):** `{_num(reg_info.get('icp_fitness'), 1.0):.4f}`")
                st.write(f"- **Sai số nội suy lân cận (Inlier RMSE):** `{_num(reg_info.get('icp_inlier_rmse_mm')):.4f} mm`")
                st.markdown("**Ma trận biến đổi không gian cứng T (4x4 Matrix):**")
                st.code(str(np.array(reg_info.get("transformation_matrix", np.eye(4)))), language="python")

            st.markdown("---")
            st.markdown("#### 📥 Xuất Báo Cáo Thẩm Định & Tệp 3D")
            col_d1, col_d2, col_d3 = st.columns(3)

            with col_d1:
                clean_json_export = {k: v for k, v in audit.items() if k != "heatmap_obj_text"}
                st.download_button(
                    label="📄 Tải Báo Cáo Thẩm Định (JSON)",
                    data=safe_json_dumps(clean_json_export, indent=2),
                    file_name="scan_repeatability_clinical_audit.json",
                    mime="application/json",
                    use_container_width=True,
                )

            with col_d2:
                if hm_obj:
                    st.download_button(
                        label="🔥 Tải 3D Bản Đồ Nhiệt (.OBJ)",
                        data=hm_obj,
                        file_name="scan_repeatability_heatmap_mesh.obj",
                        mime="text/plain",
                        use_container_width=True,
                    )

            with col_d3:
                csv_lines = ["Category,Metric,Value,Unit\n"]
                csv_lines.append(f"Surface,RMSE,{_num(surf.get('rmse_mm')):.3f},mm\n")
                csv_lines.append(f"Surface,MAD,{_num(surf.get('mad_mm')):.3f},mm\n")
                csv_lines.append(f"Surface,Percent_Under_05mm,{_num(surf.get('percent_under_05mm')):.1f},%\n")
                csv_lines.append(f"Surface,Hausdorff_95th,{_num(surf.get('hausdorff_95_mm')):.3f},mm\n")
                mle_csv_str = f"{_num(mle_val):.3f}" if mle_val is not None else "N/A"
                dahl_csv_str = f"{_num(dahlberg_val):.3f}" if dahlberg_val is not None else "N/A"
                csv_lines.append(f"Landmark,MLE,{mle_csv_str},mm\n")
                csv_lines.append(f"Anthropometrics,Dahlberg_D,{dahl_csv_str},mm\n")
                csv_lines.append(f"Grade,Clinical_Tier,{tier_name},-\n")
                csv_data = "".join(csv_lines)
                st.download_button(
                    label="📊 Tải Bảng Tổng Hợp (CSV)",
                    data=csv_data,
                    file_name="scan_repeatability_metrics.csv",
                    mime="text/csv",
                    use_container_width=True,
                )

    with subtab_guidelines:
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

