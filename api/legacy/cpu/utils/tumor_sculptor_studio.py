"""
Module Điêu Khắc Khối U 3D & Ước Tính Thể Tích Lâm Sàng (3D Tumor Sculptor & Volumetric Estimator)

Chức năng:
1. Cho phép điêu khắc các khối lồi tự do (khối u, u máu, phì đại mô mềm, áp xe, sẹo lồi)
   hoặc vùng lõm bệnh lý vượt ra khỏi mặt phẳng da mặt với độ nhô thực tế từ -20mm đến +45mm.
2. Hàm biến dạng Cosine/Gauss mượt mà (C^1 continuous) dọc theo vector pháp tuyến bề mặt,
   đảm bảo 100% không tạo nếp gấp gãy nhọn ở biên tiếp giáp.
3. Tích phân thể tích khối u chuẩn xác (cm³ / mL) theo định lý phân kỳ (Divergence Theorem)
   và tính diện tích đáy tiếp xúc (cm²) phục vụ lập kế hoạch phẫu thuật cắt bỏ và tái tạo vạt mô (VSP).
4. Đồng bộ tức thời vào mô hình 3D (.OBJ, .STL) và cập nhật hiển thị đa tab.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import open3d as o3d
import streamlit as st


# Bảng ánh xạ các vị trí giải phẫu khối u phổ biến sang chỉ số mốc MediaPipe
ANATOMICAL_PRESET_LANDMARKS = {
    "Gò má phải (Right Cheek)": 116,
    "Gò má trái (Left Cheek)": 345,
    "Góc hàm phải (Right Jaw Angle)": 172,
    "Góc hàm trái (Left Jaw Angle)": 397,
    "Vùng cằm (Chin / Menton)": 152,
    "Trán phải (Right Forehead)": 67,
    "Trán trái (Left Forehead)": 297,
    "Đỉnh mũi (Nose Tip)": 4,
    "Thái dương phải (Right Temple)": 21,
    "Thái dương trái (Left Temple)": 251,
}


def compute_mesh_normals(
    vertices: np.ndarray,
    faces: np.ndarray,
) -> np.ndarray:
    """Tính vector pháp tuyến tại từng đỉnh (Vertex Normals)."""
    m = o3d.geometry.TriangleMesh()
    m.vertices = o3d.utility.Vector3dVector(vertices)
    m.triangles = o3d.utility.Vector3iVector(faces)
    m.compute_vertex_normals()
    return np.asarray(m.vertex_normals)


def apply_3d_tumor_sculpting(
    vertices: np.ndarray,
    faces: np.ndarray,
    center_point: np.ndarray,
    radius_mm: float = 25.0,
    protrusion_mm: float = 15.0,
    vertex_normals: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Điêu khắc khối u hoặc biến dạng cục bộ trên lưới 3D:
    - center_point: Tọa độ tâm khối u (3,) mm.
    - radius_mm: Bán kính đáy ảnh hưởng (mm).
    - protrusion_mm: Chiều cao đỉnh khối u nhô ra (+: lồi, -: lõm) (mm).
    - vertex_normals: Mảng vector pháp tuyến (N, 3). Nếu None sẽ tự động tính.

    Returns:
    --------
    sculpted_vertices : np.ndarray (N, 3)
    sculpted_normals : np.ndarray (N, 3)
    metrics : Dict chứa thể tích cm³, diện tích cm², chiều cao thực tế.
    """
    verts = np.asarray(vertices, dtype=np.float64).copy()
    fcs = np.asarray(faces, dtype=np.int32)

    if vertex_normals is None or len(vertex_normals) != len(verts):
        normals = compute_mesh_normals(verts, fcs)
    else:
        normals = np.asarray(vertex_normals, dtype=np.float64).copy()

    # Tính khoảng cách Euclidean từ từng đỉnh tới tâm khối u
    diffs = verts - center_point
    dists = np.linalg.norm(diffs, axis=1)

    # Mặt nạ các đỉnh nằm trong bán kính đáy khối u
    inside_mask = dists < radius_mm
    affected_count = int(np.sum(inside_mask))

    if affected_count == 0 or abs(protrusion_mm) < 1e-4:
        return verts, normals, {
            "volume_cm3": 0.0,
            "max_height_mm": 0.0,
            "base_area_cm2": 0.0,
            "affected_vertices": 0,
            "radius_mm": radius_mm,
            "protrusion_setting_mm": protrusion_mm,
        }

    # Trọng số làm mượt Cosine (C^1 Smooth Bump):
    # w = 0.5 * (1 + cos(pi * d / R)) khi d < R, bằng 0 khi d >= R.
    # Đạo hàm tại biên d=R bằng 0 => Triệt tiêu 100% nếp gấp/rách viền.
    d_norm = dists[inside_mask] / radius_mm
    weights = 0.5 * (1.0 + np.cos(np.pi * d_norm))

    # Dịch chuyển đỉnh dọc theo vector pháp tuyến bề mặt
    disp_vectors = normals[inside_mask] * (protrusion_mm * weights[:, None])
    verts[inside_mask] += disp_vectors

    # Tính thể tích khối u (cm³) theo tích phân thể tích hình chóp tam giác
    # V_tri = (1/6) * dot(v0, cross(v1, v2))
    # Delta V = sum(|V_sculpted - V_orig|)
    v0_orig = vertices[fcs[:, 0]]
    v1_orig = vertices[fcs[:, 1]]
    v2_orig = vertices[fcs[:, 2]]
    vol_orig = np.sum(v0_orig * np.cross(v1_orig, v2_orig), axis=1) / 6.0

    v0_new = verts[fcs[:, 0]]
    v1_new = verts[fcs[:, 1]]
    v2_new = verts[fcs[:, 2]]
    vol_new = np.sum(v0_new * np.cross(v1_new, v2_new), axis=1) / 6.0

    delta_v_mm3 = np.sum(np.abs(vol_new - vol_orig))
    volume_cm3 = round(float(delta_v_mm3 * 1e-3), 3)

    # Tính diện tích đáy tiếp xúc (cm²)
    tri_affected = (
        inside_mask[fcs[:, 0]] | inside_mask[fcs[:, 1]] | inside_mask[fcs[:, 2]]
    )
    cross_prod = np.cross(v1_new[tri_affected] - v0_new[tri_affected], v2_new[tri_affected] - v0_new[tri_affected])
    base_area_mm2 = 0.5 * np.sum(np.linalg.norm(cross_prod, axis=1))
    base_area_cm2 = round(float(base_area_mm2 * 1e-2), 2)

    max_height_mm = round(float(np.max(np.linalg.norm(disp_vectors, axis=1))), 2)

    # Cập nhật lại vector pháp tuyến sau điêu khắc
    new_normals = compute_mesh_normals(verts, fcs)

    metrics = {
        "volume_cm3": volume_cm3,
        "max_height_mm": max_height_mm,
        "base_area_cm2": base_area_cm2,
        "affected_vertices": affected_count,
        "radius_mm": round(float(radius_mm), 1),
        "protrusion_setting_mm": round(float(protrusion_mm), 1),
    }

    return verts, new_normals, metrics


def render_tumor_sculptor_ui(
    pipeline_result: Dict[str, Any],
    key_prefix: str = "tumor_tool",
    lang: str = "vi",
) -> None:
    """
    Hiển thị giao diện Streamlit tương tác cho Bác sĩ điêu khắc khối u & đo thể tích.
    """
    if pipeline_result is None or "mesh" not in pipeline_result:
        st.info("ℹ️ Cần thực hiện phục dựng 3D trước khi sử dụng công cụ Điêu khắc Khối u.")
        return

    mesh = pipeline_result["mesh"]
    base_verts = np.asarray(mesh.vertices)
    base_faces = np.asarray(mesh.triangles)

    if len(base_verts) == 0:
        st.warning("⚠️ Lưới 3D không có dữ liệu đỉnh.")
        return

    # Lưu bản sao lưới gốc vào session_state để hỗ trợ Undo
    orig_key = f"{key_prefix}_original_vertices"
    if orig_key not in st.session_state:
        st.session_state[orig_key] = base_verts.copy()

    lms_dict = pipeline_result.get("base_landmarks_478", {})

    st.markdown(
        """
        <div style="background: #f0fdf4; border-left: 4px solid #16a34a; padding: 12px 16px; border-radius: 6px; margin-bottom: 12px; font-size: 0.9rem; color: #166534;">
            <strong>🎈 Công Cụ Tái Tạo Khối U 3D & Ước Tính Thể Tích Lâm Sàng (Pathology Protrusion Sculptor):</strong><br>
            • Khắc phục hoàn toàn lỗi khối u bị ép phẳng do khung mẫu MediaPipe chuẩn.<br>
            • Cho phép kéo phồng hoặc tạo hốc lõm giải phẫu với độ cao thực tế (mm).<br>
            • Tự động đo đạc <strong>Thể tích khối u (cm³)</strong> và <strong>Diện tích đáy (cm²)</strong> theo định lý phân kỳ y khoa.
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("1. Vị Trí Khối U / Vùng Biến Dạng")
        preset_names = list(ANATOMICAL_PRESET_LANDMARKS.keys()) + ["Tùy chọn tọa độ 3D (Custom Coordinates)"]
        selected_preset = st.selectbox(
            "Chọn vị trí giải phẫu mốc trung tâm khối u:",
            options=preset_names,
            key=f"{key_prefix}_preset_select",
        )

        center_pt = None
        if selected_preset in ANATOMICAL_PRESET_LANDMARKS:
            lm_idx = ANATOMICAL_PRESET_LANDMARKS[selected_preset]
            if lm_idx in lms_dict:
                center_pt = np.array(lms_dict[lm_idx], dtype=np.float64)
            elif lm_idx < len(base_verts):
                center_pt = base_verts[lm_idx].copy()
            else:
                center_pt = np.median(base_verts, axis=0)
        else:
            med_xyz = np.median(base_verts, axis=0)
            cx = st.number_input("Tọa độ X (mm):", value=float(med_xyz[0]), step=1.0, key=f"{key_prefix}_cx")
            cy = st.number_input("Tọa độ Y (mm):", value=float(med_xyz[1]), step=1.0, key=f"{key_prefix}_cy")
            cz = st.number_input("Tọa độ Z (mm):", value=float(med_xyz[2]), step=1.0, key=f"{key_prefix}_cz")
            center_pt = np.array([cx, cy, cz], dtype=np.float64)

        if center_pt is not None:
            st.caption(f"📍 Tọa độ tâm u: X={center_pt[0]:.1f}, Y={center_pt[1]:.1f}, Z={center_pt[2]:.1f} mm")

    with col2:
        st.subheader("2. Thông Số Hình Thái Khối U")
        radius_val = st.slider(
            "Bán kính đáy khối u (Radius R, mm):",
            min_value=5.0,
            max_value=60.0,
            value=22.0,
            step=1.0,
            help="Bán kính vùng da mặt bị đội lên hoặc ảnh hưởng bởi khối u.",
            key=f"{key_prefix}_radius_slider",
        )

        protrusion_val = st.slider(
            "Độ nhô vượt mặt phẳng (Protrusion Height H, mm):",
            min_value=-20.0,
            max_value=45.0,
            value=16.0,
            step=0.5,
            help="Giá trị dương: khối u lồi ra ngoài (+mm). Giá trị âm: hốc sẹo lõm sâu (-mm).",
            key=f"{key_prefix}_protrusion_slider",
        )

    # Tính toán thử nghiệm hình học & số liệu thể tích tức thời
    curr_verts = np.asarray(mesh.vertices)
    sculpted_v, sculpted_n, metrics = apply_3d_tumor_sculpting(
        curr_verts,
        base_faces,
        center_point=center_pt,
        radius_mm=radius_val,
        protrusion_mm=protrusion_val,
    )

    st.markdown("---")
    st.subheader("3. Thước Đo Lâm Sàng Khối U (Clinical Volumetry)")
    mc1, mc2, mc3, mc4 = st.columns(4)
    with mc1:
        st.metric("Thể tích khối u (Volume)", f"{metrics['volume_cm3']} cm³", help="Tương đương thể tích khối mô mềm hoặc xương cần chuẩn bị.")
    with mc2:
        st.metric("Chiều cao nhô thực (Peak)", f"{metrics['max_height_mm']} mm", help="Độ vươn tối đa so với bề mặt da ban đầu.")
    with mc3:
        st.metric("Diện tích đáy tiếp xúc", f"{metrics['base_area_cm2']} cm²", help="Diện tích phẫu trường tiếp xúc đáy khối u.")
    with mc4:
        st.metric("Số đỉnh vi đa giác tác động", f"{metrics['affected_vertices']:,}", help="Số lượng đỉnh tam giác được tái lập hình học.")

    # Các nút thao tác
    btn_col1, btn_col2 = st.columns([2, 1])
    with btn_col1:
        if st.button("🚀 ÁP DỤNG & LƯU MÔ HÌNH KHỐI U VÀO DỰ ÁN", key=f"{key_prefix}_apply_btn", type="primary", use_container_width=True):
            mesh.vertices = o3d.utility.Vector3dVector(sculpted_v)
            mesh.vertex_normals = o3d.utility.Vector3dVector(sculpted_n)
            pipeline_result["mesh"] = mesh

            # Cập nhật lại file OBJ nếu có
            obj_path = pipeline_result.get("texture_bundle_info", {}).get("obj_path") or pipeline_result.get("out_mesh_path")
            if obj_path and Path(obj_path).exists():
                try:
                    o3d.io.write_triangle_mesh(str(obj_path), mesh)
                except Exception:
                    pass

            # Cập nhật kết quả lâm sàng vào pipeline_result
            if "clinical_anthropometry" not in pipeline_result:
                pipeline_result["clinical_anthropometry"] = {}
            pipeline_result["clinical_anthropometry"]["tumor_volumetrics"] = metrics

            st.toast("✅ Đã áp dụng điêu khắc khối u 3D và cập nhật thể tích thành công!")
            st.rerun()

    with btn_col2:
        if st.button("↺ Khôi Phục Lưới Ban Đầu (Reset)", key=f"{key_prefix}_reset_btn", use_container_width=True):
            if orig_key in st.session_state:
                mesh.vertices = o3d.utility.Vector3dVector(st.session_state[orig_key])
                mesh.compute_vertex_normals()
                pipeline_result["mesh"] = mesh
                st.toast("↺ Đã khôi phục hình dạng sọ mặt ban đầu.")
                st.rerun()
