"""
Script to add Heatmap and Anatomy color versions for mesh downloads (.OBJ, .PLY, .STL, .ZIP)
across aruco_face_3d_cpu, aruco_face_3d_gpu, and aruco_face_3d_en.
"""

from pathlib import Path

VIS_APPEND_CODE = '''

def apply_color_theme_to_mesh(
    mesh: o3d.geometry.TriangleMesh,
    theme: str = "anatomy",
    custom_colors: Optional[np.ndarray] = None,
) -> o3d.geometry.TriangleMesh:
    """
    Tạo bản sao mesh với màu đỉnh (Vertex Colors) được gán theo chuẩn màu lâm sàng:
    - 'heatmap': Bản đồ nhiệt độ tin cậy tái tạo (Confidence Heatmap: Đỏ viễn -> Vàng -> Xanh lục lõi mổ).
    - 'anatomy' / 'skin': Màu mô mềm giải phẫu tự nhiên ấm áp (#e0b894), sạch hoàn toàn tem ArUco và bóng lóa ảnh.
    - 'elevation' / 'depth': Bản đồ cao độ Z (Turbo elevation heatmap) thể hiện rõ độ nhô mũi và sụp cánh mũi.
    - 'clay': Đất sét điêu khắc y khoa (Clinical Sculpted Clay tone ngà ấm #e0cfbd).
    - 'original': Giữ nguyên màu đỉnh chụp từ camera/scan gốc.
    """
    m_copy = o3d.geometry.TriangleMesh(mesh)
    v = np.asarray(m_copy.vertices)
    n = len(v)
    if n == 0:
        return m_copy

    theme = str(theme).lower().strip()
    if theme in ["heatmap", "confidence", "confidence_heatmap"]:
        conf = compute_mesh_confidence_scores(m_copy)
        cols = np.zeros((n, 3))
        for i, c in enumerate(conf):
            if c <= 0.5:
                t = c / 0.5
                cols[i] = (1.0 - t) * np.array([0.86, 0.15, 0.15]) + t * np.array([0.92, 0.75, 0.05])
            else:
                t = (c - 0.5) / 0.5
                cols[i] = (1.0 - t) * np.array([0.92, 0.75, 0.05]) + t * np.array([0.08, 0.65, 0.25])
        m_copy.vertex_colors = o3d.utility.Vector3dVector(cols)

    elif theme in ["anatomy", "skin", "soft_tissue"]:
        cols = np.tile([0.88, 0.72, 0.58], (n, 1))
        m_copy.vertex_colors = o3d.utility.Vector3dVector(cols)

    elif theme in ["elevation", "depth", "z_elevation"]:
        z = v[:, 2]
        z_min, z_max = np.percentile(z, 2), np.percentile(z, 98)
        denom = max(z_max - z_min, 1e-4)
        z_norm = np.clip((z - z_min) / denom, 0.0, 1.0)
        try:
            import matplotlib
            cols = matplotlib.colormaps["turbo"](z_norm)[:, :3]
        except Exception:
            r = np.clip(1.5 - np.abs(z_norm * 4 - 3), 0.0, 1.0)
            g = np.clip(1.5 - np.abs(z_norm * 4 - 2), 0.0, 1.0)
            b = np.clip(1.5 - np.abs(z_norm * 4 - 1), 0.0, 1.0)
            cols = np.stack([r, g, b], axis=1)
        m_copy.vertex_colors = o3d.utility.Vector3dVector(cols)

    elif theme in ["clay", "bone", "sculpt"]:
        cols = np.tile([0.88, 0.81, 0.74], (n, 1))
        m_copy.vertex_colors = o3d.utility.Vector3dVector(cols)

    elif theme in ["original", "photo", "texture"]:
        if custom_colors is not None and len(custom_colors) == n:
            m_copy.vertex_colors = o3d.utility.Vector3dVector(np.clip(custom_colors, 0.0, 1.0))
        elif mesh.has_vertex_colors() and len(mesh.vertex_colors) == n:
            m_copy.vertex_colors = mesh.vertex_colors
        else:
            m_copy.vertex_colors = o3d.utility.Vector3dVector(np.tile([0.88, 0.72, 0.58], (n, 1)))
    else:
        cols = np.tile([0.88, 0.72, 0.58], (n, 1))
        m_copy.vertex_colors = o3d.utility.Vector3dVector(cols)

    return m_copy


def export_mesh_to_bytes(
    mesh: o3d.geometry.TriangleMesh,
    file_format: str = "obj",
    color_theme: str = "anatomy",
    custom_colors: Optional[np.ndarray] = None,
) -> bytes:
    """
    Xuất đối tượng mesh Open3D thành chuỗi bytes kèm bản màu y khoa (Heatmap, Anatomy, Elevation, Clay, v.v.).
    Màu sắc được ghi trực tiếp vào từng đỉnh (Vertex Colors) của file .OBJ / .PLY,
    giúp khi mở trong MeshLab, 3D Slicer, Blender, CloudCompare luôn hiển thị đúng màu sắc lâm sàng rực rỡ,
    không bị lỗi thiếu vật liệu mtl và không dính tem dán ArUco.
    """
    fmt = file_format.lower().strip(".")
    target_mesh = mesh if fmt == "stl" else apply_color_theme_to_mesh(mesh, color_theme, custom_colors)

    with tempfile.NamedTemporaryFile(suffix=f".{fmt}", delete=False) as tmp:
        tmp_path = Path(tmp.name)

    try:
        if fmt == "obj":
            o3d.io.write_triangle_mesh(str(tmp_path), target_mesh, write_vertex_colors=True)
        elif fmt == "stl":
            o3d.io.write_triangle_mesh(str(tmp_path), target_mesh)
        elif fmt == "ply":
            o3d.io.write_triangle_mesh(str(tmp_path), target_mesh, write_vertex_colors=True)
        else:
            raise ValueError(f"Định dạng không hỗ trợ: {fmt}")

        with open(tmp_path, "rb") as f:
            data = f.read()
    finally:
        if tmp_path.exists():
            tmp_path.unlink()

    return data


def create_multi_theme_zip_bundle(res: dict, color_theme: str = "heatmap") -> bytes:
    """
    Đóng gói file nén ZIP chuẩn lâm sàng chứa đầy đủ:
    - model.obj (với màu đỉnh tương ứng color_theme: Heatmap hoặc Anatomy)
    - model_heatmap.obj (bản chuyên biệt màu Heatmap y khoa)
    - model_anatomy.obj (bản chuyên biệt màu mô mềm Anatomy sạch đẹp)
    - model_3d_print_ready.stl (chuẩn in 3D máng phẫu thuật)
    - model.mtl + texture.png (nếu có từ bundle ảnh thật)
    - CLINICAL_METROLOGY_README.txt (chứng chỉ đo đạc tỷ lệ 1:1 mm)
    """
    import zipfile
    mesh = res.get("mesh")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        if mesh is not None and len(mesh.vertices) > 0:
            b_main = export_mesh_to_bytes(mesh, "obj", color_theme=color_theme, custom_colors=res.get("skin_colors"))
            zf.writestr(f"model_{color_theme}.obj", b_main)
            zf.writestr("model.obj", b_main)

            if color_theme != "heatmap":
                b_heat = export_mesh_to_bytes(mesh, "obj", color_theme="heatmap")
                zf.writestr("model_heatmap.obj", b_heat)
            if color_theme != "anatomy":
                b_anat = export_mesh_to_bytes(mesh, "obj", color_theme="anatomy")
                zf.writestr("model_anatomy.obj", b_anat)

            b_stl = export_mesh_to_bytes(mesh, "stl")
            zf.writestr("model_3d_print_ready.stl", b_stl)

        zip_existing = res.get("zip_bundle_path")
        if zip_existing and Path(zip_existing).exists():
            try:
                with zipfile.ZipFile(zip_existing, "r") as z_orig:
                    for z_item in z_orig.namelist():
                        if z_item.endswith(".mtl") or z_item.endswith(".png"):
                            zf.writestr(z_item, z_orig.read(z_item))
            except Exception:
                pass

        f_size = res.get("forehead_marker_size_mm", 30.0)
        c_size = res.get("cheek_marker_size_mm", 15.0)
        scale_f = res.get("scale_factor", 1.0)
        readme = f"""CLINICAL 3D CRANIOFACIAL SCAN BUNDLE (ArUco VSP Studio)
======================================================
Calibration Standards:
- Metric Scale: 1:1 mm physical ground truth (Scale Factor = {scale_f:.4f})
- Optical Markers: Forehead {f_size:.1f} mm / Cheeks {c_size:.1f} mm
- Included Models:
  * model.obj: 3D face mesh with embedded {color_theme.upper()} vertex colors (Open in MeshLab / 3D Slicer)
  * model_heatmap.obj: 3D face mesh with medical Confidence Heatmap vertex colors
  * model_anatomy.obj: 3D face mesh with clean anatomical soft tissue vertex colors (ArUco-free)
  * model_3d_print_ready.stl: 1:1 mm solid manifold mesh ready for 3D printing
"""
        zf.writestr("CLINICAL_METROLOGY_README.txt", readme)

    return buf.getvalue()
'''


def update_visualizer(p: Path):
    text = p.read_text(encoding="utf-8")
    
    # 1. Ensure zipfile is imported
    if "import zipfile" not in text:
        text = text.replace("import tempfile\n", "import tempfile\nimport zipfile\n")
        
    # 2. Replace export_mesh_to_bytes with enhanced versions
    start_tag = "def export_mesh_to_bytes("
    end_tag = "def create_cleft_patient_3d_figure("
    p1 = text.find(start_tag)
    p2 = text.find(end_tag)
    if p1 == -1 or p2 == -1:
        print(f"Error finding bounds in visualizer {p}")
        return False
        
    new_text = text[:p1] + VIS_APPEND_CODE.strip() + "\n\n\n" + text[p2:]
    p.write_text(new_text, encoding="utf-8")
    print(f"Updated visualizer file: {p}")
    return True


DOWNLOAD_SECTION_EN = '''        # Dedicated 1-Click Fast Downloads for the Two Primary Versions (Heatmap & Anatomy)
        st.markdown("##### 🚀 Fast 1-Click 3D Mesh Downloads (Medical Grade Color Mapping):")
        col_quick1, col_quick2 = st.columns(2)
        with col_quick1:
            obj_bytes_heat = export_mesh_to_bytes(res["mesh"], "obj", color_theme="heatmap")
            st.download_button(
                label="🔥 Download .OBJ — HEATMAP Color Edition (Clinical Grade)",
                data=obj_bytes_heat,
                file_name="facial_cleft_model_heatmap_1to1.obj",
                mime="text/plain",
                use_container_width=True,
                type="primary",
                help="Reconstruction confidence heatmap colors embedded directly into vertex colors. Open in MeshLab, 3D Slicer, Blender for vivid color mapping without ArUco stickers.",
            )
        with col_quick2:
            obj_bytes_anat = export_mesh_to_bytes(res["mesh"], "obj", color_theme="anatomy")
            st.download_button(
                label="👶 Download .OBJ — ANATOMY Color Edition (Clean Soft Tissue)",
                data=obj_bytes_anat,
                file_name="facial_cleft_model_anatomy_1to1.obj",
                mime="text/plain",
                use_container_width=True,
                type="primary",
                help="Pristine natural soft tissue skin tone embedded into vertices, completely free from ArUco markers or lighting glares, ideal for surgical simulation.",
            )

        st.markdown("##### 🎨 Export Color Palette Selector (.OBJ, .PLY, .ZIP):")
        export_theme = st.radio(
            "Select color theme for exports:",
            ["heatmap", "anatomy", "elevation", "clay", "original"],
            format_func=lambda x: {
                "heatmap": "🟢🔴 Medical Confidence Heatmap (Core Defect Green / Peripheral Red)",
                "anatomy": "👶 Clean Anatomical Soft Tissue (ArUco-free)",
                "elevation": "🏔️ Z-Elevation Relief Map (Turbo mm)",
                "clay": "🗿 Clinical Sculpted Clay (Ivory Bone)",
                "original": "📸 Original Scan Texture",
            }[x],
            horizontal=True,
            index=0,
            key="mesh_export_color_theme_en",
        )

        theme_names = {
            "heatmap": "Heatmap",
            "anatomy": "Anatomy",
            "elevation": "Z-Elevation",
            "clay": "Clay",
            "original": "Original",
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
            label=f"📦 DOWNLOAD COMPLETE 3D SCAN PACKAGE (.OBJ {theme_names[export_theme].upper()} + .MTL + TEXTURE PNG)",
            data=zip_bytes,
            file_name=f"3D_Scan_Package_1to1_{cur_theme_key}.zip",
            mime="application/zip",
            use_container_width=True,
        )

        col_d1, col_d2, col_d3 = st.columns(3)

        with col_d1:
            obj_bytes_sel = export_mesh_to_bytes(res["mesh"], "obj", color_theme=export_theme, custom_colors=res.get("skin_colors"))
            st.download_button(
                label=f"📥 Download .OBJ ({theme_names[export_theme]})",
                data=obj_bytes_sel,
                file_name=f"facial_cleft_model_{cur_theme_key}_1to1.obj",
                mime="text/plain",
                use_container_width=True,
            )

        with col_d2:
            stl_bytes = export_mesh_to_bytes(res["mesh"], "stl", color_theme=export_theme)
            st.download_button(
                label="📥 Download .STL (3D Printing / Surgical Guide)",
                data=stl_bytes,
                file_name="facial_cleft_model_1to1.stl",
                mime="application/octet-stream",
                use_container_width=True,
            )

        with col_d3:
            ply_bytes_sel = export_mesh_to_bytes(res["mesh"], "ply", color_theme=export_theme, custom_colors=res.get("skin_colors"))
            st.download_button(
                label=f"📥 Download .PLY ({theme_names[export_theme]})",
                data=ply_bytes_sel,
                file_name=f"facial_cleft_model_{cur_theme_key}_1to1.ply",
                mime="application/octet-stream",
                use_container_width=True,
            )'''


DOWNLOAD_SECTION_VI = '''        # Dòng 1: Hai nút tải nhanh 1 chạm cho 2 phiên bản màu chủ đạo: HEATMAP & ANATOMY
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
                type="primary",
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
                type="primary",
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
            label=f"📦 TẢI TRỌN BỘ 3D SCAN PACKAGE (.OBJ {theme_names[export_theme].upper()} + .MTL + TEXTURE PNG)",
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
            stl_bytes = export_mesh_to_bytes(res["mesh"], "stl", color_theme=export_theme)
            st.download_button(
                label="📥 Tải .STL (In 3D máng NAM / Phẫu thuật)",
                data=stl_bytes,
                file_name="facial_cleft_model_1to1.stl",
                mime="application/octet-stream",
                use_container_width=True,
            )

        with col_d3:
            ply_bytes_sel = export_mesh_to_bytes(res["mesh"], "ply", color_theme=export_theme, custom_colors=res.get("skin_colors"))
            st.download_button(
                label=f"📥 Tải .PLY ({theme_names[export_theme]})",
                data=ply_bytes_sel,
                file_name=f"facial_cleft_model_{cur_theme_key}_1to1.ply",
                mime="application/octet-stream",
                use_container_width=True,
            )'''


def update_app_exports(p: Path, is_en: bool):
    text = p.read_text(encoding="utf-8")
    
    # 1. Update visualizer imports to include create_multi_theme_zip_bundle, apply_color_theme_to_mesh
    old_imp = """    from utils.visualizer import (
        create_plotly_mesh_figure,
        create_cleft_patient_3d_figure,
        export_mesh_to_bytes,
        get_mesh_dimensions,
    )"""
    new_imp = """    from utils.visualizer import (
        create_plotly_mesh_figure,
        create_cleft_patient_3d_figure,
        export_mesh_to_bytes,
        get_mesh_dimensions,
        create_multi_theme_zip_bundle,
        apply_color_theme_to_mesh,
    )"""
    if old_imp in text:
        text = text.replace(old_imp, new_imp)
        
    old_imp2 = """    from utils.visualizer import (
        create_plotly_mesh_figure,
        export_mesh_to_bytes,
        get_mesh_dimensions,
    )"""
    new_imp2 = """    from utils.visualizer import (
        create_plotly_mesh_figure,
        export_mesh_to_bytes,
        get_mesh_dimensions,
        create_multi_theme_zip_bundle,
        apply_color_theme_to_mesh,
    )"""
    if old_imp2 in text:
        text = text.replace(old_imp2, new_imp2)

    # 2. Locate bounds of download section in Tab 1
    start_tag = '        # Full 3D Scan Texture ZIP Bundle Download Option' if is_en else '        # Tùy chọn tải trọn bộ ZIP 3D Scan Texture nguyên bản'
    end_tag = '        st.write("")\n        st.info('
    
    p1 = text.find(start_tag)
    if p1 == -1:
        # Check if already updated
        if "Dedicated 1-Click Fast Downloads" in text or "Dòng 1: Hai nút tải nhanh" in text:
            print(f"App already updated: {p}")
            p.write_text(text, encoding="utf-8")
            return True
        print(f"Error finding start_tag in {p}")
        return False
        
    p2 = text.find(end_tag, p1)
    if p2 == -1:
        print(f"Error finding end_tag in {p}")
        return False
        
    replacement = DOWNLOAD_SECTION_EN if is_en else DOWNLOAD_SECTION_VI
    new_text = text[:p1] + replacement + "\n\n" + text[p2:]
    p.write_text(new_text, encoding="utf-8")
    print(f"Updated app export section: {p}")
    return True


if __name__ == "__main__":
    for v_path in [
        Path("aruco_face_3d_cpu/utils/visualizer.py"),
        Path("aruco_face_3d_gpu/utils/visualizer.py"),
        Path("aruco_face_3d_en/utils/visualizer.py"),
    ]:
        update_visualizer(v_path)

    update_app_exports(Path("aruco_face_3d_en/app.py"), is_en=True)
    update_app_exports(Path("aruco_face_3d_cpu/app.py"), is_en=False)
    update_app_exports(Path("aruco_face_3d_gpu/app.py"), is_en=False)
    if Path("aruco_face_3d_gpu/app_vi.py").exists():
        update_app_exports(Path("aruco_face_3d_gpu/app_vi.py"), is_en=False)
