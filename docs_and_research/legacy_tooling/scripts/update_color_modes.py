"""
Script to update Plotly 3D visualizer and color display modes across all 3 editions.
Replaces the blurry/unnecessary 'Photorealistic Vertex Colors' as the default mode
with clinically superior and practical modes:
1. 'elevation': Anatomical Z-Elevation Relief Map in 1:1 mm with Turbo color spectrum & mm colorbar.
2. 'clay': Clinical Sculpted Clay (MatCap Phong shading) for pristine geometric inspection.
3. 'curvature': Anatomical Ridge-Valley Curvature highlighting Cupid's bow, philtral columns, and cleft edges.
4. 'heatmap': Reconstruction Confidence Heatmap (20% - 100%).
5. 'skin': Anatomical Soft Tissue.
6. 'monochrome': CAD Neutral Gray.
7. 'texture': Dense Vertex Colors (Reference only, moved to the end).
"""

from pathlib import Path

VISUALIZER_NEW_CODE = '''def create_plotly_mesh_figure(
    mesh: o3d.geometry.TriangleMesh,
    title: str = "Mô Hình 3D Khuôn Mặt — Tỷ Lệ Thực 1:1",
    max_triangles_for_web: int = 40000,
    show_axes: bool = True,
    camera_view: str = "submental",  # "submental", "frontal", "left_profile", "right_profile"
    color_mode: str = "elevation",   # "elevation", "clay", "curvature", "heatmap", "skin", "monochrome", "texture"
    custom_colors: Optional[np.ndarray] = None,
    is_en: bool = False,
) -> go.Figure:
    """
    Chuyển đổi Open3D TriangleMesh thành đối tượng Plotly Figure trực tác WebGL chuẩn y khoa.
    Hỗ trợ các góc chụp lâm sàng (Submental 15°, Frontal, Lateral Profile) và các chế độ hiển thị giải phẫu:
    - elevation: Bản đồ cao độ trục Z (mm) với dải màu quang phổ khoa học và thước đo milimet.
    - clay: Chế độ đất sét điêu khắc giải phẫu (MatCap Phong) sắc nét hình khối, không lóa mắt.
    - curvature: Điêu khắc gờ rãnh giải phẫu (Ridge-Valley) làm rõ viền môi, rãnh nhân trung, bờ khuyết hở.
    - heatmap: Bản đồ nhiệt độ tin cậy tái tạo 3D (Confidence score).
    - skin: Mô mềm giải phẫu tự nhiên ấm áp.
    - monochrome: Xám bạc CAD y tế chuẩn in 3D.
    - texture: Màu đỉnh ảnh thật dày đặc (tham khảo).
    """
    display_mesh = mesh
    if len(mesh.triangles) > max_triangles_for_web:
        display_mesh = mesh.simplify_quadric_decimation(target_number_of_triangles=max_triangles_for_web)
        display_mesh.compute_vertex_normals()

    vertices = np.asarray(display_mesh.vertices)
    triangles = np.asarray(display_mesh.triangles)

    x, y, z = vertices[:, 0], vertices[:, 1], vertices[:, 2]
    i, j, k = triangles[:, 0], triangles[:, 1], triangles[:, 2]

    vertex_colors = None
    mesh_color = None
    intensity_vals = None
    colorscale_vals = None
    cmin_val = 0.0
    cmax_val = 1.0
    show_colorbar = False
    colorbar_dict = None
    hover_text = None
    hover_info = "x+y+z"

    # Cấu hình ánh sáng mặc định
    lighting_config = dict(
        ambient=0.65,
        diffuse=0.90,
        fresnel=0.15,
        specular=0.25,
        roughness=0.50,
    )
    light_pos = dict(x=100, y=200, z=300)

    if color_mode in ["elevation", "depth", "z_elevation"]:
        # 🏔️ Bản đồ Cao độ Lâm sàng theo trục Z (1:1 mm calibrated)
        z_p2 = float(np.percentile(z, 1.5))
        z_p98 = float(np.percentile(z, 98.5))
        if abs(z_p98 - z_p2) < 1e-4:
            z_p98 = z_p2 + 1.0

        intensity_vals = z
        cmin_val = z_p2
        cmax_val = z_p98
        colorscale_vals = "Turbo"
        show_colorbar = True
        title_txt = "<b>Z-Elevation (mm)</b>" if is_en else "<b>Cao độ Z (mm)</b>"
        colorbar_dict = dict(
            title=dict(
                text=title_txt,
                side="top",
                font=dict(size=13, color="#0f172a", family="Inter, sans-serif"),
            ),
            ticksuffix=" mm",
            tickfont=dict(size=11, color="#334155"),
            thickness=18,
            len=0.75,
            x=1.02,
        )
        hover_text = [
            f"X: {vx:.1f} mm | Y: {vy:.1f} mm<br><b>Cao độ Z: {vz:+.1f} mm</b>" if not is_en
            else f"X: {vx:.1f} mm | Y: {vy:.1f} mm<br><b>Z-Elevation: {vz:+.1f} mm</b>"
            for vx, vy, vz in zip(x, y, z)
        ]
        hover_info = "text"
        vertex_colors = None
        mesh_color = None
        lighting_config = dict(
            ambient=0.85,
            diffuse=0.45,
            fresnel=0.08,
            specular=0.20,
            roughness=0.70,
        )
        light_pos = dict(x=0, y=50, z=500)

    elif color_mode in ["clay", "sculpt", "matcap"]:
        # 🗿 Đất sét Điêu khắc Y khoa (Clinical Sculpted Clay)
        mesh_color = "#e2cebe"  # Warm anatomical bone/clay tone
        vertex_colors = None
        lighting_config = dict(
            ambient=0.48,
            diffuse=0.92,
            fresnel=0.25,
            specular=0.48,
            roughness=0.35,
        )
        light_pos = dict(x=120, y=180, z=400)
        hover_text = [
            f"X: {vx:.1f} mm | Y: {vy:.1f} mm | Z: {vz:.1f} mm"
            for vx, vy, vz in zip(x, y, z)
        ]
        hover_info = "text"

    elif color_mode in ["curvature", "ridge"]:
        # 🔬 Điêu khắc Gờ Rãnh Giải phẫu (Curvature & Ridge Relief)
        if not display_mesh.has_vertex_normals() or len(display_mesh.vertex_normals) != len(vertices):
            display_mesh.compute_vertex_normals()
        v_arr = vertices
        n_arr = np.asarray(display_mesh.vertex_normals)
        edges_i = np.concatenate([triangles[:, 0], triangles[:, 1], triangles[:, 2]])
        edges_j = np.concatenate([triangles[:, 1], triangles[:, 2], triangles[:, 0]])
        dot_prods = np.sum(n_arr[edges_i] * n_arr[edges_j], axis=1)
        edge_curv = 1.0 - np.clip(dot_prods, -1.0, 1.0)
        vert_curv = np.zeros(len(v_arr), dtype=float)
        np.add.at(vert_curv, edges_i, edge_curv)
        counts = np.zeros(len(v_arr), dtype=float)
        np.add.at(counts, edges_i, 1.0)
        vert_curv /= np.maximum(counts, 1.0)
        c_p5 = float(np.percentile(vert_curv, 5))
        c_p95 = float(np.percentile(vert_curv, 95))
        vert_curv_norm = np.clip((vert_curv - c_p5) / max(c_p95 - c_p5, 1e-5), 0.0, 1.0)

        intensity_vals = vert_curv_norm
        cmin_val = 0.0
        cmax_val = 1.0
        colorscale_vals = [
            [0.0, "rgb(40, 50, 75)"],    # Xanh xám thẫm - Vùng rãnh / trũng lõm
            [0.35, "rgb(120, 130, 150)"], # Xám trung gian - Diện phẳng
            [0.70, "rgb(210, 200, 185)"], # Ngà sáng - Bờ cong nhẹ
            [1.0, "rgb(245, 158, 11)"],   # Vàng hổ phách - Gờ nổi sắc nét
        ]
        show_colorbar = True
        colorbar_dict = dict(
            title=dict(
                text="<b>Gờ Rãnh (%)</b>" if not is_en else "<b>Curvature (%)</b>",
                side="top",
                font=dict(size=13, color="#0f172a", family="Inter, sans-serif"),
            ),
            tickvals=[0.0, 0.5, 1.0],
            ticktext=["Rãnh trũng", "Bề mặt", "Gờ nổi"] if not is_en else ["Valley", "Surface", "Ridge"],
            tickfont=dict(size=11, color="#334155"),
            thickness=18,
            len=0.75,
            x=1.02,
        )
        hover_text = [
            f"Gờ rãnh giải phẫu: {cv*100:.0f}%" if not is_en else f"Curvature: {cv*100:.0f}%"
            for cv in vert_curv_norm
        ]
        hover_info = "text"
        vertex_colors = None
        mesh_color = None
        lighting_config = dict(
            ambient=0.80,
            diffuse=0.45,
            fresnel=0.10,
            specular=0.25,
            roughness=0.65,
        )
        light_pos = dict(x=0, y=50, z=500)

    elif color_mode == "heatmap":
        # Bản đồ nhiệt độ tin cậy chuẩn y khoa (Confidence Heatmap: Xanh lá = tin cậy, Đỏ = biên viễn)
        if custom_colors is not None and (custom_colors.ndim == 1 or custom_colors.shape[1] == 1):
            conf = np.clip(custom_colors.flatten()[:len(vertices)], 0.0, 1.0)
        else:
            conf = compute_mesh_confidence_scores(display_mesh)

        intensity_vals = conf
        cmin_val = 0.0
        cmax_val = 1.0
        colorscale_vals = [
            [0.0, "rgb(220, 38, 38)"],    # Đỏ rực - Vùng biên viễn ngoại vi
            [0.25, "rgb(234, 88, 12)"],   # Cam
            [0.50, "rgb(234, 179, 8)"],   # Vàng - Vùng má / trán
            [0.75, "rgb(132, 204, 22)"],  # Xanh non
            [1.0, "rgb(22, 163, 74)"],    # Xanh lục đậm - Vùng mổ lõi khe hở môi / vòm mũi
        ]
        show_colorbar = True
        colorbar_dict = dict(
            title=dict(
                text="<b>Độ Tin Cậy (%)</b>" if not is_en else "<b>Confidence (%)</b>",
                side="top",
                font=dict(size=13, color="#0f172a", family="Inter, sans-serif"),
            ),
            tickvals=[0.2, 0.4, 0.6, 0.8, 1.0],
            ticktext=["20% (Biên viễn)", "40%", "60%", "80%", "100% (Vùng mổ lõi)"] if not is_en else ["20% (Peripheral)", "40%", "60%", "80%", "100% (Core Defect)"],
            tickfont=dict(size=11, color="#334155"),
            thickness=18,
            len=0.75,
            x=1.02,
        )
        hover_text = [
            f"Độ tin cậy: {c*100:.1f}%" if not is_en else f"Confidence: {c*100:.1f}%"
            for c in conf
        ]
        hover_info = "text"
        vertex_colors = None
        mesh_color = None
        lighting_config = dict(
            ambient=0.88,
            diffuse=0.35,
            fresnel=0.05,
            specular=0.15,
            roughness=0.80,
        )
        light_pos = dict(x=50, y=100, z=400)

    elif color_mode == "skin":
        mesh_color = "#e0ac69"  # Tone màu mô mềm giải phẫu tự nhiên ấm áp
        vertex_colors = None
        hover_text = [
            f"X: {vx:.1f} mm | Y: {vy:.1f} mm | Z: {vz:.1f} mm"
            for vx, vy, vz in zip(x, y, z)
        ]
        hover_info = "text"

    elif color_mode == "monochrome":
        mesh_color = "#cbd5e1"  # Xám bạc CAD y tế láng mịn
        vertex_colors = None
        hover_text = [
            f"X: {vx:.1f} mm | Y: {vy:.1f} mm | Z: {vz:.1f} mm"
            for vx, vy, vz in zip(x, y, z)
        ]
        hover_info = "text"

    else:  # "texture" - Dense Vertex Colors
        if custom_colors is not None and len(custom_colors) == len(vertices):
            v_cols = custom_colors
        elif display_mesh.has_vertex_colors():
            v_cols = np.asarray(display_mesh.vertex_colors)
        else:
            v_cols = None
            mesh_color = "#e0ac69"

        if v_cols is not None:
            vertex_colors = [
                f"rgb({safe_int_color(c[0])}, {safe_int_color(c[1])}, {safe_int_color(c[2])})"
                for c in v_cols
            ]
        lighting_config = dict(
            ambient=0.95,
            diffuse=0.22,
            fresnel=0.04,
            specular=0.08,
            roughness=0.92,
        )
        light_pos = dict(x=0, y=50, z=500)

    mesh_kwargs = dict(
        x=x,
        y=y,
        z=z,
        i=i,
        j=j,
        k=k,
        vertexcolor=vertex_colors,
        color=mesh_color,
        opacity=1.0,
        lighting=lighting_config,
        lightposition=light_pos,
        name="Mô hình 3D giải phẫu sọ mặt" if not is_en else "3D Craniofacial Model",
        hoverinfo=hover_info,
    )
    if intensity_vals is not None:
        mesh_kwargs["intensity"] = intensity_vals
        mesh_kwargs["colorscale"] = colorscale_vals
        mesh_kwargs["cmin"] = cmin_val
        mesh_kwargs["cmax"] = cmax_val
        mesh_kwargs["showscale"] = show_colorbar
        mesh_kwargs["colorbar"] = colorbar_dict
        if hover_text is not None:
            mesh_kwargs["text"] = hover_text

    mesh_trace = go.Mesh3d(**mesh_kwargs)

    # Cấu hình camera lâm sàng:
    camera_presets = {
        "frontal": dict(eye=dict(x=0.0, y=0.0, z=2.2), up=dict(x=0, y=1, z=0)),
        "submental": dict(eye=dict(x=0.0, y=-1.1, z=1.8), up=dict(x=0, y=1, z=0)),
        "left_profile": dict(eye=dict(x=2.2, y=0.0, z=0.4), up=dict(x=0, y=1, z=0)),
        "right_profile": dict(eye=dict(x=-2.2, y=0.0, z=0.4), up=dict(x=0, y=1, z=0)),
    }
    cam_setting = camera_presets.get(camera_view, camera_presets["submental"])

    fig = go.Figure(data=[mesh_trace])

    fig.update_layout(
        title=dict(
            text=f"<b>{title}</b>",
            font=dict(size=16, color="#0f172a", family="Inter, sans-serif"),
            x=0.5,
            xanchor="center",
        ),
        scene=dict(
            xaxis=dict(title="X (Width - mm)" if is_en else "X (Ngang - mm)", visible=show_axes, backgroundcolor="#f8fafc", gridcolor="#e2e8f0"),
            yaxis=dict(title="Y (Height - mm)" if is_en else "Y (Dọc - mm)", visible=show_axes, backgroundcolor="#f8fafc", gridcolor="#e2e8f0"),
            zaxis=dict(title="Z (Depth - mm)" if is_en else "Z (Độ sâu - mm)", visible=show_axes, backgroundcolor="#f8fafc", gridcolor="#e2e8f0"),
            aspectmode="data",
            camera=cam_setting,
        ),
        margin=dict(l=10, r=10, t=50, b=10),
        paper_bgcolor="#f8fafc",
        height=620,
    )

    return fig'''


def update_visualizer_file(p: Path):
    content = p.read_text(encoding="utf-8")
    start_tag = "def create_plotly_mesh_figure("
    end_tag = "def export_mesh_to_bytes("
    p1 = content.find(start_tag)
    p2 = content.find(end_tag, p1)
    if p1 == -1 or p2 == -1:
        print(f"Error finding bounds in {p}")
        return False
    new_content = content[:p1] + VISUALIZER_NEW_CODE + "\n\n\n" + content[p2:]
    p.write_text(new_content, encoding="utf-8")
    print(f"Updated visualizer: {p}")
    return True


APP_EN_OLD = '''            with col_ctrl2:
                color_choice = st.selectbox(
                    "Color Display Mode:",
                    ["texture", "heatmap", "skin", "monochrome"],
                    format_func=lambda x: {
                        "texture": "📸 Photorealistic Vertex Colors",
                        "heatmap": "🟢🔴 Reconstruction Confidence Heatmap",
                        "skin": "👶 Anatomical Soft Tissue",
                        "monochrome": "⚪ CAD Neutral Gray",
                    }[x],
                )

            custom_cols = res.get("skin_colors") if color_choice == "texture" else None
            f_size = st.session_state.get('cfg_forehead_size_mm', 30.0)
            c_size = st.session_state.get('cfg_cheek_size_mm', 15.0)
            marker_label = f"Forehead {f_size:.0f}mm / Cheek {c_size:.0f}mm"
            fig_3d = create_plotly_mesh_figure(
                res["mesh"],
                title=f"3D Craniofacial Model — 1:1 Metric Standard {marker_label} ({cam_view})",
                max_triangles_for_web=60000,
                camera_view=cam_view,
                color_mode=color_choice,
                custom_colors=custom_cols,
            )'''

APP_EN_NEW = '''            with col_ctrl2:
                color_choice = st.selectbox(
                    "Color Display Mode:",
                    ["elevation", "clay", "curvature", "heatmap", "skin", "monochrome", "texture"],
                    format_func=lambda x: {
                        "elevation": "🏔️ Anatomical Z-Elevation Relief (mm - Quantitative)",
                        "clay": "🗿 Clinical Sculpted Clay (MatCap Phong)",
                        "curvature": "🔬 Anatomical Ridge-Valley Curvature",
                        "heatmap": "🟢🔴 Reconstruction Confidence Heatmap",
                        "skin": "👶 Anatomical Soft Tissue",
                        "monochrome": "⚪ CAD Neutral Gray",
                        "texture": "📸 Dense Vertex Colors (Reference)",
                    }[x],
                )

            custom_cols = res.get("skin_colors") if color_choice == "texture" else None
            f_size = st.session_state.get('cfg_forehead_size_mm', 30.0)
            c_size = st.session_state.get('cfg_cheek_size_mm', 15.0)
            marker_label = f"Forehead {f_size:.0f}mm / Cheek {c_size:.0f}mm"
            fig_3d = create_plotly_mesh_figure(
                res["mesh"],
                title=f"3D Craniofacial Model — 1:1 Metric Standard {marker_label} ({cam_view})",
                max_triangles_for_web=60000,
                camera_view=cam_view,
                color_mode=color_choice,
                custom_colors=custom_cols,
                is_en=True,
            )'''


APP_VI_OLD = '''            with col_ctrl2:
                color_choice = st.selectbox(
                    "Chế độ hiển thị màu:",
                    ["texture", "heatmap", "skin", "monochrome"],
                    format_func=lambda x: {
                        "texture": "📸 Màu đỉnh ảnh thật (Dense Vertex Colors)",
                        "heatmap": "🟢🔴 Bản đồ nhiệt độ tin cậy (Confidence Heatmap)",
                        "skin": "👶 Màu mô mềm giải phẫu (Anatomical Flesh)",
                        "monochrome": "⚪ Đơn sắc CAD/Mesh (CAD Gray)",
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
            )'''

APP_VI_NEW = '''            with col_ctrl2:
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
            )'''


def update_app_file(p: Path, is_en: bool):
    content = p.read_text(encoding="utf-8")
    old_snippet = APP_EN_OLD if is_en else APP_VI_OLD
    new_snippet = APP_EN_NEW if is_en else APP_VI_NEW
    
    if old_snippet in content:
        content = content.replace(old_snippet, new_snippet)
        p.write_text(content, encoding="utf-8")
        print(f"Updated app: {p}")
        return True
    else:
        # Check if already updated
        if new_snippet in content:
            print(f"Already updated: {p}")
            return True
        print(f"Snippet not found in {p}")
        return False


if __name__ == "__main__":
    for v_path in [
        Path("aruco_face_3d_cpu/utils/visualizer.py"),
        Path("aruco_face_3d_gpu/utils/visualizer.py"),
        Path("aruco_face_3d_en/utils/visualizer.py"),
    ]:
        update_visualizer_file(v_path)

    update_app_file(Path("aruco_face_3d_en/app.py"), is_en=True)
    update_app_file(Path("aruco_face_3d_cpu/app.py"), is_en=False)
    update_app_file(Path("aruco_face_3d_gpu/app.py"), is_en=False)
    if Path("aruco_face_3d_gpu/app_vi.py").exists():
        update_app_file(Path("aruco_face_3d_gpu/app_vi.py"), is_en=False)
