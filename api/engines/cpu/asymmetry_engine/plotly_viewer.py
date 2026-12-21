"""High-Speed Plotly 3D WebGL Asymmetry Heatmap Viewer.

Cung cấp khả năng trực quan hóa tương tác 3D WebGL 100% offline trên CPU,
không phụ thuộc internet hay CDN, kháng hoàn toàn lỗi WebGL.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import open3d as o3d
import plotly.graph_objects as go
from scipy.spatial import cKDTree

from .colormap import custom_cmap, magnitude_cmap


def create_asymmetry_plotly_figure(
    result,
    color_mode: str = "signed",  # "signed", "magnitude", "delta_x", "delta_y", "delta_z"
    vmax: Optional[float] = None,
    max_triangles_for_web: int = 35_000,
    show_msp_plane: bool = True,
    show_landmarks: bool = True,
    camera_view: str = "frontal",  # "frontal", "submental", "right_45", "left_45"
    geodesic_path: Optional[np.ndarray] = None,
    geodesic_length_mm: Optional[float] = None,
) -> go.Figure:
    """
    Tạo đối tượng Plotly 3D Figure hiển thị bản đồ nhiệt độ bất đối xứng sọ mặt:
      - Đỉnh và tam giác từ AsymmetryResult (đã chuẩn hóa hệ tọa độ MSP).
      - Màu sắc ánh xạ từ Signed Distance Field d (mm) hoặc Vector 3 trục (ΔX, ΔY, ΔZ).
      - Mặt phẳng đối xứng Mid-Sagittal Plane (X = 0) bán trong suốt.
      - Đường cong đo trắc địa Geodesic Distance trên bề mặt da.
    """
    vertices = np.asarray(result.vertices)
    faces = np.asarray(result.faces)
    d_values = np.asarray(result.d_values)
    d_vectors = np.asarray(result.d_vectors) if hasattr(result, "d_vectors") and result.d_vectors is not None else None

    # Đơn giản hóa lưới nếu số tam giác quá lớn để cuộn xoay mượt mà 60fps trên CPU
    if len(faces) > max_triangles_for_web:
        o3d_m = o3d.geometry.TriangleMesh()
        o3d_m.vertices = o3d.utility.Vector3dVector(vertices)
        o3d_m.triangles = o3d.utility.Vector3iVector(faces)
        simplified = o3d_m.simplify_quadric_decimation(target_number_of_triangles=max_triangles_for_web)
        simplified.compute_vertex_normals()

        disp_verts = np.asarray(simplified.vertices)
        disp_faces = np.asarray(simplified.triangles)

        # Ánh xạ d_values và d_vectors sang lưới thu gọn bằng KDTree
        tree = cKDTree(vertices)
        _, idx = tree.query(disp_verts, k=1)
        disp_d = d_values[idx]
        disp_vecs = d_vectors[idx] if d_vectors is not None else None
    else:
        disp_verts = vertices
        disp_faces = faces
        disp_d = d_values
        disp_vecs = d_vectors

    # Tính vmax tự động nếu chưa có
    face_mask = result.extra.get("face_mask") if hasattr(result, "extra") and result.extra else None
    if vmax is None or vmax <= 0.0:
        if face_mask is not None and len(d_values[face_mask]) > 0:
            vmax = float(np.percentile(np.abs(d_values[face_mask]), 95))
        else:
            vmax = float(np.percentile(np.abs(d_values), 95))
        vmax = max(vmax, result.threshold * 1.5, 0.5)

    x, y, z = disp_verts[:, 0], disp_verts[:, 1], disp_verts[:, 2]
    i, j, k = disp_faces[:, 0], disp_faces[:, 1], disp_faces[:, 2]

    # Cấu hình Colormap & Colorbar
    if color_mode == "signed":
        # Blue (-vmax: Lõm) -> White (0: Đối xứng) -> Red (+vmax: Lồi)
        colorscale = [
            [0.0, "rgb(0, 0, 255)"],       # Blue
            [0.25, "rgb(0, 220, 255)"],   # Cyan
            [0.50, "rgb(240, 240, 245)"], # Off-white / Light-gray
            [0.75, "rgb(255, 200, 0)"],   # Yellow
            [1.0, "rgb(255, 0, 0)"],       # Red
        ]
        intensity = np.clip(disp_d, -vmax, vmax)
        cmin = -vmax
        cmax = vmax
        cb_title = "<b>Signed Deviation (mm)</b>"
        cb_ticks = [-vmax, -round(vmax / 2, 1), 0.0, round(vmax / 2, 1), vmax]
        cb_text = [f"-{vmax:.1f} (Concave)", f"-{vmax/2:.1f}", "0 (Symmetric)", f"+{vmax/2:.1f}", f"+{vmax:.1f} (Convex)"]
        hover = [
            f"Deviation d: {d:+.2f} mm<br>X Axis (Transverse): {vx:.1f} mm<br>Y Axis (Vertical): {vy:.1f} mm<br>Z Axis (Depth): {vz:.1f} mm"
            for d, vx, vy, vz in zip(disp_d, x, y, z)
        ]
    elif color_mode == "delta_x":
        val_x = disp_vecs[:, 0] if disp_vecs is not None else disp_d
        colorscale = [
            [0.0, "rgb(59, 130, 246)"],    # Blue (Trái)
            [0.5, "rgb(240, 240, 245)"],  # Aligned
            [1.0, "rgb(239, 68, 68)"],    # Red (Phải)
        ]
        intensity = np.clip(val_x, -vmax, vmax)
        cmin = -vmax
        cmax = vmax
        cb_title = "<b>Transverse Shift ΔX (mm)</b>"
        cb_ticks = [-vmax, 0.0, vmax]
        cb_text = [f"-{vmax:.1f} (Left)", "0 (Centered)", f"+{vmax:.1f} (Right)"]
        hover = [
            f"ΔX: {vx_d:+.2f} mm<br>Coords: [{vx:.1f}, {vy:.1f}, {vz:.1f}] mm"
            for vx_d, vx, vy, vz in zip(intensity, x, y, z)
        ]
    elif color_mode == "delta_y":
        val_y = disp_vecs[:, 1] if disp_vecs is not None else disp_d
        colorscale = [
            [0.0, "rgb(16, 185, 129)"],   # Green (Dưới)
            [0.5, "rgb(240, 240, 245)"],  # Aligned
            [1.0, "rgb(245, 158, 11)"],   # Amber (Trên)
        ]
        intensity = np.clip(val_y, -vmax, vmax)
        cmin = -vmax
        cmax = vmax
        cb_title = "<b>Vertical Shift ΔY (mm)</b>"
        cb_ticks = [-vmax, 0.0, vmax]
        cb_text = [f"-{vmax:.1f} (Inferior)", "0 (Aligned)", f"+{vmax:.1f} (Superior)"]
        hover = [
            f"ΔY: {vy_d:+.2f} mm<br>Coords: [{vx:.1f}, {vy:.1f}, {vz:.1f}] mm"
            for vy_d, vx, vy, vz in zip(intensity, x, y, z)
        ]
    elif color_mode == "delta_z":
        val_z = disp_vecs[:, 2] if disp_vecs is not None else disp_d
        colorscale = [
            [0.0, "rgb(99, 102, 241)"],   # Indigo (Sau/Lõm)
            [0.5, "rgb(240, 240, 245)"],  # Aligned
            [1.0, "rgb(236, 72, 153)"],   # Pink (Trước/Lồi)
        ]
        intensity = np.clip(val_z, -vmax, vmax)
        cmin = -vmax
        cmax = vmax
        cb_title = "<b>Anteroposterior Shift ΔZ (mm)</b>"
        cb_ticks = [-vmax, 0.0, vmax]
        cb_text = [f"-{vmax:.1f} (Retrusive)", "0 (Aligned)", f"+{vmax:.1f} (Protrusive)"]
        hover = [
            f"ΔZ: {vz_d:+.2f} mm<br>Coords: [{vx:.1f}, {vy:.1f}, {vz:.1f}] mm"
            for vz_d, vx, vy, vz in zip(intensity, x, y, z)
        ]
    else:  # magnitude |d|
        # Dark Navy (0: Đối xứng) -> SkyBlue -> Orange -> Red (vmax: Bất đối xứng nặng)
        colorscale = [
            [0.0, "rgb(0, 0, 128)"],      # Navy
            [0.25, "rgb(0, 120, 220)"],   # Blue
            [0.50, "rgb(0, 200, 255)"],   # SkyBlue
            [0.75, "rgb(255, 140, 0)"],   # Orange
            [1.0, "rgb(255, 0, 0)"],       # Red
        ]
        intensity = np.clip(np.abs(disp_d), 0.0, vmax)
        cmin = 0.0
        cmax = vmax
        cb_title = "<b>Absolute Deviation |d| (mm)</b>"
        cb_ticks = [0.0, round(vmax * 0.25, 1), round(vmax * 0.5, 1), round(vmax * 0.75, 1), vmax]
        cb_text = ["0 (Symmetric)", f"{vmax*0.25:.1f}", f"{vmax*0.5:.1f}", f"{vmax*0.75:.1f}", f"{vmax:.1f} (Max Asymmetry)"]
        hover = [
            f"Absolute Deviation |d|: {abs(d):.2f} mm<br>X Axis (Transverse): {vx:.1f} mm<br>Y Axis (Vertical): {vy:.1f} mm<br>Z Axis (Depth): {vz:.1f} mm"
            for d, vx, vy, vz in zip(disp_d, x, y, z)
        ]

    fig = go.Figure()

    # Trace 1: Lưới 3D Heatmap
    fig.add_trace(
        go.Mesh3d(
            x=x, y=y, z=z,
            i=i, j=j, k=k,
            intensity=intensity,
            colorscale=colorscale,
            cmin=cmin,
            cmax=cmax,
            showscale=True,
            colorbar=dict(
                title=dict(
                    text=cb_title,
                    side="top",
                    font=dict(size=12, color="#00c2ff", family="Space Grotesk, sans-serif"),
                ),
                tickvals=cb_ticks,
                ticktext=cb_text,
                tickfont=dict(size=10, color="#cbd5e1"),
                thickness=18,
                len=0.75,
                x=1.02,
                bgcolor="rgba(6, 12, 20, 0.75)",
                bordercolor="rgba(0, 194, 255, 0.2)",
                borderwidth=1,
            ),
            hoverinfo="text",
            hovertext=hover,
            lighting=dict(
                ambient=0.82,
                diffuse=0.45,
                fresnel=0.08,
                specular=0.20,
                roughness=0.70,
            ),
            lightposition=dict(x=0, y=100, z=500),
            name="Lưới sọ mặt Heatmap",
        )
    )

    # Trace 2: Mặt phẳng đối xứng Mid-Sagittal Plane (X = 0)
    if show_msp_plane:
        y_min, y_max = float(y.min()) - 10.0, float(y.max()) + 10.0
        z_min, z_max = float(z.min()) - 10.0, float(z.max()) + 10.0
        px = [0.0, 0.0, 0.0, 0.0]
        py = [y_min, y_max, y_max, y_min]
        pz = [z_min, z_min, z_max, z_max]
        fig.add_trace(
            go.Mesh3d(
                x=px, y=py, z=pz,
                i=[0, 0], j=[1, 2], k=[2, 3],
                color="rgba(0, 194, 255, 0.18)",
                opacity=0.35,
                hoverinfo="text",
                hovertext=["Mid-Sagittal Symmetry Plane (MSP X=0)"] * 4,
                name="MSP (X = 0)",
            )
        )

    # Trace 3: Các mốc giải phẫu đã biến đổi vào hệ tọa độ sọ mặt
    if show_landmarks and "landmarks_t" in result.extra:
        lm_t = result.extra["landmarks_t"]
        lm_x, lm_y, lm_z, lm_names = [], [], [], []
        for name, pt in lm_t.items():
            if pt is not None and len(pt) >= 3:
                lm_x.append(float(pt[0]))
                lm_y.append(float(pt[1]))
                lm_z.append(float(pt[2]))
                lm_names.append(f"<b>{name}</b><br>Coords: [{pt[0]:.1f}, {pt[1]:.1f}, {pt[2]:.1f}] mm")

        if lm_x:
            fig.add_trace(
                go.Scatter3d(
                    x=lm_x, y=lm_y, z=lm_z,
                    mode="markers+text",
                    marker=dict(
                        size=6,
                        color="#ffeb3b",
                        line=dict(color="#000000", width=1.5),
                        symbol="circle",
                    ),
                    text=[n.split("<br>")[0] for n in lm_names],
                    textposition="top center",
                    textfont=dict(size=10, color="#ffffff"),
                    hoverinfo="text",
                    hovertext=lm_names,
                    name="Anatomical Landmarks",
                )
            )

    # Trace 4: Đường cong trắc địa (Geodesic Distance Path) bám mặt cong sọ mặt
    if geodesic_path is not None and len(geodesic_path) > 1:
        gp = np.asarray(geodesic_path)
        g_len_str = f" ({geodesic_length_mm:.2f} mm)" if geodesic_length_mm is not None else ""
        hover_notes = [f"Điểm xuất phát: [{gp[0, 0]:.1f}, {gp[0, 1]:.1f}, {gp[0, 2]:.1f}] mm"]
        for idx in range(1, len(gp) - 1):
            hover_notes.append(f"Điểm trắc địa #{idx}: [{gp[idx, 0]:.1f}, {gp[idx, 1]:.1f}, {gp[idx, 2]:.1f}] mm")
        hover_notes.append(f"Điểm đích: [{gp[-1, 0]:.1f}, {gp[-1, 1]:.1f}, {gp[-1, 2]:.1f}] mm<br>Tổng chiều dài cong: {geodesic_length_mm:.2f} mm" if geodesic_length_mm else "Điểm đích")

        marker_sizes = [8] + [2] * (len(gp) - 2) + [8]
        marker_colors = ["#10b981"] + ["#00f2fe"] * (len(gp) - 2) + ["#ef4444"]

        fig.add_trace(
            go.Scatter3d(
                x=gp[:, 0], y=gp[:, 1], z=gp[:, 2],
                mode="lines+markers",
                line=dict(color="#00f2fe", width=6),
                marker=dict(size=marker_sizes, color=marker_colors),
                hoverinfo="text",
                hovertext=hover_notes,
                name=f"Khoảng cách trắc địa{g_len_str}",
            )
        )

    # Góc nhìn Camera lâm sàng
    camera_configs = {
        "frontal": dict(
            eye=dict(x=0.0, y=0.0, z=2.05),
            up=dict(x=0.0, y=1.0, z=0.0),
            center=dict(x=0.0, y=0.0, z=0.0),
        ),
        "submental": dict(
            eye=dict(x=0.0, y=-1.75, z=1.0),
            up=dict(x=0.0, y=0.5, z=0.86),
            center=dict(x=0.0, y=0.0, z=0.0),
        ),
        "right_45": dict(
            eye=dict(x=1.45, y=0.1, z=1.45),
            up=dict(x=0.0, y=1.0, z=0.0),
            center=dict(x=0.0, y=0.0, z=0.0),
        ),
        "left_45": dict(
            eye=dict(x=-1.45, y=0.1, z=1.45),
            up=dict(x=0.0, y=1.0, z=0.0),
            center=dict(x=0.0, y=0.0, z=0.0),
        ),
    }
    active_cam = camera_configs.get(camera_view, camera_configs["frontal"])

    fig.update_layout(
        paper_bgcolor="#060c14",
        plot_bgcolor="#060c14",
        margin=dict(l=0, r=0, t=25, b=0),
        scene=dict(
            xaxis=dict(
                title="X (Trái ↔ Phải mm)",
                backgroundcolor="#060c14",
                gridcolor="rgba(255, 255, 255, 0.08)",
                color="#94a3b8",
                showbackground=True,
            ),
            yaxis=dict(
                title="Y (Dưới ↔ Trên mm)",
                backgroundcolor="#060c14",
                gridcolor="rgba(255, 255, 255, 0.08)",
                color="#94a3b8",
                showbackground=True,
            ),
            zaxis=dict(
                title="Z (Sau ↔ Trước mm)",
                backgroundcolor="#060c14",
                gridcolor="rgba(255, 255, 255, 0.08)",
                color="#94a3b8",
                showbackground=True,
            ),
            aspectmode="data",
            camera=active_cam,
        ),
        legend=dict(
            font=dict(color="#cbd5e1", size=10),
            bgcolor="rgba(6, 12, 20, 0.8)",
            bordercolor="rgba(0, 194, 255, 0.2)",
            borderwidth=1,
            x=0.02,
            y=0.98,
        ),
    )

    return fig


def create_cross_sectional_contours_figure(
    vertices_mm: Union[np.ndarray, Any] = None,
    mirrored_vertices_mm: Optional[np.ndarray] = None,
    level: str = "pronasale",  # "pronasale", "philtrum", "zygoma"
    slice_thickness_mm: float = 2.0,
    custom_y_mm: Optional[float] = None,
    result: Optional[Any] = None,
    landmarks: Optional[dict] = None,
    slice_level: Optional[str] = None,
) -> go.Figure:
    """
    Tạo đồ thị mặt cắt ngang 2D đối chiếu (2D Cross-Sectional Axial Contours)
    giữa đường cong giải phẫu thực tế của bệnh nhân và đường cong lật gương lý tưởng:
      - 3 mặt phẳng giải phẫu cắt ngang tiêu chuẩn:
        1. 'pronasale': Chân cánh mũi - Đỉnh mũi (Prn level)
        2. 'philtrum': Nhân trung - Môi trên (Sn - Ls level)
        3. 'zygoma': Gò má / Khớp cắn / Góc hàm (Zygoma / Mandible level)
      - Vẽ đường cong thực tế (Solid line, Cyan) chồng lên đường cong lật gương lý tưởng (Dashed line, Amber).
      - Tính khoảng cách sai lệch milimet (+ / - mm) giúp bác sĩ/kỹ thuật viên NAM biết chính xác vị trí cần mài hoặc đắp.
    """
    if result is not None:
        if hasattr(result, "vertices"):
            verts = np.asarray(result.vertices, dtype=np.float64)
        else:
            verts = np.asarray(result.get("vertices", []), dtype=np.float64)
        if mirrored_vertices_mm is None and hasattr(result, "extra") and "pts_mirror" in result.extra:
            mirrored_vertices_mm = result.extra["pts_mirror"]
    elif hasattr(vertices_mm, "vertices"):
        verts = np.asarray(vertices_mm.vertices, dtype=np.float64)
        if mirrored_vertices_mm is None and hasattr(vertices_mm, "extra") and "pts_mirror" in vertices_mm.extra:
            mirrored_vertices_mm = vertices_mm.extra["pts_mirror"]
    else:
        verts = np.asarray(vertices_mm, dtype=np.float64)

    if slice_level:
        level = slice_level

    y_vals = verts[:, 1]
    y_min, y_max = float(np.min(y_vals)), float(np.max(y_vals))
    span_y = max(10.0, y_max - y_min)

    if custom_y_mm is not None:
        y_slice = float(custom_y_mm)
        level_title = f"Mặt cắt ngang tự chọn (Y = {y_slice:.1f} mm)"
    elif level == "pronasale":
        if landmarks and "Pronasale" in landmarks and landmarks["Pronasale"] is not None:
            y_slice = float(landmarks["Pronasale"][1])
        elif len(verts) >= 478:
            y_slice = float(verts[4, 1])
        else:
            y_slice = float(y_min + 0.55 * span_y)
        level_title = "Mặt cắt ngang Chân cánh mũi - Đỉnh chóp mũi (Pronasale Level)"
    elif level == "philtrum":
        if landmarks and "Subnasale" in landmarks and landmarks["Subnasale"] is not None:
            y_slice = float(landmarks["Subnasale"][1])
        elif len(verts) >= 478:
            y_slice = float(verts[0, 1])
        else:
            y_slice = float(y_min + 0.42 * span_y)
        level_title = "Mặt cắt ngang Nhân trung - Môi trên (Philtrum / Upper Lip Level)"
    else:  # "zygoma"
        if len(verts) >= 478:
            y_slice = float(verts[234, 1])
        else:
            y_slice = float(y_min + 0.65 * span_y)
        level_title = "Mặt cắt ngang Gò má - Góc hàm (Zygomatic / Mandibular Level)"

    # Lấy các điểm nằm trong lát cắt dày slice_thickness_mm
    mask_act = np.abs(verts[:, 1] - y_slice) <= slice_thickness_mm
    if np.sum(mask_act) < 15:
        mask_act = np.abs(verts[:, 1] - y_slice) <= (slice_thickness_mm * 2.5)

    pts_act = verts[mask_act]
    if len(pts_act) == 0:
        pts_act = verts[:10]

    # Nhóm và làm mịn theo trục X (binned median/mean để tạo đường cong liên tục 2D)
    x_act_raw = pts_act[:, 0]
    z_act_raw = pts_act[:, 2]

    # Tạo lưới X đều từ -70mm đến +70mm
    x_grid = np.linspace(max(-75.0, float(np.min(x_act_raw))), min(75.0, float(np.max(x_act_raw))), 120)
    z_act_binned = []
    x_valid = []

    for x_c in x_grid:
        near = np.abs(x_act_raw - x_c) <= 2.5
        if np.any(near):
            z_act_binned.append(float(np.median(z_act_raw[near])))
            x_valid.append(x_c)

    x_curve = np.array(x_valid)
    z_actual = np.array(z_act_binned)

    # Lấy đường cong lật gương (Mirrored Contour)
    if mirrored_vertices_mm is not None:
        m_verts = np.asarray(mirrored_vertices_mm, dtype=np.float64)
        mask_mirr = np.abs(m_verts[:, 1] - y_slice) <= slice_thickness_mm
        if np.sum(mask_mirr) < 15:
            mask_mirr = np.abs(m_verts[:, 1] - y_slice) <= (slice_thickness_mm * 2.5)
        pts_m = m_verts[mask_mirr]
        z_mirr_binned = []
        for x_c in x_curve:
            near_m = np.abs(pts_m[:, 0] - x_c) <= 2.5
            if np.any(near_m):
                z_mirr_binned.append(float(np.median(pts_m[:, 2][near_m])))
            else:
                z_mirr_binned.append(float(np.interp(x_c, pts_m[:, 0], pts_m[:, 2], left=z_actual[0], right=z_actual[-1])))
        z_mirror = np.array(z_mirr_binned)
    else:
        # Lật ngược đối xứng qua trục X=0
        z_mirror = np.interp(x_curve, -x_curve[::-1], z_actual[::-1])

    discrepancy_mm = z_actual - z_mirror
    max_disc = float(np.max(np.abs(discrepancy_mm))) if len(discrepancy_mm) > 0 else 0.0

    fig = go.Figure()

    # 1. Đường cong thực tế bệnh nhân (Solid Cyan)
    fig.add_trace(go.Scatter(
        x=x_curve,
        y=z_actual,
        mode="lines",
        name="Đường cong thực tế bệnh nhân",
        line=dict(color="#00e5ff", width=3.5),
        hoverinfo="text",
        text=[f"X: {x:.1f} mm | Z thực: {z:.1f} mm | Lệch: {d:+.2f} mm" for x, z, d in zip(x_curve, z_actual, discrepancy_mm)],
    ))

    # 2. Đường cong đối xứng chuẩn (Dashed Amber)
    fig.add_trace(go.Scatter(
        x=x_curve,
        y=z_mirror,
        mode="lines",
        name="Đường cong lật gương lý tưởng (Chuẩn đối xứng)",
        line=dict(color="#f59e0b", width=2.5, dash="dash"),
        hoverinfo="text",
        text=[f"X: {x:.1f} mm | Z chuẩn: {z:.1f} mm" for x, z in zip(x_curve, z_mirror)],
    ))

    # 3. Điểm mốc sai lệch cực trị (NAM Grinding / Adding targets)
    if len(x_curve) > 10:
        max_pos_idx = int(np.argmax(discrepancy_mm))
        max_neg_idx = int(np.argmin(discrepancy_mm))
        ann_pts_x = [x_curve[max_pos_idx], x_curve[max_neg_idx]]
        ann_pts_z = [z_actual[max_pos_idx], z_actual[max_neg_idx]]
        ann_texts = [
            f"Vùng lồi +{discrepancy_mm[max_pos_idx]:.1f} mm (Cần mài bớt)",
            f"Vùng lõm {discrepancy_mm[max_neg_idx]:.1f} mm (Cần đắp thêm)",
        ]
        ann_colors = ["#ef4444", "#3b82f6"]

        fig.add_trace(go.Scatter(
            x=ann_pts_x,
            y=ann_pts_z,
            mode="markers+text",
            name="Vị trí can thiệp NAM mục tiêu",
            marker=dict(size=10, color=ann_colors, symbol="diamond", line=dict(color="#ffffff", width=1.5)),
            text=ann_texts,
            textposition=["top center", "bottom center"],
            textfont=dict(size=10, color="#ffffff"),
        ))

    # Mặt phẳng đứng dọc giữa Mid-Sagittal Line (X = 0)
    z_all = np.concatenate([z_actual, z_mirror])
    z_bot = float(np.min(z_all) - 5.0)
    z_top = float(np.max(z_all) + 8.0)

    fig.add_shape(
        type="line",
        x0=0.0, y0=z_bot, x1=0.0, y1=z_top,
        line=dict(color="rgba(255, 255, 255, 0.35)", width=1.5, dash="dot"),
    )
    fig.add_annotation(
        x=0.0, y=z_top,
        text="MSP (X = 0)",
        showarrow=False,
        font=dict(size=10, color="#94a3b8"),
        yshift=10,
    )

    fig.update_layout(
        title=dict(
            text=f"<b>{level_title}</b> (Độ lệch cực đại: <b>{max_disc:.2f} mm</b>)",
            font=dict(size=13, color="#38bdf8"),
        ),
        paper_bgcolor="#060c14",
        plot_bgcolor="#0b1320",
        margin=dict(l=50, r=30, t=55, b=45),
        xaxis=dict(
            title="Trục Ngang X (Phải ↔ Trái mm) — Nhìn từ trên xuống (Axial View)",
            color="#94a3b8",
            gridcolor="rgba(255, 255, 255, 0.08)",
            zerolinecolor="rgba(255, 255, 255, 0.3)",
            scaleanchor="y",
            scaleratio=1.0,
        ),
        yaxis=dict(
            title="Chiều sâu Z (Sau ↔ Trước mm)",
            color="#94a3b8",
            gridcolor="rgba(255, 255, 255, 0.08)",
            zerolinecolor="rgba(255, 255, 255, 0.3)",
        ),
        legend=dict(
            font=dict(color="#cbd5e1", size=10),
            bgcolor="rgba(6, 12, 20, 0.85)",
            bordercolor="rgba(0, 194, 255, 0.2)",
            borderwidth=1,
            x=0.02,
            y=0.05,
        ),
        height=420,
    )

    return fig

