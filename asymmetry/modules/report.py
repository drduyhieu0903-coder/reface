"""
PDF report generation (PHẦN 3.3 - "Xuất Báo cáo PDF").

Renders the colored asymmetry mesh from 3 angles (Front, 45° Right,
Submental), a signed-distance histogram, and a clinical summary table,
then assembles everything into a single PDF using ReportLab.
"""

from __future__ import annotations

import io
from datetime import datetime

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import trimesh
from matplotlib.colors import TwoSlopeNorm
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas as pdf_canvas

from . import geometry as geo

# Register a Unicode font with Vietnamese diacritics support
def _register_fonts():
    import os
    font_candidates = [
        # Windows Arial
        ("Arial", "C:\\Windows\\Fonts\\arial.ttf", "Arial-Bold", "C:\\Windows\\Fonts\\arialbd.ttf"),
        # Linux DejaVuSans
        ("DejaVuSans", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "DejaVuSans-Bold", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
        # macOS Arial
        ("Arial", "/Library/Fonts/Arial.ttf", "Arial-Bold", "/Library/Fonts/Arial Bold.ttf"),
        ("Arial", "/System/Library/Fonts/Supplemental/Arial.ttf", "Arial-Bold", "/System/Library/Fonts/Supplemental/Arial Bold.ttf"),
    ]
    
    for name, path, bold_name, bold_path in font_candidates:
        if os.path.exists(path) and os.path.exists(bold_path):
            try:
                pdfmetrics.registerFont(TTFont(name, path))
                pdfmetrics.registerFont(TTFont(bold_name, bold_path))
                return name, bold_name
            except Exception:
                pass
                
    # Fallback to standard Helvetica if nothing else works (accented chars might be missing but won't crash)
    return "Helvetica", "Helvetica-Bold"

FONT, FONT_BOLD = _register_fonts()

# (title, elevation, azimuth) - approximate clinical photo angles in the
# Glabella/Exocanthion-derived coordinate frame (X=left-right, Y=front, Z=up)
REPORT_VIEWS = [
    ("Chính diện (Front)", 0, 90),
    ("Chếch phải 45°", 15, 45),
    ("Nhìn từ dưới cằm (Submental)", -75, 90),
]


def _decimate_for_render(vertices: np.ndarray, faces: np.ndarray, target_faces: int = 8000):
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    if len(mesh.faces) <= target_faces:
        return mesh.vertices, mesh.faces
    proxy = geo.decimate_mesh(mesh, target_vertices=target_faces // 2)
    return proxy.vertices, proxy.faces


def _nearest_color(vertices_full, colors_full, vertices_small):
    from scipy.spatial import cKDTree

    tree = cKDTree(vertices_full)
    _, idx = tree.query(vertices_small, k=1)
    return colors_full[idx]


def render_mesh_view(vertices, faces, vertex_colors, elev, azim, figsize=(4, 4)) -> bytes:
    """Render one static view of the colored mesh, return PNG bytes."""
    # Permute coordinate axes from (X=left-right, Y=up-down, Z=front-back)
    # to Matplotlib's expected (X=left-right, Y=front-back, Z=up-down)
    vertices_plot = vertices[:, [0, 2, 1]]

    fig = plt.figure(figsize=figsize, dpi=130)
    ax = fig.add_subplot(111, projection="3d")

    tri_verts = vertices_plot[faces]
    face_colors = vertex_colors[faces].mean(axis=1) / 255.0

    pc = Poly3DCollection(tri_verts, facecolors=face_colors, linewidths=0)
    ax.add_collection3d(pc)

    max_range = np.ptp(vertices, axis=0).max() / 2.0
    center = vertices.mean(axis=0)
    ax.set_xlim(center[0] - max_range, center[0] + max_range)
    ax.set_ylim(center[1] - max_range, center[1] + max_range)
    ax.set_zlim(center[2] - max_range, center[2] + max_range)
    ax.set_box_aspect([1, 1, 1])
    ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off()
    fig.patch.set_facecolor("#1e1e1e")

    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", facecolor="#1e1e1e")
    plt.close(fig)
    buf.seek(0)
    return buf.read()


def render_histogram(d_values: np.ndarray, threshold: float, vmax: float) -> bytes:
    """Histogram of signed-distance values, bars colored Blue->White->Red."""
    fig, ax = plt.subplots(figsize=(5, 2.6), dpi=130)
    fig.patch.set_facecolor("#1e1e1e")
    ax.set_facecolor("#1e1e1e")

    from . import colormap

    counts, bins, patches = ax.hist(d_values, bins=60, range=(-vmax, vmax))

    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
    cmap = colormap.custom_cmap
    bin_centers = 0.5 * (bins[:-1] + bins[1:])
    for patch, center in zip(patches, bin_centers):
        patch.set_facecolor(cmap(norm(center)))

    ax.axvline(threshold, color="#ffeb3b", linestyle="--", linewidth=1)
    ax.axvline(-threshold, color="#ffeb3b", linestyle="--", linewidth=1)

    ax.set_xlabel("Signed Distance d (mm)", color="white", fontsize=9)
    ax.set_ylabel("Số đỉnh", color="white", fontsize=9)
    ax.tick_params(colors="white", labelsize=8)
    for spine in ax.spines.values():
        spine.set_color("#666666")
    ax.set_title("Phân phối độ lệch bề mặt (Signed Distance)", color="white", fontsize=10)

    buf = io.BytesIO()
    fig.tight_layout()
    fig.savefig(buf, format="png", facecolor="#1e1e1e")
    plt.close(fig)
    buf.seek(0)
    return buf.read()


def build_pdf_report(
    result: "geo.AsymmetryResult",
    landmarks: dict,
    vertex_colors: np.ndarray,
    patient_info: dict,
) -> bytes:
    """Assemble the full PDF report. Returns the PDF as raw bytes."""

    # Downsample for fast rendering, mapping colors via nearest-neighbour
    small_verts, small_faces = _decimate_for_render(result.vertices, result.faces, target_faces=8000)
    small_colors = _nearest_color(result.vertices, vertex_colors, small_verts)

    vmax = max(float(np.max(np.abs(result.d_values))), result.threshold * 1.5, 0.5)

    view_images = [
        render_mesh_view(small_verts, small_faces, small_colors, elev, azim)
        for _, elev, azim in REPORT_VIEWS
    ]
    face_mask = result.extra.get("face_mask") if (hasattr(result, "extra") and result.extra) else None
    if face_mask is not None:
        d_for_hist = result.d_values[face_mask]
    else:
        d_for_hist = result.d_values[result.d_values != 0.0]
    hist_png = render_histogram(d_for_hist, result.threshold, vmax)

    buf = io.BytesIO()
    c = pdf_canvas.Canvas(buf, pagesize=A4)
    width, height = A4
    margin = 15 * mm

    # --- Header ---
    c.setFillColor(colors.HexColor("#2196f3"))
    c.setFont(FONT_BOLD, 18)
    c.drawString(margin, height - margin - 5 * mm, "BÁO CÁO ĐÁNH GIÁ BẤT ĐỐI XỨNG KHUÔN MẶT 3D")

    c.setFillColor(colors.HexColor("#666666"))
    c.setFont(FONT, 9)
    now = datetime.now().strftime("%d/%m/%Y %H:%M")
    c.drawString(margin, height - margin - 11 * mm, f"Ngày xuất báo cáo: {now}")
    if patient_info.get("patient_id"):
        c.drawString(margin, height - margin - 16 * mm, f"Mã hồ sơ bệnh nhân: {patient_info['patient_id']}")

    # --- Warning if ICP fitness < 0.7 ---
    y = height - margin - 22 * mm
    if not result.icp_ok:
        c.setFillColor(colors.HexColor("#ffc107"))
        c.rect(margin, y - 6 * mm, width - 2 * margin, 8 * mm, fill=1, stroke=0)
        c.setFillColor(colors.HexColor("#1e1e1e"))
        c.setFont(FONT_BOLD, 9)
        c.drawString(
            margin + 2 * mm,
            y - 2 * mm,
            "⚠ CẢNH BÁO: Căn chỉnh không chính xác (ICP fitness "
            f"{result.icp_fitness:.2f} < 0.70). Kiểm tra lại điểm mốc hoặc vùng quét bị thiếu.",
        )
        y -= 10 * mm

    # --- 3 view images ---
    img_w = (width - 2 * margin - 2 * 4 * mm) / 3
    img_h = img_w
    y -= img_h + 4 * mm

    from reportlab.lib.utils import ImageReader

    x = margin
    for (title, _e, _a), img_bytes in zip(REPORT_VIEWS, view_images):
        c.drawImage(ImageReader(io.BytesIO(img_bytes)), x, y, width=img_w, height=img_h, preserveAspectRatio=True)
        c.setFillColor(colors.black)
        c.setFont(FONT_BOLD, 8)
        c.drawCentredString(x + img_w / 2, y - 4 * mm, title)
        x += img_w + 4 * mm

    y -= 10 * mm

    # --- Clinical indices ---
    c.setFillColor(colors.HexColor("#2196f3"))
    c.setFont(FONT_BOLD, 13)
    c.drawString(margin, y, "Chỉ số lâm sàng")
    y -= 7 * mm

    c.setFillColor(colors.black)
    c.setFont(FONT_BOLD, 11)
    c.drawString(margin, y, f"FAS (Facial Asymmetry Score): {result.fas:.2f} %")
    c.drawString(margin + 90 * mm, y, f"RMSE: {result.rmse:.3f} mm")
    y -= 6 * mm
    c.setFont(FONT, 9)
    c.drawString(margin, y, f"Ngưỡng lâm sàng: ±{result.threshold:.2f} mm")
    c.drawString(
        margin + 90 * mm, y,
        f"ICP fitness: {result.icp_fitness:.3f}  |  ICP RMSE: {result.icp_rmse:.3f} mm",
    )
    y -= 10 * mm

    # --- Histogram ---
    hist_w = width - 2 * margin
    hist_h = hist_w * (2.6 / 5.0)
    c.drawImage(ImageReader(io.BytesIO(hist_png)), margin, y - hist_h, width=hist_w, height=hist_h)
    y -= hist_h + 8 * mm

    # --- Landmarks table ---
    c.setFillColor(colors.HexColor("#2196f3"))
    c.setFont(FONT_BOLD, 13)
    c.drawString(margin, y, "Điểm mốc giải phẫu (Landmarks)")
    y -= 6 * mm

    c.setFont(FONT, 8)
    c.setFillColor(colors.black)
    col_x = [margin, margin + 55 * mm, margin + 80 * mm, margin + 105 * mm, margin + 130 * mm]
    headers = ["Landmark", "X (mm)", "Y (mm)", "Z (mm)", ""]
    c.setFont(FONT_BOLD, 8)
    for cx, h in zip(col_x, headers):
        c.drawString(cx, y, h)
    y -= 4.5 * mm
    c.setFont(FONT, 8)
    for name in geo.LANDMARK_NAMES:
        pt = landmarks.get(name)
        if pt is None:
            continue
        c.drawString(col_x[0], y, name)
        c.drawString(col_x[1], y, f"{pt[0]:.1f}")
        c.drawString(col_x[2], y, f"{pt[1]:.1f}")
        c.drawString(col_x[3], y, f"{pt[2]:.1f}")
        y -= 4.5 * mm

    # --- Footer ---
    c.setFillColor(colors.HexColor("#999999"))
    c.setFont(FONT, 7)
    c.drawString(margin, 10 * mm, "Hệ thống Đánh giá Bất đối xứng Khuôn mặt 3D - MVP 1.2 (DMFR Q1-Optimized Protocol v3.0)")

    c.showPage()
    c.save()
    buf.seek(0)
    return buf.read()
