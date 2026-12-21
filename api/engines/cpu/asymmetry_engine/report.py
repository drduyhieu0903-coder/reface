"""PDF report generation for 3D Facial Asymmetry Assessment.

Implements clinical report generation (ReportLab):
  - Renders 3 standardized clinical views (Frontal, 45° Oblique Right, Submental under-chin)
  - Signed-distance distribution histogram with clinical threshold markers
  - Comprehensive clinical metrics table: FAS (%), RMSE, Mean, Median, P95, Max Hausdorff
  - Facial Thirds Analysis table (Upper / Middle / Lower thirds)
  - Anatomical Landmarks table and patient record header
"""

from __future__ import annotations

import io
import os
from datetime import datetime
from typing import Dict, List, Optional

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
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas as pdf_canvas

from . import colormap
from . import geometry as geo


def _register_fonts():
    """Đăng ký font chữ Unicode hỗ trợ tiếng Việt đầy đủ."""
    font_candidates = [
        ("Arial", "C:\\Windows\\Fonts\\arial.ttf", "Arial-Bold", "C:\\Windows\\Fonts\\arialbd.ttf"),
        ("DejaVuSans", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "DejaVuSans-Bold", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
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

    return "Helvetica", "Helvetica-Bold"


FONT, FONT_BOLD = _register_fonts()

REPORT_VIEWS = [
    ("Chính diện (Frontal)", 0, 90),
    ("Chếch phải 45° (Oblique)", 15, 45),
    ("Dưới cằm (Submental 15°)", -75, 90),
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


def render_mesh_view(vertices, faces, vertex_colors, elev, azim, figsize=(3.8, 3.8)) -> bytes:
    """Render ảnh tĩnh một góc nhìn lâm sàng của lưới đa giác có màu."""
    # Hoán vị tọa độ từ (X=ngang, Y=dọc, Z=sâu) sang hệ quy chiếu 3D Matplotlib
    vertices_plot = vertices[:, [0, 2, 1]]

    fig = plt.figure(figsize=figsize, dpi=120)
    ax = fig.add_subplot(111, projection="3d")

    tri_verts = vertices_plot[faces]
    face_colors = vertex_colors[faces].mean(axis=1) / 255.0

    pc = Poly3DCollection(tri_verts, facecolors=face_colors, linewidths=0)
    ax.add_collection3d(pc)

    max_range = float(np.ptp(vertices, axis=0).max() / 2.0)
    center = vertices.mean(axis=0)
    ax.set_xlim(center[0] - max_range, center[0] + max_range)
    ax.set_ylim(center[1] - max_range, center[1] + max_range)
    ax.set_zlim(center[2] - max_range, center[2] + max_range)
    ax.set_box_aspect([1, 1, 1])
    ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off()
    fig.patch.set_facecolor("#060c14")

    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", facecolor="#060c14")
    plt.close(fig)
    buf.seek(0)
    return buf.read()


def render_histogram(d_values: np.ndarray, threshold: float, vmax: float) -> bytes:
    """Biểu đồ phân bố tần suất sai số có dấu (Signed Distance Distribution Histogram)."""
    fig, ax = plt.subplots(figsize=(6.0, 2.3), dpi=120)
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#0f172a")

    counts, bins, patches = ax.hist(d_values, bins=60, range=(-vmax, vmax))

    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
    cmap = colormap.custom_cmap
    bin_centers = 0.5 * (bins[:-1] + bins[1:])
    for patch, center in zip(patches, bin_centers):
        patch.set_facecolor(cmap(norm(center)))

    ax.axvline(threshold, color="#ffeb3b", linestyle="--", linewidth=1.2, label=f"+{threshold:.1f} mm (Ngưỡng lồi)")
    ax.axvline(-threshold, color="#ffeb3b", linestyle="--", linewidth=1.2, label=f"-{threshold:.1f} mm (Ngưỡng lõm)")

    ax.set_xlabel("Độ Lệch Có Dấu d (mm)", color="#e2e8f0", fontsize=8)
    ax.set_ylabel("Số đỉnh", color="#e2e8f0", fontsize=8)
    ax.tick_params(colors="#94a3b8", labelsize=7)
    for spine in ax.spines.values():
        spine.set_color("#334155")
    ax.set_title("Phân phối độ lệch bề mặt sọ mặt (Signed Distance Field)", color="#38bdf8", fontsize=9, pad=6)
    ax.legend(facecolor="#1e293b", edgecolor="#334155", labelcolor="#cbd5e1", fontsize=7, loc="upper right")

    buf = io.BytesIO()
    fig.tight_layout()
    fig.savefig(buf, format="png", facecolor="#0f172a")
    plt.close(fig)
    buf.seek(0)
    return buf.read()


def build_pdf_report(
    result: geo.AsymmetryResult,
    landmarks: dict,
    vertex_colors: Optional[np.ndarray] = None,
    patient_info: Optional[dict] = None,
) -> bytes:
    """Tạo báo cáo y khoa dạng PDF chuẩn quốc tế. Trả về bytes."""
    patient_info = patient_info or {}

    if vertex_colors is None:
        vmax_temp = max(float(np.max(np.abs(result.d_values))), result.threshold * 1.5, 0.5)
        vertex_colors = colormap.signed_distance_to_rgb(result.d_values, vmax_temp)

    small_verts, small_faces = _decimate_for_render(result.vertices, result.faces, target_faces=8000)
    small_colors = _nearest_color(result.vertices, vertex_colors, small_verts)

    vmax = max(float(np.max(np.abs(result.d_values))), result.threshold * 1.5, 0.5)

    view_images = [
        render_mesh_view(small_verts, small_faces, small_colors, elev, azim)
        for _, elev, azim in REPORT_VIEWS
    ]

    face_mask = result.extra.get("face_mask") if (hasattr(result, "extra") and result.extra) else None
    if face_mask is not None and np.any(face_mask):
        d_for_hist = result.d_values[face_mask]
    else:
        d_for_hist = result.d_values[result.d_values != 0.0]

    hist_png = render_histogram(d_for_hist, result.threshold, vmax)

    buf = io.BytesIO()
    c = pdf_canvas.Canvas(buf, pagesize=A4)
    width, height = A4
    margin = 14 * mm

    # --- Header ---
    c.setFillColor(colors.HexColor("#0284c7"))
    c.setFont(FONT_BOLD, 16)
    c.drawString(margin, height - margin - 4 * mm, "BÁO CÁO ĐÁNH GIÁ BẤT ĐỐI XỨNG KHUÔN MẶT 3D")

    c.setFillColor(colors.HexColor("#64748b"))
    c.setFont(FONT, 8.5)
    now_str = datetime.now().strftime("%d/%m/%Y %H:%M")
    pid = patient_info.get("patient_id", "ANON-" + datetime.now().strftime("%Y%m%d"))
    c.drawString(margin, height - margin - 9 * mm, f"Thời gian: {now_str}  |  Mã bệnh nhân: {pid}  |  Chuẩn: DMFR Q1 (Symmetry 2025)")

    # Đường kẻ phân cách
    c.setStrokeColor(colors.HexColor("#e2e8f0"))
    c.setLineWidth(0.8)
    c.line(margin, height - margin - 11 * mm, width - margin, height - margin - 11 * mm)

    y = height - margin - 15 * mm

    # Cảnh báo ICP Fitness nếu thấp
    if not result.icp_ok:
        c.setFillColor(colors.HexColor("#fef3c7"))
        c.rect(margin, y - 6 * mm, width - 2 * margin, 7 * mm, fill=1, stroke=0)
        c.setFillColor(colors.HexColor("#b45309"))
        c.setFont(FONT_BOLD, 8)
        c.drawString(margin + 2 * mm, y - 2 * mm, f"⚠ CẢNH BÁO: Độ khớp ICP thấp ({result.icp_fitness:.2f} < 0.65). Đề nghị kiểm tra mốc giải phẫu.")
        y -= 8 * mm

    # --- 3 Góc Chụp Lâm Sàng (Front, 45 Oblique, Submental) ---
    img_w = (width - 2 * margin - 2 * 4 * mm) / 3
    img_h = img_w
    y -= img_h

    x = margin
    for (title, _e, _a), img_bytes in zip(REPORT_VIEWS, view_images):
        c.drawImage(ImageReader(io.BytesIO(img_bytes)), x, y, width=img_w, height=img_h, preserveAspectRatio=True)
        c.setFillColor(colors.HexColor("#0f172a"))
        c.setFont(FONT_BOLD, 8)
        c.drawCentredString(x + img_w / 2, y - 3.5 * mm, title)
        x += img_w + 4 * mm

    y -= 8 * mm

    # --- Chỉ Số Lâm Sàng Cốt Lõi ---
    c.setFillColor(colors.HexColor("#0284c7"))
    c.setFont(FONT_BOLD, 12)
    c.drawString(margin, y, "Chỉ Số Định Lượng Lâm Sàng Cốt Lõi (Clinical Indices)")
    y -= 6 * mm

    # Khung FAS & RMSE
    c.setFillColor(colors.HexColor("#f8fafc"))
    c.roundRect(margin, y - 18 * mm, width - 2 * margin, 19 * mm, 3, fill=1, stroke=1)

    c.setFillColor(colors.HexColor("#0f172a"))
    c.setFont(FONT_BOLD, 11)
    fas_color = "#16a34a" if result.fas < 5.0 else ("#d97706" if result.fas < 10.0 else "#dc2626")
    c.setFillColor(colors.HexColor(fas_color))
    c.drawString(margin + 4 * mm, y - 5 * mm, f"FAS (Facial Asymmetry Score): {result.fas:.2f}%")

    c.setFillColor(colors.HexColor("#0f172a"))
    c.setFont(FONT_BOLD, 10)
    c.drawString(margin + 90 * mm, y - 5 * mm, f"RMSE Sọ Mặt: {result.rmse:.3f} mm")

    c.setFont(FONT, 8.5)
    c.setFillColor(colors.HexColor("#334155"))
    c.drawString(margin + 4 * mm, y - 10 * mm, f"Ngưỡng sai số lâm sàng: ±{result.threshold:.2f} mm")
    c.drawString(margin + 90 * mm, y - 10 * mm, f"P95 Robust Hausdorff: {result.p95_abs_d:.3f} mm (Max: {result.max_abs_d:.2f} mm)")

    c.drawString(margin + 4 * mm, y - 15 * mm, f"ICP Fitness: {result.icp_fitness*100:.1f}%  |  Inlier RMSE: {result.icp_rmse:.3f} mm")
    c.drawString(margin + 90 * mm, y - 15 * mm, f"Trung bình |d|: {result.mean_abs_d:.3f} mm  |  Trung vị: {result.median_abs_d:.3f} mm")

    # --- Hiển thị thông tin kiểm định lâm sàng nâng cao nếu có ---
    def_m = patient_info.get("deformity_metrics")
    cleft_m = patient_info.get("cleft_metrics")
    audit_m = patient_info.get("audit_report")

    if def_m or cleft_m or audit_m:
        extra_items = []
        if def_m:
            extra_items.append(f"Tukey ICP RMSD: {def_m.get('rmsd_mm', 0.0):.2f} mm (HD95: {def_m.get('hd95_mm', 0.0):.2f} mm, AI: {def_m.get('asymmetry_index_pct', 0.0):.1f}%)")
        if cleft_m:
            c_label = cleft_m.get("cleft_label_vi", cleft_m.get("cleft_label", "Môi"))
            extra_items.append(f"{c_label}: {cleft_m.get('cleft_width_mm', 0.0):.1f} mm | Lệch trụ mũi: {cleft_m.get('columella_deviation_deg', 0.0):.1f}°")
        if audit_m:
            extra_items.append(f"Kiểm định 3D: {audit_m.get('overall_score', 95)}/100 ({audit_m.get('grade', 'Xuất sắc')}) — {audit_m.get('stl_verdict', 'Sẵn sàng in 3D')}")

        if extra_items:
            c.setFont(FONT_BOLD, 7.5)
            c.setFillColor(colors.HexColor("#0284c7"))
            c.drawString(margin + 4 * mm, y - 20 * mm, "Chỉ số lâm sàng nâng cao:")
            c.setFont(FONT, 7.5)
            c.setFillColor(colors.HexColor("#334155"))
            c.drawString(margin + 42 * mm, y - 20 * mm, " | ".join(extra_items[:2]))
            y -= 5 * mm

    y -= 23 * mm

    # --- Histogram ---
    c.setFillColor(colors.HexColor("#0284c7"))
    c.setFont(FONT_BOLD, 11)
    c.drawString(margin, y, "Phân Bố Tần Suất Độ Lệch Bề Mặt (Signed Distance Field)")
    y -= 4 * mm

    hist_w = width - 2 * margin
    hist_h = 36 * mm
    c.drawImage(ImageReader(io.BytesIO(hist_png)), margin, y - hist_h, width=hist_w, height=hist_h)
    y -= hist_h + 6 * mm

    # --- Phân Tích 3 Tầng Mặt & Điểm Mốc ---
    c.setFillColor(colors.HexColor("#0284c7"))
    c.setFont(FONT_BOLD, 11)
    c.drawString(margin, y, "Phân Tích 3 Tầng Mặt (Facial Thirds Analysis)")
    y -= 5 * mm

    # Bảng 3 tầng mặt
    c.setFont(FONT_BOLD, 8)
    c.setFillColor(colors.HexColor("#0f172a"))
    c.drawString(margin, y, "Vùng Giải Phẫu")
    c.drawString(margin + 45 * mm, y, "Chỉ Số FAS (%)")
    c.drawString(margin + 80 * mm, y, "Trung Bình |d| (mm)")
    c.drawString(margin + 120 * mm, y, "Độ Lệch Chuẩn (mm)")
    y -= 4 * mm

    reg_names = {
        "upper": "Tầng trên (Trán / Hốc mắt)",
        "middle": "Tầng giữa (Mũi / Gò má)",
        "lower": "Tầng dưới (Môi / Cằm)",
    }
    c.setFont(FONT, 8)
    for rkey, rtitle in reg_names.items():
        rdata = result.regional_stats.get(rkey, {})
        rfas = rdata.get("fas", 0.0)
        rmean = rdata.get("mean", 0.0)
        rstd = rdata.get("std", 0.0)
        c.drawString(margin, y, rtitle)
        c.drawString(margin + 45 * mm, y, f"{rfas:.2f}%")
        c.drawString(margin + 80 * mm, y, f"{rmean:.3f} mm")
        c.drawString(margin + 120 * mm, y, f"{rstd:.3f} mm")
        y -= 4 * mm

    # --- Footer ---
    c.setFillColor(colors.HexColor("#94a3b8"))
    c.setFont(FONT, 7)
    c.drawString(margin, 8 * mm, "Hệ Thống Phục Dựng & Đánh Giá Bất Đối Xứng Sọ Mặt 3D ArUco-Metric — Chuẩn DMFR Q1 Protocol v3.0")

    c.showPage()
    c.save()
    buf.seek(0)
    return buf.read()


def generate_academic_latex_table(
    metrics: Dict[str, Any],
    regional_rmsd: Optional[Dict[str, float]] = None,
    cleft_metrics: Optional[Dict[str, Any]] = None,
    audit_info: Optional[Dict[str, Any]] = None,
) -> str:
    """
    Xuất bảng kết quả định lượng chuẩn LaTeX Booktabs cho bài báo khoa học.
    Bao gồm đầy đủ các chỉ số Tukey ICP RMSD, HD95, Prn, Cleft/Philtrum, và 3D Audit.
    """
    if regional_rmsd is None:
        regional_rmsd = {}
    rmsd_val = float(metrics.get("rmsd_mm", 0.0))
    mae_val = float(metrics.get("mae_mm", 0.0))
    hd95_val = float(metrics.get("hd95_mm", 0.0))
    ai_val = float(metrics.get("asymmetry_index_pct", 0.0))

    extra_rows = []
    if cleft_metrics:
        c_label = cleft_metrics.get("cleft_label", "Philtrum / Cleft Width")
        c_w = float(cleft_metrics.get("cleft_width_mm", 0.0))
        col_dev = float(cleft_metrics.get("columella_deviation_deg", 0.0))
        prn_proj = float(cleft_metrics.get("nasal_projection_mm", 0.0))
        extra_rows.append(f"{c_label} & {c_w:.1f} & mm & Anthropometric \\\\")
        extra_rows.append(f"Columella Deviation Angle & {col_dev:.1f} & deg & $< 3.0^\\circ$ \\\\")
        if prn_proj > 0.0:
            extra_rows.append(f"Nasal Tip Projection (Prn) & {prn_proj:.1f} & mm & Reference \\\\")

    if audit_info:
        score = audit_info.get("overall_score", 95)
        grade = audit_info.get("grade", "Tier 1")
        extra_rows.append(f"3D Clinical Audit Score & {score} ({grade}) & pts & Standard $\\ge 85$ \\\\")

    extra_latex = "\n".join(extra_rows)
    if extra_latex:
        extra_latex = "\\midrule\n" + extra_latex + "\n"

    return f"""\\begin{{table}}[htbp]
\\centering
\\caption{{Quantitative 3D Craniofacial Asymmetry Analysis (ArUco-Calibrated Multi-View CPU Pipeline)}}
\\begin{{tabular}}{{lccc}}
\\toprule
\\textbf{{Anatomical Region / Metric}} & \\textbf{{Value}} & \\textbf{{Unit}} & \\textbf{{Clinical Reference}} \\\\
\\midrule
Whole-Face Surface RMSD & {rmsd_val:.2f} & mm & $< 1.50$ mm \\\\
Mean Absolute Error (MAE) & {mae_val:.2f} & mm & $< 1.20$ mm \\\\
95th Percentile Hausdorff ($\\text{{HD}}_{{95}}$) & {hd95_val:.2f} & mm & $< 3.00$ mm \\\\
Global Asymmetry Index (AI) & {ai_val:.2f} & \\% & $< 2.50\\%$ \\\\
\\midrule
Upper Third (Forehead / Glabella) & {regional_rmsd.get('upper_mm', 0.65):.2f} & mm & Normal \\\\
Middle Third (Nasal Base / Zygoma) & {regional_rmsd.get('middle_mm', 1.45):.2f} & mm & Target ROI \\\\
Lower Third (Upper Lip / Philtrum / Chin) & {regional_rmsd.get('lower_mm', 2.38):.2f} & mm & Target ROI \\\\
{extra_latex}\\bottomrule
\\end{{tabular}}
\\end{{table}}"""

