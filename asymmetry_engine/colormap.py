"""Custom colormap helpers for the asymmetry heatmap.

Bổ sung đầy đủ 5 dải màu chuyên dụng chuẩn hình học y khoa sọ mặt (DMFR Q1 / Symmetry 2025):
  1. signed_distance_to_rgb   – Blue→Cyan→Green→Yellow→Red cho trường khoảng cách có dấu (Signed d).
     (Blue: Lõm d < 0, Green: Đối xứng d = 0, Red: Lồi d > 0).
  2. magnitude_to_rgb         – Dark-blue→SkyBlue→Orange→Red cho độ lệch tuyệt đối (|d|).
     (Mirror Meshlab/Hausdorff heatmap: vùng đối xứng tối màu, vùng lệch sáng ấm/đỏ).
  3. triaxial_deviation_to_rgb – Phân tách hiển thị theo 3 trục giải phẫu:
     - ΔX (Chiều Ngang): Đánh giá độ phồng/lép gò má và góc hàm.
     - ΔY (Chiều Dọc): Đánh giá độ lệch cao thấp khóe mắt, khóe miệng.
     - ΔZ (Chiều Sâu): Đánh giá độ nhô/lùi trán, mũi, môi, cằm.
"""

from __future__ import annotations

import numpy as np
from matplotlib.colors import LinearSegmentedColormap, Normalize, TwoSlopeNorm

# ── 1. Signed-distance colormap (Blue → Cyan → Green → Yellow → Red) ──────
colors_list = ["#0000ff", "#00ffff", "#00ff00", "#ffff00", "#ff0000"]
custom_cmap = LinearSegmentedColormap.from_list("custom_heatmap", colors_list)


def signed_distance_to_rgb(d_values: np.ndarray, vmax: float) -> np.ndarray:
    """
    Chuyển đổi mảng khoảng cách có dấu d (mm) sang mảng màu RGB uint8 [N, 3].
      d == -vmax (Lõm) → Blue (#0000ff)
      d ==  0    (Đối xứng) → Green (#00ff00)
      d == +vmax (Lồi) → Red (#ff0000)
    """
    vmax = max(float(vmax), 1e-6)
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
    rgba = custom_cmap(norm(d_values))
    return (rgba[:, :3] * 255).astype(np.uint8)


def colorbar_gradient_css(vmax: float) -> str:
    """CSS linear-gradient string matching the signed-distance colormap."""
    return "linear-gradient(to top, #0000ff, #00ffff, #00ff00, #ffff00, #ff0000)"


# ── 2. Magnitude colormap (unsigned |d|) ──────────────────────────────────
_magnitude_colors = ["#000080", "#0055bb", "#00aaff", "#ff8800", "#ff0000"]
magnitude_cmap = LinearSegmentedColormap.from_list("magnitude_heatmap", _magnitude_colors)


def magnitude_to_rgb(d_values: np.ndarray, vmax: float) -> np.ndarray:
    """
    Chuyển đổi độ lệch tuyệt đối |d| (mm) sang RGB uint8 cho bản đồ nhiệt độ lâm sàng.
      |d| == 0     (Đối xứng hoàn hảo) → Dark navy (#000080)
      |d| == vmax  (Bất đối xứng nghiêm trọng) → Bright red (#ff0000)
    """
    vmax = max(float(vmax), 1e-6)
    norm = Normalize(vmin=0.0, vmax=vmax)
    rgba = magnitude_cmap(norm(np.abs(d_values)))
    return (rgba[:, :3] * 255).astype(np.uint8)


def magnitude_colorbar_css(vmax: float) -> str:
    """CSS linear-gradient string matching the magnitude colormap."""
    return "linear-gradient(to top, #000080, #0055bb, #00aaff, #ff8800, #ff0000)"


# ── 3. Tri-axial Heatmap Decomposition (ΔX, ΔY, ΔZ) ─────────────────────

def triaxial_deviation_to_rgb(
    d_vectors: np.ndarray,
    axis: str = "all",
    vmax: float = 3.0,
) -> np.ndarray:
    """
    Chuyển đổi vector độ lệch 3 trục (mm) sang mảng màu RGB uint8 [N, 3]:
      - axis == 'x' (Chiều ngang / Transverse): Độ phồng/lép gò má và thân hàm.
      - axis == 'y' (Chiều dọc / Vertical): Độ cao thấp khóe mắt, khóe miệng.
      - axis == 'z' (Chiều sâu / Anteroposterior): Độ nhô/lùi cằm, môi, sống mũi.
      - axis == 'magnitude': Độ lệch khoảng cách Euclid tuyệt đối.
      - axis == 'all': Trường khoảng cách có dấu tổng hợp.
    """
    vmax = max(float(vmax), 1e-5)
    d_arr = np.asarray(d_vectors)
    if d_arr.ndim == 1:
        return signed_distance_to_rgb(d_arr, vmax)

    if axis == "x":
        vals = d_arr[:, 0]
        return signed_distance_to_rgb(vals, vmax)
    elif axis == "y":
        vals = d_arr[:, 1]
        return signed_distance_to_rgb(vals, vmax)
    elif axis == "z":
        vals = d_arr[:, 2]
        return signed_distance_to_rgb(vals, vmax)
    elif axis == "magnitude":
        mags = np.linalg.norm(d_arr, axis=1)
        return magnitude_to_rgb(mags, vmax)
    else:
        # Mặc định chiều sâu Z hoặc tổng hợp
        vals = d_arr[:, 2] if d_arr.shape[1] >= 3 else d_arr[:, 0]
        return signed_distance_to_rgb(vals, vmax)
