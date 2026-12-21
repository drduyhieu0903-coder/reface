"""Custom colormap helpers for the asymmetry heatmap.

Two colour scales are provided:
  1. signed_distance_to_rgb   – Blue→Green→Red for signed d (existing).
  2. magnitude_to_rgb         – Dark-blue→Orange→Red for |d| (new).
     This mirrors the paper's Figure 10/11 Hausdorff distance heatmap style
     (Teixeira Coelho et al., Symmetry 2025, 17, 376), where higher deviation
     appears brighter/warmer and symmetric regions appear dark/cool.
"""

from __future__ import annotations

import numpy as np
from matplotlib.colors import LinearSegmentedColormap, Normalize, TwoSlopeNorm

# ── 1. Signed-distance colormap (Blue → Cyan → Green → Yellow → Red) ──────
colors_list = ["#0000ff", "#00ffff", "#00ff00", "#ffff00", "#ff0000"]
custom_cmap = LinearSegmentedColormap.from_list("custom_heatmap", colors_list)


def signed_distance_to_rgb(d_values: np.ndarray, vmax: float) -> np.ndarray:
    """
    Map signed distance values (mm) to RGB uint8 colors.
      d == -vmax (Lõm) → Blue
      d ==  0   (Đồng đều) → Green
      d == +vmax (Lồi) → Red
    """
    vmax = max(float(vmax), 1e-6)
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
    rgba = custom_cmap(norm(d_values))
    return (rgba[:, :3] * 255).astype(np.uint8)


def colorbar_gradient_css(vmax: float) -> str:
    """CSS linear-gradient string matching the signed-distance colormap."""
    return "linear-gradient(to top, #0000ff, #00ffff, #00ff00, #ffff00, #ff0000)"


# ── 2. Magnitude colormap (unsigned |d|) ──────────────────────────────────
# Inspired by Hausdorff distance heatmap in Meshlab (paper Figure 10/11):
#   low |d|  → dark / cool (symmetric regions)
#   high |d| → bright / warm (asymmetric regions)
# Clinically intuitive: "red means problem".
_magnitude_colors = ["#000080", "#0055bb", "#00aaff", "#ff8800", "#ff0000"]
magnitude_cmap = LinearSegmentedColormap.from_list("magnitude_heatmap", _magnitude_colors)


def magnitude_to_rgb(d_values: np.ndarray, vmax: float) -> np.ndarray:
    """
    Map |d| values (mm) to RGB uint8 for the clinical magnitude heatmap.
      |d| == 0     (đối xứng)   → Dark navy
      |d| == vmax  (bất đối xứng) → Bright red
    """
    vmax = max(float(vmax), 1e-6)
    norm = Normalize(vmin=0.0, vmax=vmax)
    rgba = magnitude_cmap(norm(np.abs(d_values)))
    return (rgba[:, :3] * 255).astype(np.uint8)


def magnitude_colorbar_css(vmax: float) -> str:
    """CSS linear-gradient string matching the magnitude colormap."""
    return "linear-gradient(to top, #000080, #0055bb, #00aaff, #ff8800, #ff0000)"
