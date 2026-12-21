"""
Công cụ sinh mã ArUco Marker phục vụ in ấn lâm sàng tỷ lệ chuẩn 1:1
Hỗ trợ cả chuẩn DICT_4X4_50 và DICT_ARUCO_MIP_36h12 (30mm cho băng trán, 15mm cho dán má).
"""

import sys
from pathlib import Path
import cv2
import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def generate_printable_marker(
    marker_id: int = 0,
    dict_type=cv2.aruco.DICT_4X4_50,
    size_mm: float = 30.0,
    dpi: int = 300,
    output_path: str = "aruco_marker_id0_30mm.png",
):
    """
    Sinh ảnh ArUco marker có kích thước vật lý chuẩn xác theo DPI để in ấn.
    - size_mm: Kích thước cạnh thực tế (mm)
    - dpi: Độ phân giải in ấn (300 DPI chuẩn y tế)
    """
    size_px = int(round((size_mm / 25.4) * dpi))
    aruco_dict = cv2.aruco.getPredefinedDictionary(dict_type)
    marker_img = cv2.aruco.generateImageMarker(aruco_dict, marker_id, size_px)
    
    pad_px = int(size_px * 0.15)
    padded_img = cv2.copyMakeBorder(
        marker_img,
        pad_px, pad_px, pad_px, pad_px,
        cv2.BORDER_CONSTANT,
        value=[255, 255, 255]
    )
    
    label = f"ID: {marker_id} | Size: {size_mm:.0f}mm | {dpi} DPI"
    cv2.putText(
        padded_img,
        label,
        (pad_px, padded_img.shape[0] - int(pad_px * 0.3)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (100, 100, 100),
        1,
        cv2.LINE_AA
    )
    
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_p), padded_img)
    print(f"Created printable marker: {out_p} ({size_mm}mm, {size_px}x{size_px}px @ {dpi} DPI)")
    return out_p


if __name__ == "__main__":
    out_dir = Path("printable_markers")
    out_dir.mkdir(exist_ok=True)
    
    # 1. Bộ mã DICT_4X4_50
    generate_printable_marker(0, cv2.aruco.DICT_4X4_50, 30.0, 300, str(out_dir / "marker_4x4_id0_30mm_headband.png"))
    generate_printable_marker(1, cv2.aruco.DICT_4X4_50, 15.0, 300, str(out_dir / "marker_4x4_id1_15mm_cheek.png"))
    generate_printable_marker(2, cv2.aruco.DICT_4X4_50, 15.0, 300, str(out_dir / "marker_4x4_id2_15mm_cheek.png"))
    
    # 2. Bộ mã DICT_ARUCO_MIP_36h12 (tương thích video lâm sàng)
    generate_printable_marker(243, cv2.aruco.DICT_ARUCO_MIP_36h12, 15.0, 300, str(out_dir / "marker_mip36h12_id243_15mm_cheek.png"))
    generate_printable_marker(31, cv2.aruco.DICT_ARUCO_MIP_36h12, 30.0, 300, str(out_dir / "marker_mip36h12_id31_30mm_headband.png"))
    print("\nSuccessfully generated all printable ArUco markers!")
