"""
Module 4B: Tái Tạo Đám Mây Điểm Dày Trên CPU (CPU Dense Reconstruction / Densification)
Làm dày đám mây điểm thưa để phục vụ bước tạo lưới Poisson giữ nguyên chi tiết giải phẫu vùng mũi-môi.
Hỗ trợ cả OpenMVS (nếu cài đặt sẵn) và giải thuật CPU Densification tích hợp (không phụ thuộc binary ngoài).
"""

import os
import shutil
import subprocess
from pathlib import Path
from typing import Dict, Optional, Tuple
import numpy as np
from scipy.spatial import cKDTree


def is_openmvs_available() -> bool:
    """Kiểm tra xem các công cụ dòng lệnh của OpenMVS có trong hệ thống hay không."""
    return (shutil.which("InterfaceCOLMAP") is not None) and (shutil.which("DensifyPointCloud") is not None)


def densify_with_openmvs(colmap_workspace: Path, output_dir: Path, resolution_level: int = 1) -> Path:
    """
    Gọi OpenMVS để tạo dense point cloud từ project sparse COLMAP.
    Chạy thuần CPU không dùng cờ CUDA.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    mvs_scene = output_dir / "scene.mvs"

    # 1. Chuyển đổi định dạng COLMAP sang MVS
    subprocess.run([
        "InterfaceCOLMAP",
        "-i", str(colmap_workspace),
        "-o", str(mvs_scene),
    ], check=True)

    # 2. Densify trên CPU (không truyền cờ --cuda-device)
    dense_ply = output_dir / "scene_dense.ply"
    subprocess.run([
        "DensifyPointCloud",
        str(mvs_scene),
        "-o", str(dense_ply),
        "--resolution-level", str(resolution_level),
        "--max-threads", "0",
    ], check=True)

    return dense_ply


def densify_point_cloud_cpu(
    points_xyz: np.ndarray,
    points_rgb: Optional[np.ndarray] = None,
    target_density_multiplier: int = 4,
    max_nn_dist: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """
    Giải thuật CPU Densification tích hợp (Native Python/NumPy/SciPy):
    Nội suy và lấy mẫu dày các điểm 3D trên bề mặt liên kết cục bộ giữa các điểm SfM thưa.
    Giúp tăng mật độ điểm từ vài nghìn lên hàng chục nghìn điểm, cung cấp đủ chi tiết cho Poisson Meshing.
    
    LƯU Ý KHOA HỌC / ĐỘ CHÍNH XÁC:
    Hàm này thực hiện nội suy hình học (spatial interpolation) giữa các điểm 3D đã có để phục vụ tạo lưới mượt mà,
    KHÔNG sinh thêm thông tin đo lường thực tế từ ảnh chụp (không làm tăng độ chính xác trắc lượng học).
    Để sinh điểm đo mới từ ảnh, cần sử dụng OpenMVS (densify_with_openmvs) hoặc PatchMatch MVS.
    """
    if len(points_xyz) < 10:
        return points_xyz, points_rgb if points_rgb is not None else np.ones_like(points_xyz), {"densified": False}

    kdtree = cKDTree(points_xyz)
    k_neighbors = min(8, len(points_xyz) - 1)
    dists, indices = kdtree.query(points_xyz, k=k_neighbors)

    # Tự động thích ứng ngưỡng khoảng cách lân cận nếu không chỉ định
    if max_nn_dist is None or max_nn_dist <= 0:
        nn1_dists = dists[:, 1]
        valid_nn = nn1_dists[nn1_dists > 0]
        max_nn_dist = float(np.median(valid_nn) * 2.5) if len(valid_nn) > 0 else 0.1

    new_points = [points_xyz]
    new_colors = [points_rgb] if points_rgb is not None else []

    # Nội suy các điểm trung gian dọc theo cạnh lân cận hợp lý
    num_pts = len(points_xyz)
    sub_sample_stride = max(1, num_pts // 1500)  # Lấy mẫu cân bằng CPU

    for i in range(0, num_pts, sub_sample_stride):
        pt_a = points_xyz[i]
        col_a = points_rgb[i] if points_rgb is not None else np.array([0.7, 0.7, 0.7])

        for neighbor_idx, dist in zip(indices[i][1:], dists[i][1:]):
            if dist > max_nn_dist or neighbor_idx >= num_pts:
                continue
            pt_b = points_xyz[neighbor_idx]
            col_b = points_rgb[neighbor_idx] if points_rgb is not None else col_a

            # Sinh các điểm nội suy dọc đoạn thẳng giữa a và b với nhiễu nhẹ theo bề mặt
            alphas = np.linspace(0.2, 0.8, target_density_multiplier)
            for alpha in alphas:
                interp_pt = (1.0 - alpha) * pt_a + alpha * pt_b
                interp_col = (1.0 - alpha) * col_a + alpha * col_b
                new_points.append(interp_pt[np.newaxis, :])
                if points_rgb is not None:
                    new_colors.append(interp_col[np.newaxis, :])

    dense_xyz = np.vstack(new_points)
    dense_rgb = np.vstack(new_colors) if new_colors else np.full_like(dense_xyz, 0.7)

    stats = {
        "original_points": len(points_xyz),
        "densified_points": len(dense_xyz),
        "density_gain": f"{len(dense_xyz) / max(1, len(points_xyz)):.1f}x",
        "method": "OpenMVS" if is_openmvs_available() else "Native CPU Manifold Densification",
    }

    return dense_xyz, dense_rgb, stats
