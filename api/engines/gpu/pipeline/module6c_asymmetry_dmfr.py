"""Module 6C: Đánh Giá Bất Đối Xứng Sọ Mặt 3D Chuẩn DMFR Q1 (Symmetry 2025).

Cầu nối tích hợp trực tiếp giữa quy trình tái tạo 3D (ArUco Metric Pipeline)
và động cơ hình học lượng hóa bất đối xứng sọ mặt (Asymmetry Engine).
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Union

import numpy as np
import open3d as o3d
import trimesh

try:
    from api.engines.gpu.asymmetry_engine import (
        AsymmetryResult,
        LANDMARK_NAMES,
        estimate_default_landmarks_from_mesh,
        extract_6_landmarks_from_mediapipe,
        o3d_to_trimesh,
        refine_landmarks_on_surface,
        run_asymmetry_pipeline,
    )
except ImportError:
    try:
        from asymmetry.modules.asymmetry_engine import (
            AsymmetryResult,
            LANDMARK_NAMES,
            estimate_default_landmarks_from_mesh,
            extract_6_landmarks_from_mediapipe,
            o3d_to_trimesh,
            refine_landmarks_on_surface,
            run_asymmetry_pipeline,
        )
    except ImportError:
        AsymmetryResult = Any
        LANDMARK_NAMES = []
        estimate_default_landmarks_from_mesh = None
        extract_6_landmarks_from_mediapipe = None
        o3d_to_trimesh = None
        refine_landmarks_on_surface = None
        run_asymmetry_pipeline = None


def run_asymmetry_from_pipeline_result(
    pipeline_result: Dict[str, Any],
    clinical_threshold: float = 1.5,
    alignment_mode: str = "global",
    proxy_target_vertices: int = 25_000,
    icp_max_correspondence: float = 4.0,
    progress_callback=None,
) -> AsymmetryResult:
    """
    Thực hiện phân tích bất đối xứng sọ mặt tự động 100% từ kết quả tái tạo pipeline:
      - Trích xuất mesh 1:1 mm (`pipeline_result["mesh"]`).
      - Tự động bắt 6 mốc giải phẫu từ `base_landmarks_478` có sẵn.
      - Chạy pipeline DMFR Q1: 3-DOF ICP, Signed Distance Field, FAS %, 3 tầng mặt.
    """
    if pipeline_result is None or "mesh" not in pipeline_result:
        raise ValueError("Không tìm thấy kết quả tái tạo 3D trong pipeline_result.")

    raw_mesh = pipeline_result["mesh"]
    if isinstance(raw_mesh, o3d.geometry.TriangleMesh):
        mesh = o3d_to_trimesh(raw_mesh)
    else:
        mesh = raw_mesh.copy()

    landmarks_478 = pipeline_result.get("base_landmarks_478")
    scale_factor = float(pipeline_result.get("scale_factor", 1.0))

    # Tự động trích xuất 6 mốc giải phẫu
    if landmarks_478 is not None and len(landmarks_478) >= 6:
        landmarks = extract_6_landmarks_from_mediapipe(landmarks_478, scale_factor=scale_factor, mesh=mesh)
    else:
        # Fallback: Ước tính từ hình thái khuôn mặt
        landmarks = estimate_default_landmarks_from_mesh(mesh)

    # Kiểm tra tính đầy đủ của các mốc giải phẫu
    missing = [name for name in LANDMARK_NAMES if landmarks.get(name) is None]
    if missing:
        default_lm = estimate_default_landmarks_from_mesh(mesh)
        for m in missing:
            landmarks[m] = default_lm[m]

    return run_asymmetry_pipeline(
        mesh_input=mesh,
        landmarks=landmarks,
        clinical_threshold=clinical_threshold,
        proxy_target_vertices=proxy_target_vertices,
        icp_max_correspondence=icp_max_correspondence,
        alignment_mode=alignment_mode,
        progress_callback=progress_callback,
    )


def run_asymmetry_from_mesh_and_landmarks(
    mesh: Union[trimesh.Trimesh, o3d.geometry.TriangleMesh],
    landmarks: Optional[Dict[str, np.ndarray]] = None,
    clinical_threshold: float = 1.5,
    alignment_mode: str = "global",
    proxy_target_vertices: int = 25_000,
    icp_max_correspondence: float = 4.0,
    progress_callback=None,
) -> AsymmetryResult:
    """Chạy phân tích bất đối xứng cho mô hình 3D nạp từ tệp bên ngoài."""
    if isinstance(mesh, o3d.geometry.TriangleMesh):
        tmesh = o3d_to_trimesh(mesh)
    else:
        tmesh = mesh.copy()

    if landmarks is None or not all(landmarks.get(n) is not None for n in LANDMARK_NAMES):
        default_lm = estimate_default_landmarks_from_mesh(tmesh)
        landmarks = landmarks or {}
        for n in LANDMARK_NAMES:
            if landmarks.get(n) is None:
                landmarks[n] = default_lm[n]

    return run_asymmetry_pipeline(
        mesh_input=tmesh,
        landmarks=landmarks,
        clinical_threshold=clinical_threshold,
        proxy_target_vertices=proxy_target_vertices,
        icp_max_correspondence=icp_max_correspondence,
        alignment_mode=alignment_mode,
        progress_callback=progress_callback,
    )
