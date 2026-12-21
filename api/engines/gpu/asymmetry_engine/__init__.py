"""Asymmetry Engine: 3D Facial Asymmetry Assessment (DMFR Q1 / Symmetry 2025).

Cung cấp toàn diện giải pháp lượng hóa bất đối xứng sọ mặt 3D theo chuẩn quốc tế:
- Tự động bắt 6 mốc giải phẫu từ MediaPipe 478 điểm mốc
- Thiết lập hệ tọa độ Mid-Sagittal Plane (MSP: X=0) + Trục Frankfort
- Đăng ký ICP đối xứng ràng buộc 3-DOF (Point-to-Plane)
- Trường khoảng cách có dấu (Signed Distance Field) và vector dịch chuyển
- Chỉ số lâm sàng FAS (%), Asymmetry RMSE, P95 Robust Hausdorff, Phân tích 3 tầng mặt
- Trình xem 3D tương tác kép (Plotly 3D WebGL 100% offline & Three.js Shader)
- Xuất báo cáo Y khoa PDF chuyên nghiệp (ReportLab)
"""

from .colormap import (
    colorbar_gradient_css,
    custom_cmap,
    magnitude_cmap,
    magnitude_colorbar_css,
    magnitude_to_rgb,
    signed_distance_to_rgb,
)
from .geometry import (
    LANDMARK_HINTS,
    LANDMARK_NAMES,
    MID_SAGITTAL_POINTS,
    AsymmetryResult,
    apply_transform,
    compute_coordinate_frame,
    compute_fas,
    compute_regional_stats,
    compute_regional_volumetric_asymmetry,
    compute_mesh_geodesic_distance,
    compute_signed_distance_and_vectors,
    compute_statistical_summary,
    decimate_mesh,
    estimate_default_landmarks_from_mesh,
    extract_6_landmarks_from_mediapipe,
    get_face_roi_mask,
    idw_interpolate,
    mirror_mesh,
    o3d_to_trimesh,
    refine_landmarks_on_surface,
    run_asymmetry_pipeline,
    run_icp,
    transform_points,
    trimesh_to_o3d,
    robust_tukey_mirror_icp,
    classify_philtrum_or_cleft,
)
from .io_utils import (
    export_standardized_nhp_mesh,
    extrude_watertight_solid_mesh,
    export_3d_printable_solid_stl,
)
from .plotly_viewer import (
    create_asymmetry_plotly_figure,
    create_cross_sectional_contours_figure,
)
from .report import build_pdf_report, generate_academic_latex_table
from .multi_view_cpu_refiner import (
    compute_mouth_aspect_ratio,
    estimate_head_angles_from_landmarks,
    inpaint_aruco_stickers,
    select_4view_clinical_keyframes,
    triangulate_true_3d_landmarks_multiview,
    densify_deformed_surface_cpu,
    export_textured_mesh_with_clean_skin,
)

__all__ = [
    "LANDMARK_NAMES",
    "LANDMARK_HINTS",
    "MID_SAGITTAL_POINTS",
    "AsymmetryResult",
    "o3d_to_trimesh",
    "trimesh_to_o3d",
    "extract_6_landmarks_from_mediapipe",
    "estimate_default_landmarks_from_mesh",
    "refine_landmarks_on_surface",
    "decimate_mesh",
    "compute_coordinate_frame",
    "apply_transform",
    "transform_points",
    "mirror_mesh",
    "run_icp",
    "compute_signed_distance_and_vectors",
    "idw_interpolate",
    "compute_fas",
    "compute_statistical_summary",
    "get_face_roi_mask",
    "compute_regional_stats",
    "compute_regional_volumetric_asymmetry",
    "compute_mesh_geodesic_distance",
    "export_standardized_nhp_mesh",
    "run_asymmetry_pipeline",
    "robust_tukey_mirror_icp",
    "classify_philtrum_or_cleft",
    "extrude_watertight_solid_mesh",
    "export_3d_printable_solid_stl",
    "signed_distance_to_rgb",
    "magnitude_to_rgb",
    "colorbar_gradient_css",
    "magnitude_colorbar_css",
    "custom_cmap",
    "magnitude_cmap",
    "create_asymmetry_plotly_figure",
    "create_cross_sectional_contours_figure",
    "build_pdf_report",
    "generate_academic_latex_table",
    "compute_mouth_aspect_ratio",
    "estimate_head_angles_from_landmarks",
    "inpaint_aruco_stickers",
    "select_4view_clinical_keyframes",
    "triangulate_true_3d_landmarks_multiview",
    "densify_deformed_surface_cpu",
    "export_textured_mesh_with_clean_skin",
]

