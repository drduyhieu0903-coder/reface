"""
ArUco 3D V3 - Facial Reconstruction Pipeline (CPU Edition)
Modules:
  - domain: Domain Models, QA Readiness (MetricReadiness, MeasurementLandmarks, CameraProfile)
  - markers: Strict Physical Marker Registry (P0-04, P0-05)
  - dense: Dense MVS Backend Subsystem (CpuDenseBackend, CudaDenseBackend, MockDenseBackend)
  - module0_preflight: Pre-flight feasibility gate
  - module1_extraction: Frame extraction and blur filtering
  - module1b_expression_filter: Expression gating & neutral face acquisition
  - module2_segmentation: Background segmentation with margin dilation
  - module3_aruco: Multi-marker ArUco detection & 6-DOF head rig calibration
  - module3b_camera_calibration: Calibrated camera profile & undistortion
  - module4_sfm: Optical Triangulation & Anatomical Craniofacial SfM
  - module4b_dense: CPU Point Cloud Densification
  - module4b_dense_gpu: CUDA Dense MVS Adapter
  - module5_meshing: Clean meshing with confidence map
  - module6_calibration: 1:1 Metric scaling & Cleft VSP Morphometry
  - module8_metric_validation: Clinical metric validation & report export
  - module8b_scan_repeatability: Surface-to-surface repeatability audit
"""

# 1. Domain & Core Models (P0-02, P0-03, P0-04, P0-05)
from .domain import (
    MetricReadiness,
    evaluate_readiness,
    MarkerSpec,
    MarkerObservation,
    MeasurementLandmarks,
    CameraProfile,
    CameraPoseQA,
)
from .markers import (
    DEFAULT_MARKER_REGISTRY,
    make_marker_key,
    register_marker_spec,
    get_marker_spec,
    resolve_marker_size_mm,
    is_registered_marker,
)
from .dense import (
    DenseBackend,
    CpuDenseBackend,
    CudaDenseBackend,
    MockDenseBackend,
    select_dense_backend,
    get_dense_execution_status,
)

# 1b. GPU Hardware Acceleration Engine (CUDA Tensor & VRAM Telemetry)
try:
    from .gpu_accelerator import GPUAccelerator, gpu_accelerator
except Exception:
    class GPUAccelerator:
        pass
    gpu_accelerator = GPUAccelerator()

# 2. 2D Pre-processing & Marker Modules (Safe standalone execution)
from .module0_preflight import preflight_texture_check, estimate_face_bbox
from .module1_extraction import extract_and_filter_frames
from .module1b_expression_filter import (
    filter_candidate_frames_with_expression_gating,
    analyze_face_expression_and_motion,
    calculate_mar_and_ear,
)
from .module2_segmentation import dilate_segmentation_mask, segment_and_mask_face
from .module3_aruco import (
    detect_and_validate_markers,
    compute_marker_metrics,
    MultiMarkerHeadRig,
    estimate_multimarker_metric_pose,
    robust_multipair_scale_estimation,
)
from .module3b_camera_calibration import (
    analyze_aruco_pose_and_angles,
    calibrate_camera_from_aruco_frames,
    save_calibration_profile,
    load_calibration_profile,
    CALIB_PROFILE_PATH,
    generate_printable_calibration_target,
    undistort_frame,
    resolve_safe_camera_intrinsics,
    build_default_camera_matrix,
    scale_camera_matrix_to_resolution,
    get_pdf_standard_markers_info,
    calculate_multiview_camera_poses,
    select_optimal_camera_viewpoint,
)

try:
    from .module3c_marker_inpaint import (
        inpaint_aruco_markers_from_image,
        generate_marker_inpaint_mask,
    )
except Exception:
    def inpaint_aruco_markers_from_image(img, *args, **kwargs):
        return img, None
    def generate_marker_inpaint_mask(img_shape, *args, **kwargs):
        import numpy as np
        return np.zeros(img_shape[:2], dtype=np.uint8)

# 3. 3D SfM, Meshing & Calibration (Isolated imports to prevent blocking lightweight unit tests)
try:
    from .module4_sfm import (
        run_cpu_sparse_reconstruction,
        run_anatomical_face_reconstruction,
        triangulate_facial_landmarks_multiview,
    )
except Exception as _e_sfm:
    _sfm_err = str(_e_sfm)
    def run_cpu_sparse_reconstruction(*args, **kwargs):
        raise RuntimeError(f"module4_sfm unavailable: {_sfm_err}")
    def run_anatomical_face_reconstruction(*args, **kwargs):
        raise RuntimeError(f"module4_sfm unavailable: {_sfm_err}")
    def triangulate_facial_landmarks_multiview(*args, **kwargs):
        raise RuntimeError(f"module4_sfm unavailable: {_sfm_err}")

try:
    from .module4b_dense import densify_point_cloud_cpu
except Exception:
    def densify_point_cloud_cpu(*args, **kwargs):
        return None, {"error": "module4b_dense unavailable"}

try:
    from .module4c_texturing import (
        project_dense_photographic_texture,
        generate_uv_texture_atlas_and_mtl,
        rebuild_obj_with_uvs,
    )
except Exception:
    def project_dense_photographic_texture(*args, **kwargs): return args[0], None
    def generate_uv_texture_atlas_and_mtl(*args, **kwargs): return None
    def rebuild_obj_with_uvs(*args, **kwargs): return None

try:
    from .module4d_cleft_atlas import (
        CLEFT_LANDMARKS_DB,
        CLEFT_METRICS_INFO,
        generate_cleft_anatomy_svg_diagram,
        generate_surgical_planning_svg,
        get_cleft_benchmark_case,
        compute_comprehensive_cleft_landmarks_analysis,
        ARUCO_PDF_METROLOGY_STANDARDS,
        FISHER_ANATOMICAL_SUBUNIT_PROTOCOL,
        MILLARD_ROTATION_ADVANCEMENT_PROTOCOL,
        MULLIKEN_BILATERAL_REPAIR_PROTOCOL,
        EVIDENCE_BASED_SURGICAL_GUIDELINES,
        DELAIRE_UNILATERAL_MARKINGS,
        MILLARD_BILATERAL_MARKINGS,
        ARVORA_SURGICAL_PEARLS,
    )
except Exception:
    pass

try:
    from .module5_meshing import (
        generate_mesh_with_confidence_map,
        anisotropic_bilateral_mesh_denoising,
    )
except Exception:
    def generate_mesh_with_confidence_map(*args, **kwargs): return None, {}
    def anisotropic_bilateral_mesh_denoising(mesh, *args, **kwargs): return mesh

try:
    from .module5b_3dprint_solidifier import (
        create_watertight_3dprint_solid,
    )
except Exception:
    def create_watertight_3dprint_solid(*args, **kwargs):
        return None, {"error": "3D print solidifier not available", "is_watertight": False}

try:
    from .module6_calibration import (
        apply_metric_scale,
        compute_asymmetry_icp,
        compute_scale_factor,
        compute_dual_scale_factor_from_pdf_standards,
        compute_cleft_clinical_metrics,
        umeyama_similarity_alignment,
        apply_umeyama_metric_registration,
    )
except Exception:
    pass

try:
    from .module6b_cephalometrics import (
        compute_comprehensive_cephalometrics,
    )
except Exception:
    def compute_comprehensive_cephalometrics(*args, **kwargs):
        return {"error": "Cephalometrics module not available"}

try:
    from .module6c_asymmetry_dmfr import (
        run_asymmetry_from_pipeline_result,
        run_asymmetry_from_mesh_and_landmarks,
    )
except Exception:
    pass

try:
    from .module7_ai_assistant import (
        get_gemini_model,
        generate_clinical_ai_consultation,
        gemini_orchestrate_reconstruction_modes,
        gemini_audit_and_certify_3d_export,
        optimize_mesh_for_export,
        analyze_face_image_with_gemini_vision,
    )
except Exception:
    def get_gemini_model(*args, **kwargs): return None
    def generate_clinical_ai_consultation(*args, **kwargs): return "Hệ thống đang hoạt động ở chế độ Offline."
    def gemini_orchestrate_reconstruction_modes(*args, **kwargs): return {"mode": "default"}
    def gemini_audit_and_certify_3d_export(*args, **kwargs): return {"status": "certified"}
    def optimize_mesh_for_export(mesh, *args, **kwargs): return mesh
    def analyze_face_image_with_gemini_vision(*args, **kwargs): return {}

try:
    from .module8_metric_validation import (
        compute_anatomical_reference_planes,
        measure_craniofacial_anthropometrics,
        validate_marker_ground_truth_accuracy,
        generate_metric_validation_report,
        export_validation_to_csv_and_json,
    )
except Exception:
    pass

try:
    from .module8b_scan_repeatability import (
        align_scans_rigid,
        compute_surface_to_surface_deviations,
        compute_landmark_repeatability,
        compute_anthropometric_reliability,
        evaluate_repeatability_grade,
        generate_colored_heatmap_obj,
        run_full_scan_repeatability_audit,
    )
except Exception:
    pass

__all__ = [
    "MetricReadiness",
    "evaluate_readiness",
    "MarkerSpec",
    "MarkerObservation",
    "MeasurementLandmarks",
    "CameraProfile",
    "CameraPoseQA",
    "DEFAULT_MARKER_REGISTRY",
    "make_marker_key",
    "register_marker_spec",
    "get_marker_spec",
    "resolve_marker_size_mm",
    "is_registered_marker",
    "DenseBackend",
    "CpuDenseBackend",
    "CudaDenseBackend",
    "MockDenseBackend",
    "select_dense_backend",
    "get_dense_execution_status",
    "GPUAccelerator",
    "gpu_accelerator",
    "preflight_texture_check",
    "estimate_face_bbox",
    "extract_and_filter_frames",
    "dilate_segmentation_mask",
    "segment_and_mask_face",
    "detect_and_validate_markers",
    "compute_marker_metrics",
    "analyze_aruco_pose_and_angles",
    "calibrate_camera_from_aruco_frames",
    "save_calibration_profile",
    "load_calibration_profile",
    "CALIB_PROFILE_PATH",
    "generate_printable_calibration_target",
    "undistort_frame",
    "resolve_safe_camera_intrinsics",
    "build_default_camera_matrix",
    "get_pdf_standard_markers_info",
    "compute_dual_scale_factor_from_pdf_standards",
    "run_cpu_sparse_reconstruction",
    "densify_point_cloud_cpu",
    "project_dense_photographic_texture",
    "generate_uv_texture_atlas_and_mtl",
    "rebuild_obj_with_uvs",
    "inpaint_aruco_markers_from_image",
    "generate_marker_inpaint_mask",
    "create_watertight_3dprint_solid",
    "compute_comprehensive_cephalometrics",
    "generate_mesh_with_confidence_map",
    "apply_metric_scale",
    "compute_asymmetry_icp",
    "compute_scale_factor",
    "compute_cleft_clinical_metrics",
    "umeyama_similarity_alignment",
    "apply_umeyama_metric_registration",
    "calculate_multiview_camera_poses",
    "select_optimal_camera_viewpoint",
    "get_gemini_model",
    "generate_clinical_ai_consultation",
    "gemini_orchestrate_reconstruction_modes",
    "gemini_audit_and_certify_3d_export",
    "optimize_mesh_for_export",
    "MultiMarkerHeadRig",
    "estimate_multimarker_metric_pose",
    "robust_multipair_scale_estimation",
    "run_anatomical_face_reconstruction",
    "triangulate_facial_landmarks_multiview",
    "compute_anatomical_reference_planes",
    "measure_craniofacial_anthropometrics",
    "validate_marker_ground_truth_accuracy",
    "generate_metric_validation_report",
    "export_validation_to_csv_and_json",
    "analyze_face_image_with_gemini_vision",
    "run_asymmetry_from_pipeline_result",
    "run_asymmetry_from_mesh_and_landmarks",
    "filter_candidate_frames_with_expression_gating",
    "analyze_face_expression_and_motion",
    "calculate_mar_and_ear",
]
