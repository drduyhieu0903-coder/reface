"""
Integration test for meyerls/aruco-estimator closed-form math integration:
Verifies Tier 1 (Multi-Ray GCP Triangulation) and Tier 2 (Robust Fallback)
inside module6_calibration.py across both simulated and edge-case scenarios.
"""

import sys
from pathlib import Path
import numpy as np

repo_root = Path(__file__).resolve().parent.parent

from api.engines.cpu.pipeline.opt_ray_geometry import (
    ray_cast_marker_corners,
    intersect_single_point,
    kabsch_umeyama_7dof,
    compute_marker_geometry_3d,
    triangulate_multiview_marker_network,
    sync_camera_extrinsics_metric,
)
from api.engines.cpu.pipeline.module6_calibration import (
    compute_multiray_gcp_metric_scale,
    compute_dual_scale_factor_from_pdf_standards,
)


def create_synthetic_multiview_data():
    """Create synthetic multi-camera observations of forehead and cheek markers."""
    K = np.array([
        [1200.0, 0.0, 960.0],
        [0.0, 1200.0, 540.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)

    # 2 markers in 3D:
    # Forehead (ID 0): 30mm square at (0, 60, 400)
    # Right Cheek (ID 1): 15mm square at (40, -10, 400)
    def make_square_corners(center, size):
        h = size / 2.0
        return np.array([
            [center[0] - h, center[1] + h, center[2]],
            [center[0] + h, center[1] + h, center[2]],
            [center[0] + h, center[1] - h, center[2]],
            [center[0] - h, center[1] - h, center[2]],
        ], dtype=np.float64)

    # In raw SfM space, let's say scale is 0.4 (everything is 2.5x smaller in raw SfM units)
    # So physical 30mm marker has raw edge length = 12.0 raw units
    raw_scale = 0.4
    forehead_gt_3d = make_square_corners([0.0, 60.0 * raw_scale, 400.0 * raw_scale], 30.0 * raw_scale)
    cheek_gt_3d = make_square_corners([40.0 * raw_scale, -10.0 * raw_scale, 400.0 * raw_scale], 15.0 * raw_scale)

    camera_poses = []
    marker_summary_list = []

    # 6 cameras spanning -15 to +15 degrees yaw
    yaws = [-15, -9, -3, 3, 9, 15]
    for idx, yaw in enumerate(yaws):
        f_name = f"frame_{idx:05d}.jpg"
        rad = np.radians(yaw)
        R_c2w = np.array([
            [np.cos(rad), 0.0, np.sin(rad)],
            [0.0,         1.0, 0.0],
            [-np.sin(rad), 0.0, np.cos(rad)],
        ])
        t_c2w = np.array([50.0 * np.sin(rad), 0.0, -20.0 * (1.0 - np.cos(rad))])

        R_w2c = R_c2w.T
        t_w2c = -R_w2c @ t_c2w

        # Project corners into camera
        cam_fh = (R_w2c @ forehead_gt_3d.T).T + t_w2c
        px_fh = (K @ cam_fh.T).T
        px_fh_2d = px_fh[:, :2] / px_fh[:, 2:3]

        cam_ck = (R_w2c @ cheek_gt_3d.T).T + t_w2c
        px_ck = (K @ cam_ck.T).T
        px_ck_2d = px_ck[:, :2] / px_ck[:, 2:3]

        camera_poses.append({
            "frame_path": f_name,
            "R": R_w2c,
            "t": t_w2c,
            "camera_matrix": K,
        })

        fh_side_px = float(np.mean([np.linalg.norm(px_fh_2d[(i+1)%4] - px_fh_2d[i]) for i in range(4)]))
        ck_side_px = float(np.mean([np.linalg.norm(px_ck_2d[(i+1)%4] - px_ck_2d[i]) for i in range(4)]))

        marker_summary_list.append({
            "frame_path": f_name,
            "markers": {
                0: {
                    "corners": px_fh_2d,
                    "nominal_size_mm": 30.0,
                    "marker_type": "30mm_headband",
                    "side_px": fh_side_px,
                    "side_px_corrected": fh_side_px,
                    "center": (float(np.mean(px_fh_2d[:, 0])), float(np.mean(px_fh_2d[:, 1]))),
                },
                1: {
                    "corners": px_ck_2d,
                    "nominal_size_mm": 15.0,
                    "marker_type": "15mm_cheek",
                    "side_px": ck_side_px,
                    "side_px_corrected": ck_side_px,
                    "center": (float(np.mean(px_ck_2d[:, 0])), float(np.mean(px_ck_2d[:, 1]))),
                },
            },
        })

    return camera_poses, marker_summary_list, K, raw_scale


def test_tier1_multiray_gcp_metric_scale():
    """Verify Tier 1 recovers true 3D metric scale S_3D = 1 / raw_scale = 2.500."""
    camera_poses, marker_summary_list, K, raw_scale = create_synthetic_multiview_data()

    res = compute_multiray_gcp_metric_scale(
        marker_summary_list=marker_summary_list,
        camera_poses=camera_poses,
        camera_matrix=K,
        forehead_marker_size_mm=30.0,
        cheek_marker_size_mm=15.0,
        chin_marker_size_mm=15.0,
        min_views=3,
    )

    assert res is not None, "Multi-ray scale calculation failed"
    assert res["success"] is True
    expected_scale = 1.0 / raw_scale  # 2.500
    assert np.isclose(res["scale_factor_3d"], expected_scale, atol=0.01), (
        f"Expected scale {expected_scale}, got {res['scale_factor_3d']}"
    )
    assert res["reprojection_rms_mm"] < 0.1, f"Reprojection RMS {res['reprojection_rms_mm']} too high"
    assert res["total_valid_markers"] == 2
    assert "Tier 1" in res["calibration_tier"]
    print(f"[*] Tier 1 Scale Recovered: {res['scale_factor_3d']:.4f} (Expected: {expected_scale:.4f})")
    print(f"[*] Reprojection RMS: {res['reprojection_rms_mm']:.4f} mm")


def test_tier1_integration_in_compute_dual_scale():
    """Verify compute_dual_scale_factor_from_pdf_standards activates Tier 1 when poses are available."""
    camera_poses, marker_summary_list, K, raw_scale = create_synthetic_multiview_data()

    res = compute_dual_scale_factor_from_pdf_standards(
        marker_summary_list=marker_summary_list,
        fallback_marker_size_mm=30.0,
        forehead_marker_size_mm=30.0,
        cheek_marker_size_mm=15.0,
        camera_poses=camera_poses,
        camera_matrix=K,
    )

    assert res["is_multiray_verified"] is True
    assert "Tier 1" in res["calibration_tier"]
    expected_scale = 1.0 / raw_scale
    assert np.isclose(res["scale_factor_1to1"], expected_scale, atol=0.01)
    print(f"[*] Dual Scale activated Tier 1: {res['calibration_tier']}")
    print(f"[*] Scale Factor 1:1: {res['scale_factor_1to1']}")


def test_tier2_fallback_when_poses_absent():
    """Verify seamless Tier 2 fallback when camera_poses is None."""
    _, marker_summary_list, _, _ = create_synthetic_multiview_data()

    res = compute_dual_scale_factor_from_pdf_standards(
        marker_summary_list=marker_summary_list,
        fallback_marker_size_mm=30.0,
        forehead_marker_size_mm=30.0,
        cheek_marker_size_mm=15.0,
        camera_poses=None,  # No poses -> triggers Tier 2 fallback
        camera_matrix=None,
    )

    assert "is_multiray_verified" not in res or not res["is_multiray_verified"]
    assert "Standard" in res["calibration_tier"] or "Gold" in res["calibration_tier"]
    assert res["scale_factor_1to1"] > 0.0
    print(f"[*] Tier 2 Fallback activated: {res['calibration_tier']}")
    print(f"[*] Fallback Scale Factor: {res['scale_factor_1to1']}")


if __name__ == "__main__":
    print("[*] Running ArUco Estimator Integration Test Suite...")
    test_tier1_multiray_gcp_metric_scale()
    print("[OK] test_tier1_multiray_gcp_metric_scale")
    test_tier1_integration_in_compute_dual_scale()
    print("[OK] test_tier1_integration_in_compute_dual_scale")
    test_tier2_fallback_when_poses_absent()
    print("[OK] test_tier2_fallback_when_poses_absent")
    print("\n🎉 ALL ARUCO-ESTIMATOR INTEGRATION TESTS PASSED 100%!")
