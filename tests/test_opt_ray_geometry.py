"""
Unit tests for opt_ray_geometry.py:
Verifies closed-form multi-ray intersection, Kabsch-Umeyama 7-DoF alignment,
marker geometry calculation, and camera pose synchronization.
"""

import sys
from pathlib import Path
import numpy as np
try:
    import pytest
except ImportError:
    pytest = None

# Ensure pipeline is importable
repo_root = Path(__file__).resolve().parent.parent

from api.engines.cpu.pipeline.opt_ray_geometry import (
    ray_cast_marker_corners,
    ray_cast_c2w,
    intersect_single_point,
    intersect_parallelized,
    kabsch_umeyama_7dof,
    compute_marker_geometry_3d,
    triangulate_multiview_marker_network,
    sync_camera_extrinsics_metric,
)


def test_intersect_single_point_exact():
    """Test that rays converging at a single 3D point yield exact intersection."""
    gt_point = np.array([12.5, -45.0, 150.0], dtype=np.float64)

    # 5 virtual cameras at different positions
    cam_centers = np.array([
        [-50.0, 0.0, 0.0],
        [50.0, 0.0, 0.0],
        [0.0, -50.0, 0.0],
        [0.0, 50.0, 0.0],
        [20.0, 20.0, -30.0],
    ], dtype=np.float64)

    # Generate ray directions towards gt_point
    rays = gt_point - cam_centers
    rays_norm = rays / np.linalg.norm(rays, axis=1, keepdims=True)

    p_star, rms = intersect_single_point(cam_centers, rays_norm)

    assert np.allclose(p_star, gt_point, atol=1e-5), f"Expected {gt_point}, got {p_star}"
    assert rms < 1e-5, f"Residual RMS should be ~0, got {rms}"


def test_intersect_with_noise():
    """Test that ray intersection is robust to slight angular noise."""
    gt_point = np.array([0.0, 10.0, 100.0], dtype=np.float64)
    np.random.seed(42)

    cam_centers = np.array([
        [-80.0, 0.0, 20.0],
        [80.0, 0.0, 20.0],
        [0.0, -80.0, 20.0],
        [0.0, 80.0, 20.0],
        [40.0, 40.0, 0.0],
        [-40.0, -40.0, 0.0],
    ], dtype=np.float64)

    rays = gt_point - cam_centers
    rays_norm = rays / np.linalg.norm(rays, axis=1, keepdims=True)

    # Add small angular noise (~0.1 degree)
    noise = np.random.randn(*rays_norm.shape) * 0.002
    noisy_rays = rays_norm + noise
    noisy_rays /= np.linalg.norm(noisy_rays, axis=1, keepdims=True)

    p_star, rms = intersect_single_point(cam_centers, noisy_rays)

    # Error should be sub-millimeter (< 0.5 mm)
    err = np.linalg.norm(p_star - gt_point)
    assert err < 0.5, f"Reconstruction error {err:.4f} mm exceeds tolerance 0.5 mm"


def test_kabsch_umeyama_7dof_exact():
    """Test Kabsch-Umeyama 7-DoF with known scale, rotation, translation."""
    np.random.seed(123)
    source = np.random.randn(8, 3) * 20.0

    # True scale = 2.45
    c_gt = 2.45
    # True rotation around Z by 45 degrees
    theta = np.radians(45.0)
    R_gt = np.array([
        [np.cos(theta), -np.sin(theta), 0.0],
        [np.sin(theta),  np.cos(theta), 0.0],
        [0.0,           0.0,            1.0],
    ])
    t_gt = np.array([15.0, -25.0, 50.0])

    target = c_gt * (source @ R_gt.T) + t_gt

    c_est, R_est, t_est, rmse, T = kabsch_umeyama_7dof(source, target)

    assert abs(c_est - c_gt) < 1e-4, f"Scale mismatch: expected {c_gt}, got {c_est}"
    assert np.allclose(R_est, R_gt, atol=1e-4), "Rotation matrix mismatch"
    assert np.allclose(t_est, t_gt, atol=1e-4), "Translation vector mismatch"
    assert rmse < 1e-4, f"RMSE too high: {rmse}"
    assert np.isclose(np.linalg.det(R_est), 1.0, atol=1e-5), "det(R) must be +1 (no reflection)"


def test_compute_marker_geometry_3d():
    """Test 3D geometric verification of a 30mm square marker."""
    # Create canonical 30mm square marker in 3D:
    # 0: TL (-15, -15), 1: TR (15, -15), 2: BR (15, 15), 3: BL (-15, 15)
    corners_raw = np.array([
        [-15.0, -15.0, 5.0],
        [ 15.0, -15.0, 5.0],
        [ 15.0,  15.0, 5.0],
        [-15.0,  15.0, 5.0],
    ], dtype=np.float64)

    # Let's say raw SfM reconstructed it scaled by 0.5 (raw edge = 15.0 mm instead of 30.0 mm)
    corners_sfm = corners_raw * 0.5

    geom = compute_marker_geometry_3d(corners_sfm, nominal_size_mm=30.0)

    assert geom["is_valid"] is True
    assert np.isclose(geom["mean_edge_raw"], 15.0, atol=1e-4)
    assert np.isclose(geom["scale_factor_3d"], 2.0, atol=1e-4)
    assert geom["angle_deviation_deg"] < 0.1, "Expected ~0 deg orthogonality deviation"
    assert geom["planarity_rms_raw"] < 1e-4, "Expected ~0 planarity error"


def test_triangulate_multiview_marker_network_simulation():
    """Simulate multi-view capture of markers and verify 3D reconstruction & scale."""
    K = np.array([
        [1000.0, 0.0, 500.0],
        [0.0, 1000.0, 500.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)

    # Marker 0: 30mm at center (0, 0, 500)
    # 4 corners in world coordinates (mm)
    w0 = 15.0
    corners_3d_gt = np.array([
        [-w0, -w0, 500.0],
        [ w0, -w0, 500.0],
        [ w0,  w0, 500.0],
        [-w0,  w0, 500.0],
    ])

    observations = []
    # 6 cameras moving in an arc around the subject
    angles = [-20, -12, -5, 5, 12, 20]
    for ang in angles:
        rad = np.radians(ang)
        # Camera rotation around Y
        R_c2w = np.array([
            [np.cos(rad), 0.0, np.sin(rad)],
            [0.0,         1.0, 0.0],
            [-np.sin(rad), 0.0, np.cos(rad)],
        ])
        t_c2w = np.array([200.0 * np.sin(rad), 0.0, 200.0 * (1.0 - np.cos(rad))])

        R_w2c = R_c2w.T
        t_w2c = -R_w2c @ t_c2w

        # Project 3D corners onto camera
        cam_pts = (R_w2c @ corners_3d_gt.T).T + t_w2c
        px_homo = (K @ cam_pts.T).T
        px_2d = px_homo[:, :2] / px_homo[:, 2:3]

        observations.append({
            "R": R_w2c,
            "t": t_w2c,
            "corners": [px_2d],
            "ids": np.array([[0]]),
        })

    result = triangulate_multiview_marker_network(
        observations,
        camera_matrix=K,
        marker_nominal_sizes={0: 30.0},
        min_views=3,
    )

    assert result["success"] is True
    assert result["total_valid_markers"] == 1
    # Scale factor should be ~1.0 since world coords were already in mm
    assert np.isclose(result["scale_factor_3d"], 1.0, atol=0.05)
    # Check 3D corner coordinates recovered with high precision
    recovered_corners = result["markers_3d"][0]["corners_3d"]
    diff = np.linalg.norm(recovered_corners - corners_3d_gt, axis=1)
    assert np.all(diff < 0.2), f"Corner error {diff} exceeds 0.2 mm"


def test_sync_camera_extrinsics_metric():
    """Verify camera extrinsics scale consistently with the 3D metric transformation."""
    # Scale factor = 2.0 (raw SfM was half physical size)
    T_metric = np.diag([2.0, 2.0, 2.0, 1.0])

    R_w2c = np.eye(3)
    t_w2c = np.array([[0.0], [0.0], [-100.0]])  # Camera at (0, 0, 100)
    poses = [{"R": R_w2c, "t": t_w2c}]

    synced = sync_camera_extrinsics_metric(poses, T_metric)
    assert len(synced) == 1
    # Center should now be at (0, 0, 200)
    c_new = synced[0]["camera_center_mm"]
    assert np.allclose(c_new, [0.0, 0.0, 200.0], atol=1e-4)


if __name__ == "__main__":
    if pytest is not None:
        pytest.main([__file__, "-v"])
    else:
        print("[*] Running opt_ray_geometry unit tests directly...")
        test_intersect_single_point_exact()
        print("[OK] test_intersect_single_point_exact")
        test_intersect_with_noise()
        print("[OK] test_intersect_with_noise")
        test_kabsch_umeyama_7dof_exact()
        print("[OK] test_kabsch_umeyama_7dof_exact")
        test_compute_marker_geometry_3d()
        print("[OK] test_compute_marker_geometry_3d")
        test_triangulate_multiview_marker_network_simulation()
        print("[OK] test_triangulate_multiview_marker_network_simulation")
        test_sync_camera_extrinsics_metric()
        print("[OK] test_sync_camera_extrinsics_metric")
        print("\n🎉 ALL 6 TESTS PASSED SUCCESSFULLY! (100% OK)")
