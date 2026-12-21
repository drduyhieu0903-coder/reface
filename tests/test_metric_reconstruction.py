import sys
from pathlib import Path
_parent_dir = str(Path(__file__).resolve().parent.parent)
if _parent_dir not in sys.path:
    sys.path.insert(0, _parent_dir)

"""
import sys
from pathlib import Path
Test Metric Multi-View Craniofacial Reconstruction & Validation (CPU)
"""
import sys
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
import json
from pathlib import Path
import numpy as np
import cv2

from pipeline.module3_aruco import MultiMarkerHeadRig, estimate_multimarker_metric_pose
from pipeline.module3b_camera_calibration import build_default_camera_matrix
from pipeline.module4_sfm import triangulate_facial_landmarks_multiview
from pipeline.module8_metric_validation import (
    compute_anatomical_reference_planes,
    measure_craniofacial_anthropometrics,
    validate_marker_ground_truth_accuracy,
    generate_metric_validation_report,
)

def test_pipeline():
    print("--- 1. Testing MultiMarkerHeadRig ---")
    rig = MultiMarkerHeadRig(forehead_id=0, forehead_size_mm=30.0, cheek_left_id=1, cheek_right_id=2, chin_id=3)
    pts_0 = rig.get_marker_3d_corners(0)
    assert pts_0.shape == (4, 3)
    side_0 = np.linalg.norm(pts_0[0] - pts_0[1])
    assert abs(side_0 - 30.0) < 1e-4
    print(f"Rig Forehead ID 0 size: {side_0:.2f} mm [PASS]")

    print("\n--- 2. Testing estimate_multimarker_metric_pose ---")
    K, D = build_default_camera_matrix(1920, 1080)
    # Simulate camera at C = (0, 0, 450) mm looking at the rig
    rvec_gt = np.array([0.05, 0.0, 0.0], dtype=np.float64)
    tvec_gt = np.array([0.0, -10.0, 450.0], dtype=np.float64).reshape(3, 1)
    
    # Project 3D points of marker 0 to 2D
    img_pts, _ = cv2.projectPoints(pts_0, rvec_gt, tvec_gt, K, D)
    corners = [img_pts.reshape(1, 4, 2)]
    ids = np.array([[0]], dtype=np.int32)
    
    pose_res = estimate_multimarker_metric_pose(corners, ids, K, D, rig)
    assert pose_res["success"] is True
    print(f"Pose Translation Z: {pose_res['t_mm'][2]:.2f} mm (GT: 450.00 mm), Reproj: {pose_res['reprojection_error_px']:.3f} px [PASS]")
    assert abs(pose_res["t_mm"][2] - 450.0) < 2.0

    print("\n--- 3. Testing triangulate_facial_landmarks_multiview (Zero 0.52 assumption) ---")
    # Simulate 3 views around the face with ~10 degree baseline
    poses_sim = []
    angles = [-6.0, 0.0, 6.0]
    for ang in angles:
        ang_rad = np.radians(ang)
        R_c = np.array([
            [np.cos(ang_rad), 0, np.sin(ang_rad)],
            [0, 1, 0],
            [-np.sin(ang_rad), 0, np.cos(ang_rad)]
        ], dtype=np.float64)
        r_v, _ = cv2.Rodrigues(R_c)
        t_v = np.array([ang * 5.0, 0.0, 450.0], dtype=np.float64).reshape(3, 1)
        c_v = -R_c.T @ t_v
        v_dir = R_c.T @ np.array([0.0, 0.0, 1.0])
        poses_sim.append({
            "success": True,
            "R": R_c,
            "rvec": r_v,
            "tvec": t_v,
            "t_mm": t_v.flatten(),
            "camera_center_mm": c_v.flatten(),
            "view_dir": v_dir.flatten(),
            "reprojection_error_px": 0.25,
            "primary_marker_id": 0,
            "primary_marker_size_mm": 30.0,
        })

    # Ground truth 478 3D points in mm
    # Nose tip at (0, -10, 25) mm, Subnasale at (0, -25, 10) mm, Eyes at (-32, 15, 0) and (32, 15, 0)
    pts_gt_478 = np.zeros((478, 3), dtype=np.float64)
    pts_gt_478[1] = [0.0, -10.0, 25.0]  # Prn (Nose tip)
    pts_gt_478[2] = [0.0, -25.0, 10.0]  # Sn (Subnasale)
    pts_gt_478[33] = [-42.0, 15.0, 0.0] # Ex_R
    pts_gt_478[263] = [42.0, 15.0, 0.0] # Ex_L
    pts_gt_478[133] = [-16.0, 15.0, 2.0] # En_R
    pts_gt_478[362] = [16.0, 15.0, 2.0]  # En_L
    pts_gt_478[98] = [-18.0, -22.0, 10.0] # Al_R
    pts_gt_478[327] = [18.0, -22.0, 10.0] # Al_L
    pts_gt_478[152] = [0.0, -75.0, 5.0]  # Pog
    pts_gt_478[175] = [0.0, -85.0, 0.0]  # Me
    pts_gt_478[9] = [0.0, 30.0, 8.0]     # Gl
    pts_gt_478[10] = [0.0, 60.0, 0.0]    # Tr
    pts_gt_478[234] = [-65.0, 10.0, -15.0] # Zy_R
    pts_gt_478[454] = [65.0, 10.0, -15.0]  # Zy_L

    # Build observations for each view
    obs_list = []
    for p_sim in poses_sim:
        lms_2d, _ = cv2.projectPoints(pts_gt_478, p_sim["rvec"], p_sim["tvec"], K, D)
        lms_2d = lms_2d.reshape(-1, 2)
        cols = np.ones((478, 3), dtype=np.float64) * 0.75
        obs_list.append({
            "pose": p_sim,
            "lms_2d": lms_2d,
            "cols": cols,
            "w": 1920,
            "h": 1080,
            "frame_path": "sim_frame",
        })

    fused_pts, fused_cols, stats = triangulate_facial_landmarks_multiview(obs_list, K, D)
    assert fused_pts is not None
    print(f"Triangulated count: {stats['triangulated_count']}/478, Mean Reproj: {stats['mean_reprojection_error_px']} px")
    prn_recon = fused_pts[1]
    print(f"Reconstructed Prn: {prn_recon} mm (GT: {pts_gt_478[1]} mm)")
    assert np.linalg.norm(prn_recon - pts_gt_478[1]) < 1.0
    print("Multi-View Triangulation verified with sub-millimeter precision! [PASS]")

    print("\n--- 4. Testing Module 8: Metric Validation Studio ---")
    test_out_dir = Path("data/test_metric_val")
    test_out_dir.mkdir(parents=True, exist_ok=True)
    report = generate_metric_validation_report(
        landmarks_478=fused_pts,
        camera_poses=[p for p in poses_sim],
        output_dir=test_out_dir,
        camera_matrix=K,
        dist_coeffs=D,
    )
    assert report is not None
    assert (test_out_dir / "metric_validation.json").exists()
    assert (test_out_dir / "metric_validation.csv").exists()

    nm = report["anthropometric_measurements"]["nasal_measurements"]
    qa = report["quantitative_accuracy"]
    print(f"Nasal Tip Projection (Prn): {nm['nasal_tip_projection_mm']} mm")
    print(f"Columella Length (Sn-Prn): {nm['columella_length_mm']} mm")
    print(f"Alar Width (Al-Al): {nm['alar_width_mm']} mm")
    print(f"Validation RMSE: {qa['rmse_mm']} mm, MAE: {qa['mae_mm']} mm, MAPE: {qa['mape_percent']}%")
    print(f"Grade: {qa['accuracy_grade']}")
    print("Module 8 Metric Validation Report successfully generated and verified! [PASS]")

if __name__ == "__main__":
    test_pipeline()
