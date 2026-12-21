"""
Unit Test: Kiểm Định Thuật Toán Thẩm Định Độ Lặp Lại Quét 3D Sọ Mặt (Module 8B)
Kiểm tra độ chính xác của ICP alignment, Surface-to-surface deviation, Landmark repeatability, và Dahlberg reliability.
"""

import sys
import unittest
import numpy as np
import open3d as o3d
from pathlib import Path

# Add project root and cpu pipeline to path
from api.engines.cpu.pipeline.module8b_scan_repeatability import (
    align_scans_rigid,
    compute_surface_to_surface_deviations,
    compute_landmark_repeatability,
    compute_anthropometric_reliability,
    evaluate_repeatability_grade,
    generate_colored_heatmap_obj,
    run_full_scan_repeatability_audit,
)


class TestScanRepeatability(unittest.TestCase):
    def setUp(self):
        # Tạo mô hình hình cầu chuẩn đại diện cho khuôn mặt (bán kính 80mm)
        self.mesh_a = o3d.geometry.TriangleMesh.create_sphere(radius=80.0, resolution=24)
        self.mesh_a.compute_vertex_normals()

        # Tạo mốc giải phẫu giả lập trên bề mặt
        self.landmarks_a = {
            "N": [0.0, 40.0, 70.0],
            "Prn": [0.0, 15.0, 78.0],
            "Sn": [0.0, 0.0, 80.0],
            "En_R": [-16.0, 35.0, 65.0],
            "En_L": [16.0, 35.0, 65.0],
            "Al_R": [-18.0, 5.0, 70.0],
            "Al_L": [18.0, 5.0, 70.0],
            "Cph_R": [-6.0, -8.0, 75.0],
            "Cph_L": [6.0, -8.0, 75.0],
        }

        self.metrics_a = {
            "cleft_width_mm": 8.50,
            "philtrum_length_mm": 12.40,
            "nasal_projection_mm": 18.20,
            "intercanthal_distance_mm": 32.00,
        }

    def test_identity_repeatability(self):
        """Kiểm thử tính đồng nhất (Identity): Mô hình so sánh với chính nó phải đạt sai số 0."""
        mesh_b = o3d.geometry.TriangleMesh(self.mesh_a)
        landmarks_b = dict(self.landmarks_a)
        metrics_b = dict(self.metrics_a)

        report = run_full_scan_repeatability_audit(
            mesh_or_path_a=self.mesh_a,
            mesh_or_path_b=mesh_b,
            landmarks_a=self.landmarks_a,
            landmarks_b=landmarks_b,
            metrics_a=self.metrics_a,
            metrics_b=metrics_b,
        )

        surf = report["surface_deviations"]
        self.assertAlmostEqual(surf["rmse_mm"], 0.0, places=2)
        self.assertAlmostEqual(surf["mad_mm"], 0.0, places=2)
        self.assertEqual(surf["percent_under_05mm"], 100.0)

        lms = report["landmark_repeatability"]
        self.assertAlmostEqual(lms["mean_landmark_error_mm"], 0.0, places=2)

        anthro = report["anthropometric_reliability"]
        self.assertAlmostEqual(anthro["dahlberg_error_mm"], 0.0, places=2)

        grade = report["repeatability_grade"]
        self.assertIn("HẠNG A+", grade["tier"])
        self.assertTrue(grade["is_acceptable_for_vsp"])
        self.assertIn("# Craniofacial Scan Repeatability", report["heatmap_obj_text"])

    def test_rigid_transformation_recovery(self):
        """Kiểm thử khả năng phục hồi khi mô hình bị xoay và tịnh tiến ngẫu nhiên trong không gian."""
        mesh_b = o3d.geometry.TriangleMesh(self.mesh_a)
        # Xoay 12 độ quanh trục Z và tịnh tiến [10, -8, 15] mm
        angle = np.radians(12.0)
        c, s = np.cos(angle), np.sin(angle)
        R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        t = np.array([10.0, -8.0, 15.0])

        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = t
        mesh_b.transform(T)

        landmarks_b = {}
        for k, pt in self.landmarks_a.items():
            p_rot = R @ np.array(pt) + t
            landmarks_b[k] = p_rot.tolist()

        align_res = align_scans_rigid(self.mesh_a, mesh_b, self.landmarks_a, landmarks_b)
        aligned_b = align_res["aligned_mesh_b"]

        devs = compute_surface_to_surface_deviations(self.mesh_a, aligned_b)
        # Sau khi ICP hồi quy, sai số bề mặt phải cực nhỏ (< 0.1 mm)
        self.assertLess(devs["rmse_mm"], 0.10)
        self.assertGreaterEqual(devs["percent_under_05mm"], 98.0)

    def test_localized_deformation_detection(self):
        """Kiểm thử phát hiện biến dạng cục bộ: Vùng bị đẩy lồi 1.5mm phải được phát hiện trên bề mặt."""
        mesh_b = o3d.geometry.TriangleMesh(self.mesh_a)
        verts = np.asarray(mesh_b.vertices)
        # Thêm biến dạng 1.5mm vào các đỉnh ở vùng trung tâm (Z > 75)
        bump_mask = verts[:, 2] > 75.0
        verts[bump_mask, 2] += 1.5
        mesh_b.vertices = o3d.utility.Vector3dVector(verts)
        mesh_b.compute_vertex_normals()

        devs = compute_surface_to_surface_deviations(self.mesh_a, mesh_b)
        # Sai số tối đa phải ghi nhận biến dạng >= 1.3 mm
        self.assertGreaterEqual(devs["max_deviation_mm"], 1.30)
        self.assertGreater(devs["rmse_mm"], 0.10)

    def test_dahlberg_and_reliability_statistics(self):
        """Kiểm thử công thức sai số Dahlberg và CV%."""
        metrics_b = {
            "cleft_width_mm": 8.80,         # chênh lệch 0.3mm
            "philtrum_length_mm": 12.10,     # chênh lệch 0.3mm
            "nasal_projection_mm": 18.00,    # chênh lệch 0.2mm
            "intercanthal_distance_mm": 32.20, # chênh lệch 0.2mm
        }
        res = compute_anthropometric_reliability(self.metrics_a, metrics_b)
        # diffs: [0.3, -0.3, -0.2, 0.2] -> diff^2 = [0.09, 0.09, 0.04, 0.04] -> sum = 0.26
        # Dahlberg = sqrt(0.26 / (2*4)) = sqrt(0.0325) ≈ 0.180 mm
        self.assertAlmostEqual(res["dahlberg_error_mm"], 0.180, places=2)
        self.assertLess(res["mean_cv_percent"], 2.5)  # Rất ổn định < 2.5%


if __name__ == "__main__":
    unittest.main()
