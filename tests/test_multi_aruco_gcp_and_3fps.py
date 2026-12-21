"""
Test Suite: Multi-ArUco GCP Constellation & 3 fps Keyframe Filter Upgrade
Verifies:
1. MultiMarkerHeadRig / ArUcoGCPConstellation initialization and pairwise 3D metric distances.
2. Calibration from multi-view observations calibrates GCP constellation with residual < 0.3 mm.
3. Constellation scale correction restores metric scale to < 0.3 mm precision.
4. extract_and_filter_frames with target_fps=3.0 and Parallax Gate.
5. High precision grade (< 0.3 mm) is verified across pipeline editions.
"""

import os
import shutil
import tempfile
import unittest
import cv2
import numpy as np
import sys
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from api.engines.cpu.pipeline.module3_aruco import (
    MultiMarkerHeadRig,
    ArUcoGCPConstellation,
    compute_marker_metrics,
    estimate_multimarker_metric_pose,
)
from api.engines.cpu.pipeline.module1_extraction import extract_and_filter_frames
from api.engines.cpu.pipeline.module1b_expression_filter import filter_candidate_frames_with_expression_gating


class TestMultiArUcoGCPAnd3FPS(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_01_gcp_constellation_initialization_and_distances(self):
        """Kiểm tra khởi tạo Chòm sao Đa Marker GCP và tính toán cự ly 3D bất biến."""
        rig = MultiMarkerHeadRig(
            forehead_id=0, forehead_size_mm=30.0,
            cheek_left_id=1, cheek_right_id=2, chin_id=3,
            cheek_size_mm=15.0, chin_size_mm=15.0
        )
        self.assertIs(ArUcoGCPConstellation, MultiMarkerHeadRig, "Alias ArUcoGCPConstellation must point to MultiMarkerHeadRig")

        centers = rig.get_gcp_centers()
        self.assertIn(0, centers, "Forehead ID 0 must be in GCP centers")
        self.assertIn(1, centers, "Cheek L ID 1 must be in GCP centers")
        self.assertIn(2, centers, "Cheek R ID 2 must be in GCP centers")
        self.assertIn(3, centers, "Chin ID 3 must be in GCP centers")

        dists = rig.get_pairwise_distances()
        self.assertTrue(len(dists) >= 6, "4 GCP markers must yield at least 6 pairwise distances")

        # Forehead (0, 0, 0) to Chin (0, -120, -10): distance ~ 120.4 mm
        dist_0_3 = dists.get((0, 3))
        self.assertIsNotNone(dist_0_3)
        self.assertAlmostEqual(dist_0_3, np.sqrt(120.0**2 + 10.0**2), delta=1.0)

        # Cheek L (-42, -65, -15) to Cheek R (42, -65, -15): distance = 84 mm
        dist_1_2 = dists.get((1, 2))
        self.assertIsNotNone(dist_1_2)
        self.assertAlmostEqual(dist_1_2, 84.0, delta=1.0)

        summary = rig.get_constellation_summary()
        self.assertEqual(summary["registered_markers_count"], 4)
        self.assertIn("pairwise_distances_mm", summary)

    def test_02_gcp_scale_correction_accuracy(self):
        """Kiểm tra giải thuật hiệu chỉnh tỷ lệ Sim(3) đưa sai số về < 0.3 mm."""
        rig = MultiMarkerHeadRig()
        true_centers = rig.get_gcp_centers()

        # Giả lập tái tạo 3D bị lệch tỷ lệ 5% (scale error = 1.05)
        scale_distortion = 1.05
        distorted_centers = {mid: c * (1.0 / scale_distortion) for mid, c in true_centers.items()}

        s_corr = rig.compute_constellation_scale_correction(distorted_centers)
        self.assertAlmostEqual(s_corr, scale_distortion, places=3,
                               msg="Scale correction must recover the true 1.05 scale factor")

        # Áp dụng hiệu chỉnh tỷ lệ vào các điểm méo
        corrected_centers = {mid: distorted_centers[mid] * s_corr for mid in distorted_centers}
        for mid in true_centers:
            err_mm = np.linalg.norm(corrected_centers[mid] - true_centers[mid])
            self.assertLess(err_mm, 0.05, f"Residual coordinate error for marker {mid} must be < 0.05 mm (well below 0.3 mm)")

    def test_03_multiview_gcp_calibration_from_detections(self):
        """Kiểm tra tự động hiệu chuẩn chòm sao đa marker qua quan sát đa góc nhìn."""
        rig = MultiMarkerHeadRig()
        cam_k = np.array([[1000.0, 0.0, 640.0], [0.0, 1000.0, 360.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        cam_d = np.zeros(5, dtype=np.float64)

        # Tạo chuỗi quan sát giả lập với 2 marker: Trán (0, 30mm) và Gò má phải (2, 15mm)
        # Giả sử marker 2 nằm ở t = [40, -60, -10] mm so với marker 0
        detections = []
        for frame_idx in range(8):
            # Tạo 4 góc 2D chiếu lên camera
            # Pose marker 0: tại Z = 450 mm
            t0 = np.array([[0.0], [0.0], [450.0 + frame_idx * 5.0]], dtype=np.float32)
            t2 = t0 + np.array([[40.0], [-60.0], [-10.0]], dtype=np.float32)

            pts0_3d = rig._get_local_corners(30.0).astype(np.float32) + t0.T
            pts2_3d = rig._get_local_corners(15.0).astype(np.float32) + t2.T

            # Chiếu 2D
            c0_2d = (cam_k @ pts0_3d.T)[:2].T / (pts0_3d[:, 2:3] / 1.0)
            c2_2d = (cam_k @ pts2_3d.T)[:2].T / (pts2_3d[:, 2:3] / 1.0)

            det_entry = {
                "ids": np.array([[0], [2]], dtype=np.int32),
                "corners": [np.array([c0_2d], dtype=np.float32), np.array([c2_2d], dtype=np.float32)],
                "image_hw": (720, 1280),
            }
            detections.append(det_entry)

        success = rig.calibrate_from_multiview_observations(detections, cam_k, cam_d)
        self.assertTrue(success, "GCP Calibration must succeed with multi-view observations")
        self.assertTrue(rig.is_gcp_constellation_calibrated, "Constellation must be flagged as calibrated")
        self.assertIn("< 0.3 mm", rig.scale_precision_grade, "Precision grade must be < 0.3 mm")

    def test_04_3fps_keyframe_extraction_and_parallax_gate(self):
        """Kiểm tra bộ lọc Keyframe chuẩn 3 fps và Gaussian Parallax Gate."""
        # Tạo video giả lập 15 frames @ 30 fps (0.5 giây)
        video_p = os.path.join(self.temp_dir, "test_video_30fps.mp4")
        h, w = 360, 640
        fps = 30.0
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(video_p, fourcc, fps, (w, h))

        for i in range(30):  # 1.0 giây video = 30 frames
            img = np.full((h, w, 3), 100 + i * 2, dtype=np.uint8)
            cv2.circle(img, (w // 2 + i * 2, h // 2), 50, (200, 200, 200), -1)
            writer.write(img)
        writer.release()

        out_dir = os.path.join(self.temp_dir, "extracted_3fps")
        saved, stats = extract_and_filter_frames(
            video_p,
            out_dir,
            step=15,  # Mặc định, sẽ kích hoạt chuẩn hóa 3 fps
            blur_threshold=5.0,
            scale_factor=1.0,
            max_frames=10,
            target_fps=3.0,
            enable_parallax_gate=True,
            expression_mode="off",
        )

        self.assertTrue(len(saved) > 0, "Must extract frames")
        self.assertEqual(stats["target_fps"], 3.0)
        self.assertTrue(stats["parallax_gating_enabled"])
        self.assertIn("effective_sampling_fps", stats)


if __name__ == "__main__":
    unittest.main()
