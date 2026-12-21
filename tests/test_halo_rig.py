"""
Unit Tests for Module 3 (Halo Rig & Non-Planar Multi-Marker Pose Solver)
Verifies:
1. Halo CAD definitions across pediatric & phantom presets.
2. 3D non-planar geometric condition numbers (guarantee against planar flip ambiguity).
3. Sub-pixel multi-marker solvePnP pose recovery from synthetic projections.
4. Strict surgical QC gating (reprojection RMS, visible count, max residual).
5. Temporal pose tracking & jump damping.
6. Metric depth anchoring for Depth Anything.
7. Halo exclusion mask & SAM negative prompt generation.
8. JSON CAD export/import cycle.
"""

import math
import os
import unittest
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
import cv2

from api.engines.cpu.pipeline.module3_halo_rig import (
    CraniofacialHaloRig,
    HaloPoseSolver,
    HaloTemporalTracker,
    MetricDepthAnchorEngine,
    HaloExclusionMaskGenerator,
)


class TestCraniofacialHaloRig(unittest.TestCase):

    def setUp(self):
        self.rig_infant = CraniofacialHaloRig(preset="pediatric_infant")
        self.rig_child = CraniofacialHaloRig(preset="pediatric_child")
        self.rig_adult = CraniofacialHaloRig(preset="adult_phantom")

        # Standard 4K Camera Matrix (e.g. iPhone / clinical 4K camera)
        self.w, self.h = 3840, 2160
        fx = fy = 3000.0
        cx = self.w / 2.0
        cy = self.h / 2.0
        self.K = np.array([
            [fx, 0.0, cx],
            [0.0, fy, cy],
            [0.0, 0.0, 1.0]
        ], dtype=np.float64)
        self.D = np.zeros((5, 1), dtype=np.float64)

    def test_cad_presets_and_markers(self):
        """Verify CAD definitions for 6 primary and 2 auxiliary markers."""
        for rig in [self.rig_infant, self.rig_child, self.rig_adult]:
            marker_ids = rig.get_marker_ids()
            self.assertEqual(len(marker_ids), 8, "Expected 8 markers (6 primary + 2 aux)")
            self.assertEqual(marker_ids, [0, 1, 2, 3, 4, 5, 6, 7])

            # Check non-planar condition number
            cond = rig.get_geometric_condition_number(marker_ids[:6])
            self.assertLess(cond, 10.0, f"Condition number {cond} too high; must be strongly 3D non-planar")

            # Check that markers 0-5 have primary size ~30mm
            for m_id in range(6):
                m = rig.markers[m_id]
                self.assertEqual(m.category, "primary")
                self.assertGreaterEqual(m.size_mm, 25.0)

            # Check that markers 6-7 have auxiliary size ~18mm
            for m_id in [6, 7]:
                m = rig.markers[m_id]
                self.assertEqual(m.category, "auxiliary")
                self.assertLess(m.size_mm, 22.0)

    def test_solve_pose_synthetic_perfect(self):
        """Verify perfect ground-truth pose recovery with sub-pixel precision."""
        solver = HaloPoseSolver(self.rig_child)

        # Ground truth pose: Camera 450mm in front of halo, tilted slightly down 10 deg
        true_rvec = np.array([[math.radians(10.0)], [math.radians(-5.0)], [math.radians(2.0)]], dtype=np.float64)
        true_tvec = np.array([[15.0], [-25.0], [450.0]], dtype=np.float64)

        # Generate synthetic 2D corner projections
        corners_list = []
        ids_list = []

        for m_id in range(6):  # First 6 markers visible
            corners_3d = self.rig_child.get_marker_corners_3d(m_id)
            proj, _ = cv2.projectPoints(corners_3d, true_rvec, true_tvec, self.K, self.D)
            corners_list.append(proj.reshape(1, 4, 2))
            ids_list.append(m_id)

        ids_arr = np.array(ids_list, dtype=np.int32).reshape(-1, 1)

        result = solver.solve_pose(corners_list, ids_arr, self.K, self.D)

        self.assertTrue(result.success)
        self.assertEqual(result.qc_status, "PASS")
        self.assertLess(result.reprojection_rms_px, 0.05, "RMS error should be near-zero on perfect data")
        self.assertLess(result.max_corner_residual_px, 0.1)
        self.assertEqual(result.visible_marker_count, 6)

        # Check recovered translation accuracy (< 0.1 mm error)
        t_err = np.linalg.norm(result.tvec - true_tvec)
        self.assertLess(t_err, 0.1, f"Translation error {t_err:.3f}mm exceeds 0.1mm tolerance")

    def test_qc_gating_noise_and_failures(self):
        """Verify surgical QC gating under noise, partial visibility, and failures."""
        solver = HaloPoseSolver(
            self.rig_child,
            strict_rms_threshold_px=0.35,
            warning_rms_threshold_px=0.55,
            min_visible_markers=3
        )

        true_rvec = np.array([[0.1], [0.0], [0.0]], dtype=np.float64)
        true_tvec = np.array([[0.0], [0.0], [400.0]], dtype=np.float64)

        # 1. Test fail on no markers
        res_empty = solver.solve_pose([], None, self.K, self.D)
        self.assertFalse(res_empty.success)
        self.assertEqual(res_empty.qc_status, "FAIL")

        # 2. Test warning on only 2 markers visible
        corners_list = []
        ids_list = [0, 1]
        for m_id in ids_list:
            corners_3d = self.rig_child.get_marker_corners_3d(m_id)
            proj, _ = cv2.projectPoints(corners_3d, true_rvec, true_tvec, self.K, self.D)
            corners_list.append(proj.reshape(1, 4, 2))
        res_few = solver.solve_pose(corners_list, np.array(ids_list), self.K, self.D)
        self.assertTrue(res_few.success)
        self.assertEqual(res_few.qc_status, "WARNING")
        self.assertIn("Visible markers (2) below optimal", res_few.qc_messages[0])

        # 3. Test noise exceeding tolerance
        corners_list_noisy = []
        ids_list_4 = [0, 1, 2, 3]
        for m_id in ids_list_4:
            corners_3d = self.rig_child.get_marker_corners_3d(m_id)
            proj, _ = cv2.projectPoints(corners_3d, true_rvec, true_tvec, self.K, self.D)
            # Add severe 2.5px noise
            noisy_proj = proj + np.random.normal(0, 2.5, proj.shape)
            corners_list_noisy.append(noisy_proj.reshape(1, 4, 2))
        res_noisy = solver.solve_pose(corners_list_noisy, np.array(ids_list_4), self.K, self.D)
        self.assertTrue(res_noisy.success)
        self.assertEqual(res_noisy.qc_status, "FAIL")
        self.assertGreater(res_noisy.reprojection_rms_px, 0.55)

    def test_temporal_tracker_smoothing_and_damping(self):
        """Verify temporal tracker smooths motion and damps abrupt jump anomalies."""
        tracker = HaloTemporalTracker(smoothing_alpha=0.6, max_jump_rot_deg=5.0, max_jump_trans_mm=10.0)
        solver = HaloPoseSolver(self.rig_child)

        rvec0 = np.array([[0.0], [0.0], [0.0]], dtype=np.float64)
        tvec0 = np.array([[0.0], [0.0], [400.0]], dtype=np.float64)

        # Frame 0
        corners0 = [cv2.projectPoints(self.rig_child.get_marker_corners_3d(i), rvec0, tvec0, self.K, self.D)[0].reshape(1, 4, 2) for i in range(4)]
        p0 = solver.solve_pose(corners0, np.array([0, 1, 2, 3]), self.K, self.D)
        s0 = tracker.update(p0)
        self.assertAlmostEqual(s0.tvec[2, 0], 400.0, places=1)

        # Frame 1: Small smooth movement (+2mm in Z)
        tvec1 = np.array([[0.0], [0.0], [402.0]], dtype=np.float64)
        corners1 = [cv2.projectPoints(self.rig_child.get_marker_corners_3d(i), rvec0, tvec1, self.K, self.D)[0].reshape(1, 4, 2) for i in range(4)]
        p1 = solver.solve_pose(corners1, np.array([0, 1, 2, 3]), self.K, self.D)
        s1 = tracker.update(p1)
        # Should be smoothed: 0.6 * 402 + 0.4 * 400 = 401.2
        self.assertAlmostEqual(s1.tvec[2, 0], 401.2, places=1)

        # Frame 2: Outlier / Anomaly (+35mm sudden jump!)
        tvec2 = np.array([[0.0], [0.0], [437.0]], dtype=np.float64)
        corners2 = [cv2.projectPoints(self.rig_child.get_marker_corners_3d(i), rvec0, tvec2, self.K, self.D)[0].reshape(1, 4, 2) for i in range(4)]
        p2 = solver.solve_pose(corners2, np.array([0, 1, 2, 3]), self.K, self.D)
        s2 = tracker.update(p2)
        # Should detect jump and damp heavily (0.8 * 401.2 + 0.2 * 437 = ~408.3, NOT 437)
        self.assertEqual(s2.qc_status, "WARNING")
        self.assertIn("Temporal jump detected", s2.qc_messages[-1])
        self.assertLess(s2.tvec[2, 0], 415.0)

    def test_metric_depth_anchors(self):
        """Verify metric depth anchors produce exact millimeter depths."""
        solver = HaloPoseSolver(self.rig_child)
        anchor_engine = MetricDepthAnchorEngine(self.rig_child)

        rvec = np.array([[0.0], [0.0], [0.0]], dtype=np.float64)
        tvec = np.array([[0.0], [0.0], [500.0]], dtype=np.float64)

        corners = [cv2.projectPoints(self.rig_child.get_marker_corners_3d(i), rvec, tvec, self.K, self.D)[0].reshape(1, 4, 2) for i in range(4)]
        pose = solver.solve_pose(corners, np.array([0, 1, 2, 3]), self.K, self.D)

        anchors = anchor_engine.compute_anchors(pose, self.K, self.D)
        self.assertEqual(len(anchors["pixel_coords"]), 16)  # 4 markers * 4 corners
        self.assertEqual(len(anchors["metric_depths_mm"]), 16)

        # All depths should be approximately 500mm +/- halo radius (450-550mm)
        for d in anchors["metric_depths_mm"]:
            self.assertGreater(d, 400.0)
            self.assertLess(d, 600.0)

    def test_exclusion_mask_and_json_io(self):
        """Verify halo exclusion mask and JSON serialization."""
        mask_gen = HaloExclusionMaskGenerator(self.rig_child, buffer_px=10)
        solver = HaloPoseSolver(self.rig_child)

        rvec = np.array([[0.0], [0.0], [0.0]], dtype=np.float64)
        tvec = np.array([[0.0], [0.0], [450.0]], dtype=np.float64)

        corners = [cv2.projectPoints(self.rig_child.get_marker_corners_3d(i), rvec, tvec, self.K, self.D)[0].reshape(1, 4, 2) for i in range(4)]
        pose = solver.solve_pose(corners, np.array([0, 1, 2, 3]), self.K, self.D)

        mask, boxes = mask_gen.generate_exclusion_mask(pose, (self.h, self.w), self.K, self.D)
        self.assertEqual(mask.shape, (self.h, self.w))
        self.assertEqual(len(boxes), 4)
        self.assertGreater(np.count_nonzero(mask), 0)

        # Test JSON round-trip
        tmp_json = "tmp_halo_test.json"
        try:
            self.rig_child.save_to_json(tmp_json)
            new_rig = CraniofacialHaloRig(custom_cad_file=tmp_json)
            self.assertEqual(new_rig.get_marker_ids(), self.rig_child.get_marker_ids())
        finally:
            if os.path.exists(tmp_json):
                os.remove(tmp_json)


if __name__ == "__main__":
    unittest.main()
