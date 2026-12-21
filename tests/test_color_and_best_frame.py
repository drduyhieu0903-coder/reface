import os
import sys
import unittest
import numpy as np
import cv2
import tempfile
import shutil
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from api.engines.cpu.pipeline.module3b_camera_calibration import select_optimal_camera_viewpoint
from api.engines.cpu.asymmetry_engine.multi_view_cpu_refiner import (
    select_4view_clinical_keyframes,
    densify_deformed_surface_cpu,
    export_textured_mesh_with_clean_skin,
)


class TestColorAndBestFrameSelection(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_optimal_camera_rejects_tilted_and_open_mouth_frame(self):
        """
        Verify that Frame 400 (Pitch 161 deg, Roll 97 deg, open mouth) is heavily penalized
        and a true upright frontal frame with closed mouth wins.
        """
        # Bad frame (Frame 400 scenario: child tilted back looking at ceiling, open mouth)
        # Pitch = 161 deg, Roll = 97 deg, Yaw = 19 deg
        R_bad, _ = cv2.Rodrigues(np.array([np.radians(161.0), np.radians(19.0), np.radians(97.0)]))
        tvec_bad = np.array([[0.0], [0.0], [500.0]])
        
        # Good frame (Upright frontal, eye level, neutral, closed mouth)
        # Pitch = 2 deg, Roll = 0 deg, Yaw = 3 deg
        R_good, _ = cv2.Rodrigues(np.array([np.radians(2.0), np.radians(3.0), np.radians(0.5)]))
        tvec_good = np.array([[0.0], [0.0], [500.0]])

        # 478 dummy landmarks for open mouth vs closed mouth
        # MAR: (||p13 - p14||) / (||p61 - p291||)
        lms_bad_open_mouth = np.zeros((478, 2), dtype=np.float32)
        lms_bad_open_mouth[61] = [100.0, 200.0]
        lms_bad_open_mouth[291] = [200.0, 200.0] # mouth width = 100
        lms_bad_open_mouth[13] = [150.0, 180.0]
        lms_bad_open_mouth[14] = [150.0, 210.0] # mouth height = 30 -> MAR = 0.30 (wide open)
        # Tilted eyes
        lms_bad_open_mouth[33] = [120.0, 100.0]
        lms_bad_open_mouth[263] = [180.0, 160.0] # roll tilt

        lms_good_closed = np.zeros((478, 2), dtype=np.float32)
        lms_good_closed[61] = [100.0, 200.0]
        lms_good_closed[291] = [200.0, 200.0] # mouth width = 100
        lms_good_closed[13] = [150.0, 198.0]
        lms_good_closed[14] = [150.0, 202.0] # mouth height = 4 -> MAR = 0.04 (closed)
        lms_good_closed[33] = [120.0, 100.0]
        lms_good_closed[263] = [180.0, 100.0] # horizontal eye line

        frames_summary = [
            {
                "frame_index": 400,
                "frame_path": "frame_00400.jpg",
                "sharpness_laplacian_var": 125.0, # even with high sharpness
                "rvec": cv2.Rodrigues(R_bad)[0],
                "tvec": tvec_bad,
                "reprojection_error_px": 0.20,
                "is_valid": True,
            },
            {
                "frame_index": 150,
                "frame_path": "frame_00150.jpg",
                "sharpness_laplacian_var": 85.0,
                "rvec": cv2.Rodrigues(R_good)[0],
                "tvec": tvec_good,
                "reprojection_error_px": 0.25,
                "is_valid": True,
            }
        ]

        landmarks_meta = [
            {"frame_index": 400, "frame_path": "frame_00400.jpg", "lms_2d": lms_bad_open_mouth, "R_head": R_bad},
            {"frame_index": 150, "frame_path": "frame_00150.jpg", "lms_2d": lms_good_closed, "R_head": R_good},
        ]

        opt_cam = select_optimal_camera_viewpoint(
            frames_summary,
            landmarks_metadata=landmarks_meta,
        )

        self.assertIsNotNone(opt_cam)
        self.assertEqual(opt_cam["best_frame_index"], 150, "Upright closed-mouth frame should win over tilted open-mouth frame 400")

    def test_optimal_camera_penalizes_open_mouth_same_orientation(self):
        """Verify select_optimal_camera_viewpoint gives higher score to closed mouth vs open mouth with identical pose."""
        lms_closed = np.zeros((478, 2), dtype=np.float32)
        lms_closed[61] = [100.0, 200.0]
        lms_closed[291] = [200.0, 200.0]
        lms_closed[13] = [150.0, 198.0]
        lms_closed[14] = [150.0, 202.0]
        lms_closed[33] = [120.0, 100.0]
        lms_closed[263] = [180.0, 100.0]

        lms_open = lms_closed.copy()
        lms_open[13] = [150.0, 185.0]
        lms_open[14] = [150.0, 215.0] # MAR = 0.30

        R_front = np.eye(3)
        tvec = np.array([[0.0], [0.0], [500.0]])

        frames = [
            {"frame_index": 1, "frame_path": "closed.jpg", "sharpness_laplacian_var": 100.0, "rvec": cv2.Rodrigues(R_front)[0], "tvec": tvec, "reprojection_error_px": 0.2, "is_valid": True},
            {"frame_index": 2, "frame_path": "open.jpg", "sharpness_laplacian_var": 100.0, "rvec": cv2.Rodrigues(R_front)[0], "tvec": tvec, "reprojection_error_px": 0.2, "is_valid": True},
        ]
        meta = [
            {"frame_index": 1, "frame_path": "closed.jpg", "lms_2d": lms_closed, "R_head": R_front},
            {"frame_index": 2, "frame_path": "open.jpg", "lms_2d": lms_open, "R_head": R_front},
        ]

        opt = select_optimal_camera_viewpoint(frames, landmarks_metadata=meta)
        self.assertEqual(opt["best_frame_index"], 1, "Closed mouth frame must win over open mouth frame with identical pose")

    def test_multi_view_refiner_selects_clinical_views_with_preference(self):
        """Verify select_4view_clinical_keyframes respects frontal_preferred_path and filters open mouth."""
        cand_list = []
        # Frame 1: preferred frontal closed mouth
        cand_list.append({
            "frame_idx": 1,
            "frame_path": "path_front_good.jpg",
            "frame_bgr": np.zeros((100, 100, 3), dtype=np.uint8),
            "landmarks_px": np.zeros((478, 2)),
            "rvec": np.zeros((3, 1)),
            "tvec_mm": np.array([[0], [0], [500]]),
            "scale_mm_px": 0.5,
            "pnp_error_px": 0.2,
            "R_head": np.eye(3),
        })
        # Frame 2: right profile (yaw ~ -45)
        R_r, _ = cv2.Rodrigues(np.array([0.0, np.radians(-45.0), 0.0]))
        cand_list.append({
            "frame_idx": 2,
            "frame_path": "path_right.jpg",
            "frame_bgr": np.zeros((100, 100, 3), dtype=np.uint8),
            "landmarks_px": np.zeros((478, 2)),
            "rvec": np.zeros((3, 1)),
            "tvec_mm": np.array([[0], [0], [500]]),
            "scale_mm_px": 0.5,
            "pnp_error_px": 0.2,
            "R_head": R_r,
        })

        sel_views = select_4view_clinical_keyframes(cand_list, frontal_preferred_path="path_front_good.jpg")
        self.assertIn("frontal", sel_views)
        self.assertEqual(sel_views["frontal"]["frame_path"], "path_front_good.jpg")

    def test_densify_and_export_textured_mesh_has_rich_color(self):
        """Verify densify and export generates OBJ with RGB vertex colors, VT coordinates, MTL, and texture PNG."""
        # 478 mock vertices forming a planar patch
        verts_478 = np.zeros((478, 3), dtype=np.float64)
        lms_2d = np.zeros((478, 2), dtype=np.float64)
        for i in range(478):
            verts_478[i] = [float(i % 22) * 5.0, float(i // 22) * 5.0, 10.0]
            lms_2d[i] = [float(i % 22) * 20.0 + 50.0, float(i // 22) * 20.0 + 50.0]

        # Authentic human skin tone (warm peachy tone: B=140, G=170, R=220)
        clean_skin = np.full((600, 600, 3), (140, 170, 220), dtype=np.uint8)

        dense_v, dense_f, valid_mask, dense_colors, dense_uvs = densify_deformed_surface_cpu(
            vertices_478_mm=verts_478,
            landmarks_2d_px=lms_2d,
            clean_skin_bgr=clean_skin,
            subdivision_levels=1,
        )

        self.assertGreater(len(dense_v), 478)
        self.assertEqual(len(dense_colors), len(dense_v))
        self.assertEqual(len(dense_uvs), len(dense_v))

        # Check that sampled colors match the input skin tone (R > G > B)
        mean_color = np.mean(dense_colors, axis=0)
        self.assertAlmostEqual(mean_color[0], 220.0 / 255.0, delta=0.05) # Red
        self.assertAlmostEqual(mean_color[1], 170.0 / 255.0, delta=0.05) # Green
        self.assertAlmostEqual(mean_color[2], 140.0 / 255.0, delta=0.05) # Blue

        # Export textured mesh
        out_obj = os.path.join(self.temp_dir, "test_face.obj")
        export_res = export_textured_mesh_with_clean_skin(
            output_obj_path=out_obj,
            vertices=dense_v,
            faces=dense_f,
            vertex_colors=dense_colors,
            uvs=dense_uvs,
            normals=np.zeros_like(dense_v),
            clean_skin_bgr=clean_skin,
            workspace_dir=self.temp_dir,
        )

        self.assertTrue(os.path.exists(out_obj))
        self.assertTrue(os.path.exists(export_res["mtl_path"]))
        self.assertTrue(os.path.exists(export_res["texture_path"]))

        # Check OBJ content
        with open(out_obj, "r", encoding="utf-8") as f:
            obj_content = f.read()

        self.assertIn("mtllib", obj_content)
        self.assertIn("usemtl face_texture_material", obj_content)
        self.assertIn("vt ", obj_content)

        # Check vertex lines have RGB color: "v x y z r g b"
        v_lines = [l for l in obj_content.splitlines() if l.startswith("v ")]
        self.assertGreater(len(v_lines), 0)
        first_v = v_lines[0].split()
        self.assertEqual(len(first_v), 7, "Vertex line in OBJ must contain x, y, z, r, g, b")


if __name__ == "__main__":
    unittest.main()
