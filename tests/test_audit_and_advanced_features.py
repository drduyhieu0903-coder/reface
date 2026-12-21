"""
Unit Tests for Facial Audit and Advanced Clinical Features:
1. Pronasale ROI sphere crop in Tukey ICP (eliminating neck/ear/hair outliers).
2. Normal philtrum vs cleft defect classifier (depth continuity + columella deviation).
3. Watertight solid mesh extrusion for direct 3D printing (is_watertight == True).
4. 2D cross-sectional axial contour slicing (Pronasale, Philtrum, Zygoma).
5. Multi-view FPS clinical keyframe selection (3-5 perspectives).
"""

import unittest
import numpy as np
import trimesh
from api.engines.cpu.asymmetry_engine import (
    robust_tukey_mirror_icp,
    classify_philtrum_or_cleft,
    extrude_watertight_solid_mesh,
    create_cross_sectional_contours_figure,
    AsymmetryResult,
)
from api.engines.cpu.asymmetry_engine.multi_view_cpu_refiner import (
    select_4view_clinical_keyframes,
)


class TestAuditAndAdvancedFeatures(unittest.TestCase):
    def test_pronasale_roi_crop_reduces_outliers(self):
        """Verify that Pronasale ROI sphere crop restricts registration to cranial face."""
        # Create a synthetic face (hemisphere centered at [0, 0, 0])
        n_face = 500
        u = np.random.uniform(0, 2 * np.pi, n_face)
        v = np.random.uniform(0, np.pi / 2, n_face)
        r = 60.0
        face_x = r * np.sin(v) * np.cos(u)
        face_y = r * np.sin(v) * np.sin(u)
        face_z = r * np.cos(v)
        face_pts = np.column_stack([face_x, face_y, face_z])

        # Add asymmetric peripheral outliers (neck, hair, shoulder ONLY on the right side at Y < -120)
        n_outliers = 150
        outliers_x = np.random.uniform(30, 100, n_outliers)
        outliers_y = np.random.uniform(-180, -120, n_outliers)
        outliers_z = np.random.uniform(-50, 0, n_outliers)
        outlier_pts = np.column_stack([outliers_x, outliers_y, outliers_z])

        all_pts = np.vstack([face_pts, outlier_pts])
        prn_center = np.array([0.0, 0.0, 60.0])

        # 1. Without Pronasale ROI crop (radius = 9999mm)
        _, _, metrics_no_crop = robust_tukey_mirror_icp(
            all_pts, roi_center_mm=prn_center, roi_radius_mm=9999.0
        )
        # 2. With Pronasale ROI crop R = 90.0 mm
        _, _, metrics_with_crop = robust_tukey_mirror_icp(
            all_pts, roi_center_mm=prn_center, roi_radius_mm=90.0
        )

        # With crop, Tukey RMSD and HD95 must be significantly lower than without crop
        self.assertLess(
            metrics_with_crop["rmsd_mm"],
            metrics_no_crop["rmsd_mm"],
            "Pronasale ROI crop must eliminate peripheral outlier inflation!",
        )
        self.assertLess(metrics_with_crop["hd95_mm"], metrics_no_crop["hd95_mm"])

    def test_classify_philtrum_normal_vs_cleft(self):
        """Verify differentiation between normal continuous philtrum and cleft defect."""
        # 1. Normal subject: columella angle = 0.8 deg < 3.0 deg
        pts_normal = {
            37: np.array([6.5, -20.0, 10.0]),   # cphR
            267: np.array([-6.5, -20.0, 10.0]), # cphL
        }
        res_norm = classify_philtrum_or_cleft(pts_normal, columella_deviation_deg=0.8)
        self.assertFalse(res_norm["is_cleft"])
        self.assertIn("Philtrum Width (Normal)", res_norm["label_en"])
        self.assertIn("Bình thường", res_norm["label_vi"])

        # 2. Cleft lip subject: deviated columella (7.5 deg >= 3.0 deg)
        pts_cleft = {
            37: np.array([7.0, -20.0, 10.0]),
            267: np.array([-7.0, -20.0, 10.0]),
        }
        res_cleft = classify_philtrum_or_cleft(pts_cleft, columella_deviation_deg=7.5)
        self.assertTrue(res_cleft["is_cleft"])
        self.assertIn("Cleft Lip Defect Width", res_cleft["label_en"])
        self.assertIn("Dị tật", res_cleft["label_vi"])
        self.assertGreater(res_cleft["alveolar_cleft_gap_mm"], 0.0)

    def test_watertight_solid_mesh_extrusion(self):
        """Verify that open surface mesh is extruded into a 100% watertight solid manifold."""
        x = np.linspace(-30, 30, 25)
        y = np.linspace(-40, 40, 25)
        xx, yy = np.meshgrid(x, y)
        zz = -(xx**2 + yy**2) / 60.0
        verts = np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()])

        faces = []
        nx, ny = len(x), len(y)
        for i in range(ny - 1):
            for j in range(nx - 1):
                p0 = i * nx + j
                p1 = p0 + 1
                p2 = p0 + nx
                p3 = p2 + 1
                faces.append([p0, p1, p2])
                faces.append([p1, p3, p2])
        faces = np.array(faces, dtype=np.int32)

        open_mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
        self.assertFalse(open_mesh.is_watertight, "Initial surface mesh must be open!")

        solid = extrude_watertight_solid_mesh(open_mesh, thickness_mm=2.5)

        self.assertTrue(solid.is_watertight, "Extruded mesh must be 100% watertight solid manifold!")
        self.assertGreater(solid.volume, 0.0, "Extruded solid must have positive volume!")
        self.assertEqual(len(solid.vertices), 2 * len(verts), "Solid must double the vertex count!")

    def test_2d_cross_sectional_contours(self):
        """Verify generation of 2D axial comparison contours at Pronasale, Philtrum, and Zygoma."""
        u = np.linspace(0, np.pi, 20)
        v = np.linspace(0, np.pi, 20)
        x = 50.0 * np.outer(np.sin(u), np.cos(v)).ravel()
        y = 70.0 * np.outer(np.sin(u), np.sin(v)).ravel()
        z = 40.0 * np.outer(np.cos(u), np.ones_like(v)).ravel()
        verts = np.column_stack([x, y, z])
        faces = np.array([[0, 1, 2], [1, 3, 2]], dtype=np.int32)
        d_vals = np.zeros(len(verts), dtype=np.float32)

        landmarks = {
            "Pronasale": np.array([0.0, 10.0, 35.0]),
            "Subnasale": np.array([0.0, -10.0, 20.0]),
            "Glabella": np.array([0.0, 45.0, 25.0]),
        }

        asym_res = AsymmetryResult(
            vertices=verts,
            faces=faces,
            uv=None,
            d_values=d_vals,
            fas=95.0,
            rmse=1.2,
            threshold=1.5,
            icp_fitness=0.99,
            icp_rmse=0.8,
            icp_ok=True,
            rotation=np.eye(3),
            origin=np.zeros(3),
            d_vectors=np.zeros_like(verts),
            extra={"landmarks_t": landmarks},
        )

        for lvl in ["pronasale", "philtrum", "zygoma"]:
            fig = create_cross_sectional_contours_figure(result=asym_res, landmarks=landmarks, slice_level=lvl)
            self.assertIsNotNone(fig)
            self.assertGreater(len(fig.data), 0, f"Figure must contain traces for level {lvl}!")

    def test_farthest_point_sampling_keyframes(self):
        """Verify that multi-view clinical keyframe selection returns diverse clinical perspectives."""
        frames = []
        # Frontal frames
        for i in range(10):
            frames.append({
                "frame_idx": i,
                "blur_score": 120.0,
                "yaw_deg": np.random.uniform(-4, 4),
                "pitch_deg": np.random.uniform(-4, 4),
                "roll_deg": 0.0,
                "mar": 0.02,
                "path": f"frame_f_{i}.png",
            })
        # Right oblique frames (yaw ~ +25 deg)
        for i in range(10):
            frames.append({
                "frame_idx": 10 + i,
                "blur_score": 110.0,
                "yaw_deg": 25.0 + np.random.uniform(-3, 3),
                "pitch_deg": np.random.uniform(-5, 5),
                "roll_deg": 0.0,
                "mar": 0.02,
                "path": f"frame_r_{i}.png",
            })
        # Left oblique frames (yaw ~ -25 deg)
        for i in range(10):
            frames.append({
                "frame_idx": 20 + i,
                "blur_score": 115.0,
                "yaw_deg": -25.0 + np.random.uniform(-3, 3),
                "pitch_deg": np.random.uniform(-5, 5),
                "roll_deg": 0.0,
                "mar": 0.02,
                "path": f"frame_l_{i}.png",
            })
        # Submental frames (pitch ~ +20 deg)
        for i in range(10):
            frames.append({
                "frame_idx": 30 + i,
                "blur_score": 105.0,
                "yaw_deg": np.random.uniform(-5, 5),
                "pitch_deg": 20.0 + np.random.uniform(-3, 3),
                "roll_deg": 0.0,
                "mar": 0.02,
                "path": f"frame_s_{i}.png",
            })

        selected_dict = select_4view_clinical_keyframes(frames)
        self.assertGreaterEqual(len(selected_dict), 3, "Must select at least 3 clinical views!")
        self.assertLessEqual(len(selected_dict), 5, "Must select at most 5 clinical views!")

        yaws = [f["head_angles_deg"][0] for f in selected_dict.values()]
        self.assertGreater(max(yaws) - min(yaws), 30.0, "Selected views must have substantial angular baseline!")


if __name__ == "__main__":
    unittest.main()
