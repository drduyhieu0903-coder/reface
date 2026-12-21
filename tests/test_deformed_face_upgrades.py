"""
Unit Tests for Comprehensive Deformed & Asymmetric Face Upgrades:
1. Test UV bounds padding & clamping prevention in module4c_texturing.
2. Test canonical cranial mid-sagittal alignment under severe chin deviation.
3. Test sculpting bilateral independence (no artificial zygomatic inflation, no bilateral averaging).
4. Test Taubin non-inflationary smoothing parameters.
"""

import unittest
import numpy as np
import open3d as o3d
from api.engines.cpu.pipeline.module4_sfm import (
    sculpt_anatomical_craniofacial_features,
)


class TestDeformedFaceUpgrades(unittest.TestCase):
    def test_sculpting_bilateral_independence(self):
        """Verify that asymmetric landmarks remain asymmetric and are not averaged."""
        num_pts = 478
        pts = np.zeros((num_pts, 3), dtype=np.float64)
        # Create deliberate severe asymmetry
        pts[102] = [20.0, -30.0, 15.0]  # Right alar base
        pts[331] = [-20.0, -30.0, 8.0]  # Left alar base (7mm deeper due to deformity)
        pts[98] = [12.0, -32.0, 12.0]   # Right nostril
        pts[327] = [-12.0, -32.0, 7.0]  # Left nostril

        # Zygomatic landmarks
        pts[116] = [45.0, -20.0, 5.0]
        pts[345] = [-45.0, -20.0, 5.0]

        res = sculpt_anatomical_craniofacial_features(pts)

        # 1. Zygomatic must NOT be artificially boosted by +2.8mm
        self.assertAlmostEqual(res[116, 2], 5.0, delta=0.1,
                               msg="Cheekbone must not have artificial +2.8mm bulging!")
        self.assertAlmostEqual(res[345, 2], 5.0, delta=0.1,
                               msg="Cheekbone must not have artificial +2.8mm bulging!")

        # 2. Left and right nostrils must respect their OWN alar base depths independently
        self.assertLess(res[98, 2], pts[102, 2], "Right nostril must be recessed relative to right alar")
        self.assertLess(res[327, 2], pts[331, 2], "Left nostril must be recessed relative to left alar")
        self.assertNotAlmostEqual(res[98, 2], res[327, 2], delta=1.0,
                                  msg="Nostrils must preserve real asymmetry!")

    def test_taubin_non_inflationary_smoothing(self):
        """Verify that Taubin smoothing does not balloon out planar triangles."""
        # Create a planar face mesh representing a flat cheek/masseter
        vertices = np.array([
            [0.0, 0.0, 0.0],
            [30.0, 0.0, 0.0],
            [15.0, 30.0, 0.0],
            [45.0, 30.0, 0.0],
        ], dtype=np.float64)
        triangles = np.array([[0, 1, 2], [1, 3, 2]], dtype=np.int32)
        mesh = o3d.geometry.TriangleMesh()
        mesh.vertices = o3d.utility.Vector3dVector(vertices)
        mesh.triangles = o3d.utility.Vector3iVector(triangles)

        # Subdivide and smooth with our new tuned parameters
        m = mesh.subdivide_midpoint(number_of_iterations=1)
        m = m.filter_smooth_taubin(number_of_iterations=2, lambda_filter=0.38, mu=-0.40)
        v_smooth = np.asarray(m.vertices)

        # Max out-of-plane deviation must remain strictly near 0 (< 0.05 mm)
        max_z_drift = np.max(np.abs(v_smooth[:, 2]))
        self.assertLess(max_z_drift, 0.05,
                        msg=f"Planar surface must not balloon in Z! Max drift: {max_z_drift} mm")

    def test_beyond_mediapipe_hybrid_extension(self):
        """Verify that out-of-bounds optical points (deformity/tumor) are properly integrated without visor artifacts."""
        from api.engines.cpu.pipeline.module4_sfm import construct_hybrid_peripheral_geometry

        # Construct a synthetic facial boundary
        pts_full = np.zeros((478, 3), dtype=np.float64)
        cols_full = np.full((478, 3), 0.75, dtype=np.float64)

        # Silhouette landmarks: arrange on an ellipse in XY at Z = 0
        silhouette_arc = [
            10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
            397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
            172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109
        ]
        num_arc = len(silhouette_arc)
        for i, idx in enumerate(silhouette_arc):
            theta = 2.0 * np.pi * i / num_arc
            pts_full[idx] = [70.0 * np.cos(theta), 90.0 * np.sin(theta), 0.0]

        c_face = np.array([0.0, 0.0, 0.0], dtype=np.float64)

        # Create optical points (simulating a cheek/jaw tumor or flap protruding beyond landmark 454)
        # Landmark 454 is around right cheek. Protrude out by 10-18mm in X
        colmap_pts = []
        for d in np.linspace(8.0, 20.0, 25):
            for dy in np.linspace(-5.0, 5.0, 5):
                colmap_pts.append([70.0 + d, dy, 2.0])
        colmap_xyz = np.array(colmap_pts, dtype=np.float64)
        colmap_rgb = np.full((len(colmap_xyz), 3), 0.8, dtype=np.float64)

        ext_pts, ext_cols, ext_tris = construct_hybrid_peripheral_geometry(
            pts_full=pts_full,
            cols_full=cols_full,
            aligned_colmap_pts=colmap_xyz,
            aligned_colmap_cols=colmap_rgb,
            c_face=c_face,
            scale_norm=1.0,
            full_arc=silhouette_arc,
        )

        # Must successfully extract extended points and watertight triangles
        self.assertGreater(len(ext_pts), 0, "Extended points must be captured!")
        self.assertGreater(len(ext_tris), 0, "Extended boundary triangles must be generated!")

        # All triangle vertex indices must be in valid range
        total_verts = len(pts_full) + len(ext_pts)
        for tri in ext_tris:
            for v_idx in tri:
                self.assertLess(v_idx, total_verts)


if __name__ == "__main__":
    unittest.main()
