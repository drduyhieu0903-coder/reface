"""
Unit tests for Manual ArUco Brush Studio, Skin Healing Algorithms, and Rounded Inpainting.
"""

import sys
import unittest
from pathlib import Path
import cv2
import numpy as np
import open3d as o3d

from api.engines.cpu.utils.brush_studio import (
    apply_brush_smart_inpaint,
    apply_brush_soften_blur,
    apply_brush_skin_clone,
    update_3d_model_texture,
)
from api.engines.cpu.pipeline.module3c_marker_inpaint import (
    generate_marker_inpaint_mask,
    inpaint_aruco_markers_from_image,
)


class TestBrushStudio(unittest.TestCase):
    def setUp(self):
        # Create a synthetic skin image (500x500 BGR, skin tone ~ [160, 180, 210])
        self.img = np.zeros((500, 500, 3), dtype=np.uint8)
        self.img[:] = [160, 180, 210]

        # Draw a simulated dark ArUco marker in the center (80x80)
        cv2.rectangle(self.img, (210, 210), (290, 290), (20, 20, 20), -1)

        # Draw a brush mask over the marker
        self.mask = np.zeros((500, 500), dtype=np.uint8)
        cv2.circle(self.mask, (250, 250), 55, 255, -1)

    def test_smart_inpaint(self):
        inpainted = apply_brush_smart_inpaint(self.img, self.mask, inpaint_radius=11, feather_px=21)
        self.assertEqual(inpainted.shape, self.img.shape)
        # Center should now have skin tone instead of dark marker
        center_color = inpainted[250, 250]
        self.assertGreater(int(center_color[0]), 100)
        self.assertGreater(int(center_color[1]), 120)
        self.assertGreater(int(center_color[2]), 140)

    def test_soften_blur(self):
        softened = apply_brush_soften_blur(self.img, self.mask, blur_ksize=21, feather_px=17)
        self.assertEqual(softened.shape, self.img.shape)
        # Should be smoothly blended
        self.assertIsInstance(softened, np.ndarray)

    def test_skin_clone(self):
        cloned = apply_brush_skin_clone(self.img, self.mask, feather_px=21)
        self.assertEqual(cloned.shape, self.img.shape)
        center_color = cloned[250, 250]
        self.assertGreater(int(center_color[0]), 120)

    def test_update_3d_model_texture(self):
        mesh = o3d.geometry.TriangleMesh.create_sphere(radius=30.0, resolution=20)
        mesh.compute_vertex_normals()
        mesh.vertex_colors = o3d.utility.Vector3dVector(np.ones((len(mesh.vertices), 3)) * 0.5)

        # Construct synthetic OBJ string with vt lines
        lines = ["# Test OBJ\nmtllib test.mtl\n"]
        for v in mesh.vertices:
            lines.append(f"v {v[0]:.4f} {v[1]:.4f} {v[2]:.4f}\n")
        for _ in mesh.vertices:
            lines.append("vt 0.50000 0.50000\n")
        lines.append("usemtl face_texture_material\ns 1\n")
        for tri in mesh.triangles:
            t1, t2, t3 = tri[0] + 1, tri[1] + 1, tri[2] + 1
            lines.append(f"f {t1}/{t1} {t2}/{t2} {t3}/{t3}\n")
        obj_text = "".join(lines)

        res = {
            "mesh": mesh,
            "recon_obj_text": obj_text,
            "texture_bundle_info": {
                "texture_path": None,
                "mtl_path": "test.mtl",
                "texture_base64": "",
            },
        }

        edited_bgr = np.ones((256, 256, 3), dtype=np.uint8) * 200
        ok = update_3d_model_texture(res, edited_bgr, texture_path=None)
        self.assertTrue(ok)
        self.assertIn("texture_base64", res["texture_bundle_info"])
        self.assertGreater(len(res["texture_bundle_info"]["texture_base64"]), 100)
        self.assertIn("recon_obj_text", res)

    def test_rounded_inpaint_mask(self):
        corners = [np.array([[200, 200], [250, 200], [250, 250], [200, 250]], dtype=np.float32)]
        mask = generate_marker_inpaint_mask((500, 500), corners_list=corners, expansion_factor=1.50)
        self.assertEqual(mask.shape, (500, 500))
        # Mask must be active and larger than the original 50x50 marker
        area = np.count_nonzero(mask)
        self.assertGreater(area, 50 * 50 * 1.4)

    def test_peripheral_geometry_vstack_safety(self):
        from api.engines.cpu.pipeline.module4_sfm import construct_hybrid_peripheral_geometry
        pts = np.zeros((478, 3), dtype=np.float64)
        cols = np.zeros((478, 3), dtype=np.float64)
        c_face = np.array([0.0, 0.0, 0.0])
        ext_pts, ext_cols, ext_tris = construct_hybrid_peripheral_geometry(
            pts_full=pts,
            cols_full=cols,
            aligned_colmap_pts=None,
            aligned_colmap_cols=None,
            c_face=c_face,
            scale_norm=1.0,
            full_arc=[10, 20, 30],
        )
        self.assertEqual(ext_pts.ndim, 2)
        self.assertEqual(ext_pts.shape[1], 3)
        self.assertEqual(ext_cols.ndim, 2)
        self.assertEqual(ext_cols.shape[1], 3)
        self.assertEqual(ext_tris.ndim, 2)
        self.assertEqual(ext_tris.shape[1], 3)

        # Test stacking with existing triangles
        base_tris = np.zeros((100, 3), dtype=np.int32)
        eye_tris = np.zeros((16, 3), dtype=np.int32)
        mouth_tris = np.zeros((24, 3), dtype=np.int32)

        tris_to_stack = [base_tris, eye_tris, mouth_tris]
        if ext_tris is not None and len(ext_tris) > 0:
            tris_to_stack.append(ext_tris)
        final_tris = np.vstack(tris_to_stack)
        self.assertEqual(final_tris.shape, (140, 3))


if __name__ == "__main__":
    unittest.main()
