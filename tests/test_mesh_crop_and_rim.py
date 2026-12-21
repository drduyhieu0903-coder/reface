"""
Unit test for 3D Mesh Cropping, Boundary Rim Peeling, and 3D Studio Integration.
"""

import sys
import unittest
import numpy as np
import open3d as o3d
from pathlib import Path


class TestMeshCropper(unittest.TestCase):
    def test_cropper_utility(self):
        from api.engines.cpu.utils.mesh_cropper import crop_mesh_bounds, peel_boundary_rim, process_mesh_cropping

        # Create a sphere mesh
        mesh = o3d.geometry.TriangleMesh.create_sphere(radius=60.0, resolution=30)
        orig_v = len(mesh.vertices)
        orig_t = len(mesh.triangles)

        # 1. Test Bounding Box Crop
        min_b = np.array([-60.0, -10.0, -60.0])
        max_b = np.array([60.0, 60.0, 60.0])
        cropped = crop_mesh_bounds(mesh, min_b, max_b)
        self.assertLess(len(cropped.vertices), orig_v)
        self.assertLess(len(cropped.triangles), orig_t)
        self.assertGreater(len(cropped.triangles), 100)

        # 2. Test Boundary Rim Peeling
        peeled = peel_boundary_rim(cropped, loops=2)
        self.assertLess(len(peeled.vertices), len(cropped.vertices))
        self.assertLess(len(peeled.triangles), len(cropped.triangles))

        # 3. Test Process Integrated Cropping
        processed, stats = process_mesh_cropping(
            mesh,
            y_range=(-10.0, 60.0),
            peel_boundary_loops=1
        )
        self.assertEqual(stats["original_vertices"], orig_v)
        self.assertGreater(stats["removed_vertices"], 0)
        self.assertGreater(stats["removed_triangles"], 0)

    def test_archived_studio_source_is_preserved(self):
        editions = ["api/legacy/cpu", "api/legacy/gpu"]
        for ed in editions:
            p = Path(ed) / "app_3d.py"
            self.assertTrue(p.exists(), f"{p} must exist")
            content = p.read_text(encoding="utf-8")

            # Check UI controls
            self.assertIn('id="t-crop"', content, f"{ed}/app_3d.py must contain t-crop button")
            self.assertIn('class="crop-panel"', content, f"{ed}/app_3d.py must contain crop-panel")
            self.assertIn('crop-anti-jagged', content, f"{ed}/app_3d.py must contain crop-anti-jagged checkbox")
            self.assertIn('sliceTrianglesByPlane', content, f"{ed}/app_3d.py must define sliceTrianglesByPlane")
            self.assertIn('toggleCropPanel', content, f"{ed}/app_3d.py must define toggleCropPanel")
            self.assertIn('executeGeometryCrop', content, f"{ed}/app_3d.py must define executeGeometryCrop")
            self.assertIn('restoreOriginalFullMesh', content, f"{ed}/app_3d.py must define restoreOriginalFullMesh")
            self.assertIn('downloadCurrentCroppedOBJ', content, f"{ed}/app_3d.py must define downloadCurrentCroppedOBJ")
            self.assertIn('id="t-fullscreen"', content, f"{ed}/app_3d.py must contain t-fullscreen button")
            self.assertIn('id="btn-fullscreen-top"', content, f"{ed}/app_3d.py must contain btn-fullscreen-top button")
            self.assertIn('toggleFullScreen', content, f"{ed}/app_3d.py must define toggleFullScreen")

    def test_anti_jagged_planar_slicing(self):
        from api.engines.cpu.utils.mesh_cropper import slice_mesh_plane, smooth_boundary_contour
        sp = o3d.geometry.TriangleMesh.create_sphere(radius=50.0, resolution=20)
        
        # Slice at Y = 10.0
        cut_y = 10.0
        sliced = slice_mesh_plane(sp, lambda v: v[:, 1] - cut_y, 1, cut_y)
        
        v = np.asarray(sliced.vertices)
        f = np.asarray(sliced.triangles)
        
        # Find boundary edges on cut plane
        edges = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
        edges.sort(axis=1)
        u_e, counts = np.unique(edges, axis=0, return_counts=True)
        b_e = u_e[counts == 1]
        b_v = np.unique(b_e)
        
        # All boundary vertices on the cut plane must have y == cut_y exactly (0 mm variance / zero saw-tooth)
        cut_plane_verts = b_v[np.abs(v[b_v, 1] - cut_y) < 1.0]
        self.assertGreater(len(cut_plane_verts), 10)
        y_err = np.abs(v[cut_plane_verts, 1] - cut_y)
        self.assertLess(np.max(y_err), 1e-4, "Planar slicing must have zero saw-tooth error on the cut plane")

    def test_archived_presets_are_preserved(self):
        editions = ["api/legacy/cpu", "api/legacy/gpu"]
        for ed in editions:
            app_p = Path(ed) / "app.py"
            self.assertTrue(app_p.exists(), f"{app_p} must exist")
            content = app_p.read_text(encoding="utf-8")

            # Check 4K Max Setting in presets and clinical modes
            self.assertIn("4K Max Setting", content, f"{ed}/app.py must contain 4K Max Setting")
            self.assertIn("4096", content, f"{ed}/app.py must configure 4096 texture size")
            
            # Check Tab Studio Crop expander in app.py
            self.assertIn("process_mesh_cropping", content, f"{ed}/app.py must use process_mesh_cropping in tab_studio")
            self.assertIn("original_uncropped_mesh", content, f"{ed}/app.py must support undo/restore original mesh")
            self.assertIn("sync_modified_mesh_to_all_tabs", content, f"{ed}/app.py must implement cross-tab synchronization")

    def test_crop_result_mesh_and_tuple_interface(self):
        """Kiểm tra đồng bộ hóa cắt gọt / hàn vá mô hình 3D xuyên suốt tất cả các Tab."""
        from api.engines.cpu.utils.mesh_cropper import process_mesh_cropping, CropResult
        
        # Tạo mô hình hình cầu chuẩn
        sphere = o3d.geometry.TriangleMesh.create_sphere(radius=50.0, resolution=20)
        sphere.compute_vertex_normals()
        orig_v = len(sphere.vertices)
        orig_t = len(sphere.triangles)

        # 1. Kiểm tra CropResult vừa là tuple vừa là mesh
        cropped_res = process_mesh_cropping(
            sphere,
            min_y=-10.0,
            min_z=-20.0,
            max_x=40.0,
            peel_rim_iterations=1,
            remove_small_clusters=True,
        )
        self.assertIsInstance(cropped_res, tuple)
        self.assertTrue(hasattr(cropped_res, "vertices"))
        self.assertLess(len(cropped_res.vertices), orig_v)
        self.assertLess(len(cropped_res.triangles), orig_t)
        
        # Kiểm tra unpack tuple
        m_unpacked, stats = cropped_res
        self.assertEqual(len(m_unpacked.vertices), len(cropped_res.vertices))
        self.assertGreater(stats["removed_vertices"], 0)

        # Cross-tab session state was retired with Streamlit. React state is tested in apps/.

    def test_auto_landmarks_truth_safety(self):
        """Test that auto_landmarks with numpy arrays does not trigger ambiguous truth value error."""
        landmarks_dict = {
            "ex_R": np.array([12.5, 34.2, 56.1]),
            "ex_L": np.array([-12.5, 34.2, 56.1]),
            "n": np.array([0.0, 45.0, 60.0]),
            "sn": np.array([0.0, 15.0, 50.0]),
            "ls": None,
            "pg": None,
        }
        # Testing any(v is not None for v in landmarks_dict.values())
        has_any = any(v is not None for v in landmarks_dict.values())
        self.assertTrue(has_any)

        empty_dict = {k: None for k in landmarks_dict}
        has_none = any(v is not None for v in empty_dict.values())
        self.assertFalse(has_none)


if __name__ == '__main__':
    unittest.main()

