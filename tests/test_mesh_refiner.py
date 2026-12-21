import os
import sys
import unittest
import numpy as np
import open3d as o3d
import trimesh

# Add CPU and GPU paths to sys.path

from api.engines.cpu.utils.mesh_refiner import refine_mesh_dense, export_refined_obj_text


class TestMeshRefiner(unittest.TestCase):
    def setUp(self):
        # Create a unit icosphere for testing
        self.tm_sphere = trimesh.creation.icosphere(subdivisions=2, radius=50.0)
        self.o3d_sphere = o3d.geometry.TriangleMesh()
        self.o3d_sphere.vertices = o3d.utility.Vector3dVector(self.tm_sphere.vertices)
        self.o3d_sphere.triangles = o3d.utility.Vector3iVector(self.tm_sphere.faces)

        # Attach mock UVs
        self.mock_uvs = np.random.rand(len(self.tm_sphere.vertices), 2)

    def test_subdivision_level_1(self):
        refined_o3d, stats, refined_tm = refine_mesh_dense(
            self.o3d_sphere,
            subdivision_level=1,
            taubin_iterations=5,
            existing_uvs=self.mock_uvs,
        )

        initial_faces = stats["initial_triangles"]
        refined_faces = stats["refined_triangles"]

        self.assertEqual(refined_faces, initial_faces * 4)
        self.assertTrue(stats["refined_vertices"] > stats["initial_vertices"])
        self.assertTrue(stats["has_uv_textures"])
        self.assertEqual(len(refined_tm.visual.uv), stats["refined_vertices"])

    def test_subdivision_level_2(self):
        refined_o3d, stats, refined_tm = refine_mesh_dense(
            self.o3d_sphere,
            subdivision_level=2,
            taubin_iterations=5,
        )

        initial_faces = stats["initial_triangles"]
        refined_faces = stats["refined_triangles"]

        self.assertEqual(refined_faces, initial_faces * 16)
        self.assertEqual(stats["density_multiplier"], "16.0x")

    def test_taubin_non_shrinking(self):
        refined_o3d, stats, _ = refine_mesh_dense(
            self.o3d_sphere,
            subdivision_level=1,
            taubin_iterations=10,
            taubin_lambda=0.5,
            taubin_mu=-0.53,
        )

        # Non-shrinking: Bounding box change should be less than 1%
        pcts = stats["bbox_delta_percent"]
        self.assertLess(pcts["dx_pct"], 1.0)
        self.assertLess(pcts["dy_pct"], 1.0)
        self.assertLess(pcts["dz_pct"], 1.0)

    def test_export_refined_obj_text(self):
        refined_o3d, stats, refined_tm = refine_mesh_dense(
            self.o3d_sphere,
            subdivision_level=1,
            taubin_iterations=2,
            existing_uvs=self.mock_uvs,
        )

        obj_text = export_refined_obj_text(refined_tm, mtl_filename="face.mtl", material_name="skin_mat")
        self.assertIn("mtllib face.mtl", obj_text)
        self.assertIn("usemtl skin_mat", obj_text)
        self.assertIn("\nv ", obj_text)
        self.assertIn("\nvt ", obj_text)
        self.assertIn("\nvn ", obj_text)
        self.assertIn("\nf ", obj_text)

    def test_trimesh_input(self):
        refined_o3d, stats, refined_tm = refine_mesh_dense(
            self.tm_sphere,
            subdivision_level=1,
            taubin_iterations=3,
        )
        self.assertEqual(stats["refined_triangles"], len(self.tm_sphere.faces) * 4)


if __name__ == "__main__":
    unittest.main()
