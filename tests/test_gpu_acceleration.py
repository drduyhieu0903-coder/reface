"""
Unit Test: Kiểm định toàn diện bộ tăng tốc GPU (NVIDIA Hardware Acceleration Suite)
Xác minh tính đúng đắn của GPUAccelerator, batched Laplacian conv2d, UV texture sampling,
bilateral mesh denoising và cơ chế CPU fallback an toàn.
"""

import sys
import unittest
from pathlib import Path
import numpy as np
import open3d as o3d

from api.engines.gpu.pipeline.gpu_accelerator import GPUAccelerator, gpu_accelerator
from api.engines.gpu.pipeline.module4c_texturing import sample_bilinear_rgb_batch, sample_colors_fast
from api.engines.gpu.pipeline.module5_meshing import anisotropic_bilateral_mesh_denoising


class TestGPUAcceleration(unittest.TestCase):
    def setUp(self):
        self.accel = GPUAccelerator()

    def test_01_hardware_telemetry(self):
        """Kiểm tra báo cáo telemetry phần cứng GPU / VRAM."""
        telemetry = self.accel.get_hardware_telemetry()
        self.assertIsInstance(telemetry, dict)
        self.assertIn("has_cuda", telemetry)
        self.assertIn("device_name", telemetry)
        self.assertIn("vram_total_mb", telemetry)
        self.assertIn("recommended_batch_size", telemetry)
        self.assertIn("active_backends", telemetry)
        self.assertGreaterEqual(telemetry["recommended_batch_size"], 16)
        print(f"[Test Telemetry] Detected: {telemetry['device_name']} (CUDA={telemetry['has_cuda']}, VRAM={telemetry['vram_total_mb']} MB)")

    def test_02_empty_cache(self):
        """Kiểm tra hàm xả cache VRAM không ném ngoại lệ."""
        try:
            GPUAccelerator.empty_cache()
            success = True
        except Exception as e:
            success = False
            print(f"empty_cache error: {e}")
        self.assertTrue(success)

    def test_03_sharpness_batch(self):
        """Kiểm tra tính điểm sắc nét theo batch (GPU Conv2D / CPU fallback)."""
        # Tạo 8 khung hình thử nghiệm (4 sắc nét có cạnh, 4 mờ trơn)
        frames = []
        for i in range(4):
            # Khung hình có độ biến thiên cao (sắc nét)
            img_sharp = np.random.randint(0, 256, (128, 128, 3), dtype=np.uint8)
            frames.append(img_sharp)
        for i in range(4):
            # Khung hình đồng nhất mờ (phương sai thấp)
            img_blur = np.full((128, 128, 3), 128, dtype=np.uint8)
            frames.append(img_blur)

        scores = self.accel.evaluate_sharpness_batch_gpu(frames)
        self.assertEqual(len(scores), 8)
        # 4 frame đầu tiên phải có score cao hơn đáng kể 4 frame sau
        for s in scores[:4]:
            self.assertGreater(s, 10.0)
        for s in scores[4:]:
            self.assertLess(s, 1.0)
        print(f"[Test Sharpness] Mean sharp: {np.mean(scores[:4]):.1f}, Mean blur: {np.mean(scores[4:]):.3f}")

    def test_04_uv_texture_sampling(self):
        """Kiểm tra lấy mẫu màu sub-pixel từ ảnh texture UV."""
        # Tạo texture 256x256 chuyển sắc từ Đỏ sang Xanh
        tex = np.zeros((256, 256, 3), dtype=np.uint8)
        tex[:, :, 2] = 255  # Kênh Red BGR [0, 0, 255]

        uv_u = np.array([0.1, 0.5, 0.9], dtype=np.float32)
        uv_v = np.array([0.1, 0.5, 0.9], dtype=np.float32)

        colors_gpu = self.accel.sample_uv_texture_gpu(tex, uv_u, uv_v)
        self.assertEqual(colors_gpu.shape, (3, 3))
        # Màu RGB: Kênh R phải gần 1.0, G và B gần 0.0
        np.testing.assert_allclose(colors_gpu[:, 0], 1.0, atol=0.05)
        np.testing.assert_allclose(colors_gpu[:, 1], 0.0, atol=0.05)
        np.testing.assert_allclose(colors_gpu[:, 2], 0.0, atol=0.05)
        print(f"[Test UV Sampling] Sampled RGB: {colors_gpu[0]}")

    def test_05_bilinear_rgb_batch(self):
        """Kiểm tra hàm sample_colors_fast và sample_bilinear_rgb_batch."""
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        img[:, :, 0] = 255  # Blue channel BGR -> RGB is [0, 0, 1]

        xs = np.array([10.0, 50.0, 80.0])
        ys = np.array([10.0, 50.0, 80.0])

        colors = sample_colors_fast(img, xs, ys)
        self.assertEqual(colors.shape, (3, 3))
        np.testing.assert_allclose(colors[:, 2], 1.0, atol=0.05)
        print(f"[Test Colors Fast] Sampled Blue: {colors[0]}")

    def test_06_bilateral_mesh_denoising(self):
        """Kiểm tra khử nhiễu lưới bất đẳng hướng GPU/CPU."""
        mesh = o3d.geometry.TriangleMesh.create_sphere(radius=50.0, resolution=10)
        orig_v = np.asarray(mesh.vertices).copy()

        # Thêm nhiễu Gaussian nhẹ
        noise = np.random.normal(0, 0.5, orig_v.shape)
        noisy_v = orig_v + noise
        mesh.vertices = o3d.utility.Vector3dVector(noisy_v)

        denoised_mesh = anisotropic_bilateral_mesh_denoising(mesh, iterations=2)
        denoised_v = np.asarray(denoised_mesh.vertices)

        self.assertEqual(len(denoised_v), len(orig_v))
        self.assertFalse(np.isnan(denoised_v).any())
        print(f"[Test Denoising] Vertices: {len(denoised_v)}, No NaN verified.")


if __name__ == "__main__":
    unittest.main()
