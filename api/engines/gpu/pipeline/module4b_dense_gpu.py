"""
Module 4B GPU: Quy Trình Tái Tạo Đậm Đặc Đa Góc Nhìn Trên GPU NVIDIA CUDA (Dense Multi-View Stereo - MVS)
Tận dụng tối đa sức mạnh của card đồ họa NVIDIA (Tesla T4, RTX, A100):
1. Khử méo ảnh quang học (COLMAP Image Undistorter).
2. Tính toán bản đồ độ sâu mật độ cao từng pixel bằng nhân CUDA (COLMAP PatchMatch Stereo).
3. Hợp nhất đám mây điểm 3D dày đặc (COLMAP Stereo Fusion).
4. Dựng lưới Poisson siêu chi tiết (Screened Poisson Surface Reconstruction).
5. Hợp nhất cấu trúc giải phẫu học 2-Manifold với chi tiết quang học vi mô (Hybrid Dense Anatomical Fusion).
"""

import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np

try:
    import open3d as o3d
    _HAS_O3D = True
except Exception:
    o3d = None
    _HAS_O3D = False

try:
    import pycolmap
    _HAS_PYCOLMAP = True
except Exception:
    pycolmap = None
    _HAS_PYCOLMAP = False


def find_colmap_binary() -> Optional[str]:
    """Tìm đường dẫn thực thi của lệnh colmap trên hệ thống."""
    candidates = [
        "/kaggle/working/colmap",
        "/kaggle/working/colmap_cuda/colmap",
        "/content/drive/MyDrive/colmap_cuda/colmap",
        "/content/colmap_cuda/colmap",
        "/content/colmap",
        "/usr/local/bin/colmap",
        "/usr/bin/colmap",
        shutil.which("colmap"),
    ]
    valid_bins = []
    for c in candidates:
        if c and os.path.exists(c) and os.access(c, os.X_OK) and c not in valid_bins:
            valid_bins.append(c)

    for c in valid_bins:
        try:
            out = subprocess.check_output([c, "help"], encoding="utf-8", stderr=subprocess.STDOUT, timeout=4)
            if "with cuda" in out.lower() or ("without cuda" not in out.lower() and "patchmatch" in out.lower()):
                return c
        except Exception:
            pass

    if valid_bins:
        return valid_bins[0]
    return shutil.which("colmap")


_GPU_ENV_CACHE: Optional[Dict] = None


def check_gpu_environment(force_recheck: bool = False) -> Dict:
    """
    Kiểm tra trạng thái GPU và khả năng chạy Dense MVS.
    """
    global _GPU_ENV_CACHE
    if _GPU_ENV_CACHE is not None and not force_recheck:
        return _GPU_ENV_CACHE

    colmap_path = find_colmap_binary()
    info = {
        "has_cuda": False,
        "gpu_name": "CPU Fallback",
        "vram_total_mb": 0,
        "colmap_available": colmap_path is not None,
        "colmap_path": colmap_path,
        "colmap_cuda_support": False,
        "colmap_build_banner": "N/A",
        "pycolmap_available": _HAS_PYCOLMAP,
        "pycolmap_cuda_support": bool(_HAS_PYCOLMAP and getattr(pycolmap, "has_cuda", False) and hasattr(pycolmap, "patch_match_stereo") and hasattr(pycolmap, "stereo_fusion")),
        "dense_mvs_backend": "none",
        "gpu_count": 0,
    }

    try:
        import torch
        if torch.cuda.is_available():
            info["has_cuda"] = True
            info["gpu_name"] = torch.cuda.get_device_name(0)
            info["vram_total_mb"] = int(torch.cuda.get_device_properties(0).total_memory / (1024 * 1024))
            info["gpu_count"] = torch.cuda.device_count()
    except Exception:
        pass

    if not info["has_cuda"]:
        try:
            smi = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                encoding="utf-8", stderr=subprocess.DEVNULL, timeout=5
            ).strip().splitlines()
            first = smi[0].rsplit(",", 1) if smi else []
            if len(first) == 2:
                info["has_cuda"] = True
                info["gpu_name"] = first[0].strip()
                info["vram_total_mb"] = int(float(first[1].strip()))
                info["gpu_count"] = len(smi)
        except Exception:
            pass

    if info["pycolmap_cuda_support"]:
        info["dense_mvs_backend"] = "pycolmap"
        info["colmap_cuda_support"] = True
    elif colmap_path:
        try:
            help_out = subprocess.check_output([colmap_path, "help"], encoding="utf-8", stderr=subprocess.STDOUT, timeout=5)
            for line in help_out.splitlines()[:5]:
                if "colmap" in line.lower() or "commit" in line.lower():
                    info["colmap_build_banner"] = line.strip()
                    break
            if "with cuda" in help_out.lower() and "without cuda" not in help_out.lower():
                info["colmap_cuda_support"] = True
                info["dense_mvs_backend"] = "colmap_cli"
        except Exception as colmap_chk_err:
            info["colmap_build_banner"] = f"Lỗi kiểm tra: {colmap_chk_err}"

    _GPU_ENV_CACHE = info
    return info


def is_colmap_cuda_available() -> bool:
    """Trả về True nếu CUDA MVS (pycolmap CUDA hoặc colmap CLI CUDA) khả dụng."""
    env = check_gpu_environment()
    return bool(env.get("colmap_cuda_support", False))


def _auto_scale_patchmatch_params(env_info: Dict, max_image_size: int, cache_size_gb: Optional[float]) -> Tuple[int, float]:
    vram = env_info.get("vram_total_mb", 0) or 0
    if cache_size_gb is None:
        cache_size_gb = 32.0
        if vram >= 38000:
            cache_size_gb = 48.0
        elif vram <= 17000:
            cache_size_gb = 12.0
    return max_image_size, cache_size_gb


def run_colmap_dense_mvs_cuda(
    colmap_workspace: Path,
    image_dir: Path,
    output_dir: Path,
    max_image_size: int = 1600,
    geom_consistency: bool = True,
    gpu_index: str = "0",
    poisson_depth: int = 10,
    depth_min: float = -1.0,
    depth_max: float = -1.0,
    cache_size_gb: Optional[float] = None,
    timeout_s: Optional[int] = None,
) -> Dict:
    colmap_workspace = Path(colmap_workspace)
    image_dir = Path(image_dir)
    output_dir = Path(output_dir)
    dense_workspace = output_dir / "dense_mvs"
    dense_workspace.mkdir(parents=True, exist_ok=True)

    dense_ply = dense_workspace / "fused.ply"
    dense_mesh_obj = dense_workspace / "dense_poisson_mesh.obj"

    stats = {
        "dense_points_count": 0,
        "dense_mesh_vertices": 0,
        "dense_mesh_triangles": 0,
        "patch_match_time_s": 0.0,
        "fusion_time_s": 0.0,
        "success": False,
        "dense_ply_path": str(dense_ply),
        "dense_mesh_path": str(dense_mesh_obj),
        "backend_used": "none",
        "message": "",
    }

    sparse_model_dir = colmap_workspace / "sparse" / "0"
    if not sparse_model_dir.exists():
        sparse_model_dir = colmap_workspace / "sparse"
    if not sparse_model_dir.exists():
        msg = f"[Dense MVS GPU] Không tìm thấy sparse model tại {sparse_model_dir}"
        print(msg)
        stats["message"] = msg
        return stats

    env_info = check_gpu_environment()
    max_image_size, cache_size_gb = _auto_scale_patchmatch_params(env_info, max_image_size, cache_size_gb)

    if gpu_index == "0" and env_info.get("gpu_count", 1) >= 2:
        gpu_index = ",".join(str(i) for i in range(env_info["gpu_count"]))

    if env_info.get("dense_mvs_backend") == "pycolmap":
        return _run_dense_mvs_pycolmap(
            sparse_model_dir, image_dir, dense_workspace, dense_ply, dense_mesh_obj,
            max_image_size, geom_consistency, gpu_index, poisson_depth,
            depth_min, depth_max, cache_size_gb, stats,
        )
    elif env_info.get("dense_mvs_backend") == "colmap_cli":
        return _run_dense_mvs_cli(
            sparse_model_dir, image_dir, dense_workspace, dense_ply, dense_mesh_obj,
            max_image_size, geom_consistency, gpu_index, poisson_depth,
            depth_min, depth_max, stats, timeout_s,
        )
    else:
        msg = "[Dense MVS GPU] Không tìm thấy backend CUDA (pycolmap-cuda12 hoặc colmap CLI CUDA). Bỏ qua PatchMatch Stereo."
        print(msg)
        stats["message"] = msg
        return stats


def _run_dense_mvs_pycolmap(
    sparse_model_dir, image_dir, dense_workspace, dense_ply, dense_mesh_obj,
    max_image_size, geom_consistency, gpu_index, poisson_depth,
    depth_min, depth_max, cache_size_gb, stats,
) -> Dict:
    stats["backend_used"] = "pycolmap"
    try:
        pycolmap.undistort_images(
            output_path=dense_workspace,
            input_path=sparse_model_dir,
            image_path=image_dir,
            undistort_options=pycolmap.UndistortCameraOptions(max_image_size=max_image_size),
        )
    except Exception as e:
        stats["message"] = f"undistort_images failed: {e}"
        return stats

    t_pm = time.time()
    pm_opts = pycolmap.PatchMatchOptions()
    pm_opts.gpu_index = str(gpu_index)
    pm_opts.geom_consistency = bool(geom_consistency)
    pm_opts.max_image_size = int(max_image_size)
    pm_opts.cache_size = float(cache_size_gb)
    if hasattr(pm_opts, "window_radius"):
        pm_opts.window_radius = 5
    if hasattr(pm_opts, "window_step"):
        pm_opts.window_step = 1
    if hasattr(pm_opts, "num_samples"):
        pm_opts.num_samples = 15
    if hasattr(pm_opts, "num_iterations"):
        pm_opts.num_iterations = 7 if max_image_size >= 1600 else 5

    if depth_min > 0:
        pm_opts.depth_min = float(depth_min)
    if depth_max > 0:
        pm_opts.depth_max = float(depth_max)
    try:
        pycolmap.patch_match_stereo(workspace_path=dense_workspace, options=pm_opts)
        stats["patch_match_time_s"] = round(time.time() - t_pm, 2)
    except Exception as e:
        stats["message"] = f"patch_match_stereo failed: {e}"
        return stats

    t_fuse = time.time()
    fuse_opts = pycolmap.StereoFusionOptions()
    fuse_opts.min_num_pixels = 3
    if hasattr(fuse_opts, "max_reproj_error"):
        fuse_opts.max_reproj_error = 1.5
    if hasattr(fuse_opts, "max_depth_error"):
        fuse_opts.max_depth_error = 0.01
    if hasattr(fuse_opts, "max_normal_error"):
        fuse_opts.max_normal_error = 10.0

    try:
        pycolmap.stereo_fusion(
            output_path=dense_ply,
            workspace_path=dense_workspace,
            input_type="geometric",
            options=fuse_opts,
        )
        stats["fusion_time_s"] = round(time.time() - t_fuse, 2)
    except Exception as e:
        stats["message"] = f"stereo_fusion failed: {e}"
        return stats

    return _poisson_mesh_from_ply(dense_ply, dense_mesh_obj, poisson_depth, stats)


def _run_dense_mvs_cli(
    sparse_model_dir, image_dir, dense_workspace, dense_ply, dense_mesh_obj,
    max_image_size, geom_consistency, gpu_index, poisson_depth,
    depth_min, depth_max, stats, timeout_s,
) -> Dict:
    stats["backend_used"] = "colmap_cli"
    colmap_exec = find_colmap_binary() or "colmap"

    n_images = max(1, len(list(Path(image_dir).glob("*.jpg")) + list(Path(image_dir).glob("*.png"))))
    if timeout_s is None:
        timeout_s = max(180, int(n_images * (max_image_size / 800.0) * 6))

    cmd_undistort = [
        colmap_exec, "image_undistorter",
        "--image_path", str(image_dir),
        "--input_path", str(sparse_model_dir),
        "--output_path", str(dense_workspace),
        "--output_type", "COLMAP",
        "--max_image_size", str(max_image_size),
    ]
    try:
        subprocess.run(cmd_undistort, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=timeout_s)
    except Exception as e:
        stats["message"] = f"image_undistorter failed: {e}"
        return stats

    t_pm = time.time()
    cmd_pm = [
        colmap_exec, "patch_match_stereo",
        "--workspace_path", str(dense_workspace),
        "--workspace_format", "COLMAP",
        "--PatchMatchStereo.gpu_index", str(gpu_index),
        "--PatchMatchStereo.geom_consistency", "true" if geom_consistency else "false",
        "--PatchMatchStereo.max_image_size", str(max_image_size),
        "--PatchMatchStereo.num_iterations", "5",
    ]
    if depth_min > 0:
        cmd_pm.extend(["--PatchMatchStereo.depth_min", str(depth_min)])
    if depth_max > 0:
        cmd_pm.extend(["--PatchMatchStereo.depth_max", str(depth_max)])
    try:
        subprocess.run(cmd_pm, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=timeout_s)
        stats["patch_match_time_s"] = round(time.time() - t_pm, 2)
    except Exception as e:
        stats["message"] = f"patch_match_stereo failed: {e}"
        return stats

    t_fuse = time.time()
    cmd_fuse = [
        colmap_exec, "stereo_fusion",
        "--workspace_path", str(dense_workspace),
        "--workspace_format", "COLMAP",
        "--input_type", "geometric",
        "--output_path", str(dense_ply),
        "--StereoFusion.min_num_pixels", "3",
    ]
    try:
        subprocess.run(cmd_fuse, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=timeout_s)
        stats["fusion_time_s"] = round(time.time() - t_fuse, 2)
    except Exception as e:
        stats["message"] = f"stereo_fusion failed: {e}"
        return stats

    return _poisson_mesh_from_ply(dense_ply, dense_mesh_obj, poisson_depth, stats)


def _poisson_mesh_from_ply(dense_ply: Path, dense_mesh_obj: Path, poisson_depth: int, stats: Dict) -> Dict:
    if not _HAS_O3D:
        stats["message"] = "Open3D not available for Poisson meshing"
        return stats

    if not dense_ply.exists() or dense_ply.stat().st_size < 100:
        stats["message"] = "fused.ply is empty or not generated"
        return stats

    try:
        pcd = o3d.io.read_point_cloud(str(dense_ply))
        pts_count = len(pcd.points)
        stats["dense_points_count"] = pts_count

        if pts_count > 100:
            pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=10.0, max_nn=30))
            pcd.orient_normals_towards_camera_location(camera_location=np.array([0.0, 0.0, 1000.0]))

            mesh_poisson, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
                pcd, depth=poisson_depth, width=0, scale=1.1, linear_fit=False
            )

            densities = np.asarray(densities)
            density_threshold = np.percentile(densities, 5.0)
            vertices_to_remove = densities < density_threshold
            mesh_poisson.remove_vertices_by_mask(vertices_to_remove)

            mesh_poisson.compute_vertex_normals()
            o3d.io.write_triangle_mesh(str(dense_mesh_obj), mesh_poisson)

            stats["dense_mesh_vertices"] = len(mesh_poisson.vertices)
            stats["dense_mesh_triangles"] = len(mesh_poisson.triangles)
            stats["success"] = True
            stats["message"] = "CUDA Dense MVS and Poisson surface meshing completed"
    except Exception as poisson_err:
        stats["message"] = f"Poisson meshing error: {poisson_err}"

    return stats
