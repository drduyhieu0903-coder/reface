"""
ArUco 3D V3 - Dense MVS Backend Subsystem
Theo đặc tả ARUCO_3D_V3_MIGRATION_GUIDE.md (P0-01, P1-94):
- Kiến trúc DenseBackend phân tách rõ ràng giữa CPU, CUDA và Mock
- Không được dùng `except Exception: pass` để nuốt lỗi GPU
- Selector trả về trạng thái có cấu trúc rõ ràng: requested, available, executed, backend, reason.
"""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np


def get_dense_execution_status(
    backend_name: str,
    requested: bool,
    available: bool,
    executed: bool,
    reason: Optional[str] = None,
    points_count: int = 0,
    mesh_triangles: int = 0,
    output_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Tạo cấu trúc báo cáo trạng thái thực thi MVS đậm đặc chuẩn hóa."""
    return {
        "backend": backend_name,
        "requested": bool(requested),
        "available": bool(available),
        "executed": bool(executed),
        "reason": reason,
        "points_count": int(points_count),
        "mesh_triangles": int(mesh_triangles),
        "output_path": output_path,
    }


class DenseBackend(ABC):
    """Lớp giao diện cơ sở cho các backend tái tạo đậm đặc 3D (Dense MVS)."""
    name: str = "base"

    @abstractmethod
    def is_available(self) -> bool:
        """Kiểm tra xem backend này có khả dụng trên hệ thống hiện tại không."""
        raise NotImplementedError

    @abstractmethod
    def reconstruct(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """
        Thực thi tái tạo bề mặt đậm đặc.
        request chứa:
            - workspace_dir: Thư mục làm việc
            - image_files: Danh sách đường dẫn ảnh
            - sparse_points: Đám mây điểm thưa (tùy chọn)
            - camera_poses: Poses đã giải SfM (tùy chọn)
            - gpu_index: Chỉ số GPU nếu dùng CUDA
        """
        raise NotImplementedError


class CpuDenseBackend(DenseBackend):
    """Backend CPU dựa trên Open3D / Poisson Reconstructor."""
    name: str = "cpu"

    def is_available(self) -> bool:
        try:
            import open3d as o3d
            return True
        except ImportError:
            return False

    def reconstruct(self, request: Dict[str, Any]) -> Dict[str, Any]:
        if not self.is_available():
            return get_dense_execution_status(
                backend_name=self.name,
                requested=True,
                available=False,
                executed=False,
                reason="Open3D is not installed on this CPU environment",
            )

        workspace_dir = Path(request.get("workspace_dir", "."))
        sparse_points = request.get("sparse_points")

        # Ủy quyền cho module4b_dense hiện hữu
        try:
            from ..module4b_dense import densify_point_cloud_cpu
            points_xyz = sparse_points if sparse_points is not None else np.zeros((0, 3))
            colors_rgb = request.get("sparse_colors", np.ones_like(points_xyz) * 0.7)
            
            pcd_dense, stats = densify_point_cloud_cpu(
                points_xyz, colors_rgb, workspace_dir=workspace_dir
            )
            pts_count = len(pcd_dense.points) if pcd_dense is not None else 0
            return get_dense_execution_status(
                backend_name=self.name,
                requested=True,
                available=True,
                executed=True,
                points_count=pts_count,
                reason="CPU Poisson densification completed successfully",
            )
        except Exception as e:
            return get_dense_execution_status(
                backend_name=self.name,
                requested=True,
                available=True,
                executed=False,
                reason=f"CPU densification failed: {str(e)}",
            )


class CudaDenseBackend(DenseBackend):
    """Backend GPU CUDA dựa trên COLMAP PatchMatch Stereo & Stereo Fusion."""
    name: str = "cuda"

    def is_available(self) -> bool:
        # Kiểm tra CUDA qua PyTorch hoặc môi trường NVIDIA
        try:
            import torch
            if torch.cuda.is_available():
                return True
        except ImportError:
            pass

        # Hoặc kiểm tra xem có module4b_dense_gpu sẵn sàng không
        try:
            from ..module4b_dense_gpu import is_colmap_cuda_available
            return is_colmap_cuda_available()
        except ImportError:
            pass

        return False

    def reconstruct(self, request: Dict[str, Any]) -> Dict[str, Any]:
        if not self.is_available():
            return get_dense_execution_status(
                backend_name=self.name,
                requested=True,
                available=False,
                executed=False,
                reason="CUDA / PyTorch GPU or COLMAP CUDA binary is not available on this system",
            )

        try:
            from ..module4b_dense_gpu import run_colmap_dense_mvs_cuda
            workspace_dir = Path(request.get("workspace_dir", "."))
            colmap_ws = Path(request.get("colmap_workspace", workspace_dir / "colmap_work"))
            image_dir = Path(request.get("image_dir", colmap_ws / "images"))
            gpu_index = str(request.get("gpu_index", "0"))

            dense_stats = run_colmap_dense_mvs_cuda(
                colmap_workspace=colmap_ws,
                image_dir=image_dir,
                output_dir=workspace_dir,
                gpu_index=gpu_index,
            )

            pts_cnt = dense_stats.get("dense_points_count", 0)
            executed = dense_stats.get("success", False)
            return get_dense_execution_status(
                backend_name=self.name,
                requested=True,
                available=True,
                executed=executed,
                points_count=pts_cnt,
                output_path=dense_stats.get("dense_ply_path"),
                reason=dense_stats.get("message", "CUDA Dense MVS finished"),
            )
        except Exception as e:
            return get_dense_execution_status(
                backend_name=self.name,
                requested=True,
                available=True,
                executed=False,
                reason=f"CUDA Dense MVS execution error: {str(e)}",
            )


class MockDenseBackend(DenseBackend):
    """Mock backend phục vụ unit tests chạy nhanh độc lập không cần phần cứng 3D/GPU."""
    name: str = "mock"

    def is_available(self) -> bool:
        return True

    def reconstruct(self, request: Dict[str, Any]) -> Dict[str, Any]:
        return get_dense_execution_status(
            backend_name=self.name,
            requested=True,
            available=True,
            executed=True,
            points_count=1000,
            reason="Mock dense backend synthetic success for automated testing",
        )


def select_dense_backend(preferred: str = "cuda") -> DenseBackend:
    """
    Bộ chọn backend Dense MVS thích ứng thông minh:
    - Nếu yêu cầu 'cuda' và CUDA khả dụng -> Trả về CudaDenseBackend()
    - Nếu yêu cầu 'mock' -> Trả về MockDenseBackend()
    - Fallback an toàn về CpuDenseBackend()
    """
    pref = str(preferred).strip().lower()
    if pref == "mock":
        return MockDenseBackend()

    if pref == "cuda":
        cuda_be = CudaDenseBackend()
        if cuda_be.is_available():
            return cuda_be

    return CpuDenseBackend()
