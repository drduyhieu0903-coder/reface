"""
ArUco 3D V3 - Domain Models & Data Structures
Theo đặc tả ARUCO_3D_V3_MIGRATION_GUIDE.md:
- MarkerSpec & MarkerObservation (P0-04, P0-05)
- MeasurementLandmarks: Measurement Truth Path (P0-02, P1-91)
- CameraProfile: Calibrated camera model schema (P0-03)
- CameraPoseQA: Pose validation QA
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
import numpy as np


@dataclass(frozen=True)
class MarkerSpec:
    """
    Quy chuẩn vật lý bắt buộc của một thẻ ArUco (P0-04, P0-05).
    Khóa duy nhất luôn là (dictionary:marker_id), tuyệt đối không suy đoán kích thước
    bằng diện tích pixel hoặc tọa độ Y trên ảnh.
    """
    dictionary: str
    marker_id: int
    role: str
    size_mm: float

    @property
    def key(self) -> str:
        return f"{self.dictionary}:{self.marker_id}"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "key": self.key,
            "dictionary": self.dictionary,
            "marker_id": self.marker_id,
            "role": self.role,
            "size_mm": float(self.size_mm),
        }


@dataclass
class MarkerObservation:
    """
    Quan sát của một thẻ ArUco trong khung hình cụ thể.
    """
    key: str
    marker_id: int
    dictionary: str
    nominal_size_mm: float
    corners_px: np.ndarray
    rvec: Optional[np.ndarray] = None
    tvec: Optional[np.ndarray] = None
    quality: float = 1.0
    frame_idx: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "key": self.key,
            "id": self.marker_id,
            "dictionary": self.dictionary,
            "nominal_size_mm": float(self.nominal_size_mm),
            "corners_px": self.corners_px.tolist() if isinstance(self.corners_px, np.ndarray) else self.corners_px,
            "quality": float(self.quality),
            "frame_idx": self.frame_idx,
        }


@dataclass
class MeasurementLandmarks:
    """
    Measurement Truth Path (Đường dẫn Dữ liệu Đo đạc Độc lập):
    - Zero biological assumption.
    - Các mốc giải phẫu không triangulate thành công từ giao thoa tia BẮT BUỘC giữ np.nan.
    - Tuyệt đối KHÔNG áp dụng làm mượt Taubin, KHÔNG điêu khắc thẩm mỹ, KHÔNG hoàn thiện bằng template tổng hợp.
    - Mọi tính toán nhân trắc học (Ex-Ex, Prn-Sn, khe hở môi vòm) chỉ được đọc từ mảng này.
    """
    xyz_mm: np.ndarray               # shape (N, 3), float64; điểm chưa triangulate là np.nan
    valid_mask: np.ndarray           # shape (N,), bool; True nếu điểm thực sự được giao thoa tia
    landmark_ids: Optional[List[int]] = None
    uncertainty_mm: Optional[np.ndarray] = None  # shape (N,) hoặc (N, 3)
    coordinate_frame: str = "metric_aruco_canonical_mm"
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def num_landmarks(self) -> int:
        return len(self.xyz_mm)

    @property
    def valid_count(self) -> int:
        return int(np.sum(self.valid_mask))

    def get_landmark(self, idx: int) -> Optional[np.ndarray]:
        """Lấy tọa độ [x, y, z] mm nếu mốc hợp lệ, ngược lại trả về None."""
        if 0 <= idx < len(self.valid_mask) and self.valid_mask[idx]:
            val = self.xyz_mm[idx]
            if np.all(np.isfinite(val)):
                return val
        return None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "valid_count": self.valid_count,
            "total_count": self.num_landmarks,
            "coordinate_frame": self.coordinate_frame,
            "valid_mask": self.valid_mask.tolist(),
            "xyz_mm": np.where(np.isnan(self.xyz_mm), None, self.xyz_mm).tolist(),
            "metadata": self.metadata,
        }


@dataclass
class CameraProfile:
    """
    Hồ sơ hiệu chuẩn quang học máy ảnh (P0-03).
    Loại bỏ việc giả định mặc định góc nhìn FOV=65° và méo hình bằng 0.
    """
    camera_id: str
    resolution: Tuple[int, int]  # (width, height)
    fx: float
    fy: float
    cx: float
    cy: float
    dist_coeffs: np.ndarray      # shape (5,) hoặc (8,)
    model: str = "opencv_pinhole"
    rms_px: float = 0.0
    calibration_date: Optional[str] = None
    calibration_target: Optional[str] = None
    is_calibrated: bool = False

    def get_camera_matrix(self) -> np.ndarray:
        return np.array([
            [self.fx, 0.0, self.cx],
            [0.0, self.fy, self.cy],
            [0.0, 0.0, 1.0]
        ], dtype=np.float64)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "camera_id": self.camera_id,
            "resolution": list(self.resolution),
            "fx": float(self.fx),
            "fy": float(self.fy),
            "cx": float(self.cx),
            "cy": float(self.cy),
            "dist_coeffs": self.dist_coeffs.tolist() if isinstance(self.dist_coeffs, np.ndarray) else list(self.dist_coeffs),
            "model": self.model,
            "rms_px": float(self.rms_px),
            "calibration_date": self.calibration_date,
            "calibration_target": self.calibration_target,
            "is_calibrated": bool(self.is_calibrated),
        }


@dataclass
class CameraPoseQA:
    """Đánh giá độ tin cậy của camera pose từ ArUco / SfM."""
    frame_idx: int
    is_valid: bool
    reprojection_error_px: float = 0.0
    inlier_ratio: float = 0.0
    reason: Optional[str] = None
