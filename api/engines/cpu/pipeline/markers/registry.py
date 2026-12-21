"""
ArUco 3D V3 - Strict Physical Marker Registry
Theo đặc tả ARUCO_3D_V3_MIGRATION_GUIDE.md (P0-04, P0-05):
- Physical size là thuộc tính cố định của (dictionary, id)
- Không dùng vị trí Y hoặc kích thước pixel để đoán kích thước 15mm hay 30mm.
"""

from typing import Dict, Optional, Tuple
from ..domain.models import MarkerSpec


# Registry chuẩn hóa các thẻ ArUco lâm sàng được công nhận
DEFAULT_MARKER_REGISTRY: Dict[str, MarkerSpec] = {
    # Hệ thẻ Đai trán & Điểm chuẩn 30.0mm (DICT_6X6_250)
    "DICT_6X6_250:0": MarkerSpec(
        dictionary="DICT_6X6_250",
        marker_id=0,
        role="forehead_center_headband",
        size_mm=30.0,
    ),
    "DICT_6X6_250:1": MarkerSpec(
        dictionary="DICT_6X6_250",
        marker_id=1,
        role="forehead_right_headband",
        size_mm=30.0,
    ),
    "DICT_6X6_250:2": MarkerSpec(
        dictionary="DICT_6X6_250",
        marker_id=2,
        role="cheek_left_micro",
        size_mm=15.0,
    ),
    "DICT_6X6_250:3": MarkerSpec(
        dictionary="DICT_6X6_250",
        marker_id=3,
        role="cheek_right_micro",
        size_mm=15.0,
    ),
    "DICT_6X6_250:4": MarkerSpec(
        dictionary="DICT_6X6_250",
        marker_id=4,
        role="chin_micro",
        size_mm=15.0,
    ),

    # Hệ thẻ Đai trán DICT_4X4_50
    "DICT_4X4_50:0": MarkerSpec(
        dictionary="DICT_4X4_50",
        marker_id=0,
        role="headband_center",
        size_mm=30.0,
    ),
    "DICT_4X4_50:1": MarkerSpec(
        dictionary="DICT_4X4_50",
        marker_id=1,
        role="headband_left",
        size_mm=30.0,
    ),
    "DICT_4X4_50:2": MarkerSpec(
        dictionary="DICT_4X4_50",
        marker_id=2,
        role="headband_right",
        size_mm=30.0,
    ),
    "DICT_4X4_50:3": MarkerSpec(
        dictionary="DICT_4X4_50",
        marker_id=3,
        role="scale_bar_15mm",
        size_mm=15.0,
    ),
    "DICT_4X4_50:4": MarkerSpec(
        dictionary="DICT_4X4_50",
        marker_id=4,
        role="scale_bar_30mm",
        size_mm=30.0,
    ),

    # Hệ thẻ DICT_4X4_100 & DICT_5X5_100 bổ trợ
    "DICT_4X4_100:0": MarkerSpec(
        dictionary="DICT_4X4_100",
        marker_id=0,
        role="calibration_rig_target",
        size_mm=30.0,
    ),
    "DICT_5X5_100:0": MarkerSpec(
        dictionary="DICT_5X5_100",
        marker_id=0,
        role="calibration_rig_target",
        size_mm=30.0,
    ),
}

# Runtime active registry (cho phép người dùng cấu hình mở rộng qua file cấu hình hoặc UI)
_ACTIVE_REGISTRY: Dict[str, MarkerSpec] = dict(DEFAULT_MARKER_REGISTRY)


def make_marker_key(dictionary: str, marker_id: int) -> str:
    """Tạo khóa chuẩn hóa duy nhất cho cặp (dictionary, id)."""
    clean_dict = str(dictionary).strip().upper()
    return f"{clean_dict}:{int(marker_id)}"


def register_marker_spec(spec: MarkerSpec) -> None:
    """Đăng ký hoặc ghi đè một cấu hình thẻ vật lý vào registry đang hoạt động."""
    _ACTIVE_REGISTRY[spec.key] = spec


def get_marker_spec(dictionary: str, marker_id: int) -> Optional[MarkerSpec]:
    """Tra cứu cấu hình thẻ từ (dictionary, marker_id)."""
    key = make_marker_key(dictionary, marker_id)
    return _ACTIVE_REGISTRY.get(key)


def resolve_marker_size_mm(
    dictionary: str,
    marker_id: int,
    fallback_size_mm: float = 30.0,
) -> Tuple[float, bool]:
    """
    Tra cứu kích thước mm thực tế của marker theo khóa (dictionary, id).
    Trả về:
        (size_mm, is_from_registry)
    Nếu không tìm thấy trong registry, trả về (fallback_size_mm, False).
    """
    spec = get_marker_spec(dictionary, marker_id)
    if spec is not None:
        return float(spec.size_mm), True
    return float(fallback_size_mm), False


def is_registered_marker(dictionary: str, marker_id: int) -> bool:
    """Kiểm tra xem thẻ đã được khai báo chính thức trong registry chưa."""
    key = make_marker_key(dictionary, marker_id)
    return key in _ACTIVE_REGISTRY


def reset_registry_to_default() -> None:
    """Khôi phục registry về danh mục chuẩn ban đầu."""
    global _ACTIVE_REGISTRY
    _ACTIVE_REGISTRY = dict(DEFAULT_MARKER_REGISTRY)
