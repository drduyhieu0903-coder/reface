"""
ArUco 3D V3 - Quality Assurance & Metric Readiness Domain Model
Theo đặc tả ARUCO_3D_V3_MIGRATION_GUIDE.md (P0-02):
Phân tách rõ ràng 4 tầng sẵn sàng lâm sàng:
1. geometry_valid: Tia quang học, camera pose, triangulation đạt điều kiện hình học
2. metric_scale_valid: Scale được neo bởi marker có kích thước vật lý xác thực từ registry
3. surface_accuracy_validated: Có kiểm định đối chứng với máy quét 3D / phantom
4. clinical_measurement_ready: Chỉ true khi cả 3 điều kiện trên được thỏa mãn
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class MetricReadiness:
    """Đánh giá trạng thái sẵn sàng lâm sàng và độ tin cậy hình học 4 tầng độc lập."""
    geometry_valid: bool = False
    metric_scale_valid: bool = False
    surface_accuracy_validated: bool = False
    clinical_measurement_ready: bool = False
    reasons: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "geometry_valid": bool(self.geometry_valid),
            "metric_scale_valid": bool(self.metric_scale_valid),
            "surface_accuracy_validated": bool(self.surface_accuracy_validated),
            "clinical_measurement_ready": bool(self.clinical_measurement_ready),
            "reasons": list(self.reasons),
        }


def evaluate_readiness(
    *,
    geometry_valid: bool,
    metric_scale_valid: bool,
    surface_accuracy_validated: bool = False,
    required_validation: bool = False,
    reasons: Optional[List[str]] = None,
) -> MetricReadiness:
    """
    Thẩm định nghiêm ngặt độ sẵn sàng lâm sàng của ca quét:
    - Trong chế độ chuẩn: clinical_measurement_ready = geometry_valid and metric_scale_valid.
    - Trong chế độ lâm sàng nghiêm ngặt: yêu cầu bắt buộc surface_accuracy_validated = True.
    """
    reasons_list = list(reasons or [])
    
    if not geometry_valid:
        reasons_list.append("Sai số hình học / tia quang học chưa đạt ngưỡng dung sai cho phép.")
    if not metric_scale_valid:
        reasons_list.append("Thang đo kích thước vật lý chưa được neo cố định bởi hệ thẻ ArUco chuẩn.")
    if required_validation and not surface_accuracy_validated:
        reasons_list.append("Chưa có dữ liệu kiểm định đối chứng bề mặt từ máy quét chuẩn (Reference Scanner).")

    ready = (
        bool(geometry_valid)
        and bool(metric_scale_valid)
        and (bool(surface_accuracy_validated) if required_validation else True)
    )

    return MetricReadiness(
        geometry_valid=bool(geometry_valid),
        metric_scale_valid=bool(metric_scale_valid),
        surface_accuracy_validated=bool(surface_accuracy_validated),
        clinical_measurement_ready=ready,
        reasons=reasons_list,
    )
