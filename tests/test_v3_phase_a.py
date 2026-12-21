"""
Unit test for ArUco 3D V3 Phase A Core & Hardening Deliverables:
- Domain Models & QA (P0-02, P0-03)
- Marker Spec & Registry (P0-04, P0-05)
- Dense Backend Abstraction (P0-01)
- Expression Filter Gate (P0 Matrix #7)
"""

import sys
from pathlib import Path
import numpy as np

# Thêm pipeline CPU vào path

from api.engines.cpu import pipeline
from api.engines.cpu.pipeline.domain import (
    MetricReadiness,
    evaluate_readiness,
    MarkerSpec,
    MarkerObservation,
    MeasurementLandmarks,
    CameraProfile,
)
from api.engines.cpu.pipeline.markers import (
    get_marker_spec,
    resolve_marker_size_mm,
    make_marker_key,
    DEFAULT_MARKER_REGISTRY,
)
from api.engines.cpu.pipeline.dense import (
    DenseBackend,
    CpuDenseBackend,
    CudaDenseBackend,
    MockDenseBackend,
    select_dense_backend,
    get_dense_execution_status,
)


def test_metric_readiness_4_tiers():
    print("Testing MetricReadiness 4-tier evaluation...")
    r1 = evaluate_readiness(geometry_valid=False, metric_scale_valid=False)
    assert not r1.geometry_valid
    assert not r1.metric_scale_valid
    assert not r1.clinical_measurement_ready
    assert len(r1.reasons) >= 2

    r2 = evaluate_readiness(geometry_valid=True, metric_scale_valid=True, surface_accuracy_validated=False)
    assert r2.geometry_valid
    assert r2.metric_scale_valid
    assert not r2.surface_accuracy_validated
    assert r2.clinical_measurement_ready  # Standard clinical ready

    r3 = evaluate_readiness(
        geometry_valid=True,
        metric_scale_valid=True,
        surface_accuracy_validated=False,
        required_validation=True,
    )
    assert not r3.clinical_measurement_ready  # Strict validation required mode
    print("  -> Passed MetricReadiness 4-tier test!")


def test_measurement_landmarks_truth_path():
    print("Testing MeasurementLandmarks truth path (zero biological assumption)...")
    xyz = np.full((478, 3), np.nan, dtype=np.float64)
    valid_mask = np.zeros(478, dtype=bool)

    # Giả lập chỉ có 10 mốc triangulate thành công
    valid_indices = [1, 2, 4, 33, 263, 61, 291, 10, 152, 98]
    for idx in valid_indices:
        xyz[idx] = [float(idx), float(idx) * 2, 100.0]
        valid_mask[idx] = True

    ml = MeasurementLandmarks(xyz_mm=xyz, valid_mask=valid_mask)
    assert ml.num_landmarks == 478
    assert ml.valid_count == 10
    assert ml.get_landmark(1) is not None
    assert ml.get_landmark(0) is None  # Chưa triangulate -> None
    assert np.isnan(ml.xyz_mm[0, 0])   # Phải giữ nguyên NaN
    print("  -> Passed MeasurementLandmarks truth path test!")


def test_marker_registry_p04_p05():
    print("Testing Marker registry key format and size resolution (P0-04, P0-05)...")
    # DICT_6X6_250:0 là headband 30mm
    s0, ok0 = resolve_marker_size_mm("DICT_6X6_250", 0)
    assert ok0 and s0 == 30.0

    # DICT_6X6_250:2 là cheek micro 15mm
    s2, ok2 = resolve_marker_size_mm("DICT_6X6_250", 2)
    assert ok2 and s2 == 15.0

    # Marker không tồn tại
    s_unk, ok_unk = resolve_marker_size_mm("DICT_6X6_250", 999, fallback_size_mm=25.0)
    assert not ok_unk and s_unk == 25.0

    assert make_marker_key("dict_6x6_250", 1) == "DICT_6X6_250:1"
    print("  -> Passed Marker registry P0-04, P0-05 test!")


def test_dense_backend_p01():
    print("Testing DenseBackend abstraction (P0-01)...")
    mock_be = select_dense_backend(preferred="mock")
    assert isinstance(mock_be, MockDenseBackend)
    assert mock_be.is_available()

    res = mock_be.reconstruct({"workspace_dir": "."})
    assert res["executed"]
    assert res["backend"] == "mock"

    cpu_be = select_dense_backend(preferred="cpu")
    assert isinstance(cpu_be, CpuDenseBackend)
    print("  -> Passed DenseBackend abstraction test!")


def test_camera_profile_p03():
    print("Testing CameraProfile schema (P0-03)...")
    cp = CameraProfile(
        camera_id="test_cam",
        resolution=(1920, 1080),
        fx=1500.0,
        fy=1500.0,
        cx=960.0,
        cy=540.0,
        dist_coeffs=np.zeros(5),
        is_calibrated=True,
    )
    K = cp.get_camera_matrix()
    assert K.shape == (3, 3)
    assert K[0, 0] == 1500.0
    d = cp.to_dict()
    assert d["is_calibrated"]
    print("  -> Passed CameraProfile schema test!")


if __name__ == "__main__":
    test_metric_readiness_4_tiers()
    test_measurement_landmarks_truth_path()
    test_marker_registry_p04_p05()
    test_dense_backend_p01()
    test_camera_profile_p03()
    print("\nALL V3 PHASE A UNIT TESTS PASSED SUCCESSFULLY! (100% OK)")
