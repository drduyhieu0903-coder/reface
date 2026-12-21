"""Missing clinical evidence must never become population-average patient values."""
from __future__ import annotations

import importlib
import math

import numpy as np
import pytest


@pytest.fixture(params=["cpu", "gpu"])
def measure(request):
    module = importlib.import_module(f"api.engines.{request.param}.pipeline.module6_calibration")
    return module.compute_cleft_clinical_metrics


def landmarks():
    # Deliberately not normative anatomy: measured outputs must derive from these
    # actual coordinates rather than fixed 'normal' values.
    random = np.random.default_rng(42)
    return {index: point.tolist() for index, point in enumerate(random.normal(size=(478, 3)) * 10)}


def assert_unavailable(result):
    assert result["available"] is False
    assert result["success"] is False
    assert result["status"] == "unavailable"
    assert result["reason"]
    assert result["is_cleft"] is None
    for key in ("cleft_width_mm", "philtrum_width_mm", "alveolar_gap_mm", "philtrum_length_mm",
                "alar_width_mm", "alar_base_width_mm", "lower_facial_height_mm", "nasal_projection_mm",
                "columella_deviation_deg", "intercanthal_distance_mm", "alar_width_ratio"):
        assert key in result and result[key] is None, (key, result.get(key))


@pytest.mark.parametrize("data", [None, {}, {1: [0, 0, 0]}])
def test_missing_or_incomplete_landmarks_are_unavailable(measure, data):
    assert_unavailable(measure(data))


def test_missing_required_landmark_is_unavailable_even_with_large_dictionary(measure):
    points = landmarks()
    del points[37]
    assert_unavailable(measure(points))


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_required_landmark_is_unavailable(measure, value):
    points = landmarks()
    points[37][1] = value
    assert_unavailable(measure(points))


@pytest.mark.parametrize("point", [[1, 2], [1, 2, 3, 4], None, ["invalid", 1, 2]])
def test_malformed_landmark_is_unavailable(measure, point):
    points = landmarks()
    points[37] = point
    assert_unavailable(measure(points))


@pytest.mark.parametrize("scale", [None, 0, -1, float("nan"), float("inf")])
def test_invalid_scale_is_unavailable(measure, scale):
    assert_unavailable(measure(landmarks(), scale_factor=scale))


def test_degenerate_landmarks_do_not_mean_normal_anatomy(measure):
    assert_unavailable(measure({index: [0, 0, 0] for index in range(478)}))


def test_overflow_is_unavailable_not_infinite_measurements(measure):
    assert_unavailable(measure(landmarks(), scale_factor=1e308))


def test_valid_metrics_are_computed_and_scale_with_input(measure):
    points = landmarks()
    first = measure(points)
    second = measure(points, scale_factor=2)
    assert first["available"] is True
    assert first["success"] is True
    assert first["reason"] is None
    expected = np.linalg.norm(np.asarray(points[267]) - points[37])
    assert first["cleft_width_mm"] == round(expected, 1)
    assert second["cleft_width_mm"] == round(expected * 2, 1)
    assert first["alveolar_gap_source"] == "heuristic_estimate_not_optical_measurement"
    for key, value in first.items():
        if isinstance(value, (int, float)):
            assert math.isfinite(value), key


@pytest.fixture(params=["cpu", "gpu"])
def icp_measure(request):
    module = importlib.import_module(f"api.engines.{request.param}.pipeline.module6_calibration")
    return module.compute_asymmetry_icp


def test_empty_icp_has_no_zero_patient_measurement(icp_measure):
    import open3d as o3d
    for mesh in (None, o3d.geometry.TriangleMesh()):
        result = icp_measure(mesh)
        assert result["available"] is False
        assert result["asymmetry_rmse_mm"] is None
        assert result["transformation_matrix"] is None


def test_nonfinite_icp_geometry_is_unavailable(icp_measure):
    import open3d as o3d
    mesh = o3d.geometry.TriangleMesh.create_box()
    points = np.asarray(mesh.vertices).copy()
    points[0, 0] = float("nan")
    mesh.vertices = o3d.utility.Vector3dVector(points)
    result = icp_measure(mesh)
    assert result["available"] is False
    assert result["asymmetry_rmse_mm"] is None


@pytest.mark.parametrize("fitness,rmse", [(0, 0), (float("nan"), 0), (1, float("nan")), (1, float("inf"))])
def test_invalid_icp_result_is_not_reported_as_normal(icp_measure, monkeypatch, fitness, rmse):
    import open3d as o3d
    from types import SimpleNamespace
    monkeypatch.setattr(o3d.pipelines.registration, "registration_icp", lambda *args, **kwargs: SimpleNamespace(
        fitness=fitness, inlier_rmse=rmse, transformation=np.eye(4)))
    result = icp_measure(o3d.geometry.TriangleMesh.create_box())
    assert result["available"] is False
    assert result["asymmetry_rmse_mm"] is None
    assert "mild" not in result["clinical_assessment"].lower()


def test_valid_icp_keeps_existing_scalar_and_threshold(icp_measure, monkeypatch):
    import open3d as o3d
    from types import SimpleNamespace
    monkeypatch.setattr(o3d.pipelines.registration, "registration_icp", lambda *args, **kwargs: SimpleNamespace(
        fitness=0.8, inlier_rmse=1.23, transformation=np.eye(4)))
    result = icp_measure(o3d.geometry.TriangleMesh.create_box())
    assert result["available"] is True
    assert result["asymmetry_rmse_mm"] == 1.23
    assert result["icp_fitness"] == 0.8
    assert "mức độ nhẹ" in result["clinical_assessment"]
