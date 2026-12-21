"""
ArUco 3D V3 - Domain Module
Exposes core domain classes and QA readiness evaluation.
"""

from .qa import MetricReadiness, evaluate_readiness
from .models import (
    MarkerSpec,
    MarkerObservation,
    MeasurementLandmarks,
    CameraProfile,
    CameraPoseQA,
)

__all__ = [
    "MetricReadiness",
    "evaluate_readiness",
    "MarkerSpec",
    "MarkerObservation",
    "MeasurementLandmarks",
    "CameraProfile",
    "CameraPoseQA",
]
