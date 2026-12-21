"""Validate persisted camera profiles used by reconstruction and legacy imports."""
from __future__ import annotations

import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class CalibrationProfile(BaseModel):
    model_config = ConfigDict(extra="allow", allow_inf_nan=False)
    success: Literal[True] = True
    image_width: int = Field(gt=0, le=16000)
    image_height: int = Field(gt=0, le=16000)
    camera_matrix: list[list[float]]
    dist_coeffs: list[float]

    @field_validator("camera_matrix")
    @classmethod
    def valid_camera_matrix(cls, value):
        if len(value) != 3 or any(len(row) != 3 for row in value):
            raise ValueError("camera_matrix must be 3 x 3")
        if not all(math.isfinite(v) for row in value for v in row):
            raise ValueError("camera_matrix must contain finite numbers")
        if value[0][0] <= 0 or value[1][1] <= 0 or value[2] != [0, 0, 1]:
            raise ValueError("invalid pinhole camera matrix")
        return value

    @field_validator("dist_coeffs")
    @classmethod
    def valid_distortion(cls, value):
        if len(value) not in (4, 5, 8, 12, 14) or not all(math.isfinite(v) for v in value):
            raise ValueError("dist_coeffs must contain 4, 5, 8, 12 or 14 finite coefficients")
        return value

