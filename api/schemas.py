"""Pydantic request/response models."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator, model_validator


class JobStatus(str, Enum):
    queued = "queued"
    running = "running"
    succeeded = "succeeded"
    failed = "failed"
    cancelled = "cancelled"


# Stages reported while a job is running, in order (Q14). Used by the pipeline's progress_cb.
JOB_STAGES = (
    "extracting_frames",
    "detecting_markers",
    "sfm",
    "meshing",
    "calibrating",
    "texturing",
    "analysing",
)


class ReconstructionOptions(BaseModel):
    """Tham số tái tạo client được phép chỉnh. Các tham số khác giữ mặc định của CLI."""

    model_config = ConfigDict(extra="forbid")

    engine: Literal["cpu", "gpu"] = Field("cpu", description="Scientific engine; GPU requires NVIDIA CUDA PatchMatch and never falls back to CPU")
    preset: Literal["fast", "balanced", "deep", "max"] = Field(
        "deep",
        description="CPU theo các chế độ của ứng dụng Streamlit gốc — fast: Siêu Tốc (45 khung, texture 1024) · "
                    "balanced: Cân Bằng (60 khung, texture 2048) · deep: COLMAP Chuyên Sâu, mặc định của app gốc "
                    "(90 khung, lưới mịn ~30k đỉnh, texture 2048) · max: 4K Max (80 khung, texture 4096, chậm). "
                    "GPU: deep như balanced",
    )
    forehead_marker_mm: float = Field(30.0, gt=0, le=200, description="Kích thước tem trán (mm)")
    cheek_marker_mm: float = Field(15.0, gt=0, le=200, description="Kích thước tem má (mm)")
    chin_marker_mm: float = Field(15.0, gt=0, le=200, description="Kích thước tem cằm (mm)")
    marker_sizes: dict[int, float] | None = Field(
        None, description="Kích thước danh định (mm) theo ID marker, ví dụ {\"3\": 30, \"1\": 15}"
    )
    aruco_dicts: str | None = Field(
        None, pattern=r"^DICT_[A-Z0-9_]+$", description="Từ điển ArUco, ví dụ DICT_6X6_250"
    )
    pose_binning: bool = Field(
        False, description="Chỉ giữ 1 khung hình cho mỗi khoang 15° góc quay đầu (tối đa 8) — quá ít cho giao thoa đa góc"
    )
    expression_mode: Literal["balanced", "strict", "off"] = Field(
        "off", description="Lọc biểu cảm/chuyển động — chỉ có tác dụng khi pose_binning=false"
    )
    inpaint_markers: bool = Field(
        False, description="Tẩy thẻ ArUco khỏi texture da mặt (mặc định tắt như app gốc, giữ thẻ để kiểm định 1:1 mm)"
    )
    marker_removal: Literal["geometry", "inpaint"] = Field(
        "geometry",
        description="Cách tẩy thẻ khi inpaint_markers=true: geometry = theo shading của mesh 3D (mặc định), inpaint = vá ảnh 2D cũ",
    )
    export_3dprint_solid: bool = Field(True, description="Xuất khối đặc STL cho in 3D")
    frame_scale: float | None = Field(None, ge=0.1, le=1.0, description="Override preset frame scale")
    frame_step: int | None = Field(None, ge=1, le=120)
    max_frames: int | None = Field(None, ge=3, le=500)
    max_image_dimension: int | None = Field(1920, ge=256, le=8192, description="Resolution cap; null preserves native resolution")
    colmap: bool = Field(False, description="CPU optional SfM; GPU always requires/enables COLMAP")
    deformity_refiner: bool = False
    pathology_mode: bool = False
    display_mesh: bool = Field(False, description="Aesthetic display mesh, not raw measurement geometry")
    relief_gain: float = Field(6.0, ge=0, le=30, description="Depth displacement in deformity_refiner + pathology_mode only, not the sparse SfM stage")
    max_protrusion_mm: float = Field(45.0, gt=0, le=100)
    swelling_region: str = Field("right_cheek", pattern=r"^[a-z_]{1,64}$")
    swelling_height: float = Field(15.0, ge=0, le=50)
    swelling_radius: float = Field(28.0, gt=0, le=100)

    @field_validator("marker_sizes")
    @classmethod
    def _positive_sizes(cls, value: dict[int, float] | None):
        if value is not None:
            for marker_id, size in value.items():
                if marker_id < 0 or not (0 < size <= 200):
                    raise ValueError("marker id must be >= 0 and size in (0, 200] mm")
        return value


    @model_validator(mode="after")
    def _relief_requires_refinement(self):
        # Default is inert outside the optional refinement stage. A non-default
        # request must not be silently accepted when that stage cannot use it.
        if self.relief_gain != 6.0 and not (self.deformity_refiner and self.pathology_mode):
            raise ValueError("Custom relief_gain requires deformity_refiner=true and pathology_mode=true")
        return self


class JobError(BaseModel):
    code: str = Field(description="Mã tiếng Anh ổn định, ví dụ marker_not_detected, sfm_failed, timeout")
    message: str
    detail: Any = Field(None, description="Thường gồm stage đang chạy khi lỗi và lý do kỹ thuật")


class EngineCapability(BaseModel):
    id: Literal["cpu", "gpu"]
    label: str
    available: bool
    reason: str | None = None
    hardware: str
    dense_method: str
    backend: str | None = None


class Capabilities(BaseModel):
    default_engine: Literal["cpu", "gpu"] = "cpu"
    engines: list[EngineCapability]
    presets: list[str]


RECONSTRUCTION_NAME_MAX_LENGTH = 120
ReconstructionName = Annotated[
    str, StringConstraints(max_length=RECONSTRUCTION_NAME_MAX_LENGTH, pattern=r"^[^\x00]*$"),
]


class ReconstructionNames(BaseModel):
    project_name: ReconstructionName | None = None
    patient_name: ReconstructionName | None = None


ModelType = Literal["facial", "cbct", "ios", "organ"]


class Job(BaseModel):
    id: str
    engine: Literal["cpu", "gpu"] = "cpu"
    status: JobStatus
    stage: str | None = Field(None, description="Bước đang chạy (chỉ khi running): " + ", ".join(JOB_STAGES))
    progress: float = 0.0
    queue_position: int | None = None
    input_filename: str
    project_name: str | None = None
    model_type: ModelType | None = None
    can_delete: bool | None = None
    options: ReconstructionOptions
    created_at: datetime
    started_at: datetime | None = None
    finished_at: datetime | None = None
    error: JobError | None = None


class JobDetail(Job):
    patient_name: str | None = None
    can_delete: bool


class JobList(BaseModel):
    items: list[Job]


class OutputFile(BaseModel):
    name: str
    size_bytes: int
    url: str


class OutputFileList(BaseModel):
    items: list[OutputFile]


class MarkerRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dictionary: str = Field("DICT_4X4_50", pattern=r"^DICT_[A-Z0-9_]+$")
    marker_id: int = Field(0, ge=0)
    size_mm: float = Field(30.0, gt=0, le=300)
    dpi: int = Field(300, ge=72, le=1200)


class MarkerSheet(BaseModel):
    name: str
    size_bytes: int
    url: str


class MarkerSheetList(BaseModel):
    items: list[MarkerSheet]


ShareRole = Literal["viewer", "editor"]


class RevokeInput(BaseModel):
    email: str

    @field_validator("email")
    @classmethod
    def _email(cls, value: str) -> str:
        from .auth import normalize_email
        return normalize_email(value)


class ShareInput(RevokeInput):
    role: ShareRole


class ShareItem(BaseModel):
    email: str
    role: ShareRole
    created_at: datetime


class ShareList(BaseModel):
    items: list[ShareItem]


class CanvasPublicLink(BaseModel):
    token: str | None


class CanvasPublicLinkInput(BaseModel):
    enabled: bool


class SharedCanvas(BaseModel):
    id: str
    project_name: str | None
    owner_name: str
    role: ShareRole
    model_type: ModelType | None = None
    created_at: datetime
    shared_at: datetime


class SharedCanvasList(BaseModel):
    items: list[SharedCanvas]


class CanvasInfo(BaseModel):
    id: str
    project_name: str | None
    patient_name: str | None = None
    status: JobStatus
    role: Literal["owner", "editor", "viewer"]
    owner_name: str
    model_type: ModelType | None = None
    created_at: datetime
    can_delete: bool


class CanvasUpdateInput(BaseModel):
    project_name: ReconstructionName | None = None
    patient_name: ReconstructionName | None = None
    model_type: ModelType | None = None
    apply_color_filter: bool = True


class CanvasVersionItem(BaseModel):
    version: int
    reason: str
    detail: dict | None
    created_by_name: str
    created_at: datetime
    files_version: int
    mine: bool


class CanvasVersionList(BaseModel):
    items: list[CanvasVersionItem]


class CanvasRestoreResult(BaseModel):
    version: int


class AuditItem(BaseModel):
    at: datetime
    actor_email: str
    action: str
    detail: dict | None


class AuditList(BaseModel):
    items: list[AuditItem]
