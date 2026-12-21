"""Uniform error envelope: {"error": {"code": <english slug>, "message": <Vietnamese text>, "detail": ...}}."""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from .storage import StorageError, StorageObjectMissing

MESSAGES: dict[str, str] = {
    "studio_conflict": "Người khác đã lưu canvas này sau khi bạn mở. Hãy tải bản mới hoặc ghi đè.",
    "share_self": "Không thể chia sẻ cho chính chủ sở hữu dự án.",
    "share_limit": "Mỗi canvas chỉ chia sẻ tối đa 50 email.",
    "share_not_found": "Email này chưa được chia sẻ.",
    "canvas_read_only": "Bạn chỉ có quyền xem canvas này.",
    "unauthorized": "Bạn chưa đăng nhập hoặc phiên đăng nhập đã hết hạn.",
    "forbidden": "Bạn không có quyền thực hiện thao tác này.",
    "csrf_failed": "Không xác thực được yêu cầu. Vui lòng tải lại trang.",
    "storage_unavailable": "Không truy cập được kho lưu trữ tệp. Vui lòng thử lại sau.",
    "storage_object_missing": "Tệp không còn trong kho lưu trữ.",
    "storage_not_configured": "Kho lưu trữ tệp chưa được cấu hình trên máy chủ.",
    "not_found": "Không tìm thấy tài nguyên.",
    "job_not_found": "Không tìm thấy job tái tạo.",
    "file_not_found": "Không tìm thấy tệp kết quả.",
    "job_not_finished": "Job chưa hoàn tất, chưa có kết quả.",
    "job_failed": "Job tái tạo đã thất bại, không có kết quả.",
    "result_not_available": "Job này không có kết quả được yêu cầu.",
    "canvas_locked": "Người khác đang chỉnh lưới hoặc texture. Vui lòng chờ.",
    "canvas_lock_required": "Cần giữ khóa chỉnh sửa trước khi lưu lưới hoặc texture.",
    "version_not_found": "Không tìm thấy phiên bản.",
    "version_conflict": "Canvas đã có phiên bản mới hơn. Vui lòng xem lại lịch sử.",
    "queue_full": "Hàng đợi đang đầy, vui lòng thử lại sau.",
    "file_too_large": "Tệp tải lên vượt quá dung lượng cho phép.",
    "unsupported_file_type": "Định dạng tệp không được hỗ trợ.",
    "invalid_options": "Tham số tái tạo không hợp lệ.",
    "engine_unavailable": "Engine được chọn không khả dụng trên máy chủ này.",
    "gpu_execution_failed": "CUDA Dense MVS thất bại; job GPU không được thay thế bằng kết quả CPU.",
    "validation_error": "Dữ liệu yêu cầu không hợp lệ.",
    "invalid_input": "Đầu vào không hợp lệ.",
    "invalid_marker": "Thông số marker không hợp lệ.",
    "invalid_project": "Project Studio không hợp lệ.",
    "invalid_mesh": "Lưới 3D trong Project Studio không hợp lệ.",
    "invalid_texture": "Texture trong Project Studio không hợp lệ.",
    "method_not_allowed": "Phương thức HTTP không được hỗ trợ.",
    "internal_error": "Lỗi hệ thống không mong muốn.",
    # ---- persisted reconstruction job failures (error.code) ----
    "video_not_found": "Không tìm thấy video đầu vào của job.",
    "video_unreadable": "Không đọc được video tải lên (tệp hỏng hoặc codec không hỗ trợ).",
    "no_usable_frames": "Không trích xuất được khung hình sắc nét nào từ video.",
    "marker_not_detected": "Không phát hiện được thẻ ArUco nào trong video.",
    "frame_extraction_failed": "Trích xuất khung hình thất bại.",
    "marker_detection_failed": "Phát hiện thẻ ArUco thất bại.",
    "sfm_failed": "Tái tạo 3D (SfM) thất bại.",
    "meshing_failed": "Tạo lưới 3D thất bại.",
    "calibration_failed": "Định chuẩn tỷ lệ 1:1 mm thất bại.",
    "texturing_failed": "Tạo texture hoặc khối in 3D thất bại.",
    "clinical_analysis_failed": "Hoàn thiện kết quả tái tạo thất bại.",
    "reconstruction_failed": "Tái tạo 3D thất bại.",
    "timeout": "Job vượt quá thời gian cho phép.",
    "interrupted": "Job bị gián đoạn do máy chủ dừng hoặc khởi động lại.",
    "worker_crashed": "Tiến trình tái tạo bị dừng đột ngột.",
}

# Failure while the pipeline was in a given stage (see schemas.JOB_STAGES) -> error code.
STAGE_FAILURE_CODES: dict[str, str] = {
    "extracting_frames": "frame_extraction_failed",
    "detecting_markers": "marker_detection_failed",
    "sfm": "sfm_failed",
    "meshing": "meshing_failed",
    "calibrating": "calibration_failed",
    "texturing": "texturing_failed",
    "analysing": "clinical_analysis_failed",
}


class ApiError(Exception):
    def __init__(self, status_code: int, code: str, message: str | None = None, detail: Any = None):
        super().__init__(code)
        self.status_code = status_code
        self.code = code
        self.message = message or MESSAGES.get(code, code)
        self.detail = detail


def error_body(code: str, message: str | None = None, detail: Any = None) -> dict:
    body: dict[str, Any] = {"code": code, "message": message or MESSAGES.get(code, code)}
    if detail is not None:
        body["detail"] = detail
    return {"error": body}


def install_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(ApiError)
    async def _api_error(_: Request, exc: ApiError):
        headers = {"WWW-Authenticate": "Bearer"} if exc.status_code == 401 else None
        return JSONResponse(error_body(exc.code, exc.message, exc.detail), exc.status_code, headers=headers)

    @app.exception_handler(RequestValidationError)
    async def _validation(_: Request, exc: RequestValidationError):
        detail = [{"loc": list(e.get("loc", [])), "msg": e.get("msg"), "type": e.get("type")} for e in exc.errors()]
        return JSONResponse(error_body("validation_error", detail=detail), 422)

    @app.exception_handler(StarletteHTTPException)
    async def _http(_: Request, exc: StarletteHTTPException):
        code = {404: "not_found", 405: "method_not_allowed", 401: "unauthorized"}.get(exc.status_code, "http_error")
        return JSONResponse(error_body(code), exc.status_code)

    @app.exception_handler(StorageError)
    async def _storage(_: Request, exc: StorageError):
        # Deliberately generic: never forward endpoints, bucket names or SDK text.
        status = 404 if isinstance(exc, StorageObjectMissing) else 503
        return JSONResponse(error_body(exc.code), status)
