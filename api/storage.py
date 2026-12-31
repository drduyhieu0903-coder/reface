"""Private S3-compatible (Cloudflare R2) object storage for job artifacts.

Only file bytes live here; PostgreSQL keeps ownership, status and object keys.
Credentials are explicit settings values, never ambient AWS profiles. Database
metadata is authoritative: a missing object is reported, never fabricated.
"""
from __future__ import annotations

import hashlib
import mimetypes
import os
import re
import uuid
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

JOB_ID_RE = re.compile(r"^[0-9a-f]{32}$")
MODEL_SUFFIXES = {
    ".obj", ".stl", ".ply", ".glb", ".gltf", ".fbx", ".mtl",
    ".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp", ".exr",
}
CHUNK = 1024 * 1024

try:  # Imported only when storage is in use; keeps local mode dependency-light.
    from botocore.exceptions import ClientError
except Exception:  # pragma: no cover - boto3 is declared for R2 deployments
    ClientError = ()  # type: ignore[assignment]


class StorageError(Exception):
    """Storage failure with a stable, non-secret code for the HTTP layer."""

    code = "storage_unavailable"

    def __init__(self, message: str = "Không truy cập được kho lưu trữ đối tượng."):
        super().__init__(message)
        self.message = message


class StorageObjectMissing(StorageError):
    code = "storage_object_missing"

    def __init__(self, message: str = "Không tìm thấy tệp trong kho lưu trữ."):
        super().__init__(message)


@dataclass(frozen=True)
class StoredObject:
    bucket: str
    key: str
    sha256: str
    size_bytes: int
    content_type: str


@dataclass(frozen=True)
class StorageConfig:
    bucket: str = ""
    endpoint: str = ""
    access_key_id: str = field(default="", repr=False)
    secret_access_key: str = field(default="", repr=False)
    retain_input_video: bool = False

    def __post_init__(self) -> None:
        values = [self.bucket, self.endpoint, self.access_key_id, self.secret_access_key]
        if not any(values):
            return  # local filesystem mode
        if not all(values):
            raise ValueError("R2 storage configuration is incomplete: bucket, endpoint, access key and secret are all required")
        parsed = urlsplit(self.endpoint)
        if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.query or parsed.fragment:
            raise ValueError("R2_ENDPOINT must be an https URL without credentials, query or fragment")
        if parsed.path not in {"", "/"}:
            raise ValueError("R2_ENDPOINT must not contain a path; use R2_BUCKET for the bucket")
        if "/" in self.bucket or "\\" in self.bucket or self.bucket.strip() != self.bucket or not self.bucket:
            raise ValueError("R2_BUCKET must be a bucket name, not a URL or path")

    @property
    def enabled(self) -> bool:
        return bool(self.bucket and self.endpoint and self.access_key_id and self.secret_access_key)

    @classmethod
    def from_settings(cls, settings: Any) -> StorageConfig:
        return cls(
            bucket=getattr(settings, "r2_bucket", "") or "",
            endpoint=getattr(settings, "r2_endpoint", "") or "",
            access_key_id=getattr(settings, "r2_access_key_id", "") or "",
            secret_access_key=getattr(settings, "r2_secret_access_key", "") or "",
            retain_input_video=bool(getattr(settings, "r2_retain_input_video", False)),
        )

    def to_worker_dict(self) -> dict[str, Any] | None:
        if not self.enabled:
            return None
        return {
            "bucket": self.bucket, "endpoint": self.endpoint,
            "access_key_id": self.access_key_id, "secret_access_key": self.secret_access_key,
            "retain_input_video": self.retain_input_video,
        }

    @classmethod
    def from_worker_dict(cls, value: dict[str, Any] | None) -> StorageConfig | None:
        if not value:
            return None
        return cls(
            bucket=str(value.get("bucket", "")), endpoint=str(value.get("endpoint", "")),
            access_key_id=str(value.get("access_key_id", "")),
            secret_access_key=str(value.get("secret_access_key", "")),
            retain_input_video=bool(value.get("retain_input_video", False)),
        )


def safe_name(name: str) -> str:
    """A single basename: no directories, traversal, control characters or drive letters."""
    if not name or name in {".", ".."} or "/" in name or "\\" in name or "\x00" in name:
        raise ValueError("Invalid artifact name")
    if any(ord(ch) < 32 for ch in name):
        raise ValueError("Invalid artifact name")
    if Path(name).name != name:
        raise ValueError("Invalid artifact name")
    return name


def classify_artifact(name: str, kind: str = "output") -> str:
    """Prefix for the single private bucket: inputs / models / reports."""
    safe_name(name)
    if kind == "input":
        return "inputs"
    return "models" if Path(name).suffix.lower() in MODEL_SUFFIXES else "reports"


def object_key(job_id: str, name: str, kind: str = "output") -> str:
    if not JOB_ID_RE.fullmatch(job_id or ""):
        raise ValueError("Invalid job id")
    if kind == "version":
        match = re.fullmatch(r"versions/([0-9]{4,})/([^/]+)", name)
        if match is None:
            raise ValueError("Invalid version artifact name")
        version, basename = match.groups()
        return f"versions/{job_id}/{version}/{safe_name(basename)}"
    return f"{classify_artifact(name, kind)}/{job_id}/{safe_name(name)}"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


EXPLICIT_CONTENT_TYPES = {
    ".obj": "text/plain; charset=utf-8",
    ".mtl": "text/plain; charset=utf-8",
    ".stl": "model/stl",
    ".ply": "application/ply",
    ".glb": "model/gltf-binary",
    ".gltf": "model/gltf+json",
    ".fbx": "application/octet-stream",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".tif": "image/tiff",
    ".tiff": "image/tiff",
    ".bmp": "image/bmp",
    ".exr": "image/x-exr",
    ".pdf": "application/pdf",
    ".json": "application/json",
    ".csv": "text/csv; charset=utf-8",
    ".zip": "application/zip",
    ".gz": "application/gzip",
    ".bin": "application/octet-stream",
    ".mp4": "video/mp4",
    ".mov": "video/quicktime",
    ".avi": "video/x-msvideo",
    ".txt": "text/plain; charset=utf-8",
}


def _content_type(name: str) -> str:
    # mimetypes maps .obj to the unrelated x-tgif type, so 3D/clinical types are explicit.
    explicit = EXPLICIT_CONTENT_TYPES.get(Path(name).suffix.lower())
    return explicit or mimetypes.guess_type(name)[0] or "application/octet-stream"


class R2Storage:
    """Thin, testable seam over boto3: upload, download (verified), delete."""

    def __init__(self, config: StorageConfig, client: Any | None = None):
        if not config.enabled:
            raise ValueError("R2Storage requires a complete R2 configuration")
        self.config = config
        self._client = client
        self._transfer = None

    # ---- SDK construction -----------------------------------------------------
    def _build_client(self) -> Any:
        import boto3
        from botocore.config import Config

        return boto3.client(
            "s3",
            endpoint_url=self.config.endpoint,
            aws_access_key_id=self.config.access_key_id,
            aws_secret_access_key=self.config.secret_access_key,
            region_name="auto",
            config=Config(
                signature_version="s3v4",
                s3={"addressing_style": "path"},
                retries={"max_attempts": 3, "mode": "standard"},
                connect_timeout=10,
                read_timeout=60,
                # R2 rejects the newer default checksum trailers unless required.
                request_checksum_calculation="when_required",
                response_checksum_validation="when_required",
            ),
        )

    @property
    def client(self) -> Any:
        if self._client is None:
            self._client = self._build_client()
        return self._client

    def _transfer_config(self) -> Any:
        if self._transfer is None:
            from boto3.s3.transfer import TransferConfig

            self._transfer = TransferConfig(
                multipart_threshold=8 * CHUNK, multipart_chunksize=8 * CHUNK,
                max_concurrency=4, use_threads=True,
            )
        return self._transfer

    # ---- operations -----------------------------------------------------------
    def upload_file(self, path: Path, key: str) -> StoredObject:
        path = Path(path)
        if path.is_symlink() or not path.is_file():
            raise StorageError("Tệp nguồn không hợp lệ để tải lên kho lưu trữ.")
        content_type = _content_type(path.name)
        try:
            sha256 = _sha256(path)
            size = path.stat().st_size
            self.client.upload_file(
                str(path), self.config.bucket, key,
                ExtraArgs={"ContentType": content_type},
                Config=self._transfer_config(),
            )
        except StorageError:
            raise
        except Exception as exc:  # noqa: BLE001 - translate without leaking details
            raise StorageError() from exc
        return StoredObject(self.config.bucket, key, sha256, size, content_type)

    def download_file(self, key: str, destination: Path, expected_sha256: str | None = None,
                      expected_size: int | None = None) -> Path:
        destination = Path(destination)
        if destination.is_symlink():
            raise StorageError("Đích tải xuống không hợp lệ.")
        parent = destination.parent
        if parent.is_symlink():
            raise StorageError("Thư mục đích không hợp lệ.")
        parent.mkdir(parents=True, exist_ok=True)
        temporary = parent / f".{destination.name}.{uuid.uuid4().hex}.part"
        try:
            self.client.download_file(self.config.bucket, key, str(temporary))
            size = temporary.stat().st_size
            if expected_size is not None and size != expected_size:
                raise StorageError("Tệp tải về không khớp kích thước đã ghi nhận.")
            if expected_sha256:
                if _sha256(temporary) != expected_sha256:
                    raise StorageError("Tệp tải về không khớp mã kiểm tra toàn vẹn.")
            if destination.exists() and destination.is_dir():
                raise StorageError("Đích tải xuống không hợp lệ.")
            os.replace(temporary, destination)
            return destination
        except StorageError:
            raise
        except Exception as exc:  # noqa: BLE001
            if self._is_missing(exc):
                raise StorageObjectMissing() from exc
            raise StorageError() from exc
        finally:
            temporary.unlink(missing_ok=True)

    def delete_object(self, key: str) -> None:
        try:
            self.client.delete_object(Bucket=self.config.bucket, Key=key)
        except Exception as exc:  # noqa: BLE001 - absence is idempotent
            if self._is_missing(exc):
                return
            raise StorageError() from exc

    @staticmethod
    def _is_missing(exc: Exception) -> bool:
        if ClientError and isinstance(exc, ClientError):
            code = str(exc.response.get("Error", {}).get("Code", ""))
            status = exc.response.get("ResponseMetadata", {}).get("HTTPStatusCode")
            return code in {"404", "NoSuchKey", "NotFound"} or status == 404
        return False


def build_storage(config: StorageConfig | None) -> R2Storage | None:
    """None keeps the existing filesystem behaviour; incomplete config already failed."""
    if config is None or not config.enabled:
        return None
    return R2Storage(config)


def config_for_worker(config: StorageConfig | None) -> dict[str, Any] | None:
    return config.to_worker_dict() if config else None


def with_retention(config: StorageConfig, retain_input_video: bool) -> StorageConfig:
    return replace(config, retain_input_video=retain_input_video)
