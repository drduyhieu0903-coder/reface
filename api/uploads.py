"""Streaming multipart upload: the file part is written straight to its final path, chunk by chunk.

FastAPI's UploadFile makes Starlette spool the whole body to a temporary file before the handler
runs, so a 1 GB video was written twice and the size limit was only checked after receiving it all.
Here the body is parsed as it arrives: the extension is checked from the part headers and the size
limit is enforced on every chunk, so an oversized or wrong upload is rejected without storing it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from python_multipart.multipart import MultipartParser, parse_options_header
from starlette.requests import ClientDisconnect, Request

from .errors import ApiError

MAX_FIELD_BYTES = 64 * 1024  # non-file form fields (e.g. the options JSON)
ENVELOPE_SLACK = 1024 * 1024  # multipart headers/boundaries + fields, on top of the file limit


@dataclass
class FileUpload:
    filename: str
    path: Path
    size: int
    fields: dict[str, str] = field(default_factory=dict)


async def receive_file_upload(
    request: Request,
    *,
    file_field: str,
    dest_dir: Path,
    dest_stem: str,
    allowed_extensions: set[str],
    max_bytes: int,
    max_mb: int,
) -> FileUpload:
    """Parse a multipart/form-data body, writing `file_field` to dest_dir/<dest_stem><ext>.

    Raises ApiError 415 (extension), 413 (size), 422 (missing/empty file, malformed body).
    The caller removes dest_dir on error.
    """
    ctype, params = parse_options_header(request.headers.get("content-type"))
    boundary = params.get(b"boundary")
    if ctype != b"multipart/form-data" or not boundary:
        raise ApiError(422, "validation_error", "Yêu cầu phải ở dạng multipart/form-data.")

    too_large = ApiError(413, "file_too_large", detail={"max_mb": max_mb})
    declared = request.headers.get("content-length")
    if declared and declared.isdigit() and int(declared) > max_bytes + ENVELOPE_SLACK:
        raise too_large  # reject before reading anything

    state: dict = {"headers": {}, "hname": b"", "hvalue": b"", "kind": None, "name": None, "buf": bytearray()}
    result = FileUpload(filename="", path=dest_dir, size=0)
    out = {"fh": None}

    def on_part_begin() -> None:
        state.update(headers={}, hname=b"", hvalue=b"", kind=None, name=None, buf=bytearray())

    def on_header_field(data: bytes, start: int, end: int) -> None:
        state["hname"] += data[start:end]

    def on_header_value(data: bytes, start: int, end: int) -> None:
        state["hvalue"] += data[start:end]

    def on_header_end() -> None:
        state["headers"][state["hname"].lower()] = state["hvalue"]
        state["hname"], state["hvalue"] = b"", b""

    def on_headers_finished() -> None:
        _, disp = parse_options_header(state["headers"].get(b"content-disposition"))
        name = disp.get(b"name", b"").decode("utf-8", "replace")
        filename = disp.get(b"filename")
        state["name"] = name
        if filename is None:
            state["kind"] = "field"
        elif name == file_field and out["fh"] is None and not result.filename:
            clean = Path(filename.decode("utf-8", "replace").replace("\\", "/")).name or "upload"
            extension = Path(clean).suffix.lower()
            if extension not in allowed_extensions:
                raise ApiError(415, "unsupported_file_type", detail={"allowed": sorted(allowed_extensions)})
            dest_dir.mkdir(parents=True, exist_ok=True)
            result.filename = clean
            result.path = dest_dir / f"{dest_stem}{extension}"
            out["fh"] = open(result.path, "wb")
            state["kind"] = "file"
        else:
            state["kind"] = "ignore"  # unexpected extra files are dropped

    def on_part_data(data: bytes, start: int, end: int) -> None:
        kind = state["kind"]
        if kind == "file":
            result.size += end - start
            if result.size > max_bytes:
                raise too_large
            out["fh"].write(data[start:end])
        elif kind == "field":
            state["buf"] += data[start:end]
            if len(state["buf"]) > MAX_FIELD_BYTES:
                raise ApiError(413, "validation_error", "Trường dữ liệu form quá lớn.")

    def on_part_end() -> None:
        if state["kind"] == "file":
            out["fh"].close()
            out["fh"] = None
        elif state["kind"] == "field" and state["name"]:
            result.fields[state["name"]] = state["buf"].decode("utf-8", "replace")

    parser = MultipartParser(
        boundary,
        {
            "on_part_begin": on_part_begin,
            "on_header_field": on_header_field,
            "on_header_value": on_header_value,
            "on_header_end": on_header_end,
            "on_headers_finished": on_headers_finished,
            "on_part_data": on_part_data,
            "on_part_end": on_part_end,
        },
    )
    try:
        async for chunk in request.stream():
            if chunk:
                parser.write(chunk)
        parser.finalize()
    except ApiError:
        raise
    except ClientDisconnect:
        raise ApiError(422, "validation_error", "Kết nối bị ngắt trước khi tải lên xong.")
    except Exception as exc:  # malformed multipart body
        raise ApiError(422, "validation_error", "Dữ liệu multipart không hợp lệ.", detail=str(exc)[:200])
    finally:
        if out["fh"] is not None:
            out["fh"].close()

    if not result.filename:
        raise ApiError(
            422,
            "validation_error",
            detail=[{"loc": ["body", file_field], "msg": "Field required", "type": "missing"}],
        )
    if result.size == 0:
        raise ApiError(422, "invalid_input", "Video tải lên rỗng.")
    return result
