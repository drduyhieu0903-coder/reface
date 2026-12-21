"""Printable ArUco markers: ready-made A4 sheets and single generated markers."""

from __future__ import annotations

import tempfile
from pathlib import Path

from fastapi import APIRouter, Request
from fastapi.responses import FileResponse, Response

from ..edition import edition_dir
from ..errors import ApiError
from ..schemas import MarkerRequest, MarkerSheetList

router = APIRouter(prefix="/markers", tags=["markers"])

SHEET_GLOB = "ARUCO_A4_*.pdf"


def _sheets() -> list[Path]:
    return sorted(edition_dir().glob(SHEET_GLOB))


@router.get("/sheets", response_model=MarkerSheetList, summary="Các tờ marker A4 in sẵn (PDF)")
def list_sheets(request: Request):
    return {
        "items": [
            {"name": p.name, "size_bytes": p.stat().st_size, "url": str(request.url_for("download_sheet", name=p.name))}
            for p in _sheets()
        ]
    }


@router.get("/sheets/{name}", name="download_sheet", summary="Tải một tờ marker PDF", response_class=FileResponse)
def download_sheet(name: str):
    for path in _sheets():
        if path.name == name:
            return FileResponse(path, filename=path.name, media_type="application/pdf")
    raise ApiError(404, "file_not_found")


@router.post(
    "",
    summary="Sinh một marker ArUco PNG đúng kích thước in",
    response_class=Response,
    responses={200: {"content": {"image/png": {}}}},
)
def generate_marker(body: MarkerRequest):
    import cv2
    from ..engines.cpu.generate_markers import generate_printable_marker

    dict_type = getattr(cv2.aruco, body.dictionary, None)
    if not isinstance(dict_type, int):
        raise ApiError(422, "invalid_marker", f"Không có từ điển ArUco '{body.dictionary}'.")
    dict_size = cv2.aruco.getPredefinedDictionary(dict_type).bytesList.shape[0]
    if body.marker_id >= dict_size:
        raise ApiError(422, "invalid_marker", f"marker_id phải nhỏ hơn {dict_size} với từ điển {body.dictionary}.")

    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "marker.png"
        generate_printable_marker(
            marker_id=body.marker_id, dict_type=dict_type, size_mm=body.size_mm, dpi=body.dpi, output_path=str(out)
        )
        png = out.read_bytes()
    filename = f"aruco_{body.dictionary.lower()}_id{body.marker_id}_{body.size_mm:g}mm.png"
    return Response(png, media_type="image/png", headers={"Content-Disposition": f'attachment; filename="{filename}"'})
