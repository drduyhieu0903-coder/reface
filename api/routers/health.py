from pathlib import Path
import re

from fastapi import APIRouter
from fastapi.responses import JSONResponse

from .. import __version__
from ..edition import edition_dir

router = APIRouter(tags=["health"])
_REPO_ROOT = Path(__file__).resolve().parents[2]
_TUNNEL_FILE = _REPO_ROOT / ".tunnel_url"
_HTTPS_TUNNEL_RE = re.compile(r"^https://[a-z0-9-]+(?:\.[a-z0-9-]+)+$", re.IGNORECASE)


def read_live_tunnel() -> tuple[str | None, str | None]:
    try:
        if not _TUNNEL_FILE.is_file():
            return None, None
        raw = _TUNNEL_FILE.read_text(encoding="utf-8").strip().rstrip("/")
        if not _HTTPS_TUNNEL_RE.match(raw):
            return None, None
        ws = "wss://" + raw[len("https://"):]
        return raw, ws
    except OSError:
        return None, None


@router.get("/health", summary="Healthcheck (no auth)")
def health() -> JSONResponse:
    tunnel_url, ws_origin = read_live_tunnel()
    payload: dict = {"status": "ok", "version": __version__, "edition": edition_dir().name}
    if tunnel_url and ws_origin:
        payload["tunnel_url"] = tunnel_url
        payload["ws_origin"] = ws_origin
    return JSONResponse(payload, headers={"Cache-Control": "no-store"})


@router.get("/api/v1/tunnel", summary="Current live WebSocket & HTTP tunnel origin (no auth)")
def tunnel_info() -> JSONResponse:
    tunnel_url, ws_origin = read_live_tunnel()
    return JSONResponse(
        {"http_origin": tunnel_url, "ws_origin": ws_origin},
        headers={"Cache-Control": "no-store"},
    )
