from fastapi import APIRouter

from .. import __version__
from ..edition import edition_dir

router = APIRouter(tags=["health"])


@router.get("/health", summary="Healthcheck (no auth)")
def health() -> dict:
    return {"status": "ok", "version": __version__, "edition": edition_dir().name}
