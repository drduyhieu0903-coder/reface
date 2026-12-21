"""Discover runtime engine availability before uploading a reconstruction."""
from fastapi import APIRouter
from ..engines.registry import capabilities
from ..schemas import Capabilities

router = APIRouter(tags=["capabilities"])


@router.get("/capabilities", response_model=Capabilities)
def get_capabilities():
    return capabilities()
