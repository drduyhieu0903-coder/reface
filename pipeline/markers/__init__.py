"""
ArUco 3D V3 - Markers Subsystem
"""

from .registry import (
    DEFAULT_MARKER_REGISTRY,
    make_marker_key,
    register_marker_spec,
    get_marker_spec,
    resolve_marker_size_mm,
    is_registered_marker,
    reset_registry_to_default,
)

__all__ = [
    "DEFAULT_MARKER_REGISTRY",
    "make_marker_key",
    "register_marker_spec",
    "get_marker_spec",
    "resolve_marker_size_mm",
    "is_registered_marker",
    "reset_registry_to_default",
]
