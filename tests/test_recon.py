"""Optional real reconstruction smoke test, no workstation-specific paths or import-time work."""
from pathlib import Path
import os

import pytest


@pytest.mark.slow
def test_reconstruct_real_frames(tmp_path):
    frames = os.environ.get("ARUCO_TEST_FRAMES")
    if not frames:
        pytest.skip("Set ARUCO_TEST_FRAMES to a directory of real multi-view scan frames")
    from api.engines.cpu.pipeline.module4_sfm import run_cpu_sparse_reconstruction
    directory = Path(frames).resolve()
    assert directory.is_dir(), f"Frame directory is missing: {directory}"
    result = run_cpu_sparse_reconstruction(
        image_dir=directory,
        workspace_dir=tmp_path / "sfm",
        subdivision_iterations=2,
        enable_colmap=False,
        object_type="face",
        lang="vi",
    )
    mesh = result.get("mesh")
    assert mesh is not None and len(mesh.vertices) > 0 and len(mesh.triangles) > 0
