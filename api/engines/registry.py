"""Small engine interface shared by HTTP admission and isolated job children.

Hardware probing is confined to a disposable subprocess: importing CUDA/Open3D
inside the HTTP process can initialize native state or crash the server. Runners
are imported by fully-qualified name only; no global `pipeline` aliases exist.
"""
from __future__ import annotations

import importlib
import importlib.util
import json
import platform
import shutil
import subprocess
import sys
import time
from functools import lru_cache
from pathlib import Path
from typing import Literal

EngineId = Literal["cpu", "gpu"]
ENGINE_IDS = ("cpu", "gpu")
ENGINES_DIR = Path(__file__).resolve().parent


class EngineUnavailableError(RuntimeError):
    code = "engine_unavailable"


def engine_dir(engine: str = "cpu") -> Path:
    if engine not in ENGINE_IDS:
        raise ValueError(f"Unknown reconstruction engine: {engine}")
    return ENGINES_DIR / engine


def load_runner(engine: str):
    """Call only within a spawned job child (or an explicitly isolated test)."""
    engine_dir(engine)  # validate before constructing an import name
    module = "run_cpu_pipeline" if engine == "cpu" else "run_gpu_pipeline"
    return importlib.import_module(f"api.engines.{engine}.{module}")


@lru_cache(maxsize=2)
def _probe_gpu(_time_bucket: int) -> dict:
    # Modern NVIDIA CUDA is unsupported on macOS (including Apple Silicon).
    # Do not import a large native scientific stack to rediscover that fact.
    if platform.system() == "Darwin":
        return {"has_cuda": False, "reason": "NVIDIA CUDA reconstruction is not supported on macOS; use CPU or an NVIDIA Linux/Windows server."}
    if shutil.which("nvidia-smi") is None:
        return {
            "has_cuda": False,
            "reason": "Requires an NVIDIA CUDA device and CUDA-enabled COLMAP PatchMatch (Python or CLI).",
        }
    script = (
        "import json; from api.engines.gpu.pipeline.module4b_dense_gpu "
        "import check_gpu_environment; "
        "print('ARUCO_GPU_PROBE=' + json.dumps(check_gpu_environment(force_recheck=True)))"
    )
    try:
        result = subprocess.run(
            [sys.executable, "-c", script], capture_output=True, text=True,
            timeout=30, cwd=str(ENGINES_DIR.parents[1]), check=False,
        )
        if result.returncode == 0:
            for line in reversed(result.stdout.splitlines()):
                if line.startswith("ARUCO_GPU_PROBE="):
                    return json.loads(line.removeprefix("ARUCO_GPU_PROBE="))
        return {"has_cuda": False, "reason": "GPU runtime probe failed; check NVIDIA drivers and CUDA-enabled COLMAP."}
    except (OSError, subprocess.TimeoutExpired, ValueError):
        return {"has_cuda": False, "reason": "GPU runtime probe unavailable or timed out."}


def missing_dependencies() -> list[str]:
    required = ("numpy", "cv2", "open3d", "mediapipe", "scipy", "trimesh")
    return [name for name in required if importlib.util.find_spec(name) is None]


def capabilities() -> dict:
    missing = missing_dependencies()
    cpu_ready = not missing
    gpu = _probe_gpu(int(time.monotonic() // 3600)) if cpu_ready else {}
    gpu_ready = bool(cpu_ready and gpu.get("has_cuda") and gpu.get("colmap_cuda_support")
                     and gpu.get("dense_mvs_backend") in ("pycolmap", "colmap_cli"))
    cpu_reason = "Missing scientific dependencies: " + ", ".join(missing) if missing else None
    gpu_reason = None if gpu_ready else (cpu_reason or gpu.get("reason") or
        "Requires an NVIDIA CUDA device and CUDA-enabled COLMAP PatchMatch (Python or CLI).")
    return {
        "default_engine": "cpu",
        "engines": [
            {"id": "cpu", "label": "CPU", "available": cpu_ready, "reason": cpu_reason,
             "hardware": "CPU", "dense_method": "geometric_interpolation"},
            {"id": "gpu", "label": "NVIDIA CUDA", "available": gpu_ready, "reason": gpu_reason,
             "hardware": gpu.get("gpu_name") or "NVIDIA CUDA",
             "dense_method": "cuda_patch_match", "backend": gpu.get("dense_mvs_backend", "none")},
        ],
        "presets": ["fast", "balanced", "deep", "max"],
    }


def require_available(engine: str) -> None:
    engine_dir(engine)
    if engine == "cpu":
        missing = missing_dependencies()
        if missing:
            raise EngineUnavailableError("Missing scientific dependencies: " + ", ".join(missing))
        return
    selected = next(item for item in capabilities()["engines"] if item["id"] == engine)
    if not selected["available"]:
        raise EngineUnavailableError(selected["reason"])
