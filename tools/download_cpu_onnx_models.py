#!/usr/bin/env python3
"""Download and verify shared CPU/GPU models without importing scientific libraries.

Run from the repository root: python tools/download_cpu_onnx_models.py
"""
from pathlib import Path
import importlib.util
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    specification = importlib.util.spec_from_file_location("model_download", ROOT / "docker" / "download_models.py")
    downloader = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(downloader)
    destination = ROOT / "models"
    original_argv = sys.argv
    try:
        sys.argv = [str(ROOT / "docker" / "download_models.py"), str(destination)]
        status = downloader.main()
    finally:
        sys.argv = original_argv
    if status:
        return status
    for engine in ("cpu", "gpu"):
        directory = ROOT / "api" / "engines" / engine
        (directory / "models").mkdir(parents=True, exist_ok=True)
        for name, _, _ in downloader.MODELS:
            if name.endswith(".onnx"):
                shutil.copy2(destination / name, directory / "models" / name)
            elif name.endswith(".task"):
                shutil.copy2(destination / name, directory / name)
    print("Verified models installed for both API engines.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
