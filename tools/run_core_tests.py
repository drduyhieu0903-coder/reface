"""Run actual pytest tests from any working directory; never silently skip missing files."""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
TESTS = (
    "tests/test_opt_ray_geometry.py",
    "tests/test_aruco_estimator_integration.py",
    "tests/test_scan_repeatability.py",
    "tests/test_halo_rig.py",
    "tests/test_extraction_memory_safety.py",
    "api/tests",
)

if __name__ == "__main__":
    raise SystemExit(subprocess.call([sys.executable, "-m", "pytest", *TESTS, "-q"], cwd=ROOT))
