"""Package the supported API + React source tree, never deleted language editions.

Run: python tools/build_dist_releases.py [destination.zip]
Model weights, local data, credentials, node_modules and historical UI are excluded.
"""
from pathlib import Path
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
EXCLUDE_PARTS = {".git", ".venv", "node_modules", "__pycache__", ".pytest_cache", ".npm-cache", ".cache", ".taste-skill", "dist", "coverage", "data", "output", "models", "legacy", "playwright-report", "test-results"}
EXCLUDE_SUFFIXES = {".pyc", ".onnx", ".task", ".bin", ".mp4", ".mov", ".avi", ".log", ".tsbuildinfo"}
EXCLUDE_NAMES = {"user_settings.json", "camera_calibration.json", ".coverage", "credentials.json", "secrets.toml"}
ROOT_FILES = ("Dockerfile", "compose.yml", "compose.override.yml", ".dockerignore", ".env.example", "requirements.txt", "README.md", "deployment-docker.md", "USER_GUIDE_VI.md", "LICENSE")


def build_release(destination: Path) -> int:
    destination = destination.resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    files = [ROOT / name for name in ROOT_FILES]
    for directory in ("api", "apps", "docker"):
        files.extend((ROOT / directory).rglob("*"))
    count = 0
    with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(set(files)):
            relative = path.relative_to(ROOT)
            if not path.is_file() or path.is_symlink() or any(part in EXCLUDE_PARTS for part in relative.parts):
                continue
            if path.name.startswith(".env") and path.name != ".env.example":
                continue
            if path.suffix.lower() in EXCLUDE_SUFFIXES or path.name in EXCLUDE_NAMES:
                continue
            archive.write(path, relative.as_posix())
            count += 1
    print(f"Packaged {count} files: {destination}")
    return count


if __name__ == "__main__":
    destination = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "dist_releases" / "aruco-workbench.zip"
    build_release(destination)
