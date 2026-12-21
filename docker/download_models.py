"""Download the model weights the app needs (they are git-ignored).

Usage: python download_models.py <dest_dir>
Exits non-zero if any download fails or is smaller than expected.
"""
import hashlib
import sys
import urllib.request
from pathlib import Path

MODELS = [
    # (filename, url, minimum size in bytes)
    (
        "bisenet_face_parsing.onnx",
        "https://huggingface.co/PayamFard123/dermaintel-face-parsing/resolve/main/resnet18.onnx",
        50_000_000,
    ),
    (
        "depth_anything_v2_vits_int8.onnx",
        "https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/onnx/model_quantized.onnx",
        25_000_000,
    ),
    (
        "face_landmarker.task",
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task",
        3_000_000,
    ),
    # COLMAP vocabulary tree used by pycolmap sequential matching with loop_detection
    # (pipeline/module4_sfm.py). pycolmap would otherwise download it at runtime and
    # abort the whole process if that download fails. Filename = pycolmap cache name
    # "<sha256>-<name>" so it can be linked straight into ~/.cache/colmap/.
    (
        "96ca8ec8ea60b1f73465aaf2c401fd3b3ca75cdba2d3c50d6a2f6f760f275ddc-vocab_tree_faiss_flickr100K_words256K.bin",
        "https://github.com/colmap/colmap/releases/download/3.11.1/vocab_tree_faiss_flickr100K_words256K.bin",
        70_000_000,
    ),
]


def main() -> int:
    dest = Path(sys.argv[1] if len(sys.argv) > 1 else "models")
    dest.mkdir(parents=True, exist_ok=True)
    for name, url, min_size in MODELS:
        target = dest / name
        print(f"Downloading {name} ...", flush=True)
        urllib.request.urlretrieve(url, target)
        size = target.stat().st_size
        if size < min_size:
            print(f"ERROR: {name} is {size} bytes, expected >= {min_size}", file=sys.stderr)
            return 1
        expected_sha = name.split("-", 1)[0] if len(name.split("-", 1)[0]) == 64 else None
        if expected_sha:
            digest = hashlib.sha256(target.read_bytes()).hexdigest()
            if digest != expected_sha:
                print(f"ERROR: {name} sha256 {digest} != {expected_sha}", file=sys.stderr)
                return 1
        print(f"  ok ({size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
