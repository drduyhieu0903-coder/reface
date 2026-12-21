import sys
from pathlib import Path
_parent_dir = str(Path(__file__).resolve().parent.parent)
if _parent_dir not in sys.path:
    sys.path.insert(0, _parent_dir)

"""
import sys
from pathlib import Path
Inspect marker detections across frames in ar uco.mp4
"""
from pathlib import Path
import cv2
from pipeline.module3_aruco import detect_and_validate_markers, compute_marker_metrics

frames_dir = Path("data/test_full_sweep_metric/frames")
frames = sorted(list(frames_dir.glob("*.jpg")))
print(f"Checking {len(frames)} frames...")

for f in frames[:6]:
    img = cv2.imread(str(f))
    det = detect_and_validate_markers(img)
    ids = det.get("ids")
    corners = det.get("corners", [])
    print(f"Frame {f.name}: ids={ids.flatten().tolist() if ids is not None else None}, corners_count={len(corners)}")
    if ids is not None:
        metrics = compute_marker_metrics(corners, ids, image_shape=img.shape[:2])
        print(f"  metrics: {metrics.get('markers')}")
