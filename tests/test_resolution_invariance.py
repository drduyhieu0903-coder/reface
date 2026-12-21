import sys
from pathlib import Path
_parent_dir = str(Path(__file__).resolve().parent.parent)
if _parent_dir not in sys.path:
    sys.path.insert(0, _parent_dir)

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

import cv2
import numpy as np

from pipeline.module3_aruco import (
    MultiMarkerHeadRig,
    detect_and_validate_markers,
    estimate_multimarker_metric_pose,
)
from pipeline.module3b_camera_calibration import (
    build_default_camera_matrix,
    scale_camera_matrix_to_resolution,
)


def create_synthetic_multimarker_frame(width: int, height: int, scale: float = 1.0) -> np.ndarray:
    """Tạo khung hình nhân tạo với tem trán 30mm và 2 tem má 15mm ở độ phân giải chỉ định."""
    img = np.ones((height, width), dtype=np.uint8) * 240
    dict_6x6 = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_250)

    # Marker 3: Tem trán 30mm (kích thước pixel gấp đôi tem 15mm)
    s_forehead_px = int(round(70 * scale))
    m3_img = cv2.aruco.generateImageMarker(dict_6x6, 3, s_forehead_px)
    # Đặt ở đỉnh trán: y < 350 * scale
    y3 = int(round(120 * scale))
    x3 = int(round(width / 2.0 - s_forehead_px / 2.0))
    img[y3:y3 + s_forehead_px, x3:x3 + s_forehead_px] = m3_img

    # Marker 1: Tem má trái 15mm
    s_cheek_px = int(round(35 * scale))
    m1_img = cv2.aruco.generateImageMarker(dict_6x6, 1, s_cheek_px)
    y1 = int(round(350 * scale))
    x1 = int(round(width * 0.25 - s_cheek_px / 2.0))
    img[y1:y1 + s_cheek_px, x1:x1 + s_cheek_px] = m1_img

    # Marker 4: Tem má phải 15mm
    m4_img = cv2.aruco.generateImageMarker(dict_6x6, 4, s_cheek_px)
    y4 = int(round(350 * scale))
    x4 = int(round(width * 0.75 - s_cheek_px / 2.0))
    img[y4:y4 + s_cheek_px, x4:x4 + s_cheek_px] = m4_img

    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


def test_resolution_invariance():
    print("=" * 70)
    print("🧪 Testing ArUco Head Rig Resolution Invariance across 1x, 1.5x (1080p), 2x (4K)")
    print("=" * 70)

    base_w, base_h = 720, 1280
    scales = [1.0, 1.5, 2.0]
    z_distances = []

    for s in scales:
        cur_w = int(round(base_w * s))
        cur_h = int(round(base_h * s))
        print(f"\n--- Testing scale {s}x ({cur_w}x{cur_h}) ---")

        frame = create_synthetic_multimarker_frame(cur_w, cur_h, scale=s)
        det = detect_and_validate_markers(frame, marker_dict_type=cv2.aruco.DICT_6X6_250)

        assert det["valid"], f"Detection failed at scale {s}x"
        detected_ids = sorted(list(det["detected_ids"]))
        print(f"Detected marker IDs: {detected_ids}")
        assert set(detected_ids) == {1, 3, 4}, f"Expected IDs {{1, 3, 4}}, got {detected_ids}"

        # Test HeadRig auto-calibration
        K, D = build_default_camera_matrix(cur_w, cur_h)
        rig = MultiMarkerHeadRig(forehead_size_mm=30.0, cheek_size_mm=15.0)
        calib_ok = rig.calibrate_from_multiview_observations([det], K, D)
        assert calib_ok, f"HeadRig calibration failed at scale {s}x"

        print(f"Rig Forehead ID detected: {rig.forehead_id}")
        assert rig.forehead_id == 3, f"Expected forehead_id == 3, got {rig.forehead_id} at scale {s}x"
        assert abs(rig.marker_sizes[3] - 30.0) < 1e-4, f"Forehead size should be 30mm, got {rig.marker_sizes[3]}"
        assert abs(rig.marker_sizes[1] - 15.0) < 1e-4, f"Cheek size should be 15mm, got {rig.marker_sizes[1]}"
        assert abs(rig.marker_sizes[4] - 15.0) < 1e-4, f"Cheek size should be 15mm, got {rig.marker_sizes[4]}"

        # Test Pose estimation consistency
        pose = estimate_multimarker_metric_pose(det["corners"], det["ids"], K, D, rig)
        assert pose["success"], f"Pose estimation failed at scale {s}x"
        z_dist = float(pose["t_mm"][2])
        print(f"Estimated Z distance: {z_dist:.2f} mm (Reprojection RMS: {pose['reprojection_error_px']:.3f} px)")
        z_distances.append(z_dist)

    # Check invariance: Z distance across 1x, 1.5x, 2x must agree within < 2%
    z_ref = z_distances[0]
    for s_idx, z_val in enumerate(z_distances[1:], 1):
        diff_pct = abs(z_val - z_ref) / z_ref * 100.0
        print(f"Scale {scales[s_idx]}x vs 1.0x distance discrepancy: {diff_pct:.2f}%")
        assert diff_pct < 2.0, f"Distance discrepancy {diff_pct:.2f}% exceeds 2% tolerance!"

    print("\n" + "=" * 70)
    print("✅ Resolution invariance verified: PASS")
    print("=" * 70)


if __name__ == "__main__":
    test_resolution_invariance()
