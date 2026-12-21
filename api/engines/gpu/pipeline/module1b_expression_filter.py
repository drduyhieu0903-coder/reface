"""
Module 1B: Bộ Lọc Biểu Cảm & Cử Động Nhi Khoa (Pediatric Expression & Motion Gate)
Chuyên biệt hóa cho bệnh nhi sọ mặt và khe hở môi - vòm miệng:
- Sử dụng Google MediaPipe 52 Facial Blendshapes (chuẩn giải phẫu FACS).
- Đo lường Mouth Aspect Ratio (MAR) và Eye Aspect Ratio (EAR).
- Tự động phát hiện và loại trừ các khung hình trẻ khóc, há miệng lớn, chớp mắt hoặc nhăn mặt.
- Khóa tư thế cơ mặt trung tính sinh lý (Neutral Anatomical Baseline) trước khi phục dựng 3D.
"""

import os
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import cv2
import numpy as np

try:
    import mediapipe as mp
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision
    HAS_MEDIAPIPE = True
except ImportError:
    HAS_MEDIAPIPE = False

_DETECTOR_INSTANCE = None


def get_expression_detector(task_path: Optional[str] = None) -> Optional[Any]:
    """Khởi tạo hoặc tái sử dụng MediaPipe FaceLandmarker với cờ Blendshapes."""
    global _DETECTOR_INSTANCE
    if not HAS_MEDIAPIPE:
        return None

    if _DETECTOR_INSTANCE is not None:
        return _DETECTOR_INSTANCE

    if task_path is None:
        candidates = [
            Path("face_landmarker.task"),
            Path(__file__).resolve().parents[1] / "face_landmarker.task",
            Path(__file__).parent.parent / "face_landmarker.task",
            Path(__file__).parent / "face_landmarker.task",
        ]
        task_path = next((str(p) for p in candidates if p.exists()), None)

    if not task_path or not os.path.exists(task_path):
        return None

    try:
        base_options = python.BaseOptions(model_asset_path=task_path)
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            output_facial_transformation_matrixes=True,
            output_face_blendshapes=True,
            num_faces=1,
        )
        _DETECTOR_INSTANCE = vision.FaceLandmarker.create_from_options(options)
        return _DETECTOR_INSTANCE
    except Exception as e:
        print(f"[Module 1B] Không thể khởi tạo MediaPipe Blendshapes: {e}")
        return None


def calculate_mar_and_ear(landmarks_2d: np.ndarray) -> Tuple[float, float]:
    """
    Tính Mouth Aspect Ratio (MAR) và Eye Aspect Ratio (EAR) từ mốc 2D chuẩn hóa:
    - MAR = ||p13 - p14|| / ||p61 - p291|| (Độ mở miệng / Bề rộng miệng)
    - EAR = (||p159 - p145|| + ||p160 - p144||) / (2 * ||p33 - p133||) (Độ mở mắt)
    """
    if landmarks_2d is None or len(landmarks_2d) < 468:
        return 0.0, 0.3

    try:
        # Tọa độ miệng
        p13 = landmarks_2d[13][:2]   # Môi trên giữa
        p14 = landmarks_2d[14][:2]   # Môi dưới giữa
        p61 = landmarks_2d[61][:2]   # Khóe mép trái
        p291 = landmarks_2d[291][:2] # Khóe mép phải

        mouth_height = np.linalg.norm(p13 - p14)
        mouth_width = np.linalg.norm(p61 - p291)
        mar = float(mouth_height / (mouth_width + 1e-6))

        # Tọa độ mắt trái
        p33 = landmarks_2d[33][:2]
        p133 = landmarks_2d[133][:2]
        p159 = landmarks_2d[159][:2]
        p145 = landmarks_2d[145][:2]
        p160 = landmarks_2d[160][:2]
        p144 = landmarks_2d[144][:2]

        eye_h = (np.linalg.norm(p159 - p145) + np.linalg.norm(p160 - p144)) / 2.0
        eye_w = np.linalg.norm(p33 - p133)
        ear = float(eye_h / (eye_w + 1e-6))

        return mar, ear
    except Exception:
        return 0.0, 0.3


def analyze_face_expression_and_motion(
    image_bgr: np.ndarray,
    detector: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Phân tích độ trung tính biểu cảm khuôn mặt trẻ:
    Trả về chỉ số Facial Neutrality Index (FNI: 0.0 -> 1.0) và phân loại biểu cảm.
    """
    if detector is None:
        detector = get_expression_detector()

    default_result = {
        "face_detected": False,
        "fni_score": 0.5,
        "is_neutral": True,
        "jaw_open": 0.0,
        "mouth_pucker": 0.0,
        "eye_blink": 0.0,
        "mar": 0.0,
        "ear": 0.3,
        "expression_label": "Không phát hiện mặt",
        "raw_blendshapes": {},
    }

    if detector is None or image_bgr is None:
        return default_result

    try:
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        detection = detector.detect(mp_image)

        if not detection.face_landmarks:
            return default_result

        # Trích xuất tọa độ 2D
        h, w = image_bgr.shape[:2]
        lms = detection.face_landmarks[0]
        lms_2d = np.array([[lm.x * w, lm.y * h] for lm in lms], dtype=np.float32)

        mar, ear = calculate_mar_and_ear(lms_2d)

        # Trích xuất 52 Blendshapes
        bs_dict = {}
        if detection.face_blendshapes:
            for c in detection.face_blendshapes[0]:
                bs_dict[c.category_name] = float(c.score)

        jaw_open = bs_dict.get("jawOpen", 0.0)
        mouth_pucker = bs_dict.get("mouthPucker", 0.0)
        mouth_funnel = bs_dict.get("mouthFunnel", 0.0)
        mouth_smile_l = bs_dict.get("mouthSmileLeft", 0.0)
        mouth_smile_r = bs_dict.get("mouthSmileRight", 0.0)
        eye_blink_l = bs_dict.get("eyeBlinkLeft", 0.0)
        eye_blink_r = bs_dict.get("eyeBlinkRight", 0.0)
        brow_down_l = bs_dict.get("browDownLeft", 0.0)
        brow_down_r = bs_dict.get("browDownRight", 0.0)

        max_eye_blink = max(eye_blink_l, eye_blink_r)
        max_mouth_smile = max(mouth_smile_l, mouth_smile_r)
        max_brow_down = max(brow_down_l, brow_down_r)

        # Công thức tính Chỉ số Trung Tính Khuôn Mặt (Facial Neutrality Index - FNI)
        # 1.0: Cơ mặt hoàn toàn thư giãn trung tính (chuẩn phẫu thuật lâm sàng)
        # < 0.68: Bé đang khóc, há miệng, nhăn mặt hoặc nháy mắt
        penalty = (
            jaw_open * 0.40 +
            max(mouth_pucker, mouth_funnel) * 0.25 +
            max_mouth_smile * 0.15 +
            max_eye_blink * 0.15 +
            max_brow_down * 0.10 +
            (max(0.0, mar - 0.20) * 1.5)
        )
        fni_score = float(np.clip(1.0 - penalty, 0.0, 1.0))

        # Phân loại trạng thái cử động
        if jaw_open > 0.25 or mar > 0.35:
            label = "Há miệng lớn / Đang khóc (Mouth Open)"
            is_neutral = False
        elif max_eye_blink > 0.60 or ear < 0.12:
            label = "Đang chớp mắt (Blinking)"
            is_neutral = False
        elif mouth_pucker > 0.40 or mouth_funnel > 0.40:
            label = "Môi chu / Phản xạ mút (Mouth Pucker)"
            is_neutral = False
        elif max_brow_down > 0.45:
            label = "Nhăn trán / Khó chịu (Brow Frown)"
            is_neutral = False
        elif fni_score >= 0.80:
            label = "Cơ mặt thư giãn lý tưởng (Neutral Rest)"
            is_neutral = True
        elif fni_score >= 0.68:
            label = "Tương đối trung tính (Acceptable)"
            is_neutral = True
        else:
            label = "Cơ mặt biến dạng nhẹ (Mild Grimace)"
            is_neutral = False

        R_head = None
        if hasattr(detection, "facial_transformation_matrixes") and detection.facial_transformation_matrixes:
            try:
                R_head = np.array(detection.facial_transformation_matrixes[0], dtype=np.float64)[:3, :3]
            except Exception:
                pass

        return {
            "face_detected": True,
            "fni_score": fni_score,
            "is_neutral": is_neutral,
            "jaw_open": jaw_open,
            "mouth_pucker": max(mouth_pucker, mouth_funnel),
            "eye_blink": max_eye_blink,
            "mar": mar,
            "ear": ear,
            "expression_label": label,
            "raw_blendshapes": bs_dict,
            "R_head": R_head,
            "lms_2d_centroid": np.mean(lms_2d, axis=0) if len(lms_2d) > 0 else None,
        }
    except Exception as e:
        default_result["expression_label"] = f"Lỗi phân tích: {str(e)[:30]}"
        return default_result


def filter_candidate_frames_with_expression_gating(
    all_candidates: List[Dict],
    mode: str = "balanced",
    blur_threshold: float = 25.0,
    max_frames: int = 60,
    detector: Optional[Any] = None,
    allow_no_face: bool = False,
    target_fps: Optional[float] = 3.0,
    enable_parallax_gate: bool = True,
    use_pose_binning: bool = False,
) -> Tuple[List[Dict], Dict[str, Any]]:
    """
    Bộ lọc tích hợp: Kết hợp Độ Nét Laplacian + Chỉ Số Trung Tính FNI + Phân Bổ Góc Nhìn (Temporal Binning).
    - target_fps=3.0: Tần số lấy mẫu vàng theo chuẩn Legal Med (2026) tối ưu hóa độ sâu lập thể.
    - enable_parallax_gate: Bộ lọc thị sai Gauss khử triệt để hiện tượng zero-baseline drift.
    - mode="balanced": Loại bỏ các frame khóc/há miệng/chớp mắt rõ ràng (FNI >= 0.68, MAR <= 0.30).
    - mode="strict": Chỉ lấy các frame cơ mặt thư giãn hoàn toàn (FNI >= 0.80, MAR <= 0.22, ngủ/nghỉ).
    - mode="off": Giữ nguyên lọc độ nét gốc.
    - allow_no_face: Mặc định False (loại bỏ triệt để frame không nhận diện được mặt trong thu nhận metric).
    """
    if detector is None:
        detector = get_expression_detector()

    if not all_candidates:
        return [], {"scanned": 0, "accepted": 0, "discarded_expression": 0}

    # Nếu tắt bộ lọc hoặc không có detector, trả về theo logic độ nét đơn thuần
    if mode == "off" or detector is None:
        if target_fps is not None and target_fps > 0 and len(all_candidates) > 0:
            time_span = all_candidates[-1].get("timestamp_sec", 0.0) - all_candidates[0].get("timestamp_sec", 0.0)
            if time_span > 1.0:
                target_bins = int(round(time_span * float(target_fps)))
                num_bins = min(max_frames, max(10, min(target_bins, len(all_candidates))))
            else:
                num_bins = min(max_frames, len(all_candidates))
        else:
            num_bins = min(max_frames, len(all_candidates))
        bin_size = len(all_candidates) / float(num_bins) if num_bins > 0 else 1
        qualified = []
        for b in range(num_bins):
            chunk = all_candidates[int(b * bin_size):int((b + 1) * bin_size)]
            if chunk:
                above_th = [c for c in chunk if c["score"] >= blur_threshold]
                best = max(above_th, key=lambda x: x["score"]) if above_th else max(chunk, key=lambda x: x["score"])
                qualified.append(best)
        qualified.sort(key=lambda x: x["frame_idx"])
        return qualified, {
            "mode": "off",
            "scanned": len(all_candidates),
            "accepted": len(qualified),
            "discarded_expression": 0,
            "mean_fni": 1.0,
            "target_fps": target_fps,
        }

    # Đặt ngưỡng theo chế độ
    if mode == "strict":
        min_fni = 0.80
        max_mar = 0.22
        max_jaw = 0.15
        max_blink = 0.40
    else:  # balanced
        min_fni = 0.68
        max_mar = 0.30
        max_jaw = 0.25
        max_blink = 0.55

    analyzed_candidates = []
    discarded_count = 0
    discard_reasons = {"mouth_open": 0, "blinking": 0, "grimace": 0, "no_face": 0}

    for item in all_candidates:
        frame_img = item.get("frame")
        if frame_img is None and "frame_bytes" in item and item["frame_bytes"] is not None:
            frame_img = cv2.imdecode(item["frame_bytes"], cv2.IMREAD_COLOR)

        if frame_img is None:
            continue

        # MediaPipe tối ưu nhất ở độ phân giải <= 1080p (tránh sao chép mảng 4K 24MB gây tràn RAM)
        h, w = frame_img.shape[:2]
        if max(h, w) > 1080:
            scale = 1080.0 / max(h, w)
            proc_img = cv2.resize(frame_img, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        else:
            proc_img = frame_img

        expr = analyze_face_expression_and_motion(proc_img, detector=detector)
        if proc_img is not frame_img:
            del proc_img
        del frame_img

        item_copy = dict(item)
        item_copy["expr"] = expr
        item_copy["fni"] = expr["fni_score"]

        # Kiểm tra điều kiện loại trừ biểu cảm và bắt diện mạo (P0: face_not_detected gate)
        passed = True
        if not expr["face_detected"]:
            if not allow_no_face:
                passed = False
                discard_reasons["no_face"] += 1
            else:
                passed = True
        else:
            if expr["jaw_open"] > max_jaw or expr["mar"] > max_mar:
                passed = False
                discard_reasons["mouth_open"] += 1
            elif expr["eye_blink"] > max_blink:
                passed = False
                discard_reasons["blinking"] += 1
            elif expr["fni_score"] < min_fni:
                passed = False
                discard_reasons["grimace"] += 1

        if not passed:
            discarded_count += 1
            item_copy["expression_passed"] = False
        else:
            item_copy["expression_passed"] = True

        analyzed_candidates.append(item_copy)

    # Lọc lấy các ứng viên đạt chuẩn biểu cảm
    neutral_pool = [c for c in analyzed_candidates if c.get("expression_passed", True)]

    # Cơ chế phòng ngừa khẩn cấp (Emergency Fallback Guarantee):
    # Nếu bé khóc suốt cả video khiến neutral_pool còn quá ít (< 10 khung hình),
    # tự động hạ cấp tiêu chuẩn về top các frame tốt nhất có khuôn mặt để hệ thống không bao giờ bị gián đoạn
    fallback_relaxed = False
    if len(neutral_pool) < min(12, len(all_candidates)):
        fallback_relaxed = True
        faces_only = [c for c in analyzed_candidates if c.get("expr", {}).get("face_detected", False)]
        pool_source = faces_only if len(faces_only) >= 5 else analyzed_candidates
        sorted_by_fni = sorted(pool_source, key=lambda x: (x.get("fni", 0.0), x["score"]), reverse=True)
        take_n = max(min(len(pool_source), 25), int(len(pool_source) * 0.4))
        neutral_pool = sorted_by_fni[:take_n]
        neutral_pool.sort(key=lambda x: x["frame_idx"])

    # Chế độ Lọc Khung Hình Vàng theo Góc Quay Đầu (Pose-Binning Golden Keyframes):
    # Chia góc quay đầu (Yaw) từ -60° đến +60° thành các khoang (15° mỗi khoang),
    # chọn đúng 1 khung hình sắc nét nhất và cơ mặt thư giãn nhất cho mỗi góc nhìn.
    if mode == "pose_binning" or use_pose_binning:
        yaw_bins = [
            (-60.0, -45.0), (-45.0, -30.0), (-30.0, -15.0),
            (-15.0, 0.0), (0.0, 15.0), (15.0, 30.0),
            (30.0, 45.0), (45.0, 60.0)
        ]
        binned_candidates = {i: [] for i in range(len(yaw_bins))}
        for c in neutral_pool:
            R_h = c.get("expr", {}).get("R_head")
            if R_h is not None:
                yaw_deg = float(np.degrees(np.arctan2(R_h[0, 2], R_h[2, 2])))
            else:
                yaw_deg = 0.0
            c["yaw_deg"] = yaw_deg
            for b_idx, (y_min, y_max) in enumerate(yaw_bins):
                if y_min <= yaw_deg < y_max:
                    binned_candidates[b_idx].append(c)
                    break

        pose_selected = []
        for b_idx in sorted(binned_candidates.keys()):
            bin_items = binned_candidates[b_idx]
            if not bin_items:
                continue
            # Điểm xếp hạng tổng hợp (Độ Nét x FNI)
            best_in_bin = max(bin_items, key=lambda x: x["score"] * (1.0 + (x.get("fni", 0.8) - 0.7)))
            pose_selected.append(best_in_bin)

        if len(pose_selected) >= 4:
            pose_selected.sort(key=lambda x: x["frame_idx"])
            fni_scores = [c.get("fni", 0.8) for c in pose_selected]
            motion_stats = {
                "mode": "pose_binning",
                "scanned": len(all_candidates),
                "accepted": len(pose_selected),
                "discarded_expression": discarded_count,
                "discard_reasons": discard_reasons,
                "mean_fni": float(np.mean(fni_scores)) if fni_scores else 1.0,
                "fallback_relaxed": fallback_relaxed,
                "target_fps": target_fps,
                "parallax_gating_active": enable_parallax_gate,
                "pose_bins_filled": len(pose_selected),
            }
            return pose_selected, motion_stats

    # Phân bổ đều theo trục thời gian (Uniform Temporal Binning) trên tập ứng viên trung tính
    # Chuẩn hóa tần số lấy mẫu 3 fps (Legal Med 2026) tối ưu hóa độ sâu lập thể
    if target_fps is not None and target_fps > 0 and len(neutral_pool) > 0:
        time_span = neutral_pool[-1].get("timestamp_sec", 0.0) - neutral_pool[0].get("timestamp_sec", 0.0)
        if time_span > 1.0:
            target_bins = int(round(time_span * float(target_fps)))
            num_bins = min(max_frames, max(12, min(target_bins, len(neutral_pool))))
        else:
            num_bins = min(max_frames, len(neutral_pool))
    else:
        num_bins = min(max_frames, len(neutral_pool))

    if num_bins > 0:
        bin_size = len(neutral_pool) / float(num_bins)
        final_qualified = []
        last_selected_R = None
        last_selected_t = None

        for b in range(num_bins):
            start_i = int(b * bin_size)
            end_i = int((b + 1) * bin_size) if b < num_bins - 1 else len(neutral_pool)
            chunk = neutral_pool[start_i:end_i]
            if not chunk:
                continue

            # Điểm xếp hạng tổng hợp (Composite Score = Độ Nét x Trọng Số Biểu Cảm FNI x Trọng Số Thị Sai)
            def composite_rank(x):
                fni = x.get("fni", 0.8)
                sharp = x["score"]
                fni_weight = 1.0 + (fni - 0.7) * 2.0
                score_val = sharp * max(0.5, fni_weight)

                # Bộ lọc góc thị sai Gauss (Gaussian Parallax Gate): Khử zero-baseline drift
                if enable_parallax_gate and last_selected_R is not None:
                    curr_R = x.get("expr", {}).get("R_head")
                    curr_t = x.get("timestamp_sec", 0.0)
                    if curr_R is not None and curr_t is not None and last_selected_t is not None:
                        dt = abs(curr_t - last_selected_t)
                        if dt < 0.6:  # Rất gần về mặt thời gian
                            tr = float(np.trace(last_selected_R.T @ curr_R))
                            ang = float(np.degrees(np.arccos(np.clip((tr - 1.0) / 2.0, -1.0, 1.0))))
                            if ang < 1.5:  # Góc chết, zero-baseline gây thoái hóa tia SfM
                                return score_val * 0.4
                            elif 3.0 <= ang <= 22.0:  # Dải vàng góc thị sai Gauss
                                return score_val * 1.25
                return score_val

            above_thresh = [c for c in chunk if c["score"] >= blur_threshold]
            if above_thresh:
                best = max(above_thresh, key=composite_rank)
            else:
                best = max(chunk, key=composite_rank)
            final_qualified.append(best)
            if best.get("expr", {}).get("R_head") is not None:
                last_selected_R = best["expr"]["R_head"]
                last_selected_t = best.get("timestamp_sec", 0.0)
    else:
        final_qualified = []

    final_qualified.sort(key=lambda x: x["frame_idx"])
    fni_scores = [c.get("fni", 0.8) for c in final_qualified]

    motion_stats = {
        "mode": mode,
        "scanned": len(all_candidates),
        "accepted": len(final_qualified),
        "discarded_expression": discarded_count,
        "discard_reasons": discard_reasons,
        "mean_fni": float(np.mean(fni_scores)) if fni_scores else 1.0,
        "fallback_relaxed": fallback_relaxed,
        "target_fps": target_fps,
        "parallax_gating_active": enable_parallax_gate,
    }

    return final_qualified, motion_stats
