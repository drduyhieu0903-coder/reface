"""
Module 1: Thu Nhận và Lọc Dữ Liệu Khung Hình (Frame Extraction & Blur Filtering)
Trích xuất khung hình chất lượng cao nhất, loại bỏ khung hình nhòe mờ do cử động đầu của trẻ.
"""

import os
import gc
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np


def _rotation_code_from_deg(deg: int) -> Optional[int]:
    d = int(round(float(deg))) % 360
    if d == 90:
        return cv2.ROTATE_90_CLOCKWISE
    if d == 180:
        return cv2.ROTATE_180
    if d == 270:
        return cv2.ROTATE_90_COUNTERCLOCKWISE
    return None


def _deg_from_rotation_code(rot_code: Optional[int]) -> int:
    if rot_code == cv2.ROTATE_90_CLOCKWISE:
        return 90
    if rot_code == cv2.ROTATE_180:
        return 180
    if rot_code == cv2.ROTATE_90_COUNTERCLOCKWISE:
        return 270
    return 0


def _detect_upright_rotation_code(sample_frames: List[np.ndarray]) -> Optional[int]:
    """Kiểm tra hướng mặt (trán #10 trên cằm #152) để tự xoay thẳng video 4K quay dọc thiếu metadata."""
    if not sample_frames:
        return None
    try:
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision as mp_vision
    except Exception:
        return None

    here = Path(__file__).resolve()
    cand_tasks = [
        here.parent / "face_landmarker.task",
        here.parent.parent / "face_landmarker.task",
        here.parent.parent / "models" / "face_landmarker.task",
        Path.cwd() / "face_landmarker.task",
    ]
    task_path = next((p for p in cand_tasks if p.exists()), None)
    if task_path is None:
        return None

    small_samples: List[np.ndarray] = []
    for f in sample_frames[:3]:
        if f is None or f.size == 0:
            continue
        h, w = f.shape[:2]
        m = max(h, w)
        if m > 640:
            s = 640.0 / float(m)
            f_s = cv2.resize(f, (max(2, int(round(w * s))), max(2, int(round(h * s)))), interpolation=cv2.INTER_AREA)
        else:
            f_s = f
        small_samples.append(f_s)
    if not small_samples:
        return None

    try:
        opts = mp_vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(task_path)),
            running_mode=mp_vision.RunningMode.IMAGE,
            num_faces=1,
        )
        with mp_vision.FaceLandmarker.create_from_options(opts) as detector:
            for s_bgr in small_samples:
                rgb = cv2.cvtColor(s_bgr, cv2.COLOR_BGR2RGB)
                res = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
                if res.face_landmarks and len(res.face_landmarks[0]) > 152:
                    lms = res.face_landmarks[0]
                    dy = float(lms[152].y - lms[10].y)
                    dx = float(lms[152].x - lms[10].x)
                    if dy > 0.05 and abs(dx) <= 0.85 * dy:
                        return None

            best_code = None
            best_score = 0.0
            for rot_code in (cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE, cv2.ROTATE_180):
                total_score = 0.0
                hits = 0
                for s_bgr in small_samples:
                    r_img = cv2.rotate(s_bgr, rot_code)
                    rgb = cv2.cvtColor(r_img, cv2.COLOR_BGR2RGB)
                    res = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
                    if res.face_landmarks and len(res.face_landmarks[0]) > 152:
                        lms = res.face_landmarks[0]
                        dy = float(lms[152].y - lms[10].y)
                        dx = float(lms[152].x - lms[10].x)
                        if dy > 0.05 and abs(dx) < 0.70 * dy:
                            total_score += (dy - abs(dx))
                            hits += 1
                if hits > 0 and total_score > best_score:
                    best_score = total_score
                    best_code = rot_code
            return best_code
    except Exception:
        return None


def extract_and_filter_frames(
    video_path: str,
    output_dir: str,
    step: int = 15,
    blur_threshold: float = 100.0,
    scale_factor: float = 0.75,
    max_frames: int = 80,
    start_sec: float = 0.0,
    end_sec: float = None,
    expression_mode: str = "balanced",
    target_fps: float = 3.0,
    enable_parallax_gate: bool = True,
    max_image_dimension: int | None = 1920,
) -> Tuple[List[str], Dict]:
    """
    Trích xuất và lọc các khung hình chất lượng cao từ video.
    - Chuẩn hóa tần số lấy mẫu 3 fps (Legal Med 2026: Int J Legal Med) tối ưu hóa độ sâu lập thể.
    - Bộ lọc thị sai Gauss (Gaussian Parallax Gate) khử triệt để hiện tượng zero-baseline drift.
    - Giới hạn khung hình để tối ưu hóa RAM và CPU.
    - Variance of Laplacian trên ảnh mức xám để loại bỏ ảnh mờ.
    - Chuẩn hóa tỷ lệ ảnh để chống tràn bộ nhớ.
    """
    if max_image_dimension is not None and max_image_dimension <= 0:
        raise ValueError("max_image_dimension must be positive or None for native resolution")
    os.makedirs(output_dir, exist_ok=True)
    fallback_applied = False
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Không thể mở tệp video tại: {video_path}")

    # Áp dụng metadata xoay của container (iPhone .MOV/4K quay dọc) + dự phòng tự xoay khi auto_orient không được hỗ trợ
    meta_rot = int(round(cap.get(cv2.CAP_PROP_ORIENTATION_META))) if hasattr(cv2, "CAP_PROP_ORIENTATION_META") else 0
    if hasattr(cv2, "CAP_PROP_ORIENTATION_AUTO"):
        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
        auto_orient = cap.get(cv2.CAP_PROP_ORIENTATION_AUTO)
    else:
        auto_orient = 0.0
    meta_rot_code = _rotation_code_from_deg(meta_rot) if auto_orient < 0.5 else None

    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    raw_total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    total_frames = raw_total_frames if raw_total_frames > 0 else 0

    start_frame = int(start_sec * fps) if start_sec > 0 else 0
    if total_frames > 0:
        end_frame = int(end_sec * fps) if (end_sec is not None and end_sec > 0) else total_frames
        end_frame = min(end_frame, total_frames)
        clip_frames = max(1, end_frame - start_frame)
    else:
        end_frame = int(end_sec * fps) if (end_sec is not None and end_sec > 0) else 36000
        clip_frames = max(1, min(36000, end_frame - start_frame))

    # Chuẩn hóa tần số lấy mẫu theo thời gian thực (Time-based Keyframe Extraction: 3 fps chuẩn Legal Med 2026)
    if step == 15 and target_fps is not None and target_fps > 0:
        scan_step = max(1, int(round(fps / (float(target_fps) * 2.0))))
    else:
        scan_step = max(1, step)

    target_candidates = max(350, min(800, max_frames * 3))
    if clip_frames > target_candidates * scan_step:
        effective_step = max(scan_step, int(np.ceil(clip_frames / target_candidates)))
    else:
        effective_step = scan_step

    all_candidates = []
    saved_frames = []
    source_res = None
    output_res = None

    cur_idx = 0
    if start_frame > 90:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        pos_after = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
        cur_idx = pos_after if pos_after >= 0 else 0

    # Đọc tuần tự grab() + retrieve() chống hỏng P/B-frame GOP trên video 4K HEVC/H.265
    while True:
        if end_frame > 0 and cur_idx >= end_frame:
            break
        if raw_total_frames <= 0 and (cur_idx >= 36000 or len(all_candidates) >= target_candidates):
            break
        if not cap.grab():
            break

        if cur_idx >= start_frame and ((cur_idx - start_frame) % effective_step == 0):
            ret, frame = cap.retrieve()
            if ret and frame is not None:
                if meta_rot_code is not None:
                    frame = cv2.rotate(frame, meta_rot_code)

                h_f, w_f = frame.shape[:2]
                if source_res is None:
                    source_res = (int(w_f), int(h_f))

                # Thu nhỏ đồng nhất bảo toàn tỷ lệ khung hình trong 1 lần (kích thước chẵn)
                max_dim = max(h_f, w_f)
                total_scale = 1.0
                if max_image_dimension is not None and max_dim > max_image_dimension:
                    total_scale *= float(max_image_dimension) / float(max_dim)
                if 0.0 < scale_factor < 1.0:
                    total_scale *= float(scale_factor)
                if total_scale < 0.999:
                    new_w = max(2, int(round(w_f * total_scale)) & ~1)
                    new_h = max(2, int(round(h_f * total_scale)) & ~1)
                    frame = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)

                output_res = (int(frame.shape[1]), int(frame.shape[0]))

                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                lap32 = cv2.Laplacian(gray, cv2.CV_32F)
                _, std = cv2.meanStdDev(lap32)
                score = float(std[0][0] ** 2)
                del lap32, gray

                ret_enc, enc_bytes = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                all_candidates.append({
                    "frame_idx": cur_idx,
                    "score": score,
                    "frame_bytes": enc_bytes if ret_enc else None,
                    "timestamp_sec": cur_idx / fps,
                })
                del frame

        cur_idx += 1
        if cur_idx % 40 == 0:
            gc.collect()

    cap.release()
    if total_frames <= 0:
        total_frames = cur_idx
    effective_end_frame = min(end_frame, cur_idx) if cur_idx > 0 else end_frame

    # Tự xoay thẳng đứng khuôn mặt nếu video 4K thiếu rotation metadata
    face_rot_code = None
    if all_candidates:
        s_idxs = sorted(set([0, len(all_candidates) // 2, len(all_candidates) - 1]))
        s_imgs = []
        for s_i in s_idxs:
            fb = all_candidates[s_i].get("frame_bytes")
            if fb is not None:
                s_dec = cv2.imdecode(fb, cv2.IMREAD_COLOR)
                if s_dec is not None:
                    s_imgs.append(s_dec)
        face_rot_code = _detect_upright_rotation_code(s_imgs)
        del s_imgs
        if face_rot_code is not None:
            for cand in all_candidates:
                fb = cand.get("frame_bytes")
                if fb is not None:
                    c_dec = cv2.imdecode(fb, cv2.IMREAD_COLOR)
                    if c_dec is not None:
                        c_rot = cv2.rotate(c_dec, face_rot_code)
                        ok_e, new_b = cv2.imencode(".jpg", c_rot, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                        if ok_e:
                            cand["frame_bytes"] = new_b
                            output_res = (int(c_rot.shape[1]), int(c_rot.shape[0]))
            print(f"[Module 1] Đã tự động xoay thẳng khung hình {_deg_from_rotation_code(face_rot_code)}°.")

    # Lọc cử động & biểu cảm nhi khoa (Pediatric Expression & Motion Gate)
    # Kết hợp độ nét cao nhất và cơ mặt thư giãn trung tính (FNI)
    try:
        try:
            from .module1b_expression_filter import filter_candidate_frames_with_expression_gating
        except ImportError:
            from api.engines.cpu.pipeline.module1b_expression_filter import filter_candidate_frames_with_expression_gating
        qualified, motion_stats = filter_candidate_frames_with_expression_gating(
            all_candidates,
            mode=expression_mode,
            blur_threshold=blur_threshold,
            max_frames=max_frames,
            target_fps=target_fps,
            enable_parallax_gate=enable_parallax_gate,
        )
    except Exception as expr_err:
        print(f"[Module 1] Cảnh báo bộ lọc biểu cảm: {expr_err}, sử dụng bộ lọc thời gian cơ bản.")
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
                above_thresh = [c for c in chunk if c["score"] >= blur_threshold]
                best_c = max(above_thresh, key=lambda x: x["score"]) if above_thresh else max(chunk, key=lambda x: x["score"])
                qualified.append(best_c)
        qualified.sort(key=lambda x: x["frame_idx"])
        motion_stats = {"mode": "off", "discarded_expression": 0, "mean_fni": 1.0, "target_fps": target_fps}

    scanned_count = len(all_candidates)
    del all_candidates
    import gc
    gc.collect()

    # Lưu khung hình với Unsharp Masking tăng cường đường viền giải phẫu
    scores = []
    for item in qualified:
        f_idx = item["frame_idx"]
        out_path = os.path.join(output_dir, f"frame_{f_idx:05d}.jpg")

        # Giải nén an toàn từ bộ đệm (hỗ trợ cả frame_bytes và fallback frame)
        frame_img = item.get("frame")
        if frame_img is None and "frame_bytes" in item and item["frame_bytes"] is not None:
            frame_img = cv2.imdecode(item["frame_bytes"], cv2.IMREAD_COLOR)

        if frame_img is None:
            continue

        # Tăng cường chất lượng hình ảnh (Unsharp Masking)
        blurred = cv2.GaussianBlur(frame_img, (0, 0), 1.5)
        enhanced_img = cv2.addWeighted(frame_img, 1.2, blurred, -0.2, 0)

        os.makedirs(output_dir, exist_ok=True)
        write_ok = cv2.imwrite(out_path, enhanced_img, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        if not write_ok or not os.path.exists(out_path):
            try:
                ret_enc, enc_b = cv2.imencode(".jpg", enhanced_img, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                if ret_enc:
                    with open(out_path, "wb") as f_out:
                        f_out.write(enc_b.tobytes())
            except Exception:
                pass

        if os.path.exists(out_path) and os.path.getsize(out_path) > 0:
            saved_frames.append(out_path)
            scores.append(item["score"])
        del frame_img, blurred, enhanced_img

    total_clip_sec = max(0.1, (effective_end_frame - start_frame) / max(1.0, fps))
    applied_rot_deg = (
        (_deg_from_rotation_code(meta_rot_code) if meta_rot_code is not None else (meta_rot % 360 if auto_orient >= 0.5 else 0))
        + _deg_from_rotation_code(face_rot_code)
    ) % 360
    stats = {
        "total_video_frames": total_frames,
        "scanned_frames": scanned_count,
        "qualified_frames": len(saved_frames),
        "blur_threshold": blur_threshold,
        "mean_sharpness_score": float(np.mean(scores)) if scores else 0.0,
        "scale_factor": scale_factor,
        "fallback_applied": locals().get("fallback_applied", False),
        "expression_mode": expression_mode,
        "discarded_expression": motion_stats.get("discarded_expression", 0),
        "discard_reasons": motion_stats.get("discard_reasons", {}),
        "mean_fni": motion_stats.get("mean_fni", 1.0),
        "expression_fallback_relaxed": motion_stats.get("fallback_relaxed", False),
        "target_fps": target_fps,
        "parallax_gating_enabled": enable_parallax_gate,
        "effective_sampling_fps": round(len(saved_frames) / total_clip_sec, 2),
        "applied_rotation_deg": applied_rot_deg,
        "source_resolution": source_res,
        "output_resolution": output_res,
    }

    return saved_frames, stats
