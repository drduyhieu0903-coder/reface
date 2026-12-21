#!/usr/bin/env python3
"""
CLI Runner: ArUco Craniofacial 3D Reconstruction Pipeline (CPU Optimized Edition)
Chạy độc lập trên máy tính CPU (Windows / Linux / Mac):
    python run_cpu_pipeline.py --video "data/ar uco.mp4" --output "output_3d_cpu" --subdivision 3 --texture_size 2048
"""

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# Tối ưu hóa số luồng CPU đa nhân cho OpenCV / OpenMP / BLAS
cpu_cores = os.cpu_count() or 4
os.environ.setdefault("OMP_NUM_THREADS", str(cpu_cores))
os.environ.setdefault("MKL_NUM_THREADS", str(cpu_cores))
os.environ.setdefault("OPENBLAS_NUM_THREADS", str(cpu_cores))

import cv2
cv2.setNumThreads(cpu_cores)
import numpy as np
import open3d as o3d

# Đảm bảo đường dẫn module pipeline
SCRIPT_DIR = Path(__file__).resolve().parent

from api.engines.cpu.pipeline.module0_preflight import preflight_texture_check
from api.engines.cpu.pipeline.module1_extraction import extract_and_filter_frames
from api.engines.cpu.pipeline.module3_aruco import compute_marker_metrics, detect_and_validate_markers
from api.engines.cpu.pipeline.module4_sfm import run_cpu_sparse_reconstruction
from api.engines.cpu.pipeline.module4c_texturing import generate_uv_texture_atlas_and_mtl
from api.engines.cpu.pipeline.module5_meshing import generate_mesh_with_confidence_map
from api.engines.cpu.pipeline.module5b_3dprint_solidifier import create_watertight_3dprint_solid
from api.engines.cpu.pipeline.module6_calibration import (
    apply_metric_scale,
    compute_asymmetry_icp,
    compute_cleft_clinical_metrics,
    compute_dual_scale_factor_from_pdf_standards,
)
from api.engines.cpu.pipeline.module6b_cephalometrics import compute_comprehensive_cephalometrics
from api.engines.cpu.utils.visualizer import get_mesh_dimensions


def render_software_preview(
    obj_path: str,
    tex_path: str,
    out_png: str,
    yaw_deg: float = -18.0,
    pitch_deg: float = 6.0,
    img_size: int = 800,
) -> None:
    """Render ảnh kiểm tra 3D góc nhìn người dùng không phụ thuộc OpenGL/EGL."""
    try:
        mesh = o3d.io.read_triangle_mesh(obj_path)
        verts = np.asarray(mesh.vertices).copy()
        tris = np.asarray(mesh.triangles)
        tex = cv2.imread(tex_path)
        if tex is None or len(verts) == 0 or len(tris) == 0:
            return
        h_tex, w_tex = tex.shape[:2]

        uvs = []
        face_uv_indices = []
        with open(obj_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("vt "):
                    parts = line.strip().split()
                    uvs.append([float(parts[1]), float(parts[2])])
                elif line.startswith("f "):
                    parts = line.strip().split()[1:]
                    face_uv_indices.append([int(p.split("/")[1]) - 1 for p in parts])
        uvs = np.array(uvs)
        face_uv_indices = np.array(face_uv_indices)

        center = verts.mean(axis=0)
        verts -= center

        ry = np.radians(yaw_deg)
        rx = np.radians(pitch_deg)
        Ry = np.array([[np.cos(ry), 0, np.sin(ry)], [0, 1, 0], [-np.sin(ry), 0, np.cos(ry)]])
        Rx = np.array([[1, 0, 0], [0, np.cos(rx), -np.sin(rx)], [0, np.sin(rx), np.cos(rx)]])
        R = Rx @ Ry
        r_verts = verts @ R.T

        H, W = img_size, img_size
        img_out = np.full((H, W, 3), 30, dtype=np.uint8)
        z_buf = np.full((H, W), -1e9, dtype=np.float32)

        zoom = 3.5
        px = W / 2.0 + r_verts[:, 0] * zoom
        py = H / 2.0 - r_verts[:, 1] * zoom
        pz = r_verts[:, 2]

        for fi, (tri, f_uv) in enumerate(zip(tris, face_uv_indices)):
            p_x = px[tri]
            p_y = py[tri]
            p_z = pz[tri]

            min_x = max(0, int(np.floor(p_x.min())))
            max_x = min(W - 1, int(np.ceil(p_x.max())))
            min_y = max(0, int(np.floor(p_y.min())))
            max_y = min(H - 1, int(np.ceil(p_y.max())))

            if min_x > max_x or min_y > max_y:
                continue

            tri_uv = uvs[f_uv]
            det = (p_y[1] - p_y[2]) * (p_x[0] - p_x[2]) + (p_x[2] - p_x[1]) * (p_y[0] - p_y[2])
            if abs(det) < 1e-6:
                continue

            for y in range(min_y, max_y + 1):
                for x in range(min_x, max_x + 1):
                    w0 = ((p_y[1] - p_y[2]) * (x - p_x[2]) + (p_x[2] - p_x[1]) * (y - p_y[2])) / det
                    w1 = ((p_y[2] - p_y[0]) * (x - p_x[2]) + (p_x[0] - p_x[2]) * (y - p_y[2])) / det
                    w2 = 1.0 - w0 - w1

                    if w0 >= -1e-4 and w1 >= -1e-4 and w2 >= -1e-4:
                        z = w0 * p_z[0] + w1 * p_z[1] + w2 * p_z[2]
                        if z > z_buf[y, x]:
                            z_buf[y, x] = z
                            u = w0 * tri_uv[0, 0] + w1 * tri_uv[1, 0] + w2 * tri_uv[2, 0]
                            v = w0 * tri_uv[0, 1] + w1 * tri_uv[1, 1] + w2 * tri_uv[2, 1]
                            tx = int(np.clip(u * (w_tex - 1), 0, w_tex - 1))
                            ty = int(np.clip((1.0 - v) * (h_tex - 1), 0, h_tex - 1))
                            img_out[y, x] = tex[ty, tx]

        cv2.imwrite(out_png, img_out)
        print(f"   ✓ Đã xuất ảnh 3D xem trước: {Path(out_png).name}")
    except Exception as e:
        print(f"   ⚠ Software rasterizer note: {e}")


class ReconstructionInputError(Exception):
    """Lỗi đầu vào (ví dụ: không tìm thấy video) — CLI thoát với mã 1, API trả về lỗi cho client.

    code là mã tiếng Anh ổn định để client phân biệt nguyên nhân (video_not_found, video_unreadable,
    no_usable_frames, marker_not_detected).
    """

    def __init__(self, message: str, code: str = "invalid_input"):
        super().__init__(message)
        self.code = code


def _noop_progress(stage: str, progress: float) -> None:
    return None


def _json_default(value):
    """numpy scalars/arrays (e.g. in cleft metrics) are not JSON serialisable by default."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return str(value)


def plan_sfm(frame_stats: dict, preflight_info: dict, requested_features: int) -> dict:
    """COLMAP plan of the original Streamlit CPU app (its deterministic local controller).

    A SIFT budget of 5000+ always runs hybrid MediaPipe + COLMAP; smaller budgets run COLMAP
    only when the frames are sharp and textured enough, otherwise anatomical-only meshing.
    """
    q_frames = frame_stats.get("qualified_frames", 20)
    sharpness = frame_stats.get("mean_sharpness_score", 45.0)
    mean_kp = preflight_info.get("mean_keypoints_per_frame", 350.0)
    if requested_features >= 5000:
        return {"mode": "hybrid", "enable_colmap": True, "colmap_features": requested_features, "taubin_iterations": 2}
    if sharpness >= 40.0 and mean_kp >= 250.0 and q_frames >= 12:
        return {"mode": "hybrid", "enable_colmap": True, "colmap_features": max(2000, requested_features),
                "taubin_iterations": 2}
    return {"mode": "anatomical_only", "enable_colmap": False, "colmap_features": requested_features,
            "taubin_iterations": 3}


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="ArUco Craniofacial 3D Reconstruction Pipeline (CPU Optimized Edition)"
    )
    parser.add_argument("--video", type=str, required=True, help="Đường dẫn tệp video đa góc nhìn (MP4/MOV/AVI)")
    parser.add_argument("--output", type=str, default="output_3d_cpu", help="Thư mục xuất kết quả")
    parser.add_argument("--subdivision", type=int, default=3, choices=[1, 2, 3], help="Cấp độ phân chia đa giác (Mặc định: 3)")
    parser.add_argument("--texture_size", type=int, default=2048, choices=[1024, 2048, 4096], help="Kích thước ảnh Texture PNG (Mặc định: 2048)")
    parser.add_argument("--max_image_dimension", type=int, default=1920, help="Resolution cap; 0 preserves native image size")
    parser.add_argument("--max_frames", type=int, default=25, help="Số khung hình tối đa trích xuất (Mặc định: 25)")
    parser.add_argument("--forehead_marker_mm", type=float, default=30.0, help="Kích thước tem trán chuẩn (mm)")
    parser.add_argument("--cheek_marker_mm", type=float, default=15.0, help="Kích thước tem má chuẩn (mm)")
    parser.add_argument("--chin_marker_mm", type=float, default=15.0, help="Kích thước tem cằm chuẩn (mm)")
    parser.add_argument("--no_inpaint", action="store_true", help="Không tự động tẩy xóa thẻ ArUco trên da mặt")
    parser.add_argument("--marker_removal", type=str, default="geometry", choices=["geometry", "inpaint"],
                        help="Cách tẩy thẻ ArUco: geometry = theo hình học 3D của mesh (mặc định), inpaint = vá ảnh 2D cũ")
    parser.add_argument("--no_3dprint_solid", action="store_true", help="Không tạo mô hình đóng khối đặc STL cho in 3D")
    parser.add_argument("--expression_mode", type=str, default="balanced", choices=["balanced", "strict", "off"], help="Pediatric expression and motion gating mode (default: balanced)")
    parser.add_argument("--calib", type=str, default=None, help="Đường dẫn tệp cấu hình hiệu chuẩn camera (JSON). Mặc định tự động tìm camera_calibration.json")
    parser.add_argument("--frame_scale", type=float, default=0.75, help="Hệ số thu phóng độ phân giải khung hình (Mặc định: 0.75)")
    parser.add_argument("--frame_step", type=int, default=16, help="Bước nhảy trích xuất khung hình từ video (Mặc định: 16. Chọn 4 để quét dày hơn, giảm mờ)")
    parser.add_argument("--blur_threshold", type=float, default=10.0, help="Ngưỡng độ nét tối thiểu khi chọn khung hình (Mặc định: 10.0)")
    parser.add_argument("--colmap_features", type=int, default=None, help="Ngân sách SIFT; khi đặt, COLMAP bật theo chất lượng khung hình như ứng dụng Streamlit gốc")
    parser.add_argument("--display_mesh", action="store_true", help="Kích hoạt điêu khắc thẩm mỹ trên lưới xem trước (Mặc định: False để bảo toàn 100%% độ chính xác mốc lâm sàng)")
    parser.add_argument("--aruco_dicts", type=str, default=None, help="Bộ từ điển ArUco chỉ định (ví dụ DICT_6X6_250 hoặc DICT_ARUCO_MIP_36h12)")
    parser.add_argument("--marker_sizes", type=str, default=None, help="Kích thước danh định mm theo ID marker (ví dụ: '3=30,1=15,4=15,6=15')")
    parser.add_argument("--pose_binning", action="store_true", default=True, help="Bật lọc khung hình theo khoang góc quay đầu (Pose-Binning: 8 khoang từ -60° đến +60°, Mặc định: True)")
    parser.add_argument("--no_pose_binning", dest="pose_binning", action="store_false", help="Tắt lọc khung hình theo pose-binning")
    parser.add_argument("--no_ai_onnx", action="store_true", help="Tắt hỗ trợ mô hình AI BiSeNet và Depth-Anything-V2 ONNX")
    parser.add_argument("--no_cache", action="store_true", help="Bỏ qua tệp checkpoint pipeline_checkpoint.npz và chạy lại từ đầu")
    parser.add_argument("--colmap", action="store_true", help="Bật COLMAP SfM nâng cao nếu máy đã cài COLMAP")
    parser.add_argument("--max_setting", action="store_true", help="Kích hoạt chế độ 4K Max Setting Studio (150+ frames, 16k COLMAP, 4K Texture)")
    parser.add_argument("--deformity_refiner", action="store_true", help="Kích hoạt chế độ tối ưu hóa khuôn mặt biến dạng (Multi-View SVD Photogrammetry - Non-MediaPipe)")
    parser.add_argument("--pathology_mode", action="store_true", help="Kích hoạt chế độ tái dựng khối u và biến dạng bệnh lý tự do vượt mặt phẳng Z")
    parser.add_argument("--relief_gain", type=float, default=6.0, help="Độ nhạy đùn nổi Macro Depth AI cho khối u và biến dạng (mm, mặc định: 6.0)")
    parser.add_argument("--max_protrusion_mm", type=float, default=45.0, help="Độ nhô tối đa cho phép của khối u (mm, mặc định: 45.0)")
    parser.add_argument("--swelling_region", type=str, default="right_cheek", help="Vùng giải phẫu mô phỏng khối u / sưng (ví dụ: right_cheek, left_cheek, chin, right_jaw)")
    parser.add_argument("--swelling_height", type=float, default=15.0, help="Độ cao đỉnh nhô khối u / sưng theo mm (mặc định: 15.0 mm)")
    parser.add_argument("--swelling_radius", type=float, default=28.0, help="Bán kính đáy khối u / sưng theo mm (mặc định: 28.0 mm)")
    return parser


def default_args(video: str, output: str) -> argparse.Namespace:
    """Namespace với toàn bộ giá trị mặc định của CLI (dùng cho API để chỉ ghi đè vài tham số)."""
    return build_arg_parser().parse_args(["--video", str(video), "--output", str(output)])


def run_reconstruction(args: argparse.Namespace, progress_cb=None) -> dict:
    """Chạy toàn bộ pipeline tái tạo 3D và trả về báo cáo (cũng được ghi ra reconstruction_report.json).

    progress_cb(stage, progress) được gọi ở đầu mỗi bước, progress trong khoảng [0, 1].
    """
    progress = progress_cb or _noop_progress

    if args.max_setting:
        args.max_frames = max(args.max_frames, 150)
        args.frame_step = 1
        args.frame_scale = 1.0
        args.max_image_dimension = None
        args.texture_size = 4096
        args.subdivision = 3
        print("👑 Active 4K Max Setting Studio CLI (150+ Frames • step=1 • Texture 4096px • Subdiv 3)")

    video_path = Path(args.video)
    if not video_path.exists():
        raise ReconstructionInputError(f"Không tìm thấy tệp video tại: {video_path}", code="video_not_found")

    out_dir = Path(args.output).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    frames_dir = out_dir / "frames"
    sfm_dir = out_dir / "sfm"

    # Phân tích kích thước marker theo ID
    marker_sizes_dict = {}
    if args.marker_sizes:
        for pair in args.marker_sizes.split(","):
            if "=" in pair:
                parts = pair.split("=", 1)
                try:
                    marker_sizes_dict[int(parts[0].strip())] = float(parts[1].strip())
                except Exception:
                    pass
    elif Path("config/user_settings.json").exists():
        try:
            with open("config/user_settings.json", "r", encoding="utf-8") as f_set:
                usettings = json.load(f_set)
                if "marker_size_mm_by_id" in usettings:
                    marker_sizes_dict = {int(k): float(v) for k, v in usettings["marker_size_mm_by_id"].items()}
        except Exception:
            pass

    aruco_dict_opt = args.aruco_dicts
    if not aruco_dict_opt and Path("config/user_settings.json").exists():
        try:
            with open("config/user_settings.json", "r", encoding="utf-8") as f_set:
                usettings = json.load(f_set)
                if "aruco_dictionaries" in usettings and usettings["aruco_dictionaries"]:
                    aruco_dict_opt = usettings["aruco_dictionaries"][0]
        except Exception:
            pass

    print("=" * 80)
    print("🚀 ARUCO 3D CRANIOFACIAL RECONSTRUCTION PIPELINE (CPU OPTIMIZED EDITION)")
    print("=" * 80)
    print(f"🖥️  Môi trường: CPU ({cpu_cores} nhân xử lý đa luồng song song)")
    print(f"📁 Video đầu vào: {video_path.name}")
    print(f"📁 Thư mục xuất: {out_dir}")
    print(f"🎯 Phân giải: Subdiv Level {args.subdivision} | Texture {args.texture_size}px")

    # Nạp cấu hình hiệu chuẩn camera nếu có
    calib_path = Path(args.calib) if args.calib else Path("camera_calibration.json")
    calib_profile = None
    calib_k = None
    calib_d = None
    if calib_path.exists():
        try:
            from api.engines.cpu.pipeline.module3b_camera_calibration import load_calibration_profile
            calib_profile = load_calibration_profile(calib_path)
            if calib_profile and "camera_matrix" in calib_profile:
                calib_k = np.array(calib_profile["camera_matrix"], dtype=np.float64)
                calib_d = np.array(calib_profile["dist_coeffs"], dtype=np.float64).reshape(-1, 1) if "dist_coeffs" in calib_profile else np.zeros((5, 1), dtype=np.float64)
                print(f"📷 Đã nạp profile hiệu chuẩn camera: fx={calib_k[0,0]:.1f}, fy={calib_k[1,1]:.1f} từ {calib_path.name}")
        except Exception as e_cal:
            print(f"⚠ Không thể nạp profile hiệu chuẩn camera: {e_cal}")

    print("-" * 80)

    t_total_start = time.time()

    # BƯỚC 1: Trích xuất khung hình
    progress("extracting_frames", 0.02)
    print("\n[Bước 1/6] Đang trích xuất và lọc mờ khung hình video...")
    t0 = time.time()
    active_expr_mode = "pose_binning" if args.pose_binning else args.expression_mode
    if args.pose_binning:
        print("   ℹ Kích hoạt Golden Keyframe Pose-Binning (8 khoang góc quay đầu [-60°, +60°])")
    try:
        frame_paths, extract_stats = extract_and_filter_frames(
            str(video_path),
            output_dir=str(frames_dir),
            step=args.frame_step,
            blur_threshold=getattr(args, "blur_threshold", 10.0),
            scale_factor=args.frame_scale,
            max_frames=args.max_frames,
            max_image_dimension=getattr(args, "max_image_dimension", 1920) or None,
            expression_mode=active_expr_mode,
        )
    except ValueError as e_vid:
        raise ReconstructionInputError(str(e_vid), code="video_unreadable") from e_vid
    if not frame_paths:
        raise ReconstructionInputError("Không trích xuất được khung hình sắc nét nào từ video.", code="no_usable_frames")
    print(f"   ✓ Trích xuất {len(frame_paths)} khung hình sắc nét ({time.time() - t0:.2f}s).")

    # Kiểm định & quy đổi ma trận hiệu chuẩn camera theo đúng độ phân giải video thực tế (chống méo video 4K)
    if calib_profile and "camera_matrix" in calib_profile and frame_paths:
        _probe_f = cv2.imread(frame_paths[0])
        if _probe_f is not None:
            _ph, _pw = _probe_f.shape[:2]
            del _probe_f
            try:
                from api.engines.cpu.pipeline.module3b_camera_calibration import resolve_safe_camera_intrinsics
                _sk, _sd, _ok, _reason = resolve_safe_camera_intrinsics(calib_profile, _pw, _ph)
                if _ok and _sk is not None:
                    calib_k = _sk
                    calib_d = _sd if _sd is not None else np.zeros((5, 1), dtype=np.float64)
                    calib_profile = dict(calib_profile)
                    calib_profile["camera_matrix"] = calib_k.tolist()
                    calib_profile["dist_coeffs"] = calib_d.ravel().tolist()
                    calib_profile["image_width"] = int(_pw)
                    calib_profile["image_height"] = int(_ph)
                    print(f"   ✓ Đã quy đổi ma trận camera an toàn cho {_pw}x{_ph}: fx={calib_k[0,0]:.1f}, fy={calib_k[1,1]:.1f}")
                else:
                    print(f"   ⚠ Bỏ qua profile hiệu chuẩn không tương thích ({_reason}) — dùng Pinhole chuẩn cho {_pw}x{_ph}.")
                    calib_profile = None
                    calib_k = None
                    calib_d = None
            except Exception as _e_safe_k:
                print(f"   ⚠ Kiểm định hiệu chuẩn camera lỗi: {_e_safe_k}")

    requested_features = getattr(args, "colmap_features", None)
    enable_colmap = bool(args.colmap or args.max_setting)
    colmap_features = 16000 if args.max_setting else int(requested_features or 3000)
    mesh_taubin_iterations = 1
    if requested_features and not enable_colmap:
        _, preflight_info = preflight_texture_check(frame_paths, min_keypoints_per_face=30)
        plan = plan_sfm(extract_stats, preflight_info, int(requested_features))
        enable_colmap = plan["enable_colmap"]
        colmap_features = plan["colmap_features"]
        mesh_taubin_iterations = plan["taubin_iterations"]
        print(f"   ℹ SfM plan: {plan['mode']} | COLMAP {'on' if enable_colmap else 'off'} ({colmap_features} SIFT) | "
              f"{preflight_info.get('mean_keypoints_per_frame')} kp/frame")

    # BƯỚC 2: Phát hiện mốc ArUco & chuẩn bị hiệu chuẩn
    progress("detecting_markers", 0.15)
    print("\n[Bước 2/6] Đang phát hiện mốc ArUco và phân tích tư thế camera...")
    from api.engines.cpu.pipeline.module3_aruco import auto_calibrate_camera_from_markers
    marker_summary = []
    frames_markers_data = []
    sample_img_hw = None

    for p in frame_paths:
        img = cv2.imread(p)
        if img is None:
            continue
        if sample_img_hw is None:
            sample_img_hw = img.shape[:2]
        d = detect_and_validate_markers(img, marker_dict_type=aruco_dict_opt)
        if d["ids"] is not None and len(d["ids"]) > 0:
            m_list = []
            for c, mid in zip(d["corners"], d["ids"].flatten()):
                m_size = marker_sizes_dict.get(int(mid), args.forehead_marker_mm)
                m_list.append({"corners": c, "size_mm": m_size})
            frames_markers_data.append({"markers": m_list})

            m_info = compute_marker_metrics(
                d["corners"],
                d["ids"],
                marker_size_mm=args.forehead_marker_mm,
                forehead_size_mm=args.forehead_marker_mm,
                cheek_size_mm=args.cheek_marker_mm,
                chin_size_mm=args.chin_marker_mm,
                camera_matrix=calib_k,
                dist_coeffs=calib_d,
                image_shape=img.shape[:2],
                marker_keys=d.get("marker_keys"),
                marker_sizes_by_id=marker_sizes_dict,
            )
            m_info["frame_path"] = p
            marker_summary.append(m_info)
    print(f"   ✓ Phát hiện mốc ArUco trong {len(marker_summary)}/{len(frame_paths)} khung hình.")

    # Tự động giải thông số Camera thực tế (Auto-Calibration) nếu chưa có profile hiệu chuẩn trước
    if calib_k is None and len(frames_markers_data) >= 3 and sample_img_hw is not None:
        K_auto, dist_auto, auto_calib = auto_calibrate_camera_from_markers(
            frames_markers_data,
            image_hw=sample_img_hw,
        )
        if auto_calib.get("success"):
            calib_k = K_auto
            calib_d = dist_auto
            rms = auto_calib.get("rms_error", 0.0)
            print(f"   ✓ [Auto-Calibration ArUco] Đã tự động giải thông số camera thực tế:")
            print(f"     Tiêu cự: fx={calib_k[0,0]:.1f} px, fy={calib_k[1,1]:.1f} px | Quang tâm: cx={calib_k[0,2]:.1f}, cy={calib_k[1,2]:.1f} | RMS={rms:.3f} px")

    # BƯỚC 3: Tái tạo 3D sọ mặt đa giác cao cấp
    progress("sfm", 0.25)
    print(f"\n[Bước 3/6] Đang tái tạo 3D giải phẫu sọ mặt (Subdivision Level {args.subdivision})...")
    t_sfm = time.time()
    measurement_mode = not args.display_mesh
    print(f"   ℹ Chế độ tái dựng: {'ĐO ĐẠC LÂM SÀNG (Measurement Mode - Mốc thô sạch 100%)' if measurement_mode else 'TRÌNH DIỄN (Display Mesh Mode - Điêu khắc thẩm mỹ)'}")
    try:
        sfm_res = run_cpu_sparse_reconstruction(
            frames_dir,
            sfm_dir,
            raw_image_dir=frame_paths,
            max_image_size=int(1200 * args.frame_scale),  # as the original Streamlit app
            enable_colmap=enable_colmap,
            max_num_features=colmap_features,
            object_type="face",
            marker_size_mm=args.forehead_marker_mm,
            subdivision_iterations=args.subdivision,
            camera_calibration_path=calib_path,
            calib_profile=calib_profile,
            measurement_mode=measurement_mode,
            aruco_dicts=aruco_dict_opt,
            marker_sizes_by_id=marker_sizes_dict,
            pathology_mode=args.pathology_mode,
            max_protrusion_mm=args.max_protrusion_mm,
            swelling_region=args.swelling_region,
            swelling_height_mm=args.swelling_height if args.pathology_mode else 0.0,
            swelling_radius_mm=args.swelling_radius,
        )
    except Exception as e_sfm:
        if not marker_summary:
            raise ReconstructionInputError(
                "Không phát hiện được thẻ ArUco nào trong video, không thể tái tạo 3D.", code="marker_not_detected"
            ) from e_sfm
        raise
    pts_3d = sfm_res["points_xyz"]
    tris = sfm_res["triangles"]
    print(f"   ✓ Tái tạo thành công: {len(pts_3d):,} đỉnh 3D, {len(tris):,} tam giác ({time.time() - t_sfm:.2f}s).")

    opt_cam = sfm_res.get("optimal_camera_info")
    if opt_cam and opt_cam.get("success"):
        print(f"   ✓ Camera chính diện chuẩn nhất: {Path(opt_cam['best_frame_path']).name}")
        print(f"     Khoảng cách: {opt_cam['distance_mm']:.1f} mm | Góc lệch: {opt_cam['total_tilt_deg']:.2f}° | RMS PnP: {opt_cam['reprojection_error_px']:.3f} px")

    # BƯỚC 4: Tạo lưới cơ sở & định chuẩn tỷ lệ 1:1 mm
    progress("meshing", 0.55)
    print("\n[Bước 4/6] Đang thiết lập lưới đa diện và tính toán tỷ lệ thực tế 1:1 mm...")
    is_metric_reconstruction = sfm_res.get("stats", {}).get("is_metric_reconstruction", False)
    metric_verif = sfm_res.get("stats", {}).get("metric_verification_details", {})

    if sfm_res.get("mesh") is not None:
        mesh = sfm_res["mesh"]
    else:
        mesh, _ = generate_mesh_with_confidence_map(
            pts_3d,
            sfm_res["points_rgb"],
            output_mesh_path=str(out_dir / "face_model_raw.obj"),
            triangles=tris,
            taubin_iterations=mesh_taubin_iterations,
        )
    raw_verts = np.asarray(mesh.vertices)
    face_width_raw = float(raw_verts[:, 0].max() - raw_verts[:, 0].min())

    progress("calibrating", 0.6)
    calib_res = compute_dual_scale_factor_from_pdf_standards(
        marker_summary_list=marker_summary,
        fallback_marker_size_mm=args.forehead_marker_mm,
        face_width_raw=face_width_raw,
        forehead_marker_size_mm=args.forehead_marker_mm,
        cheek_marker_size_mm=args.cheek_marker_mm,
        chin_marker_size_mm=args.chin_marker_mm,
        optimal_camera_info=opt_cam,
        mesh=mesh,
        landmarks_3d=sfm_res.get("base_landmarks_478"),
        landmarks_2d=sfm_res.get("best_meta", {}).get("lms_2d") if sfm_res.get("best_meta") else None,
        camera_poses=sfm_res.get("camera_poses"),
        camera_matrix=calib_k if 'calib_k' in locals() else None,
    )
    if is_metric_reconstruction:
        scale_1to1 = 1.0
        calibrated_mesh = mesh
        print("   ✓ Hệ thống Metric Multi-View: Đám mây điểm đã ở tỷ lệ vật lý thực 1:1 mm (Xác thực giao thoa tia thành công).")
    else:
        if metric_verif:
            reasons_str = "; ".join(metric_verif.get("reasons", ["Chưa đủ điều kiện đa góc nghiêm ngặt"]))
            print(f"   ℹ Kích hoạt ArUco Dual-Scale định chuẩn hình học: {reasons_str}")
        scale_1to1 = float(calib_res["scale_factor_1to1"])
        calibrated_mesh = apply_metric_scale(mesh, scale_1to1)
        print(f"   ✓ Định chuẩn hình học 1:1 qua ArUco Dual-Scale: S = {scale_1to1:.5f} mm/px")

    calibrated_obj_path = out_dir / "face_model_calibrated.obj"
    o3d.io.write_triangle_mesh(str(calibrated_obj_path), calibrated_mesh)

    deformity_report = {}
    if args.deformity_refiner:
        print("\n[Bước bổ sung: Non-MediaPipe] Tối ưu hóa khuôn mặt biến dạng qua Đa góc nhìn SVD...")
        try:
            from api.engines.cpu.asymmetry_engine.multi_view_cpu_refiner import (
                inpaint_aruco_stickers,
                select_4view_clinical_keyframes,
                triangulate_true_3d_landmarks_multiview,
                densify_deformed_surface_cpu,
                export_textured_mesh_with_clean_skin,
            )
            from api.engines.cpu.asymmetry_engine.geometry import robust_tukey_mirror_icp
            from api.engines.cpu.asymmetry_engine.report import generate_academic_latex_table

            candidate_frames = []
            lms_meta_list = sfm_res.get("landmarks_metadata", [])
            for idx, m_meta in enumerate(lms_meta_list):
                fp = m_meta.get("frame_path")
                if not fp or not os.path.exists(fp):
                    continue
                img_b = cv2.imread(fp)
                if img_b is None:
                    continue
                l_px = m_meta.get("lms_2d")
                l_3d = sfm_res.get("base_landmarks_478")
                if l_3d is not None and isinstance(l_3d, dict):
                    l_3d_arr = np.array([l_3d[i] for i in range(min(478, len(l_3d)))], dtype=np.float64)
                elif l_3d is not None and isinstance(l_3d, np.ndarray):
                    l_3d_arr = l_3d
                else:
                    l_3d_arr = np.zeros((478, 3), dtype=np.float64)
                p_info = m_meta.get("pose", {})
                candidate_frames.append({
                    "frame_idx": idx,
                    "frame_path": fp,
                    "frame_bgr": img_b,
                    "landmarks_px": l_px,
                    "landmarks_3d_init": l_3d_arr,
                    "rvec": p_info.get("rvec") if isinstance(p_info, dict) else None,
                    "tvec_mm": p_info.get("tvec") if isinstance(p_info, dict) else None,
                    "scale_mm_px": p_info.get("scale_mm_px", scale_1to1) if isinstance(p_info, dict) else scale_1to1,
                    "pnp_error_px": p_info.get("reprojection_error_px", 0.25) if isinstance(p_info, dict) else 0.25,
                    "aruco_corners": m_meta.get("det", {}).get("corners", []) if isinstance(m_meta.get("det"), dict) else [],
                    "R_head": m_meta.get("R_head"),
                })

            selected_4views = select_4view_clinical_keyframes(candidate_frames, frontal_preferred_path=sfm_res.get('best_frame_path'))
            print(f"   ✓ Đã chọn {len(selected_4views)}/4 góc nhìn chuẩn lâm sàng (đã lọc nhiễu khi nói qua MAR).")

            if selected_4views:
                true_3d_lms_mm = triangulate_true_3d_landmarks_multiview(
                    selected_4views, calib_k, pathology_mode=args.pathology_mode
                )
                if len(true_3d_lms_mm) >= 478:
                    sfm_res["base_landmarks_478"] = {i: true_3d_lms_mm[i].tolist() for i in range(478)}

                front_cand = selected_4views.get("frontal") or next(iter(selected_4views.values()))
                clean_skin_bgr, sticker_mask = inpaint_aruco_stickers(
                    front_cand["frame_bgr"],
                    front_cand.get("aruco_corners", []),
                )

                dense_v, dense_f, valid_skin_mask, dense_colors, dense_uvs = densify_deformed_surface_cpu(
                    vertices_478_mm=true_3d_lms_mm,
                    landmarks_2d_px=front_cand["landmarks_px"],
                    clean_skin_bgr=clean_skin_bgr,
                    sticker_mask=sticker_mask,
                    subdivision_levels=2,
                    relief_gain_mm=args.relief_gain if args.pathology_mode else 0.0,
                    use_ai_depth=not args.no_ai_onnx,
                    use_bisenet_skin=not args.no_ai_onnx,
                    pathology_mode=args.pathology_mode,
                    max_protrusion_mm=args.max_protrusion_mm,
                )

                mirrored_verts_mm, vertex_deviations_mm, def_metrics = robust_tukey_mirror_icp(
                    source_vertices_mm=dense_v,
                    valid_skin_mask=valid_skin_mask,
                    tukey_c_mm=3.2,
                )

                latex_code = generate_academic_latex_table(def_metrics)
                tex_out_path = out_dir / "asymmetry_academic_table.tex"
                with open(tex_out_path, "w", encoding="utf-8") as f_tex:
                    f_tex.write(latex_code)
                print(f"   ✓ Đã xuất bảng học thuật LaTeX Booktabs: {tex_out_path.name}")
                print(f"   ✓ Tukey IRLS-ICP: RMSD = {def_metrics['rmsd_mm']} mm | HD95 = {def_metrics['hd95_mm']} mm | AI = {def_metrics['asymmetry_index_pct']}%")

                dense_mesh = o3d.geometry.TriangleMesh()
                dense_mesh.vertices = o3d.utility.Vector3dVector(dense_v)
                dense_mesh.triangles = o3d.utility.Vector3iVector(dense_f)
                if dense_colors is not None and len(dense_colors) == len(dense_v):
                    dense_mesh.vertex_colors = o3d.utility.Vector3dVector(dense_colors)
                dense_mesh.compute_vertex_normals()
                calibrated_mesh = dense_mesh

                try:
                    from api.engines.cpu.pipeline.module4c_texturing import project_dense_photographic_texture
                    best_fp = front_cand.get("frame_path") or best_frame
                    best_m = {
                        "frame_path": front_cand.get("frame_path"),
                        "lms_2d": front_cand.get("landmarks_px"),
                        "R_head": front_cand.get("R_head"),
                        "rvec": front_cand.get("rvec"),
                        "tvec": front_cand.get("tvec_mm"),
                    }
                    add_frames = []
                    if len(selected_4views) > 1:
                        for v_name, v_cand in selected_4views.items():
                            if v_name != "frontal" and v_cand.get("frame_path"):
                                add_frames.append((
                                    v_cand.get("frame_path", ""),
                                    {
                                        "frame_path": v_cand.get("frame_path", ""),
                                        "lms_2d": v_cand.get("landmarks_px"),
                                        "R_head": v_cand.get("R_head"),
                                    }
                                ))

                    smooth_mesh, dense_proj_colors = project_dense_photographic_texture(
                        dense_mesh,
                        raw_frame_paths=[best_fp] if best_fp else [],
                        landmarks_metadata=[best_m] if best_m else [],
                        ambient_blend=0.05,
                    )
                    if smooth_mesh is not None and smooth_mesh.has_vertex_colors():
                        dense_mesh = smooth_mesh
                        calibrated_mesh = dense_mesh

                    generate_uv_texture_atlas_and_mtl(
                        dense_mesh,
                        best_frame_path=best_fp,
                        best_meta=best_m,
                        output_obj_path=str(calibrated_obj_path),
                        texture_size=2048,
                        scale_factor=scale_1to1,
                        additional_frames=add_frames,
                        base_landmarks_478=sfm_res.get("base_landmarks_478"),
                        inpaint_markers=True,
                        marker_removal=getattr(args, "marker_removal", "geometry"),
                    )
                except Exception as tex_atlas_err:
                    print(f"   [Texture Atlas Fallback]: {tex_atlas_err}")
                    export_textured_mesh_with_clean_skin(
                        output_obj_path=str(calibrated_obj_path),
                        vertices=dense_v,
                        faces=dense_f,
                        vertex_colors=dense_colors,
                        uvs=dense_uvs,
                        normals=np.asarray(dense_mesh.vertex_normals),
                        clean_skin_bgr=clean_skin_bgr,
                        workspace_dir=out_dir,
                    )

                deformity_report = {
                    "active": True,
                    "metrics": def_metrics,
                    "latex_table_file": str(tex_out_path),
                    "keyframes_selected": list(selected_4views.keys()),
                    "dense_vertices_count": len(dense_v),
                }
        except Exception as e_def:
            print(f"   ⚠ Ghi chú tối ưu hóa khuôn mặt biến dạng: {e_def}")

    dims = get_mesh_dimensions(calibrated_mesh)
    cleft = compute_cleft_clinical_metrics(
        sfm_res.get("base_landmarks_478"), scale_factor=scale_1to1, mesh=calibrated_mesh
    )
    icp_res = compute_asymmetry_icp(calibrated_mesh)
    if deformity_report.get("active"):
        refinement_rmse = deformity_report["metrics"].get("rmsd_mm")
        if refinement_rmse is not None and np.isfinite(refinement_rmse):
            icp_res.update(asymmetry_rmse_mm=refinement_rmse, available=True, success=True,
                           reason=None, source="deformity_refinement")

    print(f"   ✓ Kích thước sọ mặt: Rộng {dims['width_x_mm']} mm x Cao {dims['height_y_mm']} mm x Sâu {dims['depth_z_mm']} mm")
    if cleft.get("available"):
        print(f"   ✓ Chỉ số lâm sàng: Khe hở môi = {cleft['cleft_width_mm']} mm | Nhân trung = {cleft['philtrum_length_mm']} mm")
    else:
        print(f"   ℹ Clinical measurements unavailable: {cleft.get('reason', 'unavailable')}; no population averages substituted.")
    if icp_res.get("available"):
        print(f"   ✓ ICP RMSE = {icp_res['asymmetry_rmse_mm']} mm")
    else:
        print(f"   ℹ ICP measurement unavailable: {icp_res.get('reason', 'unavailable')}")
    ceph_report = compute_comprehensive_cephalometrics(
        sfm_res.get("base_landmarks_478"), scale_factor_mm_per_px=scale_1to1
    )
    if ceph_report.get("success"):
        prop = ceph_report.get("facial_proportions", {})
        ang = ceph_report.get("aesthetic_angles_deg", {})
        thirds = prop.get("vertical_thirds_pct", {})
        print(f"   ✓ Nhân trắc sọ mặt Farkas: Hình thái = {prop.get('facial_morphotype', 'N/A')}")
        print(f"     Tỷ lệ 3 tầng mặt: Trán {thirds.get('upper_third_Tr_G', 0)}% - Giữa {thirds.get('middle_third_G_Sn', 0)}% - Dưới {thirds.get('lower_third_Sn_Me', 0)}%")
        print(f"     Góc Mũi-Môi (Nasolabial): {ang.get('nasolabial_angle', 0)}° (Chuẩn: {ang.get('nasolabial_clinical_norm', '')})")

    # Module 8 Thẩm Định Đo Lường Vật Lý & Sai Số Thực Tế
    metric_val_report = {}
    try:
        from api.engines.cpu.pipeline.module8_metric_validation import generate_metric_validation_report
        measurement_valid = sfm_res.get("stats", {}).get("measurement_valid", True)
        landmark_triangulation_rms_px = sfm_res.get("stats", {}).get("reconstruction_error")
        metric_val_report = generate_metric_validation_report(
            landmarks_478=sfm_res.get("base_landmarks_478"),
            camera_poses=sfm_res.get("camera_poses", []),
            output_dir=out_dir,
            marker_summary_list=marker_summary,
            nominal_marker_sizes=marker_sizes_dict if marker_sizes_dict else None,
            camera_matrix=calib_k,
            dist_coeffs=calib_d,
            measurement_valid=measurement_valid,
            landmark_triangulation_rms_px=landmark_triangulation_rms_px,
        )
        qa = metric_val_report.get("quantitative_accuracy", {})
        nm = metric_val_report.get("anthropometric_measurements", {}).get("nasal_measurements", {})
        if qa.get("mae_mm") is not None:
            print(f"   ✓ [Module 8] Thẩm định Metric: MAE = {qa.get('mae_mm')} mm | RMSE = {qa.get('rmse_mm')} mm | MAPE = {qa.get('mape_percent')}%")
        else:
            print(f"   ℹ [Module 8] Thẩm định Metric: {qa.get('error', 'Chưa đủ dữ liệu Ground-Truth')}")
        print(f"   ✓ [Module 8] Độ nhô mũi Prn thực: {nm.get('nasal_tip_projection_mm')} mm | Xếp hạng: {qa.get('accuracy_grade')}")
    except Exception as e_mv:
        print(f"   ⚠ [Module 8] Ghi chú thẩm định metric: {e_mv}")


    # BƯỚC 5: Sinh bản đồ UV Texture Atlas Zero-Ghosting
    progress("texturing", 0.75)
    print(f"\n[Bước 5/6] Đang tạo UV Texture Atlas {args.texture_size}px (Zero-Ghosting & Safe Border)...")
    best_frame_path = sfm_res.get("best_frame_path")
    best_meta = sfm_res.get("best_meta")

    tex_bundle = generate_uv_texture_atlas_and_mtl(
        calibrated_mesh,
        best_frame_path=best_frame_path,
        best_meta=best_meta,
        output_obj_path=str(calibrated_obj_path),
        texture_size=args.texture_size,
        scale_factor=scale_1to1,
        landmarks_metadata=sfm_res.get("landmarks_metadata", []),
        base_landmarks_478=sfm_res.get("base_landmarks_478"),
        inpaint_markers=not args.no_inpaint,
        marker_removal=getattr(args, "marker_removal", "geometry"),
    )
    tex_path = out_dir / "face_model_calibrated_texture.png"
    print(f"   ✓ Đã tạo thành công Texture Atlas: {tex_path.name} ({args.texture_size}x{args.texture_size})")

    # BƯỚC 6: Đóng khối đặc chuẩn in 3D Y Tế
    solid_report = {}
    solid_stl_path = out_dir / "face_model_3dprint_solid.stl"
    solid_obj_path = out_dir / "face_model_3dprint_solid.obj"
    if not args.no_3dprint_solid:
        progress("texturing", 0.85)  # khối in 3D thuộc bước xuất mô hình, cùng nhóm với texture
        print("\n[Bước 6/7] Đang đóng khối đặc chuẩn in 3D y tế (Watertight 2-Manifold Solid)...")
        try:
            solid_mesh, solid_report = create_watertight_3dprint_solid(
                calibrated_obj_path,
                output_stl_path=solid_stl_path,
                output_obj_path=solid_obj_path,
                back_clearance_mm=20.0,
            )
            print(f"   ✓ 100% Watertight: {solid_report.get('is_watertight')} | Thể tích: {solid_report.get('volume_cm3')} cm³")
            print(f"   ✓ Đã xuất tệp in 3D sẵn sàng: {solid_stl_path.name}")
        except Exception as solid_err:
            print(f"   ⚠ Ghi chú đóng khối đặc in 3D: {solid_err}")

    # Xuất mô hình chuẩn hóa NHP lâm sàng (Natural Head Position)
    nhp_obj_path = out_dir / "face_model_nhp_standardized.obj"
    try:
        from api.engines.cpu.asymmetry_engine.io_utils import export_standardized_nhp_mesh
        from api.engines.cpu.asymmetry_engine.geometry import o3d_to_trimesh, extract_6_landmarks_from_mediapipe
        tmesh_export = o3d_to_trimesh(calibrated_mesh) if isinstance(calibrated_mesh, o3d.geometry.TriangleMesh) else calibrated_mesh
        lms_nhp_input = {}
        if sfm_res.get("base_landmarks_478"):
            lms_nhp_input = extract_6_landmarks_from_mediapipe(sfm_res["base_landmarks_478"], mesh=tmesh_export)
        export_standardized_nhp_mesh(
            tmesh_export,
            landmarks=lms_nhp_input,
            output_path=str(nhp_obj_path),
            origin_landmark="Subnasale",
        )
        print(f"   ✓ Đã xuất mô hình chuẩn hóa NHP lâm sàng (Frankfort & Mid-Sagittal): {nhp_obj_path.name}")
    except Exception as e_nhp:
        print(f"   ⚠ Ghi chú xuất NHP: {e_nhp}")

    # Lưu Checkpoint Pipeline (.npz)
    checkpoint_path = out_dir / "pipeline_checkpoint.npz"
    try:
        np.savez_compressed(
            checkpoint_path,
            vertices=np.asarray(calibrated_mesh.vertices),
            triangles=np.asarray(calibrated_mesh.triangles),
            vertex_colors=np.asarray(calibrated_mesh.vertex_colors) if calibrated_mesh.has_vertex_colors() else np.array([]),
            scale_1to1=scale_1to1,
            subdivision=args.subdivision,
            timestamp=time.time(),
        )
        print(f"   ✓ [Pipeline Checkpoint] Đã lưu trạm kiểm soát {checkpoint_path.name} (Hỗ trợ nạp lại tức thì)")
    except Exception as e_cp:
        print(f"   ⚠ Ghi chú lưu trạm kiểm soát: {e_cp}")

    # BƯỚC 7: Xuất ảnh xem trước và báo cáo JSON
    progress("analysing", 0.9)
    print("\n[Bước 7/7] Đang kết xuất ảnh xem trước 3D và báo cáo đo đạc lâm sàng...")
    render_software_preview(
        str(calibrated_obj_path),
        str(tex_path),
        str(out_dir / "preview_frontal.png"),
        yaw_deg=0,
        pitch_deg=0,
    )
    render_software_preview(
        str(calibrated_obj_path),
        str(tex_path),
        str(out_dir / "preview_user_angle.png"),
        yaw_deg=-25,
        pitch_deg=5,
    )
    render_software_preview(
        str(calibrated_obj_path),
        str(tex_path),
        str(out_dir / "preview_profile.png"),
        yaw_deg=-65,
        pitch_deg=0,
    )

    measurement_valid = sfm_res.get("stats", {}).get("measurement_valid", True)
    if measurement_valid and sfm_res.get("base_landmarks_478"):
        lms_csv = out_dir / "landmarks_478_raw_mm.csv"
        with open(lms_csv, "w", newline="", encoding="utf-8") as f_lms:
            writer = csv.writer(f_lms)
            writer.writerow(["landmark_id", "x_mm", "y_mm", "z_mm"])
            for idx, pt in sorted(sfm_res["base_landmarks_478"].items()):
                writer.writerow([idx, round(pt[0], 4), round(pt[1], 4), round(pt[2], 4)])
        print(f"   ✓ Đã xuất tệp mốc thô 1:1 mm: {lms_csv.name}")

    report = {
        "video_input": str(video_path),
        "total_processing_time_s": round(time.time() - t_total_start, 2),
        "measurement_integrity": {
            "reconstruction_source": sfm_res.get("stats", {}).get("reconstruction_source", "optical_triangulation"),
            "measurement_valid": sfm_res.get("stats", {}).get("measurement_valid", True),
            "plausibility_gate_passed": sfm_res.get("stats", {}).get("plausibility_gate_passed", True),
            "fallback_reason": sfm_res.get("stats", {}).get("fallback_reason"),
            "plausibility_gate_note": sfm_res.get("stats", {}).get("plausibility_gate_note"),
            "measurement_mode": sfm_res.get("stats", {}).get("measurement_mode", True),
            "aesthetic_sculpting_applied": sfm_res.get("stats", {}).get("aesthetic_sculpting_applied", False),
            "measurement_notes": sfm_res.get("stats", {}).get("measurement_notes", []),
        },
        "hardware_info": {
            "platform": "CPU",
            "cpu_cores": cpu_cores,
        },
        "mesh_statistics": {
            "vertices": len(calibrated_mesh.vertices),
            "triangles": len(calibrated_mesh.triangles),
            "subdivision_level": args.subdivision,
        },
        "metric_dimensions_mm": dims,
        "clinical_anthropometry": {
            "cleft_metrics_available": cleft.get("available", False),
            "cleft_metrics_reason": cleft.get("reason"),
            "cleft_width_mm": cleft["cleft_width_mm"],
            "philtrum_length_mm": cleft["philtrum_length_mm"],
            "asymmetry_icp_rmse_mm": icp_res["asymmetry_rmse_mm"],
            "asymmetry_icp_available": icp_res.get("available", False),
            "asymmetry_icp_reason": icp_res.get("reason"),
            "scale_factor_mm_per_px": scale_1to1,
        },
        "cleft_clinical_metrics": cleft,
        "optimal_camera": opt_cam,
        "cephalometrics_farkas_18": ceph_report,
        "metric_validation": metric_val_report,
        "medical_3d_print": solid_report,
        "deformity_refinement": deformity_report,
        "files": {
            "obj": str(calibrated_obj_path),
            "mtl": str(out_dir / "face_model_calibrated.mtl"),
            "texture": str(tex_path),
            "nhp_obj": str(nhp_obj_path) if nhp_obj_path.exists() else None,
            "checkpoint_npz": str(checkpoint_path) if checkpoint_path.exists() else None,
            "print_solid_stl": str(solid_stl_path) if solid_stl_path.exists() else None,
            "print_solid_obj": str(solid_obj_path) if solid_obj_path.exists() else None,
            "preview_frontal": str(out_dir / "preview_frontal.png"),
            "preview_angle": str(out_dir / "preview_user_angle.png"),
            "preview_profile": str(out_dir / "preview_profile.png"),
        },
    }

    report_path = out_dir / "reconstruction_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False, default=_json_default)
    print(f"   ✓ Báo cáo lâm sàng: {report_path.name}")

    print("\n" + "=" * 80)
    print(f"🎉 HOÀN TẤT TOÀN BỘ PHỤC DỰNG 3D CPU TRONG {time.time() - t_total_start:.2f} GIÂY!")
    print(f"📂 Toàn bộ tệp đầu ra đã được lưu tại: {out_dir}")
    print("=" * 80)
    return report


def main():
    args = build_arg_parser().parse_args()
    try:
        run_reconstruction(args)
    except ReconstructionInputError as e:
        print(f"❌ Lỗi: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
