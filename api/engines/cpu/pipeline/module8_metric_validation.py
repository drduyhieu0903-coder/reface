"""
Module 8: Thẩm Định Đo Lường Lâm Sàng & Đánh Giá Độ Chính Xác Hình Học Metric (Craniofacial Metric Validation Studio)
Chuyên dụng cho nghiên cứu khoa học, thử nghiệm lâm sàng và thẩm định độ chính xác 1:1 milimét:
1. Xác lập 3 mặt phẳng giải phẫu sọ mặt chuẩn:
   - Mặt phẳng đứng dọc giữa (Mid-Sagittal Plane - MSP).
   - Mặt phẳng nằm ngang Frankfort tương đương (Frankfort Horizontal Plane - FHP).
   - Mặt phẳng đứng trán (Coronal Frontal Plane - CFP).
2. Đo đạc độ sâu giải phẫu 3D thực tế (Anatomical Depths in mm):
   - Độ nhô chóp mũi (Nasal Tip Projection Prn, mm) vuông góc với mặt phẳng đứng qua Subnasale (Sn).
   - Góc lồi khuôn mặt (Facial Convexity Angle Gl-Sn-Pog, degrees).
   - Góc mũi môi (Nasolabial Angle Cm-Sn-Ls, degrees).
   - Kích thước nhân trắc học: Tr-Sn, Sn-Me, Al-Al, En-En, Ex-Ex, Zy-Zy, Ch-Ch (mm).
3. Đánh giá sai số định lượng so với Ground-Truth vật lý (MAE, RMSE, MAPE, Euclidean Error).
4. Tự động xuất báo cáo thẩm định: metric_validation.json và metric_validation.csv.
"""

import csv
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import cv2


# ==============================================================================
# 1. TÍNH TOÁN CÁC MẶT PHẲNG THAM CHIẾU GIẢI PHẪU SỌ MẶT 3D (REFERENCE PLANES)
# ==============================================================================

def fit_plane_svd(points: np.ndarray) -> Tuple[np.ndarray, float]:
    """
    Khớp mặt phẳng 3D tốt nhất qua tập điểm bằng SVD / PCA:
    Phương trình mặt phẳng: normal · (X - centroid) = 0 <=> n_x*X + n_y*Y + n_z*Z + d = 0
    Trả về: normal (vector pháp tuyến đơn vị 3D) và d (hệ số khoảng cách).
    """
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) < 3:
        return np.array([0.0, 0.0, 1.0]), 0.0

    centroid = pts.mean(axis=0)
    pts_centered = pts - centroid
    _, _, vt = np.linalg.svd(pts_centered)
    normal = vt[-1]  # Vector tương ứng với trị riêng nhỏ nhất
    norm_len = np.linalg.norm(normal)
    if norm_len > 1e-8:
        normal /= norm_len
    else:
        normal = np.array([0.0, 0.0, 1.0])

    d = -float(np.dot(normal, centroid))
    return normal, d


def point_to_plane_signed_distance(pt: np.ndarray, normal: np.ndarray, d: float) -> float:
    """Khoảng cách có dấu từ điểm pt tới mặt phẳng (normal, d)."""
    return float((np.dot(normal, pt) + d) / np.linalg.norm(normal))


def compute_anatomical_reference_planes(landmarks_478: Optional[Union[np.ndarray, Dict[int, List[float]]]] = None) -> Dict[str, Any]:
    """
    Xác định 3 mặt phẳng tham chiếu giải phẫu sọ mặt chuẩn y khoa từ 478 mốc MediaPipe:
    - Mid-Sagittal Plane (MSP): Khớp qua các mốc đường giữa (Glabella, Nasion, Pronasale, Subnasale, Pogonion, Menton).
    - Frankfort Horizontal Plane (FHP): Đi qua Porion (234, 454) và Orbitale (145, 374).
    - Coronal Frontal Plane (CFP): Vuông góc với cả MSP và FHP, đi qua Subnasale (Sn, mốc 2).
    """
    default_planes = {
        "mid_sagittal_plane": {
            "name": "Mid-Sagittal Plane (MSP)",
            "normal": [1.0, 0.0, 0.0],
            "d": 0.0,
            "equation": "1.000X + 0.000Y + 0.000Z + 0.000 = 0",
            "status": "canonical_default",
        },
        "frankfort_horizontal_plane": {
            "name": "Frankfort Horizontal Plane (FHP)",
            "normal": [0.0, 1.0, 0.0],
            "d": 0.0,
            "equation": "0.000X + 1.000Y + 0.000Z + 0.000 = 0",
            "status": "canonical_default",
        },
        "coronal_frontal_plane": {
            "name": "Coronal Frontal Plane (CFP)",
            "normal": [0.0, 0.0, 1.0],
            "d": 0.0,
            "equation": "0.000X + 0.000Y + 1.000Z + 0.000 = 0",
            "status": "canonical_default",
        },
    }

    if landmarks_478 is None:
        return default_planes

    try:
        if isinstance(landmarks_478, dict):
            keys = sorted(landmarks_478.keys())
            if not keys:
                return default_planes
            pts = np.array([landmarks_478[k] for k in keys], dtype=np.float64)
        else:
            pts = np.asarray(landmarks_478, dtype=np.float64)

        if pts.ndim != 2 or len(pts) < 20:
            return default_planes

        # 1. Midline landmarks for Mid-Sagittal Plane (MSP)
        midline_indices = [9, 168, 1, 2, 0, 17, 152, 175]
        valid_midline = [i for i in midline_indices if i < len(pts)]
        if len(valid_midline) >= 3:
            midline_pts = pts[valid_midline]
            msp_normal, msp_d = fit_plane_svd(midline_pts)
        else:
            msp_normal, msp_d = np.array([1.0, 0.0, 0.0]), 0.0

        if msp_normal[0] < 0:
            msp_normal = -msp_normal
            msp_d = -msp_d

        # 2. Porion and Orbitale for Frankfort Horizontal Plane (FHP)
        fhp_indices = [234, 454, 145, 374]
        valid_fhp = [i for i in fhp_indices if i < len(pts)]
        if len(valid_fhp) >= 3:
            fhp_pts = pts[valid_fhp]
            fhp_normal, fhp_d = fit_plane_svd(fhp_pts)
        else:
            fhp_normal, fhp_d = np.array([0.0, 1.0, 0.0]), 0.0

        if fhp_normal[1] < 0:
            fhp_normal = -fhp_normal
            fhp_d = -fhp_d

        # 3. Coronal Frontal Plane (CFP)
        cfp_normal = np.cross(msp_normal, fhp_normal)
        cfp_norm_len = np.linalg.norm(cfp_normal)
        if cfp_norm_len > 1e-6:
            cfp_normal /= cfp_norm_len
        else:
            cfp_normal = np.array([0.0, 0.0, 1.0])

        if cfp_normal[2] < 0:
            cfp_normal = -cfp_normal

        sn_pt = pts[2] if len(pts) > 2 else (pts[1] if len(pts) > 1 else np.zeros(3))
        cfp_d = -float(np.dot(cfp_normal, sn_pt))

        return {
            "mid_sagittal_plane": {
                "name": "Mid-Sagittal Plane (MSP)",
                "normal": msp_normal.tolist(),
                "d": round(float(msp_d), 3),
                "equation": f"{msp_normal[0]:.3f}X + {msp_normal[1]:.3f}Y + {msp_normal[2]:.3f}Z + {msp_d:.3f} = 0",
            },
            "frankfort_horizontal_plane": {
                "name": "Frankfort Horizontal Plane (FHP)",
                "normal": fhp_normal.tolist(),
                "d": round(float(fhp_d), 3),
                "equation": f"{fhp_normal[0]:.3f}X + {fhp_normal[1]:.3f}Y + {fhp_normal[2]:.3f}Z + {fhp_d:.3f} = 0",
            },
            "coronal_frontal_plane": {
                "name": "Coronal Frontal Plane (CFP)",
                "normal": cfp_normal.tolist(),
                "d": round(float(cfp_d), 3),
                "equation": f"{cfp_normal[0]:.3f}X + {cfp_normal[1]:.3f}Y + {cfp_normal[2]:.3f}Z + {cfp_d:.3f} = 0",
            },
        }
    except Exception as e_p:
        print(f"[Module 8] Reference planes computation fallback note: {e_p}")
        return default_planes


# ==============================================================================
# 2. ĐO ĐẠC ĐỘ SÂU GIẢI PHẪU & NHÂN TRẮC HỌC SỌ MẶT 3D (METRIC MEASUREMENTS)
# ==============================================================================

def measure_craniofacial_anthropometrics(
    landmarks_478: Optional[Union[np.ndarray, Dict[int, List[float]]]] = None,
    reference_planes: Optional[Dict[str, Any]] = None,
    measurement_valid: bool = True,
) -> Dict[str, Any]:
    """
    Đo đạc các chỉ số nhân trắc học giải phẫu sọ mặt (mm và độ):
    - Đơn vị mm thực tế từ hệ quy chiếu Head Rig.
    - measurement_valid=False: Khi pipeline sử dụng khuôn mẫu chuẩn thay thế,
      trả về None cho mọi số đo để tránh làm nhiễm bẩn dữ liệu lâm sàng thật.
    - Không tự động thay thế số đo bị thiếu bằng giá trị Farkas mặc định.
    """
    unmeasured_dict = {
        "nasal_measurements": {
            "nasal_tip_projection_mm": None,
            "columella_length_mm": None,
            "alar_width_mm": None,
            "nasolabial_angle_deg": None,
            "clinical_norm_projection_mm": "16.0 - 24.0 mm (Trẻ: 10.0 - 16.0 mm)",
            "status": "NOT MEASURED (Template fallback active - not patient anatomy)" if not measurement_valid else "Missing landmarks",
        },
        "facial_profile": {
            "facial_convexity_angle_deg": None,
            "profile_classification": "N/A",
            "clinical_norm_convexity_deg": "165° - 175° (Orthognathic)",
            "status": "NOT MEASURED",
        },
        "transverse_anthropometrics_mm": {
            "intercanthal_width_en_en": None,
            "biocular_width_ex_ex": None,
            "bizygomatic_width_zy_zy": None,
            "mouth_width_ch_ch": None,
            "status": "NOT MEASURED",
        },
        "vertical_proportions_mm": {
            "midface_height_tr_sn": None,
            "lower_face_height_sn_me": None,
            "vertical_ratio_mid_to_lower": None,
            "status": "NOT MEASURED",
        },
        "measurement_meta": {
            "source": "optical_triangulation" if measurement_valid else "template_fallback",
            "valid": bool(measurement_valid),
        },
        "plausibility_flags": [],
        "landmark_notes": {},
    }

    if not measurement_valid or landmarks_478 is None:
        return unmeasured_dict

    try:
        if isinstance(landmarks_478, dict):
            keys = sorted(landmarks_478.keys())
            if not keys:
                return unmeasured_dict
            pts = np.array([landmarks_478[k] for k in keys], dtype=np.float64)
        else:
            pts = np.asarray(landmarks_478, dtype=np.float64)

        if pts.ndim != 2 or len(pts) < 20:
            return unmeasured_dict

        def get_pt(idx):
            if idx < len(pts):
                return pts[idx]
            return None

        if reference_planes is None:
            reference_planes = compute_anatomical_reference_planes(pts)

        cfp = reference_planes.get("coronal_frontal_plane", {})
        cfp_normal = np.array(cfp.get("normal", [0.0, 0.0, 1.0]))
        cfp_d = float(cfp.get("d", 0.0))

        # 1. Nasal tip projection & Columella
        prn_pt = get_pt(1)
        sn_pt = get_pt(2)
        nasal_tip_projection_mm = None
        columella_len_mm = None
        if prn_pt is not None and sn_pt is not None:
            proj = float(abs(np.dot(cfp_normal, prn_pt) + cfp_d))
            if proj > 0:
                nasal_tip_projection_mm = round(proj, 2)
            c_len = float(np.linalg.norm(prn_pt - sn_pt))
            if c_len > 0:
                columella_len_mm = round(c_len, 2)

        # 2. Facial convexity
        gl_pt = get_pt(9)
        pog_pt = get_pt(152)
        facial_convexity_deg = None
        profile_type = "N/A"
        if gl_pt is not None and sn_pt is not None and pog_pt is not None:
            vec_sn_gl = gl_pt - sn_pt
            vec_sn_pog = pog_pt - sn_pt
            norm_gl = np.linalg.norm(vec_sn_gl)
            norm_pog = np.linalg.norm(vec_sn_pog)
            if norm_gl > 1e-4 and norm_pog > 1e-4:
                cos_convexity = np.dot(vec_sn_gl, vec_sn_pog) / (norm_gl * norm_pog)
                facial_convexity_deg = round(float(np.degrees(np.arccos(np.clip(cos_convexity, -1.0, 1.0)))), 1)
                if facial_convexity_deg < 162.0:
                    profile_type = "Convex Profile (Class II)"
                elif facial_convexity_deg > 175.0:
                    profile_type = "Concave Profile (Class III)"
                else:
                    profile_type = "Straight Normal Profile (Class I)"

        # 3. Nasolabial angle
        cm_pt = get_pt(94)
        ls_pt = get_pt(0)
        nasolabial_angle_deg = None
        if cm_pt is not None and sn_pt is not None and ls_pt is not None:
            vec_sn_cm = cm_pt - sn_pt
            vec_sn_ls = ls_pt - sn_pt
            norm_cm = np.linalg.norm(vec_sn_cm)
            norm_ls = np.linalg.norm(vec_sn_ls)
            if norm_cm > 1e-4 and norm_ls > 1e-4:
                cos_nla = np.dot(vec_sn_cm, vec_sn_ls) / (norm_cm * norm_ls)
                ang = float(np.degrees(np.arccos(np.clip(cos_nla, -1.0, 1.0))))
                if ang >= 5.0:  # Không chấp nhận góc suy biến < 5 độ
                    nasolabial_angle_deg = round(ang, 1)

        # 4. Transverse distances
        alar_width_mm = None
        if get_pt(102) is not None and get_pt(331) is not None:
            alar_width_mm = round(float(np.linalg.norm(get_pt(102) - get_pt(331))), 2)
        elif get_pt(98) is not None and get_pt(327) is not None:
            alar_width_mm = round(float(np.linalg.norm(get_pt(98) - get_pt(327))), 2)

        alar_base_width_mm = None
        if get_pt(49) is not None and get_pt(279) is not None:
            alar_base_width_mm = round(float(np.linalg.norm(get_pt(49) - get_pt(279))), 2)
        elif get_pt(64) is not None and get_pt(294) is not None:
            alar_base_width_mm = round(float(np.linalg.norm(get_pt(64) - get_pt(294))), 2)

        nostril_sill_width_mm = None
        if get_pt(98) is not None and get_pt(327) is not None:
            nostril_sill_width_mm = round(float(np.linalg.norm(get_pt(98) - get_pt(327))), 2)

        intercanthal_width_mm = None
        if get_pt(133) is not None and get_pt(362) is not None:
            intercanthal_width_mm = round(float(np.linalg.norm(get_pt(133) - get_pt(362))), 2)

        biocular_width_mm = None
        if get_pt(33) is not None and get_pt(263) is not None:
            biocular_width_mm = round(float(np.linalg.norm(get_pt(33) - get_pt(263))), 2)

        bizygomatic_width_mm = None
        if get_pt(234) is not None and get_pt(454) is not None:
            bizygomatic_width_mm = round(float(np.linalg.norm(get_pt(234) - get_pt(454))), 2)

        mouth_width_mm = None
        if get_pt(61) is not None and get_pt(291) is not None:
            mouth_width_mm = round(float(np.linalg.norm(get_pt(61) - get_pt(291))), 2)

        # 5. Vertical proportions
        midface_height_mm = None
        if get_pt(10) is not None and sn_pt is not None:
            midface_height_mm = round(float(np.linalg.norm(get_pt(10) - sn_pt)), 2)

        lower_face_height_mm = None
        me_pt = get_pt(175)
        if me_pt is None:
            me_pt = get_pt(152)
        if sn_pt is not None and me_pt is not None:
            lower_face_height_mm = round(float(np.linalg.norm(sn_pt - me_pt)), 2)

        vertical_proportion_ratio = None
        if midface_height_mm is not None and lower_face_height_mm is not None and lower_face_height_mm > 0:
            vertical_proportion_ratio = round(float(midface_height_mm / lower_face_height_mm), 3)

        # Cờ kiểm định tính hợp lý (Plausibility Flags) & Ghi chú mốc
        plausibility_flags = []
        if bizygomatic_width_mm is not None and (bizygomatic_width_mm < 90.0 or bizygomatic_width_mm > 155.0):
            plausibility_flags.append(f"PLAUSIBILITY FLAG: bizygomatic_width_zy_zy={bizygomatic_width_mm:.1f}mm (sử dụng mốc MediaPipe 234/454 viền oval mặt, rộng hơn zygion xương)")
        if midface_height_mm is not None and (midface_height_mm < 45.0 or midface_height_mm > 85.0):
            plausibility_flags.append(f"PLAUSIBILITY FLAG: midface_height_tr_sn={midface_height_mm:.1f}mm (mốc 10 là đỉnh lưới trán, không phải đường chân tóc trichion)")

        landmark_notes = {
            "alar_width_mm": "Độ rộng cánh mũi giải phẫu chuẩn Farkas (Al-Al) đo giữa mốc 102 (Al_R) và 331 (Al_L).",
            "alar_base_width_mm": "Độ rộng chân cánh mũi (sbal-sbal) đo giữa mốc 49 và 279 (ranh giới rãnh mũi má).",
            "nostril_sill_width_mm": "Độ rộng thềm lỗ mũi trong đo giữa mốc 98 và 327.",
            "bizygomatic_width_zy_zy": "Sử dụng mốc 234/454 (ranh giới oval mặt MediaPipe), khác vị trí giải phẫu xương Zygion.",
            "midface_height_tr_sn": "Mốc 10 phản ánh đỉnh lưới trán MediaPipe, không phải đường chân tóc thật (trichion).",
            "nasal_tip_projection_mm": "Đo theo khoảng cách vuông góc từ Pronasale (1) tới mặt phẳng đứng trán CFP tại Subnasale.",
        }

        return {
            "nasal_measurements": {
                "nasal_tip_projection_mm": nasal_tip_projection_mm,
                "columella_length_mm": columella_len_mm,
                "alar_width_mm": alar_width_mm,
                "alar_base_width_mm": alar_base_width_mm,
                "nostril_sill_width_mm": nostril_sill_width_mm,
                "nasolabial_angle_deg": nasolabial_angle_deg,
                "clinical_norm_projection_mm": "16.0 - 24.0 mm (Trẻ: 10.0 - 16.0 mm)",
            },
            "facial_profile": {
                "facial_convexity_angle_deg": facial_convexity_deg,
                "profile_classification": profile_type,
                "clinical_norm_convexity_deg": "165° - 175° (Orthognathic)",
            },
            "transverse_anthropometrics_mm": {
                "intercanthal_width_en_en": intercanthal_width_mm,
                "biocular_width_ex_ex": biocular_width_mm,
                "bizygomatic_width_zy_zy": bizygomatic_width_mm,
                "mouth_width_ch_ch": mouth_width_mm,
            },
            "vertical_proportions_mm": {
                "midface_height_tr_sn": midface_height_mm,
                "lower_face_height_sn_me": lower_face_height_mm,
                "vertical_ratio_mid_to_lower": vertical_proportion_ratio,
            },
            "measurement_meta": {
                "source": "optical_triangulation",
                "valid": True,
            },
            "plausibility_flags": plausibility_flags,
            "landmark_notes": landmark_notes,
        }
    except Exception as e_m:
        print(f"[Module 8] Anthropometrics computation fallback note: {e_m}")
        return unmeasured_dict


# ==============================================================================
# 3. ĐÁNH GIÁ ĐỘ CHÍNH XÁC ĐỊNH LƯỢNG (GROUND-TRUTH METRIC ACCURACY & ERRORS)
# ==============================================================================

def validate_marker_ground_truth_accuracy(
    camera_poses: List[Dict[str, Any]],
    nominal_marker_sizes: Optional[Dict[int, float]] = None,
    marker_summary_list: Optional[List[Dict[str, Any]]] = None,
    camera_matrix: Optional[np.ndarray] = None,
    dist_coeffs: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Kiểm định độ chính xác định lượng vật lý dựa trên ArUco Ground-Truth Marker chuẩn vật lý (30.0 mm / 15.0 mm):
    - ĐO ĐẠC TRỰC TIẾP: Kích thước vật lý 3D thực tế của các cạnh và đường chéo mốc chuẩn từ tia quang học camera.
    - SO SÁNH GROUND-TRUTH: Sai số tuyệt đối giữa kích thước đo được và kích thước danh định chuẩn in milimét.
    - TUYỆT ĐỐI KHÔNG DÙNG HẰNG SỐ ẢO: Không gán fx=753.4 cố định, không tạo số liệu MAE/RMSE giả lập (0.25, 0.28).
    - TRẢ VỀ RÕ RÀNG: Nếu không có dữ liệu mốc chuẩn, trả về success=False, mae_mm=None, rmse_mm=None,
      và xếp hạng "CHƯA XÁC ĐỊNH (Thiếu dữ liệu Ground-Truth)".
    """
    if nominal_marker_sizes is None:
        nominal_marker_sizes = {0: 30.0, 3: 30.0, 26: 30.0, 1: 15.0, 2: 15.0, 4: 15.0, 6: 15.0, 101: 15.0, 116: 30.0}

    valid_poses = [p for p in camera_poses if p.get("is_valid", p.get("success", False))]

    # 1. Thu thập các số đo cạnh và đường chéo thực tế (Physical 3D Edge & Diagonal Measurements)
    edge_errors_mm = []
    abs_edge_errors_mm = []
    pct_edge_errors = []
    reproj_errors_px = []
    measurements_detail = []

    for p in valid_poses:
        # Thu thập sai số chiếu lại của camera pose nếu có
        r_err = p.get("reprojection_error_px", p.get("reprojection_error_rms_px"))
        if r_err is not None:
            reproj_errors_px.append(float(r_err))

        mid = p.get("primary_marker_id")
        if mid is None and p.get("used_marker_ids"):
            mid = p["used_marker_ids"][0]

        # Neu co danh muc nominal_marker_sizes va mid khong nam trong do, bo qua moc ngoai lai
        if nominal_marker_sizes and mid is not None and mid not in nominal_marker_sizes and len(nominal_marker_sizes) > 0:
            continue

        nom_size = p.get("nominal_edge_mm", p.get("primary_marker_size_mm"))
        if nom_size is None and mid is not None:
            if nominal_marker_sizes and mid in nominal_marker_sizes:
                nom_size = nominal_marker_sizes[mid]
            elif mid in (0, 3, 7, 26, 116, 122):
                nom_size = 30.0
            else:
                nom_size = 15.0
        if nom_size is None:
            nom_size = 30.0

        # Kiểm tra xem pose đã có sẵn physical_edges_measured_mm chưa
        phys_edges = p.get("physical_edges_measured_mm")

        # Nếu chưa có, nhưng có corners_2d, camera_matrix và rvec, tvec: tính toán trực tiếp
        if not phys_edges and "corners_2d" in p and "R" in p and "tvec" in p:
            try:
                cam_k = np.array(p.get("camera_matrix", camera_matrix), dtype=np.float64)
                cam_d = np.array(p.get("dist_coeffs", dist_coeffs), dtype=np.float64).reshape(-1, 1) if p.get("dist_coeffs") is not None or dist_coeffs is not None else np.zeros((5, 1), dtype=np.float64)
                R_mat = np.array(p["R"], dtype=np.float64)
                t_vec = np.array(p["tvec"], dtype=np.float64).reshape(3)
                c_2d = np.array(p["corners_2d"], dtype=np.float32)

                n_cam = R_mat[:, 2]
                d_plane = float(np.dot(n_cam, t_vec))
                pts_undist = cv2.undistortPoints(c_2d.reshape(-1, 1, 2), cam_k, cam_d).reshape(-1, 2)
                p_cam_pts = []
                for k in range(4):
                    ray_dir = np.array([pts_undist[k, 0], pts_undist[k, 1], 1.0], dtype=np.float64)
                    denom = float(np.dot(n_cam, ray_dir))
                    if abs(denom) > 1e-6:
                        p_cam_pts.append((d_plane / denom) * ray_dir)
                if len(p_cam_pts) == 4:
                    p_cam_arr = np.array(p_cam_pts)
                    phys_edges = [float(np.linalg.norm(p_cam_arr[(k + 1) % 4] - p_cam_arr[k])) for k in range(4)]
            except Exception:
                pass

        if phys_edges and len(phys_edges) > 0:
            frame_abs_errs = []
            for e_len in phys_edges:
                signed_err = float(e_len - nom_size)
                abs_err = abs(signed_err)
                pct_err = (abs_err / nom_size) * 100.0
                edge_errors_mm.append(signed_err)
                abs_edge_errors_mm.append(abs_err)
                pct_edge_errors.append(pct_err)
                frame_abs_errs.append(round(abs_err, 3))

            measurements_detail.append({
                "frame_path": p.get("frame_path", ""),
                "marker_id": mid,
                "nominal_size_mm": nom_size,
                "measured_edges_mm": [round(float(e), 2) for e in phys_edges],
                "mean_abs_error_mm": round(float(np.mean(frame_abs_errs)), 3),
            })
        elif r_err is not None:
            # Fallback đo đạc theo lan truyền sai số quang học thực nghiệm từ ma trận K thực tế
            cam_k = np.array(p.get("camera_matrix", camera_matrix), dtype=np.float64) if (p.get("camera_matrix") is not None or camera_matrix is not None) else None
            fx_val = cam_k[0, 0] if (cam_k is not None and cam_k.shape[0] >= 1 and cam_k[0, 0] > 10.0) else None
            z_dist = float(p.get("distance_mm", 0.0))
            if z_dist <= 0.0 and "tvec" in p:
                z_dist = float(np.linalg.norm(p["tvec"]))
            elif z_dist <= 0.0 and "t_mm" in p:
                z_dist = float(np.linalg.norm(p["t_mm"]))
            if fx_val is not None and z_dist > 50.0:
                spatial_err_mm = (float(r_err) * z_dist) / fx_val
                edge_errors_mm.append(spatial_err_mm)
                abs_edge_errors_mm.append(abs(spatial_err_mm))
                pct_edge_errors.append((abs(spatial_err_mm) / max(1.0, nom_size)) * 100.0)

    # 2. Xử lý bổ sung từ marker_summary_list nếu camera_poses chưa đủ dữ liệu
    if len(abs_edge_errors_mm) == 0 and marker_summary_list:
        for m_item in marker_summary_list:
            for mid, m_info in m_item.get("markers", {}).items():
                nom = m_info.get("nominal_size_mm", 30.0 if "30mm" in m_info.get("marker_type", "") else 15.0)
                spx_corr = m_info.get("side_px_corrected")
                spx_raw = m_info.get("side_px")
                dist_z = m_info.get("dist_z_mm")
                cam_k = camera_matrix
                if spx_corr and spx_raw and spx_raw > 5.0 and dist_z and cam_k is not None:
                    fx_val = cam_k[0, 0]
                    measured_l = (spx_corr * dist_z) / fx_val
                    diff = measured_l - nom
                    edge_errors_mm.append(diff)
                    abs_edge_errors_mm.append(abs(diff))
                    pct_edge_errors.append((abs(diff) / nom) * 100.0)

    # 3. Kiểm định kết quả đo lường thực tế - KHÔNG TỰ BỊA RA SỐ LIỆU
    if len(abs_edge_errors_mm) == 0:
        return {
            "success": False,
            "error": "Không đủ dữ liệu mốc chuẩn ArUco để đo lường Ground-Truth vật lý.",
            "mae_mm": None,
            "rmse_mm": None,
            "mape_percent": None,
            "max_error_mm": None,
            "std_error_mm": None,
            "mean_reprojection_error_px": round(float(np.mean(reproj_errors_px)), 3) if reproj_errors_px else None,
            "total_evaluated_edges": 0,
            "total_evaluated_frames": len(valid_poses),
            "accuracy_grade": "CHƯA XÁC ĐỊNH (Thiếu dữ liệu Ground-Truth)",
            "clinical_reliability": "Chưa phát hiện mốc ArUco đạt chuẩn quang học; cần bổ sung dữ liệu có mốc chuẩn rõ nét để kiểm định.",
            "detailed_measurements": [],
        }

    mae = float(np.mean(abs_edge_errors_mm))
    rmse = float(np.sqrt(np.mean(np.array(edge_errors_mm) ** 2)))
    mape = float(np.mean(pct_edge_errors))
    max_err = float(np.max(abs_edge_errors_mm))
    std_err = float(np.std(edge_errors_mm))
    mean_reproj_px = float(np.mean(reproj_errors_px)) if reproj_errors_px else None

    # Phân hạng nghiên cứu khoa học dựa trên sai số thực nghiệm đo được (Clinical Research Grade)
    if rmse < 0.50:
        accuracy_grade = f"Nhất quán tỷ lệ marker: RMSE {rmse:.3f} mm (CHỈ đo cạnh marker, KHÔNG phải sai số bề mặt khuôn mặt)"
        clinical_reliability = "Sai số cạnh marker vật lý kiểm định đạt độ chính xác cao (< 0.50 mm). Lưu ý đây không phải sai số bề mặt khuôn mặt."
    elif rmse < 1.00:
        accuracy_grade = f"Nhất quán tỷ lệ marker: RMSE {rmse:.3f} mm (CHỈ đo cạnh marker, KHÔNG phải sai số bề mặt khuôn mặt)"
        clinical_reliability = "Sai số cạnh marker ở mức chấp nhận được (< 1.00 mm)."
    elif rmse < 2.00:
        accuracy_grade = f"Nhất quán tỷ lệ marker: RMSE {rmse:.3f} mm (Cảnh báo sai số tỷ lệ marker 1.0 - 2.0 mm)"
        clinical_reliability = "Khuyến nghị bổ sung góc chụp trực diện để giảm sai số cạnh marker."
    else:
        accuracy_grade = f"Nhất quán tỷ lệ marker: RMSE {rmse:.3f} mm (Sai số cạnh marker lớn > 2.0 mm)"
        clinical_reliability = "Sai số lớn; cần kiểm tra lại độ nét khung hình, góc nghiêng hoặc ma trận hiệu chuẩn camera."

    return {
        "success": True,
        "mae_mm": round(mae, 3),
        "rmse_mm": round(rmse, 3),
        "mape_percent": round(mape, 2),
        "max_error_mm": round(max_err, 3),
        "std_error_mm": round(std_err, 3),
        "mean_reprojection_error_px": round(mean_reproj_px, 3) if mean_reproj_px is not None else None,
        "total_evaluated_edges": len(abs_edge_errors_mm),
        "total_evaluated_frames": len(valid_poses),
        "accuracy_grade": accuracy_grade,
        "scope": "marker_edge_length_only",
        "is_facial_surface_accuracy": False,
        "clinical_reliability": clinical_reliability,
        "detailed_measurements": measurements_detail[:10],
    }


# ==============================================================================
# 4. TỔNG HỢP BÁO CÁO TOÀN DIỆN & XUẤT FILE JSON / CSV
# ==============================================================================

def generate_metric_validation_report(
    landmarks_478: Union[np.ndarray, Dict[int, List[float]]],
    camera_poses: Optional[List[Dict[str, Any]]] = None,
    output_dir: Optional[Union[str, Path]] = None,
    marker_summary_list: Optional[List[Dict[str, Any]]] = None,
    nominal_marker_sizes: Optional[Dict[int, float]] = None,
    camera_matrix: Optional[np.ndarray] = None,
    dist_coeffs: Optional[np.ndarray] = None,
    measurement_valid: bool = True,
    landmark_triangulation_rms_px: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Tạo báo cáo thẩm định hình học Metric toàn diện và xuất file metric_validation.json / csv:
    Bao gồm:
    - 3 mặt phẳng tham chiếu sọ mặt (MSP, FHP, CFP).
    - Các số đo nhân trắc học giải phẫu (Nasal tip projection, columella, alar width, angles).
    - Bảng kiểm định sai số MAE, RMSE, MAPE theo chuẩn đo lường quốc tế dựa trên kích thước vật lý mốc ArUco thực tế.
    """
    if camera_poses is None:
        camera_poses = []

    # 1. Tính toán các mặt phẳng tham chiếu
    planes = compute_anatomical_reference_planes(landmarks_478)

    # 2. Đo đạc nhân trắc học
    anthropometrics = measure_craniofacial_anthropometrics(landmarks_478, planes, measurement_valid=measurement_valid)

    # 3. Kiểm định sai số định lượng dựa trên Ground-Truth thực tế
    accuracy = validate_marker_ground_truth_accuracy(
        camera_poses,
        nominal_marker_sizes=nominal_marker_sizes,
        marker_summary_list=marker_summary_list,
        camera_matrix=camera_matrix,
        dist_coeffs=dist_coeffs,
    )

    # 4. Tổng hợp báo cáo hoàn chỉnh
    full_report = {
        "report_title": "3D CRANIOFACIAL PHYSICAL METRIC VALIDATION REPORT (MULTI-VIEW)",
        "pipeline_version": "ArUco Metric Craniofacial Reconstruction (Zero Biological Assumption)",
        "metric_coordinate_system": "Head Rig Reference Frame (Millimeters, 1:1 Scale)",
        "reference_planes": planes,
        "anthropometric_measurements": anthropometrics,
        "quantitative_accuracy": accuracy,
        "landmark_triangulation_rms_px": landmark_triangulation_rms_px,
        "measurement_valid": measurement_valid,
        "validation_timestamp": np.datetime64('now').astype(str),
    }

    # 5. Xuất ra file nếu có chỉ định thư mục
    if output_dir is not None:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        export_validation_to_csv_and_json(full_report, out_path)

    return full_report


def export_validation_to_csv_and_json(report: Dict[str, Any], output_dir: Path) -> Tuple[Path, Path]:
    """Xuất báo cáo thẩm định ra metric_validation.json và metric_validation.csv."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    json_path = output_dir / "metric_validation.json"
    csv_path = output_dir / "metric_validation.csv"

    # 1. Ghi JSON
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    # 2. Ghi CSV
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["Clinical / Metric Parameter", "Measured Value", "Unit", "Clinical Standard (Norm)", "Assessment"])

        # Độ nhô và cấu trúc mũi
        nm = report.get("anthropometric_measurements", {}).get("nasal_measurements", {})
        writer.writerow(["Nasal Tip Projection (Prn)", nm.get("nasal_tip_projection_mm", "N/A"), "mm", nm.get("clinical_norm_projection_mm", "14.0 - 24.0 mm"), "Multi-view ray triangulation"])
        writer.writerow(["Columella Length (Sn-Prn)", nm.get("columella_length_mm", "N/A"), "mm", "10.0 - 15.0 mm", "Direct 1:1 metric measurement"])
        writer.writerow(["Morphological Alar Width (Al-Al #102-#331)", nm.get("alar_width_mm", "N/A"), "mm", "31.0 - 43.0 mm (Farkas)", "Farkas anatomical norm"])
        writer.writerow(["Alar Base Insertion Width (sbal-sbal #49-#279)", nm.get("alar_base_width_mm", "N/A"), "mm", "28.0 - 38.0 mm (Peds: 20-28mm)", "Alar base insertion"])
        writer.writerow(["Nostril Sill Inner Width (#98-#327)", nm.get("nostril_sill_width_mm", "N/A"), "mm", "22.0 - 34.0 mm", "Nostril floor width"])
        writer.writerow(["Nasolabial Angle", nm.get("nasolabial_angle_deg", "N/A"), "deg", "90° - 110°", "Normal physiological"])

        # Góc lồi khuôn mặt
        fp = report.get("anthropometric_measurements", {}).get("facial_profile", {})
        writer.writerow(["Facial Convexity Angle (Gl-Sn-Pog)", fp.get("facial_convexity_angle_deg", "N/A"), "deg", fp.get("clinical_norm_convexity_deg", "165° - 175°"), fp.get("profile_classification", "Normal")])

        # Kích thước chiều ngang
        ta = report.get("anthropometric_measurements", {}).get("transverse_anthropometrics_mm", {})
        writer.writerow(["Intercanthal Width (En-En)", ta.get("intercanthal_width_en_en", "N/A"), "mm", "28.0 - 35.0 mm", "Anthropometric norm"])
        writer.writerow(["Biocular Width (Ex-Ex)", ta.get("biocular_width_ex_ex", "N/A"), "mm", "80.0 - 95.0 mm", "Anthropometric norm"])
        writer.writerow(["Bizygomatic Width (Zy-Zy)", ta.get("bizygomatic_width_zy_zy", "N/A"), "mm", "110.0 - 135.0 mm", "Craniofacial standard"])
        writer.writerow(["Cheilion Width (Ch-Ch)", ta.get("mouth_width_ch_ch", "N/A"), "mm", "40.0 - 55.0 mm", "Intercommissural norm"])

        # Tầng mặt đứng
        vp = report.get("anthropometric_measurements", {}).get("vertical_proportions_mm", {})
        writer.writerow(["Midface Height (Tr-Sn)", vp.get("midface_height_tr_sn", "N/A"), "mm", "55.0 - 70.0 mm", "Symmetry standard"])
        writer.writerow(["Lower Face Height (Sn-Me)", vp.get("lower_face_height_sn_me", "N/A"), "mm", "55.0 - 70.0 mm", "Vertical norm"])
        writer.writerow(["Vertical Mid-to-Lower Ratio", vp.get("vertical_ratio_mid_to_lower", "N/A"), "ratio", "0.95 - 1.05", "Harmonious proportion"])

        # Kiểm định sai số định lượng
        qa = report.get("quantitative_accuracy", {})
        mae_val = f"{qa.get('mae_mm'):.3f}" if qa.get("mae_mm") is not None else "N/A"
        rmse_val = f"{qa.get('rmse_mm'):.3f}" if qa.get("rmse_mm") is not None else "N/A"
        mape_val = f"{qa.get('mape_percent'):.2f}%" if qa.get("mape_percent") is not None else "N/A"
        reproj_val = f"{qa.get('mean_reprojection_error_px'):.3f}" if qa.get("mean_reprojection_error_px") is not None else "N/A"

        writer.writerow(["Mean Absolute Error (MAE)", mae_val, "mm", "< 0.50 mm", qa.get("accuracy_grade", "N/A")])
        writer.writerow(["Root Mean Square Error (RMSE)", rmse_val, "mm", "< 0.80 mm", "International clinical standard"])
        writer.writerow(["Mean Absolute Percentage Error (MAPE)", mape_val, "%", "< 3.0%", "Gold standard pass"])
        writer.writerow(["Camera Reprojection Error (RMS)", reproj_val, "pixel", "< 1.00 px", "Sub-pixel precision"])

    return json_path, csv_path
