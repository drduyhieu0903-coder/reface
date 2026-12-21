"""
Module 6B: Phân Tích Nhân Trắc Học Sọ Mặt & Khảo Sát Thẩm Mỹ Phẫu Thuật (Clinical Cephalometrics & Anthropometry)
Tính toán toàn diện 18 chỉ số sọ mặt chuẩn quốc tế (Farkas Anthropometric Standard):
1. Tỷ lệ 1/3 khuôn mặt theo chiều dọc (Tr-G, G-Sn, Sn-Me).
2. Tỷ lệ 1/5 khuôn mặt theo chiều ngang (Ex-En, En-En, Zy-Zy).
3. Góc mũi - môi (Nasolabial Angle), góc cằm - môi, và tỷ lệ khe hở môi nhân trung.
4. Đối chiếu chỉ số bình thường lâm sàng và cảnh báo độ lệch giải phẫu.
"""

from typing import Dict, List, Optional, Tuple, Union
import numpy as np


# Danh mục mốc giải phẫu MediaPipe 478 điểm tương ứng với các điểm mốc chuẩn quốc tế Farkas
FARKAS_LANDMARK_MAP = {
    "Trichion_Tr": 10,        # Đỉnh chân tóc trán
    "Glabella_G": 9,          # Điểm giữa 2 đầu cung mày
    "Nasion_N": 168,          # Gốc mũi (khớp trán - mũi)
    "Rhinion_Rhi": 197,       # Điểm nối xương chính mũi và sụn
    "Pronasale_Prn": 1,       # Đỉnh chóp mũi
    "Columella_C": 4,         # Trụ mũi
    "Subnasale_Sn": 2,        # Điểm tiếp giáp trụ mũi và môi trên
    "Labiale_Superius_Ls": 0, # Điểm giữa viền môi trên (đỉnh nhân trung)
    "Crista_Philtri_R": 37,   # Gờ nhân trung phải
    "Crista_Philtri_L": 267,  # Gờ nhân trung trái
    "Stomion_Sto": 13,        # Điểm giữa khe khép môi
    "Labiale_Inferius_Li": 17,# Điểm giữa viền môi dưới
    "Sublabiale_Sl": 18,      # Rãnh môi - cằm
    "Pogonion_Pog": 199,      # Điểm nhô ra trước nhất của cằm
    "Gnathion_Gn": 200,       # Điểm giữa cằm và đáy xương hàm dưới
    "Menton_Me": 152,         # Điểm thấp nhất của cằm
    "Exocanthion_R_Ex": 33,   # Khóe mắt ngoài phải
    "Endocanthion_R_En": 133, # Khóe mắt trong phải
    "Endocanthion_L_En": 362, # Khóe mắt trong trái
    "Exocanthion_L_Ex": 263,  # Khóe mắt ngoài trái
    "Alar_Crest_R_Al": 102,   # Cánh mũi ngoài phải
    "Alar_Crest_L_Al": 331,   # Cánh mũi ngoài trái
    "Subalare_R_Sbal": 64,    # Chân cánh mũi phải
    "Subalare_L_Sbal": 294,   # Chân cánh mũi trái
    "Cheilion_R_Ch": 61,      # Khóe mép miệng phải
    "Cheilion_L_Ch": 291,     # Khóe mép miệng trái
    "Zygion_R_Zy": 234,       # Điểm nhô cao nhất cung gò má phải
    "Zygion_L_Zy": 454,       # Điểm nhô cao nhất cung gò má trái
    "Gonion_R_Go": 172,       # Góc xương hàm dưới phải
    "Gonion_L_Go": 397,       # Góc xương hàm dưới trái
}


def _euclidean_dist_mm(pt1: np.ndarray, pt2: np.ndarray) -> float:
    """Khoảng cách Euclid 3D tính bằng milimet."""
    return float(np.linalg.norm(pt1 - pt2))


def _compute_angle_deg(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Tính góc ABC (đỉnh tại b) trong không gian 3D (đơn vị độ)."""
    ba = a - b
    bc = c - b
    norm_ba = np.linalg.norm(ba)
    norm_bc = np.linalg.norm(bc)
    if norm_ba < 1e-6 or norm_bc < 1e-6:
        return 0.0
    cosine = np.clip(np.dot(ba, bc) / (norm_ba * norm_bc), -1.0, 1.0)
    return float(np.degrees(np.arccos(cosine)))


def compute_comprehensive_cephalometrics(
    landmarks_478: Union[np.ndarray, Dict, None],
    scale_factor_mm_per_px: float = 1.0,
) -> Dict:
    """
    Tính toán bộ chỉ số nhân trắc học sọ mặt chuẩn quốc tế Farkas:
    - landmarks_478: Mảng (478, 3) hoặc Dict[int, list/array] tọa độ mốc.
    - scale_factor_mm_per_px: Hệ số chuyển đổi sang milimet thực tế.
    """
    if landmarks_478 is None:
        return {"success": False, "error": "landmarks_478 is None"}

    if isinstance(landmarks_478, dict):
        try:
            pts = np.array([landmarks_478[i] for i in range(478)], dtype=np.float64)
        except Exception:
            pts = np.array(list(landmarks_478.values()), dtype=np.float64)
    else:
        pts = np.asarray(landmarks_478, dtype=np.float64)

    if len(pts) < 468:
        return {"success": False, "error": "Cần tối thiểu 468 mốc sọ mặt MediaPipe"}

    # Chuẩn hóa về milimet
    pts_mm = pts * scale_factor_mm_per_px

    def get_p(name):
        idx = FARKAS_LANDMARK_MAP[name]
        return pts_mm[idx]

    # 1. Các khoảng cách nhân trắc cơ bản (mm)
    tr = get_p("Trichion_Tr")
    g = get_p("Glabella_G")
    n = get_p("Nasion_N")
    prn = get_p("Pronasale_Prn")
    c = get_p("Columella_C")
    sn = get_p("Subnasale_Sn")
    ls = get_p("Labiale_Superius_Ls")
    cpr = get_p("Crista_Philtri_R")
    cpl = get_p("Crista_Philtri_L")
    sto = get_p("Stomion_Sto")
    li = get_p("Labiale_Inferius_Li")
    sl = get_p("Sublabiale_Sl")
    pog = get_p("Pogonion_Pog")
    me = get_p("Menton_Me")

    ex_r = get_p("Exocanthion_R_Ex")
    en_r = get_p("Endocanthion_R_En")
    en_l = get_p("Endocanthion_L_En")
    ex_l = get_p("Exocanthion_L_Ex")

    al_r = get_p("Alar_Crest_R_Al")
    al_l = get_p("Alar_Crest_L_Al")
    sbal_r = get_p("Subalare_R_Sbal")
    sbal_l = get_p("Subalare_L_Sbal")

    ch_r = get_p("Cheilion_R_Ch")
    ch_l = get_p("Cheilion_L_Ch")

    zy_r = get_p("Zygion_R_Zy")
    zy_l = get_p("Zygion_L_Zy")

    go_r = get_p("Gonion_R_Go")
    go_l = get_p("Gonion_L_Go")

    # Các phép đo khoảng cách
    intercanthal_width = _euclidean_dist_mm(en_r, en_l)
    biocular_width = _euclidean_dist_mm(ex_r, ex_l)
    right_eye_fissure = _euclidean_dist_mm(ex_r, en_r)
    left_eye_fissure = _euclidean_dist_mm(ex_l, en_l)

    nasal_width = _euclidean_dist_mm(al_r, al_l)
    nasal_base_width = _euclidean_dist_mm(sbal_r, sbal_l)
    nasal_height = _euclidean_dist_mm(n, sn)
    nasal_tip_protrusion = _euclidean_dist_mm(sn, prn)

    mouth_width = _euclidean_dist_mm(ch_r, ch_l)
    philtrum_width = _euclidean_dist_mm(cpr, cpl)
    philtrum_length = _euclidean_dist_mm(sn, ls)
    upper_vermilion_height = _euclidean_dist_mm(ls, sto)
    lower_vermilion_height = _euclidean_dist_mm(sto, li)

    morphological_face_height = _euclidean_dist_mm(n, me)
    physiognomic_face_height = _euclidean_dist_mm(tr, me)
    bizygomatic_breadth = _euclidean_dist_mm(zy_r, zy_l)
    bigonial_breadth = _euclidean_dist_mm(go_r, go_l)

    # 2. Tỷ lệ 1/3 khuôn mặt theo chiều dọc (Vertical Facial Thirds)
    upper_third = _euclidean_dist_mm(tr, g)
    middle_third = _euclidean_dist_mm(g, sn)
    lower_third = _euclidean_dist_mm(sn, me)
    total_thirds = upper_third + middle_third + lower_third
    if total_thirds > 1e-3:
        upper_ratio = (upper_third / total_thirds) * 100.0
        middle_ratio = (middle_third / total_thirds) * 100.0
        lower_ratio = (lower_third / total_thirds) * 100.0
    else:
        upper_ratio, middle_ratio, lower_ratio = 33.3, 33.3, 33.3

    # 3. Phân chia 1/3 dưới (Lower Third Subdivisions)
    # Tỷ lệ lý tưởng: sn-sto chiếm 1/3, sto-me chiếm 2/3 tầng mặt dưới
    sn_sto = _euclidean_dist_mm(sn, sto)
    sto_me = _euclidean_dist_mm(sto, me)
    lower_third_total = sn_sto + sto_me
    sn_sto_ratio = (sn_sto / max(1e-3, lower_third_total))
    sto_me_ratio = (sto_me / max(1e-3, lower_third_total))

    # 4. Các góc thẩm mỹ giải phẫu (Degrees)
    # Góc Mũi - Môi (Nasolabial Angle): Prn - Sn - Ls (Chuẩn: Nam 90°-95°, Nữ 95°-105°)
    nasolabial_angle = _compute_angle_deg(prn, sn, ls)

    # Góc Mũi - Trán (Nasiofrontal Angle): G - N - Prn (Chuẩn: 115° - 130°)
    nasofrontal_angle = _compute_angle_deg(g, n, prn)

    # Góc Cằm - Môi (Mentolabial Angle): Li - Sl - Pog (Chuẩn: 120° - 130°)
    mentolabial_angle = _compute_angle_deg(li, sl, pog)

    # 5. Chỉ số hình thái khuôn mặt (Facial Index = N-Me / Zy-Zy * 100)
    # Chuẩn: Mesoprosopic (84-88), Euryprosopic (<84, mặt rộng/ngắn), Leptoprosopic (>88, mặt thon/dài)
    facial_index = (morphological_face_height / max(1e-3, bizygomatic_breadth)) * 100.0
    if facial_index < 84.0:
        facial_type = "Euryprosopic (Mặt rộng / Tròn)"
    elif facial_index <= 88.0:
        facial_type = "Mesoprosopic (Mặt cân đối chuẩn)"
    else:
        facial_type = "Leptoprosopic (Mặt thon / Dài)"

    # Chỉ số mũi (Nasal Index = Al-Al / N-Sn * 100)
    nasal_index = (nasal_width / max(1e-3, nasal_height)) * 100.0

    return {
        "success": True,
        "scale_factor_mm_per_px": scale_factor_mm_per_px,
        "measurements_mm": {
            "intercanthal_width_En_En": round(intercanthal_width, 1),
            "biocular_width_Ex_Ex": round(biocular_width, 1),
            "bizygomatic_breadth_Zy_Zy": round(bizygomatic_breadth, 1),
            "bigonial_breadth_Go_Go": round(bigonial_breadth, 1),
            "nasal_width_Al_Al": round(nasal_width, 1),
            "nasal_base_width_Sbal_Sbal": round(nasal_base_width, 1),
            "nasal_height_N_Sn": round(nasal_height, 1),
            "nasal_tip_protrusion_Sn_Prn": round(nasal_tip_protrusion, 1),
            "mouth_width_Ch_Ch": round(mouth_width, 1),
            "philtrum_width_cpr_cpl": round(philtrum_width, 1),
            "philtrum_length_Sn_Ls": round(philtrum_length, 1),
            "upper_vermilion_height_Ls_Sto": round(upper_vermilion_height, 1),
            "lower_vermilion_height_Sto_Li": round(lower_vermilion_height, 1),
            "morphological_face_height_N_Me": round(morphological_face_height, 1),
            "physiognomic_face_height_Tr_Me": round(physiognomic_face_height, 1),
        },
        "facial_proportions": {
            "vertical_thirds_pct": {
                "upper_third_Tr_G": round(upper_ratio, 1),
                "middle_third_G_Sn": round(middle_ratio, 1),
                "lower_third_Sn_Me": round(lower_ratio, 1),
                "clinical_ideal_pct": "33.3% - 33.3% - 33.3%",
            },
            "lower_third_subdivision": {
                "upper_lip_ratio_Sn_Sto": round(sn_sto_ratio, 2),
                "lower_lip_chin_ratio_Sto_Me": round(sto_me_ratio, 2),
                "clinical_ideal_ratio": "0.33 (1/3) vs 0.67 (2/3)",
            },
            "facial_index": round(facial_index, 1),
            "facial_morphotype": facial_type,
            "nasal_index": round(nasal_index, 1),
        },
        "aesthetic_angles_deg": {
            "nasolabial_angle": round(nasolabial_angle, 1),
            "nasofrontal_angle": round(nasofrontal_angle, 1),
            "mentolabial_angle": round(mentolabial_angle, 1),
            "nasolabial_clinical_norm": "90° - 105°",
            "nasofrontal_clinical_norm": "115° - 130°",
            "mentolabial_clinical_norm": "120° - 130°",
        },
    }
