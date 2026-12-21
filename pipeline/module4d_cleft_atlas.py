"""
Module 4D: Cleft Lip & Palate Anatomical Landmark Atlas & Morphometric VSP Standards
(Atlas Giải Phẫu Mốc Dị Tật Khe Hở Môi & Hệ Thống Đo Đạc Nhân Trắc Học Lâm Sàng Chuẩn Hóa ArUco PDF)

Tích hợp tiêu chuẩn quốc tế:
- Leslie G. Farkas Craniofacial Anthropometric Standard
- UPV Valencia Sensors 2024 (Smartphone Photogrammetry with ArUco Markers)
- Millard Rotation-Advancement & Fisher Anatomical Subunit VSP Planning
- ArUco A4 Dual-Anchor Ground Truth PDF Reference (30.0mm & 15.0mm)
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np

# =============================================================================
# 1. DANH MỤC 18 MỐC GIẢI PHẪU MŨI - MÔI KHE HỞ (CLEFT ORONASAL LANDMARKS)
# =============================================================================

CLEFT_LANDMARKS_DB: Dict[str, Dict[str, Any]] = {
    "Prn": {
        "symbol": "Prn",
        "name_en": "Pronasale",
        "name_vi": "Đỉnh chóp mũi",
        "mp_idx": 1,
        "region": "Mũi (Nose)",
        "color": "#ef4444",
        "desc": "Điểm nhô ra phía trước nhiều nhất của chóp mũi trong tư thế đầu tự nhiên (NHP).",
        "clinical_role": "Đo độ nhô chóp mũi (Nasal Tip Projection), góc mũi-môi (Nasolabial angle) và độ bẹp vòm sụn cánh mũi bên hở.",
    },
    "Sn": {
        "symbol": "Sn",
        "name_en": "Subnasale",
        "name_vi": "Chân trụ mũi",
        "mp_idx": 2,
        "region": "Mũi-Môi (Columella-Lip Junction)",
        "color": "#10b981",
        "desc": "Điểm giao nhau giữa bờ dưới của trụ mũi và phần da môi trên trên đường giữa sọ mặt.",
        "clinical_role": "Mốc gốc trung tâm xác định chiều cao tầng mặt dưới, gốc đo độ lệch trụ mũi và chiều dài nhân trung bên lành.",
    },
    "Cm": {
        "symbol": "Cm",
        "name_en": "Columella Crest / Apex",
        "name_vi": "Đỉnh trụ mũi",
        "mp_idx": 4,
        "region": "Mũi (Columella)",
        "color": "#f59e0b",
        "desc": "Điểm cao nhất trên gờ trụ mũi, ngay trước điểm chuyển tiếp vào đỉnh chóp mũi.",
        "clinical_role": "Xác định vector trục trụ mũi (Sn -> Cm) để đo góc vẹo lệch vách ngăn / trụ mũi sang bên lành.",
    },
    "c_R": {
        "symbol": "c (R)",
        "name_en": "Highest point of the columella (Right)",
        "name_vi": "Điểm cao nhất trụ mũi phải (ngang đỉnh lỗ mũi)",
        "mp_idx": 94,
        "region": "Trụ mũi (Columella)",
        "color": "#f59e0b",
        "desc": "The point of the columella that is level with the top of the right nostril (Farkas Figs 5-1 & 5-2).",
        "clinical_role": "Đo chiều cao vòm trụ mũi bên phải (c_R - Sn), phát hiện sụp vòm trụ mũi và biến dạng vòm cánh mũi bên khuyết hổng.",
    },
    "c_L": {
        "symbol": "c (L)",
        "name_en": "Highest point of the columella (Left)",
        "name_vi": "Điểm cao nhất trụ mũi trái (ngang đỉnh lỗ mũi)",
        "mp_idx": 324,
        "region": "Trụ mũi (Columella)",
        "color": "#f59e0b",
        "desc": "The point of the columella that is level with the top of the left nostril (Farkas Figs 5-1 & 5-2).",
        "clinical_role": "Mốc đối chứng chiều cao trụ mũi bên lành; so sánh c_R vs c_L để đánh giá độ nghiêng lệch đỉnh vòm lỗ mũi.",
    },
    "cphs_R": {
        "symbol": "cphs (R)",
        "name_en": "Crista philtri superior (Right)",
        "name_vi": "Đỉnh trên gờ nhân trung phải",
        "mp_idx": 39,
        "region": "Nhân trung (Philtral Column Superior)",
        "color": "#3b82f6",
        "desc": "Top of the right philtral column at the same horizontal line drawn through subnasale (sn) (Farkas Fig 5-1).",
        "clinical_role": "Mốc trên của cột nhân trung phải; đo chiều cao giải phẫu cột nhân trung (cphs_R -> cphi_R) và độ rộng nền nhân trung (cphs_R - cphs_L).",
    },
    "cphs_L": {
        "symbol": "cphs (L)",
        "name_en": "Crista philtri superior (Left)",
        "name_vi": "Đỉnh trên gờ nhân trung trái",
        "mp_idx": 269,
        "region": "Nhân trung (Philtral Column Superior)",
        "color": "#8b5cf6",
        "desc": "Top of the left philtral column at the same horizontal line drawn through subnasale (sn) (Farkas Fig 5-1).",
        "clinical_role": "Mốc trên của cột nhân trung trái bên lành; chuẩn giải phẫu xác định chiều cao nhân trung bình thường trong phẫu thuật Fisher/Mulliken.",
    },
    "cphi_R": {
        "symbol": "cphi (R)",
        "name_en": "Crista philtri inferior (Right / Cupid's bow peak)",
        "name_vi": "Đỉnh dưới gờ nhân trung phải (Đỉnh cung Cupid phải)",
        "mp_idx": 37,
        "region": "Môi trên (Cupid's Bow Peak)",
        "color": "#ef4444",
        "desc": "Analogous to the peak of Cupid's bow on the right side at the vermilion border (Farkas Fig 5-1).",
        "clinical_role": "Đỉnh cung Cupid bên phải. Trong khe hở một bên phải là điểm bờ trong khuyết hổng cần hạ vạt xoay xuống ngang bằng bên lành.",
    },
    "cphi_L": {
        "symbol": "cphi (L)",
        "name_en": "Crista philtri inferior (Left / Cupid's bow peak)",
        "name_vi": "Đỉnh dưới gờ nhân trung trái (Đỉnh cung Cupid trái)",
        "mp_idx": 267,
        "region": "Môi trên (Cupid's Bow Peak)",
        "color": "#8b5cf6",
        "desc": "Analogous to the peak of Cupid's bow on the left side at the vermilion border (Farkas Fig 5-1).",
        "clinical_role": "Đỉnh cung Cupid bên trái; chuẩn đối xứng độ cao cung Cupid và độ rộng khe hở (cphi_R - cphi_L).",
    },
    "Cph_R": {
        "symbol": "Cph_R",
        "name_en": "Crista Philtri Dextra (cphi_R)",
        "name_vi": "Đỉnh gờ nhân trung phải (cphi_R)",
        "mp_idx": 37,
        "region": "Môi trên (Upper Lip)",
        "color": "#3b82f6",
        "desc": "Đỉnh nhô lên của gờ nhân trung bên phải ngay tại đường ranh giới bờ môi đỏ (Vermilion border).",
        "clinical_role": "Đỉnh cung Cupid bên phải. Trong khe hở bên phải, đây là điểm mép trong của khe hở cần hạ xuống để cân bằng.",
    },
    "Cph_L": {
        "symbol": "Cph_L",
        "name_en": "Crista Philtri Sinistra (cphi_L)",
        "name_vi": "Đỉnh gờ nhân trung trái (cphi_L)",
        "mp_idx": 267,
        "region": "Môi trên (Upper Lip)",
        "color": "#8b5cf6",
        "desc": "Đỉnh nhô lên của gờ nhân trung bên trái ngay tại ranh giới bờ môi đỏ.",
        "clinical_role": "Đỉnh cung Cupid bên trái. Khoảng cách Cph_R - Cph_L xác định độ rộng đáy cung Cupid hoặc độ rộng khuyết hổng.",
    },
    "Ls": {
        "symbol": "Ls",
        "name_en": "Labiale Superius",
        "name_vi": "Điểm giữa viền môi trên",
        "mp_idx": 0,
        "region": "Môi trên (Cupid's Bow Midpoint)",
        "color": "#ec4899",
        "desc": "Điểm giữa đường ranh giới bờ môi đỏ trên đường dọc giữa mặt, là đáy trũng tự nhiên của cung Cupid.",
        "clinical_role": "Xác định độ cong tự nhiên của bờ môi trên và góc mũi-môi.",
    },
    "Sbal_R": {
        "symbol": "Sbal_R",
        "name_en": "Subalare Dextrum",
        "name_vi": "Chân cánh mũi phải",
        "mp_idx": 64,
        "region": "Cánh mũi (Alar Base)",
        "color": "#06b6d4",
        "desc": "Điểm thấp nhất nơi chân cánh mũi phải tiếp giáp với phần da môi trên / má.",
        "clinical_role": "Đo chiều cao nhân trung bên phải (Sbal_R - Cph_R) và độ rộng nền cánh mũi.",
    },
    "Sbal_L": {
        "symbol": "Sbal_L",
        "name_en": "Subalare Sinistrum",
        "name_vi": "Chân cánh mũi trái",
        "mp_idx": 294,
        "region": "Cánh mũi (Alar Base)",
        "color": "#06b6d4",
        "desc": "Điểm thấp nhất nơi chân cánh mũi trái tiếp giáp với phần da môi trên / má.",
        "clinical_role": "Đo chiều cao nhân trung bên trái (Sbal_L - Cph_L) và đánh giá độ di lệch chân cánh mũi bên hở.",
    },
    "Al_R": {
        "symbol": "Al_R",
        "name_en": "Alare Dextrum",
        "name_vi": "Điểm ngoài cánh mũi phải",
        "mp_idx": 102,
        "region": "Cánh mũi (Alar Contour)",
        "color": "#64748b",
        "desc": "Điểm nhô sang hai bên xa nhất trên đường cong cánh mũi phải.",
        "clinical_role": "Đo độ rộng ngang toàn bộ tháp mũi (Al_R - Al_L) và độ bẹp cánh mũi bên phải.",
    },
    "Al_L": {
        "symbol": "Al_L",
        "name_en": "Alare Sinistrum",
        "name_vi": "Điểm ngoài cánh mũi trái",
        "mp_idx": 331,
        "region": "Cánh mũi (Alar Contour)",
        "color": "#64748b",
        "desc": "Điểm nhô sang hai bên xa nhất trên đường cong cánh mũi trái.",
        "clinical_role": "Đo độ rộng ngang tháp mũi và đánh giá độ dạt sang bên của cánh mũi bên hở.",
    },
    "Sto": {
        "symbol": "Sto",
        "name_en": "Stomion",
        "name_vi": "Điểm giữa khe miệng",
        "mp_idx": 13,
        "region": "Miệng (Oral Fissure)",
        "color": "#f43f5e",
        "desc": "Điểm giao giữa môi trên và môi dưới trên đường giữa khi hai môi ngậm khép nhẹ nhàng.",
        "clinical_role": "Đo chiều dày môi đỏ trên (Ls - Sto) và dưới (Li - Sto), phát hiện khuyết hổng hình chữ V (Whistle deformity).",
    },
    "Li": {
        "symbol": "Li",
        "name_en": "Labiale Inferius",
        "name_vi": "Điểm giữa viền môi dưới",
        "mp_idx": 17,
        "region": "Môi dưới (Lower Lip)",
        "color": "#f97316",
        "desc": "Điểm thấp nhất trên ranh giới bờ môi đỏ của môi dưới trên đường giữa mặt.",
        "clinical_role": "Đo độ dày dải môi đỏ dưới và tỷ lệ cân đối giữa môi trên và môi dưới (Chuẩn 1 : 1.3 - 1.5).",
    },
    "Ch_R": {
        "symbol": "Ch_R",
        "name_en": "Cheilion Dextrum",
        "name_vi": "Khóe mép miệng phải",
        "mp_idx": 61,
        "region": "Mép miệng (Oral Commissure)",
        "color": "#a855f7",
        "desc": "Khóe góc mép miệng bên phải nơi ranh giới môi trên và môi dưới gặp nhau.",
        "clinical_role": "Đo độ rộng ngang khuôn miệng (Ch_R - Ch_L) và chiều dài vạt môi bên (Lateral lip length: Ch - Cph).",
    },
    "Ch_L": {
        "symbol": "Ch_L",
        "name_en": "Cheilion Sinistrum",
        "name_vi": "Khóe mép miệng trái",
        "mp_idx": 291,
        "region": "Mép miệng (Oral Commissure)",
        "color": "#a855f7",
        "desc": "Khóe góc mép miệng bên trái nơi ranh giới môi trên và môi dưới gặp nhau.",
        "clinical_role": "Đo độ cân xứng góc mép miệng hai bên khi phẫu thuật xoay đẩy vạt.",
    },
    "En_R": {
        "symbol": "En_R",
        "name_en": "Endocanthion Dextrum",
        "name_vi": "Khóe mắt trong phải",
        "mp_idx": 133,
        "region": "Mắt (Inner Canthus)",
        "color": "#38bdf8",
        "desc": "Góc khóe mắt trong bên phải, nơi mi mắt trên và mi mắt dưới gặp nhau.",
        "clinical_role": "Mốc xương bất biến làm chuẩn tỷ lệ 1/5 ngang khuôn mặt và kiểm tra khoảng cách gian hốc mắt (En-En).",
    },
    "En_L": {
        "symbol": "En_L",
        "name_en": "Endocanthion Sinistrum",
        "name_vi": "Khóe mắt trong trái",
        "mp_idx": 362,
        "region": "Mắt (Inner Canthus)",
        "color": "#38bdf8",
        "desc": "Góc khóe mắt trong bên trái.",
        "clinical_role": "Mốc tham chiếu xác định trục ngang mặt tự nhiên song song đường chân trời.",
    },
    "N": {
        "symbol": "N",
        "name_en": "Nasion",
        "name_vi": "Gốc mũi (Khớp trán - mũi)",
        "mp_idx": 168,
        "region": "Mũi (Nasion)",
        "color": "#22c55e",
        "desc": "Điểm sâu nhất trên đường sống mũi tương ứng với khớp xương chính mũi và xương trán.",
        "clinical_role": "Kết hợp với Subnasale (Sn) tạo thành trục dọc đối xứng trung tâm sọ mặt (Mid-sagittal reference axis).",
    },
    "Pog": {
        "symbol": "Pog",
        "name_en": "Pogonion",
        "name_vi": "Điểm nhô cằm",
        "mp_idx": 199,
        "region": "Cằm (Chin)",
        "color": "#475569",
        "desc": "Điểm nhô ra trước nhiều nhất của khối lồi cằm trên đường giữa.",
        "clinical_role": "Đánh giá đường thẩm mỹ Ricketts (E-line: Prn -> Pog) và sự tương quan giữa môi trên, môi dưới và cằm.",
    },
}


# =============================================================================
# =============================================================================
# 1B. EVIDENCE-BASED CLEFT SURGICAL MARKINGS & ANATOMICAL SUBUNIT PROTOCOLS
# Peer-Reviewed International Standards:
# - Fisher DM. Plast Reconstr Surg. 2005;116(1):61-71 (Anatomical Subunit Technique)
# - Millard DR Jr. Cleft Craft, Vol 1. 1976 (Rotation-Advancement Principle)
# - Mulliken JB. Plast Reconstr Surg. 1995;96(1):9-23 & 2001;108(1):181-194 (Bilateral Repair)
# - Noordhoff MS. The Surgical Technique for the Unilateral Cleft Lip. 1984
# =============================================================================

FISHER_ANATOMICAL_SUBUNIT_PROTOCOL = {
    "protocol_name": "Fisher Anatomical Subunit Approximation Technique",
    "reference": "Fisher DM. Unilateral cheilorhinoplasty: an anatomical subunit approximation technique. Plast Reconstr Surg. 2005;116(1):61-71.",
    "core_concept": "Incision placed strictly along natural anatomical subunit seams (philtral column, columellar-labial groove, vermilion border). Philtral height deficiency is corrected with a small cutaneous triangle at the base of the columella and a triangular back-cut above the white roll, avoiding straight-line vertical scars.",
    "formula_triangle_height": "h_triangle = h_noncleft - h_cleft = d(Sn, Cph_nc) - d(Sn, Cph_c) = Δh",
    "medial_element": [  # Vạt nhân trung bên lành (Medial / Rotation Element)
        {
            "id": "1",
            "name": "Non-cleft Columellar Base (Subnasale)",
            "name_en": "Non-cleft Columellar Base (Subnasale)",
            "name_vi": "Chân trụ mũi bên lành (Subnasale Sn)",
            "desc": "Junction between the columellar base and normal philtral column on the non-cleft side.",
            "desc_en": "Junction between the columellar base and normal philtral column on the non-cleft side.",
            "desc_vi": "Gốc chân trụ mũi phía bên lành, điểm mốc trên của chiều cao nhân trung chuẩn.",
            "mapping": "Sn (#2) - Subnasale",
        },
        {
            "id": "2",
            "name": "Non-cleft Cupid's Bow Peak",
            "name_en": "Non-cleft Cupid's Bow Peak",
            "name_vi": "Đỉnh cung Cupid bên lành (Cph_nc)",
            "desc": "Highest peak of Cupid's bow on the normal side at the vermilion-cutaneous junction (white roll).",
            "desc_en": "Highest peak of Cupid's bow on the normal side at the vermilion-cutaneous junction (white roll).",
            "desc_vi": "Điểm đỉnh cung Cupid tự nhiên bên lành, làm mốc chuẩn đối xứng cho toàn bộ môi trên.",
            "mapping": "Cph_noncleft (#37/#267)",
        },
        {
            "id": "3",
            "name": "Cupid's Bow Midpoint / Philtral Trough",
            "name_en": "Cupid's Bow Midpoint / Philtral Trough",
            "name_vi": "Đáy trũng cung Cupid (Labiale Superius Ls)",
            "desc": "Lowest central point of Cupid's bow on the midline; reference for horizontal symmetry.",
            "desc_en": "Lowest central point of Cupid's bow on the midline; reference for horizontal symmetry.",
            "desc_vi": "Điểm võng thấp nhất tại đáy rãnh nhân trung, điểm đối xứng tâm của cung Cupid.",
            "mapping": "Ls (#0) - Labiale Superius",
        },
        {
            "id": "4",
            "name": "Proposed Cleft-Side Cupid's Bow Peak (Medial Lip)",
            "name_en": "Proposed Cleft-Side Cupid's Bow Peak (Medial Lip)",
            "name_vi": "Đỉnh cung Cupid bên hở dự kiến (Bờ trong)",
            "desc": "Marked at distance d(3, 4) = d(3, 2) from midline, where the white roll begins to attenuate.",
            "desc_en": "Marked at distance d(3, 4) = d(3, 2) from midline, where the white roll begins to attenuate.",
            "desc_vi": "Đo cách điểm 3 một khoảng bằng d(3, 2), vị trí gờ trắng bắt đầu thoái hóa trên bờ nhân trung.",
            "mapping": "Cph_cleft (#37/#267) - Medial Margin",
        },
        {
            "id": "5",
            "name": "Cleft Columellar Base (Medial Defect Peak)",
            "name_en": "Cleft Columellar Base (Medial Defect Peak)",
            "name_vi": "Chân trụ mũi bên hở (Gốc khuyết hổng phía trong)",
            "desc": "Medial footplate insertion at the columellar-labial junction on the cleft side.",
            "desc_en": "Medial footplate insertion at the columellar-labial junction on the cleft side.",
            "desc_vi": "Chân trụ mũi bên dị tật, nơi vách ngăn và chân trụ mũi bị cơ bên lành kéo lệch góc θ_col.",
            "mapping": "Columella Footplate (Cleft Side)",
        },
        {
            "id": "8",
            "name": "Medial Triangle Inset Site (Philtral Seam)",
            "name_en": "Medial Triangle Inset Site (Philtral Seam)",
            "name_vi": "Vị trí nhận vạt tam giác bù chiều cao nhân trung",
            "desc": "Point along medial seam where the back-cut triangle (height = Δh) is inset to equalize lip height.",
            "desc_en": "Point along medial seam where the back-cut triangle (height = Δh) is inset to equalize lip height.",
            "desc_vi": "Điểm chêm vạt tam giác trên gờ nhân trung giúp hạ đỉnh cung Cupid bên hở xuống ngang bằng bên lành.",
            "mapping": "Philtral Height Correction Site (Δh = h_nc - h_c)",
        },
    ],
    "lateral_element": [  # Vạt môi bên hở (Lateral / Advancement Element)
        {
            "id": "6",
            "name": "Proposed Cleft-Side Cupid's Bow Peak (Lateral Lip)",
            "name_en": "Proposed Cleft-Side Cupid's Bow Peak (Lateral Lip)",
            "name_vi": "Đỉnh cung Cupid trên bờ môi bên hở",
            "desc": "Located where the vermilion has full vertical height and the white roll is well-defined.",
            "desc_en": "Located where the vermilion has full vertical height and the white roll is well-defined.",
            "desc_vi": "Điểm trên vạt môi bên nơi môi đỏ có chiều cao đầy đủ và gờ trắng còn sắc nét rõ ràng.",
            "mapping": "Lateral Cleft Peak (advances to Point 4)",
        },
        {
            "id": "7",
            "name": "Lateral Alar Base Insertion (Subalare)",
            "name_en": "Lateral Alar Base Insertion (Subalare)",
            "name_vi": "Chân cánh mũi bên hở (Subalare Sbal)",
            "desc": "Most medial point of the alar base insertion into the upper lip on the cleft side.",
            "desc_en": "Most medial point of the alar base insertion into the upper lip on the cleft side.",
            "desc_vi": "Chân cánh mũi bên hở, điểm tựa tái tạo thềm lỗ mũi và kéo vạt trượt nền mũi.",
            "mapping": "Sbal_cleft (#64/#294) - Subalare",
        },
        {
            "id": "9",
            "name": "Subunit Triangle Apex (Lateral Flap)",
            "name_en": "Subunit Triangle Apex (Lateral Flap)",
            "name_vi": "Đỉnh vạt tam giác bù chiều cao (h = Δh)",
            "desc": "Apex of the small cutaneous triangle harvested along the lateral vermilion border (height = Δh).",
            "desc_en": "Apex of the small cutaneous triangle harvested along the lateral vermilion border (height = Δh).",
            "desc_vi": "Đỉnh vạt tam giác da được thiết kế dọc bờ môi bên với chiều cao đúng bằng độ hụt nhân trung Δh.",
            "mapping": "Lateral Triangle Apex (inserts into Point 8)",
        },
        {
            "id": "10",
            "name": "Noordhoff Vermilion Triangle",
            "name_en": "Noordhoff Vermilion Triangle",
            "name_vi": "Vạt tam giác niêm mạc môi đỏ Noordhoff",
            "desc": "Small triangular flap of red line vermilion to interdigitate across the free border, preventing whistle notch deformity.",
            "desc_en": "Small triangular flap of red line vermilion to interdigitate across the free border, preventing whistle notch deformity.",
            "desc_vi": "Vạt tam giác da - niêm mạc môi đỏ giúp phá vỡ sẹo thẳng tại viền tự do, triệt tiêu biến chứng khuyết lõm hình huýt sáo.",
            "mapping": "Vermilion Redline Mucosal Triangle (Δv mm)",
        },
    ],
}

MILLARD_ROTATION_ADVANCEMENT_PROTOCOL = {
    "protocol_name": "Millard Rotation-Advancement Technique",
    "reference": "Millard DR Jr. Cleft Craft: The Evolution of Its Surgery. Vol. I: The Unilateral Deformity. Little, Brown & Co, 1976.",
    "core_concept": "Downward rotation of the medial lip element (Rotation Flap M) to level Cupid's bow, combined with lateral advancement of the cheek/lip element (Advancement Flap L) into the subcolumellar defect. C-flap is utilized for columellar lengthening and nasal floor closure.",
    "elements": [
        {
            "id": "Flap M",
            "name": "Medial Rotation Flap",
            "name_en": "Medial Rotation Flap",
            "name_vi": "Vạt xoay nhân trung bên lành",
            "desc": "Incision curves along the columellar base and philtral ridge, allowing Cupid's bow to rotate down to horizontal.",
            "desc_en": "Incision curves along the columellar base and philtral ridge, allowing Cupid's bow to rotate down to horizontal.",
            "desc_vi": "Đường rạch cong mềm mại dưới chân trụ mũi và dọc gờ nhân trung, giải phóng cung Cupid xoay hạ xuống nằm ngang.",
        },
        {
            "id": "Flap C",
            "name": "Columellar Flap (C-Flap)",
            "name_en": "Columellar Flap (C-Flap)",
            "name_vi": "Vạt trụ mũi (C-Flap)",
            "desc": "De-epithelialized or transposed into the nasal sill to lengthen the deficient cleft-side columella.",
            "desc_en": "De-epithelialized or transposed into the nasal sill to lengthen the deficient cleft-side columella.",
            "desc_vi": "Vạt tam giác tại chân trụ mũi dùng để bù đắp chiều dài trụ mũi bên hở và tái lập thềm lỗ mũi sinh lý.",
        },
        {
            "id": "Flap L",
            "name": "Lateral Advancement Flap",
            "name_en": "Lateral Advancement Flap",
            "name_vi": "Vạt trượt môi bên hở (L-Flap)",
            "desc": "Mobilized by releasing subperiosteal attachments from the piriform aperture to advance into the upper rotation gap.",
            "desc_en": "Mobilized by releasing subperiosteal attachments from the piriform aperture to advance into the upper rotation gap.",
            "desc_vi": "Bóc tách dưới màng xương khỏi bờ lỗ quả lê để trượt vào khoảng trống trên do vạt xoay M tạo ra.",
        },
        {
            "id": "Back Cut",
            "name": "Columellar Base Back Cut",
            "name_en": "Columellar Base Back Cut",
            "name_vi": "Đường rạch phụ chân trụ mũi (Back Cut)",
            "desc": "A 1-2 mm cut at the apex of the rotation incision under the columellar footplate if downward descent is incomplete.",
            "desc_en": "A 1-2 mm cut at the apex of the rotation incision under the columellar footplate if downward descent is incomplete.",
            "desc_vi": "Đường rạch phụ 1-2 mm tại gốc vạt xoay nếu cung Cupid chưa hạ đủ về mức cân bằng ngang.",
        },
        {
            "id": "Tajima Suspension",
            "name": "Tajima Reverse-U Transcartilaginous Suspension",
            "name_en": "Tajima Reverse-U Transcartilaginous Suspension",
            "name_vi": "Treo sụn cánh mũi ngược Tajima",
            "desc": "Primary nasal correction lifting the slumped lower lateral cartilage to the contralateral upper lateral cartilage.",
            "desc_en": "Primary nasal correction lifting the slumped lower lateral cartilage to the contralateral upper lateral cartilage.",
            "desc_vi": "Mũi khâu xuyên sụn nâng vòm sụn cánh mũi bên hở lên sụn tam giác đối bên, tái tạo độ nhô đỉnh mũi Prn.",
        },
    ],
}

MULLIKEN_BILATERAL_REPAIR_PROTOCOL = {
    "protocol_name": "Mulliken Bilateral Complete Cleft Lip Repair",
    "reference": "Mulliken JB. Principles and techniques of bilateral complete cleft lip repair. Plast Reconstr Surg. 1995;96(1):9-23.",
    "core_concept": "Simultaneous one-stage repair of bilateral cleft lip and nasal deformity based on strict anatomical subunits: narrow prolabial column, end-to-end orbicularis oris muscle repair behind prolabium, lateral vermilion flaps to reconstruct central tubercle, and retrograde alar cartilage repositioning with transfixion sutures.",
    "prolabium": [  # Khối tiền hàm - nhân trung giữa
        {
            "id": "P1",
            "name": "Narrow Prolabial Philtral Width",
            "name_en": "Narrow Prolabial Philtral Width",
            "name_vi": "Độ rộng nhân trung hẹp chủ đích (4.0 - 5.5 mm)",
            "desc": "Prolabium is marked narrow (4.0-5.5 mm at vermilion, 3.0-4.0 mm at columella) because the prolabium stretches significantly postoperatively under lateral muscle pull.",
            "desc_en": "Prolabium is marked narrow (4.0-5.5 mm at vermilion, 3.0-4.0 mm at columella) because the prolabium stretches significantly postoperatively under lateral muscle pull.",
            "desc_vi": "Nhân trung giữa được đo hẹp chủ đích (4.0-5.5 mm tại viền môi, 3.0-4.0 mm tại gốc trụ mũi) do mô này sẽ giãn rộng theo thời gian dưới lực cơ vòng môi.",
        },
        {
            "id": "P2",
            "name": "Septal Blood Supply Preservation",
            "name_en": "Septal Blood Supply Preservation",
            "name_vi": "Bảo tồn cuống mạch vách ngăn mũi",
            "desc": "Maintains axial blood supply to the central prolabium and premaxilla from the anterior nasal septal vessels.",
            "desc_en": "Maintains axial blood supply to the central prolabium and premaxilla from the anterior nasal septal vessels.",
            "desc_vi": "Bảo tồn tuyệt đối cuống mạch nuôi prolabium từ động mạch vách ngăn mũi, loại trừ biến chứng hoại tử vạt.",
        },
        {
            "id": "P3",
            "name": "Discard Prolabial Vermilion",
            "name_en": "Discard Prolabial Vermilion",
            "name_vi": "Cắt bỏ niêm mạc prolabium mỏng thoái hóa",
            "desc": "The hypoplastic, dry vermilion of the prolabium is deepithelialized/discarded; central vermilion is reconstructed exclusively from lateral lip flaps.",
            "desc_en": "The hypoplastic, dry vermilion of the prolabium is deepithelialized/discarded; central vermilion is reconstructed exclusively from lateral lip flaps.",
            "desc_vi": "Niêm mạc môi đỏ của prolabium thiếu cơ và tuyến bã nên được bộc lộ bỏ; môi đỏ trung tâm được tạo hoàn toàn từ vạt môi hai bên.",
        },
    ],
    "lateral_elements": [  # Vạt cơ môi hai bên & cơ vòng môi
        {
            "id": "L1",
            "name": "Full Orbicularis Oris Muscular Union",
            "name_en": "Full Orbicularis Oris Muscular Union",
            "name_vi": "Tái tạo vòng cơ môi liên tục (Orbicularis Sphincter)",
            "desc": "Lateral orbicularis oris muscle bundles are widely dissected from the maxilla and sutured end-to-end across the midline behind the prolabium.",
            "desc_en": "Lateral orbicularis oris muscle bundles are widely dissected from the maxilla and sutured end-to-end across the midline behind the prolabium.",
            "desc_vi": "Hai bó cơ vòng môi bên được giải phóng rộng và khâu đối đầu ở đường giữa phía sau prolabium, tái lập cơ năng sinh lý.",
        },
        {
            "id": "L2",
            "name": "Lateral Vermilion Flaps for Central Tubercle",
            "name_en": "Lateral Vermilion Flaps for Central Tubercle",
            "name_vi": "Vạt môi đỏ bên tái tạo củ nhân trung (Tubercle)",
            "desc": "Lateral vermilion-mucosal flaps are advanced into the midline to construct a full, natural central lip tubercle without whistle deformity.",
            "desc_en": "Lateral vermilion-mucosal flaps are advanced into the midline to construct a full, natural central lip tubercle without whistle deformity.",
            "desc_vi": "Hai vạt môi đỏ hai bên trượt vào gặp nhau tại đường giữa, tạo hình củ môi trên đầy đặn, tự nhiên.",
        },
        {
            "id": "L3",
            "name": "Primary Bilateral Alar Repositioning",
            "name_en": "Primary Bilateral Alar Repositioning",
            "name_vi": "Tạo hình định vị sụn cánh mũi hai bên nguyên thì",
            "desc": "Retrograde dissection of both lower lateral cartilages with interdomal transfixion sutures to project the nasal tip and narrow the columellar base.",
            "desc_en": "Retrograde dissection of both lower lateral cartilages with interdomal transfixion sutures to project the nasal tip and narrow the columellar base.",
            "desc_vi": "Bóc tách ngược dòng hai sụn cánh mũi, khâu kéo hai vòm sụn lại gần nhau để tăng độ nhô đỉnh mũi và thu hẹp trụ mũi.",
        },
    ],
}

EVIDENCE_BASED_SURGICAL_GUIDELINES = {
    "title": "Evidence-Based Principles of Modern Cleft Cheilorhinoplasty",
    "attribution": "Fisher (PRS 2005), Millard (Cleft Craft 1976), Mulliken (PRS 1995/2001), Farkas (1994)",
    "four_core_tenets": [
        {
            "tenet": "Anatomical Subunit Seams",
            "title": "Anatomical Subunit Seams",
            "name": "Anatomical Subunit Seams",
            "tenet_vi": "Đường Rạch Theo Ranh Giới Đơn Vị Giải Phẫu",
            "desc": "All surgical scars must follow natural boundaries (philtral ridge, columellar-labial groove, and vermilion-cutaneous junction). Scars placed across the midline philtral depression are visually noticeable and unphysiological.",
            "desc_en": "All surgical scars must follow natural boundaries (philtral ridge, columellar-labial groove, and vermilion-cutaneous junction). Scars placed across the midline philtral depression are visually noticeable and unphysiological.",
            "desc_vi": "Tất cả đường rạch phải bám sát ranh giới giải phẫu tự nhiên (gờ nhân trung, rãnh trụ mũi-môi, viền môi đỏ). Tuyệt đối tránh rạch ngang qua hố nhân trung.",
            "icon": "📐",
        },
        {
            "tenet": "Complete Sphincter Reconstitution",
            "title": "Complete Sphincter Reconstitution",
            "name": "Complete Sphincter Reconstitution",
            "tenet_vi": "Tái Thiết Cơ Vòng Môi Sinh Lý Không Sức Căng",
            "desc": "The orbicularis oris muscle must be completely released from abnormal insertions on the anterior nasal spine and lateral piriform aperture, then reconstituted as an uninterrupted functional sphincter.",
            "desc_en": "The orbicularis oris muscle must be completely released from abnormal insertions on the anterior nasal spine and lateral piriform aperture, then reconstituted as an uninterrupted functional sphincter.",
            "desc_vi": "Cơ vòng môi phải được giải phóng hoàn toàn khỏi gai mũi trước và bờ lỗ quả lê, sau đó khâu đối đầu tái tạo vòng cơ thắt liên tục không sức căng.",
            "icon": "🪡",
        },
        {
            "tenet": "Primary Tip & Alar Cartilage Repositioning",
            "title": "Primary Tip & Alar Cartilage Repositioning",
            "name": "Primary Tip & Alar Cartilage Repositioning",
            "tenet_vi": "Định Vị Sụn Mũi & Trụ Mũi Nguyên Thì",
            "desc": "Primary cleft rhinoplasty (Tajima or McComb suspension) restores the slumped lower lateral cartilage to its anatomical position during initial lip repair, avoiding irreversible nasal growth deformation.",
            "desc_en": "Primary cleft rhinoplasty (Tajima or McComb suspension) restores the slumped lower lateral cartilage to its anatomical position during initial lip repair, avoiding irreversible nasal growth deformation.",
            "desc_vi": "Tạo hình mũi thì đầu (treo sụn Tajima / McComb) nâng sụn cánh mũi bẹp dẹt về vị trí sinh lý ngay trong lần phẫu thuật đầu tiên của nhũ nhi.",
            "icon": "👃",
        },
        {
            "tenet": "Preoperative 3D VSP Metric Orthopedics",
            "title": "Preoperative 3D VSP Metric Orthopedics",
            "name": "Preoperative 3D VSP Metric Orthopedics",
            "tenet_vi": "Đo Đạc Lượng Hóa 3D & Nắn Chỉnh Tiền Phẫu",
            "desc": "Preoperative digital anthropometry (CW, Δh, θ_col, R_alar) stratifies defect severity. Wide clefts (CW > 10 mm) receive presurgical Nasoalveolar Molding (NAM) to convert severe defects into manageable cases.",
            "desc_en": "Preoperative digital anthropometry (CW, Δh, θ_col, R_alar) stratifies defect severity. Wide clefts (CW > 10 mm) receive presurgical Nasoalveolar Molding (NAM) to convert severe defects into manageable cases.",
            "desc_vi": "Đo đạc nhân trắc 3D xác định chính xác độ rộng khe hở; nếu CW > 10 mm, chỉ định nắn chỉnh xương ổ răng và mũi (NAM) giúp chuyển ca nặng thành ca nhẹ trước khi mổ.",
            "icon": "📊",
        },
    ],
    "decision_matrix": [
        {
            "cleft_type": "Unilateral Incomplete (CW < 6 mm, Δh < 2.0 mm)",
            "primary_indication": "Fisher Subunit Approximation or Classical Millard Rotation-Advancement",
            "rhinoplasty": "Minimal alar dissection; alar cinch suture if needed",
            "nam_indicated": "No (Direct surgical repair)",
        },
        {
            "cleft_type": "Unilateral Complete Moderate (CW 6-10 mm, Δh 2.0-4.5 mm)",
            "primary_indication": "Fisher Subunit Technique with measured back-cut triangle (h_Δ = Δh) + Noordhoff vermilion triangle",
            "rhinoplasty": "Primary rhinoplasty: Tajima reverse-U suspension + subperichondrial alar release",
            "nam_indicated": "Optional / Recommended if nostril floor is wide",
        },
        {
            "cleft_type": "Unilateral Complete Severe (CW > 10 mm, Δh > 4.5 mm, θ_col > 20°)",
            "primary_indication": "Preoperative NAM / Lip taping, followed by Fisher Subunit or Millard Extended Rotation",
            "rhinoplasty": "Extensive McComb/Tajima primary rhinoplasty + caudal septal relocation",
            "nam_indicated": "Strongly Indicated (Pre-surgical orthopedic reduction)",
        },
        {
            "cleft_type": "Bilateral Complete (Wide premaxilla protrusion)",
            "primary_indication": "Mulliken One-Stage Bilateral Repair (narrow prolabium 4.5 mm, lateral muscle union)",
            "rhinoplasty": "Primary bilateral retrograde tip dissection + interdomal transfixion",
            "nam_indicated": "Indicated (Pre-surgical premaxillary retraction)",
        },
    ],
    "literature_references": [
        "Fisher DM. Unilateral cheilorhinoplasty: an anatomical subunit approximation technique. Plast Reconstr Surg. 2005;116(1):61-71.",
        "Millard DR Jr. Cleft Craft: The Evolution of Its Surgery. Vol. I: The Unilateral Deformity. Little, Brown & Co, 1976.",
        "Mulliken JB. Principles and techniques of bilateral complete cleft lip repair. Plast Reconstr Surg. 1995;96(1):9-23.",
        "Mulliken JB. Primary repair of bilateral cleft lip and nasal deformity. Plast Reconstr Surg. 2001;108(1):181-194.",
        "Noordhoff MS. The Surgical Technique for the Unilateral Cleft Lip. Noordhoff Craniofacial Foundation, 1984.",
        "Farkas LG. Anthropometry of the Head and Face. 2nd ed. Raven Press, New York, 1994.",
        "Cutting CB, Grayson BH. The prolabial unwrapping technique for the bilateral complete cleft lip and nasal deformity. Plast Reconstr Surg. 1998;101(7):1786-1795.",
    ],
}


# =============================================================================
# BACKWARD-COMPATIBILITY ALIASES (Guarantees existing code never breaks)
# =============================================================================
DELAIRE_UNILATERAL_MARKINGS = FISHER_ANATOMICAL_SUBUNIT_PROTOCOL
MILLARD_BILATERAL_MARKINGS = MULLIKEN_BILATERAL_REPAIR_PROTOCOL
ARVORA_SURGICAL_PEARLS = EVIDENCE_BASED_SURGICAL_GUIDELINES


def generate_surgical_planning_svg(protocol: str = "fisher") -> str:
    """
    Generate an interactive, publication-grade SVG vector diagram illustrating
    the exact anatomical markings, subunit incision vectors, and geometric
    repair lines for Fisher, Millard, or Mulliken cleft repair protocols.
    Returns unindented SVG with no blank lines to prevent CommonMark code block conversion.
    """
    if protocol == "millard":
        svg = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 450" width="100%" height="100%" style="background:#090d16; border-radius:12px; border:1.5px solid #1e293b; font-family:-apple-system,BlinkMacSystemFont,Segoe UI,Roboto,sans-serif;">
<defs>
  <marker id="mArrowGreen" viewBox="0 0 10 10" refX="6" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
    <path d="M 0 1 L 8 5 L 0 9 z" fill="#22c55e" />
  </marker>
  <marker id="mArrowBlue" viewBox="0 0 10 10" refX="6" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
    <path d="M 0 1 L 8 5 L 0 9 z" fill="#38bdf8" />
  </marker>
  <linearGradient id="mFlapM" x1="0%" y1="0%" x2="100%" y2="100%">
    <stop offset="0%" stop-color="#f43f5e" stop-opacity="0.32" />
    <stop offset="100%" stop-color="#fb7185" stop-opacity="0.08" />
  </linearGradient>
  <linearGradient id="mFlapL" x1="0%" y1="0%" x2="100%" y2="100%">
    <stop offset="0%" stop-color="#0284c7" stop-opacity="0.35" />
    <stop offset="100%" stop-color="#38bdf8" stop-opacity="0.10" />
  </linearGradient>
</defs>
<text x="380" y="30" fill="#f8fafc" font-size="14" font-weight="bold" text-anchor="middle" letter-spacing="0.5">MILLARD ROTATION-ADVANCEMENT SURGICAL PLANNING VECTORS</text>
<text x="380" y="48" fill="#94a3b8" font-size="10.5" text-anchor="middle">Classical Unilateral Cheiloplasty — Medial Rotation Flap (M), Columellar Flap (C) &amp; Lateral Advancement Flap (L)</text>
<line x1="380" y1="62" x2="380" y2="390" stroke="#334155" stroke-width="1.5" stroke-dasharray="4,4" />
<text x="385" y="74" fill="#475569" font-size="8.5" font-family="monospace">FACIAL MIDLINE</text>

<!-- Anatomical Nose Contours -->
<ellipse cx="380" cy="112" rx="22" ry="14" fill="#1e293b" stroke="#64748b" stroke-width="1.5" />
<circle cx="380" cy="108" r="3.5" fill="#38bdf8" />
<text x="380" y="100" fill="#38bdf8" font-size="8.5" font-weight="bold" text-anchor="middle">Tip (Prn)</text>

<!-- Normal Nostril -->
<path d="M 402 115 Q 445 120 455 145 Q 445 160 420 158" fill="none" stroke="#64748b" stroke-width="1.8" />
<ellipse cx="415" cy="138" rx="13" ry="8" fill="#0f172a" stroke="#475569" stroke-width="1.5" />
<text x="445" y="138" fill="#64748b" font-size="8.5">Normal Ala</text>

<!-- Flared Cleft Nostril -->
<path d="M 358 115 Q 295 122 275 152 Q 285 172 315 170" fill="none" stroke="#f43f5e" stroke-width="1.8" stroke-dasharray="4,2" />
<ellipse cx="330" cy="144" rx="20" ry="9" fill="#0f172a" stroke="#f43f5e" stroke-width="1.5" />
<text x="245" y="140" fill="#f43f5e" font-size="9" font-weight="bold">Flared Ala</text>

<!-- Flap C (Columella Base) -->
<path d="M 374 126 L 364 155 Q 352 168 342 175 Q 366 180 376 156 Z" fill="#38bdf833" stroke="#38bdf8" stroke-width="2" />
<circle cx="352" cy="165" r="3" fill="#38bdf8" />
<line x1="342" y1="165" x2="295" y2="165" stroke="#38bdf8" stroke-width="1" stroke-dasharray="2,2" />
<text x="290" y="168" fill="#38bdf8" font-size="9.5" font-weight="bold" text-anchor="end">Flap C (Columella)</text>

<!-- Flap M (Medial Rotation Flap) -->
<path d="M 376 156 Q 346 190 342 240 Q 346 290 365 315 L 435 315 Q 435 235 405 158 Z" fill="url(#mFlapM)" stroke="none" />
<path d="M 376 156 Q 343 195 339 248 Q 344 295 365 315" fill="none" stroke="#ef4444" stroke-width="3" />
<line x1="339" y1="225" x2="285" y2="225" stroke="#ef4444" stroke-width="1" stroke-dasharray="2,2" />
<text x="280" y="228" fill="#ef4444" font-size="9.5" font-weight="bold" text-anchor="end">Rotation Incision (M)</text>

<!-- Subcolumellar Back-Cut -->
<path d="M 376 156 Q 388 154 394 152" fill="none" stroke="#f59e0b" stroke-width="3.5" />
<circle cx="394" cy="152" r="3" fill="#f59e0b" />
<line x1="394" y1="152" x2="430" y2="168" stroke="#f59e0b" stroke-width="1" stroke-dasharray="2,2" />
<text x="435" y="171" fill="#f59e0b" font-size="9.5" font-weight="bold">Back-Cut (1-2 mm)</text>

<!-- Rotation Vector Arrow -->
<path d="M 358 255 Q 365 280 372 298" fill="none" stroke="#22c55e" stroke-width="2.5" marker-end="url(#mArrowGreen)" />
<text x="390" y="278" fill="#22c55e" font-size="9.5" font-weight="bold">Rotation &#8595;</text>
<text x="390" y="290" fill="#86efac" font-size="8">(Drops Cupid's bow)</text>

<!-- Flap L (Lateral Advancement Flap) -->
<path d="M 215 175 Q 252 190 275 235 Q 282 278 258 315 L 185 315 Q 178 235 215 175 Z" fill="url(#mFlapL)" stroke="none" />
<path d="M 215 175 Q 252 190 275 235 Q 282 278 258 315" fill="none" stroke="#0ea5e9" stroke-width="3" />
<line x1="205" y1="265" x2="160" y2="265" stroke="#0ea5e9" stroke-width="1" stroke-dasharray="2,2" />
<text x="155" y="268" fill="#38bdf8" font-size="9.5" font-weight="bold" text-anchor="end">Flap L (Advancement)</text>

<!-- Advancement Vector Arrow -->
<path d="M 270 220 Q 305 190 345 175" fill="none" stroke="#38bdf8" stroke-width="2" stroke-dasharray="4,3" marker-end="url(#mArrowBlue)" />
<rect x="235" y="188" width="105" height="18" rx="4" fill="#090d16cc" stroke="#38bdf844" stroke-width="1" />
<text x="287" y="201" fill="#7dd3fc" font-size="8.5" font-weight="bold" text-anchor="middle">Advancement &#8599;</text>

<!-- Cupid's Bow Vermilion Border -->
<path d="M 460 315 Q 435 312 405 318 Q 385 322 365 315" fill="none" stroke="#ec4899" stroke-width="3.5" />
<circle cx="435" cy="315" r="4.5" fill="#38bdf8" stroke="#0f172a" stroke-width="1.5" />
<text x="445" y="335" fill="#38bdf8" font-size="9" font-weight="bold">Cph (Normal)</text>

<circle cx="405" cy="318" r="4.5" fill="#22c55e" stroke="#0f172a" stroke-width="1.5" />
<text x="405" y="342" fill="#4ade80" font-size="9" font-weight="bold" text-anchor="middle">Ls (Midpoint)</text>

<circle cx="365" cy="315" r="5" fill="#ef4444" stroke="#0f172a" stroke-width="1.5" />
<text x="355" y="342" fill="#f87171" font-size="9" font-weight="bold" text-anchor="end">Cph (Elevated)</text>

<circle cx="258" cy="315" r="4.5" fill="#0ea5e9" stroke="#0f172a" stroke-width="1.5" />
<text x="248" y="335" fill="#38bdf8" font-size="9" font-weight="bold" text-anchor="end">Cph' (Lateral Peak)</text>

<path d="M 258 315 Q 310 320 365 315" fill="none" stroke="#ec4899" stroke-width="1.5" stroke-dasharray="3,3" />

<!-- Right-hand Clinical Pearls Card -->
<rect x="525" y="150" width="220" height="205" rx="8" fill="#111c34" stroke="#1e293b" stroke-width="1.5" />
<text x="540" y="174" fill="#38bdf8" font-size="11" font-weight="bold">Millard Surgical Pearls:</text>
<text x="540" y="196" fill="#cbd5e1" font-size="9.5">1. Rotate Flap M down until bow is level.</text>
<text x="540" y="214" fill="#cbd5e1" font-size="9.5">2. Back-cut (1-2mm) if height deficient.</text>
<text x="540" y="232" fill="#cbd5e1" font-size="9.5">3. Flap C fills defect at columellar base.</text>
<text x="540" y="250" fill="#cbd5e1" font-size="9.5">4. Flap L advances across cleft gap.</text>
<text x="540" y="268" fill="#cbd5e1" font-size="9.5">5. Suture muscle (orbicularis) in 3 layers.</text>
<text x="540" y="292" fill="#f43f5e" font-size="9" font-style="italic">Rule: Rotate generously, advance carefully.</text>
<text x="540" y="310" fill="#94a3b8" font-size="8.5">Ralph D. Millard Jr., MD (1958/1976)</text>

<!-- Footer Legend -->
<rect x="35" y="398" width="690" height="36" rx="8" fill="#1e293b" />
<text x="50" y="421" fill="#94a3b8" font-size="9.5">
  <tspan fill="#ef4444" font-weight="bold">&#9632; Rotation Incision (M)</tspan>  |  
  <tspan fill="#f59e0b" font-weight="bold">&#9632; Subcolumellar Back-Cut</tspan>  |  
  <tspan fill="#38bdf8" font-weight="bold">&#9632; C-Flap &amp; L-Flap</tspan>  |  
  <tspan fill="#22c55e" font-weight="bold">&#9632; Rotation Vector &#8595;</tspan>  |  
  <tspan fill="#ec4899" font-weight="bold">&#9632; Cupid's Bow Alignment</tspan>
</text>
</svg>"""
    elif protocol == "mulliken":
        svg = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 450" width="100%" height="100%" style="background:#090d16; border-radius:12px; border:1.5px solid #1e293b; font-family:-apple-system,BlinkMacSystemFont,Segoe UI,Roboto,sans-serif;">
<defs>
  <linearGradient id="mulPro" x1="0%" y1="0%" x2="100%" y2="100%">
    <stop offset="0%" stop-color="#a855f7" stop-opacity="0.38" />
    <stop offset="100%" stop-color="#c084fc" stop-opacity="0.12" />
  </linearGradient>
  <linearGradient id="mulLat" x1="0%" y1="0%" x2="100%" y2="100%">
    <stop offset="0%" stop-color="#0ea5e9" stop-opacity="0.32" />
    <stop offset="100%" stop-color="#38bdf8" stop-opacity="0.08" />
  </linearGradient>
</defs>
<text x="380" y="30" fill="#f8fafc" font-size="14" font-weight="bold" text-anchor="middle" letter-spacing="0.5">MULLIKEN BILATERAL REPAIR: ANATOMICAL SUBUNIT DESIGN</text>
<text x="380" y="48" fill="#94a3b8" font-size="10.5" text-anchor="middle">Bilateral Complete Cleft Lip — Narrow Prolabium (4.5 mm), Midline Muscle Union and Lateral Vermilion Flaps</text>
<line x1="330" y1="62" x2="330" y2="390" stroke="#334155" stroke-width="1.5" stroke-dasharray="4,4" />
<text x="335" y="74" fill="#475569" font-size="8.5" font-family="monospace">FACIAL MIDLINE</text>

<!-- Anatomical Nose Contours -->
<ellipse cx="330" cy="112" rx="22" ry="14" fill="#1e293b" stroke="#64748b" stroke-width="1.5" />
<circle cx="330" cy="108" r="3.5" fill="#38bdf8" />
<text x="330" y="100" fill="#38bdf8" font-size="8.5" font-weight="bold" text-anchor="middle">Tip (Prn)</text>

<!-- Bilateral Alar Repositioning Vectors -->
<ellipse cx="210" cy="138" rx="14" ry="9" fill="#1e293b" stroke="#f59e0b" stroke-width="1.5" />
<text x="210" y="141" fill="#fbbf24" font-size="8.5" text-anchor="middle">Alar (R)</text>

<ellipse cx="450" cy="138" rx="14" ry="9" fill="#1e293b" stroke="#f59e0b" stroke-width="1.5" />
<text x="450" y="141" fill="#fbbf24" font-size="8.5" text-anchor="middle">Alar (L)</text>

<path d="M 225 138 L 310 128" stroke="#f59e0b" stroke-width="1.8" stroke-dasharray="3,3" />
<path d="M 435 138 L 350 128" stroke="#f59e0b" stroke-width="1.8" stroke-dasharray="3,3" />
<text x="330" y="125" fill="#fbbf24" font-size="9" text-anchor="middle">Interdomal Tip Projection Sutures</text>

<!-- Central Prolabial Column -->
<path d="M 316 150 L 316 265 Q 330 270 344 265 L 344 150 Z" fill="url(#mulPro)" stroke="#a855f7" stroke-width="2.5" />
<text x="330" y="185" fill="#c084fc" font-size="11" font-weight="bold" text-anchor="middle">Prolabium</text>
<text x="330" y="200" fill="#e9d5ff" font-size="9" text-anchor="middle">4.0 - 5.5 mm</text>

<!-- Width caliper dimension line -->
<line x1="316" y1="218" x2="344" y2="218" stroke="#c084fc" stroke-width="1.5" />
<line x1="316" y1="214" x2="316" y2="222" stroke="#c084fc" stroke-width="1.5" />
<line x1="344" y1="214" x2="344" y2="222" stroke="#c084fc" stroke-width="1.5" />

<!-- Lateral Lip Elements (Left and Right) -->
<path d="M 205 165 Q 225 215 245 265 L 280 265 Q 260 215 240 165 Z" fill="url(#mulLat)" stroke="#0ea5e9" stroke-width="2" />
<text x="195" y="215" fill="#38bdf8" font-size="9.5" font-weight="bold" text-anchor="end">Flap (R)</text>

<path d="M 455 165 Q 435 215 415 265 L 380 265 Q 400 215 420 165 Z" fill="url(#mulLat)" stroke="#0ea5e9" stroke-width="2" />
<text x="465" y="215" fill="#38bdf8" font-size="9.5" font-weight="bold" text-anchor="start">Flap (L)</text>

<!-- Muscle Union Behind Prolabium -->
<path d="M 265 248 Q 330 256 395 248" fill="none" stroke="#22c55e" stroke-width="3.5" stroke-dasharray="6,3" />
<text x="330" y="245" fill="#4ade80" font-size="9" font-weight="bold" text-anchor="middle">&#9664;&#9472;&#9472; Orbicularis Oris Union &#9472;&#9472;&#9654;</text>

<!-- Central Vermilion Tubercle from Lateral Flaps -->
<path d="M 280 265 Q 330 295 380 265 Q 330 280 280 265 Z" fill="#ec489944" stroke="#ec4899" stroke-width="2" />
<text x="330" y="310" fill="#f472b6" font-size="9.5" font-weight="bold" text-anchor="middle">Central Tubercle Reconstructed</text>
<text x="330" y="323" fill="#fbcfe8" font-size="8" text-anchor="middle">(exclusively from lateral vermilion flaps)</text>

<!-- Right-hand Clinical Pearls Card -->
<rect x="525" y="150" width="220" height="205" rx="8" fill="#111c34" stroke="#1e293b" stroke-width="1.5" />
<text x="540" y="174" fill="#c084fc" font-size="11" font-weight="bold">Mulliken Protocol:</text>
<text x="540" y="196" fill="#cbd5e1" font-size="9">1. Narrow prolabium to &lt; 5.5mm</text>
<text x="540" y="210" fill="#cbd5e1" font-size="9">   (prevents wide central scar).</text>
<text x="540" y="228" fill="#cbd5e1" font-size="9">2. Orbicularis sphincter joined</text>
<text x="540" y="242" fill="#cbd5e1" font-size="9">   across midline in continuity.</text>
<text x="540" y="260" fill="#cbd5e1" font-size="9">3. Discard prolabial vermilion;</text>
<text x="540" y="274" fill="#cbd5e1" font-size="9">   rebuild from lateral flaps.</text>
<text x="540" y="292" fill="#cbd5e1" font-size="9">4. Synchronous primary tip</text>
<text x="540" y="306" fill="#cbd5e1" font-size="9">   suspension (Mulliken 1995).</text>

<!-- Footer Legend -->
<rect x="35" y="398" width="690" height="36" rx="8" fill="#1e293b" />
<text x="50" y="421" fill="#94a3b8" font-size="9.5">
  <tspan fill="#c084fc" font-weight="bold">&#9632; Narrow Prolabium (4.5mm)</tspan>  |  
  <tspan fill="#38bdf8" font-weight="bold">&#9632; Lateral Muscular Flaps</tspan>  |  
  <tspan fill="#4ade80" font-weight="bold">&#9632; Midline Sphincter Union</tspan>  |  
  <tspan fill="#f472b6" font-weight="bold">&#9632; Central Vermilion</tspan>  |  
  <tspan fill="#fbbf24" font-weight="bold">&#9632; Tip Projection</tspan>
</text>
</svg>"""
    else:
        # Default: Fisher Anatomical Subunit Technique
        svg = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 450" width="100%" height="100%" style="background:#090d16; border-radius:12px; border:1.5px solid #1e293b; font-family:-apple-system,BlinkMacSystemFont,Segoe UI,Roboto,sans-serif;">
<defs>
  <marker id="fArrowBlue" viewBox="0 0 10 10" refX="6" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
    <path d="M 0 1 L 8 5 L 0 9 z" fill="#38bdf8" />
  </marker>
  <linearGradient id="fMedGrad" x1="0%" y1="0%" x2="100%" y2="100%">
    <stop offset="0%" stop-color="#38bdf8" stop-opacity="0.18" />
    <stop offset="100%" stop-color="#0284c7" stop-opacity="0.05" />
  </linearGradient>
  <linearGradient id="fLatGrad" x1="0%" y1="0%" x2="100%" y2="100%">
    <stop offset="0%" stop-color="#a855f7" stop-opacity="0.22" />
    <stop offset="100%" stop-color="#6366f1" stop-opacity="0.05" />
  </linearGradient>
</defs>
<text x="380" y="30" fill="#f8fafc" font-size="14" font-weight="bold" text-anchor="middle" letter-spacing="0.5">FISHER ANATOMICAL SUBUNIT APPROXIMATION TECHNIQUE</text>
<text x="380" y="48" fill="#94a3b8" font-size="10.5" text-anchor="middle">Modern Unilateral Gold Standard (Fisher DM, PRS 2005) — Subunit Seams &amp; Equalizing Triangle (h_&#916; = &#916;h)</text>
<line x1="380" y1="62" x2="380" y2="390" stroke="#334155" stroke-width="1.5" stroke-dasharray="4,4" />
<text x="385" y="74" fill="#475569" font-size="8.5" font-family="monospace">FACIAL MIDLINE</text>

<!-- Anatomical Nose Contours -->
<ellipse cx="380" cy="112" rx="22" ry="14" fill="#1e293b" stroke="#64748b" stroke-width="1.5" />
<circle cx="380" cy="108" r="3.5" fill="#38bdf8" />
<text x="380" y="100" fill="#38bdf8" font-size="8.5" font-weight="bold" text-anchor="middle">Tip (Prn)</text>
<ellipse cx="415" cy="136" rx="13" ry="8" fill="#0f172a" stroke="#475569" stroke-width="1.5" />
<ellipse cx="330" cy="140" rx="18" ry="8" fill="#0f172a" stroke="#f43f5e" stroke-width="1.5" />

<!-- Anatomical Subunit Shading: Medial & Lateral Elements -->
<path d="M 405 142 L 365 148 L 335 285 L 430 300 Z" fill="url(#fMedGrad)" stroke="none" />
<path d="M 210 180 Q 235 220 220 290 L 175 290 Q 165 220 210 180 Z" fill="url(#fLatGrad)" stroke="none" />

<!-- Non-cleft Philtral Column (Height h_nc = Pt 1 -> Pt 2) -->
<line x1="405" y1="142" x2="430" y2="300" stroke="#38bdf8" stroke-width="2.5" />
<circle cx="405" cy="142" r="5" fill="#38bdf8" stroke="#0f172a" stroke-width="1.5" />
<text x="415" y="140" fill="#38bdf8" font-size="9.5" font-weight="bold">Pt 1 (Sn_nc)</text>

<!-- h_nc dimension text positioned safely to the right of line, left of card -->
<text x="445" y="210" fill="#38bdf8" font-size="9" font-weight="bold">h_nc</text>
<text x="445" y="222" fill="#7dd3fc" font-size="8">(d: 1&#8594;2)</text>

<!-- Cleft Philtral Footplate (Pt 5) -->
<circle cx="365" cy="148" r="5" fill="#f43f5e" stroke="#0f172a" stroke-width="1.5" />
<text x="355" y="162" fill="#f43f5e" font-size="9.5" font-weight="bold" text-anchor="end">Pt 5 (Sn_c)</text>

<!-- Cleft Philtral Height line h_c (Pt 5 -> Pt 4) -->
<line x1="365" y1="148" x2="335" y2="285" stroke="#f43f5e" stroke-width="2" stroke-dasharray="3,3" />
<text x="315" y="205" fill="#f43f5e" font-size="9" font-weight="bold">h_c</text>
<text x="315" y="217" fill="#f87171" font-size="8">(d: 5&#8594;4)</text>

<!-- Cupid's Bow Points -->
<circle cx="430" cy="300" r="5" fill="#38bdf8" stroke="#0f172a" stroke-width="1.5" />
<text x="440" y="315" fill="#38bdf8" font-size="9.5" font-weight="bold">Pt 2 (Cph_nc)</text>

<circle cx="380" cy="308" r="5" fill="#22c55e" stroke="#0f172a" stroke-width="1.5" />
<text x="380" y="328" fill="#22c55e" font-size="9.5" font-weight="bold" text-anchor="middle">Pt 3 (Ls Midpoint)</text>

<circle cx="335" cy="285" r="5" fill="#f43f5e" stroke="#0f172a" stroke-width="1.5" />
<text x="345" y="280" fill="#f43f5e" font-size="9.5" font-weight="bold">Pt 4 (Cph_c)</text>

<!-- Triangle Inset Site (Pt 8) on Medial Column -->
<circle cx="342" cy="245" r="5" fill="#eab308" stroke="#0f172a" stroke-width="1.5" />
<text x="250" y="245" fill="#eab308" font-size="9.5" font-weight="bold">Pt 8 (Triangle Inset)</text>
<line x1="255" y1="248" x2="335" y2="246" stroke="#eab308" stroke-width="1" stroke-dasharray="2,2" />
<polygon points="342,245 358,255 338,265" fill="#eab30844" stroke="#eab308" stroke-width="1.8" />

<!-- Lateral Element: Points 7, 6, 9 -->
<circle cx="210" cy="180" r="5" fill="#a855f7" stroke="#0f172a" stroke-width="1.5" />
<text x="145" y="182" fill="#a855f7" font-size="9.5" font-weight="bold">Pt 7 (Sbal_c)</text>

<circle cx="215" cy="290" r="5" fill="#0ea5e9" stroke="#0f172a" stroke-width="1.5" />
<text x="145" y="295" fill="#0ea5e9" font-size="9.5" font-weight="bold">Pt 6 (Lat Peak)</text>

<circle cx="225" cy="265" r="5" fill="#eab308" stroke="#0f172a" stroke-width="1.5" />
<text x="145" y="262" fill="#eab308" font-size="9.5" font-weight="bold">Pt 9 (Apex)</text>

<!-- Equalizing Triangle on Lateral Element -->
<polygon points="215,290 225,265 235,285" fill="#eab30855" stroke="#eab308" stroke-width="2" />
<text x="242" y="275" fill="#eab308" font-size="9.5" font-weight="bold">h_&#916; = &#916;h</text>

<!-- Noordhoff Triangle (Pt 10) -->
<circle cx="210" cy="325" r="4" fill="#ec4899" stroke="#0f172a" stroke-width="1.5" />
<text x="132" y="330" fill="#ec4899" font-size="9.5" font-weight="bold">Pt 10 (Noordhoff)</text>
<polygon points="215,290 210,325 225,320" fill="#ec489944" stroke="#ec4899" stroke-width="1.5" />

<!-- Advancement Vector Arrow (Pt 6 -> Pt 4 and Pt 9 -> Pt 8) -->
<path d="M 242 278 Q 280 262 318 276" stroke="#38bdf8" stroke-width="2" stroke-dasharray="3,3" marker-end="url(#fArrowBlue)" />

<!-- Mathematical Formulation Callout Box on Right -->
<rect x="525" y="145" width="220" height="210" rx="8" fill="#111c34" stroke="#1e293b" stroke-width="1.5" />
<text x="540" y="170" fill="#f8fafc" font-size="11" font-weight="bold">Fisher Mathematical Law:</text>
<text x="540" y="193" fill="#38bdf8" font-size="9.5">h_nc = d(Pt 1, Pt 2)</text>
<text x="540" y="211" fill="#f43f5e" font-size="9.5">h_c  = d(Pt 5, Pt 4)</text>
<line x1="540" y1="221" x2="725" y2="221" stroke="#334155" stroke-width="1" />
<text x="540" y="240" fill="#eab308" font-size="10.5" font-weight="bold">h_&#916; = h_nc - h_c</text>
<text x="540" y="260" fill="#cbd5e1" font-size="9">Back-cut triangle (Pt 8-9)</text>
<text x="540" y="274" fill="#cbd5e1" font-size="9">restores vertical symmetry</text>
<text x="540" y="288" fill="#cbd5e1" font-size="9">without crossing the</text>
<text x="540" y="302" fill="#cbd5e1" font-size="9">anatomical philtral ridge.</text>
<text x="540" y="325" fill="#4ade80" font-size="8.5" font-style="italic">Fisher DM (PRS 2005)</text>

<!-- Footer Legend -->
<rect x="35" y="398" width="690" height="36" rx="8" fill="#1e293b" />
<text x="50" y="421" fill="#94a3b8" font-size="9.5">
  <tspan fill="#38bdf8" font-weight="bold">&#9632; Non-cleft Subunit (Pts 1,2)</tspan>  |  
  <tspan fill="#f43f5e" font-weight="bold">&#9632; Cleft Defect (Pts 4,5)</tspan>  |  
  <tspan fill="#eab308" font-weight="bold">&#9632; Equalizing Triangle (Pts 8,9: h_&#916;)</tspan>  |  
  <tspan fill="#ec4899" font-weight="bold">&#9632; Noordhoff Triangle (Pt 10)</tspan>
</text>
</svg>"""
    return "\n".join(line.strip() for line in svg.splitlines() if line.strip())



# =============================================================================
# 2. ĐỊNH NGHĨA 8 CHỈ SỐ ĐO ĐẠC LÂM SÀNG VSP CỐT LÕI
# =============================================================================

CLEFT_METRICS_INFO: Dict[str, Dict[str, Any]] = {
    "cleft_width_mm": {
        "name_vi": "Độ Rộng Khe Hở Môi",
        "name_en": "Cleft Lip Gap / Width",
        "symbol": "CW",
        "unit": "mm",
        "formula": "d(Cph_cleft, Cph_noncleft)",
        "normal_range": "0.0 mm (Môi liền)",
        "mild": "< 6.0 mm (Hẹp / Không hoàn toàn)",
        "moderate": "6.0 - 11.0 mm (Trung bình)",
        "severe": "> 11.0 mm (Rộng / Hoàn toàn)",
        "clinical_significance": "Xác định mức độ thiếu hổng mô mềm và sức căng cơ vòng môi khi phẫu thuật đóng kín.",
        "surgical_impact": "Nếu CW > 10mm, có chỉ định nắn chỉnh hình xương ổ răng tiền phẫu (NAM) trước mổ để thu hẹp khe hở.",
    },
    "philtrum_deficit_mm": {
        "name_vi": "Độ Hụt Chiều Dài Nhân Trung Bên Hở",
        "name_en": "Philtrum Height Disparity",
        "symbol": "Δh",
        "unit": "mm",
        "formula": "|h_noncleft - h_cleft| = |d(Sn, Cph_nc) - d(Sn, Cph_c)|",
        "normal_range": "0.0 - 0.5 mm (Cân đối)",
        "mild": "0.5 - 2.0 mm",
        "moderate": "2.0 - 4.5 mm",
        "severe": "> 4.5 mm",
        "clinical_significance": "Chỉ số vàng đánh giá độ co rút của gờ nhân trung bên dị tật.",
        "surgical_impact": "Quyết định kích thước cung xoay vạt Millard hoặc chiều cao tam giác hạ vạt Fisher để đưa đỉnh cung Cupid xuống đều.",
    },
    "columella_deviation_deg": {
        "name_vi": "Góc Lệch Trục Trụ Mũi",
        "name_en": "Columella Tilt / Deviation",
        "symbol": "θ_col",
        "unit": "độ (°)",
        "formula": "∠((Sn -> Cm), Mặt phẳng dọc giữa N - Sn)",
        "normal_range": "0° - 3° (Thẳng đứng)",
        "mild": "3° - 10° (Lệch nhẹ)",
        "moderate": "10° - 20° (Lệch vừa)",
        "severe": "> 20° (Lệch nặng sang bên lành)",
        "clinical_significance": "Do mất cơ vòng môi bên hở, trụ mũi bị cơ bên lành kéo lệch mạnh, làm vẹo vách ngăn mũi.",
        "surgical_impact": "Hướng dẫn mức độ giải phóng chân trụ mũi và bóc tách sụn cánh mũi bên hở (Primary Cleft Rhinoplasty).",
    },
    "alar_width_ratio": {
        "name_vi": "Tỷ Lệ Bất Đối Xứng Cánh Mũi",
        "name_en": "Alar Width Ratio",
        "symbol": "R_alar",
        "unit": "lần (x)",
        "formula": "d(Sn, Al_cleft) / d(Sn, Al_noncleft)",
        "normal_range": "0.95 - 1.05x (Cân xứng)",
        "mild": "1.05 - 1.20x",
        "moderate": "1.20 - 1.40x",
        "severe": "> 1.40x (Cánh mũi bẹp dẹt nghiêm trọng)",
        "clinical_significance": "Cánh mũi bên hở thường bị kéo bẹp phẳng, lỗ mũi nằm ngang thay vì hình quả lê đứng.",
        "surgical_impact": "Chỉ định kỹ thuật khâu treo sụn cánh mũi (Alar suspension suture) vào sụn bên trên để tạo lại vòm cong.",
    },
    "columella_length_mm": {
        "name_vi": "Chiều Dài Trụ Mũi",
        "name_en": "Columella Length",
        "symbol": "CL",
        "unit": "mm",
        "formula": "d(Sn, Cm)",
        "normal_range": "4.5 - 7.5 mm (Trẻ nhũ nhi)",
        "mild": "4.0 - 4.5 mm",
        "moderate": "3.0 - 4.0 mm",
        "severe": "< 3.0 mm (Trụ mũi cực ngắn, thường gặp trong khe hở 2 bên)",
        "clinical_significance": "Đánh giá sự phát triển mô nâng đỡ đầu mũi.",
        "surgical_impact": "Trong khe hở hai bên, chỉ số này quyết định nhu cầu kéo dài trụ mũi bằng vạt Fork hoặc vạt nâng chóp mũi.",
    },
    "nasal_projection_mm": {
        "name_vi": "Độ Nhô Chóp Mũi",
        "name_en": "Nasal Tip Projection",
        "symbol": "NTP",
        "unit": "mm",
        "formula": "Khoảng cách vuông góc từ mặt phẳng trán-môi đến Pronasale (Prn)",
        "normal_range": "8.5 - 13.0 mm (Trẻ em)",
        "mild": "7.5 - 8.5 mm",
        "moderate": "6.0 - 7.5 mm",
        "severe": "< 6.0 mm (Chóp mũi sụp phẳng)",
        "clinical_significance": "Độ nhô của đỉnh tháp mũi so với mặt phẳng nền mặt.",
        "surgical_impact": "Đánh giá hiệu quả nâng vòm sụn chóp mũi trong chỉnh hình mũi thì đầu.",
    },
    "vermilion_mismatch_mm": {
        "name_vi": "Độ Chênh Dày Bờ Môi Đỏ",
        "name_en": "Vermilion Thickness Disparity",
        "symbol": "Δv",
        "unit": "mm",
        "formula": "|d(Cph_c, Sto_c) - d(Cph_nc, Sto_nc)|",
        "normal_range": "0.0 - 0.5 mm",
        "mild": "0.5 - 1.2 mm",
        "moderate": "1.2 - 2.5 mm",
        "severe": "> 2.5 mm",
        "clinical_significance": "Đo độ mỏng dải môi đỏ bên bờ khe hở so với bên lành.",
        "surgical_impact": "Hướng dẫn tạo hình vạt niêm mạc xoay (Noordhoff's vermilion flap) để bù đắp viền môi đầy đặn, không bị khuyết rãnh.",
    },
    "cupid_tilt_deg": {
        "name_vi": "Góc Nghiêng Cung Cupid",
        "name_en": "Cupid's Bow Tilt Angle",
        "symbol": "α_bow",
        "unit": "độ (°)",
        "formula": "Góc giữa đường nối (cphi_R - cphi_L) và đường ngang hai mắt (En_R - En_L)",
        "normal_range": "0° - 3° (Nằm ngang song song hai mắt)",
        "mild": "3° - 8°",
        "moderate": "8° - 15°",
        "severe": "> 15° (Đỉnh cung Cupid bên hở bị kéo xếch lên cao)",
        "clinical_significance": "Biểu thị độ xếch của cung Cupid do thiếu hổng chiều cao nhân trung bên hở.",
        "surgical_impact": "Cần hạ đỉnh bên hở cho đến khi góc tilt đạt < 3°.",
    },
    "philtrum_column_deficit_mm": {
        "name_vi": "Độ Hụt Chiều Cao Cột Nhân Trung (cphs - cphi)",
        "name_en": "Philtral Column Height Deficit (cphs - cphi)",
        "symbol": "Δh_col",
        "unit": "mm",
        "formula": "|d(cphs_nc, cphi_nc) - d(cphs_c, cphi_c)|",
        "normal_range": "0.0 - 0.5 mm (Cân xứng hai bên)",
        "mild": "0.5 - 2.0 mm",
        "moderate": "2.0 - 4.0 mm",
        "severe": "> 4.0 mm",
        "clinical_significance": "Đo chính xác mức độ co rút theo chiều dọc của cột gờ nhân trung giải phẫu từ chân trụ mũi (cphs) xuống đỉnh cung Cupid (cphi) theo chuẩn Farkas & Mulliken (Hình 5-1).",
        "surgical_impact": "Quyết định kích thước vạt tam giác da xoay hạ (Fisher back-cut / Millard rotation) để hạ đỉnh cung Cupid bên hở xuống ngang bằng bên lành.",
    },
    "columella_height_diff_mm": {
        "name_vi": "Độ Chênh Chiều Cao Vòm Trụ Mũi (c - sn)",
        "name_en": "Columellar Arch Height Asymmetry (c - sn)",
        "symbol": "Δc",
        "unit": "mm",
        "formula": "|d(c_nc, sn) - d(c_c, sn)|",
        "normal_range": "0.0 - 0.6 mm",
        "mild": "0.6 - 1.5 mm",
        "moderate": "1.5 - 3.0 mm",
        "severe": "> 3.0 mm (Sụp vòm trụ mũi nặng)",
        "clinical_significance": "Đo mức độ sụp của vòm sụn trụ mũi và đỉnh lỗ mũi bên khuyết hổng so với bên lành theo góc nhìn đáy mũi (Farkas & Mulliken Hình 5-2).",
        "surgical_impact": "Hướng dẫn kỹ thuật bóc tách giải phóng sụn cánh mũi lớn bên hở và cố định treo sụn vào sụn vách ngăn.",
    },
}


# =============================================================================
# 3. SƠ ĐỒ VECTOR SVG MINH HỌA GIẢI PHẪU MỐC KHE HỞ MÔI TƯƠNG TÁC
# =============================================================================

def generate_cleft_anatomy_svg_diagram(
    cleft_type: str = "unilateral_right",
    highlight_landmark: Optional[str] = None,
    width: int = 760,
    height: int = 500,
) -> str:
    """
    Sinh sơ đồ giải phẫu vector SVG chất lượng cao, trực quan và sắc nét,
    mô tả rõ các mốc giải phẫu mũi - môi khe hở và các vector đo đạc VSP.
    """
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="100%" height="auto" style="border-radius: 12px; background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%); box-shadow: 0 8px 24px rgba(0,0,0,0.25);">
      <defs>
        <marker id="arrowRed" viewBox="0 0 10 10" refX="5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 1 L 10 5 L 0 9 z" fill="#f87171" />
        </marker>
        <marker id="arrowYellow" viewBox="0 0 10 10" refX="5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 1 L 10 5 L 0 9 z" fill="#fbbf24" />
        </marker>
      </defs>

      <!-- Khung tiêu đề góc -->
      <text x="24" y="36" fill="#94a3b8" font-size="13" font-weight="600" font-family="-apple-system, BlinkMacSystemFont, Segoe UI, Roboto, sans-serif" letter-spacing="0.5">SƠ ĐỒ GIẢI PHẪU MỐC KHE HỞ MÔI VÀ VECTOR ĐO ĐẠC VSP (FARKAS &amp; UPV STANDARD)</text>
      <text x="24" y="56" fill="#cbd5e1" font-size="11" font-family="-apple-system, BlinkMacSystemFont, Segoe UI, Roboto, sans-serif">Bên hở (Cleft Side: Phải) ── Trục đối xứng Mid-sagittal ── Bên lành (Non-Cleft Side: Trái)</text>

      <!-- Đường trục giữa Mid-sagittal Reference Axis -->
      <line x1="380" y1="75" x2="380" y2="440" stroke="#22c55e" stroke-width="2" stroke-dasharray="6,4" opacity="0.75" />
      <text x="385" y="90" fill="#4ade80" font-size="10.5" font-weight="bold" font-family="monospace">TRỤC ĐỐI XỨNG DỌC GIỮA (N - Sn)</text>

      <!-- Đường chuẩn ngang hai khóe mắt (Horizontal Reference Axis) -->
      <line x1="160" y1="120" x2="600" y2="120" stroke="#38bdf8" stroke-width="1.5" stroke-dasharray="4,4" opacity="0.6" />
      <text x="608" y="124" fill="#38bdf8" font-size="10" font-family="monospace">TRỤC NGANG HAI MẮT (En_R - En_L)</text>

      <!-- Sống mũi -->
      <path d="M 380 100 Q 375 160 370 210 Q 365 240 375 250" fill="none" stroke="#475569" stroke-width="2.5" />
      
      <!-- Cánh mũi bên lành (Trái) - Vòm cong bình thường -->
      <path d="M 380 250 Q 425 245 455 270 Q 470 295 440 315 Q 410 320 395 300" fill="none" stroke="#38bdf8" stroke-width="3" />
      
      <!-- Cánh mũi bên hở (Phải) - Bẹp dẹt, dạt sang bên (Alar Slump &amp; Flattening) -->
      <path d="M 370 250 Q 315 255 275 285 Q 260 310 290 325 Q 330 330 350 295" fill="none" stroke="#ef4444" stroke-width="3" />

      <!-- Trụ mũi bị lệch vẹo sang bên lành -->
      <path d="M 380 300 L 370 250" stroke="#f59e0b" stroke-width="3.5" stroke-linecap="round" />
      <line x1="380" y1="300" x2="365" y2="250" stroke="#fbbf24" stroke-width="2" stroke-dasharray="3,3" />

      <!-- Môi trên: Mảnh bên lành (Medial Lip Element - Left) -->
      <path d="M 380 300 Q 410 305 440 315 L 430 365 Q 415 375 395 375 Q 380 375 380 380" fill="none" stroke="#38bdf8" stroke-width="3" />

      <!-- Khe hở môi đỏ (Cleft Gap) -->
      <!-- Vạt bên hở (Lateral Lip Element - Right) bị co rút lên cao -->
      <path d="M 290 325 Q 305 340 325 350 Q 320 375 270 385 L 250 380" fill="none" stroke="#ef4444" stroke-width="3" />

      <!-- Bờ môi đỏ dưới (Lower Lip) liền lạc -->
      <path d="M 250 380 Q 380 435 510 380 Q 380 410 250 380 Z" fill="#334155" stroke="#64748b" stroke-width="2" opacity="0.6" />

      <!-- Vector đo CW giữa Cph_R và Cph_L -->
      <line x1="325" y1="350" x2="385" y2="375" stroke="#f87171" stroke-width="2.5" marker-start="url(#arrowRed)" marker-end="url(#arrowRed)" />
      <rect x="330" y="325" width="60" height="18" rx="4" fill="#991b1b" opacity="0.9" />
      <text x="360" y="338" fill="#fef2f2" font-size="9.5" font-weight="bold" text-anchor="middle" font-family="monospace">CW: Cleft Gap</text>

      <!-- Chiều dài nhân trung bên lành: Sn -> Cph_L -->
      <line x1="380" y1="300" x2="395" y2="375" stroke="#38bdf8" stroke-width="2" stroke-dasharray="3,3" />
      <text x="408" y="340" fill="#38bdf8" font-size="9.5" font-weight="bold" font-family="monospace">h_nc (Lành)</text>

      <!-- Chiều dài nhân trung bên hở: Sbal_R -> Cph_R (Co rút) -->
      <line x1="290" y1="325" x2="325" y2="350" stroke="#f87171" stroke-width="2" stroke-dasharray="3,3" />
      <text x="275" y="355" fill="#f87171" font-size="9.5" font-weight="bold" font-family="monospace">h_c (Hụt Δh)</text>

      <!-- Độ bẹp cánh mũi: Sn -> Al_R vs Sn -> Al_L -->
      <line x1="380" y1="300" x2="275" y2="285" stroke="#fbbf24" stroke-width="1.5" stroke-dasharray="2,2" />
      <line x1="380" y1="300" x2="455" y2="270" stroke="#38bdf8" stroke-width="1.5" stroke-dasharray="2,2" />

      <!-- En_R -->
      <circle cx="270" cy="120" r="5" fill="#38bdf8" stroke="#fff" stroke-width="1.5" />
      <text x="260" y="110" fill="#38bdf8" font-size="11" font-weight="bold">En_R (#133)</text>

      <!-- En_L -->
      <circle cx="490" cy="120" r="5" fill="#38bdf8" stroke="#fff" stroke-width="1.5" />
      <text x="485" y="110" fill="#38bdf8" font-size="11" font-weight="bold">En_L (#362)</text>

      <!-- N (Nasion) -->
      <circle cx="380" cy="100" r="5.5" fill="#22c55e" stroke="#fff" stroke-width="2" />
      <text x="390" y="104" fill="#4ade80" font-size="11.5" font-weight="bold">N (Nasion #168)</text>

      <!-- Prn (Pronasale) -->
      <circle cx="370" cy="245" r="7" fill="#ef4444" stroke="#fff" stroke-width="2" />
      <text x="300" y="248" fill="#f87171" font-size="12" font-weight="bold">Prn (Pronasale #1)</text>

      <!-- Cm -->
      <circle cx="372" cy="268" r="5" fill="#f59e0b" stroke="#fff" stroke-width="1.5" />
      <text x="382" y="272" fill="#fbbf24" font-size="10.5" font-weight="bold">Cm (#4)</text>

      <!-- Highest point of columella: c_R & c_L (Farkas Figs 5-1 & 5-2) -->
      <circle cx="360" cy="265" r="4.5" fill="#ef4444" stroke="#fff" stroke-width="1.5" />
      <text x="305" y="268" fill="#f87171" font-size="10" font-weight="bold">c_R (#94)</text>
      <circle cx="388" cy="260" r="4.5" fill="#38bdf8" stroke="#fff" stroke-width="1.5" />
      <text x="396" y="263" fill="#38bdf8" font-size="10" font-weight="bold">c_L (#324)</text>

      <!-- Sn (Subnasale) -->
      <circle cx="380" cy="300" r="6" fill="#10b981" stroke="#fff" stroke-width="2" />
      <text x="388" y="315" fill="#34d399" font-size="11" font-weight="bold">Sn (#2)</text>

      <!-- Đường ngang qua Subnasale (sn horizontal line) -->
      <line x1="300" y1="300" x2="460" y2="300" stroke="#64748b" stroke-width="1" stroke-dasharray="3,3" opacity="0.6" />

      <!-- Crista philtri superior: cphs_R & cphs_L (Top of philtral column at sn line) -->
      <circle cx="355" cy="300" r="5" fill="#ef4444" stroke="#fff" stroke-width="1.5" />
      <text x="290" y="295" fill="#f87171" font-size="10" font-weight="bold">cphs_R (#39)</text>
      <circle cx="405" cy="300" r="5" fill="#38bdf8" stroke="#fff" stroke-width="1.5" />
      <text x="412" y="295" fill="#38bdf8" font-size="10" font-weight="bold">cphs_L (#269)</text>

      <!-- Philtral columns (cphs -> cphi) -->
      <line x1="355" y1="300" x2="325" y2="350" stroke="#f87171" stroke-width="2" stroke-dasharray="3,3" />
      <line x1="405" y1="300" x2="395" y2="375" stroke="#38bdf8" stroke-width="2" stroke-dasharray="3,3" />

      <!-- Al_R -->
      <circle cx="275" cy="285" r="5" fill="#ef4444" stroke="#fff" stroke-width="1.5" />
      <text x="215" y="285" fill="#f87171" font-size="11" font-weight="bold">Al_R (#102)</text>

      <!-- Al_L -->
      <circle cx="455" cy="270" r="5" fill="#38bdf8" stroke="#fff" stroke-width="1.5" />
      <text x="465" y="272" fill="#38bdf8" font-size="11" font-weight="bold">Al_L (#331)</text>

      <!-- Sbal_R -->
      <circle cx="290" cy="325" r="5" fill="#ef4444" stroke="#fff" stroke-width="1.5" />
      <text x="225" y="328" fill="#f87171" font-size="11" font-weight="bold">Sbal_R (#64)</text>

      <!-- Sbal_L -->
      <circle cx="440" cy="315" r="5" fill="#38bdf8" stroke="#fff" stroke-width="1.5" />
      <text x="448" y="320" fill="#38bdf8" font-size="11" font-weight="bold">Sbal_L (#294)</text>

      <!-- cphi_R (Crista philtri inferior / Cph_R) -->
      <circle cx="325" cy="350" r="6.5" fill="#ef4444" stroke="#fff" stroke-width="2" />
      <text x="235" y="365" fill="#f87171" font-size="11" font-weight="bold">cphi_R (Cph_R #37)</text>

      <!-- cphi_L (Crista philtri inferior / Cph_L) -->
      <circle cx="395" cy="375" r="6" fill="#8b5cf6" stroke="#fff" stroke-width="2" />
      <text x="405" y="380" fill="#c084fc" font-size="11" font-weight="bold">cphi_L (Cph_L #267)</text>

      <!-- Ls -->
      <circle cx="380" cy="380" r="4.5" fill="#ec4899" stroke="#fff" stroke-width="1.5" />
      <text x="375" y="398" fill="#f472b6" font-size="10.5" font-weight="bold">Ls (#0)</text>

      <!-- Ch_R & Ch_L -->
      <circle cx="250" cy="380" r="5" fill="#a855f7" stroke="#fff" stroke-width="1.5" />
      <text x="195" y="385" fill="#c084fc" font-size="11" font-weight="bold">Ch_R (#61)</text>
      <circle cx="510" cy="380" r="5" fill="#a855f7" stroke="#fff" stroke-width="1.5" />
      <text x="518" y="385" fill="#c084fc" font-size="11" font-weight="bold">Ch_L (#291)</text>

      <!-- Sto -->
      <circle cx="380" cy="395" r="4" fill="#f43f5e" stroke="#fff" stroke-width="1.5" />
      <text x="390" y="405" fill="#fb7185" font-size="10" font-weight="bold">Sto (#13)</text>

      <!-- Ghi chú chân trang -->
      <rect x="24" y="450" width="712" height="34" rx="6" fill="#1e293b" stroke="#334155" stroke-width="1" />
      <circle cx="42" cy="467" r="5" fill="#ef4444" />
      <text x="54" y="471" fill="#cbd5e1" font-size="11">Mốc vùng dị tật / bên hở</text>
      <circle cx="210" cy="467" r="5" fill="#38bdf8" />
      <text x="222" y="471" fill="#cbd5e1" font-size="11">Mốc đối chứng bên lành</text>
      <circle cx="380" cy="467" r="5" fill="#22c55e" />
      <text x="392" y="471" fill="#cbd5e1" font-size="11">Đường đối xứng dọc giữa</text>
      <circle cx="550" cy="467" r="5" fill="#f59e0b" />
      <text x="562" y="471" fill="#cbd5e1" font-size="11">Trục lệch trụ mũi &amp; Vector VSP</text>
    </svg>"""
    # Làm sạch toàn bộ khoảng trắng thừa và dòng trống để Markdown parser không hiểu nhầm là khối mã nguồn (code block)
    return "".join(line.strip() for line in svg.splitlines() if line.strip())


# =============================================================================
# 4. CA LÂM SÀNG MẪU CHUẨN ĐỐI CHỨNG (BENCHMARK CLINICAL CASE)
# =============================================================================

def get_cleft_benchmark_case() -> Dict[str, Any]:
    """
    Trả về bộ số liệu ca lâm sàng mẫu chuẩn đối chứng (Unilateral Complete Cleft Lip - Trẻ 5 tháng tuổi).
    Phục vụ đào tạo, tra cứu và đối sánh khi người dùng chưa tải video thực tế lên.
    """
    # Khởi tạo mảng 478 mốc 3D giả lập (đơn vị mm) cho ca benchmark
    pts = np.zeros((478, 3), dtype=np.float64)
    pts[168] = [0.0, 35.0, 5.0]     # N (Nasion)
    pts[1]   = [0.0, 10.0, 15.0]    # Prn (Pronasale)
    pts[4]   = [-2.0, 5.0, 10.0]    # Cm (Columella)
    pts[2]   = [0.0, 0.0, 0.0]      # Sn (Subnasale)
    pts[94]  = [-3.2, 5.8, 11.2]   # c_R (Highest point of columella right)
    pts[324] = [2.8, 7.2, 11.8]    # c_L (Highest point of columella left)
    pts[39]  = [-3.8, 0.0, 0.8]    # cphs_R (Crista philtri superior right)
    pts[269] = [3.8, 0.0, 0.8]     # cphs_L (Crista philtri superior left)
    pts[133] = [-13.75, 30.0, 0.0]  # En_R
    pts[362] = [13.75, 30.0, 0.0]   # En_L
    pts[102] = [-21.4, 3.0, 2.0]    # Al_R (cleft - dạt ra ngoài)
    pts[331] = [15.5, 3.0, 2.0]     # Al_L (non-cleft)
    pts[64]  = [-12.0, -1.0, 0.0]   # Sbal_R
    pts[294] = [8.5, -1.0, 0.0]     # Sbal_L
    pts[37]  = [-6.2, -7.8, 1.0]    # cphi_R / Cph_R (cleft peak - co rút)
    pts[267] = [6.2, -11.6, 1.0]    # cphi_L / Cph_L (non-cleft peak)
    pts[0]   = [0.0, -10.0, 2.0]    # Ls
    pts[13]  = [0.0, -12.5, 0.0]    # Sto
    pts[17]  = [0.0, -16.0, 0.0]    # Li
    pts[61]  = [-22.0, -14.0, -3.0] # Ch_R
    pts[291] = [22.0, -14.0, -3.0]  # Ch_L
    pts[199] = [0.0, -35.0, 5.0]    # Pog

    return {
        "case_id": "CLP-BENCHMARK-01",
        "patient_type": "Bệnh nhi 5 tháng tuổi (Khe hở môi - hàm ếch toàn bộ bên Phải)",
        "cleft_side": "Phải (Right)",
        "landmarks_478": pts,
        "landmarks_3d": pts,
        "metrics": {
            "cleft_width_mm": 12.4,
            "philtrum_deficit_mm": 3.8,
            "philtrum_noncleft_mm": 11.6,
            "philtrum_cleft_mm": 7.8,
            "philtrum_column_deficit_mm": 3.8,
            "philtrum_column_noncleft_mm": 11.6,
            "philtrum_column_cleft_mm": 7.8,
            "columella_height_diff_mm": 1.4,
            "columella_height_cleft_mm": 5.8,
            "columella_height_noncleft_mm": 7.2,
            "philtrum_superior_width_mm": 7.6,
            "columella_apex_width_mm": 6.0,
            "columella_deviation_deg": 22.5,
            "alar_width_ratio": 1.38,
            "alar_width_cleft_mm": 21.4,
            "alar_width_noncleft_mm": 15.5,
            "columella_length_mm": 4.1,
            "nasal_projection_mm": 8.2,
            "vermilion_mismatch_mm": 2.1,
            "cupid_tilt_deg": 14.8,
            "intercanthal_distance_mm": 27.5,
        },
        "surgical_vsp_recommendations": [
            "Kỹ thuật phẫu thuật khuyến nghị: Phẫu thuật vạt giải phẫu Fisher kết hợp chỉnh hình mũi thì đầu (Primary Cleft Rhinoplasty).",
            "Độ hạ vạt nhân trung cần thiết: Hạ đỉnh cung Cupid bên hở xuống ít nhất 3.8 mm để ngang bằng với mốc Cph bên trái.",
            "Tái định vị chân cánh mũi phải (Sbal_R): Thu hẹp và xoay vào trong khoảng 5.9 mm (đưa alar ratio từ 1.38x về 1.05x).",
            "Giải phóng chân trụ mũi (Sn): Chỉnh góc lệch trụ mũi 22.5° về trục dọc giữa N-Sn (< 3°).",
            "Khâu đệm vạt niêm mạc Noordhoff dày 2.1 mm để chống khuyết lõm bờ môi đỏ.",
        ],
    }


# =============================================================================
# 5. TÍNH TOÁN 8 CHỈ SỐ MỐC KHE HỞ TỪ DỮ LIỆU BỆNH NHÂN THỰC TẾ
# =============================================================================

def compute_comprehensive_cleft_landmarks_analysis(
    landmarks_dict: Union[Dict, np.ndarray, None],
    scale_factor_mm_per_px: float = 1.0,
    cleft_side: str = "right",
) -> Dict[str, Any]:
    """
    Trích xuất tọa độ 3D thực tế của bệnh nhân và tính toán toàn bộ 8 chỉ số khe hở
    kèm phân loại mức độ nặng/nhẹ và hướng dẫn phẫu thuật tạo hình VSP.
    """
    if landmarks_dict is None:
        return {"success": False, "error": "Chưa có dữ liệu mốc 3D."}

    # Chuyển đổi sang mảng (N, 3)
    if isinstance(landmarks_dict, dict):
        try:
            pts = np.array([landmarks_dict[i] for i in range(478)], dtype=np.float64)
        except Exception:
            pts = np.array(list(landmarks_dict.values()), dtype=np.float64)
    else:
        pts = np.asarray(landmarks_dict, dtype=np.float64)

    if len(pts) < 468:
        return {"success": False, "error": f"Cần tối thiểu 468 mốc, hiện có {len(pts)} mốc."}

    # Chuẩn hóa về đơn vị milimet thực tế
    pts_mm = pts * scale_factor_mm_per_px

    def dist(idx1: int, idx2: int) -> float:
        return float(np.linalg.norm(pts_mm[idx1] - pts_mm[idx2]))

    # Xác định bên hở và bên lành
    is_right_cleft = (cleft_side.lower() in ["right", "phải", "phai", "r"])
    cph_c = 37 if is_right_cleft else 267
    cph_nc = 267 if is_right_cleft else 37
    sbal_c = 64 if is_right_cleft else 294
    sbal_nc = 294 if is_right_cleft else 64
    al_c = 102 if is_right_cleft else 331
    al_nc = 331 if is_right_cleft else 102
    cphs_c = 39 if is_right_cleft else 269
    cphs_nc = 269 if is_right_cleft else 39
    c_c = 94 if is_right_cleft else 324
    c_nc = 324 if is_right_cleft else 94

    # 1. Cleft Width
    cw = dist(cph_c, cph_nc)

    # 2. Philtrum Height
    h_nc = dist(2, cph_nc)
    h_c = dist(2, cph_c)
    philtrum_deficit = abs(h_nc - h_c)

    # 2b. True Anatomical Philtral Column Height (cphs -> cphi)
    philtrum_col_c = dist(cphs_c, cph_c)
    philtrum_col_nc = dist(cphs_nc, cph_nc)
    philtrum_col_deficit = abs(philtrum_col_nc - philtrum_col_c)

    # 3. Columella Deviation
    v_col = pts_mm[4] - pts_mm[2]
    v_mid = pts_mm[2] - pts_mm[168]
    n_col = np.linalg.norm(v_col[:2])
    n_mid = np.linalg.norm(v_mid[:2])
    if n_col > 1e-6 and n_mid > 1e-6:
        cos_theta = np.clip(np.dot(v_col[:2], v_mid[:2]) / (n_col * n_mid), -1.0, 1.0)
        col_dev = float(np.degrees(np.arccos(cos_theta)))
    else:
        col_dev = 0.0

    # 3b. Columella Height Asymmetry (c - sn)
    columella_h_c = dist(c_c, 2)
    columella_h_nc = dist(c_nc, 2)
    columella_h_diff = abs(columella_h_nc - columella_h_c)

    # 4. Alar Width Ratio
    w_al_c = dist(2, al_c)
    w_al_nc = dist(2, al_nc)
    alar_ratio = w_al_c / max(w_al_nc, 1e-4)

    # 5. Columella Length
    col_len = dist(2, 4)

    # 6. Nasal Tip Projection
    nasal_proj = dist(2, 1)

    # 7. Vermilion Mismatch
    v_c = dist(cph_c, 13)
    v_nc = dist(cph_nc, 13)
    vermilion_diff = abs(v_nc - v_c)

    # 8. Cupid Tilt
    v_bow = pts_mm[267] - pts_mm[37]
    v_eyes = pts_mm[362] - pts_mm[133]
    n_bow = np.linalg.norm(v_bow[:2])
    n_eyes = np.linalg.norm(v_eyes[:2])
    if n_bow > 1e-6 and n_eyes > 1e-6:
        cos_b = np.clip(np.dot(v_bow[:2], v_eyes[:2]) / (n_bow * n_eyes), -1.0, 1.0)
        cupid_tilt = float(np.degrees(np.arccos(cos_b)))
    else:
        cupid_tilt = 0.0

    severity = "Nhẹ (Mild)"
    if cw > 10.0 or philtrum_deficit > 4.0 or col_dev > 18.0:
        severity = "Nặng (Severe - Hoàn toàn)"
    elif cw > 6.0 or philtrum_deficit > 2.0 or col_dev > 10.0:
        severity = "Trung bình (Moderate)"

    return {
        "success": True,
        "cleft_side": "Phải" if is_right_cleft else "Trái",
        "severity": severity,
        "metrics": {
            "cleft_width_mm": round(cw, 2),
            "philtrum_deficit_mm": round(philtrum_deficit, 2),
            "philtrum_noncleft_mm": round(h_nc, 2),
            "philtrum_cleft_mm": round(h_c, 2),
            "philtrum_column_deficit_mm": round(philtrum_col_deficit, 2),
            "philtrum_column_noncleft_mm": round(philtrum_col_nc, 2),
            "philtrum_column_cleft_mm": round(philtrum_col_c, 2),
            "columella_height_diff_mm": round(columella_h_diff, 2),
            "columella_height_cleft_mm": round(columella_h_c, 2),
            "columella_height_noncleft_mm": round(columella_h_nc, 2),
            "philtrum_superior_width_mm": round(dist(39, 269), 2),
            "columella_apex_width_mm": round(dist(94, 324), 2),
            "columella_deviation_deg": round(col_dev, 2),
            "alar_width_ratio": round(alar_ratio, 2),
            "alar_width_cleft_mm": round(w_al_c, 2),
            "alar_width_noncleft_mm": round(w_al_nc, 2),
            "columella_length_mm": round(col_len, 2),
            "nasal_projection_mm": round(nasal_proj, 2),
            "vermilion_mismatch_mm": round(vermilion_diff, 2),
            "cupid_tilt_deg": round(cupid_tilt, 2),
            "intercanthal_distance_mm": round(dist(133, 362), 2),
        },
        "points_mm": {
            "Prn": pts_mm[1].tolist(),
            "Sn": pts_mm[2].tolist(),
            "Cm": pts_mm[4].tolist(),
            "c_R": pts_mm[94].tolist(),
            "c_L": pts_mm[324].tolist(),
            "cphs_R": pts_mm[39].tolist(),
            "cphs_L": pts_mm[269].tolist(),
            "cphi_R": pts_mm[37].tolist(),
            "cphi_L": pts_mm[267].tolist(),
            "Cph_R": pts_mm[37].tolist(),
            "Cph_L": pts_mm[267].tolist(),
            "Ls": pts_mm[0].tolist(),
            "Sbal_R": pts_mm[64].tolist(),
            "Sbal_L": pts_mm[294].tolist(),
            "Al_R": pts_mm[102].tolist(),
            "Al_L": pts_mm[331].tolist(),
            "Sto": pts_mm[13].tolist(),
            "Li": pts_mm[17].tolist(),
            "Ch_R": pts_mm[61].tolist(),
            "Ch_L": pts_mm[291].tolist(),
            "En_R": pts_mm[133].tolist(),
            "En_L": pts_mm[362].tolist(),
            "N": pts_mm[168].tolist(),
            "Pog": pts_mm[199].tolist(),
        }
    }


# =============================================================================
# 6. THÔNG TIN TIÊU CHUẨN ĐỊNH CHUẨN VẬT LÝ ARUCO PDF
# =============================================================================

ARUCO_PDF_METROLOGY_STANDARDS: Dict[str, Any] = {
    "files": [
        {
            "filename": "ARUCO_A4_8x30mm_8x15mm_HQ.pdf",
            "title": "Bộ Chuẩn ArUco A4 16 Markers (8 thẻ 30mm & 8 thẻ 15mm - Khuyến nghị)",
            "page_size": "A4 (210 x 297 mm)",
            "dpi": 300,
            "tolerance_mm": "± 0.05 mm",
            "forehead_spec": "8 thẻ 30.0 x 30.0 mm (Bước lưới 50.0 mm, IDs 0..7)",
            "cheek_chin_spec": "8 thẻ 15.0 x 15.0 mm (Bước lưới 30.0 mm, IDs 0..7)",
            "dictionary": "DICT_6X6_250",
            "usage": "In tỉ lệ 100% (Actual Size, không chọn 'Fit to printable area'). Tem 30mm dán trán, tem 15mm dán gò má và cằm.",
        },
        {
            "filename": "ARUCO_A4_6x30mm_6x15mm_HQ.pdf",
            "title": "Bộ Chuẩn ArUco A4 12 Markers (6 thẻ 30mm & 6 thẻ 15mm)",
            "page_size": "A4 (210 x 297 mm)",
            "dpi": 300,
            "tolerance_mm": "± 0.05 mm",
            "forehead_spec": "6 thẻ 30.0 x 30.0 mm (IDs 0..5)",
            "cheek_chin_spec": "6 thẻ 15.0 x 15.0 mm (IDs 0..5)",
            "dictionary": "DICT_6X6_250",
            "usage": "Thích hợp cho ca khám gọn nhẹ với số lượng tem dán tối thiểu.",
        },
    ],
    "scientific_validation": {
        "institution": "Polytechnic University of Valencia (UPV) Metrology & Craniofacial Surgical Protocols",
        "primary_citation": "Quispe-Enriquez OC, et al. Craniofacial 3D Morphometric Analysis with Smartphone-Based Photogrammetry. Sensors 2024; 24(1):230.",
        "accuracy_findings": "Sai số trung bình MAE đạt 0.22 ± 1.29 mm với ảnh tĩnh và 0.47 ± 1.43 mm với khung hình video smartphone.",
        "grade": "Hạng A (Đạt chuẩn nghiên cứu định lượng y sinh và phẫu thuật tạo hình sọ mặt)",
    },
    "key_references": [
        "Farkas LG. Anthropometry of the Head and Face. 2nd ed. New York: Raven Press; 1994.",
        "Millard DR. Cleft Craft: The Evolution of Its Surgery. Vol 1: The Unilateral Deformity. Boston: Little, Brown; 1976.",
        "Fisher DM. Unilateral cleft lip repair: an anatomical subunit approximation technique. Plast Reconstr Surg 2005; 116(1):61-71.",
        "Al-Rudainy D, et al. 3D surface imaging accuracy in children with cleft lip and palate. Eur J Orthod 2019; 41(5):465-472.",
        "Ayoub A, et al. A vision for 3D facial imaging in cleft lip and palate care. Cleft Palate Craniofac J 2021; 58(4):420-431.",
    ],
}
