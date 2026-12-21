"""Remove ArUco stickers from texture frames.

Interpolate skin color and lighting under each sticker, then transfer fine detail
from nearby uncovered skin. The repair estimates the appearance under the sticker.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import cv2
import numpy as np

try:
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla
    from scipy.spatial import cKDTree
    _SCIPY_AVAILABLE = True
except Exception:
    _SCIPY_AVAILABLE = False


def filter_genuine_face_markers(
    corners_list: Optional[List[np.ndarray]],
    marker_ids: Optional[List[int]],
    img_shape: Tuple[int, int],
) -> Tuple[List[np.ndarray], List[int]]:
    """
    Loc bo cac phat hien gia do nhieu gờ mat, nep nhan, hoac bong do tren mat:
    - Ty le canh ratio <= 2.25 (cho phep goc nghieng cua the ma khi quay dau).
    - Dien tich phai du lon de la the that tren khuon mat.
    - Toa do tam nam trong vung khuon mat / khung hinh (5% - 95%).
    """
    if not corners_list:
        return [], []
    h, w = img_shape[:2]
    min_area = max(160.0, 0.00030 * (h * w))

    valid_corners = []
    valid_ids = []

    for idx, c in enumerate(corners_list):
        pts = np.asarray(c).reshape(-1, 2).astype(np.float32)
        if len(pts) < 4:
            continue

        # 1. Ty le 4 canh (ArUco cho phep goc nghieng toi 2.25)
        sides = [
            np.linalg.norm(pts[0] - pts[1]),
            np.linalg.norm(pts[1] - pts[2]),
            np.linalg.norm(pts[2] - pts[3]),
            np.linalg.norm(pts[3] - pts[0]),
        ]
        s_min, s_max = min(sides), max(sides)
        ratio = s_max / max(1e-3, s_min)
        if ratio > 2.25:
            continue

        # 2. Dien tich toi thieu
        area = cv2.contourArea(pts.astype(np.int32))
        if area < min_area:
            continue

        # 3. Toa do tam trong khung hinh
        center = pts.mean(axis=0)
        cx, cy = center[0], center[1]
        if not (0.05 * w <= cx <= 0.95 * w and 0.05 * h <= cy <= 0.95 * h):
            continue

        mid = None
        if marker_ids is not None and idx < len(marker_ids):
            mid = int(marker_ids[idx])

        valid_corners.append(c)
        valid_ids.append(mid if mid is not None else idx)

    return valid_corners, valid_ids


def generate_marker_inpaint_mask(
    image: Union[np.ndarray, Tuple[int, int]],
    corners_list: Optional[List[np.ndarray]] = None,
    expansion_factor: float = 1.46,
    dilate_pixels: int = 5,
) -> np.ndarray:
    """
    Sinh mat na nhi phan om khit cac the ArUco kem bien mo rong bao phu vien giay trang va bang dinh.
    Bao ve tuyet doi moi duoi, chan toc va co ao khoi bi xam lan.
    """
    if isinstance(image, (tuple, list)):
        h, w = int(image[0]), int(image[1])
        img_arr = None
    else:
        h, w = image.shape[:2]
        img_arr = image

    mask = np.zeros((h, w), dtype=np.uint8)

    if corners_list is None or len(corners_list) == 0:
        return mask

    gray = cv2.cvtColor(img_arr, cv2.COLOR_BGR2GRAY) if img_arr is not None else None
    if img_arr is not None:
        b_chan, g_chan, r_chan = cv2.split(img_arr.astype(np.int32))
    else:
        b_chan = g_chan = r_chan = None

    for c in corners_list:
        pts = np.asarray(c).reshape(-1, 2).astype(np.float32)
        if len(pts) < 3:
            continue
        center = pts.mean(axis=0)

        # Base marker polygon is 100% guaranteed to be ArUco
        base_m = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(base_m, [pts.astype(np.int32)], 255)

        # Adaptive expansion based on facial zone and user expansion factor
        base_exp = max(float(expansion_factor), 1.48)
        is_cheek = (center[0] < w * 0.30) or (center[0] > w * 0.70)
        is_forehead = center[1] < h * 0.45
        cur_exp = max(base_exp, 1.50) if (is_forehead or is_cheek) else base_exp

        exp_pts = center + (pts - center) * cur_exp

        mask_black = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(mask_black, [exp_pts.astype(np.int32)], 255)

        if img_arr is not None:
            # Phát hiện thêm vùng băng dính / viền giấy trắng xung quanh tem
            sub_outer = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(sub_outer, [(center + (pts - center) * (cur_exp + 0.15)).astype(np.int32)], 255)
            bright = (sub_outer > 0) & (gray > 145) & (np.abs(r_chan - b_chan) < 35)
            num_labels, labels, _, _ = cv2.connectedComponentsWithStats(bright.astype(np.uint8))
            k_touch = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
            black_dil = cv2.dilate(mask_black, k_touch) > 0
            for lbl in range(1, num_labels):
                if np.any((labels == lbl) & black_dil):
                    mask_black[labels == lbl] = 255

        # Bo tròn góc viền bằng hình elip để triệt tiêu góc vuông / hộp cứng
        mask_black = cv2.dilate(mask_black, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))

        # Base marker polygon is never clipped
        mask_black = cv2.bitwise_or(mask_black, base_m)
        mask = cv2.bitwise_or(mask, mask_black)

    dil_k = min(max(dilate_pixels, 5), 11)
    mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dil_k * 2 + 1, dil_k * 2 + 1)))
    return mask


def solve_harmonic_marker_patch(
    roi_img: np.ndarray,
    roi_mask: np.ndarray,
    roi_skin: np.ndarray,
    downsample_factor: int = 2,
    anisotropic_wx: float = 1.0,
    anisotropic_wy: float = 1.0,
) -> np.ndarray:
    """
    Giai phuong trinh vi phan Harmonic roi rac (Anisotropic Laplace: w_x u_xx + w_y u_yy = 0) voi dieu kien bien Dirichlet:
    - Triet tieu hoan toan vet ran chu X / kim tu thap kim cuong von co o Fast Marching (cv2.inpaint).
    - Ho tro trong so di huong (w_x > w_y tren vung tran) de noi suy ngang muot ma theo van tran, khong bi keo bong den tu long may/chan toc.
    - Su dung cKDTree de chieu cac pixel bien bat thuong ve vung da lanh xung quanh.
    """
    h_roi, w_roi = roi_img.shape[:2]
    ds = downsample_factor if min(h_roi, w_roi) >= 120 else 1

    if ds > 1:
        small_img = cv2.resize(roi_img, (max(1, w_roi // ds), max(1, h_roi // ds)), interpolation=cv2.INTER_AREA)
        small_mask = cv2.resize(roi_mask, (max(1, w_roi // ds), max(1, h_roi // ds)), interpolation=cv2.INTER_NEAREST) > 0
        small_skin = cv2.resize(roi_skin.astype(np.uint8), (max(1, w_roi // ds), max(1, h_roi // ds)), interpolation=cv2.INTER_NEAREST) > 0
    else:
        small_img = roi_img.copy()
        small_mask = roi_mask > 0
        small_skin = roi_skin > 0

    hole_y, hole_x = np.where(small_mask)
    n_vars = len(hole_y)
    if n_vars == 0:
        return roi_img.copy()

    boundary_img = small_img.copy().astype(np.float32)
    valid_coords = np.where(small_skin & (~small_mask))
    if len(valid_coords[0]) < 10:
        valid_coords = np.where(~small_mask)

    if len(valid_coords[0]) > 0:
        tree = cKDTree(np.column_stack([valid_coords[0], valid_coords[1]]))
        k_dil = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        adj_boundary = cv2.dilate(small_mask.astype(np.uint8), k_dil) > 0
        adj_boundary = adj_boundary & (~small_mask)
        bad_adj = adj_boundary & (~small_skin)
        if np.any(bad_adj):
            bad_y, bad_x = np.where(bad_adj)
            _, nearest_idx = tree.query(np.column_stack([bad_y, bad_x]))
            for i, (by, bx) in enumerate(zip(bad_y, bad_x)):
                ny, nx = valid_coords[0][nearest_idx[i]], valid_coords[1][nearest_idx[i]]
                boundary_img[by, bx] = boundary_img[ny, nx]

    idx_map = -np.ones(small_mask.shape, dtype=int)
    idx_map[small_mask] = np.arange(n_vars)

    rows, cols, data = [], [], []
    rhs_b = np.zeros(n_vars, dtype=np.float32)
    rhs_g = np.zeros(n_vars, dtype=np.float32)
    rhs_r = np.zeros(n_vars, dtype=np.float32)

    wx = float(anisotropic_wx)
    wy = float(anisotropic_wy)
    diag_base = 2.0 * (wx + wy)

    H, W = small_mask.shape
    for k, (r, c) in enumerate(zip(hole_y, hole_x)):
        rows.append(k)
        cols.append(k)
        data.append(diag_base)
        for dr, dc, w_nb in [(-1, 0, wy), (1, 0, wy), (0, -1, wx), (0, 1, wx)]:
            nr, nc = r + dr, c + dc
            if 0 <= nr < H and 0 <= nc < W:
                if small_mask[nr, nc]:
                    rows.append(k)
                    cols.append(idx_map[nr, nc])
                    data.append(-w_nb)
                else:
                    rhs_b[k] += w_nb * boundary_img[nr, nc, 0]
                    rhs_g[k] += w_nb * boundary_img[nr, nc, 1]
                    rhs_r[k] += w_nb * boundary_img[nr, nc, 2]
            else:
                data[-1] -= w_nb

    A = sp.csr_matrix((data, (rows, cols)), shape=(n_vars, n_vars))
    RHS = np.column_stack([rhs_b, rhs_g, rhs_r])
    U = spla.spsolve(A, RHS)

    small_filled = boundary_img.copy()
    small_filled[hole_y, hole_x] = U

    if ds > 1:
        up_filled = cv2.resize(small_filled, (w_roi, h_roi), interpolation=cv2.INTER_CUBIC)
    else:
        up_filled = small_filled

    return up_filled


def _transfer_skin_detail(
    image: np.ndarray,
    core: np.ndarray,
    filled: np.ndarray,
    donor_skin: np.ndarray,
    seed: int,
) -> np.ndarray:
    """Quilt high-pass patches from uncovered skin, leaving the repaired lighting intact."""
    # Exclude donors whose patch or high-pass filter would touch the sticker or hair.
    radius = 8
    size = 2 * radius + 1
    filter_radius = 9
    safe_size = size + 2 * filter_radius
    safe = cv2.erode(donor_skin.astype(np.uint8), np.ones((safe_size, safe_size), np.uint8),
                     borderType=cv2.BORDER_CONSTANT, borderValue=0)
    donor_y, donor_x = np.nonzero(safe[::3, ::3])
    donor_y, donor_x = donor_y * 3, donor_x * 3
    detail = np.zeros_like(image, dtype=np.float32)
    if not len(donor_y):
        return detail

    pixels = image.astype(np.float32)
    low_pass = cv2.GaussianBlur(pixels, (19, 19), 3.0)
    high_pass = pixels - low_pass
    # Suppress isolated highlights and blemishes while retaining the local pore contrast.
    limit = np.percentile(np.abs(high_pass[donor_skin]), 90, axis=0)
    high_pass = np.clip(high_pass, -limit, limit)
    donor_colors = low_pass[donor_y, donor_x]
    # Taper each patch, then normalize by the combined weights' energy.
    window = np.hanning(size + 2)[1:-1].astype(np.float32)
    weights = np.outer(window, window)[:, :, None]
    energy = np.zeros_like(detail[:, :, :1])
    rng = np.random.default_rng(seed)
    x0, y0, width, height = cv2.boundingRect(core)
    for y in range(y0, y0 + height + radius, radius):
        for x in range(x0, x0 + width + radius, radius):
            dy0, dy1 = max(0, y - radius), min(image.shape[0], y + radius + 1)
            dx0, dx1 = max(0, x - radius), min(image.shape[1], x + radius + 1)
            if not np.any(core[dy0:dy1, dx0:dx1]):
                continue
            distance = (donor_x - x) ** 2 + 2 * (donor_y - y) ** 2
            color_delta = donor_colors - filled[min(y, image.shape[0] - 1), min(x, image.shape[1] - 1)]
            distance = distance + 8 * np.sum(color_delta ** 2, axis=1)
            pool = min(len(distance), 48)
            donor = rng.choice(np.argpartition(distance, pool - 1)[:pool])
            sy, sx = donor_y[donor], donor_x[donor]
            area = np.s_[dy0:dy1, dx0:dx1]
            local_weights = weights[dy0 - y + radius:dy1 - y + radius, dx0 - x + radius:dx1 - x + radius]
            patch = high_pass[sy + dy0 - y:sy + dy1 - y, sx + dx0 - x:sx + dx1 - x]
            detail[area] += local_weights * patch
            energy[area] += local_weights ** 2
    return detail / np.sqrt(np.maximum(energy, 1e-4))


def detect_undecoded_sticker_quads_on_skin(
    img: np.ndarray,
    existing_corners: Optional[List[np.ndarray]] = None,
) -> List[np.ndarray]:
    """
    Phat hien bo sung cac tem ArUco tren da mat (tran, 2 ma, cam) bi nghieng goc lon hoac mo nhe
    khien bo giai ma nhi phan ArucoDetector bo sot:
    - Tim khoi tu giac toi mau (black ArUco body) co do dac cao (solidity > 0.78),
      nam ben trong vien giay trang sang (bright white sticker margin) va bao quanh boi da am (R > B + 6).
    - Tuyet doi khong cham vao mat, long may, lo mui hay toc (vi khong co vien giay trang bao quanh khoi vuong den tren da).
    """
    if img is None or img.size == 0:
        return []
    h, w = img.shape[:2]
    existing_centers = []
    if existing_corners:
        for c in existing_corners:
            pts = np.asarray(c).reshape(-1, 2)
            if len(pts) >= 3:
                existing_centers.append(pts.mean(axis=0))

    if len(existing_centers) >= 4:
        return []

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
    b_chan, g_chan, r_chan = cv2.split(img.astype(np.int32)) if len(img.shape) == 3 else (gray, gray, gray)

    # Bounding region of interest: central face column (15%..85% X, 12%..88% Y)
    x_min_roi, x_max_roi = int(0.15 * w), int(0.85 * w)
    y_min_roi, y_max_roi = int(0.12 * h), int(0.88 * h)
    if existing_centers:
        ec_arr = np.array(existing_centers)
        x_min_roi = max(int(0.10 * w), int(np.min(ec_arr[:, 0]) - 0.35 * w))
        x_max_roi = min(int(0.90 * w), int(np.max(ec_arr[:, 0]) + 0.35 * w))
        y_min_roi = max(int(0.08 * h), int(np.min(ec_arr[:, 1]) - 0.40 * h))
        y_max_roi = min(int(0.92 * h), int(np.max(ec_arr[:, 1]) + 0.45 * h))

    extra_quads = []
    min_area = max(220.0, 0.00022 * (h * w))
    max_area = 0.025 * (h * w)

    # Multi-threshold dark region scan for black ArUco inner square
    for thresh_val in [68, 85]:
        dark_mask = (gray < thresh_val).astype(np.uint8) * 255
        # Close internal white bits inside the 6x6 ArUco grid so the black square forms one solid connected component
        k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
        dark_closed = cv2.morphologyEx(dark_mask, cv2.MORPH_CLOSE, k_close)
        contours, _ = cv2.findContours(dark_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < min_area or area > max_area:
                continue
            hull = cv2.convexHull(cnt)
            hull_area = max(1.0, cv2.contourArea(hull))
            solidity = area / hull_area
            if solidity < 0.78:
                continue

            rect = cv2.minAreaRect(hull)
            (cx, cy), (rw, rh), _ = rect
            if min(rw, rh) < 14.0:
                continue
            aspect = max(rw, rh) / max(1e-3, min(rw, rh))
            if aspect > 2.25:
                continue
            if not (x_min_roi <= cx <= x_max_roi and y_min_roi <= cy <= y_max_roi):
                continue

            # Skip if already covered by an existing marker
            if any(np.linalg.norm(np.array([cx, cy]) - ec) < max(rw, rh) * 1.15 for ec in existing_centers):
                continue

            box = cv2.boxPoints(rect).astype(np.float32)
            center = np.array([cx, cy], dtype=np.float32)

            # Check 1: Must have a bright white paper border immediately around the dark quad (1.02x .. 1.48x)
            m_inner = np.zeros((h, w), dtype=np.uint8)
            m_white_ring = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(m_inner, [(center + (box - center) * 1.02).astype(np.int32)], 255)
            cv2.fillPoly(m_white_ring, [(center + (box - center) * 1.48).astype(np.int32)], 255)
            ring_white = (m_white_ring > 0) & (m_inner == 0)
            if np.count_nonzero(ring_white) < 20:
                continue
            white_pixels = ring_white & (gray > 145) & (np.abs(r_chan - b_chan) < 42)
            white_ratio = float(np.count_nonzero(white_pixels)) / float(np.count_nonzero(ring_white))
            if white_ratio < 0.28:
                continue

            # Check 2: Outer surround (1.55x .. 2.15x) must contain warm facial skin (not background wall)
            m_skin_ring = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(m_skin_ring, [(center + (box - center) * 2.15).astype(np.int32)], 255)
            ring_skin = (m_skin_ring > 0) & (m_white_ring == 0)
            if np.count_nonzero(ring_skin) < 30:
                continue
            skin_pixels = ring_skin & (gray >= 55) & (gray <= 230) & (r_chan > b_chan + 8)
            skin_ratio = float(np.count_nonzero(skin_pixels)) / float(np.count_nonzero(ring_skin))
            if skin_ratio < 0.35:
                continue

            extra_quads.append(box.reshape(1, 4, 2))
            existing_centers.append(center)

    return extra_quads


def _eyebrow_mask(shape: tuple[int, int], landmarks: Optional[np.ndarray]) -> np.ndarray:
    mask = np.zeros(shape, dtype=np.uint8)
    if landmarks is None or len(landmarks) <= 336:
        return mask
    # MediaPipe's upper and lower contours, in the landmark frame's pixel coordinates.
    for indices in ((46, 53, 52, 65, 55, 70, 63, 105, 66, 107),
                    (276, 283, 282, 295, 285, 300, 293, 334, 296, 336)):
        points = np.asarray(landmarks)[list(indices), :2]
        if np.isfinite(points).all():
            contour = cv2.convexHull(np.rint(points).astype(np.int32))
            cv2.fillConvexPoly(mask, contour, 255)
    return cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))


def inpaint_aruco_markers_from_image(
    image_or_path: Union[str, Path, np.ndarray],
    corners_list: Optional[List[np.ndarray]] = None,
    expansion_factor: float = 1.68,
    inpaint_radius: int = 9,
    add_skin_grain: bool = True,
    detector_func=None,
    marker_ids: Optional[List[int]] = None,
    facial_landmarks: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """Return an image with stickers removed, the affected mask, and processing statistics."""
    if isinstance(image_or_path, (str, Path)):
        img = cv2.imread(str(image_or_path))
    else:
        img = image_or_path.copy()

    if img is None:
        raise ValueError("Khong the doc du lieu anh dau vao.")

    h, w = img.shape[:2]
    stats = {
        "markers_inpainted": 0,
        "mask_area_pixels": 0,
        "inpaint_method": "Harmonic color interpolation with local skin detail transfer",
    }

    # 1. Tu dong phat hien marker neu chua co hoac phat hien thieu (< 4 markers)
    if detector_func is None:
        try:
            from .module3_aruco import detect_and_validate_markers as _default_det
            detector_func = _default_det
        except Exception:
            pass

    if (corners_list is None or len(corners_list) < 4) and detector_func is not None:
        try:
            det = detector_func(img)
            det_corners = det.get("corners", [])
            ids_raw = det.get("ids", None)
            det_ids = [int(x) for x in np.asarray(ids_raw).ravel()] if ids_raw is not None else []
            if corners_list is None or len(corners_list) == 0:
                corners_list = list(det_corners)
                marker_ids = det_ids
            else:
                corners_list = list(corners_list)
                marker_ids = list(marker_ids) if marker_ids is not None else list(range(len(corners_list)))
                existing_cs = [np.asarray(c).reshape(-1, 2).mean(axis=0) for c in corners_list]
                for dc, did in zip(det_corners, det_ids):
                    d_center = np.asarray(dc).reshape(-1, 2).mean(axis=0)
                    if not any(np.linalg.norm(d_center - ec) < 25.0 for ec in existing_cs):
                        corners_list.append(dc)
                        marker_ids.append(did)
                        existing_cs.append(d_center)
        except Exception:
            pass

    # 2. Loc chi giu lai the ArUco thuc su tren mat
    valid_corners, valid_ids = filter_genuine_face_markers(corners_list, marker_ids, img.shape)

    # 2b. Quet bo sung tem ArUco bi nghieng/mo tren ma hoac cam neu van < 4 markers
    if len(valid_corners) < 4:
        extra_quads = detect_undecoded_sticker_quads_on_skin(img, valid_corners)
        for eq in extra_quads:
            valid_corners.append(eq)
            valid_ids.append(99)

    if not valid_corners:
        return img, np.zeros((h, w), dtype=np.uint8), stats

    out_bgr = img.copy()
    full_mask = np.zeros((h, w), dtype=np.uint8)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    b_chan, g_chan, r_chan = cv2.split(img.astype(np.int32))
    skin = (r_chan >= b_chan + 4) & (gray >= 55) & (gray <= 245)

    eyebrows = _eyebrow_mask((h, w), facial_landmarks)

    for idx_m, c in enumerate(valid_corners):
        pts = np.asarray(c).reshape(-1, 2).astype(np.float32)
        center = pts.mean(axis=0)

        # The decoded square is certain. Find connected white paper within a bounded search.
        sticker = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(sticker, [pts.astype(np.int32)], 255)
        side_px = float(np.mean(np.linalg.norm(pts - np.roll(pts, 1, axis=0), axis=1)))
        is_forehead_marker = center[1] < h * 0.42
        extent = max(expansion_factor, 1.0)
        search = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(search, [(center + (pts - center) * extent).astype(np.int32)], 255)
        bright = ((search > 0) & (gray > 170) & (np.abs(r_chan - b_chan) < 14)
                  & (np.abs(r_chan - g_chan) < 11))
        _, labels = cv2.connectedComponents(bright.astype(np.uint8))
        paper_margin = np.zeros_like(sticker)
        cv2.fillPoly(paper_margin, [(center + (pts - center) * min(extent, 1.30)).astype(np.int32)], 255)
        connected_paper = np.unique(labels[(paper_margin > 0) & bright])
        if len(connected_paper):
            sticker[np.isin(labels, connected_paper)] = 255

        # Include the sticker's cast shadow, but keep the strongly repaired area compact.
        shadow_pad = max(3, min(34, round(0.17 * side_px)))
        shadow_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * shadow_pad + 1,) * 2)
        core = cv2.bitwise_and(cv2.dilate(cv2.bitwise_or(sticker, paper_margin), shadow_kernel), search)
        feather_rad_px = max(6, min(18, round(0.15 * side_px)))
        feather_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * feather_rad_px + 1,) * 2)
        mask_m = cv2.dilate(core, feather_kernel)

        # Keep eyebrow pixels outside the detected sticker even if they're inside its halo.
        protected = (eyebrows > 0) & (sticker == 0)
        core[protected] = 0
        mask_m[protected] = 0
        if is_forehead_marker:
            mask_m[(gray < 118) & (core == 0)] = 0
        full_mask = cv2.bitwise_or(full_mask, mask_m)

        if not np.any(mask_m > 0):
            continue

        # Allow real shaded skin at the repair boundary and exclude dark hair and paper.
        ring = (cv2.dilate(mask_m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (27, 27))) > 0) & (mask_m == 0)
        skin_in_ring = ring & skin
        if np.count_nonzero(skin_in_ring) < 25:
            skin_in_ring = ring & (gray >= 65)

        margin = max(56, min(120, int(0.5 * side_px)))
        x, y, mw, mh = cv2.boundingRect(mask_m)
        x0, x1 = max(0, x - margin), min(w, x + mw + margin)
        y0, y1 = max(0, y - margin), min(h, y + mh + margin)
        region = np.s_[y0:y1, x0:x1]
        roi_img = out_bgr[region].copy()
        roi_mask = mask_m[region]
        roi_core = core[region]

        filled = None
        if _SCIPY_AVAILABLE:
            try:
                filled = solve_harmonic_marker_patch(
                    roi_img, roi_mask, skin_in_ring[region], downsample_factor=2,
                    anisotropic_wx=1.35 if is_forehead_marker else 1.0,
                )
            except Exception:
                pass
        if filled is None:
            filled = cv2.inpaint(roi_img, roi_mask, inpaintRadius=min(max(inpaint_radius, 9), 17),
                                 flags=cv2.INPAINT_TELEA).astype(np.float32)

        if add_skin_grain:
            # Include the feathered area in synthesis so detail transitions with the color.
            donor_skin = skin[region] & (roi_mask == 0) & (eyebrows[region] == 0)
            filled += _transfer_skin_detail(roi_img, roi_mask, filled, donor_skin, seed=42 + idx_m)

        dist_from_core = cv2.distanceTransform((roi_core == 0).astype(np.uint8), cv2.DIST_L2, 5)
        feather = 0.5 * (1.0 + np.cos(np.pi * np.clip(dist_from_core / feather_rad_px, 0, 1)))
        # Feather inside the mask around protected hair and eyebrows without editing those pixels.
        distance_to_protected = cv2.distanceTransform((roi_mask > 0).astype(np.uint8), cv2.DIST_L2, 5)
        feather *= np.clip((distance_to_protected - 1) / 5, 0, 1)
        feather[roi_core > 0] = 1
        feather = feather[:, :, None]
        blended = roi_img.astype(np.float32) + (filled - roi_img) * feather
        out_bgr[region] = np.clip(blended, 0, 255).astype(np.uint8)

    stats["markers_inpainted"] = len(valid_corners)
    stats["mask_area_pixels"] = int(np.count_nonzero(full_mask))

    return out_bgr, full_mask, stats
