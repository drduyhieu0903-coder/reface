"""Clinical multi-file 3D mesh importer (STL / PLY / OBJ / GLB / GLTF + MTL / BIN / textures).

Supports co-registered CBCT (.stl), Intraoral Scan (.ply/.stl/.obj),
Facial Scan (.obj/.ply + texture), and visceral organ models (.glb/.gltf:
heart, lungs, kidneys, liver, multi-organ). Exports ONE unified OBJ mesh so
studio.html's ``getTargetMesh()`` raycasts, measures (mm), paints, crops,
smooths, and saves across all imported layers seamlessly.
"""
from __future__ import annotations

import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

import cv2
import numpy as np
import trimesh
from PIL import Image
from trimesh.visual import ColorVisuals, TextureVisuals

PRIMARY_MESH_EXTENSIONS = {".stl", ".ply", ".obj", ".glb", ".gltf"}
COMPANION_EXTENSIONS = {".mtl", ".bin", ".png", ".jpg", ".jpeg", ".webp"}
ALLOWED_IMPORT_EXTENSIONS = PRIMARY_MESH_EXTENSIONS | COMPANION_EXTENSIONS
MAX_COMBINED_FACES = 5_000_000
TARGET_SMOOTH_FACES = 65_000
TARGET_SMOOTH_VERTS = 35_000
MIN_LAYER_DECIMATE_FACES = 4_000
MAX_TEXTURE_SIDE = 4096
PREVIEW_WIDTH = 640
PREVIEW_HEIGHT = 480
PREVIEW_MAX_FACES = 80_000

_LUT_COLS = 256
_LUT_ROWS = 16
_LUT_STRIP_HEIGHT = 64  # 4 px per row so bilinear filtering never bleeds across swatches

_BONE_RE = re.compile(r"(cbct|bone|skull|mandib|maxill|crani|\bct\b|xuong)", re.IGNORECASE)
_TEETH_RE = re.compile(r"(ios|teeth|tooth|arch|upper|lower|dental|gingiva|intraoral|rang|ham)", re.IGNORECASE)
_SKIN_RE = re.compile(r"(face|facial|skin|soft|scaniverse|mat)", re.IGNORECASE)
_HEART_RE = re.compile(r"(heart|cardiac|coronary|ventric|atrium|myocard|pericard|aorta|\btim\b)", re.IGNORECASE)
_LUNG_RE = re.compile(r"(lung|pulmon|bronch|trachea|pleura|alveol|thorax|phoi|phổi)", re.IGNORECASE)
_KIDNEY_LIVER_RE = re.compile(r"(kidney|renal|nephr|ureter|liver|hepat|spleen|pancrea|stomach|colon|viscer|than|thận|\bgan\b)", re.IGNORECASE)
_ORGAN_RE = re.compile(
    r"(heart|cardiac|coronary|ventric|atrium|myocard|pericard|aorta|lung|pulmon|bronch|trachea|pleura|thorax|"
    r"kidney|renal|nephr|ureter|liver|hepat|spleen|pancrea|organ|viscer|nih3d|\btim\b|phoi|phổi|than|thận|\bgan\b|nội\s*tạng|noi[_\s-]*tang)",
    re.IGNORECASE,
)
_UPPER_ARCH_RE = re.compile(r"(upper|maxill|crani|tren|ham[-_ ]?tren)", re.IGNORECASE)
_LOWER_ARCH_RE = re.compile(r"(lower|mandib|duoi|ham[-_ ]?duoi)", re.IGNORECASE)
_FALLBACK_PALETTE: list[tuple[float, float, float]] = [
    (0.93, 0.89, 0.82),  # bone ivory
    (0.95, 0.95, 0.97),  # dental enamel
    (0.89, 0.74, 0.65),  # warm skin
    (0.60, 0.82, 0.96),  # surgical guide blue
]

UnitMode = Literal["auto", "mm", "cm", "m"]
OrientationMode = Literal["auto", "yup_front_z", "dicom_lps", "dicom_ras", "opencv", "yup_back_z", "zup_front_x", "none"]
ALLOWED_ORIENTATION_MODES: tuple[str, ...] = (
    "auto", "yup_front_z", "dicom_lps", "dicom_ras", "opencv", "yup_back_z", "zup_front_x", "none",
)

# Proper SO(3) preset rotations mapping input coordinates -> Studio canonical frame:
#   +X = Screen Right (Patient Left), +Y = Up (Superior), +Z = Front (Anterior)
_ORIENTATION_PRESETS: dict[str, np.ndarray] = {
    "yup_front_z": np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64),
    "dicom_lps": np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]], dtype=np.float64),
    "dicom_ras": np.array([[-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]], dtype=np.float64),
    "opencv": np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64),
    "yup_back_z": np.array([[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64),
    "zup_front_x": np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]], dtype=np.float64),
}


def _generate_proper_axis_rotations() -> list[tuple[str, np.ndarray]]:
    """Generate all 24 proper axis-aligned rotation matrices in SO(3) (det == +1)."""
    axes = np.eye(3, dtype=np.float64)
    rots: list[tuple[str, np.ndarray]] = []
    preset_lookup = {
        tuple(int(round(x)) for x in mat.ravel()): name
        for name, mat in _ORIENTATION_PRESETS.items()
    }
    for ix in range(3):
        for sx in (1.0, -1.0):
            ex = axes[ix] * sx
            for iy in range(3):
                if iy == ix:
                    continue
                for sy in (1.0, -1.0):
                    ey = axes[iy] * sy
                    ez = np.cross(ex, ey)  # guarantees det([ex, ey, ez]) == +1
                    mat = np.stack([ex, ey, ez], axis=0)
                    key = tuple(int(round(x)) for x in mat.ravel())
                    label = preset_lookup.get(key)
                    if label is None:
                        names = ["X", "Y", "Z"]
                        iz = int(np.argmax(np.abs(ez)))
                        sz = "+" if ez[iz] > 0 else "-"
                        sx_s = "+" if sx > 0 else "-"
                        sy_s = "+" if sy > 0 else "-"
                        label = f"rot_{sx_s}{names[ix]}_{sy_s}{names[iy]}_{sz}{names[iz]}"
                    rots.append((label, mat))
    return rots


_SO3_AXIS_ROTATIONS = _generate_proper_axis_rotations()


def _compute_symmetry_scores(centroids: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Compute bilateral symmetry correlation along original axes (0=X, 1=Y, 2=Z)."""
    n_bins = 24
    c_min = centroids.min(axis=0)
    c_max = centroids.max(axis=0)
    span = np.maximum(c_max - c_min, 1e-4)
    norm = np.clip((centroids - c_min) / span, 0.0, 0.9999)
    idx = (norm * n_bins).astype(np.int32)
    grid = np.zeros((n_bins, n_bins, n_bins), dtype=np.float64)
    np.add.at(grid, (idx[:, 0], idx[:, 1], idx[:, 2]), weights)
    # 3x3x3 box smoothing makes mirror correlation robust to asymmetric scans/noise
    smooth = grid
    for ax in range(3):
        padded = np.pad(smooth, [(1, 1) if k == ax else (0, 0) for k in range(3)], mode="constant")
        sl0 = [slice(None)] * 3
        sl1 = [slice(None)] * 3
        sl2 = [slice(None)] * 3
        sl0[ax], sl1[ax], sl2[ax] = slice(0, -2), slice(1, -1), slice(2, None)
        smooth = (padded[tuple(sl0)] + padded[tuple(sl1)] + padded[tuple(sl2)]) / 3.0
    flat = smooth.ravel()
    centered = flat - flat.mean()
    denom = float(np.linalg.norm(centered))
    if denom < 1e-12:
        return np.zeros(3, dtype=np.float64)
    scores = np.zeros(3, dtype=np.float64)
    for ax in range(3):
        flipped = np.flip(smooth, axis=ax).ravel() - flat.mean()
        f_denom = float(np.linalg.norm(flipped))
        if f_denom > 1e-12:
            scores[ax] = float(np.dot(centered, flipped) / (denom * f_denom))
    return scores


def _compute_boundary_protrusion(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Return unit vector from open boundary rim centroid to interior centroid (winding-invariant)."""
    if len(verts) < 4 or len(faces) < 1:
        return np.zeros(3, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    e01 = np.sort(f[:, [0, 1]], axis=1)
    e12 = np.sort(f[:, [1, 2]], axis=1)
    e20 = np.sort(f[:, [2, 0]], axis=1)
    edges = np.concatenate([e01, e12, e20], axis=0)
    # Encode vertex pair as single int64 key for fast edge counting
    stride = int(len(verts)) + 1
    keys = edges[:, 0] * stride + edges[:, 1]
    uniq_keys, counts = np.unique(keys, return_counts=True)
    bnd_keys = uniq_keys[counts == 1]
    if len(bnd_keys) < 6:
        return np.zeros(3, dtype=np.float64)
    v_a = bnd_keys // stride
    v_b = bnd_keys % stride
    bnd_verts = np.unique(np.concatenate([v_a, v_b]))
    if len(bnd_verts) >= len(verts) - 2:
        return np.zeros(3, dtype=np.float64)
    mask = np.ones(len(verts), dtype=bool)
    mask[bnd_verts] = False
    bnd_center = np.asarray(verts[bnd_verts], dtype=np.float64).mean(axis=0)
    int_center = np.asarray(verts[mask], dtype=np.float64).mean(axis=0)
    vec = int_center - bnd_center
    mag = float(np.linalg.norm(vec))
    return (vec / mag) if mag > 1e-6 else np.zeros(3, dtype=np.float64)


def _compute_uv_up_vector(verts: np.ndarray, uv: np.ndarray | None) -> np.ndarray:
    """Estimate the 3D direction along which texture UV 'v' increases (typically chin -> forehead)."""
    if uv is None or len(uv) != len(verts) or len(verts) < 10:
        return np.zeros(3, dtype=np.float64)
    v_coord = np.asarray(uv[:, 1], dtype=np.float64)
    v_std = float(v_coord.std())
    if v_std < 1e-4 or not np.isfinite(v_std):
        return np.zeros(3, dtype=np.float64)
    pts = np.asarray(verts, dtype=np.float64)
    cov = np.dot((v_coord - v_coord.mean()), (pts - pts.mean(axis=0))) / float(len(pts))
    mag = float(np.linalg.norm(cov))
    return (cov / mag) if mag > 1e-6 else np.zeros(3, dtype=np.float64)


def _detect_canonical_rotation(layers: list[_LayerMesh]) -> tuple[np.ndarray, str]:
    """Choose the best proper SO(3) axis rotation mapping clinical meshes into Studio canonical space."""
    all_glb = bool(layers) and all(l.ext in {".glb", ".gltf"} for l in layers)
    any_organ = any(bool(_ORGAN_RE.search(l.name or "")) for l in layers)
    any_stl_early = any(l.ext == ".stl" for l in layers)
    if all_glb:
        # Raw DICOM Z-up STLs wrapped inside a GLB by trimesh keep their original .stl geometry name.
        stl_wrapped = any(
            l.name.lower().endswith(".stl") or ".stl:" in l.name.lower()
            for l in layers
        )
        if stl_wrapped:
            return _ORIENTATION_PRESETS["dicom_lps"].copy(), "dicom_lps"
        # Khronos glTF 2.0 assets are natively authored right-handed Y-up (+Y Up, +Z Front).
        return _ORIENTATION_PRESETS["yup_front_z"].copy(), "yup_front_z"
    if any_organ and any_stl_early:
        has_face_hint = any(
            bool(_SKIN_RE.search(l.name or "")) or (l.uv is not None and l.image is not None)
            for l in layers
        )
        if not has_face_hint:
            return _ORIENTATION_PRESETS["dicom_lps"].copy(), "dicom_lps"

    all_min = np.min([l.vertices.min(axis=0) for l in layers], axis=0).astype(np.float64)
    all_max = np.max([l.vertices.max(axis=0) for l in layers], axis=0).astype(np.float64)
    bbox_center = 0.5 * (all_min + all_max)
    max_global_dim = float(np.max(all_max - all_min))

    sampled_c_list: list[np.ndarray] = []
    sampled_w_list: list[np.ndarray] = []
    max_total_samples = 24_000
    total_faces = sum(len(l.faces) for l in layers)

    face_norm_acc = np.zeros(3, dtype=np.float64)
    face_bnd_acc = np.zeros(3, dtype=np.float64)
    face_uv_acc = np.zeros(3, dtype=np.float64)
    face_area_sum = 0.0
    face_samples_c: list[np.ndarray] = []
    face_samples_w: list[np.ndarray] = []

    upper_centroids: list[np.ndarray] = []
    lower_centroids: list[np.ndarray] = []
    arch_norm_acc = np.zeros(3, dtype=np.float64)
    arch_area_sum = 0.0

    has_face_layer = False
    has_upper_name = False
    has_lower_name = False
    all_teeth_like = True
    any_stl = False

    for l in layers:
        if l.ext == ".stl":
            any_stl = True
        v = np.asarray(l.vertices, dtype=np.float64)
        f = np.asarray(l.faces, dtype=np.int64)
        if len(f) < 1:
            continue
        l_size = v.max(axis=0) - v.min(axis=0)
        l_max = float(np.max(l_size))
        l_name = l.name or ""
        is_upper = bool(_UPPER_ARCH_RE.search(l_name))
        is_lower = bool(_LOWER_ARCH_RE.search(l_name))
        is_teeth = bool(_TEETH_RE.search(l_name)) or (l_max < 95.0 and not _SKIN_RE.search(l_name) and not _BONE_RE.search(l_name))
        if not is_teeth:
            all_teeth_like = False

        # Subsample triangles deterministically for speed
        target_n = max(1, int(round(max_total_samples * (len(f) / float(max(total_faces, 1))))))
        if len(f) > target_n:
            step = len(f) / float(target_n)
            sel = np.floor(np.arange(target_n) * step).astype(np.int64)
            f_sub = f[sel]
        else:
            f_sub = f

        tri = v[f_sub]
        centroids = tri.mean(axis=1)
        fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        areas = 0.5 * np.linalg.norm(fn, axis=1)
        area_sum = float(areas.sum())
        if area_sum <= 1e-12:
            continue
        mean_fn = fn.sum(axis=0) / (2.0 * area_sum)
        norm_mag = float(np.linalg.norm(mean_fn))
        l_center = (centroids * areas[:, None]).sum(axis=0) / area_sum

        sampled_c_list.append(centroids)
        sampled_w_list.append(areas)

        if is_upper:
            has_upper_name = True
            upper_centroids.append(l_center)
        if is_lower:
            has_lower_name = True
            lower_centroids.append(l_center)

        is_face = bool(_SKIN_RE.search(l_name)) or (l.uv is not None and l.image is not None) or (
            norm_mag > 0.32 and l_max >= 85.0 and not is_teeth and not _BONE_RE.search(l_name)
        )
        if is_face:
            has_face_layer = True
            face_area_sum += area_sum
            face_norm_acc += mean_fn * area_sum
            bnd_vec = _compute_boundary_protrusion(v, f)
            if np.linalg.norm(bnd_vec) > 1e-4:
                face_bnd_acc += bnd_vec * area_sum
            if l.uv is not None and l.image is not None:
                uv_up = _compute_uv_up_vector(v, l.uv)
                if np.linalg.norm(uv_up) > 1e-4:
                    face_uv_acc += uv_up * area_sum
            face_samples_c.append(centroids)
            face_samples_w.append(areas)
        elif is_teeth:
            arch_area_sum += area_sum
            arch_norm_acc += mean_fn * area_sum

    if not sampled_c_list:
        return _ORIENTATION_PRESETS["yup_front_z"].copy(), "yup_front_z"

    all_c = np.concatenate(sampled_c_list, axis=0) - bbox_center
    all_w = np.concatenate(sampled_w_list, axis=0)
    sym_scores = _compute_symmetry_scores(all_c, all_w)

    face_norm = np.zeros(3, dtype=np.float64)
    face_bnd = np.zeros(3, dtype=np.float64)
    face_uv_up = np.zeros(3, dtype=np.float64)
    if has_face_layer and face_area_sum > 1e-12:
        fn_avg = face_norm_acc / face_area_sum
        if np.linalg.norm(fn_avg) > 0.15:
            face_norm = fn_avg / np.linalg.norm(fn_avg)
        fb_avg = face_bnd_acc / face_area_sum
        if np.linalg.norm(fb_avg) > 1e-4:
            face_bnd = fb_avg / np.linalg.norm(fb_avg)
        uv_avg = face_uv_acc / face_area_sum
        if np.linalg.norm(uv_avg) > 1e-4:
            face_uv_up = uv_avg / np.linalg.norm(uv_avg)

    face_c = (np.concatenate(face_samples_c, axis=0) - bbox_center) if face_samples_c else None
    face_w = np.concatenate(face_samples_w, axis=0) if face_samples_w else None

    delta_ul = np.zeros(3, dtype=np.float64)
    if upper_centroids and lower_centroids:
        diff = np.mean(upper_centroids, axis=0) - np.mean(lower_centroids, axis=0)
        mag = float(np.linalg.norm(diff))
        if mag > 1e-3:
            delta_ul = diff / mag

    arch_norm = np.zeros(3, dtype=np.float64)
    if arch_area_sum > 1e-12:
        an_avg = arch_norm_acc / arch_area_sum
        if np.linalg.norm(an_avg) > 0.22:
            arch_norm = an_avg / np.linalg.norm(an_avg)

    best_score = -1e18
    best_label = "yup_front_z"
    best_mat = _ORIENTATION_PRESETS["yup_front_z"]

    for label, mat in _SO3_AXIS_ROTATIONS:
        ex, ey, ez = mat[0], mat[1], mat[2]
        x_axis = int(np.argmax(np.abs(ex)))
        score = 3.2 * float(sym_scores[x_axis])

        rot_c = all_c @ mat.T
        c_min = rot_c.min(axis=0)
        c_max = rot_c.max(axis=0)
        half = np.maximum(0.5 * (c_max - c_min), 1e-3)
        hx, hy, hz = float(half[0]), float(half[1]), float(half[2])
        px, py, pz = rot_c[:, 0], rot_c[:, 1], rot_c[:, 2]

        # B. Anterior-posterior horseshoe / midline-apex cue (+Z = anterior)
        ant_mask = pz > (0.55 * hz)
        post_mask = pz < (-0.55 * hz)
        if np.any(ant_mask) and np.any(post_mask):
            ant_w = all_w[ant_mask]
            post_w = all_w[post_mask]
            ant_sum = float(ant_w.sum())
            post_sum = float(post_w.sum())
            if ant_sum > 1e-9 and post_sum > 1e-9:
                mid_ant = float(ant_w[np.abs(px[ant_mask]) < (0.28 * hx)].sum() / ant_sum)
                mid_post = float(post_w[np.abs(px[post_mask]) < (0.28 * hx)].sum() / post_sum)
                splay_ant = float((np.abs(px[ant_mask]) * ant_w).sum() / ant_sum)
                splay_post = float((np.abs(px[post_mask]) * post_w).sum() / post_sum)
                score += 2.2 * (mid_ant - mid_post)
                score += 1.8 * ((splay_post - splay_ant) / hx)

        # C. Facial shell cues (normal/protrusion -> +Z, UV v -> +Y, shallow Z depth)
        if has_face_layer:
            if np.linalg.norm(face_norm) > 0.5:
                score += 4.0 * float(np.dot(face_norm, ez))
            if np.linalg.norm(face_bnd) > 0.5:
                score += 2.0 * float(np.dot(face_bnd, ez))
            if hz < max(hx, hy):
                score += 1.2
            elif hz > max(hx, hy) * 1.12:
                score -= 1.5
            if np.linalg.norm(face_uv_up) > 0.5:
                score += 3.5 * float(np.dot(face_uv_up, ey))
            if face_c is not None and face_w is not None:
                f_rot = face_c @ mat.T
                f_y = f_rot[:, 1]
                f_x = np.abs(f_rot[:, 0])
                upper_band = (f_y > 0.05 * hy) & (f_y < 0.70 * hy)
                chin_band = f_y < (-0.55 * hy)
                if np.count_nonzero(upper_band) >= 20 and np.count_nonzero(chin_band) >= 20:
                    w_up = float(np.percentile(f_x[upper_band], 85))
                    w_lo = float(np.percentile(f_x[chin_band], 85))
                    score += 1.4 * ((w_up - w_lo) / hx)

        # D. Multi-layer upper vs lower deterministic Superior (+Y) cue
        if np.linalg.norm(delta_ul) > 0.5:
            score += 5.0 * float(np.dot(delta_ul, ey))

        # E. Pure IOS dental arch aspect-ratio & occlusal normal cue
        if (not has_face_layer) and all_teeth_like and max_global_dim < 110.0:
            if hy <= hz <= hx * 1.15:
                score += 2.2
            elif hy < hx:
                score += 1.4
            if np.linalg.norm(arch_norm) > 0.5 and not (has_upper_name and has_lower_name):
                if has_upper_name and not has_lower_name:
                    score += 3.0 * float(np.dot(-arch_norm, ey))
                else:
                    score += 3.0 * float(np.dot(arch_norm, ey))

        # F. Standard clinical scanner axis tie-breakers
        if (any_stl or (not has_face_layer)) and mat[1, 2] > 0.5:
            score += 0.65
            if label == "dicom_lps":
                score += 0.25
        if mat[1, 1] > 0.5 and mat[2, 2] > 0.5:
            score += 0.55
        if mat[1, 1] < -0.5 and mat[2, 2] < -0.5:
            score += 0.20

        if score > best_score:
            best_score = score
            best_label = label
            best_mat = mat

    assert abs(float(np.linalg.det(best_mat)) - 1.0) < 1e-5
    return best_mat.copy(), best_label


@dataclass
class _LayerMesh:
    name: str
    ext: str
    vertices: np.ndarray        # (V, 3) float32
    normals: np.ndarray         # (V, 3) float32
    faces: np.ndarray           # (F, 3) int32
    uv: np.ndarray | None       # (V, 2) float32 or None
    image: Image.Image | None   # RGB PIL image or None
    colors: np.ndarray          # (V, 3) float32 in [0, 1]
    has_varied_colors: bool = False


def _pick_layer_color(name: str, ext: str, index: int) -> tuple[float, float, float]:
    if _LUNG_RE.search(name):
        return (0.84, 0.49, 0.53)  # pleural rose-pink
    if _KIDNEY_LIVER_RE.search(name) and not _HEART_RE.search(name):
        return (0.66, 0.24, 0.23)  # renal/hepatic mahogany
    if _HEART_RE.search(name) or _ORGAN_RE.search(name):
        return (0.78, 0.23, 0.25)  # myocardium crimson
    if _BONE_RE.search(name):
        return (0.93, 0.89, 0.82)
    if _TEETH_RE.search(name):
        return (0.95, 0.95, 0.97)
    if _SKIN_RE.search(name):
        return (0.89, 0.74, 0.65)
    if ext == ".stl" and index == 0:
        return (0.93, 0.89, 0.82)
    return _FALLBACK_PALETTE[index % len(_FALLBACK_PALETTE)]


def _normalize_image(img: Image.Image | None) -> Image.Image | None:
    if img is None:
        return None
    try:
        rgb = img.convert("RGB")
    except Exception:
        return None
    w, h = rgb.size
    if w < 1 or h < 1:
        return None
    if max(w, h) > MAX_TEXTURE_SIDE:
        scale = MAX_TEXTURE_SIDE / float(max(w, h))
        rgb = rgb.resize((max(1, int(round(w * scale))), max(1, int(round(h * scale)))), Image.LANCZOS)
    return rgb


def _load_pil_image(path: Path) -> Image.Image | None:
    try:
        with Image.open(path) as im:
            return _normalize_image(im)
    except Exception:
        return None


def _sample_texture_to_vertex_colors(uv: np.ndarray, img: Image.Image) -> np.ndarray:
    arr = np.asarray(img, dtype=np.float32) / 255.0
    h, w = arr.shape[:2]
    u = np.clip(np.nan_to_num(uv[:, 0], nan=0.5), 0.0, 1.0)
    v = np.clip(np.nan_to_num(uv[:, 1], nan=0.5), 0.0, 1.0)
    px = np.clip(np.round(u * (w - 1)).astype(np.int32), 0, w - 1)
    # OBJ/Three.js UV v=0 is bottom of image
    py = np.clip(np.round((1.0 - v) * (h - 1)).astype(np.int32), 0, h - 1)
    return arr[py, px].astype(np.float32)


def _is_uniform_placeholder_grey(rgb: np.ndarray) -> bool:
    """Return True if vertex colors are a flat neutral grey (e.g. Blender grey_mat / trimesh default)."""
    if len(rgb) == 0:
        return True
    std = float(rgb.std())
    mean = rgb.mean(axis=0)
    chroma = float(mean.max() - mean.min())
    return std < 0.012 and chroma < 0.035


def _extract_vertex_colors(mesh: trimesh.Trimesh, fallback: tuple[float, float, float]) -> tuple[np.ndarray, bool]:
    n_verts = len(mesh.vertices)
    default = np.tile(np.array(fallback, dtype=np.float32), (n_verts, 1))
    visual = mesh.visual
    if isinstance(visual, ColorVisuals):
        try:
            if visual.kind == "vertex" and visual.vertex_colors is not None and len(visual.vertex_colors) == n_verts:
                vc = np.asarray(visual.vertex_colors, dtype=np.float32)[:, :3]
                if vc.max() > 1.0:
                    vc = vc / 255.0
                if np.isfinite(vc).all():
                    vc = np.clip(vc, 0.0, 1.0)
                    if _is_uniform_placeholder_grey(vc):
                        return default, False
                    return vc, True
            if visual.kind == "face" and visual.face_colors is not None and len(visual.face_colors) == len(mesh.faces):
                fc = np.asarray(visual.face_colors, dtype=np.float32)[:, :3]
                if fc.max() > 1.0:
                    fc = fc / 255.0
                if np.isfinite(fc).all() and len(mesh.faces) > 0:
                    if _is_uniform_placeholder_grey(fc):
                        return default, False
                    acc = np.zeros((n_verts, 3), dtype=np.float32)
                    cnt = np.zeros((n_verts, 1), dtype=np.float32)
                    for col in range(3):
                        np.add.at(acc, mesh.faces[:, col], fc)
                        np.add.at(cnt[:, 0], mesh.faces[:, col], 1.0)
                    mask = cnt[:, 0] > 0
                    out = default.copy()
                    out[mask] = np.clip(acc[mask] / cnt[mask], 0.0, 1.0)
                    return out, True
        except Exception:
            pass
    elif isinstance(visual, TextureVisuals):
        mat = getattr(visual, "material", None)
        if mat is not None:
            for attr in ("baseColorFactor", "main_color"):
                raw = getattr(mat, attr, None)
                if raw is None:
                    continue
                try:
                    arr = np.asarray(raw, dtype=np.float32).ravel()[:3]
                    if len(arr) == 3 and np.isfinite(arr).all():
                        if arr.max() > 1.0:
                            arr = arr / 255.0
                        arr = np.clip(arr, 0.0, 1.0)
                        vc = np.tile(arr, (n_verts, 1))
                        if _is_uniform_placeholder_grey(vc):
                            return default, False
                        return vc, True
                except Exception:
                    continue
    return default, False


def _compute_vertex_normals(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Compute area-weighted smooth vertex normals safely."""
    verts_f64 = np.asarray(verts, dtype=np.float64)
    v0 = verts_f64[faces[:, 0]]
    v1 = verts_f64[faces[:, 1]]
    v2 = verts_f64[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    vn = np.zeros_like(verts_f64)
    np.add.at(vn, faces[:, 0], fn)
    np.add.at(vn, faces[:, 1], fn)
    np.add.at(vn, faces[:, 2], fn)
    lens = np.linalg.norm(vn, axis=1, keepdims=True)
    good_n = lens[:, 0] > 1e-12
    vn[good_n] /= lens[good_n]
    vn[~good_n] = np.array([0.0, 0.0, 1.0])
    return vn.astype(np.float32)


def _weld_untextured_layer(
    verts: np.ndarray,
    faces: np.ndarray,
    colors: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Weld coincident vertices (e.g. STL triangle soup) while preserving color seams."""
    if len(verts) < 3 or len(faces) < 1:
        return None
    pos_key = np.rint(np.asarray(verts, dtype=np.float64) * 1e5).astype(np.int64)
    col_key = np.rint(np.asarray(colors, dtype=np.float64) * 1000.0).astype(np.int64)
    keys = np.concatenate([pos_key, col_key], axis=1)
    _, first_idx, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)

    welded_faces = inverse[faces].astype(np.int64)
    non_deg = (
        (welded_faces[:, 0] != welded_faces[:, 1])
        & (welded_faces[:, 1] != welded_faces[:, 2])
        & (welded_faces[:, 0] != welded_faces[:, 2])
    )
    welded_faces = welded_faces[non_deg]
    if len(welded_faces) < 1:
        return None

    welded_verts = np.asarray(verts, dtype=np.float32)[first_idx]
    welded_colors = np.asarray(colors, dtype=np.float32)[first_idx]

    # Ensure closed watertight CBCT/IOS shells have outward-pointing winding.
    # Skip expensive Python volume check on very dense pre-decimated meshes (> 80k faces).
    if len(welded_faces) <= 80_000:
        try:
            tm_check = trimesh.Trimesh(vertices=welded_verts, faces=welded_faces, process=False)
            if tm_check.is_watertight and float(tm_check.volume) < 0.0:
                welded_faces = welded_faces[:, [0, 2, 1]]
        except Exception:
            pass

    welded_normals = _compute_vertex_normals(welded_verts, welded_faces)
    return welded_verts, welded_normals, welded_faces.astype(np.int32), welded_colors


def _clean_geometry(
    mesh: trimesh.Trimesh,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None] | None:
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    if verts.ndim != 2 or verts.shape[1] != 3 or faces.ndim != 2 or faces.shape[1] != 3:
        return None
    if len(verts) < 3 or len(faces) < 1:
        return None

    valid_vert = np.all(np.isfinite(verts), axis=1)
    if not np.all(valid_vert):
        remap = np.full(len(verts), -1, dtype=np.int64)
        keep_idx = np.nonzero(valid_vert)[0]
        if len(keep_idx) < 3:
            return None
        remap[keep_idx] = np.arange(len(keep_idx), dtype=np.int64)
        in_range = (faces >= 0) & (faces < len(verts))
        good_face = np.all(in_range, axis=1) & np.all(valid_vert[faces], axis=1)
        faces = remap[faces[good_face]]
        verts = verts[keep_idx]
        if len(faces) < 1:
            return None
    else:
        in_range = np.all((faces >= 0) & (faces < len(verts)), axis=1)
        faces = faces[in_range]
        keep_idx = np.arange(len(verts), dtype=np.int64)

    # Drop degenerate triangles (repeated vertices)
    non_deg = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])
    faces = faces[non_deg]
    if len(faces) < 1:
        return None

    # Drop corrupted wrap-around outlier sliver triangles (e.g. broken NIH3D/ChimeraX GLB exports)
    if len(faces) >= 200:
        span = float(np.max(verts.max(axis=0) - verts.min(axis=0)))
        if span > 1e-6:
            edge_lens = np.linalg.norm(
                verts[faces[:, [0, 1, 2]]] - verts[faces[:, [1, 2, 0]]],
                axis=2,
            ).max(axis=1)
            p99 = float(np.percentile(edge_lens, 99))
            if 0.0 < p99 < 0.08 * span:
                thresh = max(8.0 * p99, 0.25 * span)
                bad = edge_lens > thresh
                if 0 < int(np.count_nonzero(bad)) <= max(10, int(0.005 * len(faces))):
                    faces = faces[~bad]
                    if len(faces) < 1:
                        return None

    vn = _compute_vertex_normals(verts, faces)
    return verts.astype(np.float32), vn, faces.astype(np.int32), keep_idx


def _extract_geometries_from_file(
    path: Path,
    original_name: str,
    companion_images: list[Path],
    used_images: set[Path],
    layer_index_start: int,
) -> list[_LayerMesh]:
    ext = path.suffix.lower()
    loaded = trimesh.load(str(path), force="scene", process=False)
    raw_items: list[tuple[str, trimesh.Trimesh]] = []
    if isinstance(loaded, trimesh.Scene):
        for node_name in loaded.graph.nodes_geometry:
            transform, geom_name = loaded.graph[node_name]
            geom = loaded.geometry.get(geom_name)
            if isinstance(geom, trimesh.Trimesh) and len(geom.faces) > 0:
                copy_geom = geom.copy()
                if transform is not None:
                    copy_geom.apply_transform(transform)
                raw_items.append((f"{original_name}:{geom_name}", copy_geom))
    elif isinstance(loaded, trimesh.Trimesh):
        raw_items.append((original_name, loaded))

    layers: list[_LayerMesh] = []
    for sub_idx, (label, geom) in enumerate(raw_items):
        cleaned = _clean_geometry(geom)
        if cleaned is None:
            continue
        verts, normals, faces, keep_idx = cleaned
        fallback = _pick_layer_color(original_name, ext, layer_index_start + sub_idx)

        uv: np.ndarray | None = None
        image: Image.Image | None = None
        has_varied_colors = False
        if isinstance(geom.visual, TextureVisuals) and geom.visual.uv is not None:
            raw_uv = np.asarray(geom.visual.uv, dtype=np.float32)
            if raw_uv.ndim == 2 and raw_uv.shape[1] >= 2 and len(raw_uv) == len(geom.vertices):
                uv = np.nan_to_num(raw_uv[keep_idx, :2], nan=0.5).astype(np.float32)
                mat = geom.visual.material
                if mat is not None:
                    mat_img = getattr(mat, "image", None) or getattr(mat, "baseColorTexture", None)
                    if isinstance(mat_img, Image.Image):
                        image = _normalize_image(mat_img)
                if image is None and companion_images:
                    # Prefer matching stem, else first unused uploaded companion image
                    stem = Path(original_name).stem.lower()
                    matched = next(
                        (p for p in companion_images if p not in used_images and stem in p.stem.lower()),
                        None,
                    )
                    if matched is None:
                        matched = next((p for p in companion_images if p not in used_images), None)
                    if matched is not None:
                        image = _load_pil_image(matched)
                        if image is not None:
                            used_images.add(matched)

        if uv is not None and image is not None:
            colors = _sample_texture_to_vertex_colors(uv, image)
            has_varied_colors = True
        else:
            uv = None
            image = None
            vc_full, has_varied_colors = _extract_vertex_colors(geom, fallback)
            colors = vc_full[keep_idx]
            if len(faces) > 0:
                welded = _weld_untextured_layer(verts, faces, colors)
                if welded is not None:
                    verts, normals, faces, colors = welded

        layers.append(_LayerMesh(
            name=label,
            ext=ext,
            vertices=verts,
            normals=normals,
            faces=faces,
            uv=uv,
            image=image,
            colors=colors,
            has_varied_colors=has_varied_colors,
        ))
    return layers


def _build_lut_strip(target_width: int) -> Image.Image:
    """Build a 16-row x 256-col (4,096 unique 4-bit RGB) LUT strip stretched to target_width x 64."""
    lut = np.zeros((_LUT_ROWS, _LUT_COLS, 3), dtype=np.uint8)
    for idx in range(4096):
        r4 = (idx >> 8) & 0xF
        g4 = (idx >> 4) & 0xF
        b4 = idx & 0xF
        row = idx // _LUT_COLS
        col = idx % _LUT_COLS
        lut[row, col] = (r4 * 17, g4 * 17, b4 * 17)
    strip = Image.fromarray(lut, mode="RGB").resize((target_width, _LUT_STRIP_HEIGHT), Image.NEAREST)
    return strip


def _colors_to_lut_uv(colors: np.ndarray, total_height: int) -> np.ndarray:
    """Map (V, 3) float RGB in [0, 1] to UV centers in the bottom _LUT_STRIP_HEIGHT px strip."""
    c = np.clip(np.nan_to_num(colors, nan=0.8), 0.0, 1.0)
    r4 = np.clip(np.rint(c[:, 0] * 15.0).astype(np.int32), 0, 15)
    g4 = np.clip(np.rint(c[:, 1] * 15.0).astype(np.int32), 0, 15)
    b4 = np.clip(np.rint(c[:, 2] * 15.0).astype(np.int32), 0, 15)
    idx = (r4 << 8) | (g4 << 4) | b4
    row = idx // _LUT_COLS
    col = idx % _LUT_COLS
    u = (col.astype(np.float32) + 0.5) / float(_LUT_COLS)
    # Row 0 is at the top of the strip; strip occupies image rows [H .. H + _LUT_STRIP_HEIGHT - 1].
    # In OBJ/Three.js UV, v=0 is bottom row of the full combined image.
    v_in_strip = ((_LUT_ROWS - 1 - row).astype(np.float32) + 0.5) / float(_LUT_ROWS)
    v = (v_in_strip * _LUT_STRIP_HEIGHT) / float(total_height)
    return np.stack([u, v], axis=1).astype(np.float32)


def _write_mtl(path: Path, texture_filename: str | None) -> None:
    lines = [
        "# Reface 3D Consultation Studio - imported clinical mesh material",
        "newmtl default",
        "Ka 1.000000 1.000000 1.000000",
        "Kd 1.000000 1.000000 1.000000",
        "Ks 0.000000 0.000000 0.000000",
        "d 1.0",
        "illum 1",
    ]
    if texture_filename:
        lines.append(f"map_Kd {texture_filename}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _decimate_layer_qem(layer: _LayerMesh, target_faces: int) -> _LayerMesh:
    """Simplify a dense mesh layer with Open3D Garland-Heckbert QEM while transferring colors/UVs."""
    if len(layer.faces) <= target_faces or target_faces < 4:
        return layer
    try:
        import open3d as o3d
        from scipy.spatial import cKDTree

        orig_verts = np.asarray(layer.vertices, dtype=np.float64)
        orig_faces = np.asarray(layer.faces, dtype=np.int32)
        o3d_mesh = o3d.geometry.TriangleMesh(
            o3d.utility.Vector3dVector(orig_verts),
            o3d.utility.Vector3iVector(orig_faces),
        )
        o3d_mesh.remove_degenerate_triangles()
        o3d_mesh.remove_duplicated_triangles()
        o3d_mesh.remove_non_manifold_edges()

        simp = o3d_mesh.simplify_quadric_decimation(target_number_of_triangles=int(target_faces))
        simp.remove_degenerate_triangles()
        simp.remove_unreferenced_vertices()
        new_verts_f64 = np.asarray(simp.vertices, dtype=np.float64)
        new_faces = np.asarray(simp.triangles, dtype=np.int64)
        if len(new_verts_f64) < 3 or len(new_faces) < 1:
            return layer
        non_deg = (
            (new_faces[:, 0] != new_faces[:, 1])
            & (new_faces[:, 1] != new_faces[:, 2])
            & (new_faces[:, 0] != new_faces[:, 2])
        )
        new_faces = new_faces[non_deg]
        if len(new_faces) < 1:
            return layer

        tree = cKDTree(orig_verts)
        _, nn_idx = tree.query(new_verts_f64, k=1)
        new_colors = layer.colors[nn_idx].astype(np.float32)
        new_uv: np.ndarray | None = None
        new_image: Image.Image | None = None

        if layer.uv is not None and layer.image is not None:
            cand_uv = layer.uv[nn_idx].astype(np.float32)
            # Detect multi-island atlas seam stretching across decimated triangles
            uv0 = cand_uv[new_faces[:, 0]]
            uv1 = cand_uv[new_faces[:, 1]]
            uv2 = cand_uv[new_faces[:, 2]]
            d01 = np.max(np.abs(uv1 - uv0), axis=1)
            d12 = np.max(np.abs(uv2 - uv1), axis=1)
            d20 = np.max(np.abs(uv0 - uv2), axis=1)
            seam_frac = float(np.mean((d01 > 0.30) | (d12 > 0.30) | (d20 > 0.30)))
            if seam_frac < 0.01:
                new_uv = cand_uv
                new_image = layer.image

        new_verts = new_verts_f64.astype(np.float32)
        if len(new_faces) <= 80_000 and new_uv is None:
            try:
                tm_check = trimesh.Trimesh(vertices=new_verts, faces=new_faces, process=False)
                if tm_check.is_watertight and float(tm_check.volume) < 0.0:
                    new_faces = new_faces[:, [0, 2, 1]]
            except Exception:
                pass
        new_normals = _compute_vertex_normals(new_verts, new_faces)
        return _LayerMesh(
            name=layer.name,
            ext=layer.ext,
            vertices=new_verts,
            normals=new_normals,
            faces=new_faces.astype(np.int32),
            uv=new_uv,
            image=new_image,
            colors=new_colors,
            has_varied_colors=layer.has_varied_colors,
        )
    except Exception:
        return layer


def _auto_decimate_layers(layers: list[_LayerMesh]) -> tuple[list[_LayerMesh], bool]:
    """Automatically decimate oversized combined meshes to a smooth 60 FPS budget."""
    total_faces = sum(len(l.faces) for l in layers)
    total_verts = sum(len(l.vertices) for l in layers)
    if total_faces <= TARGET_SMOOTH_FACES and total_verts <= TARGET_SMOOTH_VERTS:
        return layers, False
    budget_faces = TARGET_SMOOTH_FACES
    if total_verts > TARGET_SMOOTH_VERTS and total_faces > 0:
        vert_scaled = int(total_faces * (TARGET_SMOOTH_VERTS / float(total_verts)))
        budget_faces = min(budget_faces, max(MIN_LAYER_DECIMATE_FACES * len(layers), vert_scaled))

    out: list[_LayerMesh] = []
    did_decimate = False
    for l in layers:
        prop_target = max(MIN_LAYER_DECIMATE_FACES, int(round(budget_faces * (len(l.faces) / float(max(total_faces, 1))))))
        if len(l.faces) > prop_target:
            simp = _decimate_layer_qem(l, prop_target)
            if len(simp.faces) < len(l.faces):
                did_decimate = True
            out.append(simp)
        else:
            out.append(l)
    return out, did_decimate


def _write_unified_obj(
    out_path: Path,
    mtl_filename: str,
    vertices: np.ndarray,
    normals: np.ndarray,
    faces: np.ndarray,
    *,
    uv: np.ndarray | None = None,
    colors: np.ndarray | None = None,
) -> None:
    """Write ONE unified OBJ (no o/g groups) so studio.html getTargetMesh() covers every layer."""
    header = [
        "# Reface 3D Consultation Studio - unified imported clinical mesh",
        f"mtllib {mtl_filename}",
        "usemtl default",
    ]
    with out_path.open("w", encoding="utf-8", buffering=1024 * 1024) as fh:
        fh.write("\n".join(header) + "\n")
        if colors is not None:
            v_lines = [
                f"v {x:.5f} {y:.5f} {z:.5f} {r:.4f} {g:.4f} {b:.4f}\n"
                for (x, y, z), (r, g, b) in zip(vertices.tolist(), colors.tolist())
            ]
        else:
            v_lines = [
                f"v {x:.5f} {y:.5f} {z:.5f}\n"
                for x, y, z in vertices.tolist()
            ]
        fh.writelines(v_lines)
        if uv is not None:
            fh.writelines(f"vt {u:.5f} {v:.5f}\n" for u, v in uv.tolist())
        fh.writelines(f"vn {nx:.5f} {ny:.5f} {nz:.5f}\n" for nx, ny, nz in normals.tolist())
        f1 = faces + 1
        if uv is not None:
            fh.writelines(
                f"f {a}/{a}/{a} {b}/{b}/{b} {c}/{c}/{c}\n"
                for a, b, c in f1.tolist()
            )
        else:
            fh.writelines(
                f"f {a}//{a} {b}//{b} {c}//{c}\n"
                for a, b, c in f1.tolist()
            )


def _render_frontal_preview(
    out_path: Path,
    vertices: np.ndarray,
    faces: np.ndarray,
    colors: np.ndarray,
) -> None:
    """Fast pure-NumPy + OpenCV frontal shaded thumbnail (640x480)."""
    canvas = np.full((PREVIEW_HEIGHT, PREVIEW_WIDTH, 3), (42, 23, 15), dtype=np.uint8)  # #0f172a in BGR
    if len(vertices) < 3 or len(faces) < 1:
        cv2.imwrite(str(out_path), canvas)
        return

    v_min = vertices.min(axis=0)
    v_max = vertices.max(axis=0)
    center = 0.5 * (v_min + v_max)
    centered = vertices - center
    span_x = float(max(v_max[0] - v_min[0], 1e-4))
    span_y = float(max(v_max[1] - v_min[1], 1e-4))
    margin = 0.86
    scale = min((PREVIEW_WIDTH * margin) / span_x, (PREVIEW_HEIGHT * margin) / span_y)

    if len(faces) > PREVIEW_MAX_FACES:
        step = len(faces) / float(PREVIEW_MAX_FACES)
        sel = np.floor(np.arange(PREVIEW_MAX_FACES) * step).astype(np.int32)
        draw_faces = faces[sel]
    else:
        draw_faces = faces

    tri = centered[draw_faces]  # (M, 3, 3)
    mean_z = tri[:, :, 2].mean(axis=1)
    order = np.argsort(mean_z)  # painter's back-to-front
    tri = tri[order]
    draw_faces = draw_faces[order]

    e1 = tri[:, 1] - tri[:, 0]
    e2 = tri[:, 2] - tri[:, 0]
    fn = np.cross(e1, e2)
    fn_len = np.linalg.norm(fn, axis=1, keepdims=True)
    good = fn_len[:, 0] > 1e-12
    fn[good] /= fn_len[good]
    light = np.array([0.28, 0.32, 0.90], dtype=np.float32)
    light /= np.linalg.norm(light)
    intensity = 0.38 + 0.62 * np.clip(np.abs(fn @ light), 0.15, 1.0)

    face_rgb = colors[draw_faces].mean(axis=1)
    face_bgr = np.clip(face_rgb[:, ::-1] * intensity[:, None] * 255.0, 0, 255).astype(np.uint8)

    px = np.round(PREVIEW_WIDTH * 0.5 + tri[:, :, 0] * scale).astype(np.int32)
    py = np.round(PREVIEW_HEIGHT * 0.5 - tri[:, :, 1] * scale).astype(np.int32)
    pts_all = np.stack([px, py], axis=2)

    for pts, bgr in zip(pts_all, face_bgr.tolist()):
        cv2.fillConvexPoly(canvas, pts, (int(bgr[0]), int(bgr[1]), int(bgr[2])), lineType=cv2.LINE_AA)

    cv2.imwrite(str(out_path), canvas)


def import_clinical_meshes(
    input_paths: list[Path],
    output_dir: Path,
    *,
    original_names: list[str] | None = None,
    unit: UnitMode = "auto",
    orientation: OrientationMode = "auto",
) -> dict:
    """Import one or more clinical 3D mesh files into a unified Reface Studio output folder."""
    if not input_paths:
        raise ValueError("Không có tệp nào để nhập.")
    if unit not in ("auto", "mm", "cm", "m"):
        raise ValueError(f"Đơn vị không hợp lệ: {unit}")
    if orientation not in ALLOWED_ORIENTATION_MODES:
        raise ValueError(f"Chế độ chuẩn hóa hướng không hợp lệ: {orientation}")

    names = original_names if original_names and len(original_names) == len(input_paths) else [p.name for p in input_paths]
    output_dir.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(prefix="reface_mesh_stage_") as tmp:
        stage_dir = Path(tmp)
        staged_meshes: list[tuple[Path, str]] = []
        companion_images: list[Path] = []
        seen_names: dict[str, int] = {}

        for src_path, orig_name in zip(input_paths, names):
            clean_name = Path(orig_name.replace("\\", "/")).name or src_path.name
            key = clean_name.lower()
            if key in seen_names:
                seen_names[key] += 1
                stem = Path(clean_name).stem
                suf = Path(clean_name).suffix
                clean_name = f"{stem}_{seen_names[key]}{suf}"
            else:
                seen_names[key] = 0
            dst = stage_dir / clean_name
            shutil.copy2(src_path, dst)
            ext = dst.suffix.lower()
            if ext in PRIMARY_MESH_EXTENSIONS:
                staged_meshes.append((dst, orig_name))
            elif ext in {".png", ".jpg", ".jpeg", ".webp"}:
                companion_images.append(dst)

        if not staged_meshes:
            raise ValueError("Không tìm thấy tệp lưới 3D chính (.stl, .ply, .obj, .glb hoặc .gltf).")

        layers: list[_LayerMesh] = []
        used_images: set[Path] = set()
        total_faces = 0
        for mesh_path, orig_name in staged_meshes:
            try:
                loaded_layers = _extract_geometries_from_file(
                    mesh_path, orig_name, companion_images, used_images, len(layers),
                )
            except Exception as exc:
                raise ValueError(f"Không thể đọc tệp '{orig_name}': {exc}") from exc
            for layer in loaded_layers:
                total_faces += len(layer.faces)
                if total_faces > MAX_COMBINED_FACES:
                    raise ValueError(
                        f"Tổng số tam giác vượt giới hạn {MAX_COMBINED_FACES:,} mặt. Hãy giảm độ phân giải mesh trước khi tải lên."
                    )
                layers.append(layer)

        if not layers:
            raise ValueError("Các tệp 3D tải lên không chứa lưới hình học hợp lệ.")

        # Shared bounding box across ALL layers preserves CBCT / IOS / Facial Scan co-registration.
        all_min = np.min([layer.vertices.min(axis=0) for layer in layers], axis=0)
        all_max = np.max([layer.vertices.max(axis=0) for layer in layers], axis=0)
        max_dim = float(np.max(all_max - all_min))

        is_organ_or_glb = any((l.ext in {".glb", ".gltf"} or bool(_ORGAN_RE.search(l.name or ""))) for l in layers)
        if unit == "m":
            scale = 1000.0
        elif unit == "cm":
            scale = 10.0
        elif unit == "mm":
            scale = 1.0
        elif is_organ_or_glb:  # auto scale for visceral organ / NIH3D GLB files
            if 0.0 < max_dim < 0.65:
                scale = 1000.0
            elif 0.65 <= max_dim < 3.5:
                scale = 200.0
            elif 3.5 <= max_dim < 55.0:
                scale = 10.0
            else:
                scale = 1.0
        else:  # auto
            scale = 1000.0 if (0.0 < max_dim < 2.5) else 1.0

        scaled_layers = [
            _LayerMesh(
                name=l.name,
                ext=l.ext,
                vertices=(l.vertices * scale).astype(np.float32),
                normals=l.normals,
                faces=l.faces,
                uv=l.uv,
                image=l.image,
                colors=l.colors,
                has_varied_colors=l.has_varied_colors,
            )
            for l in layers
        ]

        # Normalize orientation across ALL layers with ONE shared proper SO(3) rotation
        # (det == +1: preserves Left/Right anatomy and multi-layer co-registration).
        if orientation == "none":
            applied_orientation = "none"
        else:
            if orientation == "auto":
                rot_mat, applied_orientation = _detect_canonical_rotation(scaled_layers)
            else:
                rot_mat = _ORIENTATION_PRESETS[orientation]
                applied_orientation = orientation
            s_min = np.min([l.vertices.min(axis=0) for l in scaled_layers], axis=0).astype(np.float64)
            s_max = np.max([l.vertices.max(axis=0) for l in scaled_layers], axis=0).astype(np.float64)
            shared_center = 0.5 * (s_min + s_max)
            rotated_layers: list[_LayerMesh] = []
            for l in scaled_layers:
                rv = ((np.asarray(l.vertices, dtype=np.float64) - shared_center) @ rot_mat.T).astype(np.float32)
                rn = (np.asarray(l.normals, dtype=np.float64) @ rot_mat.T).astype(np.float32)
                n_len = np.linalg.norm(rn, axis=1, keepdims=True)
                good_n = n_len[:, 0] > 1e-8
                rn[good_n] /= n_len[good_n]
                rotated_layers.append(_LayerMesh(
                    name=l.name,
                    ext=l.ext,
                    vertices=rv,
                    normals=rn,
                    faces=l.faces,
                    uv=l.uv,
                    image=l.image,
                    colors=l.colors,
                    has_varied_colors=l.has_varied_colors,
                ))
            # Re-center combined bounding box precisely at (0, 0, 0)
            r_min = np.min([l.vertices.min(axis=0) for l in rotated_layers], axis=0)
            r_max = np.max([l.vertices.max(axis=0) for l in rotated_layers], axis=0)
            resid_center = 0.5 * (r_min + r_max)
            scaled_layers = [
                _LayerMesh(
                    name=l.name,
                    ext=l.ext,
                    vertices=(l.vertices - resid_center).astype(np.float32),
                    normals=l.normals,
                    faces=l.faces,
                    uv=l.uv,
                    image=l.image,
                    colors=l.colors,
                    has_varied_colors=l.has_varied_colors,
                )
                for l in rotated_layers
            ]

        # Record original vertex/face counts BEFORE smoothness auto-decimation
        original_vertices = int(sum(len(l.vertices) for l in scaled_layers))
        original_faces = int(sum(len(l.faces) for l in scaled_layers))

        # Auto-decimate heavy CBCT/IOS meshes in mm-space after orientation normalization
        # so multi-layer co-registration and QEM error metric stay crisp and smooth (60 FPS).
        scaled_layers, decimated = _auto_decimate_layers(scaled_layers)

        # Combine into one unified mesh
        vert_offsets: list[int] = []
        cursor = 0
        for l in scaled_layers:
            vert_offsets.append(cursor)
            cursor += len(l.vertices)

        combined_verts = np.concatenate([l.vertices for l in scaled_layers], axis=0)
        combined_normals = np.concatenate([l.normals for l in scaled_layers], axis=0)
        combined_faces = np.concatenate(
            [l.faces + off for l, off in zip(scaled_layers, vert_offsets)], axis=0
        )
        combined_colors = np.concatenate([l.colors for l in scaled_layers], axis=0)

        textured_indices = [i for i, l in enumerate(scaled_layers) if l.uv is not None and l.image is not None]
        obj_path = output_dir / "face_model_calibrated.obj"
        mtl_path = output_dir / "face_model_calibrated.mtl"
        tex_filename: str | None = None

        if len(textured_indices) == 1 and len(scaled_layers) == 1:
            # Mode 1: Single textured mesh
            layer = scaled_layers[0]
            assert layer.image is not None and layer.uv is not None
            tex_filename = "face_model_calibrated_texture.png"
            layer.image.save(output_dir / tex_filename, format="PNG", optimize=True)
            _write_mtl(mtl_path, tex_filename)
            _write_unified_obj(
                obj_path, "face_model_calibrated.mtl",
                combined_verts, combined_normals, combined_faces,
                uv=layer.uv,
            )
            color_mode = "textured"
        elif textured_indices:
            # Mode 2: Multi-mesh with at least one textured mesh -> append 4,096-color LUT strip
            primary_idx = textured_indices[0]
            primary_img = scaled_layers[primary_idx].image
            assert primary_img is not None
            w, h = primary_img.size
            if w < 512:
                new_w = 512
                new_h = max(1, int(round(h * (new_w / float(w)))))
                primary_img = primary_img.resize((new_w, new_h), Image.LANCZOS)
                w, h = primary_img.size
            total_h = h + _LUT_STRIP_HEIGHT
            combined_img = Image.new("RGB", (w, total_h))
            combined_img.paste(primary_img, (0, 0))
            combined_img.paste(_build_lut_strip(w), (0, h))
            tex_filename = "face_model_calibrated_texture.png"
            combined_img.save(output_dir / tex_filename, format="PNG", optimize=True)

            uv_parts: list[np.ndarray] = []
            for idx, l in enumerate(scaled_layers):
                if idx == primary_idx and l.uv is not None:
                    u = np.clip(l.uv[:, 0], 0.0, 1.0)
                    v_old = np.clip(l.uv[:, 1], 0.0, 1.0)
                    # Strip is at the bottom (v in [0, _LUT_STRIP_HEIGHT/total_h])
                    v_new = (float(_LUT_STRIP_HEIGHT) + v_old * float(h)) / float(total_h)
                    uv_parts.append(np.stack([u, v_new], axis=1).astype(np.float32))
                else:
                    uv_parts.append(_colors_to_lut_uv(l.colors, total_h))
            combined_uv = np.concatenate(uv_parts, axis=0)
            _write_mtl(mtl_path, tex_filename)
            _write_unified_obj(
                obj_path, "face_model_calibrated.mtl",
                combined_verts, combined_normals, combined_faces,
                uv=combined_uv,
            )
            color_mode = "hybrid_atlas"
        else:
            # Mode 3: Vertex colors / clinical palette (no texture image)
            _write_mtl(mtl_path, None)
            _write_unified_obj(
                obj_path, "face_model_calibrated.mtl",
                combined_verts, combined_normals, combined_faces,
                colors=combined_colors,
            )
            color_mode = "vertex_colors"

        _render_frontal_preview(
            output_dir / "preview_frontal.png",
            combined_verts,
            combined_faces,
            combined_colors,
        )

        final_size = (combined_verts.max(axis=0) - combined_verts.min(axis=0)).tolist()
        return {
            "source": "mesh_import",
            "layers": len(scaled_layers),
            "layer_names": [l.name for l in scaled_layers],
            "vertices": int(len(combined_verts)),
            "faces": int(len(combined_faces)),
            "original_vertices": original_vertices,
            "original_faces": original_faces,
            "decimated": bool(decimated),
            "color_mode": color_mode,
            "unit_requested": unit,
            "orientation_requested": orientation,
            "orientation_applied": applied_orientation,
            "scale_applied": float(scale),
            "dimensions_mm": [round(float(x), 2) for x in final_size],
            "has_texture": tex_filename is not None,
            "has_varied_colors": bool(any(l.has_varied_colors for l in scaled_layers)),
        }
