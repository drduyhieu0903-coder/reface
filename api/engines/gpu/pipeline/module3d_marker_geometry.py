"""Geometry-aware ArUco sticker removal for the frontal texture frame.

The sticker stays glued to the same skin in every frame, so no view ever sees the skin under it.
The mesh still tells us what that skin's *lighting* must look like:

1. Footprint: each decoded marker defines a plane homography. The white paper margin is
   measured along that plane, so the mask follows the printed sticker (plus its cast shadow)
   in perspective instead of a blob dilated by a fixed factor.
2. Shading: mesh normals are rasterized into the frame through the same vertex->pixel
   projection the UV atlas uses. A low-order spherical-harmonic lighting model fitted on the
   surrounding skin predicts the shading under the sticker from the surface orientation.
3. Albedo: skin reflectance (linear image / shading) is interpolated harmonically across
   the sticker, so the repaired colour joins the border exactly while the brightness follows
   the curvature of the forehead, cheek or chin.
4. Detail: pore-scale relative detail is copied from surrounding skin patches with a similar
   surface normal (similar foreshortening), placed at jittered positions to avoid tiling.

module4c runs this on the frontal texture frame once the UV projection is known
(marker_removal="geometry"). Without a mesh projection, or for a sticker it cannot repair,
remove_markers_for_texture_frame falls back to the module3c inpaint.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

_LOCAL_SQUARE = np.array([[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]], dtype=np.float64)


# ----------------------------------------------------------------------------- geometry

def view_direction(proj_m: np.ndarray, landmarks_3d: Optional[np.ndarray] = None,
                   vertices: Optional[np.ndarray] = None,
                   vertex_normals: Optional[np.ndarray] = None) -> Optional[np.ndarray]:
    """Unit vector in mesh space pointing toward the camera of the affine vertex projection."""
    linear = np.asarray(proj_m, dtype=np.float64)[:3, :2]
    d = np.cross(linear[:, 0], linear[:, 1])
    n = np.linalg.norm(d)
    if not np.isfinite(n) or n < 1e-12:
        return None
    d /= n
    if landmarks_3d is not None and len(landmarks_3d) > 468:
        # The nose tip (landmark 1) is the point of the face closest to the camera.
        if (landmarks_3d[1] - landmarks_3d[:468].mean(axis=0)) @ d < 0:
            d = -d
    elif vertex_normals is not None and len(vertex_normals):
        if np.median(vertex_normals @ d) < 0:
            d = -d
    return d


def rasterize_normals(px: np.ndarray, py: np.ndarray, depth: np.ndarray, triangles: np.ndarray,
                      vertex_normals: np.ndarray, toward_camera: np.ndarray,
                      box: Tuple[int, int, int, int]) -> Tuple[np.ndarray, np.ndarray]:
    """Per-pixel visible surface normal inside box=(x0, y0, x1, y1), painter's-algorithm z-order."""
    x0, y0, x1, y1 = box
    h, w = y1 - y0, x1 - x0
    xy = np.column_stack([px - x0, py - y0])
    tri_xy = xy[triangles]
    finite = np.isfinite(tri_xy).all(axis=(1, 2))
    lo, hi = np.nanmin(tri_xy, axis=1), np.nanmax(tri_xy, axis=1)
    sel = np.nonzero(finite & (hi[:, 0] >= 0) & (lo[:, 0] < w) & (hi[:, 1] >= 0) & (lo[:, 1] < h))[0]
    normals = np.zeros((h, w, 3), dtype=np.float32)
    valid = np.zeros((h, w), dtype=bool)
    if not len(sel):
        return normals, valid
    sel = sel[np.argsort(depth[triangles[sel]].mean(axis=1))]  # far to near
    ids = np.full((h, w), -1.0, dtype=np.float32)
    fixed = np.rint(tri_xy[sel] * 16).astype(np.int32)
    for t, pts in zip(sel, fixed):
        cv2.fillConvexPoly(ids, pts, float(t), lineType=cv2.LINE_8, shift=4)
    ys, xs = np.nonzero(ids >= 0)
    if not len(ys):
        return normals, valid
    tri = triangles[ids[ys, xs].astype(np.int64)]
    a, b, c = xy[tri[:, 0]], xy[tri[:, 1]], xy[tri[:, 2]]
    p = np.column_stack([xs, ys]).astype(np.float64)
    v0, v1, v2 = b - a, c - a, p - a
    den = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]
    den = np.where(np.abs(den) < 1e-9, 1e-9, den)
    l1 = (v2[:, 0] * v1[:, 1] - v1[:, 0] * v2[:, 1]) / den
    l2 = (v0[:, 0] * v2[:, 1] - v2[:, 0] * v0[:, 1]) / den
    bary = np.clip(np.column_stack([1 - l1 - l2, l1, l2]), 0, 1)
    bary /= np.maximum(bary.sum(axis=1, keepdims=True), 1e-9)
    n = np.einsum("ij,ijk->ik", bary, vertex_normals[tri])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    # Visible surfaces face the camera, whatever the mesh winding says.
    n *= np.where(n @ toward_camera < 0, -1.0, 1.0)[:, None]
    normals[ys, xs] = n
    valid[ys, xs] = True
    # Shading is low-frequency: smoothing hides raster cracks and faceting of the mesh.
    weight = cv2.GaussianBlur(valid.astype(np.float32), (0, 0), 2.0)
    smooth = cv2.GaussianBlur(normals, (0, 0), 2.0) / np.maximum(weight, 1e-6)[:, :, None]
    smooth /= np.maximum(np.linalg.norm(smooth, axis=2, keepdims=True), 1e-9)
    normals = np.where(valid[:, :, None], smooth, 0).astype(np.float32)
    return normals, valid


# ----------------------------------------------------------------------------- solvers

def _poisson_solve(values: np.ndarray, domain: np.ndarray, guidance: Optional[np.ndarray] = None) -> np.ndarray:
    """Solve lap(u) = guidance in domain, u = values outside (Dirichlet), Neumann at the box edge."""
    out = values.astype(np.float64).copy()
    ys, xs = np.nonzero(domain)
    n = len(ys)
    if not n:
        return out
    h, w = domain.shape
    index = -np.ones((h, w), dtype=np.int64)
    index[ys, xs] = np.arange(n)
    channels = out.shape[2] if out.ndim == 3 else 1
    rhs = np.zeros((n, channels))
    diag = np.zeros(n)
    rows, cols = [], []
    flat = out.reshape(h, w, channels)
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        ny, nx = ys + dy, xs + dx
        inside = (ny >= 0) & (ny < h) & (nx >= 0) & (nx < w)
        diag += inside
        nyc, nxc = np.clip(ny, 0, h - 1), np.clip(nx, 0, w - 1)
        unknown = inside & domain[nyc, nxc]
        rows.append(np.nonzero(unknown)[0])
        cols.append(index[nyc[unknown], nxc[unknown]])
        known = inside & ~domain[nyc, nxc]
        rhs[known] += flat[nyc[known], nxc[known]]
    if guidance is not None:
        g = guidance.reshape(h, w, -1)[ys, xs]
        rhs -= g
    r = np.concatenate([np.arange(n)] + rows)
    c = np.concatenate([np.arange(n)] + cols)
    v = np.concatenate([diag] + [-np.ones(len(x)) for x in rows])
    lu = splu(sparse.csc_matrix((v, (r, c)), shape=(n, n)))
    sol = lu.solve(rhs)
    flat[ys, xs] = sol
    return flat.reshape(out.shape)


def _sh_basis(normals: np.ndarray, order: int) -> np.ndarray:
    nx, ny, nz = normals[..., 0], normals[..., 1], normals[..., 2]
    terms = [np.ones_like(nx), nx, ny, nz]
    if order >= 2:
        terms += [nx * ny, nx * nz, ny * nz, nx * nx - ny * ny, 3 * nz * nz - 1]
    return np.stack(terms, axis=-1)


def fit_shading(normals: np.ndarray, luminance: np.ndarray, order: int = 2,
                ridge: float = 0.15) -> Tuple[np.ndarray, float]:
    """Ridge-regularized spherical-harmonic fit of linear luminance; returns coefficients and R^2."""
    basis = _sh_basis(normals, order)
    scale = float(np.median(luminance))
    y = luminance / max(scale, 1e-6)
    penalty = np.full(basis.shape[1], ridge * len(y))
    penalty[0] = 0.0
    coef = np.linalg.solve(basis.T @ basis + np.diag(penalty), basis.T @ y)
    resid = y - basis @ coef
    r2 = 1.0 - float(resid.var()) / max(float(y.var()), 1e-12)
    return coef * scale, r2


# ----------------------------------------------------------------------------- masks

def _to_linear(img_bgr: np.ndarray) -> np.ndarray:
    return np.power(img_bgr.astype(np.float64) / 255.0, 2.2)


def _to_srgb(lin: np.ndarray) -> np.ndarray:
    return np.power(np.clip(lin, 0, 1), 1 / 2.2) * 255.0


def skin_mask(img_bgr: np.ndarray) -> np.ndarray:
    b, g, r = [c.astype(np.int32) for c in cv2.split(img_bgr)]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    return (r >= b + 4) & (gray >= 55) & (gray <= 245)


def _paper_like(img_bgr: np.ndarray, skin_gray: float, skin_rb: float) -> np.ndarray:
    """Bright and less red than skin. Paper under warm light can be as chromatic as skin,
    but it is never as red-shifted (skin R-B is large; paper R-B is near zero or negative)."""
    b, g, r = [c.astype(np.float32) for c in cv2.split(img_bgr)]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    bright = gray >= max(skin_gray + 0.3 * (255.0 - skin_gray), skin_gray + 14.0)
    if skin_rb >= 10:
        return bright & ((r - b) <= 0.45 * skin_rb)
    return bright


def paper_mask(img_bgr: np.ndarray, corners: np.ndarray, side_px: float) -> Tuple[np.ndarray, np.ndarray]:
    """White sticker paper connected to the marker, measured in the marker plane.

    Each side's paper edge is the strongest bright->dark step outward of the black square,
    found on nine profiles in marker-plane coordinates (so perspective is handled).
    Returns (paper mask incl. black square, homography local->image)."""
    h, w = img_bgr.shape[:2]
    quad = np.asarray(corners, dtype=np.float64).reshape(4, 2)
    hom = cv2.getPerspectiveTransform(_LOCAL_SQUARE.astype(np.float32), quad.astype(np.float32))
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    rb = img_bgr[:, :, 2].astype(np.float32) - img_bgr[:, :, 0].astype(np.float32)

    def warp(local: np.ndarray) -> np.ndarray:
        return cv2.perspectiveTransform(local.reshape(-1, 1, 2).astype(np.float32), hom).reshape(-1, 2)

    def sample(arr: np.ndarray, local: np.ndarray) -> np.ndarray:
        pts = warp(local)
        return cv2.remap(arr, pts[:, 0].reshape(-1, 1).astype(np.float32), pts[:, 1].reshape(-1, 1).astype(np.float32),
                         cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).ravel()

    ring_t = np.linspace(-1.9, 1.9, 39)
    ring = np.array([(x, y) for x in ring_t for y in ring_t if 1.45 < max(abs(x), abs(y)) < 1.9])
    ring_gray, ring_rb = sample(gray, ring), sample(rb, ring)
    skin_like = (ring_rb > 4) & (ring_gray > 55)
    if skin_like.sum() >= 10:
        ring_gray, ring_rb = ring_gray[skin_like], ring_rb[skin_like]
    skin_gray = float(np.median(ring_gray))
    skin_rb = float(np.median(ring_rb))
    paper_gray = max(skin_gray + 0.3 * (255.0 - skin_gray), skin_gray + 14.0)

    step = 0.01
    ts = np.arange(0.5, 1.4 + step / 2, step)
    k = max(2, int(round(0.03 / step)))
    across = np.linspace(-0.42, 0.42, 9)
    extent = {}
    for name, axis, sign in (("left", 0, -1), ("right", 0, 1), ("top", 1, -1), ("bottom", 1, 1)):
        stops = []
        for a in across:
            local = np.zeros((len(ts), 2))
            local[:, axis] = sign * ts
            local[:, 1 - axis] = a
            g, c = sample(gray, local), sample(rb, local)
            best, stop = 0.0, None
            for i in range(k, len(ts) - k):
                inner, outer = g[i - k:i].mean(), g[i:i + k].mean()
                # The step must start on paper: brighter than skin and not red-shifted like skin
                # (otherwise the skin->hair edge at the hairline would win).
                paper_inner = inner >= paper_gray and (skin_rb < 10 or c[i - k:i].mean() <= 0.5 * skin_rb)
                if paper_inner and inner - outer > best:
                    best, stop = inner - outer, ts[i]
            if stop is not None and best > 10:
                stops.append(stop)
        extent[name] = float(np.clip(np.median(stops), 0.5, 1.35)) if stops else 0.5

    pad = 1.5 / max(side_px, 1.0)  # half a pixel of anti-aliasing on each side
    rect = np.array([[-extent["left"] - pad, -extent["top"] - pad], [extent["right"] + pad, -extent["top"] - pad],
                     [extent["right"] + pad, extent["bottom"] + pad], [-extent["left"] - pad, extent["bottom"] + pad]])
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillConvexPoly(mask, np.rint(warp(rect) * 16).astype(np.int32), 255, shift=4)

    # Hand-cut paper is rarely a perfect rectangle: add paper-like blobs touching it.
    search_local = np.array([[-1.4, -1.4], [1.4, -1.4], [1.4, 1.4], [-1.4, 1.4]])
    search = np.zeros((h, w), dtype=np.uint8)
    cv2.fillConvexPoly(search, np.rint(warp(search_local)).astype(np.int32), 255)
    white = (search > 0) & _paper_like(img_bgr, skin_gray, skin_rb)
    count, labels = cv2.connectedComponents(white.astype(np.uint8))
    touching = np.unique(labels[(cv2.dilate(mask, np.ones((3, 3), np.uint8)) > 0) & white])
    touching = touching[touching > 0]
    if len(touching):
        mask[np.isin(labels, touching)] = 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    return mask > 0, hom


def shadow_mask(img_bgr: np.ndarray, paper: np.ndarray, side_px: float, protect: np.ndarray) -> np.ndarray:
    """Skin darkened by the sticker's cast shadow or lifted edge, connected to the paper."""
    reach = max(3, int(round(0.15 * side_px)))
    fringe = max(2, int(round(0.06 * side_px)))
    lum = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    near = cv2.dilate(paper.astype(np.uint8), cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * (reach + fringe) + 1,) * 2)) > 0
    b, r = img_bgr[:, :, 0].astype(np.int32), img_bgr[:, :, 2].astype(np.int32)
    # Reference brightness from surrounding skin only: brows and hair would drag it down.
    keep = (~near & ~protect & (r > b + 4) & (lum > 55)).astype(np.float32)
    sigma = max(3.0, 0.35 * side_px)
    ref = cv2.GaussianBlur(lum * keep, (0, 0), sigma) / np.maximum(cv2.GaussianBlur(keep, (0, 0), sigma), 1e-3)
    ref = np.where(cv2.GaussianBlur(keep, (0, 0), sigma) > 1e-3, ref, np.median(lum[keep > 0]) if keep.any() else lum.mean())
    skinish = near & ~paper & ~protect & (lum > 0.35 * ref) & (r > b)

    def grow(seed, allowed, steps):
        for _ in range(steps):
            nxt = (cv2.dilate(seed.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & (allowed | seed)
            if (nxt == seed).all():
                break
            seed = nxt
        return seed

    # Hysteresis: a clear shadow (<90% of the surround) seeds, its soft penumbra (<97%) follows,
    # otherwise the penumbra left behind reads as a dark outline once the umbra is repainted.
    strong = grow(paper.copy(), skinish & (lum < 0.9 * ref), reach)
    if not (strong & ~paper).any():
        return strong & ~paper
    return grow(strong, skinish & (lum < 0.97 * ref), fringe) & ~paper


def eyebrow_mask(shape: Tuple[int, int], landmarks: Optional[np.ndarray]) -> np.ndarray:
    mask = np.zeros(shape, dtype=np.uint8)
    if landmarks is None or len(landmarks) <= 336:
        return mask > 0
    for indices in ((46, 53, 52, 65, 55, 70, 63, 105, 66, 107),
                    (276, 283, 282, 295, 285, 300, 293, 334, 296, 336)):
        points = np.asarray(landmarks)[list(indices), :2]
        if np.isfinite(points).all():
            cv2.fillConvexPoly(mask, cv2.convexHull(np.rint(points).astype(np.int32)), 255)
    return cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0


# ----------------------------------------------------------------------------- detail

def _transfer_detail(rel_detail: np.ndarray, donor_ok: np.ndarray, target: np.ndarray,
                     normals: np.ndarray, normals_ok: np.ndarray, patch: int, seed: int) -> np.ndarray:
    """Jittered patch transfer of relative detail from donors with a similar normal."""
    h, w = target.shape
    half = patch // 2
    size = 2 * half + 1
    safe = cv2.erode(donor_ok.astype(np.uint8), np.ones((size, size), np.uint8),
                     borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
    dy, dx = np.nonzero(safe[::2, ::2])
    dy, dx = dy * 2, dx * 2
    out = np.zeros(rel_detail.shape, dtype=np.float64)
    if len(dy) < 4:
        return out
    energy = np.zeros((h, w, 1))
    win = np.hanning(size + 2)[1:-1]
    weight = np.outer(win, win)[:, :, None]
    donor_n = np.where(normals_ok[dy, dx][:, None], normals[dy, dx], 0)
    rng = np.random.default_rng(seed)
    ty, tx = np.nonzero(target)
    y0, y1, x0, x1 = ty.min() - half, ty.max() + half, tx.min() - half, tx.max() + half
    step = max(2, half)
    for cy in range(y0, y1 + 1, step):
        for cx in range(x0, x1 + 1, step):
            y = int(np.clip(cy + rng.integers(-step // 2, step // 2 + 1), 0, h - 1))
            x = int(np.clip(cx + rng.integers(-step // 2, step // 2 + 1), 0, w - 1))
            a0, a1 = max(0, y - half), min(h, y + half + 1)
            b0, b1 = max(0, x - half), min(w, x + half + 1)
            if not target[a0:a1, b0:b1].any():
                continue
            n_t = normals[y, x] if normals_ok[y, x] else None
            dist = ((dy - y) ** 2 + (dx - x) ** 2) / float(patch * patch * 16)
            if n_t is not None:
                dist = dist + 40.0 * np.sum((donor_n - n_t) ** 2, axis=1)
            pool = min(len(dist), 24)
            pick = rng.choice(np.argpartition(dist, pool - 1)[:pool])
            sy, sx = dy[pick], dx[pick]
            src = rel_detail[sy + a0 - y:sy + a1 - y, sx + b0 - x:sx + b1 - x]
            if rng.random() < 0.5:
                # Pores are isotropic at this scale; mirroring doubles donor variety.
                src = src[:, ::-1]
                wsl = weight[a0 - y + half:a1 - y + half, b0 - x + half:b1 - x + half][:, ::-1]
            else:
                wsl = weight[a0 - y + half:a1 - y + half, b0 - x + half:b1 - x + half]
            if src.shape[:2] != wsl.shape[:2]:
                continue
            out[a0:a1, b0:b1] += wsl * src
            energy[a0:a1, b0:b1] += wsl ** 2
    return out / np.sqrt(np.maximum(energy, 1e-6))


# ----------------------------------------------------------------------------- markers

def collect_marker_quads(img_bgr: np.ndarray, corners: Optional[Sequence] = None,
                         ids: Optional[Sequence[int]] = None, detector=None) -> List[np.ndarray]:
    """Decoded markers of the frame plus any the detector or the undecoded-sticker scan adds."""
    from .module3c_marker_inpaint import detect_undecoded_sticker_quads_on_skin, filter_genuine_face_markers
    quads = [np.asarray(c, dtype=np.float64).reshape(4, 2) for c in (corners or [])]
    ids = list(ids) if ids is not None else list(range(len(quads)))
    if detector is not None:
        try:
            det = detector(img_bgr)
            raw_ids = det.get("ids")
            det_ids = [int(x) for x in np.asarray(raw_ids).ravel()] if raw_ids is not None else []
            centers = [q.mean(axis=0) for q in quads]
            for c, i in zip(det.get("corners", []), det_ids):
                q = np.asarray(c, dtype=np.float64).reshape(4, 2)
                if all(np.linalg.norm(q.mean(axis=0) - e) >= 25.0 for e in centers):
                    quads.append(q)
                    ids.append(i)
                    centers.append(q.mean(axis=0))
        except Exception:
            pass
    quads, _ = filter_genuine_face_markers(quads, ids, img_bgr.shape)
    quads = [np.asarray(q, dtype=np.float64).reshape(4, 2) for q in quads]
    if len(quads) < 4:
        for q in detect_undecoded_sticker_quads_on_skin(img_bgr, quads):
            quads.append(np.asarray(q, dtype=np.float64).reshape(4, 2))
    return quads


# ----------------------------------------------------------------------------- main

def _repair_marker(img_bgr: np.ndarray, out: np.ndarray, full: np.ndarray, quad: np.ndarray, side: float,
                   paper: np.ndarray, all_paper: np.ndarray, shared: Dict, seed: int) -> Dict:
    """Repaint one sticker (paper + cast shadow) into `out`; `out`/`full` change only on success."""
    h, w = img_bgr.shape[:2]
    skin_all, brows_wide = shared["skin"], shared["brows_wide"]
    gray_all, rb_all, lin_all = shared["gray"], shared["rb"], shared["linear"]
    info = {"side_px": round(side, 1)}
    # Hair and brow strands stay untouched unless the paper itself covers them.
    ring_px = cv2.dilate(paper.astype(np.uint8), np.ones((int(side) | 1,) * 2, np.uint8)).astype(bool) & skin_all & ~paper
    local_skin = float(np.median(gray_all[ring_px])) if ring_px.any() else 128.0
    skin_chroma = float(np.median(rb_all[ring_px] / np.maximum(gray_all[ring_px], 1.0))) if ring_px.any() else 0.25
    # Right next to the paper only grey-black strands count as hair: skin in the sticker's
    # contact shadow is dark too but keeps (even gains) its red-brown chroma, and must blend.
    feather = max(3, int(round(0.06 * side)))
    reach_zone = cv2.dilate(paper.astype(np.uint8), cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * (2 * feather + 2) + 1,) * 2)) > 0
    grey = rb_all < 0.6 * skin_chroma * gray_all
    hair = ((gray_all < 0.62 * local_skin) & (grey | ~reach_zone)) | (brows_wide & ~reach_zone & (gray_all < 0.8 * local_skin))
    protect = hair & ~paper
    # Mixed paper/hair pixels on the paper edge are repainted so hair does not end in a ruler line.
    protect &= ~(cv2.dilate(paper.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
    # A small dark blob hugging the paper is its cast shadow, not hair.
    _, dark_labels, dark_stats, _ = cv2.connectedComponentsWithStats(protect.astype(np.uint8))
    hugging = np.unique(dark_labels[(cv2.dilate(paper.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0) & protect])
    for lbl in hugging[hugging > 0]:
        if dark_stats[lbl, cv2.CC_STAT_AREA] < 0.06 * side * side and not (brows_wide & (dark_labels == lbl)).any():
            protect[dark_labels == lbl] = False
    shadow = shadow_mask(img_bgr, paper, side, protect | brows_wide)
    core = cv2.dilate((paper | shadow).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0
    core &= ~protect
    region = cv2.dilate(core.astype(np.uint8), cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * feather + 1,) * 2)) > 0
    region &= ~protect
    if not region.any():
        raise ValueError("empty sticker region")
    info["shadow_px"] = int(shadow.sum())

    margin = int(max(40, 0.9 * side))
    ys, xs = np.nonzero(region)
    x0, x1 = max(0, xs.min() - margin), min(w, xs.max() + margin + 1)
    y0, y1 = max(0, ys.min() - margin), min(h, ys.max() + margin + 1)
    box = np.s_[y0:y1, x0:x1]
    r_core, r_region = core[box], region[box]
    lin = lin_all[box]
    normals, n_ok = rasterize_normals(shared["px"], shared["py"], shared["depth"], shared["triangles"],
                                      shared["normals"], shared["toward"], (x0, y0, x1, y1))
    others = all_paper[box] & ~paper[box]
    donor_skin = skin_all[box] & ~brows_wide[box] & ~protect[box] & ~cv2.dilate(
        (r_region | others).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)

    # --- shading from the mesh normals, fitted on the surrounding skin
    lum = lin @ np.array([0.0722, 0.7152, 0.2126])
    ring = donor_skin & n_ok & (cv2.distanceTransform((~r_region).astype(np.uint8), cv2.DIST_L2, 5) < 0.75 * side)
    shading = None
    if ring.sum() > 200 and n_ok[r_region].mean() > 0.8:
        order = 2 if ring.sum() > 1500 else 1
        coef, r2 = fit_shading(normals[ring], lum[ring], order=order)
        s = _sh_basis(normals, order) @ coef
        ok = n_ok & (s > 0.05 * np.median(lum[ring]))
        if ok[r_region].mean() > 0.8:
            shading = np.where(ok, s, np.nan)
            info.update(shading_order=order, shading_r2=round(r2, 3))
    if shading is None:
        shading = np.ones(lum.shape)
        info["shading_order"] = 0
    else:
        # Keep the geometric shading relative to its own boundary trend; never invent >25%.
        known = np.isfinite(shading)
        s_fill = np.where(known, shading, 0.0)
        trend = _poisson_solve(s_fill[:, :, None], r_region | ~known)[:, :, 0]
        ratio = np.where(known, np.clip(s_fill / np.maximum(trend, 1e-6), 0.8, 1.25), 1.0)
        shading = np.where(r_region | ~known, trend * ratio, s_fill)

    # --- albedo interpolated across the sticker; knowns are the non-hair skin around it
    albedo = lin / np.maximum(shading, 1e-6)[:, :, None]
    known = (skin_all[box] & ~hair[box] & ~r_region
             & ~cv2.dilate(others.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool))
    albedo_fill = _poisson_solve(albedo, ~known)
    base = albedo_fill * shading[:, :, None]

    # --- pore-scale detail (luminance only) from skin with a similar orientation
    blur = cv2.GaussianBlur(lum, (0, 0), 2.0)
    rel = lum / np.maximum(blur, 1e-6) - 1.0
    dist_out = cv2.distanceTransform((~r_region).astype(np.uint8), cv2.DIST_L2, 5)
    near_donor = donor_skin & (dist_out < 1.2 * side)
    if near_donor.sum() > 50:
        mad = float(np.median(np.abs(rel[near_donor] - np.median(rel[near_donor])))) * 1.4826
        # Hair strands, moles and specular glints are structure, not texture: keep them out.
        structure = cv2.dilate((np.abs(rel) > 3.5 * mad).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        donors = near_donor & ~structure
        rel = np.clip(rel, -2.5 * mad, 2.5 * mad)
        patch = int(np.clip(0.22 * side, 10, 28))
        detail = _transfer_detail(rel[:, :, None], donors, r_region, normals, n_ok, patch, seed)[:, :, 0]
        spread = float(np.median(np.abs(detail[r_region]))) * 1.4826
        detail *= mad / max(spread, 1e-6)
        info["detail_mad"] = round(mad, 4)
    else:
        detail = np.zeros(lum.shape)
    filled = _to_srgb(base * (1.0 + detail[:, :, None]))
    if not np.isfinite(filled[r_region]).all():
        raise ValueError("non-finite repair")

    # --- composite: full strength on paper + shadow, cosine ramp to zero at the region edge
    dist = cv2.distanceTransform((~r_core).astype(np.uint8), cv2.DIST_L2, 5)
    alpha = 0.5 * (1 + np.cos(np.pi * np.clip(dist / feather, 0, 1)))
    alpha[~r_region] = 0
    alpha[r_core] = 1
    a = alpha[:, :, None]
    out[box] = out[box] * (1 - a) + np.nan_to_num(filled) * a
    full[box] |= r_region
    return info


def remove_markers_with_geometry(
    img_bgr: np.ndarray,
    markers: Sequence[np.ndarray],
    vertex_px: np.ndarray,
    vertex_py: np.ndarray,
    triangles: np.ndarray,
    vertex_normals: np.ndarray,
    vertices: np.ndarray,
    toward_camera: np.ndarray,
    landmarks_2d: Optional[np.ndarray] = None,
    seed: int = 7,
) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """Return (clean image, repaired-area mask, stats). Markers are 4x2 corner arrays.

    stats["failed"] lists the indices of markers this method could not repair; the caller
    decides how to fall back for them.
    """
    h, w = img_bgr.shape[:2]
    out = img_bgr.astype(np.float64).copy()
    brows = eyebrow_mask((h, w), landmarks_2d)
    shared = dict(
        skin=skin_mask(img_bgr), linear=_to_linear(img_bgr),
        # Brow strands reach past the landmark hull.
        brows_wide=cv2.dilate(brows.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))) > 0,
        gray=cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32),
        rb=img_bgr[:, :, 2].astype(np.float32) - img_bgr[:, :, 0].astype(np.float32),
        px=np.asarray(vertex_px, dtype=np.float64), py=np.asarray(vertex_py, dtype=np.float64),
        triangles=np.asarray(triangles, dtype=np.int64), normals=np.asarray(vertex_normals, dtype=np.float64),
        depth=np.asarray(vertices, dtype=np.float64) @ toward_camera, toward=toward_camera,
    )
    full = np.zeros((h, w), dtype=bool)
    stats: Dict = {"markers_removed": 0, "markers": [], "failed": []}

    papers = []
    for k, corners in enumerate(markers):
        quad = np.asarray(corners, dtype=np.float64).reshape(4, 2)
        side = float(np.mean(np.linalg.norm(quad - np.roll(quad, 1, axis=0), axis=1)))
        try:
            paper, _ = paper_mask(img_bgr, quad, side)
        except Exception:
            paper = None
        papers.append((k, quad, side, paper))
    known_papers = [p[3] for p in papers if p[3] is not None]
    all_paper = np.any(known_papers, axis=0) if known_papers else np.zeros((h, w), bool)

    for k, quad, side, paper in papers:
        try:
            if paper is None or not paper.any():
                raise ValueError("sticker paper not found")
            info = _repair_marker(img_bgr, out, full, quad, side, paper, all_paper, shared, seed + k)
        except Exception as err:
            stats["failed"].append(k)
            stats["markers"].append({"side_px": round(side, 1), "error": str(err)[:120]})
            continue
        stats["markers"].append(info)
        stats["markers_removed"] += 1

    return np.clip(np.rint(out), 0, 255).astype(np.uint8), full.astype(np.uint8) * 255, stats


_MAPPING_KEYS = ("px", "py", "triangles", "vertex_normals", "vertices", "proj_m")


def _usable_mapping(mapping: Optional[Dict]) -> bool:
    if not mapping or any(mapping.get(key) is None for key in _MAPPING_KEYS):
        return False
    n = len(mapping["vertices"])
    return (n > 0 and len(mapping["px"]) == n and len(mapping["py"]) == n and len(mapping["vertex_normals"]) == n
            and len(mapping["triangles"]) > 0 and np.isfinite(mapping["px"]).any())


def _legacy_inpaint(img_bgr: np.ndarray, quads: Optional[List[np.ndarray]], detector) -> Tuple[np.ndarray, np.ndarray, Dict]:
    from .module3c_marker_inpaint import inpaint_aruco_markers_from_image
    return inpaint_aruco_markers_from_image(img_bgr, corners_list=quads, detector_func=detector,
                                            expansion_factor=1.68, inpaint_radius=12)


def remove_markers_for_texture_frame(
    img_bgr: np.ndarray,
    corners: Optional[Sequence] = None,
    ids: Optional[Sequence[int]] = None,
    mapping: Optional[Dict] = None,
    landmarks_2d: Optional[np.ndarray] = None,
    detector=None,
) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """Remove every ArUco sticker from the texture frame, using the mesh when it is available.

    mapping holds the vertex->frame projection of the UV atlas: px, py (pixel coordinates per
    vertex), triangles, vertex_normals, vertices (the projected vertex positions), proj_m (the
    affine 4x2 part of the projection) and optionally landmarks_3d (to orient the view).
    Without a usable mapping, or for markers the geometry method cannot repair, the module3c
    inpaint is used. Returns (clean image, repaired mask uint8 0/255, stats with "method").
    """
    if not _usable_mapping(mapping):
        clean, mask, legacy = _legacy_inpaint(img_bgr, [np.asarray(c).reshape(4, 2) for c in corners or []] or None,
                                              detector)
        return clean, mask, {"method": "inpaint", "markers_removed": int(legacy.get("markers_inpainted", 0) or 0),
                             "legacy": legacy}
    try:
        quads = collect_marker_quads(img_bgr, corners, ids, detector)
        toward = view_direction(mapping["proj_m"], mapping.get("landmarks_3d"),
                                vertex_normals=np.asarray(mapping["vertex_normals"]))
        if toward is None:
            raise ValueError("degenerate projection")
        if not quads:
            h, w = img_bgr.shape[:2]
            return img_bgr.copy(), np.zeros((h, w), np.uint8), {"method": "geometry", "markers_removed": 0, "markers": []}
        clean, mask, stats = remove_markers_with_geometry(
            img_bgr, quads, mapping["px"], mapping["py"], mapping["triangles"], mapping["vertex_normals"],
            mapping["vertices"], toward, landmarks_2d=landmarks_2d)
    except Exception as err:
        clean, mask, legacy = _legacy_inpaint(img_bgr, [np.asarray(c).reshape(4, 2) for c in corners or []] or None,
                                              detector)
        return clean, mask, {"method": "inpaint", "geometry_error": str(err)[:200], "legacy": legacy,
                             "markers_removed": int(legacy.get("markers_inpainted", 0) or 0)}

    failed = stats.pop("failed")
    stats["method"] = "geometry"
    if failed:
        clean, legacy_mask, _ = _legacy_inpaint(clean, [quads[i] for i in failed], None)
        mask = np.maximum(mask, legacy_mask.astype(np.uint8))
        stats["method"] = "geometry+inpaint"
        stats["fallback_markers"] = len(failed)
    return clean, mask, stats
