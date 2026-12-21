"""Clinical multi-file 3D mesh importer (STL / PLY / OBJ + MTL / textures).

Supports co-registered CBCT (.stl), Intraoral Scan (.ply/.stl/.obj), and
Facial Scan (.obj/.ply + texture) uploads. Exports ONE unified OBJ mesh so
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

PRIMARY_MESH_EXTENSIONS = {".stl", ".ply", ".obj"}
COMPANION_EXTENSIONS = {".mtl", ".png", ".jpg", ".jpeg", ".webp"}
ALLOWED_IMPORT_EXTENSIONS = PRIMARY_MESH_EXTENSIONS | COMPANION_EXTENSIONS
MAX_COMBINED_FACES = 1_000_000
MAX_TEXTURE_SIDE = 4096
PREVIEW_WIDTH = 640
PREVIEW_HEIGHT = 480
PREVIEW_MAX_FACES = 18_000

_LUT_COLS = 256
_LUT_ROWS = 16
_LUT_STRIP_HEIGHT = 64  # 4 px per row so bilinear filtering never bleeds across swatches

_BONE_RE = re.compile(r"(cbct|bone|skull|mandib|maxill|crani|\bct\b|xuong)", re.IGNORECASE)
_TEETH_RE = re.compile(r"(ios|teeth|tooth|arch|upper|lower|dental|gingiva|intraoral|rang|ham)", re.IGNORECASE)
_SKIN_RE = re.compile(r"(face|facial|skin|soft|scaniverse|mat)", re.IGNORECASE)
_FALLBACK_PALETTE: list[tuple[float, float, float]] = [
    (0.93, 0.89, 0.82),  # bone ivory
    (0.95, 0.95, 0.97),  # dental enamel
    (0.89, 0.74, 0.65),  # warm skin
    (0.60, 0.82, 0.96),  # surgical guide blue
]

UnitMode = Literal["auto", "mm", "cm", "m"]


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


def _pick_layer_color(name: str, ext: str, index: int) -> tuple[float, float, float]:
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


def _extract_vertex_colors(mesh: trimesh.Trimesh, fallback: tuple[float, float, float]) -> np.ndarray:
    n_verts = len(mesh.vertices)
    default = np.tile(np.array(fallback, dtype=np.float32), (n_verts, 1))
    visual = mesh.visual
    if not isinstance(visual, ColorVisuals):
        return default
    try:
        if visual.kind == "vertex" and visual.vertex_colors is not None and len(visual.vertex_colors) == n_verts:
            vc = np.asarray(visual.vertex_colors, dtype=np.float32)[:, :3]
            if vc.max() > 1.0:
                vc = vc / 255.0
            if np.isfinite(vc).all():
                return np.clip(vc, 0.0, 1.0)
        if visual.kind == "face" and visual.face_colors is not None and len(visual.face_colors) == len(mesh.faces):
            fc = np.asarray(visual.face_colors, dtype=np.float32)[:, :3]
            if fc.max() > 1.0:
                fc = fc / 255.0
            if np.isfinite(fc).all() and len(mesh.faces) > 0:
                acc = np.zeros((n_verts, 3), dtype=np.float32)
                cnt = np.zeros((n_verts, 1), dtype=np.float32)
                for col in range(3):
                    np.add.at(acc, mesh.faces[:, col], fc)
                    np.add.at(cnt[:, 0], mesh.faces[:, col], 1.0)
                mask = cnt[:, 0] > 0
                out = default.copy()
                out[mask] = np.clip(acc[mask] / cnt[mask], 0.0, 1.0)
                return out
    except Exception:
        pass
    return default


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
        if isinstance(geom.visual, TextureVisuals) and geom.visual.uv is not None:
            raw_uv = np.asarray(geom.visual.uv, dtype=np.float32)
            if raw_uv.ndim == 2 and raw_uv.shape[1] >= 2 and len(raw_uv) == len(geom.vertices):
                uv = np.nan_to_num(raw_uv[keep_idx, :2], nan=0.5).astype(np.float32)
                mat = geom.visual.material
                if mat is not None:
                    mat_img = getattr(mat, "image", None)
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
        else:
            uv = None
            image = None
            vc_full = _extract_vertex_colors(geom, fallback)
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
) -> dict:
    """Import one or more clinical 3D mesh files into a unified Reface Studio output folder."""
    if not input_paths:
        raise ValueError("Không có tệp nào để nhập.")
    if unit not in ("auto", "mm", "cm", "m"):
        raise ValueError(f"Đơn vị không hợp lệ: {unit}")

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
            raise ValueError("Không tìm thấy tệp lưới 3D chính (.stl, .ply hoặc .obj).")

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

        if unit == "m":
            scale = 1000.0
        elif unit == "cm":
            scale = 10.0
        elif unit == "mm":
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
            )
            for l in layers
        ]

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
            "color_mode": color_mode,
            "unit_requested": unit,
            "scale_applied": float(scale),
            "dimensions_mm": [round(float(x), 2) for x in final_size],
            "has_texture": tex_filename is not None,
        }
