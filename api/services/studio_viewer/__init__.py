"""The original Streamlit "Three.js Photorealistic Studio" served as one HTML page.

``studio.html`` is the 61edf04 ``render_studio_viewer`` page (see
``build_template.py``). Rendering inlines the vendored libraries, so the page
needs no CDN, and embeds the job's OBJ/MTL/texture exactly as the original did.
Saving ("💾 Save Project") posts the project to the parent page, which sends it
to the API; :func:`prepare_project_outputs` validates it into job output files.
Reopening the saved project replays its marks and view settings
(:func:`studio_state`).
"""
from __future__ import annotations

import base64
import binascii
import hashlib
import json
import math
import re
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

from .build_template import FONT_LINKS

HERE = Path(__file__).resolve().parent
VENDOR_DIR = HERE / "vendor"
TEMPLATE_PATH = HERE / "studio.html"

DEFAULT_HEIGHT = 780  # the original app rendered the Studio at height=780
ORIGINAL_OBJ = "face_model_calibrated.obj"
ORIGINAL_MTL = "face_model_calibrated.mtl"
STUDIO_OBJ = "face_model_studio.obj"
STUDIO_MTL = "face_model_studio.mtl"
STUDIO_TEXTURE = "face_model_studio_texture.jpg"
STUDIO_PROJECT = "studio_project.json"

_WEB_SAFE_B64_LIMIT = 2 * 1024 * 1024
_WEB_SAFE_MAX_DIM = 2048
_MAX_TEXTURE_SIDE = 8192
_TEXTURE_MAP_KEYWORDS = {"bump", "disp", "decal", "refl", "norm"}
_NUMBER = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?")
_FACE_REF = re.compile(r"(-?\d+)(?:/(-?\d*)(?:/(-?\d+))?)?")
_DATA_URL = re.compile(r"data:image/(jpeg|jpg|png);base64,", re.IGNORECASE)
_SAVED_AT = re.compile(r"^# saved_at: (\S+)$", re.MULTILINE)
_MAX_MARKS = 2000
_MAX_MARK_POINTS = 20000
_MAX_NOTE_CHARS = 2000
_MAX_COORD = 1e6
_MEASURE_POINTS = {"distance": 2, "direct-distance": 2, "angle": 3}
_LIGHT_PRESETS = {"daylight", "warm", "cool", "surgical"}
_RENDER_MODES = {
    "texture", "vertexColor", "skin", "clay", "wireframe",
    "boneIvory", "boneCortical", "boneRadiology", "boneSurgical",
    "toothInvisalign", "toothItero", "toothA2", "toothA1", "toothStone", "toothIvoryMatte",
    "organHeart", "organLung", "organKidney", "organAtlas",
}
ALLOWED_MODEL_TYPES = ("auto", "facial", "cbct", "ios", "organ")
_IOS_TYPE_RE = re.compile(
    r"(?<![a-z0-9])(ios|itero|invisalign|clincheck|intraoral|trios|3shape|medit|exocad|aligner|dental|tooth|teeth|gingiva|occlus|bite|arch|upper|lower|rang|răng|nuou|nướu|cung)(?![a-z0-9])|"
    r"(ham[_\s-]*tren|ham[_\s-]*duoi|hàm\s*trên|hàm\s*dưới|trong\s*miệng|trong[_\s-]*mieng)",
    re.IGNORECASE,
)
_ORGAN_TYPE_RE = re.compile(
    r"(?<![a-z0-9])(heart|cardiac|coronary|ventric\w*|atrium|myocard\w*|pericard\w*|aorta|"
    r"lung\w*|pulmon\w*|bronch\w*|trachea\w*|pleura\w*|alveol\w*|thorax|"
    r"kidney\w*|renal|nephr\w*|ureter\w*|liver|hepat\w*|spleen|pancrea\w*|"
    r"stomach|colon|viscer\w*|organ\w*|nih3d|tim|phoi|phổi|than|thận|gan)(?![a-z0-9])|"
    r"(nội\s*tạng|noi[_\s-]*tang|tim[_\s-]*phoi|heart[_\s-]*kidney|lungs?[_\s-]*heart)",
    re.IGNORECASE,
)
_LUNG_SUB_RE = re.compile(r"(lung\w*|pulmon\w*|bronch\w*|trachea\w*|pleura\w*|phoi|phổi)", re.IGNORECASE)
_HEART_SUB_RE = re.compile(r"(heart|cardiac|coronary|ventric\w*|atrium|myocard\w*|pericard\w*|aorta|\btim\b)", re.IGNORECASE)
_KIDNEY_LIVER_SUB_RE = re.compile(r"(kidney\w*|renal|nephr\w*|ureter\w*|liver|hepat\w*|spleen|pancrea\w*|than|thận|\bgan\b)", re.IGNORECASE)
_CBCT_TYPE_RE = re.compile(
    r"(?<![a-z0-9])(cbct|ct|dicom|dcm|bone|skull|crani\w*|mandib\w*|maxill\w*|zygoma\w*|orbit\w*|sinus|mimics|vsp|slicer|nifti|osteo\w*|lefort|xuong|xương|sọ)(?![a-z0-9])|"
    r"(x[_\s-]*ray|hàm\s*mặt|ham[_\s-]*mat|ham[_\s-]*duoi[_\s-]*ct|xuong[_\s-]*ham|xương\s*hàm)",
    re.IGNORECASE,
)
_FACIAL_TYPE_RE = re.compile(
    r"(?<![a-z0-9])(face|facial|skin|portrait|aruco|bellus|scaniverse|metashape|meshroom|polycam|da[_\s-]*mat|khuon[_\s-]*mat|khuôn\s*mặt)(?![a-z0-9])",
    re.IGNORECASE,
)


def detect_organ_render_mode(
    names: list[str] | tuple[str, ...] = (),
    *,
    project_name: str = "",
    has_texture: bool = False,
    has_varied_colors: bool = False,
) -> str:
    """Choose the default Studio anatomical shader for an organ model."""
    if has_texture:
        return "texture"
    if has_varied_colors:
        return "organAtlas"
    text = " ".join(part for part in (project_name, *names) if part)
    lung_m = _LUNG_SUB_RE.search(text)
    heart_m = _HEART_SUB_RE.search(text)
    if lung_m and (not heart_m or lung_m.start() < heart_m.start()):
        return "organLung"
    if heart_m:
        return "organHeart"
    if _KIDNEY_LIVER_SUB_RE.search(text):
        return "organKidney"
    return "organHeart"


def detect_model_type(
    names: list[str] | tuple[str, ...] = (),
    *,
    has_texture: bool = False,
    has_vertex_colors: bool = False,
    project_name: str = "",
    source: str = "",
) -> str:
    """Classify a clinical 3D job as 'facial', 'cbct', 'ios', or 'organ' for default shading."""
    if source and source != "mesh_import":
        return "facial"
    text = " ".join(part for part in (project_name, *names) if part)
    if text:
        if _ORGAN_TYPE_RE.search(text):
            return "organ"
        if _IOS_TYPE_RE.search(text) and not re.search(r"(?<![a-z0-9])(cbct|dicom|dcm|mimics)(?![a-z0-9])", text, re.IGNORECASE):
            return "ios"
        if _CBCT_TYPE_RE.search(text):
            return "cbct"
        if _FACIAL_TYPE_RE.search(text):
            return "facial"
    if any(str(n).lower().endswith((".glb", ".gltf")) for n in names if n):
        return "organ"
    if has_texture or has_vertex_colors:
        return "facial"
    return "cbct"


def default_render_mode_for_type(
    model_type: str,
    *,
    has_texture: bool = False,
    has_vertex_colors: bool = False,
    has_varied_colors: bool = False,
    names: list[str] | tuple[str, ...] = (),
    project_name: str = "",
) -> str:
    if model_type == "cbct":
        return "boneIvory"
    if model_type == "ios":
        return "toothInvisalign"
    if model_type == "organ":
        return detect_organ_render_mode(
            names,
            project_name=project_name,
            has_texture=has_texture,
            has_varied_colors=has_varied_colors,
        )
    if has_texture:
        return "texture"
    if has_vertex_colors:
        return "vertexColor"
    return "texture"


def resolve_job_model_type(
    job_data: dict | None,
    *,
    has_texture: bool = False,
    has_vertex_colors: bool = False,
) -> str:
    """Resolve explicit or auto-detected 3D modality ('facial' | 'cbct' | 'ios' | 'organ')."""
    if not isinstance(job_data, dict):
        return "facial"
    summary = job_data.get("summary") if isinstance(job_data.get("summary"), dict) else {}
    explicit = summary.get("model_type")
    if explicit in ("facial", "cbct", "ios", "organ"):
        return explicit
    source = str(summary.get("source") or "")
    names: list[str] = []
    if isinstance(job_data.get("input_filename"), str):
        names.append(job_data["input_filename"])
    if isinstance(job_data.get("filename"), str):
        names.append(job_data["filename"])
    for key in ("imported_files", "layer_names"):
        raw_list = summary.get(key)
        if isinstance(raw_list, list):
            names.extend(str(item) for item in raw_list if item)
    job_has_tex = bool(has_texture or summary.get("has_texture"))
    job_has_vcol = bool(has_vertex_colors or summary.get("color_mode") == "vertex_colors")
    return detect_model_type(
        names,
        has_texture=job_has_tex,
        has_vertex_colors=job_has_vcol,
        project_name=str(job_data.get("project_name") or ""),
        source=source,
    )


def default_lighting_for_job(
    job_data: dict | None,
    *,
    has_texture: bool = False,
    has_vertex_colors: bool = False,
) -> dict:
    """Return default Studio lighting/renderMode for a job when no saved Studio preset overrides it."""
    if not isinstance(job_data, dict):
        return {}
    summary = job_data.get("summary") if isinstance(job_data.get("summary"), dict) else {}
    names: list[str] = []
    if isinstance(job_data.get("input_filename"), str):
        names.append(job_data["input_filename"])
    for key in ("imported_files", "layer_names"):
        raw_list = summary.get(key)
        if isinstance(raw_list, list):
            names.extend(str(item) for item in raw_list if item)
    project_name = str(job_data.get("project_name") or "")
    model_type = resolve_job_model_type(
        job_data, has_texture=has_texture, has_vertex_colors=has_vertex_colors,
    )
    if summary.get("source") == "dicom_import" and summary.get("has_varied_colors"):
        return {"renderMode": "vertexColor", "brightness": 0.65, "contrast": 0.85}
    render_mode = default_render_mode_for_type(
        model_type,
        has_texture=has_texture or bool(summary.get("has_texture")),
        has_vertex_colors=has_vertex_colors,
        has_varied_colors=bool(summary.get("has_varied_colors")),
        names=names,
        project_name=project_name,
    )
    if render_mode == "texture" and model_type == "facial":
        return {}
    result: dict = {"renderMode": render_mode}
    if model_type == "cbct":
        result["brightness"] = 0.25
        result["contrast"] = 1.50
    elif model_type == "ios":
        result["brightness"] = 0.75
        result["contrast"] = 0.30
        result["iosArch"] = 0
        result["iosGumLevel"] = 0.48
    elif model_type == "organ" and render_mode.startswith("organ"):
        result["brightness"] = 0.88
        result["contrast"] = 0.85
    return result
_VIEWER_DECIMATE_BYTES = 8_000_000
_VIEWER_TARGET_FACES = 65_000
_ICON_CSS = (
    "@font-face{font-family:'Material Icons';font-style:normal;font-weight:400;"
    "src:url(data:font/woff2;base64,%s) format('woff2');}"
    ".material-icons{font-family:'Material Icons';font-weight:normal;font-style:normal;font-size:24px;"
    "line-height:1;letter-spacing:normal;text-transform:none;display:inline-block;white-space:nowrap;"
    "word-wrap:normal;direction:ltr;-webkit-font-feature-settings:'liga';font-feature-settings:'liga';"
    "-webkit-font-smoothing:antialiased;}"
)


class StudioProjectError(ValueError):
    """A saved project that cannot become job output files."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


def _vendor_block(name: str) -> str:
    if name == "material-icons.css":
        font = base64.b64encode((VENDOR_DIR / "material-icons.woff2").read_bytes()).decode("ascii")
        return "<style>" + _ICON_CSS % font + "</style>"
    code = (VENDOR_DIR / name).read_text(encoding="utf-8")
    if "</script" in code.lower():
        raise RuntimeError(f"{name} cannot be inlined: contains a closing script tag")
    return "<script>\n" + code + "\n</script>"


GUEST_CSP = "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data: blob:; font-src data:"
GUEST_STATIC_CSS = (
    "<style id=\"aruco-guest-static\">"
    "body[data-guest-view] :is(.tool-btn:not(#t-view):not(#t-lighting):not(#t-fullscreen), "
    ".heal-panel, .refine-panel, .crop-panel, .export-panel, #t-fullscreen, .divider, .model-align-btn) "
    "{ display:none !important; }"
    "@media (min-width: 1025px) and (min-height: 501px) {"
    "body[data-guest-view] .toolbar { top: 68px; max-height: calc(100vh - 156px); }"
    "body[data-guest-view] .nav-panel { top: 68px; }"
    "body[data-guest-view] .info-hud { bottom: 76px; }"
    "}"
    "@media (min-width: 561px) and (max-width: 1024px) and (min-height: 501px) {"
    "body[data-guest-view] .toolbar { top: calc(64px + env(safe-area-inset-top, 0px)); left: calc(12px + env(safe-area-inset-left, 0px)); max-height: calc(100vh - 160px); }"
    "body[data-guest-view] .nav-panel { top: calc(64px + env(safe-area-inset-top, 0px)); right: calc(12px + env(safe-area-inset-right, 0px)); }"
    "body[data-guest-view] .lighting-panel { top: calc(64px + env(safe-area-inset-top, 0px)); left: calc(82px + env(safe-area-inset-left, 0px)); right: auto; bottom: auto; width: min(300px, calc(100vw - 104px)); max-height: calc(100vh - 164px); overflow-y: auto; }"
    "body[data-guest-view] .info-hud { bottom: calc(78px + env(safe-area-inset-bottom, 0px)); }"
    "}"
    "@media (max-width: 560px), (max-height: 500px) {"
    "body[data-guest-view] .toolbar { top: auto; bottom: calc(76px + env(safe-area-inset-bottom, 0px)); left: calc(10px + env(safe-area-inset-left, 0px)); right: auto; width: auto; max-height: none; flex-direction: row; gap: 2px; }"
    "body[data-guest-view] .toolbar .tool-btn { flex: 0 0 auto; min-width: 58px; max-width: 74px; height: 52px; }"
    "body[data-guest-view] .nav-panel { top: calc(74px + env(safe-area-inset-top, 0px)); right: calc(10px + env(safe-area-inset-right, 0px)); }"
    "body[data-guest-view] .info-hud, body[data-guest-view] :is(.lighting-panel, .settings-panel) { bottom: calc(142px + env(safe-area-inset-bottom, 0px)); max-height: 48vh; overflow-y: auto; }"
    "}"
    "@media (max-height: 500px) and (min-width: 561px) {"
    "body[data-guest-view] .toolbar { top: calc(60px + env(safe-area-inset-top, 0px)); bottom: calc(74px + env(safe-area-inset-bottom, 0px)); left: calc(8px + env(safe-area-inset-left, 0px)); width: 52px; flex-direction: column; }"
    "body[data-guest-view] .toolbar .tool-btn { min-width: 0; max-width: none; height: 42px; }"
    "body[data-guest-view] .nav-panel { top: calc(60px + env(safe-area-inset-top, 0px)); right: calc(8px + env(safe-area-inset-right, 0px)); }"
    "body[data-guest-view] :is(.lighting-panel, .settings-panel) { top: calc(60px + env(safe-area-inset-top, 0px)); bottom: calc(74px + env(safe-area-inset-bottom, 0px)); left: auto; right: calc(8px + env(safe-area-inset-right, 0px)); width: min(300px, calc(100vw - 84px)); max-height: none; overflow-y: auto; }"
    "body[data-guest-view] .info-hud { top: 64px; bottom: auto; }"
    "}"
    "@media (pointer: coarse), (max-width: 1024px) {"
    "body[data-guest-view] :is(.mat-mode-btn, .light-preset-btn) { min-height: 36px; }"
    "}"
    "</style>"
)


def _viewer_cache_dir() -> Path:
    d = Path(tempfile.gettempdir()) / "reface_studio_viewer_cache"
    d.mkdir(parents=True, exist_ok=True)
    return d


def optimize_obj_for_viewer(obj_text: str, *, max_bytes: int = _VIEWER_DECIMATE_BYTES,
                            target_faces: int = _VIEWER_TARGET_FACES) -> str:
    """Keep oversized legacy untextured meshes (~50MB / 600k+ faces) smooth in Firefox/Safari.

    Embedded inline Base64 >10MB stalls or OOMs sandboxed srcdoc iframes. For dense
    untextured CBCT/IOS meshes, QEM-decimate once via Open3D and cache by SHA-256
    without modifying the original stored file.
    """
    raw = obj_text.encode("utf-8")
    if len(raw) <= max_bytes:
        return obj_text
    digest = hashlib.sha256(raw).hexdigest()[:24]
    cache_path = _viewer_cache_dir() / f"{digest}_{target_faces}.obj"
    if cache_path.is_file() and cache_path.stat().st_size > 100:
        return cache_path.read_text(encoding="utf-8", errors="ignore")
    try:
        import open3d as o3d

        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "in.obj"
            dst = Path(tmp) / "out.obj"
            src.write_bytes(raw)
            mesh = o3d.io.read_triangle_mesh(str(src))
            if len(mesh.triangles) <= target_faces or mesh.has_triangle_uvs():
                return obj_text
            simp = mesh.simplify_quadric_decimation(target_number_of_triangles=int(target_faces))
            if len(simp.triangles) < 100:
                return obj_text
            simp.compute_vertex_normals()
            o3d.io.write_triangle_mesh(
                str(dst), simp,
                write_vertex_normals=True,
                write_vertex_colors=mesh.has_vertex_colors(),
            )
            optimized = dst.read_text(encoding="utf-8", errors="ignore")
            if len(optimized) < len(obj_text):
                tmp_cache = cache_path.with_suffix(".tmp")
                tmp_cache.write_text(optimized, encoding="utf-8")
                tmp_cache.replace(cache_path)
                return optimized
    except Exception:
        return obj_text
    return obj_text


@lru_cache(maxsize=2)
def page_template(guest: bool = False) -> str:
    """Studio HTML with vendored libraries inlined; data placeholders remain."""
    template = TEMPLATE_PATH.read_text(encoding="utf-8")
    if guest:
        template = template.replace(FONT_LINKS, "").replace("</head>", f"{GUEST_STATIC_CSS}</head>", 1).replace(
            "<body>", "<body data-guest-view>", 1,
        ).replace(
            "<head>", f'<head><meta http-equiv="Content-Security-Policy" content="{GUEST_CSP}">', 1,
        )
    return re.sub(r"<!--aruco-vendor:([A-Za-z0-9_.-]+)-->", lambda m: _vendor_block(m.group(1)), template)


def web_safe_texture_b64(data: bytes) -> str:
    """Port of 61edf04 ``make_web_safe_b64``: shrink >2 MB textures to 2048 px JPEG q95."""
    b64 = base64.b64encode(data).decode("ascii")
    if len(b64) < 100 or len(b64) <= _WEB_SAFE_B64_LIMIT:
        return b64
    try:
        import cv2
        import numpy as np

        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
        if image is None:
            return b64
        height, width = image.shape[:2]
        if max(height, width) > _WEB_SAFE_MAX_DIM:
            scale = _WEB_SAFE_MAX_DIM / float(max(height, width))
            image = cv2.resize(image, (int(width * scale), int(height * scale)), interpolation=cv2.INTER_AREA)
        _, buffer = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 95])
        return base64.b64encode(buffer.tobytes()).decode("ascii")
    except Exception:
        return b64


def _is_texture_map(line: str) -> bool:
    tokens = line.split()
    keyword = tokens[0].lower() if tokens else ""
    return keyword.startswith("map_") or keyword in _TEXTURE_MAP_KEYWORDS


def texture_name_from_mtl(mtl_text: str) -> str | None:
    """File name of the diffuse map (``map_Kd``), never a path."""
    for line in mtl_text.splitlines():
        tokens = line.split()
        if len(tokens) >= 2 and tokens[0] == "map_Kd":
            return Path(tokens[-1].replace("\\", "/")).name or None
    return None


def strip_texture_maps(mtl_text: str) -> str:
    """The texture is embedded separately; MTL file references would only 404."""
    return "\n".join(line for line in mtl_text.splitlines() if not _is_texture_map(line))


def render_studio_html(obj_text: str, mtl_text: str = "", texture: bytes | None = None, *,
                       height: int = DEFAULT_HEIGHT, scale_factor: float = 1.0,
                       state: dict | None = None, guest: bool = False) -> str:
    """The Studio page for one mesh; ``state`` (from :func:`studio_state`) is replayed on load."""
    viewer_obj = optimize_obj_for_viewer(obj_text)
    state_json = json.dumps(state, ensure_ascii=True, separators=(",", ":")) if state else ""
    values = {
        "__ARUCO_STATE_B64__": base64.b64encode(state_json.encode("ascii")).decode("ascii"),
        "__ARUCO_SCALE_FACTOR_4F__": f"{scale_factor:.4f}",
        "__ARUCO_SCALE_FACTOR__": f"{scale_factor}",
        "__ARUCO_HEIGHT__": str(int(height)),
        "__ARUCO_TEXTURE_B64__": web_safe_texture_b64(texture) if texture else "",
        "__ARUCO_MTL_B64__": base64.b64encode(strip_texture_maps(mtl_text).encode("utf-8")).decode("ascii"),
        "__ARUCO_OBJ_B64__": base64.b64encode(viewer_obj.encode("utf-8")).decode("ascii"),
    }
    pattern = re.compile("|".join(re.escape(key) for key in sorted(values, key=len, reverse=True)))
    # One pass: inserted base64 is never rescanned for placeholders.
    return pattern.sub(lambda match: values[match.group(0)], page_template(guest))


def saved_at(obj_text: str) -> str | None:
    match = _SAVED_AT.search(obj_text[:512])
    return match.group(1) if match else None


# ---- saving --------------------------------------------------------------------
@dataclass(frozen=True)
class ProjectOutputs:
    files: dict[str, bytes]
    saved_at: str
    vertices: int
    faces: int
    has_texture: bool


def _numbers(tokens: list[str], minimum: int, maximum: int, line_no: int) -> None:
    if not minimum <= len(tokens) <= maximum or not all(_NUMBER.fullmatch(t) for t in tokens):
        raise StudioProjectError("invalid_mesh", f"Dòng OBJ {line_no} không hợp lệ.")


def sanitize_obj(text: str, stamp: str) -> tuple[str, int, int]:
    """Keep only validated v/vt/vn/f records; rewrite the material binding."""
    out = ["# ArUco Face 3D Studio - saved project mesh", f"# saved_at: {stamp}",
           f"mtllib {STUDIO_MTL}", "usemtl default"]
    counts = {"v": 0, "vt": 0, "vn": 0}
    faces = 0
    for line_no, raw in enumerate(text.splitlines(), 1):
        tokens = raw.split()
        if not tokens or tokens[0].startswith("#"):
            continue
        keyword, args = tokens[0], tokens[1:]
        if keyword == "v":
            _numbers(args, 3, 6, line_no)
        elif keyword == "vt":
            _numbers(args, 2, 3, line_no)
        elif keyword == "vn":
            _numbers(args, 3, 3, line_no)
        elif keyword == "f":
            if len(args) < 3:
                raise StudioProjectError("invalid_mesh", f"Mặt OBJ dòng {line_no} không đủ đỉnh.")
            for ref in args:
                match = _FACE_REF.fullmatch(ref)
                if match is None:
                    raise StudioProjectError("invalid_mesh", f"Mặt OBJ dòng {line_no} không hợp lệ.")
                for value, kind in zip(match.groups(), ("v", "vt", "vn")):
                    if value and not 1 <= int(value) <= counts[kind]:
                        raise StudioProjectError("invalid_mesh", f"Chỉ số đỉnh dòng {line_no} vượt phạm vi.")
            faces += 1
        elif keyword in {"mtllib", "usemtl", "o", "g", "s"}:
            continue
        else:
            raise StudioProjectError("invalid_mesh", f"Bản ghi OBJ '{keyword[:20]}' không được hỗ trợ.")
        if keyword in counts:
            counts[keyword] += 1
        out.append(" ".join(tokens))
    if counts["v"] < 3 or faces < 1:
        raise StudioProjectError("invalid_mesh", "Project không có lưới 3D hợp lệ.")
    return "\n".join(out) + "\n", counts["v"], faces


def decode_texture(data_url: str) -> bytes:
    """Validated JPEG bytes from the Studio's ``healCanvas.toDataURL``."""
    match = _DATA_URL.match(data_url)
    if match is None:
        raise StudioProjectError("invalid_texture", "Texture phải là ảnh JPEG/PNG dạng data URL.")
    try:
        raw = base64.b64decode(data_url[match.end():], validate=True)
    except (binascii.Error, ValueError):
        raise StudioProjectError("invalid_texture", "Texture base64 không hợp lệ.") from None
    import cv2
    import numpy as np

    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise StudioProjectError("invalid_texture", "Không đọc được ảnh texture.")
    height, width = image.shape[:2]
    if not (16 <= width <= _MAX_TEXTURE_SIDE and 16 <= height <= _MAX_TEXTURE_SIDE):
        raise StudioProjectError("invalid_texture", "Kích thước texture không hợp lệ.")
    if raw[:3] == b"\xff\xd8\xff":
        return raw
    ok, buffer = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not ok:
        raise StudioProjectError("invalid_texture", "Không mã hóa được texture.")
    return buffer.tobytes()


def studio_mtl(has_texture: bool) -> str:
    lines = ["# ArUco Face 3D Studio - saved project material", "newmtl default",
             "Ka 1.000000 1.000000 1.000000", "Kd 1.000000 1.000000 1.000000",
             "Ks 0.000000 0.000000 0.000000", "d 1.0", "illum 1"]
    if has_texture:
        lines.append(f"map_Kd {STUDIO_TEXTURE}")
    return "\n".join(lines) + "\n"


def prepare_project_outputs(raw: bytes, marks_override: dict | None = None, *, include_lighting: bool = True) -> ProjectOutputs:
    """Turn a Studio ``projectData`` JSON body into the files a job keeps."""
    try:
        project = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise StudioProjectError("invalid_project", "Project không phải JSON hợp lệ.") from None
    if not isinstance(project, dict) or not isinstance(project.get("version"), str):
        raise StudioProjectError("invalid_project", "Project Studio không hợp lệ.")
    if marks_override is not None:
        project["marks"] = marks_override
    if not include_lighting:
        project.pop("lightingSettings", None)
    if marks_override is not None or not include_lighting:
        raw = json.dumps(project, ensure_ascii=False).encode("utf-8")
    mesh = project.get("meshData")
    obj_text = mesh.get("objText") if isinstance(mesh, dict) else None
    if not isinstance(obj_text, str) or not obj_text.strip():
        raise StudioProjectError("invalid_mesh", "Project không có lưới 3D.")
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    obj, vertices, faces = sanitize_obj(obj_text, stamp)
    texture_url = project.get("textureBase64")
    if texture_url is not None and not isinstance(texture_url, str):
        raise StudioProjectError("invalid_texture", "Texture không hợp lệ.")
    texture = decode_texture(texture_url) if texture_url else None
    files = {STUDIO_OBJ: obj.encode("utf-8"), STUDIO_MTL: studio_mtl(texture is not None).encode("utf-8"),
             STUDIO_PROJECT: raw}
    if texture is not None:
        files[STUDIO_TEXTURE] = texture
    return ProjectOutputs(files=files, saved_at=stamp, vertices=vertices, faces=faces,
                          has_texture=texture is not None)


# ---- reopening a saved project ---------------------------------------------------
class _Invalid(Exception):
    """One mark that cannot be replayed; it is skipped, the others still are."""


def _num(value: object, low: float, high: float) -> float:
    if (isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
            or not low <= value <= high):
        raise _Invalid
    return float(value)


def _point(value: object) -> list[float]:
    if not isinstance(value, list) or len(value) != 3:
        raise _Invalid
    return [_num(v, -_MAX_COORD, _MAX_COORD) for v in value]


def _points(value: object, least: int, most: int) -> list[list[float]]:
    if not isinstance(value, list) or not least <= len(value) <= most:
        raise _Invalid
    return [_point(p) for p in value]


def _colour(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 0xFFFFFF:
        raise _Invalid
    return value


def _offset(value: object) -> list[float]:
    if not isinstance(value, list) or len(value) != 2:
        raise _Invalid
    return [_num(v, -1e5, 1e5) for v in value]


def _style(value: object) -> dict:
    if not isinstance(value, dict):
        raise _Invalid
    return {"color": _colour(value.get("color")), "opacity": _num(value.get("opacity"), 0, 1),
            "lineWidth": _num(value.get("lineWidth"), 0, 1), "zoom": _num(value.get("zoom"), 1e-6, 1e7)}


def _stroke(item: dict) -> dict:
    return {"points": _points(item.get("points"), 2, _MAX_MARK_POINTS), "style": _style(item.get("style"))}


def _measurement(item: dict) -> dict:
    kind = item.get("type")
    if kind == "area":
        points = _points(item.get("points"), 3, _MAX_MARK_POINTS)
    elif kind in _MEASURE_POINTS:
        points = _points(item.get("points"), _MEASURE_POINTS[kind], _MEASURE_POINTS[kind])
    else:
        raise _Invalid
    return {"type": kind, "points": points, "style": _style(item.get("style")), "offset": _offset(item.get("offset"))}


def _annotation(item: dict) -> dict:
    ident, text = item.get("id"), item.get("text")
    if isinstance(ident, bool) or not isinstance(ident, int) or not 1 <= ident <= 100_000 or not isinstance(text, str):
        raise _Invalid
    return {"id": ident, "point": _point(item.get("point")), "offset": _offset(item.get("offset")),
            "text": text[:_MAX_NOTE_CHARS], "color": _colour(item.get("color"))}


def _lighting(value: object) -> dict:
    if not isinstance(value, dict):
        return {}
    lighting: dict = {}
    for key in ("brightness", "contrast", "shininess"):
        try:
            lighting[key] = _num(value.get(key), 0, 100)
        except _Invalid:
            pass
    if isinstance(value.get("smoothShading"), bool):
        lighting["smoothShading"] = value["smoothShading"]
    if value.get("lightPreset") in _LIGHT_PRESETS:
        lighting["lightPreset"] = value["lightPreset"]
    if value.get("renderMode") in _RENDER_MODES:
        lighting["renderMode"] = value["renderMode"]
    if isinstance(value.get("iosArch"), int) and not isinstance(value.get("iosArch"), bool) and value["iosArch"] in (0, 1, 2):
        lighting["iosArch"] = value["iosArch"]
    try:
        lighting["iosGumLevel"] = _num(value.get("iosGumLevel"), 0.15, 0.85)
    except _Invalid:
        pass
    try:
        lighting["iosColorThresh"] = _num(value.get("iosColorThresh"), 0.0, 0.32)
    except _Invalid:
        pass
    return lighting


def _valid(items: object, clean) -> list[dict]:
    if not isinstance(items, list):
        return []
    kept = []
    for item in items[:_MAX_MARKS]:
        if isinstance(item, dict):
            try:
                kept.append(clean(item))
            except _Invalid:
                continue
    return kept


def studio_state(raw: bytes, marks: list[dict] | None = None,
                 default_lighting: dict | None = None) -> dict | None:
    """Marks and view settings of a saved ``studio_project.json`` for the page to replay.

    Every value is re-validated into a fixed shape (numbers, colours, bounded
    text): the page runs same-origin with the app, so nothing from the file is
    embedded as-is. Marks are in the face mesh's own frame (``projectData.marks``
    from the Studio). Projects saved before marks were recorded restore their
    view settings only.
    """
    try:
        project = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError):
        project = {}
    if not isinstance(project, dict):
        project = {}
    lighting = _lighting(project.get("lightingSettings"))
    if default_lighting and "renderMode" not in lighting:
        merged = dict(_lighting(default_lighting))
        merged.update(lighting)
        lighting = merged
    elif default_lighting and lighting.get("renderMode") == default_lighting.get("renderMode"):
        for k in ("brightness", "contrast"):
            if k not in lighting and k in default_lighting:
                lighting[k] = default_lighting[k]
    if marks is not None:
        live = []
        for mark in marks:
            try:
                live.append({"id": mark["id"], "kind": mark["kind"], "data": mark_data(mark["kind"], mark["data"])})
            except (KeyError, StudioProjectError):
                continue
        return {"lighting": lighting, "marks": live}
    raw_marks = project.get("marks") if isinstance(project.get("marks"), dict) else {}
    state = {
        "lighting": lighting,
        "strokes": _valid(raw_marks.get("strokes"), _stroke),
        "measurements": _valid(raw_marks.get("measurements"), _measurement),
        "annotations": _valid(raw_marks.get("annotations"), _annotation),
    }
    return state if any(state.values()) else None


def canvas_file_names(original_mtl: str | None) -> frozenset[str]:
    names = {ORIGINAL_OBJ, ORIGINAL_MTL, STUDIO_OBJ, STUDIO_MTL, STUDIO_TEXTURE,
             STUDIO_PROJECT, "preview_frontal.png"}
    texture = texture_name_from_mtl(original_mtl or "")
    if texture:
        names.add(texture)
    return frozenset(names)


def mark_data(kind: str, data: object) -> dict:
    """Validate a live mark with the same bounds as saved Studio marks."""
    try:
        if not isinstance(data, dict):
            raise _Invalid
        if kind == "stroke":
            return _stroke(data)
        if kind == "measurement":
            return _measurement(data)
        if kind == "annotation":
            note = _annotation({**data, "id": data.get("number")})
            return {"number": note.pop("id"), **note}
        raise _Invalid
    except (_Invalid, TypeError):
        raise StudioProjectError("invalid_mark", "Dữ liệu đánh dấu không hợp lệ.") from None
