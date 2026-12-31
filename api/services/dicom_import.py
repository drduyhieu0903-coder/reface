"""Clinical CBCT / CT DICOM importer with 3D surface extraction and MPR volume export.

Accepts archives (.zip, .rar, .tar, .tgz, .gz, .7z) or single/multi-frame DICOM files
(.dcm, .dicom, .ima), selects the primary 3D axial stack, calibrates Hounsfield Units (HU),
aligns into RECO Studio canonical SO(3) millimeter coordinates (+X Left, +Y Superior, +Z Anterior),
exports one unified OBJ mesh (compatible with studio.html's measurement/sketch/crop tools),
and writes a compact PHI-free MPR volume pack (dicom_volume.i16.gz + dicom_meta.json).
"""
from __future__ import annotations

import gzip
import json
import os
import re
import shutil
import subprocess
import tarfile
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

import numpy as np
import pydicom
from scipy import ndimage
from skimage import measure
import trimesh

from .mesh_import import (
    _LayerMesh,
    _auto_decimate_layers,
    _compute_vertex_normals,
    _render_frontal_preview,
    _write_mtl,
    _write_unified_obj,
)

ALLOWED_DICOM_UPLOAD_EXTENSIONS = {
    ".dcm", ".dicom", ".ima", ".zip", ".rar", ".tar", ".gz", ".tgz", ".7z",
}
DicomPreset = Literal["bone", "bone_teeth", "teeth", "soft_bone", "airway", "custom"]
ALLOWED_DICOM_PRESETS: tuple[str, ...] = (
    "bone", "bone_teeth", "teeth", "soft_bone", "airway", "custom",
)

MAX_EXTRACTED_BYTES = 1600 * 1024 * 1024  # 1.6 GB
MAX_EXTRACTED_FILES = 4500
MIN_STACK_SLICES = 8
MPR_MAX_DIM = 256
DICOM_VOLUME_FILENAME = "dicom_volume.i16.gz"
DICOM_META_FILENAME = "dicom_meta.json"

_SKIP_FILENAMES = {
    "dicomdir", ".ds_store", "thumbs.db", "desktop.ini",
}
_SKIP_EXTENSIONS = {
    ".xml", ".html", ".htm", ".txt", ".json", ".csv", ".pdf",
    ".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp",
    ".exe", ".dll", ".bat", ".cmd", ".sh", ".ini", ".log",
}
_HEADER_TAGS = [
    "SOPClassUID", "Modality", "SeriesInstanceUID", "SeriesNumber", "SeriesDescription",
    "Rows", "Columns", "SamplesPerPixel", "NumberOfFrames",
    "ImageOrientationPatient", "ImagePositionPatient", "InstanceNumber",
    "PixelSpacing", "ImagerPixelSpacing", "SliceThickness", "SpacingBetweenSlices",
    "Manufacturer", "ManufacturerModelName",
]
_SAFE_DESC_RE = re.compile(r"[^A-Za-z0-9 _\-/.()+]")
_SAFE_MODALITY_RE = re.compile(r"[^A-Za-z0-9_\-]")


def _sanitize_text(raw: object, max_len: int, pattern: re.Pattern[str]) -> str:
    text = str(raw or "").strip()
    if not text:
        return ""
    cleaned = pattern.sub("", text).strip()
    return cleaned[:max_len]


def _check_safe_member_path(work_dir: Path, member_name: str) -> Path:
    norm = member_name.replace("\\", "/")
    if norm.startswith("/") or re.match(r"^[A-Za-z]:", norm):
        raise ValueError(f"Tệp nén chứa đường dẫn tuyệt đối không an toàn: {member_name}")
    parts = [p for p in norm.split("/") if p not in ("", ".")]
    if not parts or any(p == ".." for p in parts):
        raise ValueError(f"Tệp nén chứa đường dẫn không hợp lệ: {member_name}")
    target = (work_dir / Path(*parts)).resolve()
    root = work_dir.resolve()
    if target != root and root not in target.parents:
        raise ValueError(f"Tệp nén chứa đường dẫn vượt thư mục: {member_name}")
    return target


def _enforce_extracted_limits(work_dir: Path) -> None:
    total_bytes = 0
    file_count = 0
    for root, dirs, files in os.walk(work_dir):
        root_p = Path(root)
        # Strip any symlinks created by external archive tools.
        for d in list(dirs):
            dp = root_p / d
            if dp.is_symlink():
                dp.unlink(missing_ok=True)
                dirs.remove(d)
        for f in files:
            fp = root_p / f
            if fp.is_symlink():
                fp.unlink(missing_ok=True)
                continue
            file_count += 1
            if file_count > MAX_EXTRACTED_FILES:
                raise ValueError(f"Tệp nén chứa quá nhiều tệp (tối đa {MAX_EXTRACTED_FILES:,}).")
            try:
                total_bytes += fp.stat().st_size
            except OSError:
                continue
            if total_bytes > MAX_EXTRACTED_BYTES:
                raise ValueError(
                    f"Dung lượng giải nén vượt giới hạn {MAX_EXTRACTED_BYTES // (1024 * 1024)} MB."
                )


def _detect_archive_kind(src_path: Path, original_name: str) -> str:
    lower_name = (original_name or src_path.name).lower()
    if lower_name.endswith(".tar.gz") or lower_name.endswith(".tgz"):
        return "tar"
    ext = Path(lower_name).suffix.lower()
    if ext == ".zip":
        return "zip"
    if ext == ".tar":
        return "tar"
    if ext == ".rar":
        return "rar"
    if ext == ".7z":
        return "7z"
    if ext == ".gz":
        return "tar_or_dcm"
    # Magic-byte fallback
    try:
        head = src_path.read_bytes()[:8]
    except OSError:
        head = b""
    if head.startswith(b"PK\x03\x04") or head.startswith(b"PK\x05\x06"):
        return "zip"
    if head.startswith(b"Rar!"):
        return "rar"
    if head.startswith(b"7z\xbc\xaf\x27\x1c"):
        return "7z"
    if head.startswith(b"\x1f\x8b"):
        return "tar_or_dcm"
    return "dicom"


def _extract_with_external(src_path: Path, work_dir: Path, kind: str) -> None:
    tar_bin = shutil.which("tar.exe") or shutil.which("tar")
    if tar_bin:
        res = subprocess.run(
            [tar_bin, "-xf", str(src_path), "-C", str(work_dir)],
            capture_output=True,
            text=True,
            timeout=120,
        )
        if res.returncode == 0:
            _enforce_extracted_limits(work_dir)
            return

    if kind == "rar":
        for candidate in (
            shutil.which("unrar"),
            shutil.which("UnRAR.exe"),
            r"C:\Program Files\WinRAR\UnRAR.exe",
            r"C:\Program Files (x86)\WinRAR\UnRAR.exe",
        ):
            if candidate and Path(candidate).is_file():
                res = subprocess.run(
                    [candidate, "x", "-y", str(src_path), f"{work_dir}{os.sep}"],
                    capture_output=True,
                    text=True,
                    timeout=120,
                )
                if res.returncode == 0:
                    _enforce_extracted_limits(work_dir)
                    return

    raise ValueError(
        f"Không thể giải nén tệp .{kind}. Vui lòng nén lại dưới dạng .ZIP hoặc chọn trực tiếp thư mục DICOM."
    )


def _extract_input_to_dir(src_path: Path, original_name: str, work_dir: Path) -> None:
    work_dir.mkdir(parents=True, exist_ok=True)
    kind = _detect_archive_kind(src_path, original_name)

    if kind == "zip":
        total_bytes = 0
        file_count = 0
        try:
            with zipfile.ZipFile(src_path, "r") as zf:
                for info in zf.infolist():
                    if info.is_dir():
                        continue
                    # Reject Unix symlinks stored in ZIP external attributes.
                    if (info.external_attr >> 16) & 0o170000 == 0o120000:
                        continue
                    file_count += 1
                    if file_count > MAX_EXTRACTED_FILES:
                        raise ValueError(f"Tệp ZIP chứa quá nhiều tệp (tối đa {MAX_EXTRACTED_FILES:,}).")
                    total_bytes += info.file_size
                    if total_bytes > MAX_EXTRACTED_BYTES:
                        raise ValueError(
                            f"Dung lượng giải nén vượt giới hạn {MAX_EXTRACTED_BYTES // (1024 * 1024)} MB."
                        )
                    target = _check_safe_member_path(work_dir, info.filename)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with zf.open(info, "r") as src_f, target.open("wb") as dst_f:
                        shutil.copyfileobj(src_f, dst_f, length=1024 * 1024)
        except zipfile.BadZipFile as exc:
            raise ValueError(f"Tệp ZIP bị hỏng hoặc không hợp lệ: {exc}") from exc
        return

    if kind in ("tar", "tar_or_dcm"):
        try:
            with tarfile.open(src_path, "r:*") as tf:
                total_bytes = 0
                file_count = 0
                for member in tf.getmembers():
                    if not member.isfile():
                        continue
                    file_count += 1
                    if file_count > MAX_EXTRACTED_FILES:
                        raise ValueError(f"Tệp nén chứa quá nhiều tệp (tối đa {MAX_EXTRACTED_FILES:,}).")
                    total_bytes += member.size
                    if total_bytes > MAX_EXTRACTED_BYTES:
                        raise ValueError(
                            f"Dung lượng giải nén vượt giới hạn {MAX_EXTRACTED_BYTES // (1024 * 1024)} MB."
                        )
                    target = _check_safe_member_path(work_dir, member.name)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    extracted = tf.extractfile(member)
                    if extracted is None:
                        continue
                    with extracted, target.open("wb") as dst_f:
                        shutil.copyfileobj(extracted, dst_f, length=1024 * 1024)
            return
        except tarfile.TarError:
            if kind == "tar":
                raise ValueError("Tệp TAR bị hỏng hoặc không hợp lệ.") from None
            # Single gzipped DICOM
            dst = work_dir / "single.dcm"
            with gzip.open(src_path, "rb") as src_f, dst.open("wb") as dst_f:
                copied = 0
                while True:
                    chunk = src_f.read(1024 * 1024)
                    if not chunk:
                        break
                    copied += len(chunk)
                    if copied > MAX_EXTRACTED_BYTES:
                        raise ValueError("Tệp giải nén vượt quá giới hạn dung lượng.")
                    dst_f.write(chunk)
            return

    if kind in ("rar", "7z"):
        _extract_with_external(src_path, work_dir, kind)
        return

    # Single DICOM file (possibly multi-frame Enhanced CBCT)
    dst = work_dir / (Path(original_name or "single.dcm").name or "single.dcm")
    shutil.copy2(src_path, dst)


def _decode_pixel_array(ds: pydicom.Dataset) -> np.ndarray:
    try:
        return ds.pixel_array
    except NotImplementedError as exc:
        ts_name = str(getattr(getattr(ds, "file_meta", None), "TransferSyntaxUID", "compressed"))
        raise ValueError(
            f"Định dạng nén DICOM ({ts_name}) chưa có bộ giải mã trên máy chủ. "
            "Vui lòng xuất lại DICOM không nén (Uncompressed / Explicit VR Little Endian)."
        ) from exc


def _to_hounsfield(raw_stack: np.ndarray, ds0: pydicom.Dataset) -> tuple[np.ndarray, str]:
    raw_dtype = raw_stack.dtype
    hu = raw_stack.astype(np.float32, copy=True)

    pad_mask = np.zeros(hu.shape, dtype=bool)
    pad_val = getattr(ds0, "PixelPaddingValue", None)
    if pad_val is not None:
        try:
            p_lo = float(pad_val)
            p_hi_attr = getattr(ds0, "PixelPaddingRangeLimit", None)
            if p_hi_attr is not None:
                p_hi = float(p_hi_attr)
                lo, hi = (p_lo, p_hi) if p_lo <= p_hi else (p_hi, p_lo)
                pad_mask |= (hu >= lo) & (hu <= hi)
            else:
                pad_mask |= (hu == p_lo)
        except (TypeError, ValueError):
            pass

    if raw_dtype == np.uint16 and float(raw_stack.max()) >= 65000.0:
        pad_mask |= (raw_stack >= 65000)

    slope = float(getattr(ds0, "RescaleSlope", 1.0) or 1.0)
    intercept = float(getattr(ds0, "RescaleIntercept", 0.0) or 0.0)
    if not np.isfinite(slope) or abs(slope) < 1e-8:
        slope = 1.0
    if not np.isfinite(intercept):
        intercept = 0.0

    # Universal out-of-FOV cylinder sentinel cleanup (e.g. int16 32767 or -2048/-3024/-32768)
    if raw_stack.ndim == 3 and raw_stack.shape[1] >= 2 and raw_stack.shape[2] >= 2:
        corners = raw_stack[:, [0, -1], :][:, :, [0, -1]].ravel()
        if corners.size > 0:
            vals, cnts = np.unique(corners, return_counts=True)
            best_idx = int(np.argmax(cnts))
            c_val = vals[best_idx]
            c_frac = float(cnts[best_idx]) / float(corners.size)
            c_hu = float(c_val) * slope + intercept
            if c_frac >= 0.40 and (c_hu >= 1500.0 or c_hu <= -1500.0):
                pad_mask |= (raw_stack == c_val)

    hu = hu * slope + intercept
    if np.any(pad_mask):
        hu[pad_mask] = -1024.0

    hu_calibration = "standard_hu"
    valid_vals = hu[~pad_mask] if np.any(~pad_mask) else hu.ravel()
    if valid_vals.size > 0 and intercept >= -50.0 and float(np.percentile(valid_vals, 5)) >= -20.0:
        p_air = float(np.percentile(valid_vals, 8))
        p_bone = float(np.percentile(valid_vals, 99.2))
        if p_bone > p_air + 50.0:
            hu = -1000.0 + (hu - p_air) * (2350.0 / (p_bone - p_air))
            if np.any(pad_mask):
                hu[pad_mask] = -1024.0
            hu_calibration = "estimated_cbct"

    np.clip(hu, -1024.0, 3071.0, out=hu)
    return hu, hu_calibration


def _get_iop(ds: pydicom.Dataset) -> tuple[np.ndarray, np.ndarray]:
    raw = getattr(ds, "ImageOrientationPatient", None)
    if raw is not None and len(raw) == 6:
        arr = np.array([float(x) for x in raw], dtype=np.float64)
        row_cos = arr[:3]
        col_cos = arr[3:]
        rn = float(np.linalg.norm(row_cos))
        cn = float(np.linalg.norm(col_cos))
        if rn > 1e-6 and cn > 1e-6:
            row_cos /= rn
            col_cos /= cn
            return row_cos, col_cos
    return np.array([1.0, 0.0, 0.0], dtype=np.float64), np.array([0.0, 1.0, 0.0], dtype=np.float64)


def _get_pixel_spacing(ds: pydicom.Dataset) -> tuple[float, float]:
    for attr in ("PixelSpacing", "ImagerPixelSpacing"):
        raw = getattr(ds, attr, None)
        if raw is not None and len(raw) >= 2:
            dy, dx = float(raw[0]), float(raw[1])
            if np.isfinite(dy) and np.isfinite(dx) and dy > 1e-4 and dx > 1e-4:
                return abs(dy), abs(dx)
    return 0.4, 0.4


def _load_multiframe_dicom(path: Path, ds: pydicom.Dataset) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[float, float, float], str, str, str]:
    arr = _decode_pixel_array(ds)
    if arr.ndim != 3 or arr.shape[0] < MIN_STACK_SLICES:
        raise ValueError(
            f"Tệp DICOM đa khung không đủ số lát cắt 3D (cần tối thiểu {MIN_STACK_SLICES} lát)."
        )
    shared_fg = getattr(ds, "SharedFunctionalGroupsSequence", None)
    per_frame_fg = getattr(ds, "PerFrameFunctionalGroupsSequence", None)

    dy, dx = _get_pixel_spacing(ds)
    dz = float(getattr(ds, "SpacingBetweenSlices", 0.0) or getattr(ds, "SliceThickness", 0.0) or 0.0)
    row_cos, col_cos = _get_iop(ds)
    slope = float(getattr(ds, "RescaleSlope", 1.0) or 1.0)
    intercept = float(getattr(ds, "RescaleIntercept", 0.0) or 0.0)

    if shared_fg and len(shared_fg) > 0:
        fg0 = shared_fg[0]
        pm = getattr(fg0, "PixelMeasuresSequence", None)
        if pm and len(pm) > 0:
            ps = getattr(pm[0], "PixelSpacing", None)
            if ps and len(ps) >= 2:
                dy, dx = abs(float(ps[0])), abs(float(ps[1]))
            dz_cand = getattr(pm[0], "SpacingBetweenSlices", None) or getattr(pm[0], "SliceThickness", None)
            if dz_cand is not None and float(dz_cand) > 1e-4:
                dz = abs(float(dz_cand))
        po = getattr(fg0, "PlaneOrientationSequence", None)
        if po and len(po) > 0 and hasattr(po[0], "ImageOrientationPatient"):
            iop_raw = np.array([float(x) for x in po[0].ImageOrientationPatient], dtype=np.float64)
            if np.linalg.norm(iop_raw[:3]) > 1e-6 and np.linalg.norm(iop_raw[3:]) > 1e-6:
                row_cos = iop_raw[:3] / np.linalg.norm(iop_raw[:3])
                col_cos = iop_raw[3:] / np.linalg.norm(iop_raw[3:])
        pvt = getattr(fg0, "PixelValueTransformationSequence", None)
        if pvt and len(pvt) > 0:
            slope = float(getattr(pvt[0], "RescaleSlope", slope) or slope)
            intercept = float(getattr(pvt[0], "RescaleIntercept", intercept) or intercept)

    slice_normal = np.cross(row_cos, col_cos)
    sn_norm = float(np.linalg.norm(slice_normal))
    slice_normal = slice_normal / sn_norm if sn_norm > 1e-6 else np.array([0.0, 0.0, 1.0])

    if per_frame_fg and len(per_frame_fg) == arr.shape[0]:
        z_projs: list[float] = []
        for idx, fg in enumerate(per_frame_fg):
            pp = getattr(fg, "PlanePositionSequence", None)
            if pp and len(pp) > 0 and hasattr(pp[0], "ImagePositionPatient"):
                ipp = np.array([float(x) for x in pp[0].ImagePositionPatient], dtype=np.float64)
                z_projs.append(float(np.dot(ipp, slice_normal)))
            else:
                z_projs.append(float(idx) * (dz if dz > 1e-4 else dy))
        order = np.argsort(z_projs)
        arr = arr[order]
        z_sorted = np.array(z_projs, dtype=np.float64)[order]
        diffs = np.diff(z_sorted)
        pos_diffs = np.abs(diffs[np.abs(diffs) > 0.02])
        if pos_diffs.size > 0:
            dz = float(np.median(pos_diffs))

    if not np.isfinite(dz) or dz <= 1e-4:
        dz = dy

    ds_copy = pydicom.Dataset()
    ds_copy.RescaleSlope = slope
    ds_copy.RescaleIntercept = intercept
    for attr in ("PixelPaddingValue", "PixelPaddingRangeLimit"):
        if hasattr(ds, attr):
            setattr(ds_copy, attr, getattr(ds, attr))

    hu_stack, hu_calibration = _to_hounsfield(arr, ds_copy)
    modality = _sanitize_text(getattr(ds, "Modality", "CT"), 16, _SAFE_MODALITY_RE) or "CT"
    desc = _sanitize_text(getattr(ds, "SeriesDescription", ""), 80, _SAFE_DESC_RE)
    return hu_stack, np.stack([row_cos, col_cos, slice_normal], axis=0), slice_normal, (dz, dy, dx), hu_calibration, modality, desc


def _load_best_dicom_volume(work_dir: Path) -> tuple[np.ndarray, np.ndarray, tuple[float, float, float], str, str, str]:
    """Return (hu_zyx, lps_axes_krc, spacing_zyx_mm, hu_calibration, modality, series_desc)."""
    candidates: list[tuple[Path, pydicom.Dataset]] = []
    multiframe_best: tuple[int, Path] | None = None

    for p in work_dir.rglob("*"):
        if not p.is_file() or p.is_symlink():
            continue
        if p.name.lower() in _SKIP_FILENAMES or p.suffix.lower() in _SKIP_EXTENSIONS:
            continue
        try:
            ds = pydicom.dcmread(str(p), stop_before_pixels=True, force=True, specific_tags=_HEADER_TAGS)
        except Exception:
            continue
        if not hasattr(ds, "Rows") or not hasattr(ds, "Columns"):
            continue
        if int(getattr(ds, "SamplesPerPixel", 1) or 1) != 1:
            continue
        n_frames = int(getattr(ds, "NumberOfFrames", 1) or 1)
        if n_frames >= MIN_STACK_SLICES:
            if multiframe_best is None or n_frames > multiframe_best[0]:
                multiframe_best = (n_frames, p)
        candidates.append((p, ds))

    if multiframe_best is not None and len(candidates) <= 4:
        full_ds = pydicom.dcmread(str(multiframe_best[1]), force=True)
        hu, axes, _sn, spacing, cal, mod, desc = _load_multiframe_dicom(multiframe_best[1], full_ds)
        return hu, axes, spacing, cal, mod, desc

    series_groups: dict[tuple, list[tuple[Path, pydicom.Dataset]]] = {}
    for p, ds in candidates:
        uid = str(getattr(ds, "SeriesInstanceUID", "") or "unknown")
        rows = int(ds.Rows)
        cols = int(ds.Columns)
        row_cos, col_cos = _get_iop(ds)
        iop_key = tuple(round(float(x), 2) for x in np.concatenate([row_cos, col_cos]))
        key = (uid, rows, cols, iop_key)
        series_groups.setdefault(key, []).append((p, ds))

    valid_groups = [grp for grp in series_groups.values() if len(grp) >= MIN_STACK_SLICES]
    if not valid_groups:
        if multiframe_best is not None:
            full_ds = pydicom.dcmread(str(multiframe_best[1]), force=True)
            hu, axes, _sn, spacing, cal, mod, desc = _load_multiframe_dicom(multiframe_best[1], full_ds)
            return hu, axes, spacing, cal, mod, desc
        raise ValueError(
            f"Không tìm thấy chuỗi lát cắt CT/CBCT 3D hợp lệ (cần tối thiểu {MIN_STACK_SLICES} lát cắt DICOM song song)."
        )

    def group_score(grp: list[tuple[Path, pydicom.Dataset]]) -> float:
        ds0 = grp[0][1]
        desc = str(getattr(ds0, "SeriesDescription", "") or "").lower()
        row_cos, col_cos = _get_iop(ds0)
        axial_bonus = 1.25 if "axial" in desc else 1.0
        horiz_bonus = 1.15 if (abs(row_cos[2]) < 0.25 and abs(col_cos[2]) < 0.25) else 1.0
        return float(len(grp)) * axial_bonus * horiz_bonus

    best_group = max(valid_groups, key=group_score)
    ds_ref = best_group[0][1]
    row_cos, col_cos = _get_iop(ds_ref)
    slice_normal = np.cross(row_cos, col_cos)
    sn_norm = float(np.linalg.norm(slice_normal))
    slice_normal = slice_normal / sn_norm if sn_norm > 1e-6 else np.array([0.0, 0.0, 1.0])

    # Sort ascending along +slice_normal and deduplicate near-identical positions
    fallback_dz = float(getattr(ds_ref, "SpacingBetweenSlices", 0.0) or getattr(ds_ref, "SliceThickness", 0.0) or 0.4)
    if not np.isfinite(fallback_dz) or fallback_dz <= 1e-4:
        fallback_dz = 0.4

    positioned: list[tuple[float, Path]] = []
    for p, ds_hdr in best_group:
        ipp_raw = getattr(ds_hdr, "ImagePositionPatient", None)
        if ipp_raw is not None and len(ipp_raw) == 3:
            ipp = np.array([float(x) for x in ipp_raw], dtype=np.float64)
            z_pos = float(np.dot(ipp, slice_normal))
        else:
            inst = float(getattr(ds_hdr, "InstanceNumber", 0) or 0)
            z_pos = inst * fallback_dz
        positioned.append((z_pos, p))
    positioned.sort(key=lambda item: item[0])

    dedup: list[tuple[float, Path]] = []
    for z_pos, p in positioned:
        if not dedup or abs(z_pos - dedup[-1][0]) >= 0.02:
            dedup.append((z_pos, p))

    if len(dedup) < MIN_STACK_SLICES:
        raise ValueError(
            f"Chuỗi lát cắt DICOM sau khi lọc trùng lặp không đủ {MIN_STACK_SLICES} lát cắt."
        )

    slices_data: list[np.ndarray] = []
    first_full: pydicom.Dataset | None = None
    for _, p in dedup:
        ds = pydicom.dcmread(str(p), force=True)
        if first_full is None:
            first_full = ds
        arr = _decode_pixel_array(ds)
        if arr.ndim == 3:
            arr = arr[0]
        slices_data.append(arr)

    assert first_full is not None
    raw_stack = np.stack(slices_data, axis=0)
    z_arr = np.array([z for z, _ in dedup], dtype=np.float64)
    diffs = np.abs(np.diff(z_arr))
    pos_diffs = diffs[diffs > 0.02]
    dz = float(np.median(pos_diffs)) if pos_diffs.size > 0 else fallback_dz
    dy, dx = _get_pixel_spacing(first_full)
    if not np.isfinite(dz) or dz <= 1e-4:
        dz = dy

    hu_stack, hu_calibration = _to_hounsfield(raw_stack, first_full)
    modality = _sanitize_text(getattr(first_full, "Modality", "CT"), 16, _SAFE_MODALITY_RE) or "CT"
    desc = _sanitize_text(getattr(first_full, "SeriesDescription", ""), 80, _SAFE_DESC_RE)
    # Rows of axes matrix are unit direction vectors of (axis 0=k/slice, axis 1=r/col, axis 2=c/row) in LPS.
    lps_axes_krc = np.stack([slice_normal, col_cos, row_cos], axis=0)
    return hu_stack, lps_axes_krc, (abs(dz), abs(dy), abs(dx)), hu_calibration, modality, desc


def _orient_to_studio_yzx(
    hu_zyx: np.ndarray,
    lps_axes_krc: np.ndarray,
    spacing_zyx: tuple[float, float, float],
) -> tuple[np.ndarray, tuple[float, float, float]]:
    """Map LPS-oriented (k, r, c) volume into RECO Studio canonical (Y=+LPS_Z, Z=-LPS_Y, X=+LPS_X)."""
    # Target unit directions in LPS space for output axes (0=Y Superior, 1=Z Anterior, 2=X Patient Left)
    target_lps = np.array([
        [0.0, 0.0, 1.0],   # Studio +Y = +LPS_Z (Superior / Up)
        [0.0, -1.0, 0.0],  # Studio +Z = -LPS_Y (Anterior / Front)
        [1.0, 0.0, 0.0],   # Studio +X = +LPS_X (Patient Left / Screen Right)
    ], dtype=np.float64)

    # Alignment matrix M[out_axis, in_axis] = dot(target_lps[out_axis], lps_axes_krc[in_axis])
    M = target_lps @ lps_axes_krc.T
    cos_15 = float(np.cos(np.deg2rad(15.0)))

    # Fast O(1) permutation + flip when gantry/orientation is within 15 deg of axis-aligned LPS.
    perm = [int(np.argmax(np.abs(M[o]))) for o in range(3)]
    if len(set(perm)) == 3 and all(abs(M[o, perm[o]]) >= cos_15 for o in range(3)):
        vol = np.transpose(hu_zyx, perm)
        out_spacing = (spacing_zyx[perm[0]], spacing_zyx[perm[1]], spacing_zyx[perm[2]])
        for o in range(3):
            if M[o, perm[o]] < 0.0:
                vol = np.flip(vol, axis=o)
        return np.ascontiguousarray(vol, dtype=np.float32), out_spacing

    # Oblique / tilted-gantry fallback via proper SO(3) affine resampling
    in_shape = np.array(hu_zyx.shape, dtype=np.float64)
    in_sp = np.array(spacing_zyx, dtype=np.float64)
    fov_in = in_shape * in_sp
    iso_step = float(np.clip(np.min(in_sp), 0.35, 1.5))
    # Map physical corners to compute output bounding box
    corners_in = np.array([
        [sz, sy, sx]
        for sz in (-0.5, 0.5)
        for sy in (-0.5, 0.5)
        for sx in (-0.5, 0.5)
    ]) * fov_in
    corners_out = corners_in @ M.T
    out_fov = np.maximum(corners_out.max(axis=0) - corners_out.min(axis=0), iso_step * 4.0)
    out_shape = np.clip(np.round(out_fov / iso_step).astype(np.int64), 16, 420)
    actual_sp = out_fov / out_shape

    # Output voxel idx -> input voxel idx
    scale_out = np.diag(actual_sp)
    inv_scale_in = np.diag(1.0 / in_sp)
    mat_idx = inv_scale_in @ M.T @ scale_out
    in_center = 0.5 * (in_shape - 1.0)
    out_center = 0.5 * (out_shape.astype(np.float64) - 1.0)
    offset = in_center - mat_idx @ out_center

    vol = ndimage.affine_transform(
        hu_zyx,
        matrix=mat_idx,
        offset=offset,
        output_shape=tuple(int(x) for x in out_shape),
        order=1,
        mode="constant",
        cval=-1024.0,
    )
    return np.ascontiguousarray(vol, dtype=np.float32), (float(actual_sp[0]), float(actual_sp[1]), float(actual_sp[2]))


def _extract_iso_layer(
    vol_yzx: np.ndarray,
    level: float,
    step_mm: float,
    color_rgb: tuple[float, float, float],
    name: str,
    fov_mm: np.ndarray,
    *,
    min_faces: int = 140,
    largest_only: bool = False,
    max_components: int = 12,
    pad_value: float = -1024.0,
) -> _LayerMesh | None:
    padded = np.pad(vol_yzx, pad_width=1, mode="constant", constant_values=pad_value)
    if not (float(padded.min()) < level < float(padded.max())):
        return None
    try:
        verts_yzx, faces, _normals, _vals = measure.marching_cubes(
            padded, level=level, spacing=(step_mm, step_mm, step_mm),
        )
    except (ValueError, RuntimeError):
        return None
    if len(verts_yzx) < 3 or len(faces) < 1:
        return None

    # Undo 1-voxel padding offset and remap (Y, Z, X) -> (X, Y, Z) (even permutation: det == +1).
    verts_yzx = verts_yzx - step_mm
    verts_xyz = verts_yzx[:, [2, 0, 1]].astype(np.float64)

    # Filter tiny floating noise islands while keeping clinically relevant anatomical parts.
    tm = trimesh.Trimesh(vertices=verts_xyz, faces=faces.astype(np.int64), process=False)
    try:
        comps = tm.split(only_watertight=False)
    except Exception:
        comps = [tm]
    if comps:
        comps.sort(key=lambda c: len(c.faces), reverse=True)
        if largest_only:
            kept = [comps[0]]
        else:
            kept = [c for c in comps if len(c.faces) >= min_faces][:max_components]
            if not kept:
                kept = [comps[0]]
        if len(kept) == 1:
            final_tm = kept[0]
        else:
            final_tm = trimesh.util.concatenate(kept)
    else:
        final_tm = tm

    v = np.asarray(final_tm.vertices, dtype=np.float32) - (0.5 * fov_mm).astype(np.float32)
    f = np.asarray(final_tm.faces, dtype=np.int32)
    if len(v) < 3 or len(f) < 1:
        return None
    normals = _compute_vertex_normals(v, f)
    colors = np.tile(np.array(color_rgb, dtype=np.float32), (len(v), 1))
    return _LayerMesh(
        name=name,
        ext=".dcm",
        vertices=v,
        normals=normals,
        faces=f,
        uv=None,
        image=None,
        colors=colors,
        has_varied_colors=False,
    )


def _compute_airway_mask_and_metrics(
    mc_vol_yzx: np.ndarray,
    step_mm: float,
) -> tuple[np.ndarray, dict | None]:
    """Segment internal pharyngeal/upper airway lumen and compute volume (cm3) & min CSA (mm2)."""
    tissue = mc_vol_yzx > -320.0
    closed = ndimage.binary_closing(tissue, iterations=2)
    filled = np.empty_like(closed)
    for y in range(closed.shape[0]):
        filled[y] = ndimage.binary_fill_holes(closed[y])
    interior = ndimage.binary_erosion(filled, iterations=2)
    raw_air = interior & (mc_vol_yzx < -450.0)
    if not np.any(raw_air):
        return np.zeros_like(raw_air, dtype=bool), None

    labeled, num = ndimage.label(raw_air)
    if num == 0:
        return np.zeros_like(raw_air, dtype=bool), None

    n_y, _n_z, n_x = mc_vol_yzx.shape
    mid_x = 0.5 * n_x
    voxel_mm3 = step_mm ** 3
    min_voxels_primary = max(40, int(round(500.0 / max(voxel_mm3, 1e-4))))  # >= 0.5 cm3
    min_voxels_fallback = max(12, int(round(100.0 / max(voxel_mm3, 1e-4))))  # >= 0.1 cm3

    counts = np.bincount(labeled.ravel())
    slices_obj = ndimage.find_objects(labeled)

    keep_primary: list[int] = []
    keep_fallback: list[int] = []
    for label_id in range(1, num + 1):
        sl = slices_obj[label_id - 1]
        if sl is None:
            continue
        x_slice = sl[2]
        cx = 0.5 * (x_slice.start + x_slice.stop)
        if abs(cx - mid_x) > 0.32 * n_x:
            continue
        if counts[label_id] >= min_voxels_primary:
            keep_primary.append(label_id)
        elif counts[label_id] >= min_voxels_fallback:
            keep_fallback.append(label_id)

    keep_ids = keep_primary or keep_fallback
    if not keep_ids:
        return np.zeros_like(raw_air, dtype=bool), None

    airway_mask = np.isin(labeled, keep_ids)
    total_voxels = int(airway_mask.sum())
    volume_cm3 = round(total_voxels * voxel_mm3 / 1000.0, 2)

    y_counts = airway_mask.sum(axis=(1, 2))
    nz_y = np.flatnonzero(y_counts > 0)
    if nz_y.size > 0:
        y_lo = int(nz_y[0])
        y_hi = int(nz_y[-1])
        span = y_hi - y_lo
        if span >= 5:
            m_lo = y_lo + int(round(0.2 * span))
            m_hi = y_hi - int(round(0.2 * span))
            mid_slice_counts = y_counts[m_lo:m_hi + 1]
            pos_mid = mid_slice_counts[mid_slice_counts > 0]
            min_vox = int(pos_mid.min()) if pos_mid.size > 0 else int(y_counts[nz_y].min())
        else:
            min_vox = int(y_counts[nz_y].min())
        min_area_mm2 = round(min_vox * (step_mm ** 2), 1)
    else:
        min_area_mm2 = 0.0

    metrics = {
        "volume_cm3": volume_cm3,
        "min_area_mm2": min_area_mm2,
    }
    return airway_mask, metrics


def _fill_small_slice_pores(mask_yzx: np.ndarray, max_pore_px: int = 180) -> np.ndarray:
    """Fill small enclosed trabecular marrow pores on each axial slice while preserving sinuses/airway."""
    out = mask_yzx.copy()
    for y in range(out.shape[0]):
        sl = out[y]
        if not np.any(sl):
            continue
        filled = ndimage.binary_fill_holes(sl)
        holes = filled & ~sl
        if not np.any(holes):
            continue
        lbl, n = ndimage.label(holes)
        if n == 0:
            continue
        counts = np.bincount(lbl.ravel())
        small_ids = np.flatnonzero((counts > 0) & (counts < max_pore_px))
        # Exclude label 0 (background)
        small_ids = small_ids[small_ids > 0]
        if small_ids.size > 0:
            out[y] |= np.isin(lbl, small_ids)
    return out


def _extract_clean_bone_layer(
    vol_yzx: np.ndarray,
    level: float,
    step_mm: float,
    color_rgb: tuple[float, float, float],
    name: str,
    fov_mm: np.ndarray,
    *,
    max_pore_px: int = 180,
    min_component_voxels: int = 80,
) -> _LayerMesh | None:
    """Extract crisp outer cortical bone surface by removing tiny scatter islands and filling trabecular pores."""
    mask = vol_yzx >= level
    if not np.any(mask):
        return None
    # Remove tiny isolated metal-scatter flecks before hole filling.
    lbl, num = ndimage.label(mask)
    if num > 1:
        counts = np.bincount(lbl.ravel())
        keep = np.flatnonzero(counts >= min_component_voxels)
        keep = keep[keep > 0]
        if keep.size > 0:
            mask = np.isin(lbl, keep)
    filled_mask = _fill_small_slice_pores(mask, max_pore_px=max_pore_px)
    clean_field = np.maximum(vol_yzx, np.where(filled_mask, level + 60.0, vol_yzx))
    return _extract_iso_layer(
        clean_field, level, step_mm, color_rgb, name, fov_mm,
    )


def _build_layers_for_preset(
    mc_vol_yzx: np.ndarray,
    mc_step: float,
    fov_mm: np.ndarray,
    preset: DicomPreset,
    iso_hu: float | None,
) -> tuple[list[_LayerMesh], float, bool, dict | None]:
    layers: list[_LayerMesh] = []
    has_varied_colors = False
    airway_metrics: dict | None = None
    applied_iso_hu = 320.0

    if preset == "bone":
        non_air = mc_vol_yzx[mc_vol_yzx > -800.0]
        if non_air.size > 0 and float(np.percentile(non_air, 95)) >= 1100.0:
            bone_hu = round(float(np.clip(np.percentile(non_air, 86), 420.0, 520.0)), 1)
        else:
            bone_hu = 320.0
        applied_iso_hu = bone_hu
        bone = _extract_clean_bone_layer(
            mc_vol_yzx, bone_hu, mc_step, (0.93, 0.88, 0.78), "cbct_bone", fov_mm,
        )
        if bone is None or len(bone.faces) < 500:
            applied_iso_hu = 180.0
            bone = _extract_iso_layer(
                mc_vol_yzx, 180.0, mc_step, (0.93, 0.88, 0.78), "cbct_bone", fov_mm,
            )
        if bone is not None:
            layers.append(bone)

    elif preset == "bone_teeth":
        applied_iso_hu = 300.0
        bone = _extract_iso_layer(
            mc_vol_yzx, 300.0, mc_step, (0.91, 0.85, 0.74), "cbct_bone", fov_mm,
        )
        teeth = _extract_iso_layer(
            mc_vol_yzx, 1150.0, mc_step, (0.98, 0.98, 0.99), "cbct_teeth", fov_mm, min_faces=80,
        )
        if bone is not None:
            layers.append(bone)
        if teeth is not None and len(teeth.faces) >= 200:
            layers.append(teeth)
            if bone is not None:
                has_varied_colors = True

    elif preset == "teeth":
        applied_iso_hu = 950.0
        teeth = _extract_iso_layer(
            mc_vol_yzx, 950.0, mc_step, (0.97, 0.96, 0.93), "cbct_teeth", fov_mm, min_faces=80,
        )
        if teeth is None or len(teeth.faces) < 400:
            applied_iso_hu = 650.0
            teeth = _extract_iso_layer(
                mc_vol_yzx, 650.0, mc_step, (0.97, 0.96, 0.93), "cbct_teeth", fov_mm, min_faces=80,
            )
        if teeth is not None:
            layers.append(teeth)

    elif preset == "soft_bone":
        applied_iso_hu = -280.0
        soft = _extract_iso_layer(
            mc_vol_yzx, -280.0, mc_step, (0.90, 0.75, 0.66), "cbct_soft_tissue", fov_mm,
            largest_only=True,
        )
        bone = _extract_iso_layer(
            mc_vol_yzx, 320.0, mc_step, (0.93, 0.88, 0.78), "cbct_bone", fov_mm,
        )
        if soft is not None:
            layers.append(soft)
        if bone is not None:
            layers.append(bone)
        if soft is not None and bone is not None:
            has_varied_colors = True

    elif preset == "airway":
        applied_iso_hu = -450.0
        airway_mask, airway_metrics = _compute_airway_mask_and_metrics(mc_vol_yzx, mc_step)
        if np.any(airway_mask):
            air_field = ndimage.gaussian_filter(airway_mask.astype(np.float32), sigma=0.7)
            air_layer = _extract_iso_layer(
                air_field, 0.5, mc_step, (0.20, 0.80, 0.96), "cbct_airway", fov_mm,
                min_faces=40, max_components=8, pad_value=0.0,
            )
            if air_layer is not None:
                layers.append(air_layer)
        bone = _extract_iso_layer(
            mc_vol_yzx, 350.0, mc_step, (0.93, 0.88, 0.78), "cbct_bone_ref", fov_mm,
        )
        if bone is not None:
            layers.append(bone)
        if len(layers) >= 2:
            has_varied_colors = True

    else:  # custom
        level = float(np.clip(320.0 if iso_hu is None else iso_hu, -700.0, 2500.0))
        applied_iso_hu = level
        custom_layer = _extract_iso_layer(
            mc_vol_yzx, level, mc_step, (0.93, 0.88, 0.78), "cbct_custom", fov_mm,
        )
        if custom_layer is not None:
            layers.append(custom_layer)

    # Graceful fallback if the requested HU threshold produced an empty mesh.
    if not layers:
        vmin, vmax = float(mc_vol_yzx.min()), float(mc_vol_yzx.max())
        fallback_level = float(np.clip(np.percentile(mc_vol_yzx, 85), vmin + 10.0, vmax - 10.0))
        applied_iso_hu = round(fallback_level, 1)
        fb = _extract_iso_layer(
            mc_vol_yzx, fallback_level, mc_step, (0.93, 0.88, 0.78), "cbct_bone", fov_mm,
            min_faces=20,
        )
        if fb is not None:
            layers.append(fb)

    if not layers:
        raise ValueError("Không thể trích xuất mô hình 3D từ dữ liệu DICOM này (ngưỡng HU không cắt qua cấu trúc giải phẫu).")

    return layers, applied_iso_hu, has_varied_colors, airway_metrics


def import_dicom_study(
    input_path: Path,
    output_dir: Path,
    *,
    original_name: str = "",
    preset: DicomPreset = "bone",
    iso_hu: float | None = None,
) -> dict:
    """Import a CBCT/CT DICOM study archive or file into a RECO Studio output directory."""
    if preset not in ALLOWED_DICOM_PRESETS:
        raise ValueError(f"Chế độ trích xuất DICOM không hợp lệ: {preset}")

    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="reface_dicom_") as tmp:
        work_dir = Path(tmp) / "extracted"
        _extract_input_to_dir(input_path, original_name or input_path.name, work_dir)
        hu_zyx, lps_axes_krc, orig_spacing_zyx, hu_calibration, modality, series_desc = _load_best_dicom_volume(work_dir)
        orig_shape_zyx = [int(x) for x in hu_zyx.shape]

        vol_yzx, sp_yzx = _orient_to_studio_yzx(hu_zyx, lps_axes_krc, orig_spacing_zyx)
        del hu_zyx

        n_y, n_z, n_x = vol_yzx.shape
        fov_yzx = np.array([n_y * sp_yzx[0], n_z * sp_yzx[1], n_x * sp_yzx[2]], dtype=np.float64)
        fov_xyz = np.array([fov_yzx[2], fov_yzx[0], fov_yzx[1]], dtype=np.float64)  # (X, Y, Z)
        max_fov = float(np.max(fov_xyz))

        # 1. Resample for Marching Cubes 3D surface extraction
        mc_step = float(np.clip(max_fov / 200.0, 0.55, 1.5))
        zoom_mc = np.array(sp_yzx, dtype=np.float64) / mc_step
        mc_vol = ndimage.zoom(vol_yzx, zoom_mc, order=1, mode="nearest")
        mc_vol = ndimage.gaussian_filter(mc_vol, sigma=0.75, mode="nearest")
        mc_fov_xyz = np.array([
            mc_vol.shape[2] * mc_step,
            mc_vol.shape[0] * mc_step,
            mc_vol.shape[1] * mc_step,
        ], dtype=np.float64)

        layers, applied_iso_hu, has_varied_colors, airway_metrics = _build_layers_for_preset(
            mc_vol, mc_step, mc_fov_xyz, preset, iso_hu,
        )
        del mc_vol

        # Center combined mesh bounding box precisely at (0, 0, 0) (matches studio.html loader).
        mesh_min = np.min([l.vertices.min(axis=0) for l in layers], axis=0).astype(np.float64)
        mesh_max = np.max([l.vertices.max(axis=0) for l in layers], axis=0).astype(np.float64)
        mesh_center = 0.5 * (mesh_min + mesh_max)
        centered_layers = [
            _LayerMesh(
                name=l.name,
                ext=l.ext,
                vertices=(l.vertices.astype(np.float64) - mesh_center).astype(np.float32),
                normals=l.normals,
                faces=l.faces,
                uv=None,
                image=None,
                colors=l.colors,
                has_varied_colors=l.has_varied_colors,
            )
            for l in layers
        ]

        original_vertices = int(sum(len(l.vertices) for l in centered_layers))
        original_faces = int(sum(len(l.faces) for l in centered_layers))
        centered_layers, decimated = _auto_decimate_layers(centered_layers)

        vert_offsets: list[int] = []
        cursor = 0
        for l in centered_layers:
            vert_offsets.append(cursor)
            cursor += len(l.vertices)

        combined_verts = np.concatenate([l.vertices for l in centered_layers], axis=0)
        combined_normals = np.concatenate([l.normals for l in centered_layers], axis=0)
        combined_faces = np.concatenate(
            [l.faces + off for l, off in zip(centered_layers, vert_offsets)], axis=0
        )
        combined_colors = np.concatenate([l.colors for l in centered_layers], axis=0)

        obj_path = output_dir / "face_model_calibrated.obj"
        mtl_path = output_dir / "face_model_calibrated.mtl"
        _write_mtl(mtl_path, None)
        _write_unified_obj(
            obj_path, "face_model_calibrated.mtl",
            combined_verts, combined_normals, combined_faces,
            colors=combined_colors,
        )
        _render_frontal_preview(
            output_dir / "preview_frontal.png",
            combined_verts, combined_faces, combined_colors,
        )

        final_min = combined_verts.min(axis=0).astype(np.float64)
        final_max = combined_verts.max(axis=0).astype(np.float64)
        final_size = (final_max - final_min).tolist()

        # 2. Compact PHI-free MPR volume pack (int16 LE, 4-HU quantization, gzip level 6)
        mpr_step = max(max_fov / float(MPR_MAX_DIM), 1e-3)
        zoom_mpr = np.array(sp_yzx, dtype=np.float64) / mpr_step
        mpr_vol = ndimage.zoom(vol_yzx, zoom_mpr, order=1, mode="nearest")
        del vol_yzx
        mpr_i16 = np.clip(np.round(mpr_vol / 4.0) * 4.0, -1024.0, 3071.0).astype("<i2")
        del mpr_vol

        gz_bytes = gzip.compress(mpr_i16.tobytes(order="C"), compresslevel=6)
        (output_dir / DICOM_VOLUME_FILENAME).write_bytes(gz_bytes)

        # Align volume bounding box in the EXACT centered Studio mesh frame.
        vol_min_raw = -0.5 * fov_xyz
        vol_max_raw = 0.5 * fov_xyz
        bounds_min = (vol_min_raw - mesh_center).tolist()
        bounds_max = (vol_max_raw - mesh_center).tolist()

        meta = {
            "has_volume": True,
            "format": "int16_le_yzx",
            "shape_yzx": [int(mpr_i16.shape[0]), int(mpr_i16.shape[1]), int(mpr_i16.shape[2])],
            "spacing_mm": [round(mpr_step, 4), round(mpr_step, 4), round(mpr_step, 4)],
            "original_shape_zyx": orig_shape_zyx,
            "original_spacing_mm": [round(float(x), 4) for x in orig_spacing_zyx],
            "fov_mm": [round(float(x), 2) for x in fov_xyz.tolist()],
            "bounds_mm": {
                "min": [round(float(x), 2) for x in bounds_min],
                "max": [round(float(x), 2) for x in bounds_max],
            },
            "mesh_bounds_mm": {
                "min": [round(float(x), 2) for x in final_min.tolist()],
                "max": [round(float(x), 2) for x in final_max.tolist()],
            },
            "hu_range": [-1024, 3071],
            "hu_calibration": hu_calibration,
            "modality": modality,
            "series_description": series_desc,
            "slice_count": int(orig_shape_zyx[0]),
            "preset": preset,
            "iso_hu": float(applied_iso_hu),
            "airway": airway_metrics,
            "volume_bytes_gz": len(gz_bytes),
        }
        (output_dir / DICOM_META_FILENAME).write_text(
            json.dumps(meta, ensure_ascii=False, separators=(",", ":")),
            encoding="utf-8",
        )

        return {
            "source": "dicom_import",
            "layers": len(centered_layers),
            "layer_names": [l.name for l in centered_layers],
            "vertices": int(len(combined_verts)),
            "faces": int(len(combined_faces)),
            "original_vertices": original_vertices,
            "original_faces": original_faces,
            "decimated": bool(decimated),
            "color_mode": "vertex_colors",
            "orientation_applied": "dicom_lps_canonical",
            "dimensions_mm": [round(float(x), 2) for x in final_size],
            "has_texture": False,
            "has_varied_colors": bool(has_varied_colors),
            "has_dicom_volume": True,
            "dicom_preset": preset,
            "dicom_iso_hu": float(applied_iso_hu),
            "dicom_slice_count": int(orig_shape_zyx[0]),
            "dicom_modality": modality,
            "hu_calibration": hu_calibration,
            "airway": airway_metrics,
        }
