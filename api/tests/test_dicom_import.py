"""Tests for CBCT/CT DICOM import, MPR export, API endpoints, and live dicom.sync."""
from __future__ import annotations

import gzip
import io
import json
import tarfile
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pydicom
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, CTImageStorage, generate_uid
import pytest

from api.collab.hub import _clean_dicom_state
from .conftest import AUTH
from api.services.dicom_import import (
    DICOM_META_FILENAME,
    DICOM_VOLUME_FILENAME,
    import_dicom_study,
)


def _make_dicom_bytes(
    arr_u16: np.ndarray,
    *,
    series_uid: str,
    instance_number: int,
    z_mm: float,
    series_desc: str = "Axial",
    iop: list[float] | None = None,
    spacing: float = 1.0,
    slope: float = 1.0,
    intercept: float = -1000.0,
    patient_name: str = "SECRET^PATIENT",
    patient_id: str = "PHI-999999",
) -> bytes:
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = CTImageStorage
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset("", {}, file_meta=meta, preamble=b"\0" * 128)
    ds.SOPClassUID = meta.MediaStorageSOPClassUID
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.StudyInstanceUID = generate_uid()
    ds.SeriesInstanceUID = series_uid
    ds.SeriesNumber = 1 if series_desc == "Scout" else 11
    ds.SeriesDescription = series_desc
    ds.Modality = "CT"
    ds.InstanceNumber = instance_number
    ds.PatientName = patient_name
    ds.PatientID = patient_id
    ds.PatientBirthDate = "19800101"
    ds.InstitutionName = "SECRET HOSPITAL"
    ds.Rows, ds.Columns = arr_u16.shape
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = 16
    ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 0
    ds.PixelSpacing = [spacing, spacing]
    ds.SliceThickness = spacing
    ds.SpacingBetweenSlices = spacing
    ds.ImageOrientationPatient = iop or [1, 0, 0, 0, 1, 0]
    ds.ImagePositionPatient = [-20.0, -20.0, z_mm]
    ds.RescaleSlope = slope
    ds.RescaleIntercept = intercept
    ds.PixelData = arr_u16.astype("<u2").tobytes()
    buf = io.BytesIO()
    pydicom.dcmwrite(buf, ds, enforce_file_format=True)
    return buf.getvalue()


def _synthetic_head_slices(n_slices: int = 24, size: int = 40) -> np.ndarray:
    """Create a 3D phantom with soft tissue, cortical bone shell, enamel core, airway lumen & 65535 padding."""
    vol = np.zeros((n_slices, size, size), dtype=np.uint16)  # 0 => -1000 HU (air)
    zz, yy, xx = np.ogrid[:n_slices, :size, :size]
    cz, cy, cx = n_slices / 2.0, size / 2.0, size / 2.0
    r_sq = (yy - cy) ** 2 + (xx - cx) ** 2 + ((zz - cz) * 1.1) ** 2
    # Soft tissue envelope (~40 HU => raw 1040)
    vol[r_sq <= 14.0 ** 2] = 1040
    # Cortical bone shell (~1100 HU => raw 2100)
    vol[(r_sq <= 11.5 ** 2) & (r_sq >= 8.5 ** 2)] = 2100
    # High-density teeth/enamel cluster (~1900 HU => raw 2900)
    enamel = (yy >= cy + 4) & (yy <= cy + 8) & (xx >= cx - 5) & (xx <= cx + 5) & (zz >= cz - 4) & (zz <= cz + 4)
    vol[enamel] = 2900
    # Internal pharyngeal airway lumen (~-950 HU => raw 50)
    airway = ((yy - (cy - 1)) ** 2 + (xx - cx) ** 2 <= 3.2 ** 2) & (zz >= 3) & (zz < n_slices - 3)
    vol[airway] = 50
    # Out-of-FOV unsigned 16-bit CBCT cylinder padding mask
    vol[:, 0, 0] = 65535
    return vol


def _build_zip_archive(dest: Path) -> Path:
    vol = _synthetic_head_slices()
    axial_uid = generate_uid()
    scout_uid = generate_uid()
    with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for i in range(vol.shape[0]):
            zf.writestr(
                f"axial_{i:03d}.dcm",
                _make_dicom_bytes(vol[i], series_uid=axial_uid, instance_number=i + 1, z_mm=float(i) * 1.0),
            )
        # 1-slice decoy Scout series should be ignored in favor of the 24-slice Axial stack
        zf.writestr(
            "scout_001.dcm",
            _make_dicom_bytes(vol[12], series_uid=scout_uid, instance_number=1, z_mm=0.0, series_desc="Scout", iop=[1, 0, 0, 0, 0, -1]),
        )
    return dest


def _build_tar_archive(dest: Path) -> Path:
    vol = _synthetic_head_slices()
    axial_uid = generate_uid()
    with tarfile.open(dest, "w") as tf:
        for i in range(vol.shape[0]):
            data = _make_dicom_bytes(vol[i], series_uid=axial_uid, instance_number=i + 1, z_mm=float(i) * 1.0)
            info = tarfile.TarInfo(name=f"slice_{i:03d}.dcm")
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    return dest


@pytest.mark.parametrize("preset", ["bone", "bone_teeth", "airway"])
def test_import_dicom_presets_and_no_phi(tmp_path: Path, preset: str):
    archive = _build_zip_archive(tmp_path / "study.zip")
    out_dir = tmp_path / f"out_{preset}"
    stats = import_dicom_study(archive, out_dir, original_name="study.zip", preset=preset)

    assert stats["source"] == "dicom_import"
    assert stats["dicom_slice_count"] == 24
    assert stats["faces"] > 50
    assert (out_dir / "face_model_calibrated.obj").is_file()
    assert (out_dir / "face_model_calibrated.mtl").is_file()
    assert (out_dir / "preview_frontal.png").is_file()
    assert (out_dir / DICOM_VOLUME_FILENAME).is_file()
    meta_text = (out_dir / DICOM_META_FILENAME).read_text(encoding="utf-8")
    assert "SECRET" not in meta_text
    assert "PHI-999999" not in meta_text
    assert "19800101" not in meta_text

    meta = json.loads(meta_text)
    assert meta["has_volume"] is True
    assert meta["format"] == "int16_le_yzx"
    assert len(meta["shape_yzx"]) == 3
    raw_vol = gzip.decompress((out_dir / DICOM_VOLUME_FILENAME).read_bytes())
    arr = np.frombuffer(raw_vol, dtype="<i2")
    assert arr.size == int(np.prod(meta["shape_yzx"]))
    # Padding 65535 must have been mapped to -1024 HU, never left as 3071
    assert arr.min() <= -900

    if preset == "bone_teeth":
        assert stats["has_varied_colors"] is True
    if preset == "airway":
        assert meta["airway"] is not None
        assert meta["airway"]["volume_cm3"] > 0


def test_import_dicom_tar_bundle(tmp_path: Path):
    archive = _build_tar_archive(tmp_path / "series.tar")
    out_dir = tmp_path / "out_tar"
    stats = import_dicom_study(archive, out_dir, original_name="series.tar", preset="bone")
    assert stats["dicom_slice_count"] == 24
    assert (out_dir / DICOM_VOLUME_FILENAME).is_file()


def test_clean_dicom_state_bounds():
    clean = _clean_dicom_state({
        "axial": 1.8,
        "coronal": -0.2,
        "sagittal": 0.4,
        "wl": 9999,
        "ww": 0,
        "preset": "bone",
        "clip_axis": "axial",
        "clip_flip": True,
        "show_planes": True,
        "mip": False,
        "view_mode": "panoramic",
        "crosshairs": False,
        "invert": True,
        "filter": "sharpen",
        "pano_curve": [[0.2, 0.2], [0.5, 0.8], [0.8, 0.2]],
        "pano_thickness_mm": 90,
        "ceph_orient": "frontal",
        "ceph_mode": "soft",
        "ceph_tilt": 40,
        "tmj_angle": 25,
        "render3d_mode": "ivory",
        "render3d_thresh": 9999,
        "render3d_opacity": 0.0,
        "use_mesh_studio": True,
    })
    assert clean is not None
    assert clean["axial"] == 1.0
    assert clean["coronal"] == 0.0
    assert clean["wl"] == 4000.0
    assert clean["ww"] == 1.0
    assert clean["clip_axis"] == "axial"
    assert clean["clip_flip"] is True
    assert clean["view_mode"] == "panoramic"
    assert clean["crosshairs"] is False
    assert clean["invert"] is True
    assert clean["filter"] == "sharpen"
    assert len(clean["pano_curve"]) == 3
    assert clean["pano_thickness_mm"] == 50.0
    assert clean["ceph_orient"] == "frontal"
    assert clean["ceph_mode"] == "soft"
    assert clean["ceph_tilt"] == 25.0
    assert clean["tmj_angle"] == 25.0
    assert clean["render3d_mode"] == "ivory"
    assert clean["render3d_thresh"] == 2200.0
    assert clean["render3d_opacity"] == 0.05
    assert clean["use_mesh_studio"] is True
    assert _clean_dicom_state({"axial": "bad"}) is None


def test_dicom_http_endpoints_and_chunked(client, tmp_path: Path):
    archive = _build_zip_archive(tmp_path / "cbct.zip")
    with archive.open("rb") as fh:
        res = client.post(
            "/api/v1/reconstructions/import-dicom",
            files={"file": ("cbct.zip", fh, "application/zip")},
            data={"project_name": "CBCT Test Case", "preset": "bone_teeth"},
            headers=AUTH,
        )
    assert res.status_code == 201, res.text
    job = res.json()
    assert job["status"] == "succeeded"
    assert job["model_type"] == "cbct"
    job_id = job["id"]

    meta_res = client.get(f"/api/v1/canvases/{job_id}/dicom-meta", headers=AUTH)
    assert meta_res.status_code == 200
    meta = meta_res.json()
    assert meta["has_volume"] is True

    vol_res = client.get(
        f"/api/v1/canvases/{job_id}/dicom-volume",
        headers={**AUTH, "Accept-Encoding": "identity"},
    )
    assert vol_res.status_code == 200
    assert len(vol_res.content) == int(np.prod(meta["shape_yzx"])) * 2

    # Chunked upload flow
    raw = archive.read_bytes()
    init_res = client.post(
        "/api/v1/reconstructions/import-dicom/chunked/init",
        json={"filename": "cbct_chunked.zip", "size": len(raw), "project_name": "Chunked CBCT", "preset": "bone"},
        headers=AUTH,
    )
    assert init_res.status_code == 200, init_res.text
    upload_id = init_res.json()["upload_id"]
    half = len(raw) // 2
    p1 = client.put(f"/api/v1/reconstructions/import-dicom/chunked/{upload_id}?offset=0", content=raw[:half], headers=AUTH)
    assert p1.status_code == 200
    p2 = client.put(f"/api/v1/reconstructions/import-dicom/chunked/{upload_id}?offset={half}", content=raw[half:], headers=AUTH)
    assert p2.status_code == 200
    comp = client.post(f"/api/v1/reconstructions/import-dicom/chunked/{upload_id}/complete", headers=AUTH)
    assert comp.status_code == 201, comp.text
    assert comp.json()["status"] == "succeeded"
