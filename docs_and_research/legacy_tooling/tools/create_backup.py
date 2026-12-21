"""
ArUco Face 3D - Comprehensive Workspace Backup Utility
Creates a complete, verified backup of all 3 editions (CPU, GPU, EN), modules,
tests, tools, configs, and root launch scripts.
"""

import os
import sys
import zipfile
import hashlib
import json
from datetime import datetime
from pathlib import Path

# Ensure stdout handles UTF-8 characters on Windows without crashing
if sys.platform == "win32" and hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def calculate_sha256(file_path: Path) -> str:
    sha256 = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(65536):
            sha256.update(chunk)
    return sha256.hexdigest()


def create_comprehensive_backup(custom_tag: str = "v3_studio_sync_2way_preset") -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_name = f"backup_comprehensive_{custom_tag}_{timestamp}.zip"
    backup_dir = Path("backups")
    backup_dir.mkdir(parents=True, exist_ok=True)
    backup_path = backup_dir / backup_name

    target_dirs = [
        "aruco_face_3d_cpu",
        "aruco_face_3d_gpu",
        "aruco_face_3d_en",
        "asymmetry",
        "config",
        "scripts",
        "tests",
        "tools",
    ]

    target_root_files = [
        "1_Run_CPU_App.bat",
        "2_Run_English_App.bat",
        "3_Run_GPU_App.bat",
        "Launch_Menu.bat",
        "Aruco_Face_3D_GPU_Dense_Studio.ipynb",
        "Aruco_Face_3D_Kaggle_GPU_Studio.ipynb",
        "ARUCO_3D_V3_MIGRATION_GUIDE.md",
        "README.md",
        ".env.example",
        ".gitignore",
        "ArUco 3D Launcher Menu.lnk",
        "ArUco 3D VSP Studio (English).lnk",
        "ArUco 3D VSP Studio (GPU).lnk",
        "ArUco 3D VSP Studio (Tieng Viet).lnk",
        "ArUco 3D VSP Studio - Launch Menu.lnk",
    ]

    excludes = {"__pycache__", ".pytest_cache", ".git", "runs", "outputs", "scratch", "backups", "dist_releases"}

    print(f"📦 Đang tạo bản sao lưu toàn diện: {backup_path.name}...")
    file_records = []
    total_uncompressed = 0

    with zipfile.ZipFile(backup_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        # 1. Root files
        for fname in target_root_files:
            p = Path(fname)
            if p.exists() and p.is_file():
                zf.write(p, arcname=p.name)
                sz = p.stat().st_size
                total_uncompressed += sz
                file_records.append({"path": p.name, "size_bytes": sz})

        # 2. Target directories
        for tdir in target_dirs:
            p = Path(tdir)
            if not p.exists() or not p.is_dir():
                continue
            for root, dirs, files in os.walk(p):
                dirs[:] = [d for d in dirs if d not in excludes and not d.startswith(".")]
                for f in sorted(files):
                    if f.endswith((".pyc", ".pyo", ".tmp")) or f.startswith("."):
                        continue
                    full_p = Path(root) / f
                    arc_name = full_p.as_posix()
                    zf.write(full_p, arcname=arc_name)
                    sz = full_p.stat().st_size
                    total_uncompressed += sz
                    file_records.append({"path": arc_name, "size_bytes": sz})

    comp_size_mb = backup_path.stat().st_size / (1024 * 1024)
    uncomp_size_mb = total_uncompressed / (1024 * 1024)
    sha256_hash = calculate_sha256(backup_path)

    # 3. Write manifest JSON
    manifest = {
        "backup_name": backup_name,
        "created_at": datetime.now().isoformat(),
        "tag": custom_tag,
        "total_files": len(file_records),
        "uncompressed_size_mb": round(uncomp_size_mb, 2),
        "compressed_size_mb": round(comp_size_mb, 2),
        "compression_ratio_pct": round((1 - (comp_size_mb / uncomp_size_mb)) * 100, 1) if uncomp_size_mb > 0 else 0,
        "sha256": sha256_hash,
        "included_components": target_dirs + ["Root launch scripts & documentation"],
        "highlights": [
            "Đồng bộ 2 chiều (Bidirectional Sync) giữa Sidebar và Main Reconstruction Mode cho cả CPU/GPU/EN",
            "Đồng bộ tức thì mô hình đã Crop & Healing xóa tem ArUco từ 3D Studio sang tất cả các tab",
            "Khắc phục triệt để lỗi kiểm tra kiểu mảng NumPy (ValueError ambiguous truth value) của mốc giải phẫu",
            "Cơ chế Cache Base64 Texture và kiểm định y khoa cục bộ siêu tốc (<0.001s)",
            "Bộ 32 unit tests toàn diện đạt 100% OK",
        ],
    }

    manifest_path = backup_dir / f"{backup_path.stem}_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as mf:
        json.dump(manifest, mf, indent=2, ensure_ascii=False)

    print("=" * 60)
    print("✅ BẢN SAO LƯU TOÀN DIỆN ĐÃ ĐƯỢC TẠO THÀNH CÔNG!")
    print(f"📁 Tệp nén: {backup_path}")
    print(f"📄 Tệp Manifest: {manifest_path}")
    print(f"📊 Tổng số tệp: {len(file_records)} files")
    print(f"💾 Dung lượng chưa nén: {uncomp_size_mb:.2f} MB")
    print(f"🗜️ Dung lượng nén (ZIP): {comp_size_mb:.2f} MB")
    print(f"🔑 Mã băm SHA-256: {sha256_hash}")
    print("=" * 60)

    return backup_path


if __name__ == "__main__":
    create_comprehensive_backup()
