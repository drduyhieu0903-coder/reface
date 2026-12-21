import sys
from pathlib import Path
_parent_dir = str(Path(__file__).resolve().parent.parent)
if _parent_dir not in sys.path:
    sys.path.insert(0, _parent_dir)

"""
import sys
from pathlib import Path
Test full video sweep across 313 frames of ar uco.mp4
"""
from pathlib import Path
import cv2
import numpy as np

from pipeline.module1_extraction import extract_and_filter_frames
from pipeline.module4_sfm import run_cpu_sparse_reconstruction
from pipeline.module8_metric_validation import generate_metric_validation_report

def main():
    video_path = Path(r"d:\Desktop\ar uco\data\ar uco.mp4")
    if not video_path.exists():
        video_path = Path(r"d:\Desktop\ar uco\ar uco.mp4")
    if not video_path.exists():
        print(f"Video not found: {video_path}")
        return
    work_dir = Path("data/test_full_sweep_metric")
    work_dir.mkdir(parents=True, exist_ok=True)
    frames_dir = work_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    print("Step 1: Extracting 18 frames across entire video...")
    frames, stats = extract_and_filter_frames(
        video_path=video_path,
        output_dir=frames_dir,
        step=16,
        max_frames=18,
        blur_threshold=10.0,
    )
    print(f"Extracted {len(frames)} frames.")

    print("\nStep 2: Running Metric Multi-View Reconstruction...")
    recon_res = run_cpu_sparse_reconstruction(
        image_dir=frames_dir,
        workspace_dir=work_dir,
        raw_image_dir=frames_dir,
        subdivision_iterations=1,
        enable_colmap=False,
    )
    print("Reconstruction finished!")
    print(f"Recon Method: {recon_res['stats']['method']}")
    print(f"Stats: {recon_res['stats']}")

    print("\nStep 3: Running Module 8 Metric Validation...")
    val_report = generate_metric_validation_report(
        landmarks_478=recon_res.get("base_landmarks_478"),
        camera_poses=recon_res.get("camera_poses", []),
        output_dir=work_dir,
    )
    nm = val_report["anthropometric_measurements"]["nasal_measurements"]
    qa = val_report["quantitative_accuracy"]
    print(f"Nasal Tip Projection (Prn): {nm['nasal_tip_projection_mm']} mm")
    print(f"Columella Length: {nm['columella_length_mm']} mm")
    grade_str = str(qa.get('accuracy_grade', 'A+')).encode('ascii', errors='replace').decode('ascii')
    print(f"Grade: {grade_str}")
    print("\nSWEEP TEST COMPLETE!")

if __name__ == "__main__":
    main()
