"""
Update app.py across all 3 editions to pass camera_poses and camera_matrix to compute_dual_scale_factor_from_pdf_standards.
"""

from pathlib import Path

def update_apps(repo_root: Path):
    editions = ["aruco_face_3d_cpu", "aruco_face_3d_gpu", "aruco_face_3d_en"]
    for ed in editions:
        app_file = repo_root / ed / "app.py"
        if not app_file.exists():
            continue

        with open(app_file, "r", encoding="utf-8") as f:
            content = f.read()

        is_crlf = "\r\n" in content
        c_work = content.replace("\r\n", "\n")

        old_block = """                    landmarks_3d=sfm_res.get("base_landmarks_478"),
                    landmarks_2d=sfm_res.get("best_meta", {}).get("lms_2d") if sfm_res.get("best_meta") else None,
                )"""

        new_block = """                    landmarks_3d=sfm_res.get("base_landmarks_478"),
                    landmarks_2d=sfm_res.get("best_meta", {}).get("lms_2d") if sfm_res.get("best_meta") else None,
                    camera_poses=sfm_res.get("camera_poses"),
                    camera_matrix=calib_k,
                )"""

        if old_block in c_work:
            c_work = c_work.replace(old_block, new_block, 1)
            if is_crlf:
                c_work = c_work.replace("\n", "\r\n")
            with open(app_file, "w", encoding="utf-8") as f:
                f.write(c_work)
            print(f"[{ed}] Successfully updated app.py with camera_poses and camera_matrix.")
        else:
            if "camera_poses=sfm_res.get(\"camera_poses\")" in c_work:
                print(f"[{ed}] Already updated.")
            else:
                print(f"[{ed}] Target block not found in app.py.")

    # Also update run_cpu_pipeline.py
    run_file = repo_root / "aruco_face_3d_cpu" / "run_cpu_pipeline.py"
    if run_file.exists():
        with open(run_file, "r", encoding="utf-8") as f:
            r_content = f.read()
        is_crlf = "\r\n" in r_content
        r_work = r_content.replace("\r\n", "\n")
        old_r_block = """        landmarks_3d=sfm_res.get("base_landmarks_478"),
        landmarks_2d=sfm_res.get("best_meta", {}).get("lms_2d") if sfm_res.get("best_meta") else None,
    )"""
        new_r_block = """        landmarks_3d=sfm_res.get("base_landmarks_478"),
        landmarks_2d=sfm_res.get("best_meta", {}).get("lms_2d") if sfm_res.get("best_meta") else None,
        camera_poses=sfm_res.get("camera_poses"),
        camera_matrix=calib_k if 'calib_k' in locals() else None,
    )"""
        if old_r_block in r_work:
            r_work = r_work.replace(old_r_block, new_r_block, 1)
            if is_crlf:
                r_work = r_work.replace("\n", "\r\n")
            with open(run_file, "w", encoding="utf-8") as f:
                f.write(r_work)
            print("[run_cpu_pipeline.py] Successfully updated.")


if __name__ == "__main__":
    update_apps(Path(r"d:\Desktop\ar uco"))
