"""
Add defensive try-except and module reload fallback to app.py in all 3 editions.
"""

from pathlib import Path
import re

def update_defensive_calls(repo_root: Path):
    editions = ["aruco_face_3d_cpu", "aruco_face_3d_gpu", "aruco_face_3d_en"]
    pattern = re.compile(
        r'(\s+)dual_scale_info = compute_dual_scale_factor_from_pdf_standards\(\n'
        r'(.*?'
        r'camera_matrix=calib_k,\n'
        r'\s+\))',
        re.DOTALL
    )

    for ed in editions:
        app_file = repo_root / ed / "app.py"
        if not app_file.exists():
            continue

        with open(app_file, "r", encoding="utf-8") as f:
            content = f.read()

        is_crlf = "\r\n" in content
        c_work = content.replace("\r\n", "\n")

        m = pattern.search(c_work)
        if not m:
            print(f"[{ed}] Pattern not found.")
            continue

        indent = m.group(1)
        inner_call = m.group(2)

        defensive_replacement = f"""{indent}try:
{indent}    dual_scale_info = compute_dual_scale_factor_from_pdf_standards(
{inner_call}
{indent}except TypeError as e_call:
{indent}    # In case of hot-reload caching in long-running Streamlit processes
{indent}    import importlib
{indent}    try:
{indent}        import pipeline.module6_calibration
{indent}        importlib.reload(pipeline.module6_calibration)
{indent}        dual_scale_info = pipeline.module6_calibration.compute_dual_scale_factor_from_pdf_standards(
{inner_call}
{indent}    except Exception:
{indent}        dual_scale_info = compute_dual_scale_factor_from_pdf_standards(
{inner_call.replace('camera_poses=sfm_res.get("camera_poses"),', '').replace('camera_matrix=calib_k,', '')}"""

        c_work = c_work[:m.start()] + defensive_replacement + c_work[m.end():]

        if is_crlf:
            c_work = c_work.replace("\n", "\r\n")

        with open(app_file, "w", encoding="utf-8") as f:
            f.write(c_work)
        print(f"[{ed}] Successfully wrapped call with defensive reload & fallback in app.py")


if __name__ == "__main__":
    update_defensive_calls(Path(r"d:\Desktop\ar uco"))
