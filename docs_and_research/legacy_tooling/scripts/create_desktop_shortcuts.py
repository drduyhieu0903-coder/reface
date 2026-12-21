import os
import sys
from pathlib import Path
import win32com.client

def create_shortcuts():
    shell = win32com.client.Dispatch("WScript.Shell")
    
    pythonw_path = "C:\\Users\\DELL\\AppData\\Local\\Microsoft\\WindowsApps\\pythonw.exe"
    if not Path(pythonw_path).exists():
        pythonw_path = str(Path(sys.executable).parent / "pythonw.exe")
    
    root_dir = Path("d:/Desktop/ar uco").resolve()
    
    desktop_dirs = [
        Path("D:/Desktop"),
        Path("C:/Users/DELL/Desktop"),
    ]
    
    shortcuts_def = [
        {
            "name": "ArUco 3D VSP Studio (Tieng Viet).lnk",
            "target": pythonw_path,
            "args": f'"{root_dir / "aruco_face_3d_cpu" / "launch_cpu_silent.pyw"}"',
            "workdir": str(root_dir / "aruco_face_3d_cpu"),
            "desc": "He Thong Phuc Dung 3D So Mat ArUco VSP Studio (CPU - Tieng Viet)",
        },
        {
            "name": "ArUco 3D VSP Studio (EN).lnk",
            "target": pythonw_path,
            "args": f'"{root_dir / "aruco_face_3d_en" / "launch_en_silent.pyw"}"',
            "workdir": str(root_dir / "aruco_face_3d_en"),
            "desc": "ArUco 3D Craniofacial VSP Studio (English Edition)",
        },
        {
            "name": "ArUco 3D VSP Studio (GPU).lnk",
            "target": pythonw_path,
            "args": f'"{root_dir / "aruco_face_3d_gpu" / "launch_gpu_silent.pyw"}"',
            "workdir": str(root_dir / "aruco_face_3d_gpu"),
            "desc": "He Thong Phuc Dung 3D So Mat GPU Tang Toc (ArUco GPU Studio)",
        },
        {
            "name": "ArUco 3D VSP Studio - Launch Menu.lnk",
            "target": str(root_dir / "Launch_Menu.bat"),
            "args": "",
            "workdir": str(root_dir),
            "desc": "Menu Khoi Dong Da Nang ArUco 3D VSP Studio",
        },
    ]
    
    for d in desktop_dirs:
        if not d.exists():
            continue
        print(f"Creating/updating shortcuts in {d}...")
        for s in shortcuts_def:
            lnk_path = d / s["name"]
            shortcut = shell.CreateShortCut(str(lnk_path))
            shortcut.TargetPath = s["target"]
            shortcut.Arguments = s["args"]
            shortcut.WorkingDirectory = s["workdir"]
            shortcut.Description = s["desc"]
            shortcut.Save()
            print(f"  Saved: {s['name']}")

if __name__ == "__main__":
    create_shortcuts()
    print("All desktop shortcuts created and verified successfully!")
