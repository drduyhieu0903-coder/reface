import os
import sys
import time
import urllib.request
import webbrowser
import subprocess
from pathlib import Path

PORT = 8501
URL = f"http://localhost:{PORT}"
HEALTH_URL = f"{URL}/_stcore/health"
APP_DIR = Path(__file__).resolve().parent

def is_server_running():
    try:
        req = urllib.request.Request(HEALTH_URL, headers={'User-Agent': 'ArUco-Launcher'})
        with urllib.request.urlopen(req, timeout=1.0) as resp:
            return resp.status == 200
    except Exception:
        try:
            req = urllib.request.Request(URL, headers={'User-Agent': 'ArUco-Launcher'})
            with urllib.request.urlopen(req, timeout=1.0) as resp:
                return resp.status in (200, 403, 404)
        except Exception:
            return False

def launch():
    # If already running, focus browser tab
    if is_server_running():
        webbrowser.open(URL)
        return

    # Use pythonw to prevent black cmd console window
    py_exe = sys.executable
    if py_exe.lower().endswith("python.exe"):
        pyw_candidate = py_exe[:-10] + "pythonw.exe"
        if os.path.exists(pyw_candidate):
            py_exe = pyw_candidate
        else:
            py_exe = "pythonw"
    elif not py_exe.lower().endswith("pythonw.exe"):
        py_exe = "pythonw"

    creationflags = 0x08000000 | 0x00000008  # CREATE_NO_WINDOW | DETACHED_PROCESS

    cmd = [
        py_exe,
        "-m", "streamlit", "run", "app.py",
        f"--server.port={PORT}",
        "--server.headless=true",
        "--server.maxUploadSize=4096",
        "--browser.gatherUsageStats=false"
    ]

    subprocess.Popen(
        cmd,
        cwd=str(APP_DIR),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        stdin=subprocess.DEVNULL,
        creationflags=creationflags,
        close_fds=True
    )

    # Poll server health until ready, then open browser
    start_time = time.time()
    opened = False
    while time.time() - start_time < 12:
        time.sleep(0.4)
        if is_server_running():
            webbrowser.open(URL)
            opened = True
            break

    if not opened:
        webbrowser.open(URL)

if __name__ == "__main__":
    launch()
