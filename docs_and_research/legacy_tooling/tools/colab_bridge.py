"""
Colab SSH Bridge Tool
Manage SSH connection, sync source code and execute commands on Google Colab from Antigravity.
"""

import sys
import os
import subprocess
import argparse
from pathlib import Path

# Force utf-8 output encoding on Windows console
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

TOOLS_DIR = Path(__file__).resolve().parent
WORKSPACE_DIR = TOOLS_DIR.parent
GPU_SOURCE_DIR = WORKSPACE_DIR / "aruco_face_3d_gpu"
CLOUDFLARED_EXE = TOOLS_DIR / "cloudflared.exe"
SSH_KEY_FILE = Path.home() / ".ssh" / "id_colab"
SSH_CONFIG_FILE = Path.home() / ".ssh" / "config"

REMOTE_DIR = "/content/aruco_gpu"

def update_ssh_config(hostname: str):
    SSH_CONFIG_FILE.parent.mkdir(parents=True, exist_ok=True)
    clean_host = hostname.strip().replace("ssh ", "").replace("root@", "")
    
    block = f"""# BEGIN COLAB SSH CONFIG
Host colab
    HostName {clean_host}
    User root
    IdentityFile "{str(SSH_KEY_FILE).replace(chr(92), '/')}"
    StrictHostKeyChecking no
    UserKnownHostsFile /dev/null
    ServerAliveInterval 30
    ServerAliveCountMax 5
    ProxyCommand "{str(CLOUDFLARED_EXE).replace(chr(92), '/')}" access tcp --hostname %h
# END COLAB SSH CONFIG
"""
    current_content = ""
    if SSH_CONFIG_FILE.exists():
        current_content = SSH_CONFIG_FILE.read_text(encoding="utf-8")
        
    if "# BEGIN COLAB SSH CONFIG" in current_content:
        import re
        current_content = re.sub(r'# BEGIN COLAB SSH CONFIG.*?# END COLAB SSH CONFIG\n?', '', current_content, flags=re.DOTALL)
        
    new_content = current_content.strip() + "\n\n" + block
    SSH_CONFIG_FILE.write_text(new_content.strip() + "\n", encoding="utf-8")
    print(f"[OK] Saved SSH configuration to {SSH_CONFIG_FILE}")
    print(f"     Host alias: colab -> {clean_host}")

def test_connection():
    print("[...] Connecting to Google Colab over Cloudflare Tunnel...")
    cmd = ["ssh", "-o", "ConnectTimeout=15", "colab", "nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader && colmap help | head -n 2"]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode == 0:
        print("[SUCCESS] Connected to Google Colab GPU!")
        print("--- Remote GPU & COLMAP Info ---")
        print(res.stdout.strip())
        print("--------------------------------")
        return True
    else:
        print(f"[FAILED] Could not connect. Exit code: {res.returncode}")
        if res.stderr:
            print(f"Error details: {res.stderr.strip()}")
        return False

def sync_code():
    print(f"[...] Syncing from {GPU_SOURCE_DIR} to Colab:{REMOTE_DIR}...")
    
    subprocess.run(["ssh", "colab", f"mkdir -p {REMOTE_DIR}"], check=True)
    
    exclude_patterns = {".git", "__pycache__", ".ipynb_checkpoints", ".env", "output", "temp", "cache", "runs"}
    
    files_to_sync = []
    for root, dirs, files in os.walk(GPU_SOURCE_DIR):
        dirs[:] = [d for d in dirs if d not in exclude_patterns]
        for f in files:
            if f.endswith((".pyc", ".log", ".tmp")):
                continue
            full_path = Path(root) / f
            rel_path = full_path.relative_to(GPU_SOURCE_DIR)
            files_to_sync.append(rel_path)
            
    print(f"[...] Found {len(files_to_sync)} files to transfer.")
    
    import tarfile
    import io
    
    tar_stream = io.BytesIO()
    with tarfile.open(fileobj=tar_stream, mode="w:gz") as tar:
        for rel_p in files_to_sync:
            full_p = GPU_SOURCE_DIR / rel_p
            tar.add(full_p, arcname=str(rel_p).replace("\\", "/"))
            
    tar_bytes = tar_stream.getvalue()
    print(f"[...] Archive size: {len(tar_bytes) / 1024:.1f} KB. Streaming directly through SSH...")
    
    proc = subprocess.Popen(
        ["ssh", "colab", f"tar -xzf - -C {REMOTE_DIR}"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE
    )
    stdout, stderr = proc.communicate(input=tar_bytes)
    
    if proc.returncode == 0:
        print(f"[SUCCESS] Code synced successfully to Colab at {REMOTE_DIR}!")
        return True
    else:
        print(f"[ERROR] Sync failed: {stderr.decode('utf-8', errors='ignore')}")
        return False

def remote_exec(command: str):
    print(f"[Colab Exec] >> {command}")
    cmd = ["ssh", "colab", command]
    subprocess.run(cmd)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Colab SSH Bridge Tool")
    subparsers = parser.add_subparsers(dest="action")
    
    connect_parser = subparsers.add_parser("connect", help="Configure hostname and test connection")
    connect_parser.add_argument("hostname", help="Hostname from Colab (e.g. xxx.trycloudflare.com)")
    
    subparsers.add_parser("test", help="Test current connection")
    subparsers.add_parser("sync", help="Sync local code to Colab")
    
    exec_parser = subparsers.add_parser("run", help="Run command on Colab")
    exec_parser.add_argument("cmd", help="Command string to execute")
    
    args = parser.parse_args()
    
    if args.action == "connect":
        update_ssh_config(args.hostname)
        test_connection()
    elif args.action == "test":
        test_connection()
    elif args.action == "sync":
        sync_code()
    elif args.action == "run":
        remote_exec(args.cmd)
    else:
        parser.print_help()
