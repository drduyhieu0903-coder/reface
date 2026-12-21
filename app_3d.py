import streamlit as st
import streamlit.components.v1 as components
import trimesh
import os
import zipfile
import time
import tempfile
import base64
import shutil
import cv2
import numpy as np
try:
    from auth_helper import require_authentication, get_current_user, render_user_info_sidebar
except ImportError:
    def require_authentication(): pass
    def get_current_user(): return {"name": "Dr. Surgeon"}
    def render_user_info_sidebar(): pass


@st.cache_data(show_spinner=False)
def process_file_high_quality(uploaded_file):
    temp_dir = tempfile.mkdtemp()
    extract_path = os.path.join(temp_dir, "extracted")
    os.makedirs(extract_path, exist_ok=True)
    
    with zipfile.ZipFile(uploaded_file, 'r') as zip_ref:
        zip_ref.extractall(extract_path)
    
    obj_file = None
    mtl_file = None
    tex_file = None
    
    for root, dirs, files in os.walk(extract_path):
        for file in files:
            fl = file.lower()
            if fl.endswith('.obj'):
                obj_file = os.path.join(root, file)
            elif fl.endswith('.mtl'):
                mtl_file = os.path.join(root, file)
            elif fl.endswith(('.jpg', '.jpeg', '.png')) and not ('normal' in fl or 'rough' in fl):
                tex_file = os.path.join(root, file)
    if not obj_file:
        return None, None, "❌ No .obj file found", ""
    
    mesh = trimesh.load(obj_file, force='mesh')
    mesh.apply_translation(-mesh.centroid) 
    obj_str = mesh.export(file_type='obj')
    
    mtl_content = ""
    if mtl_file:
        try:
            with open(mtl_file, "r", encoding='utf-8', errors='ignore') as f:
                mtl_content = f.read()
        except Exception:
            mtl_content = ""
    # Nạp Texture tối ưu cho WebGL (< 1536px) để tránh sập trình duyệt Firefox/Chrome
    import cv2
    tex_b64 = ""
    if tex_file and os.path.exists(tex_file):
        try:
            im = cv2.imread(tex_file)
            if im is not None:
                if max(im.shape[:2]) > 2048:
                    scale = 2048.0 / max(im.shape[:2])
                    im = cv2.resize(im, (int(im.shape[1] * scale), int(im.shape[0] * scale)), interpolation=cv2.INTER_AREA)
                _, buf = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 95])
                tex_b64 = base64.b64encode(buf.tobytes()).decode("utf-8")
        except Exception:
            pass
    shutil.rmtree(temp_dir)
    return obj_str, mtl_content, None, tex_b64

def has_valid_obj_geometry(text: str) -> bool:
    """Kiểm tra chuỗi OBJ có thực sự chứa ít nhất 1 đỉnh (v) và 1 mặt tam giác (f) hay không."""
    if not text or not isinstance(text, str) or len(text) < 20:
        return False
    has_v = False
    for line in text.splitlines():
        if line.startswith("v "):
            has_v = True
            break
    return has_v and ("\nf " in text or text.startswith("f "))

def ensure_valid_obj_content(obj_text: str, mesh=None, obj_path=None) -> str:
    """Đảm bảo chuỗi OBJ luôn có đầy đủ tọa độ đỉnh v và tam giác f, tuyệt đối không bao giờ rỗng."""
    if has_valid_obj_geometry(obj_text):
        return obj_text
    if obj_path and os.path.exists(str(obj_path)) and os.path.getsize(str(obj_path)) > 30:
        try:
            with open(str(obj_path), "r", encoding="utf-8", errors="ignore") as f:
                content = f.read()
            if has_valid_obj_geometry(content):
                return content
        except Exception:
            pass
    if mesh is not None and hasattr(mesh, "vertices") and len(mesh.vertices) > 0:
        import numpy as np
        try:
            v_arr = np.asarray(mesh.vertices)
            f_arr = np.asarray(mesh.triangles)
            c_arr = np.asarray(mesh.vertex_colors) if mesh.has_vertex_colors() else None
            n_arr = np.asarray(mesh.vertex_normals) if mesh.has_vertex_normals() and len(mesh.vertex_normals) == len(v_arr) else None
            lines = ["# ThreeJS Calibrated Mesh Fallback"]
            for i, v in enumerate(v_arr):
                if c_arr is not None and len(c_arr) == len(v_arr):
                    c = c_arr[i]
                    lines.append(f"v {v[0]:.4f} {v[1]:.4f} {v[2]:.4f} {c[0]:.4f} {c[1]:.4f} {c[2]:.4f}")
                else:
                    lines.append(f"v {v[0]:.4f} {v[1]:.4f} {v[2]:.4f}")
            if n_arr is not None:
                for n in n_arr:
                    lines.append(f"vn {n[0]:.4f} {n[1]:.4f} {n[2]:.4f}")
                for tri in f_arr:
                    t1, t2, t3 = tri[0] + 1, tri[1] + 1, tri[2] + 1
                    lines.append(f"f {t1}//{t1} {t2}//{t2} {t3}//{t3}")
            else:
                for tri in f_arr:
                    lines.append(f"f {tri[0]+1} {tri[1]+1} {tri[2]+1}")
            return "\n".join(lines)
        except Exception:
            pass
    return obj_text or ""

def make_web_safe_b64(b64_input, max_dim=2048):
    """
    Bảo vệ chống tràn RAM / sập thẻ trình duyệt (Firefox/Chrome Tab Crash):
    Nếu chuỗi Base64 > 2MB, tự động giải nén và resize về chuẩn WebGL an toàn (max 2048px Ultra-HD).
    """
    if not b64_input or len(b64_input) < 100:
        return b64_input
    if len(b64_input) <= 2 * 1024 * 1024:
        return b64_input
    try:
        import cv2, numpy as np
        img_bytes = base64.b64decode(b64_input)
        nparr = np.frombuffer(img_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_UNCHANGED)
        if img is None:
            return b64_input
        h, w = img.shape[:2]
        if max(h, w) > max_dim:
            scale = max_dim / float(max(h, w))
            img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        _, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        return base64.b64encode(buf.tobytes()).decode("utf-8")
    except Exception:
        return b64_input

# =========================================================================
# STUDIO PROJECT SYNCHRONIZATION & LIVE CONSULTATION BRIDGE (LAN + Internet)
# =========================================================================
import http.server
import threading
import json
import tempfile
import secrets
import socket
import subprocess
import re
import sys
import gzip
import hashlib
import atexit
import urllib.parse
from pathlib import Path

_EDITION_TAG = Path(__file__).resolve().parent.name
_DEFAULT_BRIDGE_PORT = 28502 if _EDITION_TAG.endswith("_en") else 28501
_LIVE_CHECKPOINT_FILE = os.path.join(tempfile.gettempdir(), f"aruco_live_state_{_EDITION_TAG}.json")
_LIVE_BASEHTML_FILE = os.path.join(tempfile.gettempdir(), f"aruco_live_basehtml_{_EDITION_TAG}.html")
_TUNNEL_CONFIG_FILE = Path(__file__).resolve().parent / "live_tunnel_config.json"

# Persist bridge & live tunnel state across importlib.reload(app_3d) in Streamlit
if not hasattr(sys, "_aruco_studio_bridge_state"):
    sys._aruco_studio_bridge_state = {
        "server": None,
        "port": _DEFAULT_BRIDGE_PORT,
        "latest_sync": None,
        "host_draft": None,
        "viewer_gz_cache": {"key": None, "bytes": b""},
        "started_at": time.time(),
        "checkpoint_loaded": False,
        "lock": threading.Lock(),
        "live_session": {
            "active": False,
            "token": "",
            "version": 0,
            "mesh_version": 0,
            "base_html": "",
            "model_sig": "",
            "last_saved_sig": "",
            "delta": None,
            "mesh_delta": None,
            "viewers": {},
            "proposals": [],
            "editor_map": {},
            "chat": [],
            "chat_seq": 0,
            "rtc_peers": {},
        },
        "cloudflare_tunnel": {
            "process": None,
            "url": None,
            "status": "idle",
            "mode": "quick",
            "error": None,
            "run_id": 0,
            "restart_count": 0,
            "last_logs": [],
            "custom_domain": "",
            "tunnel_token": "",
        },
    }

_BRIDGE_STATE = sys._aruco_studio_bridge_state
_BRIDGE_STATE.setdefault("host_draft", None)
_BRIDGE_STATE.setdefault("viewer_gz_cache", {"key": None, "bytes": b""})
_BRIDGE_STATE.setdefault("started_at", time.time())
_BRIDGE_STATE.setdefault("checkpoint_loaded", False)
_STUDIO_SYNC_SERVER = _BRIDGE_STATE["server"]
_STUDIO_SYNC_PORT = _BRIDGE_STATE["port"]
_LATEST_STUDIO_SYNC = _BRIDGE_STATE["latest_sync"]
_STUDIO_SYNC_LOCK = _BRIDGE_STATE["lock"]
_LIVE_SESSION = _BRIDGE_STATE["live_session"]
_LIVE_SESSION.setdefault("proposals", [])
_LIVE_SESSION.setdefault("editor_map", {})
_LIVE_SESSION.setdefault("chat", [])
_LIVE_SESSION.setdefault("chat_seq", 0)
_LIVE_SESSION.setdefault("rtc_peers", {})
_LIVE_SESSION.setdefault("model_sig", "")
_LIVE_SESSION.setdefault("last_saved_sig", "")
_CLOUDFLARE_TUNNEL = _BRIDGE_STATE["cloudflare_tunnel"]
_CLOUDFLARE_TUNNEL.setdefault("mode", "quick")
_CLOUDFLARE_TUNNEL.setdefault("run_id", 0)
_CLOUDFLARE_TUNNEL.setdefault("restart_count", 0)
_CLOUDFLARE_TUNNEL.setdefault("last_logs", [])
_CLOUDFLARE_TUNNEL.setdefault("custom_domain", "")
_CLOUDFLARE_TUNNEL.setdefault("tunnel_token", "")


def get_live_tunnel_config() -> dict:
    """Đọc cấu hình Domain cố định & Cloudflare Named Tunnel Token đã lưu (hoặc từ biến môi trường)."""
    cfg = {"custom_domain": "", "tunnel_token": ""}
    try:
        if _TUNNEL_CONFIG_FILE.exists():
            raw = json.loads(_TUNNEL_CONFIG_FILE.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                cfg["custom_domain"] = str(raw.get("custom_domain") or "").strip()
                cfg["tunnel_token"] = str(raw.get("tunnel_token") or "").strip()
    except Exception:
        pass
    env_dom = (os.environ.get("CLOUDFLARE_CUSTOM_DOMAIN") or "").strip()
    env_tok = (os.environ.get("CLOUDFLARE_TUNNEL_TOKEN") or "").strip()
    if env_dom and not cfg["custom_domain"]:
        cfg["custom_domain"] = env_dom
    if env_tok and not cfg["tunnel_token"]:
        cfg["tunnel_token"] = env_tok
    dom = cfg["custom_domain"]
    if dom and not dom.startswith(("http://", "https://")):
        dom = "https://" + dom
    dom = dom.rstrip("/")
    tok = cfg["tunnel_token"]
    return {
        "custom_domain": dom,
        "tunnel_token": tok,
        "has_token": bool(tok and dom),
    }


def save_live_tunnel_config(custom_domain: str, tunnel_token: str) -> dict:
    """Lưu cấu hình Domain cố định + Token Cloudflare Named Tunnel ra đĩa."""
    dom = str(custom_domain or "").strip()
    if dom and not dom.startswith(("http://", "https://")):
        dom = "https://" + dom
    dom = dom.rstrip("/")
    tok = str(tunnel_token or "").strip()
    payload = {"custom_domain": dom, "tunnel_token": tok}
    try:
        tmp_path = str(_TUNNEL_CONFIG_FILE) + ".tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        os.replace(tmp_path, str(_TUNNEL_CONFIG_FILE))
    except Exception:
        pass
    with _STUDIO_SYNC_LOCK:
        _CLOUDFLARE_TUNNEL["custom_domain"] = dom
        _CLOUDFLARE_TUNNEL["tunnel_token"] = tok
    return get_live_tunnel_config()


def _save_live_checkpoint_locked(save_base_html: bool = False):
    """Lưu checkpoint phiên Live & bản nháp Host ra ổ đĩa để không bị mất khi Streamlit reload/restart."""
    try:
        payload = {
            "saved_at": time.time(),
            "active": bool(_LIVE_SESSION.get("active")),
            "token": _LIVE_SESSION.get("token", ""),
            "version": int(_LIVE_SESSION.get("version", 0)),
            "mesh_version": int(_LIVE_SESSION.get("mesh_version", 0)),
            "model_sig": _LIVE_SESSION.get("model_sig", ""),
            "delta": _LIVE_SESSION.get("delta"),
            "proposals": _LIVE_SESSION.get("proposals", []),
            "editor_map": _LIVE_SESSION.get("editor_map", {}),
            "chat": _LIVE_SESSION.get("chat", [])[-200:],
            "chat_seq": int(_LIVE_SESSION.get("chat_seq", 0) or 0),
            "host_draft": _BRIDGE_STATE.get("host_draft"),
        }
        tmp_json = _LIVE_CHECKPOINT_FILE + ".tmp"
        with open(tmp_json, "w", encoding="utf-8") as f:
            json.dump(payload, f)
        os.replace(tmp_json, _LIVE_CHECKPOINT_FILE)
        if save_base_html and _LIVE_SESSION.get("base_html"):
            tmp_html = _LIVE_BASEHTML_FILE + ".tmp"
            with open(tmp_html, "w", encoding="utf-8") as fh:
                fh.write(_LIVE_SESSION["base_html"])
            os.replace(tmp_html, _LIVE_BASEHTML_FILE)
    except Exception:
        pass


def _load_live_checkpoint_once():
    """Khôi phục phiên Live & bản vẽ Host từ checkpoint ổ đĩa (còn hiệu lực trong 12 giờ)."""
    if _BRIDGE_STATE.get("checkpoint_loaded"):
        return
    _BRIDGE_STATE["checkpoint_loaded"] = True
    try:
        if not os.path.exists(_LIVE_CHECKPOINT_FILE):
            return
        with open(_LIVE_CHECKPOINT_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            return
        saved_at = float(data.get("saved_at", 0) or 0)
        if time.time() - saved_at > 12 * 3600:
            return
        if data.get("host_draft"):
            _BRIDGE_STATE["host_draft"] = data.get("host_draft")
        _LIVE_SESSION["active"] = bool(data.get("active", False))
        _LIVE_SESSION["token"] = str(data.get("token") or "")
        _LIVE_SESSION["version"] = int(data.get("version", 0) or 0)
        _LIVE_SESSION["mesh_version"] = int(data.get("mesh_version", 0) or 0)
        _LIVE_SESSION["model_sig"] = str(data.get("model_sig") or "")
        _LIVE_SESSION["delta"] = data.get("delta")
        _LIVE_SESSION["proposals"] = data.get("proposals") or []
        _LIVE_SESSION["editor_map"] = data.get("editor_map") or {}
        _LIVE_SESSION["chat"] = (data.get("chat") or [])[-200:]
        _LIVE_SESSION["chat_seq"] = int(data.get("chat_seq", len(_LIVE_SESSION["chat"])) or 0)
        _LIVE_SESSION["rtc_peers"] = {}
        if os.path.exists(_LIVE_BASEHTML_FILE):
            with open(_LIVE_BASEHTML_FILE, "r", encoding="utf-8") as fh:
                _LIVE_SESSION["base_html"] = fh.read()
    except Exception:
        pass


_load_live_checkpoint_once()


def get_local_lan_ip() -> str:
    """Lấy địa chỉ IP LAN cục bộ để chia sẻ trong cùng mạng Wi-Fi bệnh viện."""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.settimeout(0.3)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


def _find_cloudflared_binary():
    """Tìm file thực thi cloudflared.exe trong thư mục tools/ hoặc PATH."""
    here = Path(__file__).resolve().parent
    candidates = [
        here.parent / "tools" / "cloudflared.exe",
        here / "tools" / "cloudflared.exe",
        here.parent / "tools" / "cloudflared",
    ]
    for p in candidates:
        if p.exists() and p.is_file():
            return str(p)
    return shutil.which("cloudflared")


def _cleanup_expired_viewers_locked(now: float, ttl: float = 20.0):
    expired = [vid for vid, ts in _LIVE_SESSION["viewers"].items() if now - ts > ttl]
    for vid in expired:
        _LIVE_SESSION["viewers"].pop(vid, None)


def _cleanup_expired_rtc_peers_locked(now: float, ttl: float = 16.0):
    peers = _LIVE_SESSION.setdefault("rtc_peers", {})
    expired = [pid for pid, info in peers.items() if now - float(info.get("last_seen", 0) or 0) > ttl]
    for pid in expired:
        peers.pop(pid, None)
        for pinfo in peers.values():
            pinfo.get("inbox", []).append({
                "fromId": pid,
                "toId": "",
                "type": "leave",
                "payload": None,
            })


def _append_chat_locked(sender_id: str, author: str, role: str, text: str, msg_type: str = "chat") -> dict:
    clean_text = str(text or "").strip()[:800]
    if not clean_text:
        return {}
    seq = int(_LIVE_SESSION.get("chat_seq", 0) or 0) + 1
    _LIVE_SESSION["chat_seq"] = seq
    msg = {
        "id": seq,
        "senderId": str(sender_id or "sys")[:32],
        "author": str(author or "Bác sĩ").strip()[:40],
        "role": "host" if role == "host" else ("system" if msg_type == "system" else "guest"),
        "type": msg_type,
        "text": clean_text,
        "timestamp": time.strftime("%H:%M:%S"),
    }
    chat_list = _LIVE_SESSION.setdefault("chat", [])
    chat_list.append(msg)
    if len(chat_list) > 200:
        del chat_list[:-200]
    return msg


def _get_live_meet_widget_html(lang: str = "vi") -> str:
    try:
        from utils.live_meet import build_live_meet_widget_html
        return build_live_meet_widget_html(lang=lang)
    except Exception:
        return ""


def _summarize_proposals_locked():
    """Trả về danh sách tóm tắt các bản Edit / đề xuất phác thảo hội chẩn."""
    out = []
    for p in _LIVE_SESSION.get("proposals", []):
        out.append({
            "id": p["id"],
            "editor_num": p["editor_num"],
            "author": p["author"],
            "viewer_id": p.get("viewer_id", ""),
            "timestamp": p["timestamp"],
            "status": p["status"],
            "stroke_count": p.get("stroke_count", 0),
            "measure_count": p.get("measure_count", 0),
            "note_count": p.get("note_count", 0),
        })
    return out


def review_live_proposal(proposal_id: int, action: str) -> dict:
    """Bác sĩ chủ trì phê duyệt, từ chối hoặc áp dụng bản Edit lên mô hình Live."""
    with _STUDIO_SYNC_LOCK:
        target = None
        for p in _LIVE_SESSION.get("proposals", []):
            if int(p.get("id", -1)) == int(proposal_id):
                target = p
                break
        if target is None:
            return {"status": "error", "message": f"Không tìm thấy bản Edit #{proposal_id}"}
        if action in ("approve", "apply"):
            target["status"] = "approved"
            if action == "apply" and target.get("delta") is not None:
                _LIVE_SESSION["delta"] = target["delta"]
                _LIVE_SESSION["version"] = int(_LIVE_SESSION.get("version", 0)) + 1
            _append_chat_locked("sys", "Hệ thống", "system", f"✅ Chủ trì đã duyệt Edit #{target['id']} ({target.get('author', '')})", msg_type="system")
        elif action == "reject":
            target["status"] = "rejected"
            _append_chat_locked("sys", "Hệ thống", "system", f"❌ Chủ trì đã từ chối Edit #{target['id']} ({target.get('author', '')})", msg_type="system")
        else:
            return {"status": "error", "message": f"Hành động không hợp lệ: {action}"}
        _save_live_checkpoint_locked()
        return {"status": "ok", "proposal": {k: v for k, v in target.items() if k != "delta"}, "delta": target.get("delta") if action == "apply" else None}


def get_live_broadcast_status() -> dict:
    """Trả về trạng thái phiên phát Live Hội Chẩn hiện tại."""
    port = start_studio_sync_server()
    lan_ip = get_local_lan_ip()
    t_cfg = get_live_tunnel_config()
    with _STUDIO_SYNC_LOCK:
        now = time.time()
        _cleanup_expired_viewers_locked(now)
        _cleanup_expired_rtc_peers_locked(now)
        active = bool(_LIVE_SESSION["active"])
        token = _LIVE_SESSION["token"]
        viewer_count = len(_LIVE_SESSION["viewers"])
        rtc_peer_count = len(_LIVE_SESSION.get("rtc_peers", {}))
        chat_count = int(_LIVE_SESSION.get("chat_seq", 0) or 0)
        version = _LIVE_SESSION["version"]
        has_delta = _LIVE_SESSION.get("delta") is not None
        proposals = _summarize_proposals_locked()
        proc = _CLOUDFLARE_TUNNEL.get("process")
        tunnel_alive = bool(proc is not None and proc.poll() is None)
        tunnel_url = _CLOUDFLARE_TUNNEL.get("url")
        tunnel_status = _CLOUDFLARE_TUNNEL.get("status", "idle")
        tunnel_mode = _CLOUDFLARE_TUNNEL.get("mode", "quick")
        tunnel_restarts = int(_CLOUDFLARE_TUNNEL.get("restart_count", 0) or 0)
        tunnel_error = _CLOUDFLARE_TUNNEL.get("error")

    q = f"?token={token}" if token else ""
    lan_url = f"http://{lan_ip}:{port}/viewer{q}" if active else ""
    local_url = f"http://127.0.0.1:{port}/viewer{q}" if active else ""
    internet_url = f"{tunnel_url}/viewer{q}" if (active and tunnel_url) else ""
    host_room_url = f"{tunnel_url}/host_room{q}" if (active and tunnel_url) else (f"http://127.0.0.1:{port}/host_room{q}" if active else "")
    jitsi_url = f"https://meet.jit.si/ArUcoVSP-{token}" if token else ""
    return {
        "active": active,
        "token": token,
        "port": port,
        "bridge_port": port,
        "viewer_count": viewer_count,
        "chat_count": chat_count,
        "rtc_peer_count": rtc_peer_count,
        "version": version,
        "has_delta": has_delta,
        "proposals": proposals,
        "lan_url": lan_url,
        "local_url": local_url,
        "internet_url": internet_url,
        "host_room_url": host_room_url,
        "jitsi_url": jitsi_url,
        "tunnel_status": tunnel_status,
        "tunnel_mode": tunnel_mode,
        "tunnel_alive": tunnel_alive,
        "tunnel_restarts": tunnel_restarts,
        "tunnel_error": tunnel_error,
        "custom_domain": t_cfg["custom_domain"],
        "has_tunnel_token": t_cfg["has_token"],
    }


def generate_live_qr_png_bytes(url: str) -> bytes:
    """Tạo mã QR PNG độ tương phản cao để quét kết nối Live Hội Chẩn tức thì."""
    if not url:
        return b""
    try:
        import io
        import qrcode
        qr = qrcode.QRCode(
            version=None,
            error_correction=qrcode.constants.ERROR_CORRECT_M,
            box_size=8,
            border=3,
        )
        qr.add_data(url)
        qr.make(fit=True)
        img = qr.make_image(fill_color="#0F172A", back_color="#FFFFFF")
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()
    except Exception:
        return b""


def _terminate_tunnel_process(proc):
    if proc is not None and proc.poll() is None:
        try:
            proc.terminate()
            proc.wait(timeout=1.5)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass


def _cleanup_cloudflared_on_exit():
    proc = _CLOUDFLARE_TUNNEL.get("process")
    _terminate_tunnel_process(proc)


try:
    atexit.register(_cleanup_cloudflared_on_exit)
except Exception:
    pass


def _tunnel_watchdog_loop(my_run_id: int, port: int, cf_bin: str, mode: str, custom_domain: str, tunnel_token: str):
    """Chạy cloudflared qua HTTP/2 và tự động kết nối lại nếu tunnel bị rớt giữa chừng."""
    url_re = re.compile(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com")
    creation_flags = 0x08000000 if os.name == "nt" else 0
    attempt = 0

    while attempt <= 8:
        with _STUDIO_SYNC_LOCK:
            if not _LIVE_SESSION.get("active") or _CLOUDFLARE_TUNNEL.get("run_id") != my_run_id:
                return

        if mode == "named" and tunnel_token and custom_domain:
            cmd = [cf_bin, "tunnel", "--no-autoupdate", "--protocol", "http2", "run", "--token", tunnel_token]
        else:
            cmd = [cf_bin, "tunnel", "--no-autoupdate", "--protocol", "http2", "--url", f"http://127.0.0.1:{port}"]

        try:
            p = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="ignore",
                creationflags=creation_flags,
            )
        except Exception as exc:
            with _STUDIO_SYNC_LOCK:
                if _CLOUDFLARE_TUNNEL.get("run_id") == my_run_id:
                    _CLOUDFLARE_TUNNEL["status"] = "error"
                    _CLOUDFLARE_TUNNEL["error"] = str(exc)
            return

        with _STUDIO_SYNC_LOCK:
            if _CLOUDFLARE_TUNNEL.get("run_id") != my_run_id:
                _terminate_tunnel_process(p)
                return
            _CLOUDFLARE_TUNNEL["process"] = p
            _CLOUDFLARE_TUNNEL["mode"] = mode
            _CLOUDFLARE_TUNNEL["error"] = None
            if mode == "named" and custom_domain:
                _CLOUDFLARE_TUNNEL["url"] = custom_domain

        got_ready = False
        try:
            for line in p.stdout:
                clean_line = (line or "").strip()
                if not clean_line:
                    continue
                with _STUDIO_SYNC_LOCK:
                    if _CLOUDFLARE_TUNNEL.get("run_id") != my_run_id:
                        break
                    logs = _CLOUDFLARE_TUNNEL.setdefault("last_logs", [])
                    logs.append(clean_line[-180:])
                    if len(logs) > 15:
                        del logs[:-15]
                    if mode == "quick":
                        m = url_re.search(clean_line)
                        if m:
                            _CLOUDFLARE_TUNNEL["url"] = m.group(0)
                            _CLOUDFLARE_TUNNEL["status"] = "running"
                            got_ready = True
                            attempt = 0
                    else:
                        if ("Registered tunnel connection" in clean_line) or ("Connection" in clean_line and "registered" in clean_line.lower()):
                            _CLOUDFLARE_TUNNEL["url"] = custom_domain
                            _CLOUDFLARE_TUNNEL["status"] = "running"
                            got_ready = True
                            attempt = 0
        except Exception:
            pass

        rc = p.wait()
        with _STUDIO_SYNC_LOCK:
            if not _LIVE_SESSION.get("active") or _CLOUDFLARE_TUNNEL.get("run_id") != my_run_id:
                return
            attempt += 1
            _CLOUDFLARE_TUNNEL["process"] = None
            if attempt > 8:
                _CLOUDFLARE_TUNNEL["status"] = "error"
                _CLOUDFLARE_TUNNEL["error"] = f"Cloudflared đã thoát (mã {rc}). Vui lòng bấm Khởi động lại Tunnel hoặc dùng Link LAN."
                return
            _CLOUDFLARE_TUNNEL["restart_count"] = int(_CLOUDFLARE_TUNNEL.get("restart_count", 0) or 0) + 1
            _CLOUDFLARE_TUNNEL["status"] = "reconnecting"
            if not got_ready and mode == "quick":
                _CLOUDFLARE_TUNNEL["url"] = None

        backoff = min(15.0, 2.0 * attempt)
        steps = int(backoff / 0.25)
        for _ in range(max(1, steps)):
            time.sleep(0.25)
            with _STUDIO_SYNC_LOCK:
                if not _LIVE_SESSION.get("active") or _CLOUDFLARE_TUNNEL.get("run_id") != my_run_id:
                    return


def start_live_broadcast(enable_internet: bool = True, force_restart_tunnel: bool = False) -> dict:
    """Bật/tiếp tục Phát Live Hội Chẩn (Tunnel HTTP/2 tự phục hồi + Lưu Checkpoint chống mất phiên)."""
    port = start_studio_sync_server()
    t_cfg = get_live_tunnel_config()
    mode = "named" if t_cfg["has_token"] else "quick"

    with _STUDIO_SYNC_LOCK:
        if not _LIVE_SESSION["active"] or not _LIVE_SESSION["token"]:
            _LIVE_SESSION["active"] = True
            _LIVE_SESSION["token"] = secrets.token_hex(3).upper()
            _LIVE_SESSION["version"] = 0
            _LIVE_SESSION["mesh_version"] = 0
            _LIVE_SESSION["delta"] = None
            _LIVE_SESSION["mesh_delta"] = None
            _LIVE_SESSION["viewers"] = {}
            _LIVE_SESSION["proposals"] = []
            _LIVE_SESSION["editor_map"] = {}
            draft = _BRIDGE_STATE.get("host_draft")
            if isinstance(draft, dict) and draft.get("delta") and (not _LIVE_SESSION.get("model_sig") or draft.get("model_sig") == _LIVE_SESSION.get("model_sig")):
                _LIVE_SESSION["delta"] = draft["delta"]
                _LIVE_SESSION["version"] = 1
        _save_live_checkpoint_locked()

    if enable_internet:
        with _STUDIO_SYNC_LOCK:
            proc = _CLOUDFLARE_TUNNEL.get("process")
            is_proc_alive = proc is not None and proc.poll() is None
            need_launch = force_restart_tunnel or not is_proc_alive

        if need_launch:
            cf_bin = _find_cloudflared_binary()
            if not cf_bin:
                with _STUDIO_SYNC_LOCK:
                    _CLOUDFLARE_TUNNEL["status"] = "error"
                    _CLOUDFLARE_TUNNEL["error"] = "Không tìm thấy cloudflared.exe trong thư mục tools/."
            else:
                with _STUDIO_SYNC_LOCK:
                    old_proc = _CLOUDFLARE_TUNNEL.get("process")
                    _CLOUDFLARE_TUNNEL["run_id"] = int(_CLOUDFLARE_TUNNEL.get("run_id", 0) or 0) + 1
                    my_run_id = _CLOUDFLARE_TUNNEL["run_id"]
                    _CLOUDFLARE_TUNNEL["process"] = None
                    _CLOUDFLARE_TUNNEL["status"] = "starting"
                    _CLOUDFLARE_TUNNEL["mode"] = mode
                    _CLOUDFLARE_TUNNEL["restart_count"] = 0
                    _CLOUDFLARE_TUNNEL["url"] = t_cfg["custom_domain"] if mode == "named" else None
                    _CLOUDFLARE_TUNNEL["error"] = None
                    _CLOUDFLARE_TUNNEL["last_logs"] = []
                _terminate_tunnel_process(old_proc)

                threading.Thread(
                    target=_tunnel_watchdog_loop,
                    args=(my_run_id, port, cf_bin, mode, t_cfg["custom_domain"], t_cfg["tunnel_token"]),
                    daemon=True,
                ).start()

                deadline = time.time() + (3.5 if mode == "named" else 10.0)
                while time.time() < deadline:
                    with _STUDIO_SYNC_LOCK:
                        st_now = _CLOUDFLARE_TUNNEL.get("status")
                        p_now = _CLOUDFLARE_TUNNEL.get("process")
                        if st_now in ("running", "error"):
                            break
                        if mode == "named" and p_now is not None and p_now.poll() is None and _CLOUDFLARE_TUNNEL.get("url"):
                            if time.time() > deadline - 1.0:
                                _CLOUDFLARE_TUNNEL["status"] = "running"
                                break
                    time.sleep(0.25)

    return get_live_broadcast_status()


def restart_live_tunnel() -> dict:
    """Chỉ khởi động lại đường hầm Internet Cloudflare mà giữ nguyên mã phòng, nét vẽ và đề xuất hiện tại."""
    return start_live_broadcast(enable_internet=True, force_restart_tunnel=True)


def stop_live_broadcast() -> dict:
    """Dừng phiên Phát Live Hội Chẩn & đóng đường hầm Cloudflared."""
    with _STUDIO_SYNC_LOCK:
        _LIVE_SESSION["active"] = False
        _LIVE_SESSION["delta"] = None
        _LIVE_SESSION["mesh_delta"] = None
        _LIVE_SESSION["viewers"] = {}
        _LIVE_SESSION["proposals"] = []
        _LIVE_SESSION["editor_map"] = {}
        _LIVE_SESSION["chat"] = []
        _LIVE_SESSION["chat_seq"] = 0
        _LIVE_SESSION["rtc_peers"] = {}
        _CLOUDFLARE_TUNNEL["run_id"] = int(_CLOUDFLARE_TUNNEL.get("run_id", 0) or 0) + 1
        proc = _CLOUDFLARE_TUNNEL.get("process")
        _CLOUDFLARE_TUNNEL["process"] = None
        _CLOUDFLARE_TUNNEL["url"] = None
        _CLOUDFLARE_TUNNEL["status"] = "idle"
        _CLOUDFLARE_TUNNEL["error"] = None
        _save_live_checkpoint_locked()
    _terminate_tunnel_process(proc)
    return get_live_broadcast_status()


class _ResilientThreadingHTTPServer(http.server.ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    request_queue_size = 64


class _StudioSyncHandler(http.server.BaseHTTPRequestHandler):
    timeout = 20

    def _send_bytes(self, status_code, content_type, body_bytes, compress=True, extra_headers=None, pre_compressed_gz=None):
        try:
            accept_enc = (self.headers.get('Accept-Encoding') or '').lower()
            use_gzip = bool(compress and ('gzip' in accept_enc) and (pre_compressed_gz is not None or len(body_bytes) > 1024))
            out_bytes = body_bytes
            if use_gzip:
                out_bytes = pre_compressed_gz if pre_compressed_gz is not None else gzip.compress(body_bytes, compresslevel=5)

            self.send_response(status_code)
            self.send_header('Content-Type', content_type)
            self.send_header('Access-Control-Allow-Origin', '*')
            self.send_header('Cache-Control', 'no-store')
            if use_gzip:
                self.send_header('Content-Encoding', 'gzip')
                self.send_header('Vary', 'Accept-Encoding')
            if extra_headers:
                for hk, hv in extra_headers.items():
                    self.send_header(hk, hv)
            self.send_header('Content-Length', str(len(out_bytes)))
            self.end_headers()
            self.wfile.write(out_bytes)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, TimeoutError, OSError):
            pass

    def _send_json(self, status_code, payload_obj, compress=True):
        raw = json.dumps(payload_obj).encode('utf-8')
        self._send_bytes(status_code, 'application/json', raw, compress=compress)

    def do_OPTIONS(self):
        try:
            self.send_response(200)
            self.send_header('Access-Control-Allow-Origin', '*')
            self.send_header('Access-Control-Allow-Methods', 'POST, GET, OPTIONS')
            self.send_header('Access-Control-Allow-Headers', 'Content-Type, Authorization')
            self.end_headers()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, TimeoutError, OSError):
            pass

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)

        if path == '/health':
            with _STUDIO_SYNC_LOCK:
                is_active = bool(_LIVE_SESSION.get("active"))
                cur_v = int(_LIVE_SESSION.get("version", 0) or 0)
            self._send_json(200, {
                "status": "ok",
                "edition": _EDITION_TAG,
                "port": _STUDIO_SYNC_PORT,
                "active": is_active,
                "version": cur_v,
                "uptime": round(time.time() - float(_BRIDGE_STATE.get("started_at", time.time())), 1),
            }, compress=False)
            return

        if path in ('/viewer', '/live', '/host_room'):
            req_token = (qs.get('token', [''])[0] or '').strip().upper()
            is_host_room = (path == '/host_room')
            with _STUDIO_SYNC_LOCK:
                is_ok = bool(_LIVE_SESSION["active"] and req_token == _LIVE_SESSION["token"] and _LIVE_SESSION["base_html"])
                base_html = _LIVE_SESSION["base_html"] if is_ok else ""
                m_sig = _LIVE_SESSION.get("model_sig", "")
            if not is_ok:
                wait_html = """<!DOCTYPE html><html><head><meta charset="utf-8"><meta http-equiv="refresh" content="3"><title>Live Hội Chẩn 3D</title>
                <style>body{margin:0;min-height:100vh;display:flex;align-items:center;justify-content:center;background:#0b1120;color:#e2e8f0;font-family:-apple-system,BlinkMacSystemFont,sans-serif;}
                .card{background:rgba(30,41,59,0.85);border:1px solid rgba(148,163,184,0.25);border-radius:16px;padding:28px 34px;max-width:440px;text-align:center;box-shadow:0 20px 50px rgba(0,0,0,0.45);}
                h2{margin:0 0 8px 0;font-size:18px;color:#38bdf8;}p{margin:0;font-size:13px;color:#94a3b8;line-height:1.5;}</style></head>
                <body><div class="card"><h2>🩺 Phòng Hội Chẩn 3D Trực Tuyến</h2><p>Phiên phát Live hiện chưa mở, đã kết thúc hoặc mã phòng không hợp lệ.<br>Trang sẽ tự động kiểm tra lại mỗi 3 giây...</p></div></body></html>"""
                self._send_bytes(200, 'text/html; charset=utf-8', wait_html.encode('utf-8'), compress=False)
                return

            cfg_js = f"window.LIVE_VIEWER_CONFIG = {json.dumps({'isViewer': True, 'isHostRoom': is_host_room, 'token': req_token})};"
            viewer_html_bytes = base_html.replace("/*__LIVE_VIEWER_CONFIG_PLACEHOLDER__*/", cfg_js).encode('utf-8')
            role_tag = "host" if is_host_room else "viewer"
            cache_key = f"{req_token}|{role_tag}|{m_sig}|{len(viewer_html_bytes)}"
            gz_bytes = None
            accept_enc = (self.headers.get('Accept-Encoding') or '').lower()
            if 'gzip' in accept_enc:
                with _STUDIO_SYNC_LOCK:
                    vc = _BRIDGE_STATE.get("viewer_gz_cache") or {}
                    if vc.get("key") == cache_key and vc.get("bytes"):
                        gz_bytes = vc["bytes"]
                if gz_bytes is None:
                    gz_bytes = gzip.compress(viewer_html_bytes, compresslevel=5)
                    with _STUDIO_SYNC_LOCK:
                        _BRIDGE_STATE["viewer_gz_cache"] = {"key": cache_key, "bytes": gz_bytes}
            self._send_bytes(200, 'text/html; charset=utf-8', viewer_html_bytes, compress=True, pre_compressed_gz=gz_bytes)
            return

        if path == '/live_state':
            req_token = (qs.get('token', [''])[0] or '').strip().upper()
            try:
                client_v = int(qs.get('v', ['-1'])[0])
            except Exception:
                client_v = -1
            try:
                client_mv = int(qs.get('mv', ['-1'])[0])
            except Exception:
                client_mv = -1
            vid = (qs.get('vid', ['anon'])[0] or 'anon')[:32]
            do_hb = (qs.get('hb', ['1'])[0] != '0')
            with _STUDIO_SYNC_LOCK:
                if not _LIVE_SESSION["active"] or req_token != _LIVE_SESSION["token"]:
                    payload = {"active": False, "version": 0, "meshVersion": 0, "viewerCount": 0, "chatCount": 0, "rtcPeerCount": 0}
                else:
                    now = time.time()
                    if do_hb:
                        _LIVE_SESSION["viewers"][vid] = now
                    _cleanup_expired_viewers_locked(now)
                    _cleanup_expired_rtc_peers_locked(now)
                    cur_v = _LIVE_SESSION["version"]
                    cur_mv = _LIVE_SESSION["mesh_version"]
                    payload = {
                        "active": True,
                        "version": cur_v,
                        "meshVersion": cur_mv,
                        "delta": _LIVE_SESSION["delta"] if cur_v > client_v else None,
                        "meshDelta": _LIVE_SESSION["mesh_delta"] if cur_mv > client_mv else None,
                        "viewerCount": len(_LIVE_SESSION["viewers"]),
                        "chatCount": int(_LIVE_SESSION.get("chat_seq", 0) or 0),
                        "rtcPeerCount": len(_LIVE_SESSION.get("rtc_peers", {})),
                        "proposals": _summarize_proposals_locked(),
                    }
            self._send_json(200, payload, compress=True)
            return

        if path == '/live_chat':
            req_token = (qs.get('token', [''])[0] or '').strip().upper()
            try:
                since_id = int(qs.get('since', ['0'])[0])
            except Exception:
                since_id = 0
            with _STUDIO_SYNC_LOCK:
                if not _LIVE_SESSION["active"] or req_token != _LIVE_SESSION["token"]:
                    payload = {"active": False, "messages": [], "total": 0}
                else:
                    msgs = [m for m in _LIVE_SESSION.get("chat", []) if int(m.get("id", 0)) > since_id]
                    payload = {
                        "active": True,
                        "messages": msgs,
                        "total": int(_LIVE_SESSION.get("chat_seq", 0) or 0),
                    }
            self._send_json(200, payload, compress=True)
            return

        if path == '/rtc_poll':
            req_token = (qs.get('token', [''])[0] or '').strip().upper()
            pid = (qs.get('pid', [''])[0] or '').strip()[:32]
            with _STUDIO_SYNC_LOCK:
                if not _LIVE_SESSION["active"] or req_token != _LIVE_SESSION["token"] or not pid:
                    payload = {"active": False, "peers": {}, "signals": []}
                else:
                    now = time.time()
                    peers = _LIVE_SESSION.setdefault("rtc_peers", {})
                    if pid in peers:
                        peers[pid]["last_seen"] = now
                    _cleanup_expired_rtc_peers_locked(now)
                    signals = list(peers.get(pid, {}).get("inbox", []))
                    if pid in peers:
                        peers[pid]["inbox"] = []
                    peers_meta = {
                        k: {
                            "name": v.get("name", "Bác sĩ"),
                            "role": v.get("role", "guest"),
                            "audio": bool(v.get("audio", True)),
                            "video": bool(v.get("video", False)),
                        }
                        for k, v in peers.items()
                    }
                    payload = {"active": True, "peers": peers_meta, "signals": signals}
            self._send_json(200, payload, compress=False)
            return

        if path == '/live_snapshot':
            with _STUDIO_SYNC_LOCK:
                now = time.time()
                _cleanup_expired_viewers_locked(now)
                _cleanup_expired_rtc_peers_locked(now)
                snap = {
                    "status": "ok",
                    "active": bool(_LIVE_SESSION["active"]),
                    "token": _LIVE_SESSION["token"],
                    "version": _LIVE_SESSION["version"],
                    "meshVersion": _LIVE_SESSION["mesh_version"],
                    "modelSig": _LIVE_SESSION.get("model_sig", ""),
                    "delta": _LIVE_SESSION.get("delta"),
                    "meshDelta": _LIVE_SESSION.get("mesh_delta"),
                    "hostDraft": _BRIDGE_STATE.get("host_draft"),
                    "viewerCount": len(_LIVE_SESSION["viewers"]),
                    "chatCount": int(_LIVE_SESSION.get("chat_seq", 0) or 0),
                    "rtcPeerCount": len(_LIVE_SESSION.get("rtc_peers", {})),
                    "proposals": _summarize_proposals_locked(),
                }
            self._send_json(200, snap, compress=True)
            return

        if path == '/live_proposal':
            try:
                pid = int(qs.get('id', ['-1'])[0])
            except Exception:
                pid = -1
            with _STUDIO_SYNC_LOCK:
                found = None
                for p in _LIVE_SESSION.get("proposals", []):
                    if int(p.get("id", -1)) == pid:
                        found = p
                        break
                resp = {"status": "ok", "proposal": found} if found else {"status": "error", "message": "Không tìm thấy bản Edit"}
            self._send_json(200 if found else 404, resp, compress=True)
            return

        if path == '/live_status':
            status_payload = get_live_broadcast_status()
            self._send_json(200, status_payload, compress=False)
            return

        self._send_bytes(404, 'text/plain', b'', compress=False)

    def do_POST(self):
        global _LATEST_STUDIO_SYNC
        if self.path == '/sync_project':
            try:
                content_len = int(self.headers.get('Content-Length', 0))
                post_body = self.rfile.read(content_len)
                data = json.loads(post_body.decode('utf-8'))

                with _STUDIO_SYNC_LOCK:
                    _LATEST_STUDIO_SYNC = {
                        "time": time.time(),
                        "data": data,
                        "processed": False
                    }
                    try:
                        cache_file = os.path.join(tempfile.gettempdir(), "aruco_latest_studio_sync.json")
                        with open(cache_file, "w", encoding="utf-8") as f_c:
                            json.dump(_LATEST_STUDIO_SYNC, f_c)
                    except Exception:
                        pass

                self._send_json(200, {"status": "ok", "message": "Project synchronized successfully"}, compress=False)
            except Exception as e:
                self._send_json(500, {"status": "error", "message": str(e)}, compress=False)
        elif self.path == '/studio_draft':
            try:
                content_len = int(self.headers.get('Content-Length', 0))
                post_body = self.rfile.read(content_len)
                data = json.loads(post_body.decode('utf-8'))
                draft_delta = data.get("delta")
                m_sig = str(data.get("modelSig") or "")
                new_sig = str((draft_delta or {}).get("drawSig") or "")
                with _STUDIO_SYNC_LOCK:
                    prev_draft = _BRIDGE_STATE.get("host_draft") or {}
                    prev_sig = str(((prev_draft.get("delta") or {}).get("drawSig")) or "")
                    prev_msig = str(prev_draft.get("modelSig") or "")
                    _BRIDGE_STATE["host_draft"] = {
                        "modelSig": m_sig,
                        "model_sig": m_sig,
                        "delta": draft_delta,
                        "updated_at": time.time(),
                    }
                    if new_sig != prev_sig or m_sig != prev_msig:
                        _save_live_checkpoint_locked()
                self._send_json(200, {"status": "ok"}, compress=False)
            except Exception as e:
                self._send_json(500, {"status": "error", "message": str(e)}, compress=False)
        elif self.path == '/live_push':
            try:
                content_len = int(self.headers.get('Content-Length', 0))
                post_body = self.rfile.read(content_len)
                data = json.loads(post_body.decode('utf-8'))
                with _STUDIO_SYNC_LOCK:
                    need_save = False
                    if data.get("delta") is not None:
                        m_sig = str(data.get("modelSig") or _LIVE_SESSION.get("model_sig") or "")
                        _BRIDGE_STATE["host_draft"] = {
                            "modelSig": m_sig,
                            "model_sig": m_sig,
                            "delta": data["delta"],
                            "updated_at": time.time(),
                        }
                    if _LIVE_SESSION["active"]:
                        if data.get("delta") is not None:
                            new_draw_sig = str((data["delta"] or {}).get("drawSig") or "")
                            old_draw_sig = str((_LIVE_SESSION.get("delta") or {}).get("drawSig") or "")
                            _LIVE_SESSION["delta"] = data["delta"]
                            _LIVE_SESSION["version"] += 1
                            if new_draw_sig != old_draw_sig or not _LIVE_SESSION.get("last_saved_sig"):
                                _LIVE_SESSION["last_saved_sig"] = new_draw_sig
                                need_save = True
                        if data.get("meshDelta") is not None:
                            _LIVE_SESSION["mesh_delta"] = data["meshDelta"]
                            _LIVE_SESSION["mesh_version"] += 1
                            need_save = True
                        if need_save:
                            _save_live_checkpoint_locked()
                    resp = {
                        "status": "ok",
                        "active": bool(_LIVE_SESSION["active"]),
                        "version": _LIVE_SESSION["version"],
                        "viewerCount": len(_LIVE_SESSION["viewers"]),
                    }
                self._send_json(200, resp, compress=False)
            except Exception as e:
                self._send_json(500, {"status": "error", "message": str(e)}, compress=False)
        elif self.path == '/live_propose':
            try:
                content_len = int(self.headers.get('Content-Length', 0))
                post_body = self.rfile.read(content_len)
                data = json.loads(post_body.decode('utf-8'))
                req_token = (data.get("token") or "").strip().upper()
                vid = str(data.get("viewerId") or "anon")[:32]
                raw_name = str(data.get("authorName") or "").strip()[:40]
                delta = data.get("delta") or {}

                with _STUDIO_SYNC_LOCK:
                    if not _LIVE_SESSION["active"] or req_token != _LIVE_SESSION["token"]:
                        resp = {"status": "error", "message": "Phiên hội chẩn chưa bật hoặc mã phòng không hợp lệ"}
                        status_code = 403
                    else:
                        emap = _LIVE_SESSION.setdefault("editor_map", {})
                        if vid not in emap:
                            emap[vid] = len(emap) + 1
                        editor_num = emap[vid]
                        author_label = f"{raw_name} (Người chỉnh sửa {editor_num})" if raw_name else f"Người chỉnh sửa {editor_num}"
                        proposals = _LIVE_SESSION.setdefault("proposals", [])
                        edit_id = len(proposals) + 1
                        prop = {
                            "id": edit_id,
                            "editor_num": editor_num,
                            "author": author_label,
                            "viewer_id": vid,
                            "timestamp": time.strftime("%H:%M:%S"),
                            "status": "pending",
                            "stroke_count": len(delta.get("drawnObjects") or []),
                            "measure_count": len(delta.get("floatingLabels") or []),
                            "note_count": len(delta.get("annotations") or []),
                            "delta": delta,
                        }
                        proposals.append(prop)
                        _append_chat_locked(
                            "sys",
                            "Hệ thống",
                            "system",
                            f"📩 {author_label} đã gửi Edit #{edit_id} ({prop['stroke_count']} nét, {prop['measure_count']} đo)",
                            msg_type="system",
                        )
                        _save_live_checkpoint_locked()
                        resp = {
                            "status": "ok",
                            "proposalId": edit_id,
                            "editorNum": editor_num,
                            "author": author_label,
                        }
                        status_code = 200

                self._send_json(status_code, resp, compress=False)
            except Exception as e:
                self._send_json(500, {"status": "error", "message": str(e)}, compress=False)
        elif self.path == '/live_chat':
            try:
                content_len = int(self.headers.get('Content-Length', 0))
                post_body = self.rfile.read(content_len)
                data = json.loads(post_body.decode('utf-8'))
                req_token = (data.get("token") or "").strip().upper()
                sender_id = str(data.get("senderId") or "anon")[:32]
                author = str(data.get("author") or "Bác sĩ").strip()[:40]
                role = "host" if data.get("role") == "host" else "guest"
                text = str(data.get("text") or "").strip()[:800]
                with _STUDIO_SYNC_LOCK:
                    if not _LIVE_SESSION["active"] or req_token != _LIVE_SESSION["token"]:
                        resp = {"status": "error", "message": "Phiên hội chẩn chưa bật hoặc mã phòng không hợp lệ"}
                        status_code = 403
                    elif not text:
                        resp = {"status": "error", "message": "Tin nhắn trống"}
                        status_code = 400
                    else:
                        msg = _append_chat_locked(sender_id, author, role, text, msg_type="chat")
                        _save_live_checkpoint_locked()
                        resp = {"status": "ok", "message": msg, "total": int(_LIVE_SESSION.get("chat_seq", 0) or 0)}
                        status_code = 200
                self._send_json(status_code, resp, compress=False)
            except Exception as e:
                self._send_json(500, {"status": "error", "message": str(e)}, compress=False)
        elif self.path == '/rtc_signal':
            try:
                content_len = int(self.headers.get('Content-Length', 0))
                post_body = self.rfile.read(content_len)
                data = json.loads(post_body.decode('utf-8'))
                req_token = (data.get("token") or "").strip().upper()
                from_id = str(data.get("fromId") or "").strip()[:32]
                to_id = str(data.get("toId") or "").strip()[:32]
                sig_type = str(data.get("type") or "").strip()[:24]
                with _STUDIO_SYNC_LOCK:
                    if not _LIVE_SESSION["active"] or req_token != _LIVE_SESSION["token"] or not from_id:
                        resp = {"status": "error", "message": "Phiên hội chẩn chưa bật hoặc mã phòng không hợp lệ"}
                        status_code = 403
                    else:
                        now = time.time()
                        peers = _LIVE_SESSION.setdefault("rtc_peers", {})
                        if sig_type == "leave":
                            peers.pop(from_id, None)
                            msg = {"fromId": from_id, "toId": "", "type": "leave", "payload": None}
                            for p_other in peers.values():
                                p_other.setdefault("inbox", []).append(msg)
                        else:
                            entry = peers.setdefault(from_id, {"inbox": []})
                            entry["last_seen"] = now
                            if data.get("name") is not None:
                                entry["name"] = str(data.get("name") or "Bác sĩ").strip()[:40]
                            if data.get("role") is not None:
                                entry["role"] = "host" if data.get("role") == "host" else "guest"
                            if isinstance(data.get("audio"), bool):
                                entry["audio"] = data.get("audio")
                            if isinstance(data.get("video"), bool):
                                entry["video"] = data.get("video")
                            msg = {
                                "fromId": from_id,
                                "toId": to_id,
                                "type": sig_type,
                                "payload": data.get("payload"),
                                "name": entry.get("name", "Bác sĩ"),
                                "role": entry.get("role", "guest"),
                                "audio": bool(entry.get("audio", True)),
                                "video": bool(entry.get("video", False)),
                            }
                            if to_id:
                                if to_id in peers:
                                    box = peers[to_id].setdefault("inbox", [])
                                    box.append(msg)
                                    if len(box) > 120:
                                        del box[:-120]
                            else:
                                for pid_other, p_other in peers.items():
                                    if pid_other != from_id:
                                        box = p_other.setdefault("inbox", [])
                                        box.append(msg)
                                        if len(box) > 120:
                                            del box[:-120]
                        _cleanup_expired_rtc_peers_locked(now)
                        resp = {"status": "ok", "peerCount": len(peers)}
                        status_code = 200
                self._send_json(status_code, resp, compress=False)
            except Exception as e:
                self._send_json(500, {"status": "error", "message": str(e)}, compress=False)
        elif self.path == '/live_review_proposal':
            try:
                content_len = int(self.headers.get('Content-Length', 0))
                post_body = self.rfile.read(content_len)
                data = json.loads(post_body.decode('utf-8'))
                pid = int(data.get("proposalId", -1))
                action = str(data.get("action") or "approve").strip().lower()
                resp = review_live_proposal(pid, action)
                self._send_json(200 if resp.get("status") == "ok" else 400, resp, compress=False)
            except Exception as e:
                self._send_json(500, {"status": "error", "message": str(e)}, compress=False)
        else:
            self._send_bytes(404, 'text/plain', b'', compress=False)

    def log_message(self, format, *args):
        # Suppress verbose HTTP server logs in terminal
        pass

def start_studio_sync_server(base_port=None, max_tries=20):
    global _STUDIO_SYNC_SERVER, _STUDIO_SYNC_PORT
    if _STUDIO_SYNC_SERVER is not None:
        return _STUDIO_SYNC_PORT
    if base_port is None:
        base_port = _DEFAULT_BRIDGE_PORT
    with _STUDIO_SYNC_LOCK:
        if _STUDIO_SYNC_SERVER is not None:
            return _STUDIO_SYNC_PORT
        for port in range(base_port, base_port + max_tries):
            try:
                # Kiểm tra xem cổng 127.0.0.1:port đã bị tiến trình cũ chiếm chưa (tránh Windows 0.0.0.0 shadow)
                with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
                    probe.settimeout(0.15)
                    if probe.connect_ex(('127.0.0.1', port)) == 0:
                        continue
                server = _ResilientThreadingHTTPServer(('0.0.0.0', port), _StudioSyncHandler)
                _STUDIO_SYNC_PORT = port
                _STUDIO_SYNC_SERVER = server
                _BRIDGE_STATE["port"] = port
                _BRIDGE_STATE["server"] = server
                t = threading.Thread(target=server.serve_forever, daemon=True)
                t.start()
                return _STUDIO_SYNC_PORT
            except OSError:
                continue
    return _STUDIO_SYNC_PORT
def get_active_sync_port():
    return start_studio_sync_server()
def get_latest_studio_sync(include_processed: bool = False):
    global _LATEST_STUDIO_SYNC
    with _STUDIO_SYNC_LOCK:
        if _LATEST_STUDIO_SYNC is not None:
            if include_processed or not _LATEST_STUDIO_SYNC.get("processed", False):
                return _LATEST_STUDIO_SYNC
            return None
    try:
        cache_file = os.path.join(tempfile.gettempdir(), "aruco_latest_studio_sync.json")
        if os.path.exists(cache_file):
            with open(cache_file, "r", encoding="utf-8") as f_c:
                data = json.load(f_c)
                if include_processed or not data.get("processed", False):
                    return data
    except Exception:
        pass
    return None
def mark_studio_sync_processed(sync_time):
    global _LATEST_STUDIO_SYNC
    with _STUDIO_SYNC_LOCK:
        if _LATEST_STUDIO_SYNC and _LATEST_STUDIO_SYNC.get("time") == sync_time:
            _LATEST_STUDIO_SYNC["processed"] = True
    try:
        cache_file = os.path.join(tempfile.gettempdir(), "aruco_latest_studio_sync.json")
        if os.path.exists(cache_file):
            os.remove(cache_file)
    except Exception:
        pass

def render_studio_viewer(obj_text, mtl_text="", scale_factor=1.0, height=750, texture_b64=None, **kwargs):
    if isinstance(obj_text, bytes): obj_text = obj_text.decode('utf-8')
    if mtl_text is None: mtl_text = ""
    if isinstance(mtl_text, bytes): mtl_text = mtl_text.decode('utf-8')
    # Dự phòng an toàn tuyệt đối: Nếu obj_text rỗng hoặc thiếu đỉnh v, tự động xuất từ mesh nếu được truyền
    if (not obj_text or "v " not in obj_text or len(obj_text) < 200) and "mesh" in kwargs and kwargs["mesh"] is not None:
        try:
            m = kwargs["mesh"]
            v_arr = np.asarray(m.vertices)
            f_arr = np.asarray(m.triangles)
            c_arr = np.asarray(m.vertex_colors) if m.has_vertex_colors() else None
            n_arr = np.asarray(m.vertex_normals) if m.has_vertex_normals() and len(m.vertex_normals) == len(v_arr) else None
            lines = ["# ThreeJS Studio Fallback Calibrated Mesh"]
            for i, v in enumerate(v_arr):
                if c_arr is not None and len(c_arr) == len(v_arr):
                    c = c_arr[i]
                    lines.append(f"v {v[0]:.4f} {v[1]:.4f} {v[2]:.4f} {c[0]:.4f} {c[1]:.4f} {c[2]:.4f}")
                else:
                    lines.append(f"v {v[0]:.4f} {v[1]:.4f} {v[2]:.4f}")
            if n_arr is not None:
                for n in n_arr:
                    lines.append(f"vn {n[0]:.4f} {n[1]:.4f} {n[2]:.4f}")
                for tri in f_arr:
                    t1, t2, t3 = tri[0] + 1, tri[1] + 1, tri[2] + 1
                    lines.append(f"f {t1}//{t1} {t2}//{t2} {t3}//{t3}")
            else:
                for tri in f_arr:
                    lines.append(f"f {tri[0]+1} {tri[1]+1} {tri[2]+1}")
            obj_text = "\n".join(lines)
        except Exception:
            pass
    b64_tex_val = texture_b64 if texture_b64 else kwargs.get("texture_b64", "")
    if "data:image" in mtl_text:
        try:
            for line in mtl_text.splitlines():
                sline = line.strip()
                if not b64_tex_val and "map_Kd data:image" in sline:
                    b64_tex_val = sline.split("base64,")[-1].strip()
                    break
        except Exception:
            pass
        clean_lines = []
        for line in mtl_text.splitlines():
            if "data:image" in line:
                tokens = line.strip().split()
                if tokens:
                    clean_lines.append(f"{tokens[0]} placeholder.png")
            else:
                clean_lines.append(line)
        mtl_text = "\n".join(clean_lines)
    # Khống chế kích thước tối đa 1536px chống tràn RAM
    b64_tex_val = make_web_safe_b64(b64_tex_val, max_dim=2048)
    b64_obj = base64.b64encode(obj_text.encode('utf-8')).decode('utf-8')
    b64_mtl = base64.b64encode(mtl_text.encode('utf-8')).decode('utf-8')
    model_sig = hashlib.md5((obj_text[:4096] + f":{len(obj_text)}").encode('utf-8', 'ignore')).hexdigest()[:12]

    sync_port = get_active_sync_port()
    live_meet_html = _get_live_meet_widget_html(lang="vi")
    html_code = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <meta charset="utf-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no">
        <link href="https://fonts.googleapis.com/icon?family=Material+Icons" rel="stylesheet">
        <style>
            * {{ margin: 0; padding: 0; box-sizing: border-box; }}
            html, body {{ 
                width: 100%;
                height: 100%;
                max-width: 100vw;
                overflow: hidden; 
                position: relative;
                background: #1c1c1e;
                font-family: 'Segoe UI', 'Roboto', sans-serif; 
                user-select: none;
                -webkit-user-select: none;
                -webkit-touch-callout: none;
                touch-action: none;
            }}
            canvas {{ 
                width: 100%; 
                height: 100%; 
                display: block; 
                outline: none;
                touch-action: none;
            }}
            
                        /* EXECUTIVE SURGICAL 3D TOOLBAR */
            .toolbar {{
                position: absolute; top: 14px; left: 12px;
                background: linear-gradient(135deg, rgba(28, 25, 23, 0.95), rgba(41, 37, 36, 0.95));
                backdrop-filter: blur(15px);
                border-radius: 12px;
                padding: 6px 4px;
                border: 1.5px solid rgba(140, 21, 21, 0.4);
                display: flex; flex-direction: column; gap: 4px;
                box-shadow: 0 8px 32px rgba(0,0,0,0.5);
                width: 58px;
                max-height: calc(100vh - 28px);
                overflow-y: auto;
                overflow-x: hidden;
                scrollbar-width: thin;
                scrollbar-color: rgba(255, 255, 255, 0.25) transparent;
                z-index: 100;
                touch-action: pan-y;
                box-sizing: border-box;
            }}
            .toolbar::-webkit-scrollbar {{
                width: 4px;
            }}
            .toolbar::-webkit-scrollbar-track {{
                background: transparent;
            }}
            .toolbar::-webkit-scrollbar-thumb {{
                background: rgba(255, 255, 255, 0.25);
                border-radius: 4px;
            }}
            .toolbar::-webkit-scrollbar-thumb:hover {{
                background: rgba(255, 255, 255, 0.45);
            }}
            
            .tool-btn {{
                width: 50px; height: 44px;
                min-width: 50px; min-height: 44px;
                border-radius: 8px; border: none;
                background: rgba(255,255,255,0.08); 
                color: #f5f5f4;
                cursor: pointer; 
                transition: all 0.2s cubic-bezier(0.4, 0, 0.2, 1);
                display: flex; flex-direction: column; align-items: center; justify-content: center;
                gap: 2px;
                padding: 3px 1px;
                touch-action: none;
                flex-shrink: 0;
                box-sizing: border-box;
            }}
            .tool-btn:hover {{ 
                background: rgba(140, 21, 21, 0.4); 
                transform: translateY(-1px);
                box-shadow: 0 3px 10px rgba(140, 21, 21, 0.4);
            }}
            .tool-btn:hover .tool-label {{
                color: #ffffff;
            }}
            .tool-btn.active {{ 
                background: linear-gradient(135deg, #8C1515, #B1040E);
                box-shadow: 0 3px 14px rgba(140, 21, 21, 0.7);
                transform: scale(1.04);
            }}
            .tool-btn.active .tool-label {{
                color: #ffffff;
                text-shadow: 0 1px 2px rgba(0,0,0,0.5);
            }}
            .tool-btn.fs-active {{
                background: linear-gradient(135deg, #0284c7, #0369a1) !important;
                box-shadow: 0 3px 14px rgba(2, 132, 199, 0.6) !important;
                border: 1px solid #38bdf8 !important;
            }}
            .tool-btn i {{
                font-size: 18px;
                line-height: 18px;
                pointer-events: none;
            }}
            .tool-label {{
                font-size: 8.5px;
                font-weight: 600;
                line-height: 1;
                letter-spacing: 0.1px;
                text-align: center;
                pointer-events: none;
                white-space: nowrap;
                overflow: hidden;
                text-overflow: ellipsis;
                max-width: 48px;
                color: #cbd5e1;
            }}
            
            .divider {{ height: 1px; background: rgba(255,255,255,0.15); margin: 2px 2px; border-radius: 1px; flex-shrink: 0; }}

/* LIGHTING & DISPLAY STUDIO PANEL */
            .lighting-panel {{
                position: absolute; top: 14px; left: 76px;
                background: linear-gradient(135deg, rgba(15, 23, 42, 0.96), rgba(30, 41, 59, 0.96));
                backdrop-filter: blur(16px);
                border-radius: 14px;
                padding: 16px 18px;
                border: 2px solid rgba(59, 130, 246, 0.5);
                color: white; 
                width: 310px;
                max-height: calc(100vh - 28px);
                overflow-y: auto;
                display: none;
                flex-direction: column; 
                gap: 10px;
                z-index: 100;
                box-shadow: 0 12px 36px rgba(0,0,0,0.6);
                touch-action: none;
                font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
            }}
            .light-preset-btn {{
                background: rgba(30, 41, 59, 0.85);
                border: 1px solid rgba(255, 255, 255, 0.2);
                color: #cbd5e1;
                border-radius: 6px;
                padding: 6px 8px;
                font-size: 11px;
                cursor: pointer;
                transition: all 0.2s;
                font-weight: 600;
                text-align: center;
            }}
            .light-preset-btn:hover {{
                border-color: #60a5fa;
                color: #ffffff;
            }}
            .light-preset-btn.active {{
                background: #2563eb !important;
                border-color: #93c5fd !important;
                color: #ffffff !important;
                font-weight: 700;
                box-shadow: 0 2px 8px rgba(37, 99, 235, 0.5);
            }}
            .mat-mode-btn {{
                background: rgba(30, 41, 59, 0.85);
                border: 1px solid rgba(255, 255, 255, 0.2);
                color: #cbd5e1;
                border-radius: 6px;
                padding: 6px 8px;
                font-size: 11px;
                cursor: pointer;
                transition: all 0.2s;
                font-weight: 600;
                text-align: center;
            }}
            .mat-mode-btn:hover {{
                border-color: #10b981;
                color: #ffffff;
            }}
            .mat-mode-btn.active {{
                background: #059669 !important;
                border-color: #6ee7b7 !important;
                color: #ffffff !important;
                font-weight: 700;
                box-shadow: 0 2px 8px rgba(5, 150, 105, 0.5);
            }}
            /* 3D CROP & RIM REMOVAL STUDIO PANEL */
            .crop-panel {{
                position: absolute; top: 14px; left: 76px;
                background: linear-gradient(135deg, rgba(15, 23, 42, 0.98), rgba(30, 41, 59, 0.98));
                backdrop-filter: blur(16px);
                border-radius: 14px;
                padding: 14px 16px;
                border: 2px solid rgba(245, 158, 11, 0.6);
                color: white; 
                width: 350px;
                max-height: calc(100vh - 28px);
                overflow-y: auto;
                display: none;
                flex-direction: column; 
                gap: 9px;
                z-index: 1000;
                box-shadow: 0 16px 40px rgba(0,0,0,0.7), 0 0 20px rgba(245, 158, 11, 0.2);
                touch-action: none;
                font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
            }}
            .crop-panel::-webkit-scrollbar {{
                width: 5px;
            }}
            .crop-panel::-webkit-scrollbar-thumb {{
                background: rgba(245, 158, 11, 0.4);
                border-radius: 3px;
            }}
            /* 3D HEALING, WELDING & BLUR STUDIO PANEL */
            .heal-panel {{
                position: absolute; top: 14px; left: 76px;
                background: linear-gradient(135deg, rgba(15, 23, 42, 0.98), rgba(30, 27, 75, 0.98));
                backdrop-filter: blur(16px);
                border-radius: 14px;
                padding: 14px 16px;
                border: 2px solid rgba(167, 139, 250, 0.65);
                color: white; 
                width: 350px;
                max-height: calc(100vh - 28px);
                overflow-y: auto;
                display: none;
                flex-direction: column; 
                gap: 9px;
                z-index: 1000;
                box-shadow: 0 16px 40px rgba(0,0,0,0.7), 0 0 24px rgba(139, 92, 246, 0.25);
                touch-action: none;
                font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
            }}
            .heal-panel::-webkit-scrollbar {{
                width: 5px;
            }}
            .heal-panel::-webkit-scrollbar-thumb {{
                background: rgba(167, 139, 250, 0.4);
                border-radius: 3px;
            }}
            .heal-mode-btn {{
                background: rgba(255, 255, 255, 0.08);
                border: 1px solid rgba(167, 139, 250, 0.3);
                color: #e2e8f0;
                padding: 7px 8px;
                border-radius: 8px;
                font-size: 11px;
                font-weight: 600;
                cursor: pointer;
                display: flex;
                align-items: center;
                justify-content: center;
                gap: 5px;
                transition: all 0.2s ease;
            }}
            .heal-mode-btn:hover {{
                background: rgba(167, 139, 250, 0.25);
                border-color: rgba(167, 139, 250, 0.6);
            }}
            .heal-mode-btn.active {{
                background: linear-gradient(135deg, #7c3aed, #9333ea);
                border-color: #c4b5fd;
                color: #ffffff;
                box-shadow: 0 2px 10px rgba(124, 58, 237, 0.5);
            }}
            /* DENSE MESH REFINE PANEL */
            .refine-panel {{
                position: absolute; top: 14px; left: 76px;
                background: linear-gradient(135deg, rgba(15, 23, 42, 0.96), rgba(30, 41, 59, 0.96));
                backdrop-filter: blur(15px);
                border-radius: 14px;
                padding: 16px;
                border: 2px solid rgba(56, 189, 248, 0.4);
                color: white; 
                width: 320px;
                max-height: calc(100vh - 28px);
                overflow-y: auto;
                display: none;
                flex-direction: column; 
                gap: 10px;
                z-index: 1000;
                box-shadow: 0 16px 40px rgba(0,0,0,0.7), 0 0 24px rgba(56, 189, 248, 0.25);
                touch-action: none;
                font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
            }}
            .refine-panel::-webkit-scrollbar {{
                width: 5px;
            }}
            .refine-panel::-webkit-scrollbar-thumb {{
                background: rgba(56, 189, 248, 0.4);
                border-radius: 3px;
            }}
            .refine-level-btn {{
                background: rgba(255, 255, 255, 0.08);
                border: 1px solid rgba(56, 189, 248, 0.3);
                color: #e2e8f0;
                padding: 7px 8px;
                border-radius: 8px;
                font-size: 11px;
                font-weight: 600;
                cursor: pointer;
                display: flex;
                align-items: center;
                justify-content: center;
                gap: 5px;
                transition: all 0.2s ease;
            }}
            .refine-level-btn:hover {{
                background: rgba(56, 189, 248, 0.25);
                border-color: rgba(56, 189, 248, 0.6);
            }}
            .refine-level-btn.active {{
                background: linear-gradient(135deg, #0284c7, #0369a1);
                border-color: #7dd3fc;
                color: #ffffff;
                box-shadow: 0 2px 10px rgba(2, 132, 199, 0.5);
            }}
            /* SETTINGS PANEL */
            .settings-panel {{
                position: absolute; top: 14px; left: 76px;
                background: linear-gradient(135deg, rgba(28, 25, 23, 0.96), rgba(41, 37, 36, 0.96));
                backdrop-filter: blur(15px);
                border-radius: 14px;
                padding: 20px;
                border: 2px solid rgba(140, 21, 21, 0.4);
                color: white; 
                width: 280px;
                max-height: calc(100vh - 28px);
                overflow-y: auto;
                display: none;
                flex-direction: column; 
                gap: 16px;
                z-index: 99;
                box-shadow: 0 8px 32px rgba(0,0,0,0.5);
                touch-action: none;
            }}
            
            .panel-header {{
                font-weight: 700;
                font-size: 13px;
                color: #fca5a5;
                letter-spacing: 1px;
                text-transform: uppercase;
                border-bottom: 2px solid rgba(140, 21, 21, 0.4);
                padding-bottom: 10px;
                margin-bottom: 5px;
                display: flex;
                justify-content: space-between;
                align-items: center;
                cursor: move;
                user-select: none;
            }}
            .minimize-panel-btn {{
                width: 24px;
                height: 24px;
                border-radius: 50%;
                background: rgba(255,255,255,0.18);
                border: none;
                color: #e2e8f0;
                cursor: pointer;
                display: flex;
                align-items: center;
                justify-content: center;
                transition: all 0.2s;
                font-size: 15px;
                font-weight: 700;
                line-height: 1;
                padding: 0;
            }}
            .minimize-panel-btn:hover {{
                background: rgba(255,255,255,0.35);
                color: #ffffff;
            }}
            .panel-minimized {{
                height: auto !important;
                max-height: 48px !important;
                padding: 9px 14px !important;
                overflow: hidden !important;
                width: auto !important;
                min-width: 220px !important;
                max-width: 320px !important;
                gap: 0 !important;
                box-shadow: 0 8px 24px rgba(0,0,0,0.6) !important;
            }}
            .panel-minimized .panel-header {{
                border-bottom: none !important;
                padding-bottom: 0 !important;
                margin-bottom: 0 !important;
            }}
            .panel-minimized > *:not(.panel-header) {{
                display: none !important;
            }}
            
            .close-panel-btn {{
                width: 24px;
                height: 24px;
                border-radius: 50%;
                background: rgba(255,255,255,0.2);
                border: none;
                color: white;
                cursor: pointer;
                display: flex;
                align-items: center;
                justify-content: center;
                transition: all 0.2s;
                font-size: 18px;
                line-height: 1;
                padding: 0;
            }}
            
            .close-panel-btn:hover {{
                background: rgba(244,67,54,0.8);
                transform: scale(1.1);
            }}
            
            .setting-row {{ 
                display: flex; 
                align-items: center; 
                justify-content: space-between; 
                font-size: 13px;
                padding: 8px 0;
            }}
            
            .setting-label {{
                color: #e3f2fd;
                font-weight: 500;
            }}
            
            /* Medical Color Presets */
            .color-presets {{
                display: grid;
                grid-template-columns: repeat(5, 1fr);
                gap: 8px;
                margin: 10px 0;
            }}
            
            .color-preset {{
                width: 36px;
                height: 36px;
                border-radius: 8px;
                cursor: pointer;
                border: 2px solid transparent;
                transition: all 0.2s;
                touch-action: none;
            }}
            
            .color-preset:hover {{
                transform: scale(1.1);
                border-color: white;
            }}
            
            .color-preset.active {{
                border-color: white;
                box-shadow: 0 0 12px currentColor;
            }}
            
            .slider {{ 
                width: 140px; 
                height: 6px;
                border-radius: 3px;
                background: rgba(255,255,255,0.2);
                outline: none;
                -webkit-appearance: none;
            }}
            
            .slider::-webkit-slider-thumb {{
                -webkit-appearance: none;
                width: 16px;
                height: 16px;
                border-radius: 50%;
                background: #2196f3;
                cursor: pointer;
                box-shadow: 0 2px 8px rgba(33,150,243,0.5);
            }}
            
            .value-display {{
                min-width: 45px;
                text-align: right;
                font-weight: 600;
                color: #64b5f6;
            }}
            
            /* MEASUREMENT DISPLAY */
            .measurement-box {{
                background: rgba(0,0,0,0.7);
                border: 2px solid #4caf50;
                border-radius: 12px;
                padding: 16px;
                margin-top: 10px;
                text-align: center;
            }}
            
            .measurement-label {{
                font-size: 11px;
                color: #a5d6a7;
                text-transform: uppercase;
                letter-spacing: 1px;
                margin-bottom: 5px;
            }}
            
            .measurement-value {{
                font-size: 24px;
                font-weight: 700;
                color: #4caf50;
                text-shadow: 0 0 10px rgba(76,175,80,0.5);
            }}
            /* HUD INFO */
            .info-hud {{
                position: absolute; 
                bottom: 30px; 
                left: 50%; 
                transform: translateX(-50%);
                background: rgba(0,0,0,0.8); 
                color: white;
                padding: 12px 24px; 
                border-radius: 24px; 
                font-size: 13px;
                pointer-events: none; 
                opacity: 0; 
                transition: opacity 0.3s;
                border: 1px solid rgba(255,255,255,0.2);
            }}
            .info-hud.visible {{ opacity: 1; }}
            /* ANNOTATION LABEL - CẬP NHẬT MỚI */
            .annotation-label {{
                position: absolute;
                color: white;
                border-radius: 8px;
                font-size: 12px;
                font-weight: 600;
                pointer-events: all;
                box-shadow: 0 4px 12px rgba(0,0,0,0.3);
                border: 1px solid rgba(255,255,255,0.4);
                min-width: 140px;
                touch-action: none;
                user-select: none;
                display: flex;
                flex-direction: column;
                overflow: hidden;
                transition: transform 0.1s;
                z-index: 1000;
            }}
            
            .annotation-header {{
                padding: 6px 10px;
                cursor: grab;
                display: flex;
                align-items: center;
                justify-content: space-between;
                background: rgba(0,0,0,0.2);
            }}
            .annotation-header:active {{
                cursor: grabbing;
            }}
            
            .annotation-body {{
                padding: 8px;
                background: inherit;
            }}
            
            .annotation-number {{
                display: flex;
                align-items: center;
                justify-content: center;
                width: 20px;
                height: 20px;
                background: white;
                color: #333;
                border-radius: 50%;
                font-size: 11px;
                font-weight: bold;
                margin-right: 8px;
            }}
            
            .annotation-input {{
                background: rgba(255,255,255,0.2);
                border: 1px solid rgba(255,255,255,0.3);
                color: inherit;
                padding: 4px 8px;
                border-radius: 4px;
                width: 100%;
                font-size: 11px;
                outline: none;
            }}
            
            .annotation-input::placeholder {{
                color: rgba(255,255,255,0.6);
            }}
            
            /* FLOATING MEASUREMENT LABELS */
            .floating-label {{
                position: absolute;
                background: rgba(76, 175, 80, 0.95);
                color: white;
                padding: 8px 14px;
                border-radius: 8px;
                font-size: 14px;
                font-weight: 700;
                pointer-events: all;
                z-index: 1000;
                box-shadow: 0 4px 12px rgba(0,0,0,0.5);
                border: 2px solid rgba(255,255,255,0.5);
                white-space: nowrap;
                cursor: grab;
                user-select: none;
                display: flex;
                align-items: center;
                gap: 8px;
            }}
            
            .floating-label:active {{
                cursor: grabbing;
            }}
            
            .floating-label.distance {{
                background: linear-gradient(135deg, rgba(16, 185, 129, 0.95), rgba(5, 150, 105, 0.95));
                border-color: #6ee7b7;
            }}
            
            .floating-label.direct-distance {{
                background: linear-gradient(135deg, rgba(6, 182, 212, 0.95), rgba(14, 116, 144, 0.95));
                border-color: #67e8f9;
            }}
            
            .floating-label.angle {{
                background: rgba(255, 152, 0, 0.95);
            }}
            
            .floating-label.area {{
                background: rgba(156, 39, 176, 0.95);
                font-size: 15px;
            }}
            
            .label-close-btn {{
                width: 18px;
                height: 18px;
                border-radius: 50%;
                background: rgba(244, 67, 54, 0.9);
                border: none;
                color: white;
                font-size: 12px;
                font-weight: bold;
                cursor: pointer;
                display: flex;
                align-items: center;
                justify-content: center;
                transition: all 0.2s;
                padding: 0;
                line-height: 1;
            }}
            
            .label-close-btn:hover {{
                background: rgba(244, 67, 54, 1);
                transform: scale(1.1);
            }}
            
            /* EXPORT BUTTONS */
            .export-panel {{
                position: absolute;
                bottom: 14px;
                right: 14px;
                display: flex;
                flex-direction: column;
                gap: 7px;
                z-index: 100;
                max-width: calc(100vw - 84px);
            }}
            
            .export-btn {{
                background: linear-gradient(135deg, rgba(16, 185, 129, 0.94), rgba(5, 150, 105, 0.94));
                backdrop-filter: blur(15px);
                color: white;
                border: 1.5px solid rgba(255,255,255,0.28);
                border-radius: 10px;
                padding: 8px 14px;
                cursor: pointer;
                font-weight: 600;
                font-size: 12px;
                transition: all 0.22s;
                display: flex;
                align-items: center;
                justify-content: flex-start;
                gap: 7px;
                box-shadow: 0 4px 12px rgba(0,0,0,0.35);
                white-space: nowrap;
            }}
            
            .export-btn:hover {{
                transform: translateY(-1px);
                box-shadow: 0 6px 16px rgba(16,185,129,0.45);
            }}
            
            .export-btn i {{
                font-size: 16px;
            }}
            
            .export-btn.save {{
                background: linear-gradient(135deg, rgba(37, 99, 235, 0.95), rgba(29, 78, 216, 0.95));
            }}
            
            .export-btn.load {{
                background: linear-gradient(135deg, rgba(156, 39, 176, 0.95), rgba(123, 31, 162, 0.95));
            }}
            
            .export-btn:hover.save {{
                box-shadow: 0 6px 16px rgba(37,99,235,0.5);
            }}
            
            .export-btn:hover.load {{
                box-shadow: 0 6px 16px rgba(156,39,176,0.5);
            }}

            .export-btn.capture {{
                background: linear-gradient(135deg, #f59e0b, #d97706) !important;
            }}
            .export-btn:hover.capture {{
                box-shadow: 0 6px 16px rgba(245, 158, 11, 0.5) !important;
                transform: translateY(-1px);
            }}

            #file-input {{
                display: none;
            }}

            /* VIEW NAVIGATION - COMPACT CLINICAL DARK GLASSMORPHISM */
            .nav-panel {{
                position: absolute;
                top: 14px;
                right: 14px;
                width: 152px;
                max-width: calc(100vw - 84px);
                background: linear-gradient(145deg, rgba(15, 23, 42, 0.92), rgba(30, 41, 59, 0.92));
                backdrop-filter: blur(16px);
                border-radius: 14px;
                padding: 10px;
                border: 1.5px solid rgba(148, 163, 184, 0.28);
                box-shadow: 0 10px 30px rgba(0,0,0,0.5);
                touch-action: none;
                transition: width 0.22s ease, padding 0.22s ease;
                z-index: 98;
            }}
            
            .nav-panel.collapsed {{
                padding: 7px 10px;
                width: 132px;
            }}

            .nav-header-bar {{
                display: flex;
                align-items: center;
                justify-content: space-between;
                margin-bottom: 7px;
                padding-bottom: 5px;
                border-bottom: 1px solid rgba(255,255,255,0.12);
                cursor: move;
                user-select: none;
            }}

            .nav-panel.collapsed .nav-header-bar {{
                margin-bottom: 0;
                padding-bottom: 0;
                border-bottom: none;
            }}

            .nav-header-title {{
                font-size: 10.5px;
                font-weight: 700;
                color: #93c5fd;
                letter-spacing: 0.5px;
                display: flex;
                align-items: center;
                gap: 4px;
                pointer-events: none;
            }}
            
            .nav-toggle-btn {{
                width: 22px;
                height: 22px;
                border-radius: 6px;
                background: rgba(59, 130, 246, 0.25);
                border: 1px solid rgba(96, 165, 250, 0.45);
                color: #e2e8f0;
                cursor: pointer;
                display: flex;
                align-items: center;
                justify-content: center;
                font-size: 15px;
                z-index: 10;
                transition: all 0.2s;
                padding: 0;
                flex-shrink: 0;
            }}
            
            .nav-toggle-btn:hover {{
                background: #2563eb;
                color: #ffffff;
                transform: scale(1.06);
            }}
            
            .nav-content {{
                transition: all 0.22s;
            }}
            
            .nav-content.hidden {{
                display: none;
            }}
            
            .nav-grid {{
                display: grid;
                grid-template-columns: repeat(3, 1fr);
                grid-template-rows: repeat(3, 32px);
                gap: 5px;
                margin-bottom: 8px;
            }}
            
            .nav-btn {{
                background: rgba(255,255,255,0.08);
                color: #f1f5f9; 
                border: 1px solid rgba(255,255,255,0.18);
                border-radius: 7px; 
                font-size: 10px; 
                font-weight: 700;
                cursor: pointer;
                text-align: center;
                transition: all 0.2s;
                display: flex;
                align-items: center;
                justify-content: center;
                touch-action: none;
                padding: 0 2px;
            }}
            
            .nav-btn:hover {{ 
                background: linear-gradient(135deg, #2563eb, #1d4ed8);
                border-color: #93c5fd;
                color: #ffffff;
                transform: translateY(-1px);
                box-shadow: 0 3px 10px rgba(37,99,235,0.4);
            }}
            
            .nav-btn.center {{
                background: linear-gradient(135deg, rgba(37, 99, 235, 0.45), rgba(29, 78, 216, 0.45));
                border-color: rgba(96, 165, 250, 0.55);
                color: #ffffff;
            }}
            
            .rotate-controls {{
                display: grid;
                grid-template-columns: repeat(3, 1fr);
                grid-template-rows: repeat(3, 30px);
                gap: 5px;
            }}
            
            .rotate-btn {{
                background: rgba(255,255,255,0.08);
                color: #f1f5f9;
                border: 1px solid rgba(255,255,255,0.18);
                border-radius: 7px;
                cursor: pointer;
                display: flex;
                align-items: center;
                justify-content: center;
                transition: all 0.2s;
                touch-action: none;
                padding: 0;
            }}
            
            .rotate-btn:hover {{
                background: rgba(59, 130, 246, 0.35);
                border-color: #93c5fd;
                transform: scale(1.04);
            }}
            
            .rotate-btn i {{
                font-size: 17px;
                pointer-events: none;
            }}

            /* TOGGLE SWITCH CSS (FIXED FOR PYTHON F-STRING & LAYOUT) */
            .switch {{
            position: relative;
            display: inline-block;
            width: 40px;
            height: 20px;
            }}
            .switch input {{ 
            opacity: 0; 
            width: 0; 
            height: 0; 
            }}
            /* Đã đổi tên class từ .slider -> .toggle-slider để không trùng */
            .toggle-slider {{
            position: absolute;
            cursor: pointer;
            top: 0; left: 0; right: 0; bottom: 0;
            background-color: rgba(255,255,255,0.2);
            transition: .4s;
            border-radius: 34px;
            }}
            .toggle-slider:before {{
            position: absolute;
            content: "";
            height: 14px;
            width: 14px;
            left: 3px;
            bottom: 3px;
            background-color: white;
            transition: .4s;
            border-radius: 50%;
            }}
            input:checked + .toggle-slider {{
            background-color: #2196F3;
            }}
            input:checked + .toggle-slider:before {{
            transform: translateX(20px);
            }}
            /* FULLSCREEN STYLES */
            :fullscreen, ::backdrop {{
                background-color: #0b0f19 !important;
            }}
            :-webkit-full-screen {{
                background-color: #0b0f19 !important;
            }}
            body.pseudo-fullscreen {{
                position: fixed !important;
                top: 0 !important;
                left: 0 !important;
                width: 100vw !important;
                height: 100vh !important;
                z-index: 2147483647 !important;
                background: #0b0f19 !important;
                margin: 0 !important;
                padding: 0 !important;
            }}
        </style>
        
        <script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
        <script src="https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/loaders/OBJLoader.js"></script>
        <script src="https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/loaders/MTLLoader.js"></script>
        <script src="https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/controls/OrbitControls.js"></script>
        <script src="https://cdnjs.cloudflare.com/ajax/libs/tween.js/18.6.4/tween.umd.js"></script>
        <script src="https://cdnjs.cloudflare.com/ajax/libs/html2canvas/1.4.1/html2canvas.min.js"></script>
        <script src="https://cdnjs.cloudflare.com/ajax/libs/jspdf/2.5.1/jspdf.umd.min.js"></script>
    </head>
    <body>
        
        <!-- TOOLBAR -->
        <div class="toolbar">
            <button class="tool-btn active" id="t-view" onclick="selectTool('view')" title="Góc nhìn 3D (Rotate View)">
                <i class="material-icons">3d_rotation</i>
                <span class="tool-label">Góc nhìn</span>
            </button>
            <button class="tool-btn" id="t-lighting" onclick="toggleLightingPanel()" title="🎨 Tinh Chỉnh Màu Sắc, Tông Da, Ánh Sáng & Chất Liệu 3D">
                <i class="material-icons">tune</i>
                <span class="tool-label">Màu/Sáng</span>
            </button>
            <button class="tool-btn" id="t-crop" onclick="toggleCropPanel()" title="✂️ Cắt Gọt Mô Hình 3D & Xóa Rìa Giải Phẫu (Crop & Rim Cleanup)">
                <i class="material-icons">crop</i>
                <span class="tool-label">Cắt gọt</span>
            </button>
            <button class="tool-btn" id="t-heal" onclick="toggleHealPanel()" title="🩹 Cọ Vá Hàn, Xóa Tem & Làm Mờ Bề Mặt 3D (Direct 3D Surface Healing & Welding Brush)">
                <i class="material-icons">healing</i>
                <span class="tool-label">Vá da</span>
            </button>
            <button class="tool-btn" id="t-refine" onclick="toggleRefinePanel()" title="✨ Tăng Mật Độ & Siêu Mịn Lưới 3D (Dense Mesh Super-Resolution & Refinement)">
                <i class="material-icons">auto_awesome</i>
                <span class="tool-label">Siêu mịn</span>
            </button>
            <button class="tool-btn" id="t-fullscreen" onclick="toggleFullScreen()" title="⛶ Phóng Toàn Màn Hình (Full Screen / ESC)">
                <i class="material-icons" id="fullscreen-icon">fullscreen</i>
                <span class="tool-label">Toàn màn</span>
            </button>
            <div class="divider"></div>
            <button class="tool-btn" id="t-brush" onclick="selectTool('brush')" title="Bút cọ bề mặt (Surface Brush)">
                <i class="material-icons">brush</i>
                <span class="tool-label">Cọ vẽ</span>
            </button>
            <button class="tool-btn" id="t-eraser" onclick="selectTool('eraser')" title="Tẩy xóa chi tiết thừa (Eraser)">
                <i class="material-icons">auto_fix_high</i>
                <span class="tool-label">Tẩy xóa</span>
            </button>
            <button class="tool-btn" id="t-line" onclick="selectTool('line')" title="Đường đo thẳng (Measurement Line)">
                <i class="material-icons">timeline</i>
                <span class="tool-label">Đo thẳng</span>
            </button>
            <button class="tool-btn" id="t-annotation" onclick="selectTool('annotation')" title="Ghi chú lâm sàng (Clinical Annotation)">
                <i class="material-icons">pin_drop</i>
                <span class="tool-label">Ghi chú</span>
            </button>
            <div class="divider"></div>
            <button class="tool-btn" id="t-direct-distance" onclick="selectTool('direct-distance')" title="Thước đo thẳng ngắn nhất 3D (Khoảng cách đường thẳng trực tiếp giữa 2 điểm)">
                <i class="material-icons">straighten</i>
                <span class="tool-label">Thẳng</span>
            </button>
            <button class="tool-btn" id="t-distance" onclick="selectTool('distance')" title="Thước đo ôm sát bề mặt da (Khoảng cách uốn lượn ôm sát bề mặt 3D)">
                <i class="material-icons">gesture</i>
                <span class="tool-label">Ôm da</span>
            </button>
            <button class="tool-btn" id="t-angle" onclick="selectTool('angle')" title="Đo góc (Angle Measurement)">
                <i class="material-icons">architecture</i>
                <span class="tool-label">Đo góc</span>
            </button>
            <div class="divider"></div>
            <button class="tool-btn" id="t-undo" onclick="undo()" title="Hoàn tác (Undo)">
                <i class="material-icons">undo</i>
                <span class="tool-label">Hoàn tác</span>
            </button>
            <button class="tool-btn" id="t-clear" onclick="clearAll()" title="Xóa tất cả đo đạc (Clear All)">
                <i class="material-icons">delete_outline</i>
                <span class="tool-label">Xóa hết</span>
            </button>
        </div>

        <!-- LIGHTING & DISPLAY STUDIO PANEL -->
        <div class="lighting-panel" id="lighting-panel">
            <div class="panel-header" style="color: #60a5fa; border-color: rgba(59, 130, 246, 0.4); cursor:move;" title="Kéo để di chuyển | Nhấp đúp để thu nhỏ">
                <span style="pointer-events:none;">💡 ÁNH SÁNG & TINH CHỈNH MÀU SẮC 3D</span>
                <div style="display:flex; align-items:center; gap:6px;">
                    <button type="button" class="minimize-panel-btn" onclick="toggleMinimizePanel('lighting-panel')" title="Thu nhỏ / Phóng to (Double-click)">−</button>
                    <button type="button" class="close-panel-btn" onclick="toggleLightingPanel()" title="Đóng">×</button>
                </div>
            </div>
            <!-- Brightness -->
            <div class="setting-row">
                <span class="setting-label">☀️ Độ Sáng (Brightness)</span>
                <input type="range" id="light-brightness" class="slider" min="0.2" max="2.2" step="0.05" value="1.0" oninput="updateLightingSettings()">
                <span class="value-display" id="val-brightness">1.0</span>
            </div>
            <!-- Contrast -->
            <div class="setting-row">
                <span class="setting-label">🌓 Độ Tương Phản (Contrast)</span>
                <input type="range" id="light-contrast" class="slider" min="0.3" max="2.0" step="0.05" value="1.0" oninput="updateLightingSettings()">
                <span class="value-display" id="val-contrast">1.0</span>
            </div>
            <!-- Shininess / Glossiness -->
            <div class="setting-row">
                <span class="setting-label">✨ Độ Bóng Da (Glossiness)</span>
                <input type="range" id="light-shininess" class="slider" min="0" max="30" step="1" value="0" oninput="updateLightingSettings()">
                <span class="value-display" id="val-shininess">0 (Lì/Matte)</span>
            </div>
            <!-- Surface Smoothing -->
            <div class="setting-row">
                <span class="setting-label">🧴 Độ Mịn Bề Mặt (Smooth)</span>
                <label class="switch">
                    <input type="checkbox" id="light-smooth" checked onchange="toggleSurfaceSmoothing()">
                    <span class="toggle-slider"></span>
                </label>
            </div>
            <!-- Light Temperature -->
            <div>
                <div class="setting-label" style="margin-bottom: 6px; font-size: 11.5px; color: #93c5fd;">🌡️ Nhiệt Độ / Tông Màu Ánh Sáng</div>
                <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 6px;">
                    <button class="light-preset-btn active" id="btn-light-daylight" onclick="setLightPreset('daylight')">🏥 Trắng Chuẩn</button>
                    <button class="light-preset-btn" id="btn-light-warm" onclick="setLightPreset('warm')">🌅 Da Ấm Tự Nhiên</button>
                    <button class="light-preset-btn" id="btn-light-cool" onclick="setLightPreset('cool')">❄️ Trắng Lạnh</button>
                    <button class="light-preset-btn" id="btn-light-surgical" onclick="setLightPreset('surgical')">🩺 Đèn Mổ</button>
                </div>
            </div>
            <!-- Material Render Mode -->
            <div style="margin-top: 4px;">
                <div class="setting-label" style="margin-bottom: 6px; font-size: 11.5px; color: #6ee7b7;">👤 Chế Độ Hiển Thị Mô Hình</div>
                <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 6px;">
                    <button class="mat-mode-btn active" id="btn-mode-texture" onclick="setRenderMode('texture')">📸 Ảnh Thật (UV)</button>
                    <button class="mat-mode-btn" id="btn-mode-vertexColor" onclick="setRenderMode('vertexColor')">🌈 Màu Quang Học</button>
                    <button class="mat-mode-btn" id="btn-mode-clay" onclick="setRenderMode('clay')">⚪ Đơn Sắc CAD</button>
                    <button class="mat-mode-btn" id="btn-mode-wire" onclick="setRenderMode('wireframe')">🕸️ Khung Dây</button>
                </div>
            </div>
                        <!-- Photographic Skin Tone & Color Tuning -->
            <div style="margin-top: 10px; padding-top: 8px; border-top: 1px dashed rgba(96, 165, 250, 0.35);">
                <div class="setting-label" style="margin-bottom: 6px; font-size: 11.5px; color: #f472b6; font-weight:700; display:flex; align-items:center; gap:4px;">
                    <i class="material-icons" style="font-size:15px; color:#f472b6;">palette</i> 🎨 Tinh Chỉnh Màu Sắc & Tông Da
                </div>

                <!-- Saturation / Color Richness -->
                <div class="setting-row">
                    <span class="setting-label" title="Tăng độ tươi/hồng hào cho da, khắc phục da nhợt nhạt từ video 4K HDR">🎨 Độ Bão Hòa (Saturation)</span>
                    <input type="range" id="color-saturation" class="slider" min="0.0" max="2.5" step="0.05" value="1.0" oninput="applyTextureColorTuning()">
                    <span class="value-display" id="val-color-saturation">1.00x</span>
                </div>

                <!-- Texture Exposure / Brightness -->
                <div class="setting-row">
                    <span class="setting-label" title="Chỉnh độ phơi sáng trực tiếp của bề mặt da">☀️ Phơi Sáng Da (Exposure)</span>
                    <input type="range" id="color-exposure" class="slider" min="0.5" max="1.8" step="0.02" value="1.0" oninput="applyTextureColorTuning()">
                    <span class="value-display" id="val-color-exposure">1.00x</span>
                </div>

                <!-- Texture Contrast -->
                <div class="setting-row">
                    <span class="setting-label" title="Độ tương phản vân da và nếp gấp giải phẫu">🌓 Tương Phản Vân Da (Contrast)</span>
                    <input type="range" id="color-contrast" class="slider" min="0.5" max="1.8" step="0.02" value="1.0" oninput="applyTextureColorTuning()">
                    <span class="value-display" id="val-color-contrast">1.00x</span>
                </div>

                <!-- Skin Warmth / Temperature -->
                <div class="setting-row">
                    <span class="setting-label" title="Kéo sang phải để da hồng hào ấm áp (+), kéo sang trái để làm dịu sắc đỏ (-)">🌡️ Độ Ấm Da (Warmth)</span>
                    <input type="range" id="color-warmth" class="slider" min="-50" max="50" step="1" value="0" oninput="applyTextureColorTuning()">
                    <span class="value-display" id="val-color-warmth">0</span>
                </div>

                <!-- Tint / Rosy Balance -->
                <div class="setting-row">
                    <span class="setting-label" title="Cân bằng sắc tố Hồng - Lục, khử ánh vàng chanh của video iPhone 4K">🌸 Sắc Hồng (Tint / Rosy)</span>
                    <input type="range" id="color-tint" class="slider" min="-50" max="50" step="1" value="0" oninput="applyTextureColorTuning()">
                    <span class="value-display" id="val-color-tint">0</span>
                </div>

                <!-- Quick Presets -->
                <div style="margin-top: 6px;">
                    <div class="setting-label" style="margin-bottom: 5px; font-size: 11px; color: #f9a8d4;">🎯 Cấu Hình Màu Nhanh (1-Click Presets):</div>
                    <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 5px;">
                        <button type="button" class="light-preset-btn" onclick="setColorPreset('baby')" title="Khôi phục da em bé hồng hào tự nhiên, đặc trị video 4K HDR nhợt nhạt">👶 Da Bé Hồng Hào</button>
                        <button type="button" class="light-preset-btn" onclick="setColorPreset('warm')" title="Tông ấm tự nhiên cho da châu Á">🌅 Da Tông Ấm</button>
                        <button type="button" class="light-preset-btn" onclick="setColorPreset('vivid')" title="Tăng tương phản và độ tươi nét cao">⚡ Tươi Tắn & Nét</button>
                        <button type="button" class="light-preset-btn" onclick="setColorPreset('neutral')" title="Khôi phục màu gốc ban đầu">🔄 Khôi Phục Gốc</button>
                    </div>
                </div>
            </div>

            <!-- Reset button -->
            <div style="margin-top: 8px; text-align: center;">
                <button onclick="resetLightingSettings()" style="width: 100%; background: rgba(255,255,255,0.1); border: 1px solid rgba(255,255,255,0.2); color: #e2e8f0; border-radius: 8px; padding: 6px 10px; font-size: 11.5px; font-weight: 600; cursor: pointer; transition: all 0.2s;">
                    🔄 Khôi Phục Mặc Định Chuẩn Y Khoa
                </button>
            </div>
        </div>
        <!-- 3D CROP & RIM REMOVAL STUDIO PANEL -->
        <div class="crop-panel" id="crop-panel">
            <div class="panel-header" style="color: #f59e0b; border-color: rgba(245, 158, 11, 0.4); display:flex; align-items:center; justify-content:space-between; cursor:move;" title="Kéo để di chuyển | Nhấp đúp để thu nhỏ">
                <span style="font-weight:700; font-size:12.5px; display:flex; align-items:center; gap:6px; pointer-events:none;">
                    <i class="material-icons" style="font-size:18px;">crop</i> ✂️ CẮT GỌT 3 CHIỀU THỦ CÔNG
                </span>
                <div style="display:flex; align-items:center; gap:6px;">
                    <button type="button" class="minimize-panel-btn" onclick="toggleMinimizePanel('crop-panel')" title="Thu nhỏ / Phóng to (Double-click)">−</button>
                    <button type="button" class="close-panel-btn" onclick="toggleCropPanel()" title="Đóng">×</button>
                </div>
            </div>
            <!-- Quick Instructions -->
            <div style="font-size: 11px; color: #94a3b8; line-height: 1.4; background: rgba(0,0,0,0.3); padding: 5px 8px; border-radius: 6px; border-left: 3px solid #f59e0b;">
                💡 <b>Kéo trực tiếp 6 tay cầm 3D</b> trên mô hình để cắt gọt, hoặc tinh chỉnh số đo milimét các trục bên dưới:
            </div>
            <!-- Real-time Metric Bounding Box Info -->
            <div style="background: rgba(15, 23, 42, 0.85); border: 1px solid rgba(245, 158, 11, 0.4); border-radius: 8px; padding: 7px 9px; font-size: 11px;">
                <div style="display:flex; justify-content:space-between; color:#fcd34d; font-weight:700; margin-bottom:4px;">
                    <span>📐 Kích Thước Hộp Cắt 3D:</span>
                    <span id="crop-box-vol">0 cm³</span>
                </div>
                <div style="display:grid; grid-template-columns: 1fr 1fr 1fr; gap: 4px; color:#e2e8f0; font-size:10.5px; text-align:center;">
                    <div style="background:rgba(239,68,68,0.18); border:1px solid rgba(239,68,68,0.45); border-radius:4px; padding:3px 2px;">
                        <span style="color:#f87171; font-weight:700;">Rộng (X)</span><br><b id="val-box-w">0 mm</b>
                    </div>
                    <div style="background:rgba(16,185,129,0.18); border:1px solid rgba(16,185,129,0.45); border-radius:4px; padding:3px 2px;">
                        <span style="color:#4ade80; font-weight:700;">Cao (Y)</span><br><b id="val-box-h">0 mm</b>
                    </div>
                    <div style="background:rgba(6,182,212,0.18); border:1px solid rgba(6,182,212,0.45); border-radius:4px; padding:3px 2px;">
                        <span style="color:#67e8f9; font-weight:700;">Sâu (Z)</span><br><b id="val-box-d">0 mm</b>
                    </div>
                </div>
            </div>
            <!-- Quick Presets -->
            <div>
                <div class="setting-label" style="margin-bottom: 4px; font-size: 11px; color: #fcd34d;">⚡ Cấu Hình Cắt Nhanh (Presets)</div>
                <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 4px;">
                    <button type="button" class="light-preset-btn" onclick="applyCropPreset('tight_face')">🎯 Mặt Chuẩn VSP</button>
                    <button type="button" class="light-preset-btn" onclick="applyCropPreset('neck_back')">👤 Cắt Cổ & Gáy</button>
                    <button type="button" class="light-preset-btn" onclick="applyCropPreset('nasolabial')">👃 Vùng Mũi - Môi</button>
                    <button type="button" class="light-preset-btn" onclick="applyCropPreset('full')">🔄 Toàn Bộ 100%</button>
                </div>
            </div>
            <!-- 6-Plane Controls Grouped by Axis -->
            <div style="display:flex; flex-direction:column; gap:5px;">
                <!-- TRỤC X: Trái - Phải -->
                <div style="background:rgba(239,68,68,0.08); border:1px solid rgba(239,68,68,0.3); border-radius:6px; padding:5px 7px;">
                    <div style="color:#f87171; font-weight:700; font-size:10.5px; margin-bottom:2px; display:flex; justify-content:space-between;">
                        <span>🔴 TRỤC X (TRÁI ↔ PHẢI)</span>
                        <span id="crop-x-range-display">0 ~ 0 mm</span>
                    </div>
                    <div class="setting-row" style="padding:1px 0;">
                        <span class="setting-label" style="font-size:10.5px;">← X-Min (Trái)</span>
                        <input type="range" id="crop-x-min" class="slider" min="-150" max="0" step="0.5" value="-100" oninput="onCropGizmoSliderChange()">
                        <span class="value-display" id="val-crop-x-min">-0 mm</span>
                    </div>
                    <div class="setting-row" style="padding:1px 0;">
                        <span class="setting-label" style="font-size:10.5px;">X-Max (Phải) →</span>
                        <input type="range" id="crop-x-max" class="slider" min="0" max="150" step="0.5" value="100" oninput="onCropGizmoSliderChange()">
                        <span class="value-display" id="val-crop-x-max">+0 mm</span>
                    </div>
                </div>
                <!-- TRỤC Y: Cổ - Đỉnh Trán -->
                <div style="background:rgba(16,185,129,0.08); border:1px solid rgba(16,185,129,0.3); border-radius:6px; padding:5px 7px;">
                    <div style="color:#4ade80; font-weight:700; font-size:10.5px; margin-bottom:2px; display:flex; justify-content:space-between;">
                        <span>🟢 TRỤC Y (CẰM/CỔ ↔ ĐỈNH TRÁN)</span>
                        <span id="crop-y-range-display">0 ~ 0 mm</span>
                    </div>
                    <div class="setting-row" style="padding:1px 0;">
                        <span class="setting-label" style="font-size:10.5px;">↓ Y-Min (Cổ / Cằm)</span>
                        <input type="range" id="crop-y-min" class="slider" min="-150" max="0" step="0.5" value="-100" oninput="onCropGizmoSliderChange()">
                        <span class="value-display" id="val-crop-y-min">-0 mm</span>
                    </div>
                    <div class="setting-row" style="padding:1px 0;">
                        <span class="setting-label" style="font-size:10.5px;">Y-Max (Đỉnh Trán) ↑</span>
                        <input type="range" id="crop-y-max" class="slider" min="0" max="150" step="0.5" value="100" oninput="onCropGizmoSliderChange()">
                        <span class="value-display" id="val-crop-y-max">+0 mm</span>
                    </div>
                </div>
                <!-- TRỤC Z: Sau Gáy - Đỉnh Mũi -->
                <div style="background:rgba(6,182,212,0.08); border:1px solid rgba(6,182,212,0.3); border-radius:6px; padding:5px 7px;">
                    <div style="color:#67e8f9; font-weight:700; font-size:10.5px; margin-bottom:2px; display:flex; justify-content:space-between;">
                        <span>🔵 TRỤC Z (GÁY ↔ ĐỈNH MŨI)</span>
                        <span id="crop-z-range-display">0 ~ 0 mm</span>
                    </div>
                    <div class="setting-row" style="padding:1px 0;">
                        <span class="setting-label" style="font-size:10.5px;">↙ Z-Min (Gáy / Sau)</span>
                        <input type="range" id="crop-z-min" class="slider" min="-150" max="0" step="0.5" value="-100" oninput="onCropGizmoSliderChange()">
                        <span class="value-display" id="val-crop-z-min">-0 mm</span>
                    </div>
                    <div class="setting-row" style="padding:1px 0;">
                        <span class="setting-label" style="font-size:10.5px;">Z-Max (Mũi / Trước) ↗</span>
                        <input type="range" id="crop-z-max" class="slider" min="0" max="150" step="0.5" value="100" oninput="onCropGizmoSliderChange()">
                        <span class="value-display" id="val-crop-z-max">+0 mm</span>
                    </div>
                </div>
            </div>
            <!-- Display & Peeling Options -->
            <div style="background:rgba(0,0,0,0.25); border-radius:6px; padding:5px 7px; font-size:10.5px; display:flex; flex-direction:column; gap:3px;">
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <span>📦 Hiện Khung Hộp 3D</span>
                    <input type="checkbox" id="crop-show-box" checked onchange="toggleCropBoxVisibility(this.checked)">
                </div>
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <span>🎮 Hiện 6 Tay Cầm Kéo 3D</span>
                    <input type="checkbox" id="crop-show-handles" checked onchange="toggleCropHandlesVisibility(this.checked)">
                </div>
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <span>✂️ Cắt Xem Trước Trực Tiếp</span>
                    <input type="checkbox" id="crop-live-preview" checked onchange="toggleCropLivePreview(this.checked)">
                </div>
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <span>🧹 Bóc Tách Viền Rìa Rác</span>
                    <select id="crop-peel-loops" style="background:#1e293b; color:#fff; border:1px solid #475569; border-radius:4px; padding:1px 3px; font-size:10.5px;" onchange="onCropGizmoSliderChange()">
                        <option value="0">0 (Không bóc)</option>
                        <option value="1">1 vòng (Xóa nhẹ)</option>
                        <option value="2" selected>2 vòng (Chuẩn VSP)</option>
                        <option value="3">3 vòng (Làm sạch sâu)</option>
                    </select>
                </div>
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <span>✨ Cắt Phẳng Mịn (Anti-Jagged)</span>
                    <input type="checkbox" id="crop-anti-jagged" checked title="Cắt phẳng giải phẫu chính xác, triệt tiêu hoàn toàn đường cắt răng cưa">
                </div>
            </div>
<!-- Action Buttons -->
            <div style="display:flex; flex-direction:column; gap:5px; margin-top:3px;">
                <button type="button" onclick="executeGeometryCrop()" style="width:100%; background:linear-gradient(135deg, #d97706, #b45309); border:1px solid #fcd34d; color:#ffffff; border-radius:7px; padding:8px 10px; font-size:11.5px; font-weight:700; cursor:pointer; display:flex; align-items:center; justify-content:center; gap:5px; box-shadow:0 2px 8px rgba(217,119,6,0.5);">
                    <i class="material-icons" style="font-size:17px;">content_cut</i> ✂️ Áp Dụng Cắt Hình Học (Apply)
                </button>
                <div style="display:grid; grid-template-columns:1fr 1fr; gap:5px;">
                    <button type="button" onclick="invertCropSelection()" style="background:rgba(255,255,255,0.08); border:1px solid rgba(255,255,255,0.2); color:#cbd5e1; border-radius:6px; padding:5px; font-size:10.5px; font-weight:600; cursor:pointer;">
                        🔄 Đảo Ngược
                    </button>
                    <button type="button" onclick="restoreOriginalFullMesh()" style="background:rgba(255,255,255,0.08); border:1px solid rgba(255,255,255,0.2); color:#cbd5e1; border-radius:6px; padding:5px; font-size:10.5px; font-weight:600; cursor:pointer;">
                        ↩️ Khôi Phục Gốc
                    </button>
                </div>
                <div style="display:grid; grid-template-columns:1fr; gap:5px;">
                    <button type="button" onclick="downloadCurrentCroppedOBJ()" style="background:rgba(16,185,129,0.2); border:1px solid #10b981; color:#6ee7b7; border-radius:6px; padding:5px; font-size:11px; font-weight:700; cursor:pointer; display:flex; align-items:center; justify-content:center; gap:4px;">
                        <i class="material-icons" style="font-size:16px;">download</i> 💾 Tải Về File (.OBJ)
                    </button>
                </div>
            </div>
            <div id="crop-status-msg" style="font-size:10.5px; color:#10b981; margin-top:2px; text-align:center; display:none;"></div>
        </div>
        <!-- 3D PHOTOSHOP HEALING BRUSH STUDIO PANEL -->
        <div class="heal-panel" id="heal-panel">
            <div class="panel-header" style="color: #a78bfa; border-color: rgba(167, 139, 250, 0.4); display:flex; align-items:center; justify-content:space-between; cursor:move;" title="Kéo để di chuyển | Nhấp đúp để thu nhỏ">
                <span style="font-weight:700; font-size:12px; display:flex; align-items:center; gap:5px; pointer-events:none;">
                    <i class="material-icons" style="font-size:17px; color: #a78bfa;">healing</i> 🩹 HEALING BRUSH 3D
                </span>
                <div style="display:flex; align-items:center; gap:6px;">
                    <button type="button" class="minimize-panel-btn" onclick="toggleMinimizePanel('heal-panel')" title="Thu nhỏ / Phóng to (Double-click)">−</button>
                    <button type="button" class="close-panel-btn" onclick="toggleHealPanel()" title="Đóng">×</button>
                </div>
            </div>
            <!-- Quick Instructions -->
            <div style="font-size: 11px; color: #cbd5e1; line-height: 1.45; background: rgba(0,0,0,0.35); padding: 7px 9px; border-radius: 8px; border-left: 3px solid #8b5cf6;">
                💡 <b>Chuẩn Photoshop Healing Brush 3D</b>: Tái tạo ánh sáng nền (Harmonic Poisson), hòa viền mượt và cấy vân da thật để triệt tiêu vệt tem ArUco.
            </div>
            <!-- Healing Mode Selector (4 modes) -->
            <div>
                <div class="setting-label" style="margin-bottom: 6px; font-size: 11px; color: #c4b5fd; text-transform:uppercase; letter-spacing:0.5px;">🛠️ Chọn Chế Độ Chữa Lành:</div>
                <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 6px;">
                    <button class="heal-mode-btn active" id="btn-heal-spot" onclick="setHealMode('spot')" title="Vá điểm tự động: Tự động phân tích viền, tái tạo ánh sáng và vân da tự nhiên (Content-Aware)">
                        🩹 Spot Healing
                    </button>
                    <button class="heal-mode-btn" id="btn-heal-sample" onclick="setHealMode('sample')" title="Healing Brush chuẩn: Giữ Alt + Click chọn vùng da lành, quét cọ để cấy vân da mẫu sang">
                        🎯 Healing Brush
                    </button>
                    <button class="heal-mode-btn" id="btn-heal-blur" onclick="setHealMode('blur')" title="Làm mềm các ranh giới gồ ghề, xóa răng cưa và viền nham nhở">
                        💧 Làm Mịn Viền
                    </button>
                    <button class="heal-mode-btn" id="btn-heal-weld" onclick="setHealMode('weld')" title="Thư giãn các đỉnh 3D lồi lõm hoặc gờ trán, làm phẳng bề mặt lưới giải phẫu">
                        📐 Hàn Lưới 3D
                    </button>
                </div>
            </div>
            <!-- Healing Brush Source Sampling Card (visible when in 'sample' mode) -->
            <div id="heal-sample-card" style="display: none; background: rgba(30, 27, 75, 0.6); border: 1px solid rgba(167, 139, 250, 0.4); border-radius: 8px; padding: 8px 10px;">
                <div style="display:flex; align-items:center; justify-content:space-between; margin-bottom: 6px;">
                    <span style="font-size: 11px; color: #e2e8f0; font-weight:600; display:flex; align-items:center; gap:5px;">
                        🎯 Vùng Da Mẫu (Source):
                    </span>
                    <button type="button" onclick="activateSourceSampler()" style="background: rgba(139, 92, 246, 0.3); border: 1px solid #8b5cf6; color: #ddd6fe; border-radius: 6px; padding: 3px 8px; font-size: 10.5px; font-weight: 600; cursor: pointer;">
                        🎯 Lấy Mẫu (Alt+Click)
                    </button>
                </div>
                <div style="display:flex; align-items:center; gap:10px;">
                    <canvas id="heal-source-preview" width="36" height="36" style="border-radius:6px; border:1.5px solid #a78bfa; background:#2e1065; box-shadow:0 2px 6px rgba(0,0,0,0.5);"></canvas>
                    <div style="font-size: 10.5px; color: #94a3b8; line-height: 1.35;" id="heal-source-status">
                        Giữ phím <b>Alt</b> và click lên vùng da đẹp bất kỳ trên mặt 3D để ghim nguồn mẫu.
                    </div>
                </div>
            </div>
            <!-- Brush Size (Radius) Slider -->
            <div class="setting-row" style="padding: 3px 0;">
                <span class="setting-label" style="font-size: 11.5px; color: #e2e8f0;">⭕ Cỡ Cọ (Size):</span>
                <input type="range" id="heal-radius" class="slider" min="5" max="55" step="1" value="18" oninput="onHealParamChange()" style="flex:1; margin: 0 10px;">
                <span class="value-display" id="val-heal-radius" style="min-width: 45px; text-align:right; font-weight:700; color:#a78bfa;">18 mm</span>
            </div>
            <!-- Hardness Slider (Photoshop Hardness) -->
            <div class="setting-row" style="padding: 3px 0;">
                <span class="setting-label" style="font-size: 11.5px; color: #e2e8f0;">🪶 Độ Cứng Biên (Hardness):</span>
                <input type="range" id="heal-hardness" class="slider" min="0" max="100" step="5" value="35" oninput="onHealParamChange()" style="flex:1; margin: 0 10px;">
                <span class="value-display" id="val-heal-hardness" style="min-width: 45px; text-align:right; font-weight:700; color:#a78bfa;">35%</span>
            </div>
            <!-- Strength / Flow Slider -->
            <div class="setting-row" style="padding: 3px 0;">
                <span class="setting-label" style="font-size: 11.5px; color: #e2e8f0;">⚡ Lực Chữa Lành (Flow):</span>
                <input type="range" id="heal-strength" class="slider" min="10" max="100" step="5" value="85" oninput="onHealParamChange()" style="flex:1; margin: 0 10px;">
                <span class="value-display" id="val-heal-strength" style="min-width: 45px; text-align:right; font-weight:700; color:#a78bfa;">85%</span>
            </div>
            <!-- Action Buttons: Undo & Reset -->
            <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 6px; margin-top: 4px;">
                <button type="button" id="btn-heal-undo" onclick="undoHeal()" style="background: rgba(239, 68, 68, 0.2); border: 1px solid rgba(239, 68, 68, 0.4); color: #fca5a5; border-radius: 8px; padding: 7px; font-size: 11px; font-weight: 600; cursor: pointer; display:flex; align-items:center; justify-content:center; gap:4px;">
                    <i class="material-icons" style="font-size:15px;">undo</i> Hoàn Tác (Ctrl+Z)
                </button>
                <button type="button" onclick="resetHealModifications()" style="background: rgba(255, 255, 255, 0.08); border: 1px solid rgba(255, 255, 255, 0.2); color: #cbd5e1; border-radius: 8px; padding: 7px; font-size: 11px; font-weight: 600; cursor: pointer; display:flex; align-items:center; justify-content:center; gap:4px;">
                    <i class="material-icons" style="font-size:15px;">restart_alt</i> Khôi Phục Gốc
                </button>
            </div>

            <!-- Export / Download Section -->
            <div style="margin-top: 5px; border-top: 1px dashed rgba(167, 139, 250, 0.3); padding-top: 7px; display: grid; grid-template-columns: 1fr 1fr; gap: 6px;">
                <button type="button" onclick="downloadHealedTexture()" style="background: linear-gradient(135deg, rgba(16, 185, 129, 0.25), rgba(5, 150, 105, 0.35)); border: 1px solid #10b981; color: #a7f3d0; border-radius: 8px; padding: 7px; font-size: 11px; font-weight: 600; cursor: pointer; display:flex; align-items:center; justify-content:center; gap:4px;">
                    <i class="material-icons" style="font-size:15px;">image</i> Tải Texture (.png)
                </button>
                <button type="button" onclick="downloadHealedOBJ()" style="background: linear-gradient(135deg, rgba(99, 102, 241, 0.25), rgba(79, 70, 229, 0.35)); border: 1px solid #818cf8; color: #e0e7ff; border-radius: 8px; padding: 7px; font-size: 11px; font-weight: 600; cursor: pointer; display:flex; align-items:center; justify-content:center; gap:4px;">
                    <i class="material-icons" style="font-size:15px;">view_in_ar</i> Tải File (.OBJ)
                </button>
            </div>
        </div>
        <!-- 3D DENSE MESH REFINE STUDIO PANEL -->
        <div class="refine-panel" id="refine-panel">
            <div class="panel-header" style="color: #38bdf8; border-color: rgba(56, 189, 248, 0.4); display:flex; align-items:center; justify-content:space-between; cursor:move;" title="Kéo để di chuyển | Nhấp đúp để thu nhỏ">
                <span style="font-weight:700; font-size:12px; display:flex; align-items:center; gap:5px; pointer-events:none;">
                    <i class="material-icons" style="font-size:17px; color: #38bdf8;">auto_awesome</i> ✨ SIÊU MỊN & TĂNG MẬT ĐỘ LƯỚI
                </span>
                <div style="display:flex; align-items:center; gap:6px;">
                    <button type="button" class="minimize-panel-btn" onclick="toggleMinimizePanel('refine-panel')" title="Thu nhỏ / Phóng to (Double-click)">−</button>
                    <button type="button" class="close-panel-btn" onclick="toggleRefinePanel()" title="Đóng">×</button>
                </div>
            </div>
            <!-- Quick Instructions -->
            <div style="font-size: 11px; color: #cbd5e1; line-height: 1.45; background: rgba(0,0,0,0.35); padding: 7px 9px; border-radius: 8px; border-left: 3px solid #06b6d4;">
                💡 <b>Mục đích lâm sàng</b>: Tăng mật độ đa giác gấp 4x hoặc 16x lần, khử hoàn toàn răng cưa và gờ phẳng tam giác, tạo bề mặt da mịn màng hữu cơ mà bảo toàn 100% tỷ lệ 1:1 mm và vân ảnh da thật (UV Texture).
            </div>
            <!-- Mesh Statistics Card -->
            <div style="background: rgba(0,0,0,0.4); border-radius: 8px; padding: 7px 9px; border: 1px solid rgba(56, 189, 248, 0.25); display: flex; flex-direction: column; gap: 4px;">
                <div style="display:flex; justify-content:space-between; align-items:center; font-size:10.5px;">
                    <span style="color:#94a3b8;">Mật độ tam giác:</span>
                    <span id="refine-poly-count" style="color:#38bdf8; font-weight:700; font-family:monospace;">--</span>
                </div>
                <div style="display:flex; justify-content:space-between; align-items:center; font-size:10.5px;">
                    <span style="color:#94a3b8;">Trạng thái lưới:</span>
                    <span id="refine-poly-state" style="color:#a7f3d0; font-weight:600;">Lưới gốc (Original)</span>
                </div>
            </div>
            <!-- Refinement Level Selector -->
            <div>
                <div class="setting-label" style="margin-bottom: 6px; font-size: 11px; color: #7dd3fc; text-transform:uppercase; letter-spacing:0.5px;">⚙️ Cấp Độ Làm Dày Lưới:</div>
                <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 6px;">
                    <button class="refine-level-btn active" id="btn-refine-4x" onclick="setRefineLevel(1)" title="Tăng gấp 4 lần số tam giác (~60k-100k poly), siêu mượt và nhẹ nhàng">
                        💎 Chuẩn Y Khoa (4x)
                    </button>
                    <button class="refine-level-btn" id="btn-refine-16x" onclick="setRefineLevel(2)" title="Tăng gấp 16 lần số tam giác (~200k-400k poly), siêu chi tiết 4K">
                        🔬 Siêu Nét 4K (16x)
                    </button>
                </div>
            </div>
            <!-- Curvature Smoothness Slider -->
            <div class="setting-row" style="margin-top: 1px; padding: 2px 0;">
                <span class="setting-label" style="font-size: 11px; color:#cbd5e1;">Độ Uốn Cong Bề Mặt:</span>
                <input type="range" id="refine-curvature" class="slider" min="0" max="100" step="5" value="65" oninput="updateRefineCurvatureDisplay(this.value)">
                <span class="value-display" id="refine-curvature-val" style="min-width: 32px; font-size: 11px;">65%</span>
            </div>
            <!-- Visual Inspection Modes -->
            <div>
                <div class="setting-label" style="margin-bottom: 6px; font-size: 11px; color: #7dd3fc; text-transform:uppercase; letter-spacing:0.5px;">🔍 Chế Độ Kiểm Tra Trực Quan:</div>
                <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 6px;">
                    <button type="button" class="refine-level-btn" id="btn-refine-wireframe" onclick="toggleRefineWireframe()" title="Bật/Tắt hiển thị khung dây tam giác để thấy mật độ đa giác">
                        🕸️ Khung Dây
                    </button>
                    <button type="button" class="refine-level-btn" id="btn-refine-clay" onclick="toggleRefineClay()" title="Bật/Tắt đổ bóng điêu khắc đất sét để kiểm tra độ lượn sóng giải phẫu">
                        🎭 Đất Sét (Clay)
                    </button>
                </div>
            </div>
                        <!-- Thẻ Tăng Nét Vân Da & Khử Rỗ Chấm Hạt trong Bảng Tinh Chỉnh Refine -->
            <div style="background: rgba(14, 165, 233, 0.12); border: 1px solid rgba(56, 189, 248, 0.35); border-radius: 8px; padding: 7px 9px; display: flex; flex-direction: column; gap: 4px; margin-top: 2px;">
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <span style="font-size: 11px; font-weight: 700; color: #38bdf8; display:flex; align-items:center; gap:4px;">
                        <i class="material-icons" style="font-size:15px; color:#38bdf8;">auto_fix_high</i> ✨ Độ Nét Vân Da & Khử Rỗ Hạt
                    </span>
                    <label class="switch" style="transform: scale(0.85); margin:0;">
                        <input type="checkbox" id="refine-auto-sharpen" class="refine-auto-sharpen-sync" checked onchange="toggleRefineAutoSharpen()">
                        <span class="toggle-slider"></span>
                    </label>
                </div>
                <div style="font-size: 10px; color: #cbd5e1; line-height: 1.35;">
                    💡 <b>Lọc Viền Thông Minh (Edge Coring)</b>: Tăng rõ nét mắt, môi, đường khe hở nhưng giữ da mịn màng, <b>tuyệt đối không bị rỗ chấm hạt</b>.
                </div>
                <!-- Thanh trượt độ nét -->
                <div class="setting-row" style="margin: 0; padding: 1px 0;">
                    <span class="setting-label" style="font-size: 10.5px; color:#e0f2fe;">Độ Nét:</span>
                    <input type="range" class="refine-sharpness-slider-sync slider" id="refine-sharpness-val" min="0" max="100" step="5" value="45" oninput="updateRefineSharpnessDisplay(this.value)">
                    <span class="value-display disp-refine-sharpness-sync" id="disp-refine-sharpness" style="min-width: 32px; font-size: 10.5px;">45%</span>
                </div>
                <!-- 2 Nút Thao Tác Nhanh -->
                <div style="display:grid; grid-template-columns: 1fr 1fr; gap: 4px;">
                    <button type="button" class="btn-instant-sharpen-trigger" onclick="executeInstantTextureSharpen()" style="background:rgba(56, 189, 248, 0.25); border:1px solid #38bdf8; color:#e0f2fe; border-radius:6px; padding:6px 6px; font-size:10px; font-weight:700; cursor:pointer; display:flex; align-items:center; justify-content:center; gap:3px; transition:0.2s;" title="Tăng nét viền giải phẫu không bị rỗ hạt">
                        <i class="material-icons" style="font-size:13px; color:#38bdf8;">bolt</i> ⚡ Tăng Nét Chuẩn
                    </button>
                    <button type="button" class="btn-smooth-denoise-trigger" onclick="executeSmoothSkinDenoise()" style="background:rgba(16, 185, 129, 0.22); border:1px solid #10b981; color:#d1fae5; border-radius:6px; padding:6px 6px; font-size:10px; font-weight:700; cursor:pointer; display:flex; align-items:center; justify-content:center; gap:3px; transition:0.2s;" title="Khử sạch các chấm hạt rỗ và làm mịn mượt bề mặt da">
                        <i class="material-icons" style="font-size:13px; color:#34d399;">spa</i> 🧴 Khử Rỗ & Mịn Da
                    </button>
                </div>
            </div>
            <!-- Action Buttons -->
            <div style="display:flex; flex-direction:column; gap:5px; margin-top:4px;">
                <button type="button" id="btn-refine-apply" onclick="executeMeshRefine()" style="width:100%; background:linear-gradient(135deg, #0284c7, #0369a1); border:1px solid #38bdf8; color:#ffffff; border-radius:8px; padding:8px 10px; font-size:11.5px; font-weight:700; cursor:pointer; display:flex; align-items:center; justify-content:center; gap:5px; box-shadow:0 2px 10px rgba(2,132,199,0.5);">
                    <i class="material-icons" style="font-size:16px;">auto_awesome</i> ✨ Áp Dụng Siêu Mịn Lưới
                </button>
                <div style="display:grid; grid-template-columns:1fr 1fr; gap:6px;">
                    <button type="button" onclick="restorePreRefineMesh()" style="background:rgba(255,255,255,0.08); border:1px solid rgba(255,255,255,0.2); color:#cbd5e1; border-radius:8px; padding:6px; font-size:11px; font-weight:600; cursor:pointer; display:flex; align-items:center; justify-content:center; gap:4px;">
                        <i class="material-icons" style="font-size:15px;">undo</i> Hoàn Tác
                    </button>
                    <button type="button" onclick="downloadCurrentCroppedOBJ()" style="background:linear-gradient(135deg, rgba(16,185,129,0.25), rgba(5,150,105,0.35)); border:1px solid #10b981; color:#a7f3d0; border-radius:8px; padding:6px; font-size:11px; font-weight:600; cursor:pointer; display:flex; align-items:center; justify-content:center; gap:4px;">
                        <i class="material-icons" style="font-size:15px;">download</i> Tải OBJ
                    </button>
                </div>
            </div>
                        <!-- Color & Lighting Quick Shortcut -->
            <div style="margin-top: 6px; padding-top: 6px; border-top: 1px dashed rgba(56, 189, 248, 0.3);">
                <div class="setting-label" style="margin-bottom: 4px; font-size: 11px; color: #7dd3fc; text-transform:uppercase; letter-spacing:0.5px;">🎨 Tinh Chỉnh Màu Sắc & Tông Da:</div>
                <button type="button" onclick="toggleLightingPanel();" style="width:100%; background:rgba(244, 114, 182, 0.15); border:1px solid #f472b6; color:#fbcfe8; border-radius:8px; padding:6px; font-size:11px; font-weight:600; cursor:pointer; display:flex; align-items:center; justify-content:center; gap:5px;">
                    <i class="material-icons" style="font-size:15px; color:#f472b6;">palette</i> 🎨 Mở Bảng Tinh Chỉnh Màu Sắc & Ánh Sáng
                </button>
            </div>
            <div id="refine-status-msg" style="font-size:10.5px; color:#38bdf8; margin-top:2px; text-align:center; display:none;"></div>
        </div>
        <!-- SETTINGS PANEL -->
    <div class="settings-panel" id="settings">
            <div class="panel-header" style="cursor:move;" title="Kéo để di chuyển | Nhấp đúp để thu nhỏ">
                <span id="tool-name" style="pointer-events:none;">TOOL SETTINGS</span>
                <div style="display:flex; align-items:center; gap:6px;">
                    <button type="button" class="minimize-panel-btn" onclick="toggleMinimizePanel('settings')" title="Thu nhỏ / Phóng to (Double-click)">−</button>
                    <button type="button" class="close-panel-btn" onclick="toggleSettingsPanel()" title="Hide Settings">×</button>
                </div>
            </div>
            <!-- DISTANCE MEASUREMENT MODE SWITCHER -->
            <div id="dist-mode-switcher" style="display: none; margin: 4px 0 10px 0; background: rgba(0,0,0,0.5); border-radius: 8px; padding: 6px; border: 1px solid rgba(255,255,255,0.15);">
                <div style="font-size: 10px; color: #94a3b8; font-weight: 700; text-transform: uppercase; margin-bottom: 6px; letter-spacing: 0.5px;">Loại thước đo khoảng cách:</div>
                <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 6px;">
                    <button type="button" id="btn-mode-direct" onclick="selectTool('direct-distance')" style="padding: 7px 4px; font-size: 11px; font-weight: 700; border-radius: 6px; border: 1px solid #06b6d4; background: rgba(6, 182, 212, 0.25); color: #67e8f9; cursor: pointer; display: flex; align-items: center; justify-content: center; gap: 4px;">
                        <i class="material-icons" style="font-size: 16px;">straighten</i> Thẳng 3D
                    </button>
                    <button type="button" id="btn-mode-surface" onclick="selectTool('distance')" style="padding: 7px 4px; font-size: 11px; font-weight: 700; border-radius: 6px; border: 1px solid rgba(255,255,255,0.2); background: rgba(255,255,255,0.06); color: #cbd5e1; cursor: pointer; display: flex; align-items: center; justify-content: center; gap: 4px;">
                        <i class="material-icons" style="font-size: 16px;">gesture</i> Ôm sát da
                    </button>
                </div>
            </div>
            <div>
                <div class="setting-label" style="margin-bottom: 8px;">Surgical Marker Color</div>
                <div class="color-presets">
                    <div class="color-preset active" style="background: #9C27B0;" data-color="#9C27B0" onclick="setColor(this)"></div>
                    <div class="color-preset" style="background: #E91E63;" data-color="#E91E63" onclick="setColor(this)"></div>
                    <div class="color-preset" style="background: #2196F3;" data-color="#2196F3" onclick="setColor(this)"></div>
                    <div class="color-preset" style="background: #4CAF50;" data-color="#4CAF50" onclick="setColor(this)"></div>
                    <div class="color-preset" style="background: #FF9800;" data-color="#FF9800" onclick="setColor(this)"></div>
                    <div class="color-preset" style="background: #F44336;" data-color="#F44336" onclick="setColor(this)"></div>
                    <div class="color-preset" style="background: #00BCD4;" data-color="#00BCD4" onclick="setColor(this)"></div>
                    <div class="color-preset" style="background: #FFEB3B;" data-color="#FFEB3B" onclick="setColor(this)"></div>
                    <div class="color-preset" style="background: #FFFFFF;" data-color="#FFFFFF" onclick="setColor(this)"></div>
                    <div class="color-preset" style="background: #000000;" data-color="#000000" onclick="setColor(this)"></div>
                </div>
            </div>
            
            <div class="setting-row">
                <span class="setting-label">Line Width</span>
                <input type="range" id="p-width" class="slider" min="0.001" max="0.008" step="0.0005" value="0.002" oninput="updateSettings()">
                <span class="value-display" id="width-val">2</span>
            </div>
            
            <div class="setting-row" id="eraser-size-row" style="display:none;">
                <span class="setting-label">Eraser Size</span>
                <input type="range" id="p-eraser" class="slider" min="0.02" max="0.15" step="0.01" value="0.05" oninput="updateSettings()">
                <span class="value-display" id="eraser-val">5</span>
            </div>
            
            <div class="setting-row">
                <span class="setting-label">Opacity</span>
                <input type="range" id="p-opacity" class="slider" min="0.3" max="1" step="0.1" value="0.95" oninput="updateSettings()">
                <span class="value-display" id="opacity-val">0.95</span>
            </div>
            
            <div class="setting-row">
                <span class="setting-label">Surface Offset</span>
                <input type="range" id="p-offset" class="slider" min="0.00001" max="0.001" step="0.00001" value="0.0001" oninput="updateSettings()">
                <span class="value-display" id="offset-val">0.0001</span>
            </div>
            
            <div class="setting-row">
                <span class="setting-label">Auto-Calc Area</span>
                <label class="switch">
                    <input type="checkbox" id="p-auto-area" checked onchange="updateSettings()">
                    <span class="toggle-slider"></span>
                </label>
            </div>
            
            <div id="measure-box" style="display:none;">
                <div class="measurement-box">
                    <div class="measurement-label" id="measure-label">KẾT QUẢ ĐO ĐẠC 3D</div>
                    
                    <!-- Dual measurement display for distance rulers -->
                    <div id="dual-dist-panel" style="margin: 8px 0; display: flex; flex-direction: column; gap: 6px;">
                        <div style="display: flex; justify-content: space-between; align-items: center; background: rgba(6, 182, 212, 0.15); padding: 5px 8px; border-radius: 6px; border-left: 3px solid #06b6d4;">
                            <span style="font-size: 11px; color: #67e8f9; font-weight: 600;">📏 Thẳng ngắn nhất:</span>
                            <span id="val-direct-dist" style="font-size: 13px; font-weight: 700; color: #22d3ee; font-family: monospace;">0.00 mm</span>
                        </div>
                        <div style="display: flex; justify-content: space-between; align-items: center; background: rgba(16, 185, 129, 0.15); padding: 5px 8px; border-radius: 6px; border-left: 3px solid #10b981;">
                            <span style="font-size: 11px; color: #6ee7b7; font-weight: 600;">〰️ Ôm sát bề mặt:</span>
                            <span id="val-surface-dist" style="font-size: 13px; font-weight: 700; color: #34d399; font-family: monospace;">0.00 mm</span>
                        </div>
                        <div style="display: flex; justify-content: space-between; align-items: center; background: rgba(245, 158, 11, 0.15); padding: 4px 8px; border-radius: 6px; border-left: 3px solid #f59e0b;">
                            <span style="font-size: 10px; color: #fde68a;">📈 Chênh lệch độ cong (Δ):</span>
                            <span id="val-delta-dist" style="font-size: 11px; font-weight: 600; color: #fbbf24; font-family: monospace;">+0.00 mm</span>
                        </div>
                    </div>
                    <!-- Single value display for angle / backward compatibility -->
                    <div class="measurement-value" id="measure-value" style="margin-top: 4px; display: none;">0.0 mm</div>
                    
                    <div style="margin-top: 8px; padding-top: 6px; border-top: 1px solid rgba(255,255,255,0.25); display: flex; align-items: center; justify-content: space-between; gap: 6px;">
                        <span style="font-size: 11px; font-weight: 600;">Tỷ lệ:</span>
                        <input type="number" id="live-scale-input" value="{scale_factor:.4f}" step="0.05" style="width: 72px; background: rgba(0,0,0,0.35); border: 1px solid rgba(255,255,255,0.4); color: #fff; font-size: 11px; border-radius: 4px; padding: 2px 4px; text-align: center; font-weight: bold;" oninput="updateLiveScale(this.value)">
                        <button onclick="resetLiveScale()" style="background: rgba(255,255,255,0.25); border: 1px solid rgba(255,255,255,0.4); color: #fff; border-radius: 4px; font-size: 10px; padding: 3px 6px; cursor: pointer; font-weight: bold;" title="Đặt lại chuẩn tỷ lệ 1:1">1:1</button>
                    </div>
                    <div id="scale-badge" style="margin-top: 5px; font-size: 10px; color: #6ee7b7; text-align: center; font-weight: 600;">
                        📏 Chuẩn 1:1 (1 Unit = 1.00 mm)
                    </div>
                </div>
            </div>
        </div> <div id="info-hud" class="info-hud">Select a tool to start</div>
        <!-- EXPORT PANEL -->
        <div class="export-panel">
            <button class="export-btn capture" onclick="captureScreenshot()" title="Copy Screenshot to Clipboard">
                <i class="material-icons">photo_camera</i>
                <span>Screenshot</span>
            </button>
            <button class="export-btn" onclick="exportPDFReport()" title="Export PDF Report">
                <i class="material-icons">picture_as_pdf</i>
                <span>Export PDF</span>
            </button>
            <button class="export-btn save" onclick="saveProject()" title="Save Project & Đồng Nhất Tất Cả Các Tab">
                <i class="material-icons">save</i>
                <span>Save Project</span>
            </button>
        </div>
        
        <!-- TOP FULLSCREEN TOGGLE BUTTON -->
        <button type="button" id="btn-fullscreen-top" onclick="toggleFullScreen()" title="⛶ Toàn màn hình (ESC để thoát)" style="position:absolute; top:14px; right:174px; z-index:100; width:36px; height:36px; border-radius:10px; background:linear-gradient(135deg, rgba(30, 41, 59, 0.92), rgba(15, 23, 42, 0.96)); border:1.5px solid rgba(255,255,255,0.28); color:#38bdf8; display:flex; align-items:center; justify-content:center; cursor:pointer; box-shadow:0 4px 14px rgba(0,0,0,0.45); backdrop-filter:blur(10px); transition:all 0.2s;" onmouseover="this.style.transform='scale(1.08)'; this.style.borderColor='#38bdf8'; this.style.boxShadow='0 6px 18px rgba(56,189,248,0.4)';" onmouseout="this.style.transform='scale(1.0)'; this.style.borderColor='rgba(255,255,255,0.28)'; this.style.boxShadow='0 4px 14px rgba(0,0,0,0.45)';">
            <i class="material-icons" id="top-fullscreen-icon" style="font-size:21px; pointer-events:none;">fullscreen</i>
        </button>

        <!-- VIEW NAVIGATION WITH TOGGLE -->
        <div class="nav-panel" id="nav-panel">
            <div class="nav-header-bar" id="nav-drag-handle" title="Kéo để di chuyển bảng điều hướng | Nhấp đúp để thu gọn">
                <span class="nav-header-title">🧭 ĐIỀU HƯỚNG</span>
                <button type="button" class="nav-toggle-btn" onclick="toggleNavPanel()" title="Thu gọn / Mở rộng bảng điều hướng">
                    <i class="material-icons" id="nav-toggle-icon" style="font-size:15px; pointer-events:none;">remove</i>
                </button>
            </div>
            
            <div class="nav-content" id="nav-content">
                <div class="nav-grid">
                    <div></div>
                    <button type="button" class="nav-btn" onclick="setView('top')" title="Góc nhìn từ trên đỉnh đầu (Top View)">TRÊN</button>
                    <div></div>
                    
                    <button type="button" class="nav-btn" onclick="setView('left')" title="Góc nhìn nghiêng trái (Left Profile)">TRÁI</button>
                    <button type="button" class="nav-btn center" onclick="setView('front')" title="Khôi phục góc nhìn chính diện (Frontal View)">CHÍNH</button>
                    <button type="button" class="nav-btn" onclick="setView('right')" title="Góc nhìn nghiêng phải (Right Profile)">PHẢI</button>
                    
                    <div></div>
                    <button type="button" class="nav-btn" onclick="setView('bottom')" title="Góc nhìn từ dưới cằm lên (Submental View)">DƯỚI</button>
                    <div></div>
                </div>
                
                <div style="height: 1px; background: rgba(255,255,255,0.14); margin: 7px 0;"></div>
                
                <div class="rotate-controls">
                    <div></div>
                    <button type="button" class="rotate-btn" onclick="rotateCamera('up')" title="Nghiêng camera lên trên">
                        <i class="material-icons">arrow_upward</i>
                    </button>
                    <div></div>
                    
                    <button type="button" class="rotate-btn" onclick="rotateCamera('left')" title="Xoay camera sang trái">
                        <i class="material-icons">arrow_back</i>
                    </button>
                    <button type="button" class="rotate-btn" onclick="setView('front')" title="Căn giữa mô hình" style="background:rgba(59,130,246,0.22); border-color:rgba(96,165,250,0.45);">
                        <i class="material-icons" style="font-size:15px; color:#93c5fd;">center_focus_strong</i>
                    </button>
                    <button type="button" class="rotate-btn" onclick="rotateCamera('right')" title="Xoay camera sang phải">
                        <i class="material-icons">arrow_forward</i>
                    </button>
                    
                    <div></div>
                    <button type="button" class="rotate-btn" onclick="rotateCamera('down')" title="Nghiêng camera xuống dưới">
                        <i class="material-icons">arrow_downward</i>
                    </button>
                    <div></div>
                </div>
                
                <div style="height: 1px; background: rgba(255,255,255,0.14); margin: 7px 0;"></div>
                <div style="display: flex; gap: 4px; justify-content: space-between;">
                    <button type="button" class="nav-btn" style="flex: 1; font-size: 9.5px; padding: 5px 2px; line-height: 1.1; display: flex; align-items: center; justify-content: center; gap: 2px;" onclick="flipModel('vertical')" title="Lật dọc 180°"><i class="material-icons" style="font-size: 12px; pointer-events:none;">swap_vert</i> Lật Dọc</button>
                    <button type="button" class="nav-btn" style="flex: 1; font-size: 9.5px; padding: 5px 2px; line-height: 1.1; display: flex; align-items: center; justify-content: center; gap: 2px;" onclick="flipModel('horizontal')" title="Xoay ngang 180°"><i class="material-icons" style="font-size: 12px; pointer-events:none;">sync</i> 180°</button>
                </div>
                <button type="button" class="nav-btn" id="nav-btn-lighting" style="width: 100%; margin-top: 5px; background: linear-gradient(135deg, #1d4ed8, #2563eb); border: 1px solid #60a5fa; color: #ffffff; font-weight: 700; font-size: 10.5px; padding: 6px 4px; border-radius: 7px; display: flex; align-items: center; justify-content: center; gap: 4px; cursor: pointer; box-shadow: 0 3px 10px rgba(37,99,235,0.35);" onclick="toggleLightingPanel()" title="Chỉnh ánh sáng, độ tương phản và độ mịn da">
                    <i class="material-icons" style="font-size: 14px; pointer-events:none;">tune</i> 💡 Ánh Sáng & Da
                </button>
            </div>
        </div>

        <script>
            let camera, controls, scene, renderer, raycaster, mouse;
            let loadedFaceTexture = null;
            let originalFaceMaterialMap = null;
            window.loadedFaceTexture = null;
            let currentZoom = 300; 
            let targetObject = null;
            let currentTool = 'view';
            let SCALE_FACTOR = {scale_factor};
            const SYNC_SERVER_PORT = {sync_port};
            const STUDIO_MODEL_SIG = "{model_sig}";
            let ambientLight, headLight, dirLight1, dirLight2;
            let lightingPanelVisible = false;
            let currentLightPreset = 'daylight';
            let currentRenderMode = 'texture';
            let isSmoothShading = true;
            
            function updateLiveScale(val) {{
                const s = parseFloat(val);
                if (!isNaN(s) && s > 0) {{
                    SCALE_FACTOR = s;
                    const badge = document.getElementById('scale-badge');
                    if (badge) {{
                        badge.innerText = (Math.abs(s - 1.0) < 0.001) ? "📏 Chuẩn 1:1 (1 Unit = 1.00 mm)" : `⚡ Tỷ lệ tùy biến: x${{s.toFixed(4)}}`;
                        badge.style.color = (Math.abs(s - 1.0) < 0.001) ? "#6ee7b7" : "#fde047";
                    }}
                    if (typeof measurements !== 'undefined' && measurements) {{
                        measurements.forEach(m => {{
                            if ((m.type === 'distance' || m.type === 'direct-distance') && m.points && m.points.length === 2) {{
                                const rawDirect = m.points[0].distanceTo(m.points[1]);
                                m.directValue = rawDirect * SCALE_FACTOR;
                                if (m.projected && m.projected.length > 1) {{
                                    let sSum = 0;
                                    for (let i = 0; i < m.projected.length - 1; i++) {{
                                        sSum += m.projected[i].distanceTo(m.projected[i + 1]);
                                    }}
                                    m.surfaceValue = Math.max(sSum * SCALE_FACTOR, m.directValue);
                                }} else {{
                                    m.surfaceValue = m.directValue;
                                }}
                                m.deltaValue = m.surfaceValue - m.directValue;
                                m.value = (m.type === 'direct-distance') ? m.directValue : m.surfaceValue;
                                
                                if (m.labelData && m.labelData.element) {{
                                    const span = m.labelData.element.querySelector('.label-main-val') || m.labelData.element.querySelector('span');
                                    const sub = m.labelData.element.querySelector('.label-sub-val');
                                    if (span) {{
                                        span.innerText = (m.type === 'direct-distance')
                                            ? m.directValue.toFixed(2) + ' mm (Thẳng)'
                                            : m.surfaceValue.toFixed(2) + ' mm (Bề mặt)';
                                    }}
                                    if (sub) {{
                                        sub.innerText = (m.type === 'direct-distance')
                                            ? 'Bề mặt: ' + m.surfaceValue.toFixed(2) + ' mm'
                                            : 'Thẳng: ' + m.directValue.toFixed(2) + ' mm';
                                    }}
                                }}
                            }} else if (m.type === 'area' && m.points2D) {{
                                const areaVirtual = THREE.ShapeUtils.area(m.points2D);
                                m.value = Math.abs(areaVirtual) * SCALE_FACTOR * SCALE_FACTOR;
                                const newText = m.value.toFixed(1) + ' mm²';
                                if (m.labelData && m.labelData.element) {{
                                    const span = m.labelData.element.querySelector('span');
                                    if (span) span.innerText = newText;
                                }}
                            }}
                        }});
                    }}
                }}
            }}
            function resetLiveScale() {{
                const inp = document.getElementById('live-scale-input');
                if (inp) inp.value = "1.0000";
                updateLiveScale(1.0);
            }}
            
            // Drawing State
            let isDrawing = false;
            let drawPoints = [];
            let tempMeshes = [];
            let drawnObjects = [];
            let lastDrawTime = 0;
            let lastEraserMoveTime = 0;
            let lastHealMoveTime = 0;
            
            // Eraser State
            let isErasing = false;
            let eraserRadius = 0.05;
            let eraserCursor = null;
            
            // Annotation State
            let annotationCounter = 1;
            let annotations = [];
            let draggedAnnotation = null;
            let dragOffset = {{ x: 0, y: 0 }};
            let isDraggingAnnotation = false;
            
            // Measurement State
            let measurePoints = [];
            let measureMarkers = [];
            let floatingLabels = []; // Floating measurement labels
            let measurements = []; // Store all measurements for export
            let draggedLabel = null;
            let labelDragOffset = {{ x: 0, y: 0 }};
            
            // iPad touch handling
            let touchStartTime = 0;
            let longPressTimer = null;
            let lastClickTime = 0; // Prevent double-tap
            
            // UI State
            let settingsPanelVisible = false;
            let navPanelExpanded = true;
            
            // Settings
            let settings = {{
                color: 0x9C27B0,
                colorHex: '#9C27B0',
                lineWidth: 0.002,
                opacity: 0.95,
                offsetFactor: 0.0001,
                autoArea: true
            }};
            function init() {{
                if (typeof THREE === 'undefined') {{
                    console.error("Three.js not loaded");
                    document.body.innerHTML = '<div style="color:#f87171;padding:40px;text-align:center;font-family:sans-serif;background:#1a1a1a;min-height:100vh;"><h3>⚠️ Đang kết nối hoặc thư viện 3D WebGL chưa sẵn sàng. Vui lòng thử tải lại trang.</h3></div>';
                    return;
                }}
                scene = new THREE.Scene();
                scene.background = new THREE.Color(0x1a1a1a);
                const canvasH = {height} || window.innerHeight;
                camera = new THREE.PerspectiveCamera(22, window.innerWidth / canvasH, 0.1, 5000);
                renderer = new THREE.WebGLRenderer({{ antialias: true, preserveDrawingBuffer: true, powerPreference: "high-performance" }});
                renderer.setSize(window.innerWidth, canvasH);
                renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
                renderer.outputEncoding = THREE.sRGBEncoding;
                document.body.appendChild(renderer.domElement);
                if (typeof THREE.OrbitControls !== 'undefined') {{
                    controls = new THREE.OrbitControls(camera, renderer.domElement);
                    controls.enableDamping = true;
                    controls.dampingFactor = 0.05;
                }} else {{
                    controls = {{ target: new THREE.Vector3(), update: function() {{}} }};
                }}
                raycaster = new THREE.Raycaster();
                raycaster.params.Line.threshold = 0.5;
                mouse = new THREE.Vector2();
                // EXPOSURE & LIGHTING REFS FOR REAL-TIME INTERACTIVE ADJUSTMENT (CLINICAL SURGICAL STUDIO LIGHTING)
                ambientLight = new THREE.AmbientLight(0xffffff, 0.85);
                scene.add(ambientLight);
                // Headlight gắn trực tiếp vào camera: ánh sáng êm dịu, không gây chói trắng (specular hot-spot)
                headLight = new THREE.DirectionalLight(0xffffff, 0.55);
                headLight.position.set(0, 0, 1);
                camera.add(headLight);
                scene.add(camera);
                // Đèn định hướng bổ trợ tạo khối giải phẫu nổi 3D nhẹ nhàng, cân bằng hai bên mũi
                dirLight1 = new THREE.DirectionalLight(0xffffff, 0.15);
                dirLight1.position.set(100, 50, 150);
                scene.add(dirLight1);
                dirLight2 = new THREE.DirectionalLight(0xf1f5f9, 0.15);
                dirLight2.position.set(-100, 50, 150);
                scene.add(dirLight2);
                // LOAD MODEL & PHOTOREALISTIC HUMAN SKIN TEXTURE
                loadedFaceTexture = null;
                window.loadedFaceTexture = null;
                const embeddedTexB64 = "{b64_tex_val}";
                const texLoader = new THREE.TextureLoader();
                if (embeddedTexB64 && embeddedTexB64.length > 20) {{
                    let mime = "image/png";
                    if (embeddedTexB64.startsWith("/9j/") || embeddedTexB64.includes("data:image/jpeg") || embeddedTexB64.includes("data:image/jpg")) {{
                        mime = "image/jpeg";
                    }}
                    const dataUri = embeddedTexB64.startsWith("data:") ? embeddedTexB64 : ("data:" + mime + ";base64," + embeddedTexB64);
                    try {{
                        loadedFaceTexture = texLoader.load(dataUri, (tex) => {{
                            tex.encoding = THREE.sRGBEncoding;
                            tex.wrapS = THREE.ClampToEdgeWrapping;
                            tex.wrapT = THREE.ClampToEdgeWrapping;
                            if (typeof renderer !== 'undefined' && renderer && renderer.capabilities) {{
                                tex.anisotropy = renderer.capabilities.getMaxAnisotropy();
                            }}
                            tex.minFilter = THREE.LinearMipmapLinearFilter;
                            tex.magFilter = THREE.LinearFilter;
                            tex.generateMipmaps = true;
                            tex.needsUpdate = true;
                            // Tự động khởi tạo HTML5 Canvas để hỗ trợ vá hàn, xóa tem & làm mờ 3D tức thì
                            try {{
                                const img = tex.image;
                                if (img && (img.naturalWidth || img.width)) {{
                                    const cv = document.createElement('canvas');
                                    cv.width = img.naturalWidth || img.width || 1024;
                                    cv.height = img.naturalHeight || img.height || 1024;
                                    const cctx = cv.getContext('2d', {{ willReadFrequently: true }});
                                    cctx.drawImage(img, 0, 0);
                                    window.healCanvas = cv;
                                    window.healCtx = cctx;

                                    if (!window.pristineSkinTextureCanvas) {{
                                        const pcv = document.createElement('canvas');
                                        pcv.width = cv.width;
                                        pcv.height = cv.height;
                                        pcv.getContext('2d', {{ willReadFrequently: true }}).drawImage(cv, 0, 0);
                                        window.pristineSkinTextureCanvas = pcv;
                                    }}
                                    const cTex = new THREE.CanvasTexture(cv);
                                    cTex.encoding = THREE.sRGBEncoding;
                                    cTex.wrapS = THREE.ClampToEdgeWrapping;
                                    cTex.wrapT = THREE.ClampToEdgeWrapping;
                                    if (typeof renderer !== 'undefined' && renderer && renderer.capabilities) {{
                                        cTex.anisotropy = renderer.capabilities.getMaxAnisotropy();
                                    }}
                                    cTex.minFilter = THREE.LinearMipmapLinearFilter;
                                    cTex.magFilter = THREE.LinearFilter;
                                    cTex.generateMipmaps = true;
                                    cTex.needsUpdate = true;
                                    loadedFaceTexture = cTex;
                                    window.loadedFaceTexture = cTex;
                                }}
                            }} catch(errCv) {{
                                console.warn("Heal Canvas init error:", errCv);
                            }}
                            const activeTex = window.loadedFaceTexture || tex;
                            if (targetObject) {{
                                targetObject.traverse((child) => {{
                                    if (child.isMesh && child.material) {{
                                        const hasUV = child.geometry && child.geometry.attributes && child.geometry.attributes.uv && child.geometry.attributes.uv.count > 0;
                                        if (hasUV) {{
                                            child.material.map = activeTex;
                                            child.material.userData.originalMap = activeTex;
                                            child.material.color.setHex(0xffffff);
                                            child.material.vertexColors = false;
                                            child.material.needsUpdate = true;
                                        }}
                                    }}
                                }});
                            }}
                            if (renderer && scene && camera) renderer.render(scene, camera);
                        }});
                        if (loadedFaceTexture) {{
                            loadedFaceTexture.encoding = THREE.sRGBEncoding;
                            loadedFaceTexture.wrapS = THREE.ClampToEdgeWrapping;
                            loadedFaceTexture.wrapT = THREE.ClampToEdgeWrapping;
                        }}
                    }} catch (texErr) {{
                        console.warn("Texture load notice:", texErr);
                    }}
                }}
                // Safe UTF-8 Base64 Decoder (chống lỗi Unicode và lỗi atob)
                function safeB64DecodeUtf8(b64) {{
                    if (!b64 || b64.length === 0) return "";
                    try {{
                        const binStr = atob(b64);
                        const len = binStr.length;
                        const bytes = new Uint8Array(len);
                        for (let i = 0; i < len; i++) bytes[i] = binStr.charCodeAt(i);
                        return new TextDecoder('utf-8').decode(bytes);
                    }} catch(e) {{
                        try {{ return atob(b64); }} catch(err) {{ return ""; }}
                    }}
                }}
                // Adaptive Smooth Normal Computation across shared/coincident vertices
                function computeSmoothNormals(geometry) {{
                    if (!geometry || !geometry.attributes.position) return;
                    if (geometry.index !== null) {{
                        geometry.computeVertexNormals();
                        return;
                    }}
                    const pos = geometry.attributes.position;
                    const posCount = pos.count;
                    const normals = new Float32Array(posCount * 3);
                    // Compute span to adapt precision (meters vs millimeters)
                    let minX = Infinity, minY = Infinity, minZ = Infinity;
                    let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
                    for (let i = 0; i < posCount; i++) {{
                        const x = pos.getX(i), y = pos.getY(i), z = pos.getZ(i);
                        if (x < minX) minX = x; if (x > maxX) maxX = x;
                        if (y < minY) minY = y; if (y > maxY) maxY = y;
                        if (z < minZ) minZ = z; if (z > maxZ) maxZ = z;
                    }}
                    const span = Math.max(maxX - minX, maxY - minY, maxZ - minZ) || 1.0;
                    const prec = span > 10 ? 2 : 5;
                    const posMap = new Map();
                    for (let i = 0; i < posCount; i += 3) {{
                        const ax = pos.getX(i), ay = pos.getY(i), az = pos.getZ(i);
                        const bx = pos.getX(i+1), by = pos.getY(i+1), bz = pos.getZ(i+1);
                        const cx = pos.getX(i+2), cy = pos.getY(i+2), cz = pos.getZ(i+2);
                        const abx = bx - ax, aby = by - ay, abz = bz - az;
                        const acx = cx - ax, acy = cy - ay, acz = cz - az;
                        const nx = aby * acz - abz * acy;
                        const ny = abz * acx - abx * acz;
                        const nz = abx * acy - aby * acx;
                        for (let k = 0; k < 3; k++) {{
                            const vi = i + k;
                            const key = pos.getX(vi).toFixed(prec) + '_' + pos.getY(vi).toFixed(prec) + '_' + pos.getZ(vi).toFixed(prec);
                            let arr = posMap.get(key);
                            if (!arr) {{
                                arr = [];
                                posMap.set(key, arr);
                            }}
                            arr.push(vi, nx, ny, nz);
                        }}
                    }}
                    posMap.forEach((arr) => {{
                        let sumX = 0, sumY = 0, sumZ = 0;
                        for (let j = 0; j < arr.length; j += 4) {{
                            sumX += arr[j + 1];
                            sumY += arr[j + 2];
                            sumZ += arr[j + 3];
                        }}
                        const len = Math.hypot(sumX, sumY, sumZ) || 1.0;
                        const avgX = sumX / len, avgY = sumY / len, avgZ = sumZ / len;
                        for (let j = 0; j < arr.length; j += 4) {{
                            const idx = arr[j] * 3;
                            normals[idx] = avgX;
                            normals[idx + 1] = avgY;
                            normals[idx + 2] = avgZ;
                        }}
                    }});
                    geometry.setAttribute('normal', new THREE.BufferAttribute(normals, 3));
                    geometry.attributes.normal.needsUpdate = true;
                }}
                let materials = null;
                try {{
                    if (typeof THREE.MTLLoader !== 'undefined') {{
                        const rawMTL = safeB64DecodeUtf8("{b64_mtl}");
                        if (rawMTL && rawMTL.trim().length > 0) {{
                            const mtlLoader = new THREE.MTLLoader();
                            materials = mtlLoader.parse(rawMTL);
                            materials.preload();
                            
                            for (const key in materials.materials) {{
                                const mat = materials.materials[key];
                                const phongMat = new THREE.MeshPhongMaterial({{ 
                                    map: loadedFaceTexture || mat.map || null,
                                    side: THREE.DoubleSide,
                                    shininess: 0,
                                    specular: 0x000000,
                                    flatShading: false
                                }});
                                if (phongMat.map) phongMat.map.encoding = THREE.sRGBEncoding;
                                materials.materials[key] = phongMat;
                            }}
                        }}
                    }}
                }} catch (e) {{
                    console.warn("MTL parse notice:", e);
                }}
                // Native High-Speed Inline OBJ Parser with Full VN & Smooth Topology Averaging
                function parseOBJInline(text) {{
                    if (!text || text.length === 0) return new THREE.BufferGeometry();
                    const lines = text.split(String.fromCharCode(10));
                    const rawVertices = [];
                    const rawColors = [];
                    const rawNormals = [];
                    const rawUVs = [];
                    const faceV = [];
                    const faceVT = [];
                    const faceVN = [];
                    for (let i = 0; i < lines.length; i++) {{
                        const line = lines[i].trim();
                        if (!line || line.startsWith('#')) continue;
                        if (line.startsWith('v ')) {{
                            const parts = line.split(/[ 	]+/);
                            rawVertices.push([parseFloat(parts[1]) || 0, parseFloat(parts[2]) || 0, parseFloat(parts[3]) || 0]);
                            if (parts.length >= 7) {{
                                rawColors.push([parseFloat(parts[4]) || 0.85, parseFloat(parts[5]) || 0.75, parseFloat(parts[6]) || 0.65]);
                            }}
                        }} else if (line.startsWith('vn ')) {{
                            const parts = line.split(/[ 	]+/);
                            rawNormals.push([parseFloat(parts[1]) || 0, parseFloat(parts[2]) || 0, parseFloat(parts[3]) || 0]);
                        }} else if (line.startsWith('vt ')) {{
                            const parts = line.split(/[ 	]+/);
                            rawUVs.push([parseFloat(parts[1]) || 0.5, parseFloat(parts[2]) || 0.5]);
                        }} else if (line.startsWith('f ')) {{
                            const parts = line.split(/[ 	]+/).slice(1);
                            if (parts.length >= 3) {{
                                for (let j = 1; j < parts.length - 1; j++) {{
                                    const triParts = [parts[0], parts[j], parts[j + 1]];
                                    for (let k = 0; k < 3; k++) {{
                                        const tp = triParts[k];
                                        const segs = tp.split('/');
                                        const vIdx = parseInt(segs[0]) - 1;
                                        const vtIdx = segs.length > 1 && segs[1] ? (parseInt(segs[1]) - 1) : -1;
                                        const vnIdx = segs.length > 2 && segs[2] ? (parseInt(segs[2]) - 1) : -1;
                                        faceV.push(vIdx);
                                        faceVT.push(vtIdx);
                                        faceVN.push(vnIdx);
                                    }}
                                }}
                            }}
                        }}
                    }}
                    // Precompute smooth vertex normals across rawVertices topology if no VN provided in OBJ
                    const hasOBJNormals = rawNormals.length > 0;
                    let smoothVNormals = null;
                    if (!hasOBJNormals && rawVertices.length > 0) {{
                        smoothVNormals = new Float32Array(rawVertices.length * 3);
                        for (let i = 0; i < faceV.length; i += 3) {{
                            const i0 = faceV[i], i1 = faceV[i + 1], i2 = faceV[i + 2];
                            if (i0 < 0 || i1 < 0 || i2 < 0 || i0 >= rawVertices.length || i1 >= rawVertices.length || i2 >= rawVertices.length) continue;
                            const A = rawVertices[i0], B = rawVertices[i1], C = rawVertices[i2];
                            const abx = B[0] - A[0], aby = B[1] - A[1], abz = B[2] - A[2];
                            const acx = C[0] - A[0], acy = C[1] - A[1], acz = C[2] - A[2];
                            const nx = aby * acz - abz * acy;
                            const ny = abz * acx - abx * acz;
                            const nz = abx * acy - aby * acx;
                            for (const vIdx of [i0, i1, i2]) {{
                                const off = vIdx * 3;
                                smoothVNormals[off] += nx;
                                smoothVNormals[off + 1] += ny;
                                smoothVNormals[off + 2] += nz;
                            }}
                        }}
                        for (let v = 0; v < rawVertices.length; v++) {{
                            const off = v * 3;
                            const nx = smoothVNormals[off], ny = smoothVNormals[off + 1], nz = smoothVNormals[off + 2];
                            const len = Math.hypot(nx, ny, nz) || 1.0;
                            smoothVNormals[off] = nx / len;
                            smoothVNormals[off + 1] = ny / len;
                            smoothVNormals[off + 2] = nz / len;
                        }}
                    }}
                    const positions = [];
                    const colors = [];
                    const uvs = [];
                    const normals = [];
                    const hasColors = rawColors.length === rawVertices.length;
                    for (let i = 0; i < faceV.length; i++) {{
                        const vIdx = faceV[i];
                        if (vIdx < 0 || vIdx >= rawVertices.length) continue;
                        const v = rawVertices[vIdx];
                        positions.push(v[0], v[1], v[2]);
                        if (hasColors) {{
                            const c = rawColors[vIdx];
                            colors.push(c[0], c[1], c[2]);
                        }}
                        const vtIdx = faceVT[i];
                        if (vtIdx >= 0 && vtIdx < rawUVs.length) {{
                            uvs.push(rawUVs[vtIdx][0], rawUVs[vtIdx][1]);
                        }} else {{
                            uvs.push(0.5, 0.5);
                        }}
                        const vnIdx = faceVN[i];
                        if (vnIdx >= 0 && vnIdx < rawNormals.length) {{
                            normals.push(rawNormals[vnIdx][0], rawNormals[vnIdx][1], rawNormals[vnIdx][2]);
                        }} else if (smoothVNormals) {{
                            const off = vIdx * 3;
                            normals.push(smoothVNormals[off], smoothVNormals[off + 1], smoothVNormals[off + 2]);
                        }} else {{
                            normals.push(0, 0, 1);
                        }}
                    }}
                    const geom = new THREE.BufferGeometry();
                    geom.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
                    if (normals.length === positions.length) {{
                        geom.setAttribute('normal', new THREE.Float32BufferAttribute(normals, 3));
                    }}
                    if (uvs.length === (positions.length / 3) * 2 && rawUVs.length > 0) {{
                        geom.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
                    }}
                    let avgB = 0.0;
                    if (colors.length > 0) {{
                        let sum = 0;
                        for (let c = 0; c < colors.length; c++) sum += colors[c];
                        avgB = sum / colors.length;
                    }}
                    if (colors.length === positions.length && avgB > 0.08) {{
                        geom.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3));
                    }}
                    if (!geom.attributes.normal) {{
                        computeSmoothNormals(geom);
                    }}
                    if (geom.attributes.normal) {{
                        geom.userData.smoothNormals = geom.attributes.normal.clone();
                    }}
                    return geom;
                }}
                let object = null;
                const rawOBJText = safeB64DecodeUtf8("{b64_obj}");
                // 1. Thử dùng THREE.OBJLoader nếu có
                if (typeof THREE.OBJLoader !== 'undefined' && rawOBJText && rawOBJText.length > 0) {{
                    try {{
                        const objLoader = new THREE.OBJLoader();
                        if (materials) objLoader.setMaterials(materials);
                        object = objLoader.parse(rawOBJText);
                    }} catch(e) {{
                        console.warn("THREE.OBJLoader parse notice, switching to Native Parser:", e);
                        object = null;
                    }}
                }}
                // 2. Nếu OBJLoader không có hoặc parse rỗng, dùng Native Inline Parser (100% thành công)
                if (!object || !object.children || object.children.length === 0) {{
                    try {{
                        const geom = parseOBJInline(rawOBJText);
                        const hasCols = geom.attributes.color && geom.attributes.color.count > 0;
                        const hasUvs = geom.attributes.uv && geom.attributes.uv.count > 0;
                        const nativeMat = new THREE.MeshPhongMaterial({{
                            map: (hasUvs && loadedFaceTexture) ? loadedFaceTexture : null,
                            vertexColors: (!loadedFaceTexture && hasCols),
                            color: (loadedFaceTexture || hasCols) ? 0xffffff : 0xdeb887,
                            shininess: 0,
                            specular: 0x000000,
                            side: THREE.DoubleSide,
                            flatShading: false
                        }});
                        const meshObj = new THREE.Mesh(geom, nativeMat);
                        object = new THREE.Group();
                        object.add(meshObj);
                    }} catch(nativeErr) {{
                        console.error("Native OBJ parse error:", nativeErr);
                        object = new THREE.Group();
                    }}
                }}
                // Smooth shading & Photorealistic Skin Shader Mapping
                let hasValidGeometry = false;
                object.traverse((child) => {{
                    if (child.isMesh) {{
                        if (child.geometry && child.geometry.attributes && child.geometry.attributes.position && child.geometry.attributes.position.count > 0) {{
                            hasValidGeometry = true;
                            const pos = child.geometry.attributes.position;
                            for (let i = 0; i < pos.count; i++) {{
                                if (isNaN(pos.getX(i)) || isNaN(pos.getY(i)) || isNaN(pos.getZ(i))) {{
                                    pos.setXYZ(i, 0, 0, 0);
                                }}
                            }}
                            pos.needsUpdate = true;
                        }}
                        if (child.geometry && child.geometry.attributes && child.geometry.attributes.uv) {{
                            const uv = child.geometry.attributes.uv;
                            for (let i = 0; i < uv.count; i++) {{
                                if (isNaN(uv.getX(i)) || isNaN(uv.getY(i))) {{
                                    uv.setXY(i, 0.5, 0.5);
                                }}
                            }}
                            uv.needsUpdate = true;
                        }}
                        if (child.geometry) {{
                            if (!child.geometry.attributes.normal || child.geometry.attributes.normal.count === 0) {{
                                computeSmoothNormals(child.geometry);
                            }}
                            // Cache smooth normals for toggling
                            if (child.geometry.attributes.normal) {{
                                child.geometry.userData.smoothNormals = child.geometry.attributes.normal.clone();
                            }}
                        }}
                        // Áp dụng Texture ảnh thật da người an toàn
                        const hasUV = child.geometry && child.geometry.attributes && child.geometry.attributes.uv && child.geometry.attributes.uv.count > 0;
                        const candidateMap = loadedFaceTexture || (child.material && child.material.map ? child.material.map : null);
                        const activeMap = hasUV ? candidateMap : null;
                        let hasValidColors = false;
                        if (child.geometry && child.geometry.attributes && child.geometry.attributes.color && child.geometry.attributes.color.count > 0) {{
                            const colAttr = child.geometry.attributes.color;
                            let cSum = 0;
                            const sampleStep = Math.max(1, Math.floor(colAttr.count / 150));
                            let sampleCount = 0;
                            for (let s = 0; s < colAttr.count; s += sampleStep) {{
                                cSum += (colAttr.getX(s) + colAttr.getY(s) + colAttr.getZ(s)) / 3.0;
                                sampleCount++;
                            }}
                            if (sampleCount > 0 && (cSum / sampleCount) > 0.08) {{
                                hasValidColors = true;
                            }}
                        }}
                        const useMap = !!activeMap;
                        const useColors = (!useMap && hasValidColors);
                        const finalColor = (useMap || useColors) ? 0xffffff : 0xdeb887;
                        child.material = new THREE.MeshPhongMaterial({{
                            map: activeMap,
                            vertexColors: useColors,
                            color: finalColor,
                            shininess: 0,
                            specular: 0x000000,
                            side: THREE.DoubleSide,
                            flatShading: false
                        }});
                        child.material.userData.originalMap = activeMap || loadedFaceTexture || child.material.map || null;
                        child.material.userData.originalVertexColors = useColors;
                        child.material.userData.originalColor = finalColor;
                        if (activeMap || loadedFaceTexture) {{
                            window.loadedFaceTexture = activeMap || loadedFaceTexture;
                            loadedFaceTexture = activeMap || loadedFaceTexture;
                        }}
                        if (child.material.map) {{
                            child.material.map.encoding = THREE.sRGBEncoding;
                            child.material.map.needsUpdate = true;
                        }}
                        child.material.needsUpdate = true;
                    }}
                }});
                // Nếu chưa có mô hình: Thêm lưới tọa độ y khoa và HUD thông báo hướng dẫn
                if (!hasValidGeometry) {{
                    const gridHelper = new THREE.GridHelper(160, 16, 0x3b82f6, 0x334155);
                    gridHelper.position.y = -30;
                    scene.add(gridHelper);
                    const noticeDiv = document.createElement('div');
                    noticeDiv.id = 'studio-empty-notice';
                    noticeDiv.style.cssText = 'position:absolute; top:50%; left:50%; transform:translate(-50%, -50%); background:rgba(15,23,42,0.92); backdrop-filter:blur(16px); border:1.5px solid rgba(59,130,246,0.5); border-radius:16px; padding:26px 36px; text-align:center; color:#ffffff; box-shadow:0 16px 40px rgba(0,0,0,0.6); z-index:50; max-width:480px; font-family:"Segoe UI", Roboto, sans-serif; pointer-events:none;';
                    noticeDiv.innerHTML = `
                        <div style="font-size: 38px; margin-bottom: 10px;">📐</div>
                        <div style="font-size: 16px; font-weight: 700; margin-bottom: 8px; color: #60a5fa; letter-spacing: 0.5px;">3D SURGICAL PLANNING STUDIO</div>
                        <div style="font-size: 13.5px; color: #cbd5e1; line-height: 1.6;">
                            Three.js WebGL Engine sẵn sàng.<br>
                            Chưa phát hiện dữ liệu mô hình 3D. Vui lòng chuyển sang <strong>Tab 1: 🚀 Bảng Phục Dựng & Trình Xem 3D</strong> và bấm <strong>"▶️ BẮT ĐẦU PHỤC DỰNG 3D"</strong> từ video để tự động nạp mô hình vào Studio.
                        </div>
                    `;
                    document.body.appendChild(noticeDiv);
                }}
                // Dynamic Bounding Box & Adaptive Camera Clipping
                if (hasValidGeometry) {{
                    const box = new THREE.Box3().setFromObject(object);
                    if (!box.isEmpty()) {{
                        const center = box.getCenter(new THREE.Vector3());
                        if (isFinite(center.x) && isFinite(center.y) && isFinite(center.z)) {{
                            object.position.sub(center);
                        }}
                        const size = box.getSize(new THREE.Vector3());
                        const maxDim = Math.max(size.x, size.y, size.z);
                        let radius = maxDim * 0.5;
                        if (isFinite(radius) && radius > 0) {{
                            camera.near = Math.max(0.1, radius * 0.01);
                            camera.far = Math.max(5000, radius * 30.0);
                            const fovRad = (camera.fov * 0.5) * (Math.PI / 180);
                            currentZoom = (radius / Math.sin(fovRad)) * 1.05; 
                            camera.position.set(0, 0, currentZoom);
                            camera.lookAt(0, 0, 0);
                            camera.updateProjectionMatrix();
                            if (controls) {{
                                controls.target.set(0, 0, 0);
                                controls.minDistance = Math.max(0.1, radius * 0.05);
                                controls.maxDistance = Math.max(2000, radius * 20.0);
                                if (controls.update) controls.update();
                            }}
                        }}
                    }}
                }}
                
                scene.add(object);
                targetObject = object;
                const initTm = getTargetMesh();
                if (initTm && initTm.geometry) {{
                    if (!window.preRefineGeometry) {{
                        window.preRefineGeometry = initTm.geometry.clone();
                    }}
                    if (!window.raycastCollisionMesh) {{
                        window.raycastCollisionMesh = new THREE.Mesh(window.preRefineGeometry, new THREE.MeshBasicMaterial({{ visible: false }}));
                        window.raycastCollisionMesh.visible = false;
                    }}
                }}
                if (typeof initCropGizmo === 'function') {{
                    initCropGizmo();
                }}
                // Event Listeners - iPad & Desktop
                const canvas = renderer.domElement;
                
                canvas.addEventListener('contextmenu', (e) => e.preventDefault());
                document.addEventListener('contextmenu', (e) => e.preventDefault());
                
                canvas.addEventListener('touchstart', onTouchStart, {{ passive: false }});
                canvas.addEventListener('touchmove', onTouchMove, {{ passive: false }});
                canvas.addEventListener('touchend', onTouchEnd, {{ passive: false }});
                
                canvas.addEventListener('pointerdown', onDown);
                canvas.addEventListener('pointermove', onMove);
                canvas.addEventListener('pointerup', onUp);
                canvas.addEventListener('pointerleave', () => {{
                    if (window.healModeActive) {{
                        isHealing = false;
                        if (controls) controls.enabled = true;
                        hideHealCursorRing();
                    }}
                }});
                window.addEventListener('keydown', (e) => {{
                    if (e.key === 'Alt') {{
                        isAltPressed = true;
                    }}
                    if ((e.ctrlKey || e.metaKey) && (e.key === 'z' || e.key === 'Z')) {{
                        if (window.healModeActive && window.undoHeal) {{
                            e.preventDefault();
                            window.undoHeal();
                        }}
                    }}
                }});
                window.addEventListener('keyup', (e) => {{
                    if (e.key === 'Alt') {{
                        isAltPressed = false;
                    }}
                }});
                
                // --- HỖ TRỢ PHÓNG TO TOÀN MÀN HÌNH (FULL SCREEN MODE) ---
                window.toggleFullScreen = function() {{
                    const isFS = !!(
                        document.fullscreenElement ||
                        document.webkitFullscreenElement ||
                        document.mozFullScreenElement ||
                        document.msFullscreenElement ||
                        document.body.classList.contains('pseudo-fullscreen')
                    );
                    if (!isFS) {{
                        const rootEl = document.documentElement || document.body;
                        let p = null;
                        if (rootEl.requestFullscreen) {{
                            p = rootEl.requestFullscreen();
                        }} else if (rootEl.webkitRequestFullscreen) {{
                            p = rootEl.webkitRequestFullscreen();
                        }} else if (rootEl.mozRequestFullScreen) {{
                            p = rootEl.mozRequestFullScreen();
                        }} else if (rootEl.msRequestFullscreen) {{
                            p = rootEl.msRequestFullscreen();
                        }}
                        if (p && p.catch) {{
                            p.catch((err) => {{
                                console.warn("Native Fullscreen API note:", err);
                                applyPseudoFullScreen(true);
                            }});
                        }} else if (!p) {{
                            applyPseudoFullScreen(true);
                        }}
                    }} else {{
                        if (document.exitFullscreen) {{
                            document.exitFullscreen().catch(() => {{}});
                        }} else if (document.webkitExitFullscreen) {{
                            document.webkitExitFullscreen();
                        }} else if (document.mozCancelFullScreen) {{
                            document.mozCancelFullScreen();
                        }} else if (document.msExitFullscreen) {{
                            document.msExitFullscreen();
                        }}
                        applyPseudoFullScreen(false);
                    }}
                }};
                function applyPseudoFullScreen(enable) {{
                    if (enable) {{
                        document.body.classList.add('pseudo-fullscreen');
                    }} else {{
                        document.body.classList.remove('pseudo-fullscreen');
                    }}
                    updateFullScreenLayout();
                }}
                function updateFullScreenLayout() {{
                    const isFS = !!(
                        document.fullscreenElement ||
                        document.webkitFullscreenElement ||
                        document.mozFullScreenElement ||
                        document.msFullscreenElement ||
                        document.body.classList.contains('pseudo-fullscreen')
                    );
                    const icon1 = document.getElementById('fullscreen-icon');
                    const icon2 = document.getElementById('top-fullscreen-icon');
                    const btnTop = document.getElementById('btn-fullscreen-top');
                    const btnTool = document.getElementById('t-fullscreen');
                    if (icon1) icon1.innerText = isFS ? 'fullscreen_exit' : 'fullscreen';
                    if (icon2) icon2.innerText = isFS ? 'fullscreen_exit' : 'fullscreen';
                    if (btnTool) {{
                        if (isFS) btnTool.classList.add('fs-active');
                        else btnTool.classList.remove('fs-active');
                    }}
                    if (btnTop) {{
                        btnTop.title = isFS ? "Thu nhỏ về khung thường (Exit Full Screen / ESC)" : "Phóng to Toàn Màn Hình (Full Screen)";
                        if (isFS) {{
                            btnTop.style.background = 'linear-gradient(135deg, #0284c7, #0369a1)';
                            btnTop.style.borderColor = '#38bdf8';
                        }} else {{
                            btnTop.style.background = 'linear-gradient(135deg, rgba(30, 41, 59, 0.92), rgba(15, 23, 42, 0.96))';
                            btnTop.style.borderColor = 'rgba(255,255,255,0.3)';
                        }}
                    }}
                    setTimeout(() => {{
                        if (typeof camera !== 'undefined' && camera && typeof renderer !== 'undefined' && renderer) {{
                            const canvasW = window.innerWidth;
                            const canvasH = isFS ? window.innerHeight : ({height} || window.innerHeight);
                            camera.aspect = canvasW / Math.max(1, canvasH);
                            camera.updateProjectionMatrix();
                            renderer.setSize(canvasW, canvasH);
                            if (typeof scene !== 'undefined' && scene) renderer.render(scene, camera);
                        }}
                    }}, 100);
                }}
                document.addEventListener('fullscreenchange', updateFullScreenLayout);
                document.addEventListener('webkitfullscreenchange', updateFullScreenLayout);
                document.addEventListener('mozfullscreenchange', updateFullScreenLayout);
                document.addEventListener('MSFullscreenChange', updateFullScreenLayout);
                window.addEventListener('resize', () => {{
                    const isFS = !!(
                        document.fullscreenElement ||
                        document.webkitFullscreenElement ||
                        document.mozFullScreenElement ||
                        document.msFullscreenElement ||
                        document.body.classList.contains('pseudo-fullscreen')
                    );
                    const canvasW = window.innerWidth;
                    const canvasH = isFS ? window.innerHeight : ({height} || window.innerHeight);
                    camera.aspect = canvasW / Math.max(1, canvasH);
                    camera.updateProjectionMatrix();
                    renderer.setSize(canvasW, canvasH);
                }});
                window.addEventListener('keydown', (e) => {{
                    if ((e.key === 'Escape' || e.key === 'Esc') && document.body.classList.contains('pseudo-fullscreen')) {{
                        applyPseudoFullScreen(false);
                    }}
                }});
                
                initDraggablePanels();
                animate();
                selectTool('view');
            }}
            function animate() {{
                requestAnimationFrame(animate);
                if (typeof TWEEN !== 'undefined' && TWEEN && typeof TWEEN.update === 'function') {{
                    try {{ TWEEN.update(); }} catch(e) {{}}
                }}
                if (typeof controls !== 'undefined' && controls && typeof controls.update === 'function') {{
                    try {{ controls.update(); }} catch(e) {{}}
                }}
                if (typeof renderer !== 'undefined' && renderer && typeof scene !== 'undefined' && scene && typeof camera !== 'undefined' && camera) {{
                    renderer.render(scene, camera);
                }}
            }}
            // --- iPad TOUCH HANDLING ---
            function onTouchStart(event) {{
                event.preventDefault();
                event.stopPropagation();
                
                touchStartTime = Date.now();
                
                if(longPressTimer) {{
                    clearTimeout(longPressTimer);
                    longPressTimer = null;
                }}
                
                if(event.touches.length === 1 && (currentTool !== 'view' || window.healModeActive)) {{
                    const touch = event.touches[0];
                    const fakeEvent = {{
                        clientX: touch.clientX,
                        clientY: touch.clientY,
                        button: 0
                    }};
                    onDown(fakeEvent);
                }}
            }}
            function onTouchMove(event) {{
                event.preventDefault();
                event.stopPropagation();
                
                if(longPressTimer) {{
                    clearTimeout(longPressTimer);
                    longPressTimer = null;
                }}
                
                if(event.touches.length === 1 && (currentTool !== 'view' || window.healModeActive)) {{
                    const touch = event.touches[0];
                    const fakeEvent = {{
                        clientX: touch.clientX,
                        clientY: touch.clientY
                    }};
                    onMove(fakeEvent);
                }}
            }}
            function onTouchEnd(event) {{
                event.preventDefault();
                event.stopPropagation();
                
                if(longPressTimer) {{
                    clearTimeout(longPressTimer);
                    longPressTimer = null;
                }}
                
                const touchDuration = Date.now() - touchStartTime;
                
                if(currentTool !== 'view' || window.healModeActive) {{
                    const fakeEvent = {{ button: 0 }};
                    onUp(fakeEvent);
                }}
            }}
            // --- TOOL SYSTEM ---
            window.selectTool = function(tool) {{
                if (typeof cropModeActive !== 'undefined' && cropModeActive && tool !== 'crop') {{
                    if (window.exitCropMode) window.exitCropMode();
                }}
                if (typeof healModeActive !== 'undefined' && healModeActive && tool !== 'heal') {{
                    if (window.exitHealMode) window.exitHealMode();
                }}
                if (tool === 'heal') {{
                    window.enterHealMode();
                    return;
                }}
                if(currentTool === tool && tool !== 'view') {{
                    toggleSettingsPanel();
                    return;
                }}
                
                currentTool = tool;
                resetTemp();
                
                document.querySelectorAll('.tool-btn').forEach(b => b.classList.remove('active'));
                const btn = document.getElementById('t-' + tool);
                if(btn) btn.classList.add('active');
                
                const sPanel = document.getElementById('settings');
                const tName = document.getElementById('tool-name');
                const hud = document.getElementById('info-hud');
                const measureBox = document.getElementById('measure-box');
                
                measureBox.style.display = 'none';
                
                if (tool === 'view') {{
                    document.body.style.cursor = 'default';
                    controls.enabled = true;
                    sPanel.style.display = 'none';
                    settingsPanelVisible = false;
                    hud.classList.remove('visible');
                }} else {{
                    document.body.style.cursor = 'crosshair';
                    controls.enabled = false;
                    sPanel.style.display = 'flex';
                    settingsPanelVisible = true;
                    hud.classList.add('visible');
                    
                    const dualDistPanel = document.getElementById('dual-dist-panel');
                    const singleMeasureVal = document.getElementById('measure-value');
                    
                    const distSwitcher = document.getElementById('dist-mode-switcher');
                    const btnDirect = document.getElementById('btn-mode-direct');
                    const btnSurface = document.getElementById('btn-mode-surface');
                    if (distSwitcher) distSwitcher.style.display = (tool === 'direct-distance' || tool === 'distance') ? 'block' : 'none';
                    if (btnDirect && btnSurface) {{
                        if (tool === 'direct-distance') {{
                            btnDirect.style.border = '1px solid #06b6d4';
                            btnDirect.style.background = 'rgba(6, 182, 212, 0.35)';
                            btnDirect.style.color = '#67e8f9';
                            btnSurface.style.border = '1px solid rgba(255,255,255,0.2)';
                            btnSurface.style.background = 'rgba(255,255,255,0.06)';
                            btnSurface.style.color = '#cbd5e1';
                        }} else if (tool === 'distance') {{
                            btnSurface.style.border = '1px solid #10b981';
                            btnSurface.style.background = 'rgba(16, 185, 129, 0.35)';
                            btnSurface.style.color = '#6ee7b7';
                            btnDirect.style.border = '1px solid rgba(255,255,255,0.2)';
                            btnDirect.style.background = 'rgba(255,255,255,0.06)';
                            btnDirect.style.color = '#cbd5e1';
                        }}
                    }}
                    
                    if(tool === 'brush') {{ 
                        tName.innerText = "SURFACE BRUSH"; 
                        hud.innerText = "Draw closed loop for area measurement"; 
                    }}
                    else if(tool === 'eraser') {{
                        tName.innerText = "ERASER TOOL";
                        hud.innerText = "Click and drag to erase";
                        createEraserCursor();
                    }}
                    else if(tool === 'line') {{ 
                        tName.innerText = "SURGICAL MARKING LINE"; 
                        hud.innerText = "Click two points to draw line"; 
                    }}
                    else if(tool === 'annotation') {{
                        tName.innerText = "ANNOTATION TOOL";
                        hud.innerText = "Click to place numbered marker";
                    }}
                    else if(tool === 'direct-distance') {{ 
                        tName.innerText = "THƯỚC ĐO THẲNG NGẮN NHẤT 3D"; 
                        hud.innerText = "Click 2 điểm: Đo khoảng cách ngắn nhất (đoạn thẳng không gian 3D)";
                        measureBox.style.display = 'block';
                        document.getElementById('measure-label').innerText = "KHOẢNG CÁCH NGẮN NHẤT";
                        if (dualDistPanel) dualDistPanel.style.display = 'flex';
                        if (singleMeasureVal) singleMeasureVal.style.display = 'none';
                    }}
                    else if(tool === 'distance') {{ 
                        tName.innerText = "THƯỚC ĐO ÔM SÁT BỀ MẶT"; 
                        hud.innerText = "Click 2 điểm: Đoạn đường uốn lượn ôm sát bề mặt da 3D";
                        measureBox.style.display = 'block';
                        document.getElementById('measure-label').innerText = "KHOẢNG CÁCH ÔM SÁT BỀ MẶT";
                        if (dualDistPanel) dualDistPanel.style.display = 'flex';
                        if (singleMeasureVal) singleMeasureVal.style.display = 'none';
                    }}
                    else if(tool === 'angle') {{ 
                        tName.innerText = "ANGLE MEASUREMENT"; 
                        hud.innerText = "Click: A (green) → B (red vertex) → C (blue)";
                        measureBox.style.display = 'block';
                        document.getElementById('measure-label').innerText = "ANGLE";
                        if (dualDistPanel) dualDistPanel.style.display = 'none';
                        if (singleMeasureVal) singleMeasureVal.style.display = 'block';
                    }}
                }}
            }}
            
            // --- 3D MANUAL CROP GIZMO & SURGICAL STUDIO ENGINE ---
            let cropModeActive = false;
            let cropGizmoGroup = null;
            let cropHandlesGroup = null;
            let wireframeBox = null;
            let volumeBox = null;
            let cropHandles = [];
            let isDraggingCropHandle = false;
            let activeCropHandle = null;
            let cropDragPlane = new THREE.Plane();
            let cropLivePreviewEnabled = true;
            let cropInvert = false;
            let cropBounds = {{
                xMin: -70.0, xMax: 70.0,
                yMin: -90.0, yMax: 90.0,
                zMin: -80.0, zMax: 80.0
            }};
            let origMeshBBox = {{
                min: new THREE.Vector3(-70, -90, -80),
                max: new THREE.Vector3(70, 90, 80),
                center: new THREE.Vector3(0, 0, 0),
                size: new THREE.Vector3(140, 180, 160)
            }};
            function getTargetMesh() {{
                let targetMesh = null;
                if (typeof targetObject !== 'undefined' && targetObject) {{
                    targetObject.traverse((c) => {{
                        if (!targetMesh && c.isMesh && c.geometry && c !== volumeBox && (!c.userData || !c.userData.axis)) {{
                            targetMesh = c;
                        }}
                    }});
                }}
                return targetMesh;
            }}
            function calculateOrigBBox() {{
                const tm = getTargetMesh();
                if (!tm || !tm.geometry) return;
                if (!tm.geometry.boundingBox) tm.geometry.computeBoundingBox();
                const box = tm.geometry.boundingBox;
                origMeshBBox.min.copy(box.min);
                origMeshBBox.max.copy(box.max);
                box.getCenter(origMeshBBox.center);
                box.getSize(origMeshBBox.size);
                cropBounds.xMin = origMeshBBox.min.x;
                cropBounds.xMax = origMeshBBox.max.x;
                cropBounds.yMin = origMeshBBox.min.y;
                cropBounds.yMax = origMeshBBox.max.y;
                cropBounds.zMin = origMeshBBox.min.z;
                cropBounds.zMax = origMeshBBox.max.z;
            }}
            function setupSliderRanges() {{
                const sXmin = document.getElementById('crop-x-min');
                const sXmax = document.getElementById('crop-x-max');
                const sYmin = document.getElementById('crop-y-min');
                const sYmax = document.getElementById('crop-y-max');
                const sZmin = document.getElementById('crop-z-min');
                const sZmax = document.getElementById('crop-z-max');
                if (sXmin && sXmax) {{
                    sXmin.min = (origMeshBBox.min.x - 30).toFixed(1);
                    sXmin.max = origMeshBBox.center.x.toFixed(1);
                    sXmin.value = cropBounds.xMin.toFixed(1);
                    sXmax.min = origMeshBBox.center.x.toFixed(1);
                    sXmax.max = (origMeshBBox.max.x + 30).toFixed(1);
                    sXmax.value = cropBounds.xMax.toFixed(1);
                }}
                if (sYmin && sYmax) {{
                    sYmin.min = (origMeshBBox.min.y - 30).toFixed(1);
                    sYmin.max = origMeshBBox.center.y.toFixed(1);
                    sYmin.value = cropBounds.yMin.toFixed(1);
                    sYmax.min = origMeshBBox.center.y.toFixed(1);
                    sYmax.max = (origMeshBBox.max.y + 30).toFixed(1);
                    sYmax.value = cropBounds.yMax.toFixed(1);
                }}
                if (sZmin && sZmax) {{
                    sZmin.min = (origMeshBBox.min.z - 30).toFixed(1);
                    sZmin.max = origMeshBBox.center.z.toFixed(1);
                    sZmin.value = cropBounds.zMin.toFixed(1);
                    sZmax.min = origMeshBBox.center.z.toFixed(1);
                    sZmax.max = (origMeshBBox.max.z + 30).toFixed(1);
                    sZmax.value = cropBounds.zMax.toFixed(1);
                }}
            }}
            window.initCropGizmo = function() {{
                const tm = getTargetMesh();
                if (!tm || !tm.geometry || !targetObject) return;
                if (!tm.userData.originalFullGeometry) {{
                    tm.userData.originalFullGeometry = tm.geometry.clone();
                }}
                calculateOrigBBox();
                if (cropGizmoGroup) {{
                    cropGizmoGroup.visible = cropModeActive;
                    updateCropGizmoAndClipping();
                    return;
                }}
                cropGizmoGroup = new THREE.Group();
                cropGizmoGroup.name = "CropGizmo";
                // 1. Wireframe 3D Bounding Box
                const boxGeom = new THREE.BoxGeometry(1, 1, 1);
                const edges = new THREE.EdgesGeometry(boxGeom);
                wireframeBox = new THREE.LineSegments(
                    edges,
                    new THREE.LineBasicMaterial({{ color: 0xf59e0b, linewidth: 2, depthTest: false }})
                );
                wireframeBox.raycast = function() {{}};
                wireframeBox.renderOrder = 998;
                cropGizmoGroup.add(wireframeBox);
                // 2. Translucent Volume Shading Box
                const volMat = new THREE.MeshBasicMaterial({{
                    color: 0x38bdf8,
                    transparent: true,
                    opacity: 0.08,
                    depthWrite: false,
                    side: THREE.DoubleSide
                }});
                volumeBox = new THREE.Mesh(boxGeom, volMat);
                volumeBox.raycast = function() {{}};
                cropGizmoGroup.add(volumeBox);
                // 3. 6 Interactive 3D Drag Handles
                cropHandlesGroup = new THREE.Group();
                cropHandlesGroup.name = "CropHandles";
                cropGizmoGroup.add(cropHandlesGroup);
                cropHandles = [];
                const handleRadius = Math.max(3.0, origMeshBBox.size.length() * 0.02);
                function createHandle(axisName, label, colorHex) {{
                    const handleGeom = new THREE.SphereGeometry(handleRadius, 18, 18);
                    const handleMat = new THREE.MeshStandardMaterial({{
                        color: colorHex,
                        emissive: colorHex,
                        emissiveIntensity: 0.35,
                        roughness: 0.25,
                        metalness: 0.3,
                        depthTest: false,
                        transparent: true,
                        opacity: 0.95
                    }});
                    const handleMesh = new THREE.Mesh(handleGeom, handleMat);
                    handleMesh.userData = {{ axis: axisName, label: label, baseColor: colorHex }};
                    handleMesh.renderOrder = 999;
                    const ringGeom = new THREE.RingGeometry(handleRadius * 1.25, handleRadius * 1.7, 24);
                    const ringMat = new THREE.MeshBasicMaterial({{
                        color: colorHex,
                        side: THREE.DoubleSide,
                        transparent: true,
                        opacity: 0.7,
                        depthTest: false
                    }});
                    const ringMesh = new THREE.Mesh(ringGeom, ringMat);
                    ringMesh.renderOrder = 999;
                    if (axisName.startsWith('x')) {{
                        ringMesh.rotation.y = Math.PI / 2;
                    }} else if (axisName.startsWith('y')) {{
                        ringMesh.rotation.x = Math.PI / 2;
                    }}
                    handleMesh.add(ringMesh);
                    cropHandlesGroup.add(handleMesh);
                    cropHandles.push(handleMesh);
                    return handleMesh;
                }}
                createHandle('xmin', 'X- (Trái)', 0xef4444);
                createHandle('xmax', 'X+ (Phải)', 0xef4444);
                createHandle('ymin', 'Y- (Cổ / Cằm)', 0x10b981);
                createHandle('ymax', 'Y+ (Đỉnh Trán)', 0x10b981);
                createHandle('zmin', 'Z- (Gáy / Sau)', 0x06b6d4);
                createHandle('zmax', 'Z+ (Mũi / Trước)', 0x06b6d4);
                cropGizmoGroup.raycast = function() {{}};
                cropHandlesGroup.raycast = function() {{}};
                targetObject.add(cropGizmoGroup);
                cropGizmoGroup.visible = cropModeActive;
                setupSliderRanges();
                updateCropGizmoAndClipping();
            }};
            function clearCropClipping() {{
                const tm = getTargetMesh();
                if (tm && tm.material) {{
                    tm.material.clippingPlanes = [];
                    tm.material.needsUpdate = true;
                }}
                if (typeof renderer !== 'undefined' && renderer && typeof scene !== 'undefined' && scene && typeof camera !== 'undefined' && camera) {{
                    renderer.render(scene, camera);
                }}
            }}
            window.updateCropGizmoAndClipping = function() {{
                const tm = getTargetMesh();
                if (!tm || !tm.geometry) return;
                const cx = (cropBounds.xMin + cropBounds.xMax) * 0.5;
                const cy = (cropBounds.yMin + cropBounds.yMax) * 0.5;
                const cz = (cropBounds.zMin + cropBounds.zMax) * 0.5;
                const w = Math.max(1.0, cropBounds.xMax - cropBounds.xMin);
                const h = Math.max(1.0, cropBounds.yMax - cropBounds.yMin);
                const d = Math.max(1.0, cropBounds.zMax - cropBounds.zMin);
                if (wireframeBox) {{
                    wireframeBox.position.set(cx, cy, cz);
                    wireframeBox.scale.set(w, h, d);
                }}
                if (volumeBox) {{
                    volumeBox.position.set(cx, cy, cz);
                    volumeBox.scale.set(w, h, d);
                }}
                cropHandles.forEach((handle) => {{
                    const axis = handle.userData.axis;
                    if (axis === 'xmin') handle.position.set(cropBounds.xMin, cy, cz);
                    else if (axis === 'xmax') handle.position.set(cropBounds.xMax, cy, cz);
                    else if (axis === 'ymin') handle.position.set(cx, cropBounds.yMin, cz);
                    else if (axis === 'ymax') handle.position.set(cx, cropBounds.yMax, cz);
                    else if (axis === 'zmin') handle.position.set(cx, cy, cropBounds.zMin);
                    else if (axis === 'zmax') handle.position.set(cx, cy, cropBounds.zMax);
                }});
                // Live GPU Section Clipping
                if (cropLivePreviewEnabled && cropModeActive) {{
                    const localPlanes = [
                        new THREE.Plane(new THREE.Vector3(1, 0, 0), -cropBounds.xMin),
                        new THREE.Plane(new THREE.Vector3(-1, 0, 0), cropBounds.xMax),
                        new THREE.Plane(new THREE.Vector3(0, 1, 0), -cropBounds.yMin),
                        new THREE.Plane(new THREE.Vector3(0, -1, 0), cropBounds.yMax),
                        new THREE.Plane(new THREE.Vector3(0, 0, 1), -cropBounds.zMin),
                        new THREE.Plane(new THREE.Vector3(0, 0, -1), cropBounds.zMax),
                    ];
                    if (typeof renderer !== 'undefined') renderer.localClippingEnabled = true;
                    if (tm.material) {{
                        const worldPlanes = localPlanes.map(p => p.clone().applyMatrix4(tm.matrixWorld));
                        tm.material.clippingPlanes = worldPlanes;
                        tm.material.clipShadows = true;
                        tm.material.needsUpdate = true;
                    }}
                }} else {{
                    clearCropClipping();
                }}
                // Update UI Metric Displays
                const elW = document.getElementById('val-box-w');
                const elH = document.getElementById('val-box-h');
                const elD = document.getElementById('val-box-d');
                const elVol = document.getElementById('crop-box-vol');
                if (elW) elW.innerText = w.toFixed(1) + " mm";
                if (elH) elH.innerText = h.toFixed(1) + " mm";
                if (elD) elD.innerText = d.toFixed(1) + " mm";
                if (elVol) elVol.innerText = ((w * h * d) / 1000.0).toFixed(1) + " cm³";
                // Update Slider Displays and Values
                const sXmin = document.getElementById('crop-x-min');
                const sXmax = document.getElementById('crop-x-max');
                const sYmin = document.getElementById('crop-y-min');
                const sYmax = document.getElementById('crop-y-max');
                const sZmin = document.getElementById('crop-z-min');
                const sZmax = document.getElementById('crop-z-max');
                if (sXmin) sXmin.value = cropBounds.xMin.toFixed(1);
                if (sXmax) sXmax.value = cropBounds.xMax.toFixed(1);
                if (sYmin) sYmin.value = cropBounds.yMin.toFixed(1);
                if (sYmax) sYmax.value = cropBounds.yMax.toFixed(1);
                if (sZmin) sZmin.value = cropBounds.zMin.toFixed(1);
                if (sZmax) sZmax.value = cropBounds.zMax.toFixed(1);
                const lblXmin = document.getElementById('val-crop-x-min');
                const lblXmax = document.getElementById('val-crop-x-max');
                const lblYmin = document.getElementById('val-crop-y-min');
                const lblYmax = document.getElementById('val-crop-y-max');
                const lblZmin = document.getElementById('val-crop-z-min');
                const lblZmax = document.getElementById('val-crop-z-max');
                if (lblXmin) lblXmin.innerText = cropBounds.xMin.toFixed(1) + " mm";
                if (lblXmax) lblXmax.innerText = "+" + cropBounds.xMax.toFixed(1) + " mm";
                if (lblYmin) lblYmin.innerText = cropBounds.yMin.toFixed(1) + " mm";
                if (lblYmax) lblYmax.innerText = "+" + cropBounds.yMax.toFixed(1) + " mm";
                if (lblZmin) lblZmin.innerText = cropBounds.zMin.toFixed(1) + " mm";
                if (lblZmax) lblZmax.innerText = "+" + cropBounds.zMax.toFixed(1) + " mm";
                const rX = document.getElementById('crop-x-range-display');
                const rY = document.getElementById('crop-y-range-display');
                const rZ = document.getElementById('crop-z-range-display');
                if (rX) rX.innerText = cropBounds.xMin.toFixed(1) + " ~ " + cropBounds.xMax.toFixed(1) + " mm";
                if (rY) rY.innerText = cropBounds.yMin.toFixed(1) + " ~ " + cropBounds.yMax.toFixed(1) + " mm";
                if (rZ) rZ.innerText = cropBounds.zMin.toFixed(1) + " ~ " + cropBounds.zMax.toFixed(1) + " mm";
                if (typeof renderer !== 'undefined' && renderer && typeof scene !== 'undefined' && scene && typeof camera !== 'undefined' && camera) {{
                    renderer.render(scene, camera);
                }}
            }};
            window.onCropGizmoSliderChange = function() {{
                const sXmin = document.getElementById('crop-x-min');
                const sXmax = document.getElementById('crop-x-max');
                const sYmin = document.getElementById('crop-y-min');
                const sYmax = document.getElementById('crop-y-max');
                const sZmin = document.getElementById('crop-z-min');
                const sZmax = document.getElementById('crop-z-max');
                if (sXmin) cropBounds.xMin = parseFloat(sXmin.value);
                if (sXmax) cropBounds.xMax = parseFloat(sXmax.value);
                if (sYmin) cropBounds.yMin = parseFloat(sYmin.value);
                if (sYmax) cropBounds.yMax = parseFloat(sYmax.value);
                if (sZmin) cropBounds.zMin = parseFloat(sZmin.value);
                if (sZmax) cropBounds.zMax = parseFloat(sZmax.value);
                if (cropBounds.xMin >= cropBounds.xMax) cropBounds.xMin = cropBounds.xMax - 2.0;
                if (cropBounds.yMin >= cropBounds.yMax) cropBounds.yMin = cropBounds.yMax - 2.0;
                if (cropBounds.zMin >= cropBounds.zMax) cropBounds.zMin = cropBounds.zMax - 2.0;
                updateCropGizmoAndClipping();
            }};
            window.onCropSliderChange = window.onCropGizmoSliderChange;
            window.enterCropMode = function() {{
                cropModeActive = true;
                const cPanel = document.getElementById('crop-panel');
                if (cPanel) cPanel.style.display = 'flex';
                const btn = document.getElementById('t-crop');
                if (btn) btn.classList.add('active');
                if (typeof lightingPanelVisible !== 'undefined' && lightingPanelVisible && window.toggleLightingPanel) {{
                    window.toggleLightingPanel();
                }}
                if (typeof settingsPanelVisible !== 'undefined' && settingsPanelVisible && window.toggleSettingsPanel) {{
                    window.toggleSettingsPanel();
                }}
                if (typeof healModeActive !== 'undefined' && healModeActive && window.exitHealMode) {{
                    window.exitHealMode();
                }}
                if (!cropGizmoGroup) {{
                    initCropGizmo();
                }} else {{
                    cropGizmoGroup.visible = true;
                    updateCropGizmoAndClipping();
                }}
            }};
            window.exitCropMode = function() {{
                cropModeActive = false;
                const cPanel = document.getElementById('crop-panel');
                if (cPanel) cPanel.style.display = 'none';
                const btn = document.getElementById('t-crop');
                if (btn) btn.classList.remove('active');
                if (cropGizmoGroup) cropGizmoGroup.visible = false;
                clearCropClipping();
                document.body.style.cursor = 'default';
            }};
            window.toggleCropPanel = function() {{
                if (cropModeActive) {{
                    window.exitCropMode();
                }} else {{
                    window.enterCropMode();
                }}
            }};
            window.toggleCropBoxVisibility = function(checked) {{
                if (wireframeBox) wireframeBox.visible = checked;
                if (volumeBox) volumeBox.visible = checked;
                if (typeof renderer !== 'undefined' && renderer && typeof scene !== 'undefined' && scene && typeof camera !== 'undefined' && camera) {{
                    renderer.render(scene, camera);
                }}
            }};
            window.toggleCropHandlesVisibility = function(checked) {{
                if (cropHandlesGroup) cropHandlesGroup.visible = checked;
                if (typeof renderer !== 'undefined' && renderer && typeof scene !== 'undefined' && scene && typeof camera !== 'undefined' && camera) {{
                    renderer.render(scene, camera);
                }}
            }};
            window.toggleCropLivePreview = function(checked) {{
                cropLivePreviewEnabled = checked;
                if (!checked) clearCropClipping();
                else updateCropGizmoAndClipping();
            }};
            window.invertCropSelection = function() {{
                cropInvert = !cropInvert;
                const msg = document.getElementById('crop-status-msg');
                if (msg) {{
                    msg.style.display = 'block';
                    msg.innerText = cropInvert ? "🔄 Chế độ đảo ngược: Sẽ CẮT BỎ phần bên trong hộp." : "🔄 Chế độ chuẩn: Sẽ GIỮ LẠI phần bên trong hộp.";
                    setTimeout(() => {{ msg.style.display = 'none'; }}, 3500);
                }}
            }};
            window.applyCropPreset = function(presetName) {{
                if (!origMeshBBox) calculateOrigBBox();
                const min = origMeshBBox.min;
                const max = origMeshBBox.max;
                const center = origMeshBBox.center;
                const size = origMeshBBox.size;
                if (presetName === 'tight_face') {{
                    cropBounds.xMin = center.x - size.x * 0.44;
                    cropBounds.xMax = center.x + size.x * 0.44;
                    cropBounds.yMin = min.y + size.y * 0.22;
                    cropBounds.yMax = max.y - size.y * 0.05;
                    cropBounds.zMin = center.z - size.z * 0.10;
                    cropBounds.zMax = max.z;
                }} else if (presetName === 'neck_back') {{
                    cropBounds.xMin = min.x;
                    cropBounds.xMax = max.x;
                    cropBounds.yMin = min.y + size.y * 0.20;
                    cropBounds.yMax = max.y;
                    cropBounds.zMin = min.z + size.z * 0.35;
                    cropBounds.zMax = max.z;
                }} else if (presetName === 'nasolabial') {{
                    cropBounds.xMin = center.x - 38.0;
                    cropBounds.xMax = center.x + 38.0;
                    cropBounds.yMin = center.y - 45.0;
                    cropBounds.yMax = center.y + 40.0;
                    cropBounds.zMin = center.z;
                    cropBounds.zMax = max.z;
                }} else if (presetName === 'full' || presetName === 'peel_rim') {{
                    cropBounds.xMin = min.x;
                    cropBounds.xMax = max.x;
                    cropBounds.yMin = min.y;
                    cropBounds.yMax = max.y;
                    cropBounds.zMin = min.z;
                    cropBounds.zMax = max.z;
                }}
                updateCropGizmoAndClipping();
            }};
            window.resetCropSliders = function() {{ window.applyCropPreset('full'); }};
            // --- CÔNG CỤ CẮT GỌT GIẢI PHẪU PHẲNG MỊN TRIỆT TIÊU RĂNG CƯA (ANTI-JAGGED PLANAR SLICER) ---
            function lerpCropVert(v0, v1, t, coordIndex, coordVal) {{
                const tC = Math.max(0.0, Math.min(1.0, t));
                const v = {{
                    x: v0.x + tC * (v1.x - v0.x),
                    y: v0.y + tC * (v1.y - v0.y),
                    z: v0.z + tC * (v1.z - v0.z),
                    nx: v0.nx + tC * (v1.nx - v0.nx),
                    ny: v0.ny + tC * (v1.ny - v0.ny),
                    nz: v0.nz + tC * (v1.nz - v0.nz),
                    u: v0.u + tC * (v1.u - v0.u),
                    v: v0.v + tC * (v1.v - v0.v),
                    r: v0.r + tC * (v1.r - v0.r),
                    g: v0.g + tC * (v1.g - v0.g),
                    b: v0.b + tC * (v1.b - v0.b)
                }};
                const nl = Math.sqrt(v.nx * v.nx + v.ny * v.ny + v.nz * v.nz);
                if (nl > 1e-6) {{
                    v.nx /= nl;
                    v.ny /= nl;
                    v.nz /= nl;
                }}
                if (coordIndex === 0) v.x = coordVal;
                else if (coordIndex === 1) v.y = coordVal;
                else if (coordIndex === 2) v.z = coordVal;
                return v;
            }}
            function sliceTrianglesByPlane(tris, distFn, coordIndex, coordVal) {{
                const out = [];
                const len = tris.length;
                for (let i = 0; i < len; i++) {{
                    const tri = tris[i];
                    const v0 = tri[0], v1 = tri[1], v2 = tri[2];
                    const d0 = distFn(v0);
                    const d1 = distFn(v1);
                    const d2 = distFn(v2);
                    const in0 = d0 >= 0;
                    const in1 = d1 >= 0;
                    const in2 = d2 >= 0;
                    const inCount = (in0 ? 1 : 0) + (in1 ? 1 : 0) + (in2 ? 1 : 0);
                    if (inCount === 3) {{
                        out.push(tri);
                    }} else if (inCount === 0) {{
                        // Bỏ tam giác hoàn toàn ngoài mặt phẳng
                    }} else if (inCount === 1) {{
                        if (in0) {{
                            const denom1 = Math.abs(d0 - d1) > 1e-9 ? (d0 - d1) : 1e-9;
                            const denom2 = Math.abs(d0 - d2) > 1e-9 ? (d0 - d2) : 1e-9;
                            const i1 = lerpCropVert(v0, v1, d0 / denom1, coordIndex, coordVal);
                            const i2 = lerpCropVert(v0, v2, d0 / denom2, coordIndex, coordVal);
                            out.push([v0, i1, i2]);
                        }} else if (in1) {{
                            const denom1 = Math.abs(d1 - d2) > 1e-9 ? (d1 - d2) : 1e-9;
                            const denom2 = Math.abs(d1 - d0) > 1e-9 ? (d1 - d0) : 1e-9;
                            const i1 = lerpCropVert(v1, v2, d1 / denom1, coordIndex, coordVal);
                            const i2 = lerpCropVert(v1, v0, d1 / denom2, coordIndex, coordVal);
                            out.push([v1, i1, i2]);
                        }} else {{
                            const denom1 = Math.abs(d2 - d0) > 1e-9 ? (d2 - d0) : 1e-9;
                            const denom2 = Math.abs(d2 - d1) > 1e-9 ? (d2 - d1) : 1e-9;
                            const i1 = lerpCropVert(v2, v0, d2 / denom1, coordIndex, coordVal);
                            const i2 = lerpCropVert(v2, v1, d2 / denom2, coordIndex, coordVal);
                            out.push([v2, i1, i2]);
                        }}
                    }} else if (inCount === 2) {{
                        if (!in0) {{
                            const denom1 = Math.abs(d1 - d0) > 1e-9 ? (d1 - d0) : 1e-9;
                            const denom2 = Math.abs(d2 - d0) > 1e-9 ? (d2 - d0) : 1e-9;
                            const i1 = lerpCropVert(v1, v0, d1 / denom1, coordIndex, coordVal);
                            const i2 = lerpCropVert(v2, v0, d2 / denom2, coordIndex, coordVal);
                            out.push([v1, v2, i1]);
                            out.push([v2, i2, i1]);
                        }} else if (!in1) {{
                            const denom1 = Math.abs(d2 - d1) > 1e-9 ? (d2 - d1) : 1e-9;
                            const denom2 = Math.abs(d0 - d1) > 1e-9 ? (d0 - d1) : 1e-9;
                            const i1 = lerpCropVert(v2, v1, d2 / denom1, coordIndex, coordVal);
                            const i2 = lerpCropVert(v0, v1, d0 / denom2, coordIndex, coordVal);
                            out.push([v2, v0, i1]);
                            out.push([v0, i2, i1]);
                        }} else {{
                            const denom1 = Math.abs(d0 - d2) > 1e-9 ? (d0 - d2) : 1e-9;
                            const denom2 = Math.abs(d1 - d2) > 1e-9 ? (d1 - d2) : 1e-9;
                            const i1 = lerpCropVert(v0, v2, d0 / denom1, coordIndex, coordVal);
                            const i2 = lerpCropVert(v1, v2, d1 / denom2, coordIndex, coordVal);
                            out.push([v0, v1, i1]);
                            out.push([v1, i2, i1]);
                        }}
                    }}
                }}
                return out;
            }}
            window.executeGeometryCrop = function() {{
                const tm = getTargetMesh();
                if (!tm || !tm.geometry) return;
                if (!tm.userData.originalFullGeometry) {{
                    tm.userData.originalFullGeometry = tm.geometry.clone();
                }}
                let sourceGeom = tm.userData.originalFullGeometry;
                if (sourceGeom.index) {{
                    sourceGeom = sourceGeom.toNonIndexed();
                }}
                const posAttr = sourceGeom.attributes.position;
                const normAttr = sourceGeom.attributes.normal;
                const uvAttr = sourceGeom.attributes.uv;
                const colAttr = sourceGeom.attributes.color;
                const peelEl = document.getElementById('crop-peel-loops');
                const peelLoops = peelEl ? (parseInt(peelEl.value) || 0) : 0;
                const antiJaggedEl = document.getElementById('crop-anti-jagged');
                const useAntiJagged = antiJaggedEl ? antiJaggedEl.checked : true;
                const triCount = posAttr.count / 3;
                const x0 = cropBounds.xMin, x1 = cropBounds.xMax;
                const y0 = cropBounds.yMin, y1 = cropBounds.yMax;
                const z0 = cropBounds.zMin, z1 = cropBounds.zMax;
                let finalTris = [];
                if (useAntiJagged && !cropInvert) {{
                    // --- THUẬT TOÁN CẮT PHẲNG CHÍNH XÁC (ANTI-JAGGED PLANAR SLICING) ---
                    // 1. Chuyển đổi dữ liệu tam giác ban đầu
                    const rawTris = [];
                    for (let t = 0; t < triCount; t++) {{
                        const idx0 = t * 3, idx1 = t * 3 + 1, idx2 = t * 3 + 2;
                        rawTris.push([
                            {{
                                x: posAttr.getX(idx0), y: posAttr.getY(idx0), z: posAttr.getZ(idx0),
                                nx: normAttr ? normAttr.getX(idx0) : 0, ny: normAttr ? normAttr.getY(idx0) : 0, nz: normAttr ? normAttr.getZ(idx0) : 1,
                                u: uvAttr ? uvAttr.getX(idx0) : 0, v: uvAttr ? uvAttr.getY(idx0) : 0,
                                r: colAttr ? colAttr.getX(idx0) : 1, g: colAttr ? colAttr.getY(idx0) : 1, b: colAttr ? colAttr.getZ(idx0) : 1
                            }},
                            {{
                                x: posAttr.getX(idx1), y: posAttr.getY(idx1), z: posAttr.getZ(idx1),
                                nx: normAttr ? normAttr.getX(idx1) : 0, ny: normAttr ? normAttr.getY(idx1) : 0, nz: normAttr ? normAttr.getZ(idx1) : 1,
                                u: uvAttr ? uvAttr.getX(idx1) : 0, v: uvAttr ? uvAttr.getY(idx1) : 0,
                                r: colAttr ? colAttr.getX(idx1) : 1, g: colAttr ? colAttr.getY(idx1) : 1, b: colAttr ? colAttr.getZ(idx1) : 1
                            }},
                            {{
                                x: posAttr.getX(idx2), y: posAttr.getY(idx2), z: posAttr.getZ(idx2),
                                nx: normAttr ? normAttr.getX(idx2) : 0, ny: normAttr ? normAttr.getY(idx2) : 0, nz: normAttr ? normAttr.getZ(idx2) : 1,
                                u: uvAttr ? uvAttr.getX(idx2) : 0, v: uvAttr ? uvAttr.getY(idx2) : 0,
                                r: colAttr ? colAttr.getX(idx2) : 1, g: colAttr ? colAttr.getY(idx2) : 1, b: colAttr ? colAttr.getZ(idx2) : 1
                            }}
                        ]);
                    }}
                    // 2. Xác định các mặt phẳng cắt đang kích hoạt (Active Planes)
                    let currentTris = rawTris;
                    const origMin = origMeshBBox.min;
                    const origMax = origMeshBBox.max;
                    const eps = 0.1; // mm
                    if (x0 > origMin.x + eps) {{
                        currentTris = sliceTrianglesByPlane(currentTris, (v) => v.x - x0, 0, x0);
                    }}
                    if (x1 < origMax.x - eps) {{
                        currentTris = sliceTrianglesByPlane(currentTris, (v) => x1 - v.x, 0, x1);
                    }}
                    if (y0 > origMin.y + eps) {{
                        currentTris = sliceTrianglesByPlane(currentTris, (v) => v.y - y0, 1, y0);
                    }}
                    if (y1 < origMax.y - eps) {{
                        currentTris = sliceTrianglesByPlane(currentTris, (v) => y1 - v.y, 1, y1);
                    }}
                    if (z0 > origMin.z + eps) {{
                        currentTris = sliceTrianglesByPlane(currentTris, (v) => v.z - z0, 2, z0);
                    }}
                    if (z1 < origMax.z - eps) {{
                        currentTris = sliceTrianglesByPlane(currentTris, (v) => z1 - v.z, 2, z1);
                    }}
                    finalTris = currentTris;
                }} else {{
                    // Fallback / Invert selection
                    for (let t = 0; t < triCount; t++) {{
                        const idx0 = t * 3, idx1 = t * 3 + 1, idx2 = t * 3 + 2;
                        let inside = true;
                        for (const idx of [idx0, idx1, idx2]) {{
                            const x = posAttr.getX(idx);
                            const y = posAttr.getY(idx);
                            const z = posAttr.getZ(idx);
                            if (x < x0 || x > x1 || y < y0 || y > y1 || z < z0 || z > z1) {{
                                inside = false;
                                break;
                            }}
                        }}
                        const keep = cropInvert ? !inside : inside;
                        if (keep) {{
                            finalTris.push([
                                {{
                                    x: posAttr.getX(idx0), y: posAttr.getY(idx0), z: posAttr.getZ(idx0),
                                    nx: normAttr ? normAttr.getX(idx0) : 0, ny: normAttr ? normAttr.getY(idx0) : 0, nz: normAttr ? normAttr.getZ(idx0) : 1,
                                    u: uvAttr ? uvAttr.getX(idx0) : 0, v: uvAttr ? uvAttr.getY(idx0) : 0,
                                    r: colAttr ? colAttr.getX(idx0) : 1, g: colAttr ? colAttr.getY(idx0) : 1, b: colAttr ? colAttr.getZ(idx0) : 1
                                }},
                                {{
                                    x: posAttr.getX(idx1), y: posAttr.getY(idx1), z: posAttr.getZ(idx1),
                                    nx: normAttr ? normAttr.getX(idx1) : 0, ny: normAttr ? normAttr.getY(idx1) : 0, nz: normAttr ? normAttr.getZ(idx1) : 1,
                                    u: uvAttr ? uvAttr.getX(idx1) : 0, v: uvAttr ? uvAttr.getY(idx1) : 0,
                                    r: colAttr ? colAttr.getX(idx1) : 1, g: colAttr ? colAttr.getY(idx1) : 1, b: colAttr ? colAttr.getZ(idx1) : 1
                                }},
                                {{
                                    x: posAttr.getX(idx2), y: posAttr.getY(idx2), z: posAttr.getZ(idx2),
                                    nx: normAttr ? normAttr.getX(idx2) : 0, ny: normAttr ? normAttr.getY(idx2) : 0, nz: normAttr ? normAttr.getZ(idx2) : 1,
                                    u: uvAttr ? uvAttr.getX(idx2) : 0, v: uvAttr ? uvAttr.getY(idx2) : 0,
                                    r: colAttr ? colAttr.getX(idx2) : 1, g: colAttr ? colAttr.getY(idx2) : 1, b: colAttr ? colAttr.getZ(idx2) : 1
                                }}
                            ]);
                        }}
                    }}
                }}
                // 3. Bóc tách viền rìa rác (Rim Peeling) nếu được chọn
                if (peelLoops > 0 && finalTris.length > 50) {{
                    for (let p = 0; p < peelLoops; p++) {{
                        const edgeMap = new Map();
                        const getKey = (v) => v.x.toFixed(2) + "_" + v.y.toFixed(2) + "_" + v.z.toFixed(2);
                        finalTris.forEach((t) => {{
                            for (let e = 0; e < 3; e++) {{
                                const kA = getKey(t[e]);
                                const kB = getKey(t[(e + 1) % 3]);
                                const edgeKey = kA < kB ? (kA + "|" + kB) : (kB + "|" + kA);
                                edgeMap.set(edgeKey, (edgeMap.get(edgeKey) || 0) + 1);
                            }}
                        }});
                        const boundaryVerts = new Set();
                        edgeMap.forEach((count, key) => {{
                            if (count === 1) {{
                                const parts = key.split("|");
                                boundaryVerts.add(parts[0]);
                                boundaryVerts.add(parts[1]);
                            }}
                        }});
                        if (boundaryVerts.size === 0) break;
                        // Chỉ loại bỏ các tam giác có ít nhất 2 đỉnh ở biên để bóc sạch lớp viền mà không tạo gai nhọn
                        const filteredTris = [];
                        finalTris.forEach((t) => {{
                            let bCount = 0;
                            for (let e = 0; e < 3; e++) {{
                                const vKey = getKey(t[e]);
                                if (boundaryVerts.has(vKey)) bCount++;
                            }}
                            if (bCount < 2) filteredTris.push(t);
                        }});
                        if (filteredTris.length > 10) finalTris = filteredTris;
                    }}
                }}
                if (finalTris.length === 0) {{
                    alert("Cảnh báo: Giới hạn cắt quá hẹp khiến không còn tam giác nào. Vui lòng mở rộng phạm vi cắt.");
                    return;
                }}
                // 4. Tạo BufferGeometry mới từ danh sách tam giác phẳng mịn
                const newPositions = [];
                const newNormals = [];
                const newUVs = [];
                const newColors = [];
                finalTris.forEach((t) => {{
                    for (let i = 0; i < 3; i++) {{
                        const v = t[i];
                        newPositions.push(v.x, v.y, v.z);
                        newNormals.push(v.nx, v.ny, v.nz);
                        newUVs.push(v.u, v.v);
                        newColors.push(v.r, v.g, v.b);
                    }}
                }});
                const newGeom = new THREE.BufferGeometry();
                newGeom.setAttribute('position', new THREE.Float32BufferAttribute(newPositions, 3));
                if (normAttr && newNormals.length === newPositions.length) {{
                    newGeom.setAttribute('normal', new THREE.Float32BufferAttribute(newNormals, 3));
                }}
                if (uvAttr && newUVs.length === (newPositions.length / 3) * 2) {{
                    newGeom.setAttribute('uv', new THREE.Float32BufferAttribute(newUVs, 2));
                }}
                if (colAttr && newColors.length === newPositions.length) {{
                    newGeom.setAttribute('color', new THREE.Float32BufferAttribute(newColors, 3));
                }}
                newGeom.computeVertexNormals();
                newGeom.computeBoundingBox();
                clearCropClipping();
                tm.geometry.dispose();
                tm.geometry = newGeom;
                tm.userData.isCropped = true;
                window.meshGeometryModified = true;
                tm.material.needsUpdate = true;
                calculateOrigBBox();
                setupSliderRanges();
                applyCropPreset('full');
                const msg = document.getElementById('crop-status-msg');
                if (msg) {{
                    msg.style.display = 'block';
                    msg.innerText = "✨ Đã cắt mô hình phẳng mịn (Anti-Jagged): " + (newPositions.length / 3).toLocaleString() + " đỉnh (" + finalTris.length.toLocaleString() + " tam giác sạch).";
                    setTimeout(() => {{ msg.style.display = 'none'; }}, 5000);
                }}
                if (typeof renderer !== 'undefined' && renderer && typeof scene !== 'undefined' && scene && typeof camera !== 'undefined' && camera) {{
                    renderer.render(scene, camera);
                }}
            }};
            window.restoreOriginalFullMesh = function() {{
                const tm = getTargetMesh();
                if (!tm || !tm.userData.originalFullGeometry) return;
                clearCropClipping();
                tm.geometry.dispose();
                tm.geometry = tm.userData.originalFullGeometry.clone();
                tm.geometry.computeVertexNormals();
                tm.geometry.computeBoundingBox();
                tm.userData.isCropped = false;
                window.meshGeometryModified = false;
                tm.material.needsUpdate = true;
                cropInvert = false;
                calculateOrigBBox();
                setupSliderRanges();
                applyCropPreset('full');
                const msg = document.getElementById('crop-status-msg');
                if (msg) {{
                    msg.style.display = 'block';
                    msg.innerText = "🔄 Đã khôi phục toàn bộ mô hình gốc ban đầu.";
                    setTimeout(() => {{ msg.style.display = 'none'; }}, 4000);
                }}
                if (typeof renderer !== 'undefined' && renderer && typeof scene !== 'undefined' && scene && typeof camera !== 'undefined' && camera) {{
                    renderer.render(scene, camera);
                }}
            }};
            window.generateCurrentMeshOBJText = function() {{
                const tm = getTargetMesh();
                if (!tm || !tm.geometry) return null;
                const geom = tm.geometry;
                const pos = geom.attributes.position;
                const norm = geom.attributes.normal;
                const uvs = geom.attributes.uv;
                if (!pos || pos.count === 0) return null;
                const nl = String.fromCharCode(10);
                let objData = "# ArUco Face 3D Studio - Export" + nl;
                objData += "mtllib face_texture.mtl" + nl + "usemtl default" + nl;
                // Spatial welding: Weld coincident vertices into a watertight indexed 2-manifold
                // Precision: 0.01 mm for 3D coordinates, 0.002 for UV coordinates
                const uniqueVerts = [];
                const uniqueUVs = [];
                const uniqueNorms = [];
                const vertMap = new Map();
                const faces = [];

                const triCount = Math.floor(pos.count / 3);
                for (let t = 0; t < triCount; t++) {{
                    const tri = [];
                    for (let c = 0; c < 3; c++) {{
                        const idx = t * 3 + c;
                        const x = pos.getX(idx);
                        const y = pos.getY(idx);
                        const z = pos.getZ(idx);
                        const u = uvs ? uvs.getX(idx) : 0;
                        const v = uvs ? uvs.getY(idx) : 0;
                        const nx = norm ? norm.getX(idx) : 0;
                        const ny = norm ? norm.getY(idx) : 0;
                        const nz = norm ? norm.getZ(idx) : 1;

                        const qx = Math.round(x * 100);
                        const qy = Math.round(y * 100);
                        const qz = Math.round(z * 100);
                        const qu = Math.round(u * 500);
                        const qv = Math.round(v * 500);
                        const key = qx + '_' + qy + '_' + qz + '_' + qu + '_' + qv;

                        let vIndex = vertMap.get(key);
                        if (vIndex === undefined) {{
                            uniqueVerts.push([x, y, z]);
                            if (uvs) uniqueUVs.push([u, v]);
                            if (norm) uniqueNorms.push([nx, ny, nz]);
                            vIndex = uniqueVerts.length;
                            vertMap.set(key, vIndex);
                        }}
                        tri.push(vIndex);
                    }}
                    if (tri[0] !== tri[1] && tri[1] !== tri[2] && tri[0] !== tri[2]) {{
                        faces.push(tri);
                    }}
                }}

                for (let i = 0; i < uniqueVerts.length; i++) {{
                    const v = uniqueVerts[i];
                    objData += "v " + v[0].toFixed(4) + " " + v[1].toFixed(4) + " " + v[2].toFixed(4) + nl;
                }}
                if (uvs && uniqueUVs.length > 0) {{
                    for (let i = 0; i < uniqueUVs.length; i++) {{
                        const uv = uniqueUVs[i];
                        objData += "vt " + uv[0].toFixed(5) + " " + uv[1].toFixed(5) + nl;
                    }}
                }}
                if (norm && uniqueNorms.length > 0) {{
                    for (let i = 0; i < uniqueNorms.length; i++) {{
                        const n = uniqueNorms[i];
                        objData += "vn " + n[0].toFixed(4) + " " + n[1].toFixed(4) + " " + n[2].toFixed(4) + nl;
                    }}
                }}
                for (let t = 0; t < faces.length; t++) {{
                    const f = faces[t];
                    const i1 = f[0], i2 = f[1], i3 = f[2];
                    if (uvs && norm) {{
                        objData += "f " + i1 + "/" + i1 + "/" + i1 + " " + i2 + "/" + i2 + "/" + i2 + " " + i3 + "/" + i3 + "/" + i3 + nl;
                    }} else if (norm) {{
                        objData += "f " + i1 + "//" + i1 + " " + i2 + "//" + i2 + " " + i3 + "//" + i3 + nl;
                    }} else {{
                        objData += "f " + i1 + " " + i2 + " " + i3 + nl;
                    }}
                }}
                return objData;
            }};
            window.downloadCurrentCroppedOBJ = function() {{
                const objData = window.generateCurrentMeshOBJText();
                if (!objData) return;
                const blob = new Blob([objData], {{ type: 'text/plain' }});
                const link = document.createElement('a');
                link.href = URL.createObjectURL(blob);
                link.download = "face_model_cropped_studio.obj";
                link.click();
                URL.revokeObjectURL(link.href);
            }};
            // --- 3D PHOTOSHOP HEALING BRUSH STUDIO (CONTENT-AWARE & HARMONIC POISSON) ---
            window.healModeActive = false;
            let isHealing = false;
            let isAltPressed = false;
            let isSamplingSource = false;
            let healCursorRing = null;
            let healSourceMarker = null;
            const healUndoStack = [];
            const MAX_HEAL_UNDO = 8;
            let healStrokeOrigin = null;
            let lastDabPoint3D = null;
            let lastDabTime = 0;
            function getPixelRadiusAtHit(hit, radiusMm, cw, ch) {{
                if (hit && hit.face && hit.object && hit.object.geometry) {{
                    const geom = hit.object.geometry;
                    const posAttr = geom.attributes.position;
                    const uvAttr = geom.attributes.uv;
                    if (posAttr && uvAttr) {{
                        const a = hit.face.a;
                        const b = hit.face.b;
                        const c = hit.face.c;
                        const pA = new THREE.Vector3().fromBufferAttribute(posAttr, a);
                        const pB = new THREE.Vector3().fromBufferAttribute(posAttr, b);
                        const pC = new THREE.Vector3().fromBufferAttribute(posAttr, c);
                        const uvA = new THREE.Vector2().fromBufferAttribute(uvAttr, a);
                        const uvB = new THREE.Vector2().fromBufferAttribute(uvAttr, b);
                        const uvC = new THREE.Vector2().fromBufferAttribute(uvAttr, c);
                        const d3D_AB = pA.distanceTo(pB);
                        const dUV_AB = uvA.distanceTo(uvB);
                        const d3D_AC = pA.distanceTo(pC);
                        const dUV_AC = uvA.distanceTo(uvC);
                        let sumScale = 0, countScale = 0;
                        const avgDim = Math.sqrt(cw * ch);
                        if (d3D_AB > 0.05 && dUV_AB > 0.0001) {{
                            sumScale += (dUV_AB * avgDim) / d3D_AB;
                            countScale++;
                        }}
                        if (d3D_AC > 0.05 && dUV_AC > 0.0001) {{
                            sumScale += (dUV_AC * avgDim) / d3D_AC;
                            countScale++;
                        }}
                        if (countScale > 0) {{
                            const localPxPerMm = sumScale / countScale;
                            if (localPxPerMm >= 0.8 && localPxPerMm <= 80.0) {{
                                return Math.max(6, Math.round(radiusMm * localPxPerMm));
                            }}
                        }}
                    }}
                }}
                const fallbackPxPerMm = Math.max(2.0, (cw * 0.90) / 160.0);
                return Math.max(6, Math.round(radiusMm * fallbackPxPerMm));
            }}
            const healSettings = {{
                mode: 'spot', // 'spot', 'sample', 'blur', 'weld'
                radiusMm: 18.0,
                hardness: 35.0, // percent (Photoshop brush hardness)
                strength: 85.0, // percent (Flow / Strength)
                sourceAnchor: null // {{ x, y, point3D, normal }}
            }};
            window.ensureHealCanvas = function() {{
                if (window.healCanvas && window.healCtx) return true;
                let srcImage = null;
                let sourceTexture = window.loadedFaceTexture || loadedFaceTexture;
                if (sourceTexture && sourceTexture.image) {{
                    srcImage = sourceTexture.image;
                }} else {{
                    const tm = getTargetMesh();
                    if (tm && tm.material && tm.material.map && tm.material.map.image) {{
                        srcImage = tm.material.map.image;
                        sourceTexture = tm.material.map;
                    }}
                }}
                if (srcImage && (srcImage.width || srcImage.naturalWidth)) {{
                    try {{
                        const w = srcImage.naturalWidth || srcImage.width || 1024;
                        const h = srcImage.naturalHeight || srcImage.height || 1024;
                        const canvas = document.createElement('canvas');
                        canvas.width = w;
                        canvas.height = h;
                        const ctx = canvas.getContext('2d', {{ willReadFrequently: true }});
                        ctx.drawImage(srcImage, 0, 0);
                        window.healCanvas = canvas;
                        window.healCtx = ctx;

                        if (!window.pristineSkinTextureCanvas) {{
                            const pCanvas = document.createElement('canvas');
                            pCanvas.width = w;
                            pCanvas.height = h;
                            pCanvas.getContext('2d', {{ willReadFrequently: true }}).drawImage(canvas, 0, 0);
                            window.pristineSkinTextureCanvas = pCanvas;
                        }}
                        const canvasTex = new THREE.CanvasTexture(canvas);
                        canvasTex.encoding = THREE.sRGBEncoding;
                        canvasTex.wrapS = THREE.ClampToEdgeWrapping;
                        canvasTex.wrapT = THREE.ClampToEdgeWrapping;
                        canvasTex.needsUpdate = true;
                        window.loadedFaceTexture = canvasTex;
                        loadedFaceTexture = canvasTex;
                        if (targetObject) {{
                            targetObject.traverse((c) => {{
                                if (c.isMesh && c.material) {{
                                    c.material.map = canvasTex;
                                    c.material.userData.originalMap = canvasTex;
                                    c.material.needsUpdate = true;
                                }}
                            }});
                        }}
                        return true;
                    }} catch(e) {{
                        console.warn("ensureHealCanvas error:", e);
                    }}
                }}
                return false;
            }};
            function initHealCursorRing() {{
                if (healCursorRing) return;
                const ringGeom = new THREE.RingGeometry(0.92, 1.0, 36);
                const ringMat = new THREE.MeshBasicMaterial({{
                    color: 0xa78bfa,
                    side: THREE.DoubleSide,
                    transparent: true,
                    opacity: 0.90,
                    depthTest: false
                }});
                healCursorRing = new THREE.Mesh(ringGeom, ringMat);
                healCursorRing.renderOrder = 9999;
                healCursorRing.visible = false;
                scene.add(healCursorRing);
            }}
            function initHealSourceMarker() {{
                if (healSourceMarker) return;
                const group = new THREE.Group();
                // Outer targeting ring
                const ringGeom = new THREE.RingGeometry(2.0, 2.6, 24);
                const ringMat = new THREE.MeshBasicMaterial({{
                    color: 0x38bdf8,
                    side: THREE.DoubleSide,
                    transparent: true,
                    opacity: 0.95,
                    depthTest: false
                }});
                const ring = new THREE.Mesh(ringGeom, ringMat);
                group.add(ring);
                // Photoshop-style Precision Crosshair Lines
                const lineMat = new THREE.LineBasicMaterial({{
                    color: 0x38bdf8,
                    transparent: true,
                    opacity: 0.95,
                    depthTest: false
                }});
                const pX = [new THREE.Vector3(-4.5, 0, 0), new THREE.Vector3(4.5, 0, 0)];
                const geomX = new THREE.BufferGeometry().setFromPoints(pX);
                group.add(new THREE.Line(geomX, lineMat));
                const pY = [new THREE.Vector3(0, -4.5, 0), new THREE.Vector3(0, 4.5, 0)];
                const geomY = new THREE.BufferGeometry().setFromPoints(pY);
                group.add(new THREE.Line(geomY, lineMat));
                group.renderOrder = 9999;
                group.visible = false;
                scene.add(group);
                healSourceMarker = group;
            }}
            function updateHealCursorRing(hit) {{
                if (!healCursorRing) initHealCursorRing();
                healCursorRing.visible = true;
                const r = healSettings.radiusMm || 18.0;
                healCursorRing.scale.set(r, r, 1);
                if (isAltPressed || isSamplingSource) {{
                    healCursorRing.material.color.setHex(0x38bdf8);
                }} else {{
                    healCursorRing.material.color.setHex(0xa78bfa);
                }}
                const norm = hit.face ? hit.face.normal.clone() : new THREE.Vector3(0, 0, 1);
                norm.transformDirection(hit.object.matrixWorld).normalize();
                healCursorRing.position.copy(hit.point).addScaledVector(norm, 0.4);
                healCursorRing.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), norm);
            }}
            function hideHealCursorRing() {{
                if (healCursorRing && healCursorRing.visible) {{
                    healCursorRing.visible = false;
                }}
            }}
            function updateHealSourceMarker(pos3D, norm3D) {{
                if (!healSourceMarker) initHealSourceMarker();
                if (!pos3D) {{
                    healSourceMarker.visible = false;
                    return;
                }}
                healSourceMarker.visible = true;
                const n = norm3D ? norm3D.clone().normalize() : new THREE.Vector3(0, 0, 1);
                healSourceMarker.position.copy(pos3D).addScaledVector(n, 0.5);
                healSourceMarker.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), n);
                if (renderer && scene && camera) renderer.render(scene, camera);
            }}
                        // --- UNIVERSAL PANEL DRAG & MINIMIZE SYSTEM ---
            window.clampAllPanelsToViewport = function() {{
                const ids = ['nav-panel', 'lighting-panel', 'crop-panel', 'heal-panel', 'refine-panel', 'settings'];
                const vw = window.innerWidth || document.documentElement.clientWidth || 800;
                const vh = window.innerHeight || document.documentElement.clientHeight || 600;
                ids.forEach((id) => {{
                    const p = document.getElementById(id);
                    if (!p || p.style.display === 'none') return;
                    if (p.style.left && p.style.left !== 'auto') {{
                        const rect = p.getBoundingClientRect();
                        const maxL = Math.max(10, vw - rect.width - 12);
                        const maxT = Math.max(10, vh - 44);
                        const clampedL = Math.max(10, Math.min(maxL, rect.left));
                        const clampedT = Math.max(10, Math.min(maxT, rect.top));
                        p.style.left = clampedL + 'px';
                        p.style.top = clampedT + 'px';
                    }}
                }});
            }};

            window.toggleMinimizePanel = function(panelId) {{
                const p = document.getElementById(panelId);
                if (!p) return;
                const isMin = p.classList.toggle('panel-minimized');
                const btn = p.querySelector('.minimize-panel-btn');
                if (btn) {{
                    btn.innerText = isMin ? '+' : '−';
                    btn.title = isMin ? 'Expand tool panel' : 'Collapse tool panel';
                }}
                setTimeout(window.clampAllPanelsToViewport, 30);
            }};

            function makePanelDraggable(panel, handle) {{
                if (!panel || !handle) return;
                handle.style.cursor = 'move';

                let isPointerDown = false;
                let isDragging = false;
                let startX = 0, startY = 0;
                let initialLeft = 0, initialTop = 0;

                handle.addEventListener('pointerdown', (e) => {{
                    if (e.target.closest('button') || e.target.closest('input') || e.target.closest('select') || e.target.closest('.nav-toggle-btn') || e.target.closest('.nav-btn') || e.target.closest('.rotate-btn')) return;
                    isPointerDown = true;
                    isDragging = false;
                    startX = e.clientX;
                    startY = e.clientY;

                    const rect = panel.getBoundingClientRect();
                    initialLeft = rect.left;
                    initialTop = rect.top;

                    try {{ handle.setPointerCapture(e.pointerId); }} catch(err) {{}}
                    e.stopPropagation();
                }});

                handle.addEventListener('pointermove', (e) => {{
                    if (!isPointerDown) return;
                    const dx = e.clientX - startX;
                    const dy = e.clientY - startY;

                    if (!isDragging) {{
                        if (Math.hypot(dx, dy) < 4) return;
                        isDragging = true;
                        panel.style.position = 'fixed';
                        panel.style.left = initialLeft + 'px';
                        panel.style.top = initialTop + 'px';
                        panel.style.right = 'auto';
                        panel.style.bottom = 'auto';
                        panel.style.zIndex = '9999';
                    }}

                    let newLeft = initialLeft + dx;
                    let newTop = initialTop + dy;

                    const maxLeft = Math.max(10, window.innerWidth - panel.offsetWidth - 12);
                    const maxTop = Math.max(10, window.innerHeight - 45);

                    newLeft = Math.max(10, Math.min(maxLeft, newLeft));
                    newTop = Math.max(10, Math.min(maxTop, newTop));

                    panel.style.left = newLeft + 'px';
                    panel.style.top = newTop + 'px';

                    e.stopPropagation();
                }});

                const stopDrag = (e) => {{
                    if (isPointerDown) {{
                        isPointerDown = false;
                        isDragging = false;
                        try {{ handle.releasePointerCapture(e.pointerId); }} catch(err) {{}}
                        e.stopPropagation();
                    }}
                }};

                handle.addEventListener('pointerup', stopDrag);
                handle.addEventListener('pointercancel', stopDrag);

                // Double click header to minimize/restore
                handle.addEventListener('dblclick', (e) => {{
                    if (e.target.closest('button') || e.target.closest('input') || e.target.closest('.nav-toggle-btn')) return;
                    if (panel.id === 'nav-panel') {{
                        window.toggleNavPanel();
                    }} else {{
                        window.toggleMinimizePanel(panel.id);
                    }}
                }});
            }}

            window.enterHealMode = function() {{
                window.healModeActive = true;
                currentTool = 'heal';
                if (controls) controls.enabled = false;
                const hPanel = document.getElementById('heal-panel');
                if (hPanel) hPanel.style.display = 'flex';
                const btn = document.getElementById('t-heal');
                if (btn) btn.classList.add('active');
                if (typeof cropModeActive !== 'undefined' && cropModeActive && window.exitCropMode) {{
                    window.exitCropMode();
                }}
                if (typeof lightingPanelVisible !== 'undefined' && lightingPanelVisible && window.toggleLightingPanel) {{
                    window.toggleLightingPanel();
                }}
                if (typeof settingsPanelVisible !== 'undefined' && settingsPanelVisible && window.toggleSettingsPanel) {{
                    window.toggleSettingsPanel();
                }}
                window.ensureHealCanvas();
                if (targetObject && window.loadedFaceTexture) {{
                    targetObject.traverse((c) => {{
                        if (c.isMesh && c.material) {{
                            c.material.map = window.loadedFaceTexture;
                            c.material.needsUpdate = true;
                        }}
                    }});
                }}
                initHealCursorRing();
                initHealSourceMarker();
                document.body.style.cursor = 'crosshair';
            }};
            window.exitHealMode = function() {{
                window.healModeActive = false;
                isHealing = false;
                isAltPressed = false;
                isSamplingSource = false;
                currentTool = 'view';
                const hPanel = document.getElementById('heal-panel');
                if (hPanel) hPanel.style.display = 'none';
                const btn = document.getElementById('t-heal');
                if (btn) btn.classList.remove('active');
                hideHealCursorRing();
                if (healSourceMarker) healSourceMarker.visible = false;
                if (controls) controls.enabled = true;
                document.body.style.cursor = 'default';
            }};
            window.toggleHealPanel = function() {{
                if (window.healModeActive) {{
                    window.exitHealMode();
                }} else {{
                    window.enterHealMode();
                }}
            }};
            window.setHealMode = function(mode) {{
                healSettings.mode = mode;
                document.querySelectorAll('.heal-mode-btn').forEach(b => b.classList.remove('active'));
                const btn = document.getElementById('btn-heal-' + mode);
                if (btn) btn.classList.add('active');
                const sampleCard = document.getElementById('heal-sample-card');
                if (sampleCard) {{
                    sampleCard.style.display = (mode === 'sample') ? 'block' : 'none';
                }}
                if (healSourceMarker) {{
                    healSourceMarker.visible = (mode === 'sample' && healSettings.sourceAnchor !== null);
                    if (renderer && scene && camera) renderer.render(scene, camera);
                }}
            }};
            window.onHealParamChange = function() {{
                const sRad = document.getElementById('heal-radius');
                const sHrd = document.getElementById('heal-hardness');
                const sStr = document.getElementById('heal-strength');
                if (sRad) {{
                    healSettings.radiusMm = parseFloat(sRad.value) || 18.0;
                    const lbl = document.getElementById('val-heal-radius');
                    if (lbl) lbl.innerText = healSettings.radiusMm.toFixed(0) + " mm";
                }}
                if (sHrd) {{
                    healSettings.hardness = parseFloat(sHrd.value) || 35.0;
                    const lbl = document.getElementById('val-heal-hardness');
                    if (lbl) lbl.innerText = healSettings.hardness.toFixed(0) + "%";
                }}
                if (sStr) {{
                    healSettings.strength = parseFloat(sStr.value) || 85.0;
                    const lbl = document.getElementById('val-heal-strength');
                    if (lbl) lbl.innerText = healSettings.strength.toFixed(0) + "%";
                }}
            }};
            window.activateSourceSampler = function() {{
                isSamplingSource = true;
                window.setHealMode('sample');
                document.body.style.cursor = 'crosshair';
                const statusMsg = document.getElementById('heal-source-status');
                if (statusMsg) {{
                    statusMsg.innerHTML = '<span style="color:#67e8f9; font-weight:700;">🎯 Đang chờ: Nhấp chuột lên vùng da đẹp trên mô hình 3D!</span>';
                }}
            }};
            function setHealSourceFromHit(hit) {{
                isSamplingSource = false;
                if (!hit.uv || !window.ensureHealCanvas()) return;
                const cw = window.healCanvas.width;
                const ch = window.healCanvas.height;
                const sx = Math.round(hit.uv.x * cw);
                const sy = Math.round((1.0 - hit.uv.y) * ch);
                healSettings.sourceAnchor = {{
                    x: sx,
                    y: sy,
                    point3D: hit.point.clone(),
                    normal: hit.face ? hit.face.normal.clone() : new THREE.Vector3(0, 0, 1)
                }};
                window.setHealMode('sample');
                updateHealSourceMarker(hit.point, hit.face ? hit.face.normal : null);
                // Update thumbnail preview
                const previewCanvas = document.getElementById('heal-source-preview');
                if (previewCanvas && window.healCanvas) {{
                    const pctx = previewCanvas.getContext('2d');
                    pctx.clearRect(0, 0, 36, 36);
                    try {{
                        const pr = 18;
                        pctx.drawImage(
                            window.healCanvas,
                            Math.max(0, sx - pr), Math.max(0, sy - pr), pr * 2, pr * 2,
                            0, 0, 36, 36
                        );
                    }} catch(e) {{}}
                }}
                const statusMsg = document.getElementById('heal-source-status');
                if (statusMsg) {{
                    statusMsg.innerHTML = `✅ <b>Đã ghim mẫu da</b> tại pixel (${{sx}}, ${{sy}}).<br>Bây giờ hãy quét cọ lên vết cần chữa lành!`;
                }}
            }}
            function pushHealUndo() {{
                window.ensureHealCanvas();
                const entry = {{}};
                if (window.healCanvas && window.healCtx) {{
                    const cw = window.healCanvas.width;
                    const ch = window.healCanvas.height;
                    entry.imageData = window.healCtx.getImageData(0, 0, cw, ch);
                }}
                const tm = getTargetMesh();
                if (tm && tm.geometry && tm.geometry.attributes.position) {{
                    entry.positions = tm.geometry.attributes.position.array.slice();
                }}
                healUndoStack.push(entry);
                if (healUndoStack.length > MAX_HEAL_UNDO) {{
                    healUndoStack.shift();
                }}
            }}
            window.undoHeal = function() {{
                if (healUndoStack.length === 0) return;
                const entry = healUndoStack.pop();
                if (entry.imageData && window.healCtx) {{
                    window.healCtx.putImageData(entry.imageData, 0, 0);
                    if (window.loadedFaceTexture) window.loadedFaceTexture.needsUpdate = true;
                }}
                const tm = getTargetMesh();
                if (entry.positions && tm && tm.geometry && tm.geometry.attributes.position) {{
                    tm.geometry.attributes.position.array.set(entry.positions);
                    tm.geometry.attributes.position.needsUpdate = true;
                    tm.geometry.computeVertexNormals();
                    if (tm.geometry.attributes.normal) tm.geometry.attributes.normal.needsUpdate = true;
                }}
                if (renderer && scene && camera) renderer.render(scene, camera);
            }};
            window.resetHealModifications = function() {{
                if (healUndoStack.length > 0) {{
                    const first = healUndoStack[0];
                    healUndoStack.length = 0;
                    if (first.imageData && window.healCtx) {{
                        window.healCtx.putImageData(first.imageData, 0, 0);
                        if (window.loadedFaceTexture) window.loadedFaceTexture.needsUpdate = true;
                    }}
                    const tm = getTargetMesh();
                    if (first.positions && tm && tm.geometry && tm.geometry.attributes.position) {{
                        tm.geometry.attributes.position.array.set(first.positions);
                        tm.geometry.attributes.position.needsUpdate = true;
                        tm.geometry.computeVertexNormals();
                        if (tm.geometry.attributes.normal) tm.geometry.attributes.normal.needsUpdate = true;
                    }}
                    if (renderer && scene && camera) renderer.render(scene, camera);
                }}
            }};
            // --- CORE ENGINE: PHOTOSHOP HEALING BRUSH (HARMONIC LIGHTING + FREQUENCY SEPARATION - 60 FPS) ---
            function applyPhotoshopHealing(tx, ty, sx, sy, r, hardnessVal, strengthVal, isSpot) {{
                const canvas = window.healCanvas;
                const ctx = window.healCtx;
                if (!canvas || !ctx) return;
                const cw = canvas.width;
                const ch = canvas.height;
                // 1. Đọc duy nhất 1 lần hộp vùng ảnh mở rộng (chứa cả vành đai lấy mẫu) để triệt tiêu độ trễ
                const ringRadius = Math.round(r * 1.25);
                const x0 = Math.max(0, tx - ringRadius);
                const y0 = Math.max(0, ty - ringRadius);
                const x1 = Math.min(cw, tx + ringRadius + 1);
                const y1 = Math.min(ch, ty + ringRadius + 1);
                const boxW = x1 - x0;
                const boxH = y1 - y0;
                if (boxW <= 0 || boxH <= 0) return;
                const patchImgData = ctx.getImageData(x0, y0, boxW, boxH);
                const patchData = patchImgData.data;
                // 2. Lấy mẫu vành đai trực tiếp từ mảng bộ nhớ (Zero GPU-CPU stall)
                const numSamples = 24;
                let sumR = 0, sumG = 0, sumB = 0, validSamples = 0;
                let gradXR = 0, gradXG = 0, gradXB = 0;
                let gradYR = 0, gradYG = 0, gradYB = 0;
                for (let i = 0; i < numSamples; i++) {{
                    const theta = (i / numSamples) * Math.PI * 2;
                    const cosT = Math.cos(theta);
                    const sinT = Math.sin(theta);
                    const lx = Math.round(tx - x0 + cosT * ringRadius);
                    const ly = Math.round(ty - y0 + sinT * ringRadius);
                    if (lx >= 0 && lx < boxW && ly >= 0 && ly < boxH) {{
                        const idx = (ly * boxW + lx) * 4;
                        const pr = patchData[idx];
                        const pg = patchData[idx + 1];
                        const pb = patchData[idx + 2];
                        const lum = 0.299 * pr + 0.587 * pg + 0.114 * pb;
                        // Lọc bỏ tem ArUco đen hoặc điểm bóng gắt
                        if (lum >= 20 && lum <= 245) {{
                            sumR += pr; sumG += pg; sumB += pb;
                            gradXR += pr * cosT; gradXG += pg * cosT; gradXB += pb * cosT;
                            gradYR += pr * sinT; gradYG += pg * sinT; gradYB += pb * sinT;
                            validSamples++;
                        }}
                    }}
                }}
                let meanR = 210, meanG = 160, meanB = 135;
                let slopeXR = 0, slopeXG = 0, slopeXB = 0;
                let slopeYR = 0, slopeYG = 0, slopeYB = 0;
                if (validSamples >= 4) {{
                    meanR = sumR / validSamples;
                    meanG = sumG / validSamples;
                    meanB = sumB / validSamples;
                    const normFactor = 2.0 / (validSamples * ringRadius);
                    slopeXR = gradXR * normFactor;
                    slopeXG = gradXG * normFactor;
                    slopeXB = gradXB * normFactor;
                    slopeYR = gradYR * normFactor;
                    slopeYG = gradYG * normFactor;
                    slopeYB = gradYB * normFactor;
                }}
                // 3. Trích xuất mảng da mẫu (Healing Brush mode)
                let sourceData = null;
                let srcBoxW = boxW, srcBoxH = boxH;
                let avgSrcR = meanR, avgSrcG = meanG, avgSrcB = meanB;
                if (!isSpot && sx !== undefined && sy !== undefined) {{
                    const sx0 = Math.max(0, sx - ringRadius);
                    const sy0 = Math.max(0, sy - ringRadius);
                    const sx1 = Math.min(cw, sx0 + boxW);
                    const sy1 = Math.min(ch, sy0 + boxH);
                    srcBoxW = sx1 - sx0;
                    srcBoxH = sy1 - sy0;
                    if (srcBoxW > 0 && srcBoxH > 0) {{
                        sourceData = ctx.getImageData(sx0, sy0, srcBoxW, srcBoxH).data;
                        let sr = 0, sg = 0, sb = 0, scnt = 0;
                        for (let k = 0; k < sourceData.length; k += 16) {{
                            sr += sourceData[k]; sg += sourceData[k + 1]; sb += sourceData[k + 2];
                            scnt++;
                        }}
                        if (scnt > 0) {{
                            avgSrcR = sr / scnt; avgSrcG = sg / scnt; avgSrcB = sb / scnt;
                        }}
                    }}
                }}
                // 4. Tham số hòa trộn biên mềm chuẩn Photoshop (Feather Hermite curve)
                const hardness = Math.max(0.1, Math.min(0.95, hardnessVal / 100.0));
                const featherWidth = r * (1.0 - hardness * 0.85);
                const baseStr = strengthVal / 100.0;
                const str = isSpot ? Math.max(0.85, baseStr) : baseStr;
                const rSq = r * r;
                // 5. Nội suy ánh sáng Poisson Dirichlet bậc 1 theo thời gian thực O(1) per pixel
                for (let iy = 0; iy < boxH; iy++) {{
                    const py = y0 + iy;
                    const dy = py - ty;
                    const dySq = dy * dy;
                    for (let ix = 0; ix < boxW; ix++) {{
                        const px = x0 + ix;
                        const dx = px - tx;
                        const distSq = dx * dx + dySq;
                        if (distSq <= rSq) {{
                            const dist = Math.sqrt(distSq);
                            let t = 1.0;
                            if (dist > (r - featherWidth)) {{
                                t = (r - dist) / featherWidth;
                                t = Math.max(0.0, Math.min(1.0, t));
                            }}
                            const weight = (3 * t * t - 2 * t * t * t) * str;
                            // A. Trường ánh sáng điều hòa Dirichlet: Mean + Linear Gradient
                            const baseR = meanR + slopeXR * dx + slopeYR * dy;
                            const baseG = meanG + slopeXG * dx + slopeYG * dy;
                            const baseB = meanB + slopeXB * dx + slopeYB * dy;
                            // B. Vân da tần số cao (High-Frequency Texture)
                            let texR = 0, texG = 0, texB = 0;
                            if (!isSpot && sourceData && ix < srcBoxW && iy < srcBoxH) {{
                                const sIdx = (iy * srcBoxW + ix) * 4;
                                texR = sourceData[sIdx]     - avgSrcR;
                                texG = sourceData[sIdx + 1] - avgSrcG;
                                texB = sourceData[sIdx + 2] - avgSrcB;
                            }} else {{
                                // Cấy hạt vi mô tự nhiên để da không bao giờ bị bệt
                                const grain = (Math.random() - 0.5) * 3.5;
                                texR = grain;
                                texG = grain * 0.85;
                                texB = grain * 0.70;
                            }}
                            const healedR = Math.max(0, Math.min(255, baseR + texR));
                            const healedG = Math.max(0, Math.min(255, baseG + texG));
                            const healedB = Math.max(0, Math.min(255, baseB + texB));
                            const pIdx = (iy * boxW + ix) * 4;
                            patchData[pIdx]     = Math.round(patchData[pIdx]     * (1.0 - weight) + healedR * weight);
                            patchData[pIdx + 1] = Math.round(patchData[pIdx + 1] * (1.0 - weight) + healedG * weight);
                            patchData[pIdx + 2] = Math.round(patchData[pIdx + 2] * (1.0 - weight) + healedB * weight);
                        }}
                    }}
                }}
                ctx.putImageData(patchImgData, x0, y0);
                window.textureModified = true;
            }}
            function apply3DHealAtHit(hit, isSingleClick = false) {{
                if (!hit) return;
                // Mode 4: 3D Mesh Weld
                if (healSettings.mode === 'weld') {{
                    applyMeshWeldAtPoint(hit.point, healSettings.radiusMm, healSettings.strength);
                    return;
                }}
                if (!hit.uv || !window.ensureHealCanvas()) return;
                // Throttling / Dab spacing during drag to maintain 60 FPS
                const now = Date.now();
                if (!isSingleClick && lastDabPoint3D) {{
                    const distMoved = hit.point.distanceTo(lastDabPoint3D);
                    const minSpacing = healSettings.radiusMm * 0.28;
                    if (distMoved < minSpacing && (now - lastDabTime) < 25) {{
                        return;
                    }}
                }}
                lastDabPoint3D = hit.point.clone();
                lastDabTime = now;
                const cw = window.healCanvas.width;
                const ch = window.healCanvas.height;
                const tx = Math.round(hit.uv.x * cw);
                const ty = Math.round((1.0 - hit.uv.y) * ch);
                // Tính toán bán kính pixel cục bộ chính xác 1:1 theo tam giác bề mặt 3D
                const rPx = getPixelRadiusAtHit(hit, healSettings.radiusMm, cw, ch);
                if (healSettings.mode === 'spot') {{
                    applyPhotoshopHealing(tx, ty, 0, 0, rPx, healSettings.hardness, healSettings.strength, true);
                }} else if (healSettings.mode === 'sample') {{
                    let sx = tx, sy = ty;
                    if (healSettings.sourceAnchor) {{
                        const dX = healStrokeOrigin ? (tx - healStrokeOrigin.x) : 0;
                        const dY = healStrokeOrigin ? (ty - healStrokeOrigin.y) : 0;
                        sx = healSettings.sourceAnchor.x + dX;
                        sy = healSettings.sourceAnchor.y + dY;
                        if (healSourceMarker && healSettings.sourceAnchor.point3D && healStrokeOrigin && healStrokeOrigin.point3D) {{
                            const dWorld = hit.point.clone().sub(healStrokeOrigin.point3D);
                            healSourceMarker.position.copy(healSettings.sourceAnchor.point3D).add(dWorld);
                        }}
                    }}
                    applyPhotoshopHealing(tx, ty, sx, sy, rPx, healSettings.hardness, healSettings.strength, false);
                }} else if (healSettings.mode === 'blur') {{
                    applyBlurAtPixel(tx, ty, rPx, healSettings.strength, healSettings.hardness);
                }}
                if (hit.object && hit.object.material) {{
                    if (hit.object.material.map !== window.loadedFaceTexture && window.loadedFaceTexture) {{
                        hit.object.material.map = window.loadedFaceTexture;
                        hit.object.material.needsUpdate = true;
                    }}
                    if (hit.object.material.map) {{
                        hit.object.material.map.needsUpdate = true;
                    }}
                }}
                const tmVisual = getTargetMesh();
                if (tmVisual && tmVisual.material) {{
                    if (tmVisual.material.map !== window.loadedFaceTexture && window.loadedFaceTexture) {{
                        tmVisual.material.map = window.loadedFaceTexture;
                    }}
                    if (tmVisual.material.map) tmVisual.material.map.needsUpdate = true;
                    tmVisual.material.needsUpdate = true;
                }}
                if (window.loadedFaceTexture) {{
                    window.loadedFaceTexture.needsUpdate = true;
                }}
            }}
            function startHealStrokeAtHit(hit) {{
                if (!hit.uv || !window.ensureHealCanvas()) return;
                const cw = window.healCanvas.width;
                const ch = window.healCanvas.height;
                const tx = Math.round(hit.uv.x * cw);
                const ty = Math.round((1.0 - hit.uv.y) * ch);
                healStrokeOrigin = {{ x: tx, y: ty, point3D: hit.point.clone() }};
                lastDabPoint3D = hit.point.clone();
                lastDabTime = Date.now();
                apply3DHealAtHit(hit, true);
            }}
            function applyBlurAtPixel(px, py, r, strengthVal, hardnessVal) {{
                const canvas = window.healCanvas;
                const ctx = window.healCtx;
                if (!canvas || !ctx) return;
                const cw = canvas.width;
                const ch = canvas.height;
                const x0 = Math.max(0, px - r);
                const y0 = Math.max(0, py - r);
                const x1 = Math.min(cw, px + r + 1);
                const y1 = Math.min(ch, py + r + 1);
                const w = x1 - x0;
                const h = y1 - y0;
                if (w <= 2 || h <= 2) return;
                const origData = ctx.getImageData(x0, y0, w, h);
                const src = origData.data;
                const tmp = new Uint8ClampedArray(src.length);
                const out = new Uint8ClampedArray(src.length);
                const blurRadius = Math.max(2, Math.min(16, Math.round(r * 0.22)));
                for (let y = 0; y < h; y++) {{
                    for (let x = 0; x < w; x++) {{
                        let rSum = 0, gSum = 0, bSum = 0, count = 0;
                        const kMin = Math.max(0, x - blurRadius);
                        const kMax = Math.min(w - 1, x + blurRadius);
                        for (let k = kMin; k <= kMax; k++) {{
                            const sIdx = (y * w + k) * 4;
                            rSum += src[sIdx];
                            gSum += src[sIdx + 1];
                            bSum += src[sIdx + 2];
                            count++;
                        }}
                        const tIdx = (y * w + x) * 4;
                        tmp[tIdx]     = rSum / count;
                        tmp[tIdx + 1] = gSum / count;
                        tmp[tIdx + 2] = bSum / count;
                        tmp[tIdx + 3] = src[tIdx + 3];
                    }}
                }}
                for (let x = 0; x < w; x++) {{
                    for (let y = 0; y < h; y++) {{
                        let rSum = 0, gSum = 0, bSum = 0, count = 0;
                        const kMin = Math.max(0, y - blurRadius);
                        const kMax = Math.min(h - 1, y + blurRadius);
                        for (let k = kMin; k <= kMax; k++) {{
                            const sIdx = (k * w + x) * 4;
                            rSum += tmp[sIdx];
                            gSum += tmp[sIdx + 1];
                            bSum += tmp[sIdx + 2];
                            count++;
                        }}
                        const tIdx = (y * w + x) * 4;
                        out[tIdx]     = rSum / count;
                        out[tIdx + 1] = gSum / count;
                        out[tIdx + 2] = bSum / count;
                        out[tIdx + 3] = tmp[tIdx + 3];
                    }}
                }}
                const str = strengthVal / 100.0;
                const rSq = r * r;
                for (let iy = 0; iy < h; iy++) {{
                    const curY = y0 + iy;
                    const dy = curY - py;
                    const dySq = dy * dy;
                    for (let ix = 0; ix < w; ix++) {{
                        const curX = x0 + ix;
                        const dx = curX - px;
                        const distSq = dx * dx + dySq;
                        if (distSq <= rSq) {{
                            const dist = Math.sqrt(distSq);
                            const t = 1.0 - (dist / r);
                            const weight = (3 * t * t - 2 * t * t * t) * str;
                            const idx = (iy * w + ix) * 4;
                            src[idx]     = Math.round(src[idx]     * (1.0 - weight) + out[idx]     * weight);
                            src[idx + 1] = Math.round(src[idx + 1] * (1.0 - weight) + out[idx + 1] * weight);
                            src[idx + 2] = Math.round(src[idx + 2] * (1.0 - weight) + out[idx + 2] * weight);
                        }}
                    }}
                }}
                ctx.putImageData(origData, x0, y0);
                window.textureModified = true;
            }}
            function applyMeshWeldAtPoint(hitPoint, radiusMm, strengthVal) {{
                const tm = getTargetMesh();
                if (!tm || !tm.geometry) return;
                const pos = tm.geometry.attributes.position;
                if (!pos || pos.count === 0) return;
                const localHit = tm.worldToLocal(hitPoint.clone());
                const r = radiusMm || 18.0;
                const rSq = r * r;
                const str = (strengthVal / 100.0) * 0.35;
                let sumX = 0, sumY = 0, sumZ = 0, count = 0;
                const nearIndices = [];
                for (let i = 0; i < pos.count; i++) {{
                    const vx = pos.getX(i);
                    const vy = pos.getY(i);
                    const vz = pos.getZ(i);
                    const dx = vx - localHit.x;
                    const dy = vy - localHit.y;
                    const dz = vz - localHit.z;
                    const dSq = dx * dx + dy * dy + dz * dz;
                    if (dSq <= rSq) {{
                        nearIndices.push({{ idx: i, dist: Math.sqrt(dSq) }});
                        sumX += vx; sumY += vy; sumZ += vz;
                        count++;
                    }}
                }}
                if (count > 1) {{
                    const avgX = sumX / count;
                    const avgY = sumY / count;
                    const avgZ = sumZ / count;
                    for (let item of nearIndices) {{
                        const i = item.idx;
                        const t = 1.0 - (item.dist / r);
                        const w = t * t * str;
                        const curX = pos.getX(i);
                        const curY = pos.getY(i);
                        const curZ = pos.getZ(i);
                        pos.setXYZ(
                            i,
                            curX + (avgX - curX) * w,
                            curY + (avgY - curY) * w,
                            curZ + (avgZ - curZ) * w
                        );
                    }}
                    pos.needsUpdate = true;
                    tm.geometry.computeVertexNormals();
                    if (tm.geometry.attributes.normal) tm.geometry.attributes.normal.needsUpdate = true;
                    if (window.raycastCollisionMesh && window.raycastCollisionMesh.geometry && window.raycastCollisionMesh.geometry !== tm.geometry) {{
                        const proxyPos = window.raycastCollisionMesh.geometry.attributes.position;
                        if (proxyPos && proxyPos.count > 0) {{
                            for (let pi = 0; pi < proxyPos.count; pi++) {{
                                const px = proxyPos.getX(pi), py = proxyPos.getY(pi), pz = proxyPos.getZ(pi);
                                const pdx = px - localHit.x, pdy = py - localHit.y, pdz = pz - localHit.z;
                                const pdSq = pdx * pdx + pdy * pdy + pdz * pdz;
                                if (pdSq <= rSq) {{
                                    const pDist = Math.sqrt(pdSq);
                                    const pw = (1.0 - pDist / r) * (1.0 - pDist / r) * str;
                                    proxyPos.setXYZ(pi, px + (avgX - px) * pw, py + (avgY - py) * pw, pz + (avgZ - pz) * pw);
                                }}
                            }}
                            proxyPos.needsUpdate = true;
                            window.raycastCollisionMesh.geometry.computeVertexNormals();
                        }}
                    }}
                    window.meshGeometryModified = true;
                    if (tm.userData) tm.userData.isCropped = true;
                }}
            }}
            window.downloadHealedTexture = function() {{
                if (!window.healCanvas) {{
                    alert("Chưa có texture để tải.");
                    return;
                }}
                const link = document.createElement('a');
                link.download = "face_texture_photoshop_healed.png";
                link.href = window.healCanvas.toDataURL('image/png');
                link.click();
            }};
            window.downloadHealedOBJ = function() {{
                if (window.downloadCurrentCroppedOBJ) {{
                    window.downloadCurrentCroppedOBJ();
                }}
            }};

            // --- FLOATING TOAST NOTIFICATION FOR HEALING STUDIO ---
            function showHealToast(msg) {{
                let toast = document.getElementById('heal-toast-notify');
                if (!toast) {{
                    toast = document.createElement('div');
                    toast.id = 'heal-toast-notify';
                    toast.style.position = 'fixed';
                    toast.style.bottom = '28px';
                    toast.style.left = '50%';
                    toast.style.transform = 'translateX(-50%)';
                    toast.style.background = 'rgba(15, 23, 42, 0.95)';
                    toast.style.color = '#e2e8f0';
                    toast.style.border = '1px solid #8b5cf6';
                    toast.style.boxShadow = '0 8px 24px rgba(0,0,0,0.6)';
                    toast.style.padding = '10px 18px';
                    toast.style.borderRadius = '10px';
                    toast.style.fontSize = '12px';
                    toast.style.fontWeight = '600';
                    toast.style.zIndex = '99999';
                    toast.style.display = 'flex';
                    toast.style.alignItems = 'center';
                    toast.style.gap = '8px';
                    toast.style.transition = 'opacity 0.3s ease';
                    document.body.appendChild(toast);
                }}
                toast.innerHTML = msg;
                toast.style.opacity = '1';
                toast.style.pointerEvents = 'none';
                clearTimeout(toast._timeout);
                toast._timeout = setTimeout(() => {{
                    toast.style.opacity = '0';
                }}, 3200);
            }}

            // --- 3D DENSE MESH REFINE STUDIO CONTROLS ---
            let refinePanelVisible = false;
            let currentRefineLevel = 1;
            let refineWireframeActive = false;
            let refineClayActive = false;

            // Adaptive Smooth Normal Computation across shared/coincident vertices
            window.computeSmoothVertexNormals = function(geometry) {{
                if (!geometry || !geometry.attributes.position) return;
                if (geometry.index !== null) {{
                    geometry.computeVertexNormals();
                    return;
                }}
                const pos = geometry.attributes.position;
                const posCount = pos.count;
                const normals = new Float32Array(posCount * 3);
                
                // Spatial precision for vertex hash map (adaptive based on bounding box)
                let minX = Infinity, minY = Infinity, minZ = Infinity;
                let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
                for (let i = 0; i < posCount; i++) {{
                    const x = pos.getX(i), y = pos.getY(i), z = pos.getZ(i);
                    if (x < minX) minX = x; if (x > maxX) maxX = x;
                    if (y < minY) minY = y; if (y > maxY) maxY = y;
                    if (z < minZ) minZ = z; if (z > maxZ) maxZ = z;
                }}
                const span = Math.max(maxX - minX, maxY - minY, maxZ - minZ) || 1.0;
                const prec = span > 10 ? 3 : 5;
                const posMap = new Map();
                
                for (let i = 0; i < posCount; i += 3) {{
                    const ax = pos.getX(i), ay = pos.getY(i), az = pos.getZ(i);
                    const bx = pos.getX(i+1), by = pos.getY(i+1), bz = pos.getZ(i+1);
                    const cx = pos.getX(i+2), cy = pos.getY(i+2), cz = pos.getZ(i+2);
                    
                    const abx = bx - ax, aby = by - ay, abz = bz - az;
                    const acx = cx - ax, acy = cy - ay, acz = cz - az;
                    
                    // Area-weighted normal
                    const nx = aby * acz - abz * acy;
                    const ny = abz * acx - abx * acz;
                    const nz = abx * acy - aby * acx;
                    
                    for (let k = 0; k < 3; k++) {{
                        const vi = i + k;
                        const key = pos.getX(vi).toFixed(prec) + '_' + pos.getY(vi).toFixed(prec) + '_' + pos.getZ(vi).toFixed(prec);
                        let arr = posMap.get(key);
                        if (!arr) {{
                            arr = [];
                            posMap.set(key, arr);
                        }}
                        arr.push(vi, nx, ny, nz);
                    }}
                }}
                
                posMap.forEach((arr) => {{
                    let sumX = 0, sumY = 0, sumZ = 0;
                    for (let j = 0; j < arr.length; j += 4) {{
                        sumX += arr[j + 1];
                        sumY += arr[j + 2];
                        sumZ += arr[j + 3];
                    }}
                    const len = Math.hypot(sumX, sumY, sumZ) || 1.0;
                    const avgX = sumX / len, avgY = sumY / len, avgZ = sumZ / len;
                    for (let j = 0; j < arr.length; j += 4) {{
                        const idx = arr[j] * 3;
                        normals[idx] = avgX;
                        normals[idx + 1] = avgY;
                        normals[idx + 2] = avgZ;
                    }}
                }});
                
                geometry.setAttribute('normal', new THREE.BufferAttribute(normals, 3));
                if (geometry.attributes.normal) geometry.attributes.normal.needsUpdate = true;
            }};

            window.updateRefineStats = function() {{
                const tm = getTargetMesh();
                const countElem = document.getElementById('refine-poly-count');
                const stateElem = document.getElementById('refine-poly-state');
                if (!tm || !tm.geometry || !tm.geometry.attributes.position) {{
                    if (countElem) countElem.innerText = "--";
                    if (stateElem) stateElem.innerText = "Chưa có lưới";
                    return;
                }}
                const pos = tm.geometry.attributes.position;
                const tris = Math.floor(pos.count / 3);
                const verts = pos.count;
                if (countElem) {{
                    countElem.innerText = tris.toLocaleString() + " (" + verts.toLocaleString() + " đỉnh)";
                }}
                if (stateElem) {{
                    if (window.preRefineGeometry && tm.geometry !== window.preRefineGeometry) {{
                        stateElem.innerHTML = '<span style="color:#38bdf8;">✨ Đã làm mịn (' + (currentRefineLevel === 2 ? '16x' : '4x') + ')</span>';
                    }} else {{
                        stateElem.innerHTML = '<span style="color:#a7f3d0;">Lưới gốc (Original)</span>';
                    }}
                }}
            }};

            window.updateRefineCurvatureDisplay = function(val) {{
                const disp = document.getElementById('refine-curvature-val');
                if (disp) disp.innerText = val + "%";
            }};

            window.toggleRefineWireframe = function() {{
                const tm = getTargetMesh();
                if (!tm || !tm.material) return;
                refineWireframeActive = !refineWireframeActive;
                tm.material.wireframe = refineWireframeActive;
                tm.material.needsUpdate = true;
                const btn = document.getElementById('btn-refine-wireframe');
                if (btn) {{
                    if (refineWireframeActive) btn.classList.add('active');
                    else btn.classList.remove('active');
                }}
                if (typeof renderer !== 'undefined' && renderer && typeof scene !== 'undefined' && scene && typeof camera !== 'undefined' && camera) {{
                    renderer.render(scene, camera);
                }}
            }};

            window.toggleRefineClay = function() {{
                const tm = getTargetMesh();
                if (!tm || !tm.material) return;
                refineClayActive = !refineClayActive;
                if (refineClayActive) {{
                    if (tm.material.map && !tm.material.userData.originalMap) {{
                        tm.material.userData.originalMap = tm.material.map;
                    }}
                    tm.material.map = null;
                    tm.material.color.setHex(0xd0d5dd);
                    if (tm.material.shininess !== undefined) tm.material.shininess = 35;
                    if (tm.material.specular) tm.material.specular.setHex(0x444444);
                    tm.material.roughness = 0.45;
                    tm.material.metalness = 0.05;
                    tm.material.vertexColors = false;
                }} else {{
                    tm.material.map = tm.material.userData.originalMap || window.loadedFaceTexture || null;
                    tm.material.color.setHex(0xffffff);
                    if (tm.material.shininess !== undefined) tm.material.shininess = 0;
                    if (tm.material.specular) tm.material.specular.setHex(0x000000);
                    tm.material.roughness = 0.8;
                    tm.material.metalness = 0.0;
                }}
                tm.material.needsUpdate = true;
                const btn = document.getElementById('btn-refine-clay');
                if (btn) {{
                    if (refineClayActive) btn.classList.add('active');
                    else btn.classList.remove('active');
                }}
                if (typeof renderer !== 'undefined' && renderer && typeof scene !== 'undefined' && scene && typeof camera !== 'undefined' && camera) {{
                    renderer.render(scene, camera);
                }}
            }};

            window.toggleRefinePanel = function() {{
                const p = document.getElementById('refine-panel');
                if (!p) return;
                refinePanelVisible = !refinePanelVisible;
                p.style.display = refinePanelVisible ? 'flex' : 'none';
                const btn = document.getElementById('t-refine');
                if (btn) {{
                    if (refinePanelVisible) btn.classList.add('active');
                    else btn.classList.remove('active');
                }}
                if (refinePanelVisible && window.updateRefineStats) {{
                    window.updateRefineStats();
                }}
            }};

            
            // --- SMART EDGE-CORING HD TEXTURE CLARITY & DE-SPECKLE (TIENG VIET) ---
            window.updateRefineSharpnessDisplay = function(val) {{
                document.querySelectorAll('.disp-refine-sharpness-sync').forEach(d => {{ d.innerText = val + '%'; }});
                const d1 = document.getElementById('disp-refine-sharpness');
                if (d1) d1.innerText = val + '%';
                document.querySelectorAll('.refine-sharpness-slider-sync').forEach(s => {{ if (s.value !== val) s.value = val; }});
                const s1 = document.getElementById('refine-sharpness-val');
                if (s1 && s1.value !== val) s1.value = val;
            }};

            window.toggleRefineAutoSharpen = function() {{
                const chk = document.getElementById('refine-auto-sharpen') || document.querySelector('.refine-auto-sharpen-sync');
                const checked = chk ? chk.checked : true;
                document.querySelectorAll('.refine-auto-sharpen-sync').forEach(c => {{ c.checked = checked; }});
                const sRow = document.getElementById('refine-sharpness-val');
                if (sRow) sRow.disabled = !checked;
                document.querySelectorAll('.refine-sharpness-slider-sync').forEach(s => {{ s.disabled = !checked; }});
            }};

            window.updateTextureMapThreeJS = function() {{
                const canvas = window.healCanvas;
                if (!canvas) return;
                let maxAniso = 16;
                try {{
                    if (typeof renderer !== 'undefined' && renderer && renderer.capabilities) {{
                        maxAniso = renderer.capabilities.getMaxAnisotropy() || 16;
                    }}
                }} catch(eAniso) {{}}

                const activeTex = window.loadedFaceTexture || loadedFaceTexture;
                if (activeTex) {{
                    try {{ activeTex.anisotropy = maxAniso; }} catch(e) {{}}
                    activeTex.minFilter = THREE.LinearMipmapLinearFilter;
                    activeTex.magFilter = THREE.LinearFilter;
                    activeTex.generateMipmaps = true;
                    activeTex.needsUpdate = true;
                }}

                const tm = getTargetMesh();
                if (tm && tm.material) {{
                    if (activeTex) tm.material.map = activeTex;
                    if (tm.material.map) {{
                        try {{ tm.material.map.anisotropy = maxAniso; }} catch(e) {{}}
                        tm.material.map.minFilter = THREE.LinearMipmapLinearFilter;
                        tm.material.map.magFilter = THREE.LinearFilter;
                        tm.material.map.generateMipmaps = true;
                        tm.material.map.needsUpdate = true;
                    }}
                    tm.material.needsUpdate = true;
                }}

                window.textureModified = true;
                if (typeof renderer !== 'undefined' && renderer && typeof scene !== 'undefined' && scene && typeof camera !== 'undefined' && camera) {{
                    renderer.render(scene, camera);
                }}
            }};

            window.applyTextureClarityAndSharpness = function(strengthFactor = 0.45, mode = 'clarity') {{
                if (typeof window.ensureHealCanvas === 'function') {{
                    window.ensureHealCanvas();
                }}
                if (!window.healCanvas || !window.healCtx) return false;

                const canvas = window.healCanvas;
                const ctx = window.healCtx;
                const w = canvas.width;
                const h = canvas.height;

                // Lưu bản sao nguyên bản không bị can thiệp
                if (!window.pristineSkinTextureCanvas) {{
                    window.pristineSkinTextureCanvas = document.createElement('canvas');
                    window.pristineSkinTextureCanvas.width = w;
                    window.pristineSkinTextureCanvas.height = h;
                    window.pristineSkinTextureCanvas.getContext('2d', {{ willReadFrequently: true }}).drawImage(canvas, 0, 0);
                }}

                // Nếu là khôi phục hoặc độ nét <= 0.01: khôi phục nguyên bản trực tiếp
                if (mode === 'revert' || strengthFactor <= 0.01) {{
                    ctx.clearRect(0, 0, w, h);
                    ctx.drawImage(window.pristineSkinTextureCanvas, 0, 0);
                    window.updateTextureMapThreeJS();
                    return true;
                }}

                // LUÔN đọc từ bản gốc ban đầu để không bao giờ bị cộng dồn hạt rỗ
                const pCtx = window.pristineSkinTextureCanvas.getContext('2d', {{ willReadFrequently: true }});
                const srcImgData = pCtx.getImageData(0, 0, w, h);
                const src = srcImgData.data;

                const dstImgData = ctx.createImageData(w, h);
                const dst = dstImgData.data;

                // Bộ lọc làm mờ tách lớp 5x5 (bán kính = 2) trích xuất viền tương phản trung tần
                const r = 2;
                const winSize = 2 * r + 1; // 5
                const invWin = 1.0 / winSize;

                const totalPixels = w * h;
                const tmpR = new Float32Array(totalPixels);
                const tmpG = new Float32Array(totalPixels);
                const tmpB = new Float32Array(totalPixels);

                // Lần 1: Quét ngang
                for (let y = 0; y < h; y++) {{
                    const rowStart = y * w;
                    let sumR = 0, sumG = 0, sumB = 0;
                    for (let i = -r; i <= r; i++) {{
                        const clampedX = Math.max(0, Math.min(w - 1, i));
                        const idx = (rowStart + clampedX) << 2;
                        sumR += src[idx];
                        sumG += src[idx + 1];
                        sumB += src[idx + 2];
                    }}
                    for (let x = 0; x < w; x++) {{
                        const pIdx = rowStart + x;
                        tmpR[pIdx] = sumR * invWin;
                        tmpG[pIdx] = sumG * invWin;
                        tmpB[pIdx] = sumB * invWin;

                        const leftX = Math.max(0, x - r);
                        const rightX = Math.min(w - 1, x + r + 1);
                        const lIdx = (rowStart + leftX) << 2;
                        const rIdx = (rowStart + rightX) << 2;
                        sumR += src[rIdx] - src[lIdx];
                        sumG += src[rIdx + 1] - src[lIdx + 1];
                        sumB += src[rIdx + 2] - src[lIdx + 2];
                    }}
                }}

                // Lần 2: Quét dọc + Thuật toán Lọc Viền Thông Minh (Edge Coring)
                // Ngưỡng coring = 5.5 đơn vị sắc độ.
                // Các biến thiên <= 5.5 là nhiễu hạt cảm biến -> Giữ nguyên da mượt mà, KHÔNG khuếch đại!
                // Các biến thiên > 5.5 là đường viền giải phẫu thật (mắt, môi, cánh mũi, khe hở) -> Làm nét sắc sảo!
                const coringThreshold = 5.5;
                const boost = Math.min(1.0, Math.max(0.05, strengthFactor * 0.75));
                const isDenoise = (mode === 'smooth' || mode === 'denoise');

                for (let x = 0; x < w; x++) {{
                    let sumR = 0, sumG = 0, sumB = 0;
                    for (let i = -r; i <= r; i++) {{
                        const clampedY = Math.max(0, Math.min(h - 1, i));
                        const pIdx = clampedY * w + x;
                        sumR += tmpR[pIdx];
                        sumG += tmpG[pIdx];
                        sumB += tmpB[pIdx];
                    }}
                    for (let y = 0; y < h; y++) {{
                        const blurR = sumR * invWin;
                        const blurG = sumG * invWin;
                        const blurB = sumB * invWin;

                        const pixIdx = (y * w + x) << 2;
                        const sR = src[pixIdx];
                        const sG = src[pixIdx + 1];
                        const sB = src[pixIdx + 2];

                        const diffR = sR - blurR;
                        const diffG = sG - blurG;
                        const diffB = sB - blurB;

                        const lumDiff = 0.299 * diffR + 0.587 * diffG + 0.114 * diffB;
                        const absLum = Math.abs(lumDiff);

                        if (isDenoise) {{
                            // Khử sạch chấm hạt rỗ và làm mịn mượt da phẳng
                            if (absLum <= coringThreshold * 1.8) {{
                                const blend = 0.60 * (1.0 - absLum / (coringThreshold * 1.8));
                                dst[pixIdx]     = Math.round(sR - diffR * blend);
                                dst[pixIdx + 1] = Math.round(sG - diffG * blend);
                                dst[pixIdx + 2] = Math.round(sB - diffB * blend);
                            }} else {{
                                dst[pixIdx]     = sR;
                                dst[pixIdx + 1] = sG;
                                dst[pixIdx + 2] = sB;
                            }}
                        }} else {{
                            // Tăng nét viền thật, giữ da phẳng mịn màng
                            if (absLum > coringThreshold) {{
                                const edgeMag = absLum - coringThreshold;
                                const edgeScale = (edgeMag / absLum) * boost;
                                const dR = Math.max(-24, Math.min(24, diffR * edgeScale));
                                const dG = Math.max(-24, Math.min(24, diffG * edgeScale));
                                const dB = Math.max(-24, Math.min(24, diffB * edgeScale));

                                const vR = sR + dR;
                                const vG = sG + dG;
                                const vB = sB + dB;
                                dst[pixIdx]     = vR < 0 ? 0 : (vR > 255 ? 255 : (vR | 0));
                                dst[pixIdx + 1] = vG < 0 ? 0 : (vG > 255 ? 255 : (vG | 0));
                                dst[pixIdx + 2] = vB < 0 ? 0 : (vB > 255 ? 255 : (vB | 0));
                            }} else {{
                                // Vùng da phẳng giữ nguyên 100% mượt mà - KHÔNG BỊ RỖ CHẤM HẠT!
                                dst[pixIdx]     = sR;
                                dst[pixIdx + 1] = sG;
                                dst[pixIdx + 2] = sB;
                            }}
                        }}
                        dst[pixIdx + 3] = src[pixIdx + 3];

                        const topY = Math.max(0, y - r);
                        const botY = Math.min(h - 1, y + r + 1);
                        sumR += tmpR[botY * w + x] - tmpR[topY * w + x];
                        sumG += tmpG[botY * w + x] - tmpG[topY * w + x];
                        sumB += tmpB[botY * w + x] - tmpB[topY * w + x];
                    }}
                }}

                ctx.putImageData(dstImgData, 0, 0);
                window.updateTextureMapThreeJS();
                return true;
            }};

            window.executeInstantTextureSharpen = function() {{
                const sInput = document.getElementById('refine-sharpness-val') || document.querySelector('.refine-sharpness-slider-sync');
                const factor = sInput ? (parseFloat(sInput.value) / 100.0) : 0.45;
                const ok = window.applyTextureClarityAndSharpness(factor, 'clarity');

                document.querySelectorAll('.btn-instant-sharpen-trigger, button[onclick*="executeInstantTextureSharpen"]').forEach(b => {{
                    const origHtml = b.innerHTML;
                    b.innerHTML = '<i class="material-icons" style="font-size:15px; color:#a7f3d0;">check_circle</i> ✨ Đã Làm Nét!';
                    setTimeout(() => {{ b.innerHTML = origHtml; }}, 2000);
                }});

                const msgRefine = document.getElementById('refine-status-msg');
                if (msgRefine) {{
                    msgRefine.style.display = 'block';
                    if (ok) {{
                        msgRefine.innerHTML = "🔍 <b>Đã tăng nét viền giải phẫu!</b> (+" + Math.round(factor * 100) + "% Viền Tương Phản, Da Mịn 100%).";
                        setTimeout(() => {{ msgRefine.style.display = 'none'; }}, 4000);
                    }}
                }}
                return ok;
            }};

            window.executeSmoothSkinDenoise = function() {{
                const ok = window.applyTextureClarityAndSharpness(0, 'smooth');
                document.querySelectorAll('.btn-smooth-denoise-trigger').forEach(b => {{
                    const origHtml = b.innerHTML;
                    b.innerHTML = '<i class="material-icons" style="font-size:15px; color:#a7f3d0;">check_circle</i> 🧴 Đã Khử Rỗ!';
                    setTimeout(() => {{ b.innerHTML = origHtml; }}, 2000);
                }});
                const msgRefine = document.getElementById('refine-status-msg');
                if (msgRefine) {{
                    msgRefine.style.display = 'block';
                    msgRefine.innerHTML = "🧴 <b>Đã khử sạch chấm hạt rỗ và làm mịn mượt da!</b>";
                    setTimeout(() => {{ msgRefine.style.display = 'none'; }}, 4000);
                }}
                return ok;
            }};

            window.executeRevertTexture = function() {{
                const ok = window.applyTextureClarityAndSharpness(0, 'revert');
                const msgRefine = document.getElementById('refine-status-msg');
                if (msgRefine) {{
                    msgRefine.style.display = 'block';
                    msgRefine.innerHTML = "🔄 <b>Đã khôi phục vân da nguyên bản ban đầu!</b>";
                    setTimeout(() => {{ msgRefine.style.display = 'none'; }}, 4000);
                }}
                return ok;
            }};

            window.setRefineLevel = function(lvl) {{
                currentRefineLevel = lvl;
                document.querySelectorAll('.refine-level-btn').forEach(b => {{
                    if (b.id === 'btn-refine-4x' || b.id === 'btn-refine-16x') b.classList.remove('active');
                }});
                const btn = document.getElementById(lvl === 2 ? 'btn-refine-16x' : 'btn-refine-4x');
                if (btn) btn.classList.add('active');
            }};

            window.restorePreRefineMesh = function() {{
                const tm = getTargetMesh();
                if (!tm || !window.preRefineGeometry) return;
                tm.geometry.dispose();
                tm.geometry = window.preRefineGeometry.clone();
                window.computeSmoothVertexNormals(tm.geometry);
                tm.geometry.computeBoundingBox();
                tm.material.needsUpdate = true;
                if (window.raycastCollisionMesh) {{
                    window.raycastCollisionMesh.geometry = tm.geometry;
                }}
                window.updateRefineStats();
                const msg = document.getElementById('refine-status-msg');
                if (msg) {{
                    msg.style.display = 'block';
                    msg.innerText = "🔄 Đã hoàn tác trở về lưới trước khi Refine.";
                    setTimeout(() => {{ msg.style.display = 'none'; }}, 4000);
                }}
                if (typeof renderer !== 'undefined' && renderer && typeof scene !== 'undefined' && scene && typeof camera !== 'undefined' && camera) {{
                    renderer.render(scene, camera);
                }}
            }};

            window.executeMeshRefine = function() {{
                const tm = getTargetMesh();
                if (!tm || !tm.geometry) return;
                
                const applyBtn = document.getElementById('btn-refine-apply');
                if (applyBtn) {{
                    applyBtn.disabled = true;
                    applyBtn.innerHTML = '<i class="material-icons" style="font-size:16px;">hourglass_empty</i> ⏳ Đang uốn mịn đa giác...';
                }}
                
                setTimeout(() => {{
                    try {{
                        if (!window.preRefineGeometry) {{
                            window.preRefineGeometry = tm.geometry.clone();
                        }}
                        
                        let sourceGeom = window.preRefineGeometry ? window.preRefineGeometry.clone() : tm.geometry;
                        if (sourceGeom.index) {{
                            sourceGeom = sourceGeom.toNonIndexed();
                        }}
                        
                        const curvInput = document.getElementById('refine-curvature');
                        const curvAlpha = curvInput ? (parseFloat(curvInput.value) / 100.0) : 0.65;
                        
                        window.computeSmoothVertexNormals(sourceGeom);
                        
                        let posAttr = sourceGeom.attributes.position;
                        let normAttr = sourceGeom.attributes.normal;
                        let uvAttr = sourceGeom.attributes.uv;
                        let colAttr = sourceGeom.attributes.color;
                        
                        let currentPositions = posAttr.array;
                        let currentNormals = normAttr ? normAttr.array : null;
                        let currentUVs = uvAttr ? uvAttr.array : null;
                        let currentColors = colAttr ? colAttr.array : null;
                        
                        for (let lvl = 0; lvl < currentRefineLevel; lvl++) {{
                            const triCount = Math.floor(currentPositions.length / 9);
                            const newPos = [];
                            const newNorm = currentNormals ? [] : null;
                            const newUV = currentUVs ? [] : null;
                            const newCol = currentColors ? [] : null;
                            
                            const edgeMap = new Map();
                            const prec = 4;
                            function vKey(x, y, z) {{
                                return x.toFixed(prec) + '_' + y.toFixed(prec) + '_' + z.toFixed(prec);
                            }}
                            function eKey(k1, k2) {{
                                return k1 < k2 ? (k1 + '|' + k2) : (k2 + '|' + k1);
                            }}
                            
                            function getOrCreateMidpoint(p1, n1, u1, c1, p2, n2, u2, c2) {{
                                const k1 = vKey(p1[0], p1[1], p1[2]);
                                const k2 = vKey(p2[0], p2[1], p2[2]);
                                const edgeId = eKey(k1, k2);
                                
                                const cached = edgeMap.get(edgeId);
                                if (cached) return cached;
                                
                                const mx = (p1[0] + p2[0]) * 0.5;
                                const my = (p1[1] + p2[1]) * 0.5;
                                const mz = (p1[2] + p2[2]) * 0.5;
                                
                                let dx = 0, dy = 0, dz = 0;
                                if (n1 && n2 && curvAlpha > 0.001) {{
                                    const v12x = p2[0] - p1[0], v12y = p2[1] - p1[1], v12z = p2[2] - p1[2];
                                    const dot1 = v12x * n1[0] + v12y * n1[1] + v12z * n1[2];
                                    const dot2 = (-v12x) * n2[0] + (-v12y) * n2[1] + (-v12z) * n2[2];
                                    
                                    dx = -0.25 * (dot1 * n1[0] + dot2 * n2[0]);
                                    dy = -0.25 * (dot1 * n1[1] + dot2 * n2[1]);
                                    dz = -0.25 * (dot1 * n1[2] + dot2 * n2[2]);
                                    
                                    const edgeLen = Math.hypot(v12x, v12y, v12z);
                                    const dispLen = Math.hypot(dx, dy, dz);
                                    const maxDisp = edgeLen * 0.25;
                                    if (dispLen > maxDisp && dispLen > 1e-6) {{
                                        const scale = maxDisp / dispLen;
                                        dx *= scale; dy *= scale; dz *= scale;
                                    }}
                                }}
                                
                                const finalMx = mx + curvAlpha * dx;
                                const finalMy = my + curvAlpha * dy;
                                const finalMz = mz + curvAlpha * dz;
                                
                                let fnx = 0, fny = 0, fnz = 1;
                                if (n1 && n2) {{
                                    let nx = n1[0] + n2[0], ny = n1[1] + n2[1], nz = n1[2] + n2[2];
                                    const nLen = Math.hypot(nx, ny, nz) || 1.0;
                                    fnx = nx / nLen; fny = ny / nLen; fnz = nz / nLen;
                                }}
                                
                                const fU = (u1 && u2) ? ((u1[0] + u2[0]) * 0.5) : 0;
                                const fV = (u1 && u2) ? ((u1[1] + u2[1]) * 0.5) : 0;
                                
                                const fCr = (c1 && c2) ? ((c1[0] + c2[0]) * 0.5) : 1;
                                const fCg = (c1 && c2) ? ((c1[1] + c2[1]) * 0.5) : 1;
                                const fCb = (c1 && c2) ? ((c1[2] + c2[2]) * 0.5) : 1;
                                
                                const midObj = {{
                                    pos: [finalMx, finalMy, finalMz],
                                    norm: [fnx, fny, fnz],
                                    uv: [fU, fV],
                                    col: [fCr, fCg, fCb]
                                }};
                                edgeMap.set(edgeId, midObj);
                                return midObj;
                            }}
                            
                            for (let t = 0; t < triCount; t++) {{
                                const bp = t * 9;
                                const pA = [currentPositions[bp], currentPositions[bp+1], currentPositions[bp+2]];
                                const pB = [currentPositions[bp+3], currentPositions[bp+4], currentPositions[bp+5]];
                                const pC = [currentPositions[bp+6], currentPositions[bp+7], currentPositions[bp+8]];
                                
                                let nA = null, nB = null, nC = null;
                                if (currentNormals) {{
                                    nA = [currentNormals[bp], currentNormals[bp+1], currentNormals[bp+2]];
                                    nB = [currentNormals[bp+3], currentNormals[bp+4], currentNormals[bp+5]];
                                    nC = [currentNormals[bp+6], currentNormals[bp+7], currentNormals[bp+8]];
                                }}
                                
                                let uA = null, uB = null, uC = null;
                                if (currentUVs) {{
                                    const bu = t * 6;
                                    uA = [currentUVs[bu], currentUVs[bu+1]];
                                    uB = [currentUVs[bu+2], currentUVs[bu+3]];
                                    uC = [currentUVs[bu+4], currentUVs[bu+5]];
                                }}
                                
                                let cA = null, cB = null, cC = null;
                                if (currentColors) {{
                                    cA = [currentColors[bp], currentColors[bp+1], currentColors[bp+2]];
                                    cB = [currentColors[bp+3], currentColors[bp+4], currentColors[bp+5]];
                                    cC = [currentColors[bp+6], currentColors[bp+7], currentColors[bp+8]];
                                }}
                                
                                const mAB = getOrCreateMidpoint(pA, nA, uA, cA, pB, nB, uB, cB);
                                const mBC = getOrCreateMidpoint(pB, nB, uB, cB, pC, nC, uC, cC);
                                const mCA = getOrCreateMidpoint(pC, nC, uC, cC, pA, nA, uA, cA);
                                
                                function pushTri(v1, v2, v3) {{
                                    newPos.push(v1.pos[0], v1.pos[1], v1.pos[2],  v2.pos[0], v2.pos[1], v2.pos[2],  v3.pos[0], v3.pos[1], v3.pos[2]);
                                    if (newNorm) newNorm.push(v1.norm[0], v1.norm[1], v1.norm[2],  v2.norm[0], v2.norm[1], v2.norm[2],  v3.norm[0], v3.norm[1], v3.norm[2]);
                                    if (newUV) newUV.push(v1.uv[0], v1.uv[1],  v2.uv[0], v2.uv[1],  v3.uv[0], v3.uv[1]);
                                    if (newCol) newCol.push(v1.col[0], v1.col[1], v1.col[2],  v2.col[0], v2.col[1], v2.col[2],  v3.col[0], v3.col[1], v3.col[2]);
                                }}
                                
                                const vertA = {{ pos: pA, norm: nA || [0,0,1], uv: uA || [0,0], col: cA || [1,1,1] }};
                                const vertB = {{ pos: pB, norm: nB || [0,0,1], uv: uB || [0,0], col: cB || [1,1,1] }};
                                const vertC = {{ pos: pC, norm: nC || [0,0,1], uv: uC || [0,0], col: cC || [1,1,1] }};
                                
                                pushTri(vertA, mAB, mCA);
                                pushTri(vertB, mBC, mAB);
                                pushTri(vertC, mCA, mBC);
                                pushTri(mAB, mBC, mCA);
                            }}
                            
                            currentPositions = new Float32Array(newPos);
                            if (newNorm) currentNormals = new Float32Array(newNorm);
                            if (newUV) currentUVs = new Float32Array(newUV);
                            if (newCol) currentColors = new Float32Array(newCol);
                        }}
                        
                        const refinedGeom = new THREE.BufferGeometry();
                        refinedGeom.setAttribute('position', new THREE.BufferAttribute(currentPositions, 3));
                        if (currentUVs) refinedGeom.setAttribute('uv', new THREE.BufferAttribute(currentUVs, 2));
                        if (currentColors) refinedGeom.setAttribute('color', new THREE.BufferAttribute(currentColors, 3));
                        
                        window.computeSmoothVertexNormals(refinedGeom);
                        refinedGeom.computeBoundingBox();
                        
                        tm.geometry.dispose();
                        tm.geometry = refinedGeom;
                        window.meshGeometryModified = true;
                        if (tm.userData) tm.userData.isCropped = true;
                        tm.material.needsUpdate = true;
                        
                        // Maintain high-speed collision proxy mesh for locked 60 FPS tool interaction
                        if (!window.raycastCollisionMesh) {{
                            window.raycastCollisionMesh = new THREE.Mesh(window.preRefineGeometry, new THREE.MeshBasicMaterial({{ visible: false }}));
                        }} else {{
                            window.raycastCollisionMesh.geometry = window.preRefineGeometry;
                        }}
                        window.raycastCollisionMesh.visible = false;
                        
                        // HD Texture Clarity and Sharpness Boost on Refine:
                        const autoSharpenChk = document.getElementById('refine-auto-sharpen');
                        const shouldSharpen = autoSharpenChk ? autoSharpenChk.checked : true;
                        let sharpenNote = "";
                        if (shouldSharpen) {{
                            const sInput = document.getElementById('refine-sharpness-val');
                            const factor = sInput ? (parseFloat(sInput.value) / 100.0) : 0.65;
                            if (factor > 0.05 && typeof window.applyTextureClarityAndSharpness === 'function') {{
                                window.applyTextureClarityAndSharpness(factor);
                                sharpenNote = " + 🔍 Vân da HD siêu nét (" + Math.round(factor * 100) + "% Clarity Boost)";
                            }}
                        }}
                        
                        window.updateRefineStats();
                        
                        const finalTris = currentPositions.length / 9;
                        const finalVerts = currentPositions.length / 3;
                        const msg = document.getElementById('refine-status-msg');
                        if (msg) {{
                            msg.style.display = 'block';
                            msg.innerHTML = "✨ <b>Đã siêu mịn thành công!</b> " + finalTris.toLocaleString() + " tam giác (" + finalVerts.toLocaleString() + " đỉnh). Khử sạch gờ phẳng răng cưa." + sharpenNote;
                        }}
                        if (typeof renderer !== 'undefined' && renderer && typeof scene !== 'undefined' && scene && typeof camera !== 'undefined' && camera) {{
                            renderer.render(scene, camera);
                        }}
                    }} catch(err) {{
                        console.error("Refine execution error:", err);
                        const msg = document.getElementById('refine-status-msg');
                        if (msg) {{
                            msg.style.display = 'block';
                            msg.innerText = "⚠️ Lỗi xử lý: " + err.message;
                        }}
                    }} finally {{
                        if (applyBtn) {{
                            applyBtn.disabled = false;
                            applyBtn.innerHTML = '<i class="material-icons" style="font-size:16px;">auto_awesome</i> ✨ Áp Dụng Siêu Mịn Lưới';
                        }}
                    }}
                }}, 25);
            }};
            // --- LIGHTING & DISPLAY STUDIO CONTROLS ---
            window.toggleLightingPanel = function() {{
                const lPanel = document.getElementById('lighting-panel');
                lightingPanelVisible = !lightingPanelVisible;
                lPanel.style.display = lightingPanelVisible ? 'flex' : 'none';
                const btn = document.getElementById('t-lighting');
                if (btn) {{
                    if (lightingPanelVisible) btn.classList.add('active');
                    else btn.classList.remove('active');
                }}
            }};
            window.updateLightingSettings = function() {{
                const b = parseFloat(document.getElementById('light-brightness').value) || 1.0;
                const c = parseFloat(document.getElementById('light-contrast').value) || 1.0;
                const s = parseFloat(document.getElementById('light-shininess').value) || 0.0;
                const valB = document.getElementById('val-brightness');
                const valC = document.getElementById('val-contrast');
                const valS = document.getElementById('val-shininess');
                if (valB) valB.innerText = b.toFixed(2);
                if (valC) valC.innerText = c.toFixed(2);
                if (valS) valS.innerText = s === 0 ? "0 (Lì/Matte)" : s.toFixed(0);
                if (typeof ambientLight !== 'undefined' && ambientLight) {{
                    ambientLight.intensity = 0.85 * b;
                }}
                if (typeof headLight !== 'undefined' && headLight) {{
                    headLight.intensity = 0.55 * b * c;
                }}
                if (typeof dirLight1 !== 'undefined' && dirLight1) {{
                    dirLight1.intensity = 0.15 * b * c;
                }}
                if (typeof dirLight2 !== 'undefined' && dirLight2) {{
                    dirLight2.intensity = 0.15 * b * c;
                }}
                if (typeof targetObject !== 'undefined' && targetObject) {{
                    targetObject.traverse((child) => {{
                        if (child.isMesh && child.material) {{
                            if (s === 0) {{
                                child.material.shininess = 0;
                                if (child.material.specular) child.material.specular.setHex(0x000000);
                            }} else {{
                                child.material.shininess = Math.max(1, s);
                                const specByte = Math.min(255, Math.round(s * 3.5));
                                if (child.material.specular) child.material.specular.setRGB(specByte/255, specByte/255, specByte/255);
                            }}
                            child.material.needsUpdate = true;
                        }}
                    }});
                }}
                if (typeof renderer !== 'undefined' && renderer && typeof scene !== 'undefined' && scene && typeof camera !== 'undefined' && camera) {{
                    renderer.render(scene, camera);
                }}
            }};
            window.setLightPreset = function(name) {{
                currentLightPreset = name;
                document.querySelectorAll('.light-preset-btn').forEach(btn => btn.classList.remove('active'));
                const activeBtn = document.getElementById('btn-light-' + name);
                if (activeBtn) activeBtn.classList.add('active');
                let colHex = 0xffffff;
                let ambHex = 0xffffff;
                if (name === 'warm') {{
                    colHex = 0xffedd5;
                    ambHex = 0xfff7ed;
                }} else if (name === 'cool') {{
                    colHex = 0xf0f9ff;
                    ambHex = 0xe0f2fe;
                }} else if (name === 'surgical') {{
                    colHex = 0xfef9c3;
                    ambHex = 0xfef08a;
                }}
                if (typeof ambientLight !== 'undefined' && ambientLight) ambientLight.color.setHex(ambHex);
                if (typeof headLight !== 'undefined' && headLight) headLight.color.setHex(colHex);
                if (typeof dirLight1 !== 'undefined' && dirLight1) dirLight1.color.setHex(colHex);
                window.updateLightingSettings();
                if (typeof window.resetColorSettings === 'function') window.resetColorSettings();
            }};
            window.setRenderMode = function(mode) {{
                currentRenderMode = mode;
                document.querySelectorAll('.mat-mode-btn').forEach(btn => btn.classList.remove('active'));
                const activeBtn = document.getElementById('btn-mode-' + (mode === 'wireframe' ? 'wire' : mode));
                if (activeBtn) activeBtn.classList.add('active');
                if (typeof targetObject !== 'undefined' && targetObject) {{
                    targetObject.traverse((child) => {{
                        if (child.isMesh && child.material) {{
                            if (mode === 'texture') {{
                                const activeTex = loadedFaceTexture || window.loadedFaceTexture || (child.material && child.material.userData && child.material.userData.originalMap) || null;
                                if (activeTex) {{
                                    child.material.map = activeTex;
                                    child.material.color.setHex(0xffffff);
                                    child.material.vertexColors = false;
                                }} else if (child.material && child.material.userData && child.material.userData.originalVertexColors) {{
                                    child.material.map = null;
                                    child.material.color.setHex(0xffffff);
                                    child.material.vertexColors = true;
                                }} else {{
                                    child.material.map = null;
                                    child.material.color.setHex(0xe8beac);
                                    child.material.vertexColors = false;
                                }}
                                child.material.wireframe = false;
                            }} else if (mode === 'vertexColor') {{
                                child.material.map = null;
                                child.material.wireframe = false;
                                child.material.color.setHex(0xffffff);
                                child.material.vertexColors = true;
                            }} else if (mode === 'skin') {{
                                child.material.map = null;
                                child.material.wireframe = false;
                                child.material.color.setHex(0xe8beac);
                                child.material.vertexColors = false;
                            }} else if (mode === 'clay') {{
                                child.material.map = null;
                                child.material.wireframe = false;
                                child.material.color.setHex(0xd4d4d8);
                                if (child.material.shininess !== undefined) child.material.shininess = 35;
                                if (child.material.specular) child.material.specular.setHex(0x444444);
                                child.material.vertexColors = false;
                            }} else if (mode === 'wireframe') {{
                                child.material.wireframe = true;
                            }}
                            child.material.needsUpdate = true;
                        }}
                    }});
                    if (renderer && scene && camera) renderer.render(scene, camera);
                }}
            }};
            window.toggleSurfaceSmoothing = function() {{
                const chk = document.getElementById('light-smooth');
                isSmoothShading = chk ? chk.checked : true;
                if (typeof targetObject !== 'undefined' && targetObject) {{
                    targetObject.traverse((child) => {{
                        if (child.isMesh && child.material) {{
                            child.material.flatShading = !isSmoothShading;
                            if (!isSmoothShading) {{
                                if (child.geometry) child.geometry.computeVertexNormals();
                            }} else {{
                                if (child.geometry && child.geometry.userData && child.geometry.userData.smoothNormals) {{
                                    child.geometry.setAttribute('normal', child.geometry.userData.smoothNormals.clone());
                                    child.geometry.attributes.normal.needsUpdate = true;
                                }} else if (child.geometry) {{
                                    computeSmoothNormals(child.geometry);
                                }}
                            }}
                            child.material.needsUpdate = true;
                        }}
                    }});
                    if (renderer && scene && camera) renderer.render(scene, camera);
                }}
            }};
            
            // --- PHOTOGRAPHIC SKIN TONE & COLOR TUNING ---
            window.applyTextureColorTuning = function() {{
                if (typeof window.ensureHealCanvas === 'function') {{
                    window.ensureHealCanvas();
                }}
                if (!window.healCanvas || !window.healCtx) return;

                if (!window.rawBaseTextureCanvas) {{
                    window.rawBaseTextureCanvas = document.createElement('canvas');
                    window.rawBaseTextureCanvas.width = window.healCanvas.width;
                    window.rawBaseTextureCanvas.height = window.healCanvas.height;
                    const rCtx = window.rawBaseTextureCanvas.getContext('2d');
                    rCtx.drawImage(window.healCanvas, 0, 0);
                }}

                const sEl = document.getElementById('color-saturation');
                const expEl = document.getElementById('color-exposure');
                const cEl = document.getElementById('color-contrast');
                const wEl = document.getElementById('color-warmth');
                const tEl = document.getElementById('color-tint');

                const sat = sEl ? parseFloat(sEl.value) : 1.0;
                const exp = expEl ? parseFloat(expEl.value) : 1.0;
                const con = cEl ? parseFloat(cEl.value) : 1.0;
                const warmth = wEl ? parseFloat(wEl.value) : 0.0;
                const tint = tEl ? parseFloat(tEl.value) : 0.0;

                const valS = document.getElementById('val-color-saturation');
                const valExp = document.getElementById('val-color-exposure');
                const valC = document.getElementById('val-color-contrast');
                const valW = document.getElementById('val-color-warmth');
                const valT = document.getElementById('val-color-tint');

                if (valS) valS.innerText = sat.toFixed(2) + 'x';
                if (valExp) valExp.innerText = exp.toFixed(2) + 'x';
                if (valC) valC.innerText = con.toFixed(2) + 'x';
                if (valW) valW.innerText = (warmth > 0 ? '+' : '') + warmth.toFixed(0);
                if (valT) valT.innerText = (tint > 0 ? '+' : '') + tint.toFixed(0);

                const ctx = window.healCtx;
                const cw = window.healCanvas.width;
                const ch = window.healCanvas.height;

                ctx.save();
                ctx.filter = 'brightness(' + exp + ') contrast(' + con + ') saturate(' + sat + ')';
                ctx.drawImage(window.rawBaseTextureCanvas, 0, 0);
                ctx.restore();

                // Warmth overlay: Peach/Amber for warm (+), Sky blue for cool (-)
                if (warmth !== 0) {{
                    ctx.save();
                    ctx.globalCompositeOperation = 'soft-light';
                    if (warmth > 0) {{
                        const alpha = Math.min(0.70, (warmth / 50.0) * 0.48);
                        ctx.fillStyle = 'rgba(255, 145, 65, ' + alpha + ')';
                    }} else {{
                        const alpha = Math.min(0.70, (Math.abs(warmth) / 50.0) * 0.48);
                        ctx.fillStyle = 'rgba(75, 155, 255, ' + alpha + ')';
                    }}
                    ctx.fillRect(0, 0, cw, ch);
                    ctx.restore();
                }}

                // Tint overlay: Magenta/Rose for healthy baby skin (+), Green for neutralizing flare (-)
                if (tint !== 0) {{
                    ctx.save();
                    ctx.globalCompositeOperation = 'soft-light';
                    if (tint > 0) {{
                        const alpha = Math.min(0.60, (tint / 50.0) * 0.38);
                        ctx.fillStyle = 'rgba(255, 65, 145, ' + alpha + ')';
                    }} else {{
                        const alpha = Math.min(0.60, (Math.abs(tint) / 50.0) * 0.38);
                        ctx.fillStyle = 'rgba(45, 205, 105, ' + alpha + ')';
                    }}
                    ctx.fillRect(0, 0, cw, ch);
                    ctx.restore();
                }}

                if (window.loadedFaceTexture) {{
                    window.loadedFaceTexture.needsUpdate = true;
                }}
                window.textureModified = true;

                if (typeof renderer !== 'undefined' && renderer && typeof scene !== 'undefined' && scene && typeof camera !== 'undefined' && camera) {{
                    renderer.render(scene, camera);
                }}
            }};

            window.setColorPreset = function(presetName) {{
                const sEl = document.getElementById('color-saturation');
                const expEl = document.getElementById('color-exposure');
                const cEl = document.getElementById('color-contrast');
                const wEl = document.getElementById('color-warmth');
                const tEl = document.getElementById('color-tint');
                if (!sEl || !expEl || !cEl || !wEl || !tEl) return;

                if (presetName === 'baby') {{
                    sEl.value = 1.28;
                    expEl.value = 0.98;
                    cEl.value = 1.05;
                    wEl.value = 16;
                    tEl.value = 6;
                }} else if (presetName === 'warm') {{
                    sEl.value = 1.15;
                    expEl.value = 1.02;
                    cEl.value = 1.02;
                    wEl.value = 24;
                    tEl.value = 0;
                }} else if (presetName === 'vivid') {{
                    sEl.value = 1.25;
                    expEl.value = 1.00;
                    cEl.value = 1.15;
                    wEl.value = 6;
                    tEl.value = 2;
                }} else if (presetName === 'neutral') {{
                    sEl.value = 1.00;
                    expEl.value = 1.00;
                    cEl.value = 1.00;
                    wEl.value = 0;
                    tEl.value = 0;
                }}
                window.applyTextureColorTuning();
            }};

            window.resetColorSettings = function() {{
                window.setColorPreset('neutral');
            }};

            window.resetLightingSettings = function() {{
                document.getElementById('light-brightness').value = 1.0;
                document.getElementById('light-contrast').value = 1.0;
                document.getElementById('light-shininess').value = 0;
                document.getElementById('light-smooth').checked = true;
                window.setLightPreset('daylight');
                window.setRenderMode('texture');
                window.toggleSurfaceSmoothing();
                window.updateLightingSettings();
            }};
            window.toggleSettingsPanel = function() {{
                const sPanel = document.getElementById('settings');
                settingsPanelVisible = !settingsPanelVisible;
                sPanel.style.display = settingsPanelVisible ? 'flex' : 'none';
            }}
            
            window.toggleNavPanel = function() {{
                const panel = document.getElementById('nav-panel');
                const content = document.getElementById('nav-content');
                const icon = document.getElementById('nav-toggle-icon');
                
                navPanelExpanded = !navPanelExpanded;
                
                if(navPanelExpanded) {{
                    panel.classList.remove('collapsed');
                    content.classList.remove('hidden');
                    icon.innerText = 'remove';
                }} else {{
                    panel.classList.add('collapsed');
                    content.classList.add('hidden');
                    icon.innerText = 'add';
                }}
            }}
            window.setColor = function(element) {{
                document.querySelectorAll('.color-preset').forEach(e => e.classList.remove('active'));
                element.classList.add('active');
                settings.colorHex = element.dataset.color;
                settings.color = parseInt(element.dataset.color.replace('#', '0x'));
            }}
            window.updateSettings = function() {{
                settings.lineWidth = parseFloat(document.getElementById('p-width').value);
                settings.opacity = parseFloat(document.getElementById('p-opacity').value);
                settings.offsetFactor = parseFloat(document.getElementById('p-offset').value);
                if(document.getElementById('p-auto-area')) {{
                    settings.autoArea = document.getElementById('p-auto-area').checked;
                }}
                
                document.getElementById('width-val').innerText = (settings.lineWidth * 1000).toFixed(1);
                document.getElementById('opacity-val').innerText = settings.opacity.toFixed(2);
                document.getElementById('offset-val').innerText = settings.offsetFactor.toFixed(5);
                
                if(document.getElementById('p-eraser')) {{
                    eraserRadius = parseFloat(document.getElementById('p-eraser').value);
                    document.getElementById('eraser-val').innerText = (eraserRadius * 100).toFixed(0);
                    if(eraserCursor) {{
                        eraserCursor.scale.setScalar(eraserRadius * currentZoom);
                    }}
                }}
            }}
            // --- RAYCASTING COLLISION ACCELERATION PROXY (LOCKED 60 FPS) ---
            function getRaycastMesh() {{
                const tm = getTargetMesh();
                if (!tm) return null;
                if (window.raycastCollisionMesh && window.raycastCollisionMesh.geometry) {{
                    window.raycastCollisionMesh.matrixWorld.copy(tm.matrixWorld);
                    window.raycastCollisionMesh.position.copy(tm.position);
                    window.raycastCollisionMesh.rotation.copy(tm.rotation);
                    window.raycastCollisionMesh.scale.copy(tm.scale);
                    return window.raycastCollisionMesh;
                }}
                return tm;
            }}
            function getIntersects(event) {{
                const tm = getRaycastMesh();
                if (!tm) return [];
                const rect = renderer.domElement.getBoundingClientRect();
                mouse.x = ((event.clientX - rect.left) / rect.width) * 2 - 1;
                mouse.y = -((event.clientY - rect.top) / rect.height) * 2 + 1;
                raycaster.setFromCamera(mouse, camera);
                return raycaster.intersectObject(tm, false);
            }}
            function getOffsetPoint(hit) {{
                const lineWidth = (typeof settings !== 'undefined' && settings.lineWidth) ? settings.lineWidth : 0.002;
                const tubeRadius = lineWidth * currentZoom;
                const offset = Math.max(tubeRadius * 0.7, currentZoom * settings.offsetFactor, 0.25);
                const worldNormal = (hit.face && hit.object) ? hit.face.normal.clone().transformDirection(hit.object.matrixWorld) : new THREE.Vector3(0, 0, 1);
                return hit.point.clone().add(worldNormal.multiplyScalar(offset));
            }}
            // --- SURFACE PROJECTION ---
            function projectPointsOnSurface(p1, p2, steps = 40) {{
                const tm = getRaycastMesh();
                if (!tm) return [p1, p2];
                const points = [];
                for(let i = 0; i <= steps; i++) {{
                    const t = i / steps;
                    const interpPoint = new THREE.Vector3().lerpVectors(p1, p2, t);
                    
                    const dir = interpPoint.clone().sub(camera.position).normalize();
                    raycaster.set(camera.position, dir);
                    const hits = raycaster.intersectObject(tm, false);
                    
                    if(hits.length > 0) {{
                        points.push(getOffsetPoint(hits[0]));
                    }} else {{
                        points.push(interpPoint);
                    }}
                }}
                return points;
            }}
            // --- INTERACTION ---
            function onDown(event) {{
                // Prevent double-tap (only in view/measurement mode, NOT while painting or healing)
                const now = Date.now();
                if (!window.healModeActive && currentTool !== 'brush' && currentTool !== 'eraser') {{
                    if (now - lastClickTime < 200) return;
                }}
                lastClickTime = now;
                
                if (cropModeActive && cropHandles && cropHandles.length > 0) {{
                    const rect = renderer.domElement.getBoundingClientRect();
                    mouse.x = ((event.clientX - rect.left) / rect.width) * 2 - 1;
                    mouse.y = -((event.clientY - rect.top) / rect.height) * 2 + 1;
                    raycaster.setFromCamera(mouse, camera);
                    const intersects = raycaster.intersectObjects(cropHandles, true);
                    if (intersects.length > 0) {{
                        let hitObj = intersects[0].object;
                        while (hitObj && (!hitObj.userData || !hitObj.userData.axis) && hitObj.parent) {{
                            hitObj = hitObj.parent;
                        }}
                        if (hitObj && hitObj.userData && hitObj.userData.axis) {{
                            activeCropHandle = hitObj;
                            isDraggingCropHandle = true;
                            if (controls) controls.enabled = false;
                            const handleWorldPos = new THREE.Vector3();
                            activeCropHandle.getWorldPosition(handleWorldPos);
                            const camDir = new THREE.Vector3();
                            camera.getWorldDirection(camDir);
                            cropDragPlane.setFromNormalAndCoplanarPoint(camDir.negate(), handleWorldPos);
                            return;
                        }}
                    }}
                }}
                if (window.healModeActive) {{
                    if (event.button !== 0) return;
                    const hits = getIntersects(event);
                    if (hits.length > 0) {{
                        if (event.altKey || isAltPressed || isSamplingSource) {{
                            setHealSourceFromHit(hits[0]);
                            return;
                        }}
                        isHealing = true;
                        if (controls) controls.enabled = false;
                        pushHealUndo();
                        startHealStrokeAtHit(hits[0]);
                    }}
                    return;
                }}
                if (currentTool === 'view' || event.button !== 0) return;
                const hits = getIntersects(event);
                if (hits.length > 0) {{
                    const point = getOffsetPoint(hits[0]);
                    
                    if (currentTool === 'brush') {{
                        isDrawing = true;
                        drawPoints = [point];
                        lastDrawTime = Date.now();
                    }}
                    else if (currentTool === 'eraser') {{
                        isErasing = true;
                        eraseAtPoint(point);
                    }}
                    else if (currentTool === 'annotation') {{
                        createAnnotation(point, event);
                    }}
                    else if (currentTool === 'line' || currentTool === 'distance' || currentTool === 'direct-distance') {{
                        if(measurePoints.length === 0) {{
                            measurePoints.push(point);
                            addMarker(point, 0x00ff00, false);
                        }} else {{
                            measurePoints.push(point);
                            addMarker(point, 0xff0000, false);
                            
                            if(currentTool === 'line') {{
                                drawSurfaceLine(measurePoints[0], measurePoints[1]);
                            }} else if (currentTool === 'direct-distance') {{
                                measureDistance(measurePoints[0], measurePoints[1], 'direct');
                            }} else {{
                                measureDistance(measurePoints[0], measurePoints[1], 'surface');
                            }}
                            
                            measurePoints = [];
                        }}
                    }}
                    else if (currentTool === 'angle') {{
                        handleAngleMeasurement(point);
                    }}
                }}
            }}
            function onMove(event) {{
                if (isDraggingCropHandle && activeCropHandle && targetObject) {{
                    const rect = renderer.domElement.getBoundingClientRect();
                    mouse.x = ((event.clientX - rect.left) / rect.width) * 2 - 1;
                    mouse.y = -((event.clientY - rect.top) / rect.height) * 2 + 1;
                    raycaster.setFromCamera(mouse, camera);
                    const worldHit = new THREE.Vector3();
                    if (raycaster.ray.intersectPlane(cropDragPlane, worldHit)) {{
                        const localHit = targetObject.worldToLocal(worldHit.clone());
                        const axis = activeCropHandle.userData.axis;
                        const pad = 2.0;
                        if (axis === 'xmin') {{
                            cropBounds.xMin = Math.min(localHit.x, cropBounds.xMax - pad);
                            cropBounds.xMin = Math.max(origMeshBBox.min.x - 50.0, cropBounds.xMin);
                        }} else if (axis === 'xmax') {{
                            cropBounds.xMax = Math.max(localHit.x, cropBounds.xMin + pad);
                            cropBounds.xMax = Math.min(origMeshBBox.max.x + 50.0, cropBounds.xMax);
                        }} else if (axis === 'ymin') {{
                            cropBounds.yMin = Math.min(localHit.y, cropBounds.yMax - pad);
                            cropBounds.yMin = Math.max(origMeshBBox.min.y - 50.0, cropBounds.yMin);
                        }} else if (axis === 'ymax') {{
                            cropBounds.yMax = Math.max(localHit.y, cropBounds.yMin + pad);
                            cropBounds.yMax = Math.min(origMeshBBox.max.y + 50.0, cropBounds.yMax);
                        }} else if (axis === 'zmin') {{
                            cropBounds.zMin = Math.min(localHit.z, cropBounds.zMax - pad);
                            cropBounds.zMin = Math.max(origMeshBBox.min.z - 50.0, cropBounds.zMin);
                        }} else if (axis === 'zmax') {{
                            cropBounds.zMax = Math.max(localHit.z, cropBounds.zMin + pad);
                            cropBounds.zMax = Math.min(origMeshBBox.max.z + 50.0, cropBounds.zMax);
                        }}
                        updateCropGizmoAndClipping();
                    }}
                    return;
                }}
                if (cropModeActive && !isDraggingCropHandle && !isDrawing && !isErasing && cropHandles && cropHandles.length > 0) {{
                    const rect = renderer.domElement.getBoundingClientRect();
                    mouse.x = ((event.clientX - rect.left) / rect.width) * 2 - 1;
                    mouse.y = -((event.clientY - rect.top) / rect.height) * 2 + 1;
                    raycaster.setFromCamera(mouse, camera);
                    const intersects = raycaster.intersectObjects(cropHandles, true);
                    if (intersects.length > 0) {{
                        document.body.style.cursor = 'grab';
                        let hObj = intersects[0].object;
                        while (hObj && (!hObj.userData || !hObj.userData.axis) && hObj.parent) hObj = hObj.parent;
                        if (hObj && hObj.userData) {{
                            if (hObj.material && hObj.material.emissive) hObj.material.emissiveIntensity = 0.95;
                            hObj.scale.setScalar(1.35);
                        }}
                    }} else {{
                        document.body.style.cursor = 'default';
                        cropHandles.forEach(h => {{
                            if (h.material && h.material.emissive) h.material.emissiveIntensity = 0.35;
                            h.scale.setScalar(1.0);
                        }});
                    }}
                }}
                const now = Date.now();
                if(currentTool === 'eraser' && eraserCursor) {{
                    if (now - lastEraserMoveTime >= 16) {{
                        lastEraserMoveTime = now;
                        const hits = getIntersects(event);
                        if(hits.length > 0) {{
                            eraserCursor.position.copy(getOffsetPoint(hits[0]));
                            eraserCursor.visible = true;
                        }} else {{
                            eraserCursor.visible = false;
                        }}
                    }}
                }}
                
                if (window.healModeActive) {{
                    if (now - lastHealMoveTime >= 16) {{
                        lastHealMoveTime = now;
                        const hits = getIntersects(event);
                        if (hits.length > 0) {{
                            updateHealCursorRing(hits[0]);
                            if (isHealing && event.buttons !== 0) {{
                                apply3DHealAtHit(hits[0], false);
                            }} else if (event.buttons === 0) {{
                                isHealing = false;
                                lastDabPoint3D = null;
                            }}
                        }} else {{
                            hideHealCursorRing();
                        }}
                    }}
                    return;
                }}
                
                if (!isDrawing && !isErasing) return;
                if(now - lastDrawTime < 16) return;
                lastDrawTime = now;
                const hits = getIntersects(event);
                if (hits.length > 0) {{
                    const point = getOffsetPoint(hits[0]);
                    if (currentTool === 'brush') {{
                        const lastPoint = drawPoints[drawPoints.length - 1];
                        const dist = point.distanceTo(lastPoint);
                        const minStep = Math.max(0.35, currentZoom * 0.0008);
                        
                        if (dist >= minStep) {{
                            if (dist > minStep * 3.0) {{
                                const steps = Math.min(Math.floor(dist / minStep), 6);
                                const tm = getRaycastMesh();
                                for (let s = 1; s < steps; s++) {{
                                    const interp = new THREE.Vector3().lerpVectors(lastPoint, point, s / steps);
                                    const dir = interp.clone().sub(camera.position).normalize();
                                    raycaster.set(camera.position, dir);
                                    const subHits = tm ? raycaster.intersectObject(tm, false) : [];
                                    if (subHits.length > 0) {{
                                        drawPoints.push(getOffsetPoint(subHits[0]));
                                    }} else {{
                                        drawPoints.push(interp);
                                    }}
                                }}
                            }}
                            drawPoints.push(point);
                            updateBrushStroke();
                        }}
                    }}
                    else if (currentTool === 'eraser' && isErasing) {{
                        eraseAtPoint(point);
                    }}
                }}
            }}
            function onUp(event) {{
                if (isDraggingCropHandle) {{
                    isDraggingCropHandle = false;
                    activeCropHandle = null;
                    if (controls) controls.enabled = true;
                    return;
                }}
                if (window.healModeActive) {{
                    if (isHealing) {{
                        isHealing = false;
                        healStrokeOrigin = null;
                        lastDabPoint3D = null;
                        if (healSourceMarker && healSettings.sourceAnchor && healSettings.sourceAnchor.point3D) {{
                            healSourceMarker.position.copy(healSettings.sourceAnchor.point3D);
                        }}
                        // Keep controls disabled while in heal mode so subsequent clicks work smoothly!
                    }}
                    return;
                }}
                if (isDrawing && currentTool === 'brush') {{
                    isDrawing = false;
                    if (drawPoints.length > 10) {{ 
                        const firstPoint = drawPoints[0];
                        const lastPoint = drawPoints[drawPoints.length - 1];
                        const distance = firstPoint.distanceTo(lastPoint);
                        
                        // Ngưỡng khép kín (5% zoom)
                        const closeThreshold = currentZoom * 0.05;
                        if (distance < closeThreshold && settings.autoArea) {{
                            // 1. Nối kín vòng dây
                            drawPoints.push(firstPoint);
                            updateBrushStroke(); 
                            // 2. Tính toán diện tích
                            const areaResult = calculateArea(drawPoints);
                            
                            // 3. Tô màu vùng kín (Flap Mesh ôm sát bề mặt 3D)
                            const flapMesh = fillClosedLoop(drawPoints, areaResult);
                            
                            // 4. Hiển thị số đo (mm2)
                            const areaText = areaResult.value.toFixed(1) + ' mm²';
                            const labelData = createFloatingLabel(areaResult.center, areaText, 'area');
                            if (labelData && flapMesh) {{
                                labelData.relatedObjects.push(flapMesh);
                            }}
                            
                            // 5. Lưu vào danh sách (Dùng {{ }} cho object JS)
                            measurements.push({{
                                type: 'area',
                                value: areaResult.value,
                                unit: 'mm²',
                                points: [areaResult.center],
                                labelData: labelData
                            }});
                        }}
                    }}
                    if (tempMeshes.length > 0) {{
                        tempMeshes.forEach(m => drawnObjects.push(m));
                        tempMeshes = [];
                    }}
                    drawPoints = [];
                }}
                
                if (isErasing) {{
                    isErasing = false;
                }}
            }}
            // --- DRAWING TOOLS ---
            function updateBrushStroke() {{
                tempMeshes.forEach(m => scene.remove(m));
                tempMeshes = [];
                
                if(drawPoints.length < 2) return;
                
                const path = new THREE.CatmullRomCurve3(drawPoints);
                const tubeRadius = Math.max(settings.lineWidth * currentZoom, 0.4);
                const tubeGeo = new THREE.TubeGeometry(path, Math.max(drawPoints.length * 2, 20), tubeRadius, 8, false);
                const tubeMat = new THREE.MeshBasicMaterial({{
                    color: settings.color,
                    transparent: true,
                    opacity: settings.opacity,
                    depthTest: true,
                    depthWrite: false,
                    polygonOffset: true,
                    polygonOffsetFactor: -1.5,
                    polygonOffsetUnits: -3.0
                }});
                const tube = new THREE.Mesh(tubeGeo, tubeMat);
                tube.renderOrder = 999;
                scene.add(tube);
                tempMeshes.push(tube);
            }}
            function drawSurfaceLine(p1, p2, color = null) {{
                const projected = projectPointsOnSurface(p1, p2, 40);
                
                const path = new THREE.CatmullRomCurve3(projected);
                const tubeRadius = Math.max(settings.lineWidth * currentZoom, 0.4);
                const tubeGeo = new THREE.TubeGeometry(path, Math.max(projected.length * 2, 20), tubeRadius, 8, false);
                const tubeMat = new THREE.MeshBasicMaterial({{
                    color: color ? color : settings.color,
                    transparent: true,
                    opacity: settings.opacity,
                    depthTest: true,
                    depthWrite: false,
                    polygonOffset: true,
                    polygonOffsetFactor: -1.5,
                    polygonOffsetUnits: -3.0
                }});
                const tube = new THREE.Mesh(tubeGeo, tubeMat);
                tube.renderOrder = 999;
                scene.add(tube);
                drawnObjects.push(tube);
                return tube; // Return for linking to label
            }}
            function drawDirectLine(p1, p2, color = 0x06b6d4) {{
                const dist = p1.distanceTo(p2);
                if (dist <= 0.00001) return new THREE.Group();
                
                const group = new THREE.Group();
                const radius = Math.max(settings.lineWidth * currentZoom * 0.75, 0.0008);
                
                // Straight 3D cylinder connecting p1 to p2
                const geom = new THREE.CylinderGeometry(radius, radius, dist, 12, 1);
                const mat = new THREE.MeshBasicMaterial({{
                    color: color,
                    transparent: true,
                    opacity: settings.opacity,
                    depthTest: false
                }});
                const cylinder = new THREE.Mesh(geom, mat);
                
                const mid = new THREE.Vector3().addVectors(p1, p2).multiplyScalar(0.5);
                const dir = new THREE.Vector3().subVectors(p2, p1).normalize();
                const up = new THREE.Vector3(0, 1, 0);
                const quat = new THREE.Quaternion().setFromUnitVectors(up, dir);
                
                cylinder.position.copy(mid);
                cylinder.quaternion.copy(quat);
                cylinder.renderOrder = 999;
                group.add(cylinder);
                
                // Endpoint spheres
                const capGeo = new THREE.SphereGeometry(radius * 1.8, 12, 12);
                const capMat = new THREE.MeshBasicMaterial({{ color: 0xffffff, depthTest: false }});
                const cap1 = new THREE.Mesh(capGeo, capMat);
                cap1.position.copy(p1);
                cap1.renderOrder = 1000;
                group.add(cap1);
                
                const cap2 = new THREE.Mesh(capGeo, capMat);
                cap2.position.copy(p2);
                cap2.renderOrder = 1000;
                group.add(cap2);
                
                scene.add(group);
                drawnObjects.push(group);
                return group;
            }}
            function addMarker(point, color, isVertex = false) {{
                // Vertex marker lớn hơn để nổi bật
                const size = isVertex ? currentZoom * 0.0015 : currentZoom * 0.0008;
                const geo = new THREE.SphereGeometry(size, 16, 16);
                const mat = new THREE.MeshBasicMaterial({{ color: color, depthTest: false }});
                const marker = new THREE.Mesh(geo, mat);
                marker.position.copy(point);
                marker.renderOrder = 1000;
                scene.add(marker);
                measureMarkers.push(marker);
            }}
            // --- ANNOTATION TOOL (FIXED: iPad Touch Support) ---
            function createAnnotation(point3D, event) {{
                // 1. Tạo marker 3D với màu hiện tại
                const markerGeo = new THREE.SphereGeometry(currentZoom * 0.003, 16, 16);
                const markerMat = new THREE.MeshBasicMaterial({{ color: settings.color, depthTest: false }});
                const marker = new THREE.Mesh(markerGeo, markerMat);
                marker.position.copy(point3D);
                marker.renderOrder = 1001;
                scene.add(marker);
                
                // 2. Tạo HTML label
                const label = document.createElement('div');
                label.className = 'annotation-label';
                label.style.background = settings.colorHex;
                
                // Đổi màu chữ nếu nền quá sáng
                if(settings.colorHex === '#FFFFFF' || settings.colorHex === '#FFEB3B') {{
                    label.style.color = '#333';
                }}
                
                const annotId = annotationCounter;
                
                label.innerHTML = `
                    <div class="annotation-header" data-annot-id="${{annotId}}">
                        <div style="display:flex; align-items:center;">
                            <span class="annotation-number" style="background:${{settings.colorHex}}; color:#fff;">${{annotId}}</span>
                            <span style="font-size:11px;">Note #${{annotId}}</span>
                        </div>
                        <i class="material-icons" style="font-size:14px; opacity:0.7;">open_with</i>
                    </div>
                    <div class="annotation-body">
                        <input type="text" 
                            class="annotation-input" 
                            placeholder="Enter note..."
                            onkeydown="event.stopPropagation()"
                            onmousedown="event.stopPropagation()"
                            ontouchstart="event.stopPropagation()">
                    </div>
                `;
                
                document.body.appendChild(label);
                
                const annotation = {{
                    id: annotId,
                    point3D: point3D,
                    marker: marker,
                    label: label,
                    offsetX: 20,
                    offsetY: -40
                }};
                
                annotations.push(annotation);
                drawnObjects.push(marker);
                
                // Setup drag handlers
                setupAnnotationDrag(annotation);
                
                annotationCounter++;
                
                function updateLabelPosition() {{
                    if(!label.parentElement) return;
                    
                    const pos = toScreenPosition(point3D);
                    const finalX = pos.x + annotation.offsetX;
                    const finalY = pos.y + annotation.offsetY;
                    
                    label.style.left = finalX + 'px';
                    label.style.top = finalY + 'px';
                    
                    requestAnimationFrame(updateLabelPosition);
                }}
                updateLabelPosition();
            }}
            
            // --- ANNOTATION DRAGGING (iPad Compatible) ---
            function setupAnnotationDrag(annotation) {{
                const header = annotation.label.querySelector('.annotation-header');
                let dragStartTime = 0;
                
                // Mouse events
                header.addEventListener('mousedown', (e) => {{
                    if(e.target.tagName === 'INPUT') return;
                    e.preventDefault();
                    e.stopPropagation();
                    startAnnotationDrag(annotation, e.clientX, e.clientY);
                }});
                
                // Touch events - iPad optimized
                header.addEventListener('touchstart', (e) => {{
                    dragStartTime = Date.now();
                    e.preventDefault();
                    e.stopPropagation();
                    const touch = e.touches[0];
                    startAnnotationDrag(annotation, touch.clientX, touch.clientY);
                }}, {{ passive: false }});
                
                header.addEventListener('touchend', (e) => {{
                    const dragDuration = Date.now() - dragStartTime;
                    // If very short touch, might be a tap not drag
                    if(dragDuration < 100) {{
                        endAnnotationDrag();
                    }}
                }});
            }}
            
            function startAnnotationDrag(annotation, clientX, clientY) {{
                draggedAnnotation = annotation;
                isDraggingAnnotation = true;
                dragOffset.x = clientX;
                dragOffset.y = clientY;
                annotation.label.style.zIndex = 10000;
                
                // Disable orbit controls when dragging
                if(controls) controls.enabled = false;
            }}
            
            // Global drag handlers
            document.addEventListener('mousemove', (event) => {{
                if (isDraggingAnnotation && draggedAnnotation) {{
                    event.preventDefault();
                    updateAnnotationDrag(event.clientX, event.clientY);
                }}
            }});
            
            document.addEventListener('touchmove', (event) => {{
                if (isDraggingAnnotation && draggedAnnotation) {{
                    event.preventDefault();
                    event.stopPropagation();
                    const touch = event.touches[0];
                    updateAnnotationDrag(touch.clientX, touch.clientY);
                }}
            }}, {{ passive: false }});
            
            document.addEventListener('mouseup', () => {{
                if (isDraggingAnnotation) {{
                    endAnnotationDrag();
                }}
            }});
            
            document.addEventListener('touchend', () => {{
                if (isDraggingAnnotation) {{
                    endAnnotationDrag();
                }}
            }});
            
            function updateAnnotationDrag(clientX, clientY) {{
                const deltaX = clientX - dragOffset.x;
                const deltaY = clientY - dragOffset.y;
                
                draggedAnnotation.offsetX += deltaX;
                draggedAnnotation.offsetY += deltaY;
                
                dragOffset.x = clientX;
                dragOffset.y = clientY;
            }}
            
            function endAnnotationDrag() {{
                isDraggingAnnotation = false;
                if(draggedAnnotation) {{
                    draggedAnnotation.label.style.zIndex = 1000;
                    draggedAnnotation = null;
                }}
                // Re-enable orbit controls if in view mode
                if(controls && currentTool === 'view') {{
                    controls.enabled = true;
                }}
            }}
            // --- ERASER TOOL ---
            function createEraserCursor() {{
                if(eraserCursor) {{
                    scene.remove(eraserCursor);
                }}
                
                const geo = new THREE.SphereGeometry(1, 32, 32);
                const mat = new THREE.MeshBasicMaterial({{
                    color: 0xff5252,
                    transparent: true,
                    opacity: 0.3,
                    depthTest: false,
                    wireframe: true
                }});
                eraserCursor = new THREE.Mesh(geo, mat);
                eraserCursor.scale.setScalar(eraserRadius * currentZoom);
                eraserCursor.renderOrder = 2000;
                eraserCursor.visible = false;
                scene.add(eraserCursor);
                
                document.getElementById('eraser-size-row').style.display = 'flex';
            }}
            
            function eraseAtPoint(point) {{
                const eraseRadiusWorld = eraserRadius * currentZoom;
                
                // Check drawn objects
                for(let i = drawnObjects.length - 1; i >= 0; i--) {{
                    const obj = drawnObjects[i];
                    
                    if(obj.geometry && obj.geometry.attributes && obj.geometry.attributes.position) {{
                        const positions = obj.geometry.attributes.position.array;
                        let shouldErase = false;
                        
                        for(let j = 0; j < positions.length; j += 3) {{
                            const vertex = new THREE.Vector3(
                                positions[j],
                                positions[j + 1],
                                positions[j + 2]
                            );
                            
                            vertex.applyMatrix4(obj.matrixWorld);
                            
                            if(vertex.distanceTo(point) < eraseRadiusWorld) {{
                                shouldErase = true;
                                break;
                            }}
                        }}
                        
                        if(shouldErase) {{
                            // Check if this object is linked to a label
                            const linkedLabel = floatingLabels.find(l => 
                                l.relatedObjects.includes(obj)
                            );
                            
                            if(linkedLabel) {{
                                // Delete entire measurement including label
                                deleteFloatingLabel(linkedLabel);
                            }} else {{
                                // Just delete the object
                                scene.remove(obj);
                                if(obj.geometry) obj.geometry.dispose();
                                if(obj.material) obj.material.dispose();
                                drawnObjects.splice(i, 1);
                            }}
                        }}
                    }}
                    else if(obj.type === 'Mesh' && obj.geometry && obj.geometry.type === 'SphereGeometry') {{
                        if(obj.position.distanceTo(point) < eraseRadiusWorld) {{
                            scene.remove(obj);
                            if(obj.geometry) obj.geometry.dispose();
                            if(obj.material) obj.material.dispose();
                            
                            const annotation = annotations.find(a => a.marker === obj);
                            if(annotation) {{
                                annotation.label.remove();
                                annotations = annotations.filter(a => a !== annotation);
                            }}
                            
                            drawnObjects.splice(i, 1);
                        }}
                    }}
                }}
            }}
            function toScreenPosition(point3D) {{
                const vector = point3D.clone();
                vector.project(camera);
                
                const rect = renderer.domElement.getBoundingClientRect();
                return {{
                    x: (vector.x + 1) / 2 * rect.width + rect.left,
                    y: -(vector.y - 1) / 2 * rect.height + rect.top
                }};
            }}
            
            // --- FLOATING LABELS (DRAGGABLE & DELETABLE) ---
            function createFloatingLabel(point3D, text, type, subtext = null) {{
                const label = document.createElement('div');
                label.className = `floating-label ${{type}}`;
                
                const contentDiv = document.createElement('div');
                contentDiv.style.display = 'flex';
                contentDiv.style.flexDirection = 'column';
                contentDiv.style.lineHeight = '1.2';
                
                const textSpan = document.createElement('span');
                textSpan.className = 'label-main-val';
                textSpan.innerText = text;
                contentDiv.appendChild(textSpan);
                
                if (subtext) {{
                    const subSpan = document.createElement('span');
                    subSpan.className = 'label-sub-val';
                    subSpan.style.fontSize = '10px';
                    subSpan.style.opacity = '0.85';
                    subSpan.innerText = subtext;
                    contentDiv.appendChild(subSpan);
                }}
                
                const closeBtn = document.createElement('button');
                closeBtn.className = 'label-close-btn';
                closeBtn.innerHTML = '×';
                closeBtn.title = 'Delete measurement';
                
                label.appendChild(contentDiv);
                label.appendChild(closeBtn);
                
                document.body.appendChild(label);
                
                const labelData = {{
                    element: label,
                    point3D: point3D.clone(),
                    text: text,
                    subtext: subtext,
                    type: type,
                    offsetX: 0,
                    offsetY: -30,
                    relatedObjects: [] // Store related line/mesh objects
                }};
                
                floatingLabels.push(labelData);
                
                // 1. Mouse (Máy tính)
                label.addEventListener('mousedown', (e) => {{
                    if(e.target === closeBtn) return;
                    e.preventDefault();
                    e.stopPropagation();
                    draggedLabel = labelData;
                    labelDragOffset.x = e.clientX - parseFloat(label.style.left);
                    labelDragOffset.y = e.clientY - parseFloat(label.style.top);
                }});
                // 2. Touch (iPad/Điện thoại) - ĐANG THIẾU CÁI NÀY
                label.addEventListener('touchstart', (e) => {{
                    if(e.target === closeBtn) return;
                    e.preventDefault();
                    e.stopPropagation();
                    const touch = e.touches[0];
                    draggedLabel = labelData;
                    // Lấy vị trí hiện tại của nhãn
                    const currentLeft = parseFloat(label.style.left) || 0;
                    const currentTop = parseFloat(label.style.top) || 0;
                    labelDragOffset.x = touch.clientX - currentLeft;
                    labelDragOffset.y = touch.clientY - currentTop;
                }}, {{ passive: false }});
                
                // Delete functionality
                const handleDelete = (e) => {{
                    e.preventDefault();
                    e.stopPropagation(); // Chặn ngay lập tức, không cho sự kiện lan xuống nhãn
                    deleteFloatingLabel(labelData);
                    draggedLabel = null; // Ngắt trạng thái kéo nếu có lỡ kích hoạt
                }};
                closeBtn.addEventListener('click', handleDelete);
                // QUAN TRỌNG: Thêm touchstart để iPad nhận diện ngay lập tức
                closeBtn.addEventListener('touchstart', handleDelete, {{ passive: false }});
                
                function updatePosition() {{
                    if(!label.parentElement) return;
                    const pos = toScreenPosition(point3D);
                    label.style.left = (pos.x + labelData.offsetX) + 'px';
                    label.style.top = (pos.y + labelData.offsetY) + 'px';
                    requestAnimationFrame(updatePosition);
                }}
                updatePosition();
                
                return labelData;
            }}
            
        // --- GLOBAL DRAG HANDLERS (UPDATED: ANTI-STICKY LOGIC) ---
            
            // 1. Xử lý di chuyển cho LABEL (Floating Label)
            function handleLabelMove(clientX, clientY, event) {{
                if(draggedLabel) {{
                    event.preventDefault();
                    event.stopPropagation();
                    
                    const newX = clientX - labelDragOffset.x;
                    const newY = clientY - labelDragOffset.y;
                    
                    draggedLabel.element.style.left = newX + 'px';
                    draggedLabel.element.style.top = newY + 'px';
                    
                    // Cập nhật offset tương đối để xoay 3D vẫn chuẩn
                    const originalPos = toScreenPosition(draggedLabel.point3D);
                    draggedLabel.offsetX = newX - originalPos.x;
                    draggedLabel.offsetY = newY - originalPos.y;
                }}
            }}
            // Sự kiện chuột
            document.addEventListener('mousemove', (e) => {{
                handleLabelMove(e.clientX, e.clientY, e);
            }});
            
            // Sự kiện cảm ứng (iPad) - Thêm passive: false để chặn cuộn trang
            document.addEventListener('touchmove', (e) => {{
                if(draggedLabel) {{
                    const touch = e.touches[0];
                    handleLabelMove(touch.clientX, touch.clientY, e);
                }}
            }}, {{ passive: false }});
            // 2. Xử lý thả tay (End/Drop) - GLOBAL KILL SWITCH
            // Hàm này sẽ ngắt mọi loại kéo thả (cả Label lẫn Annotation)
            function endAllDrags() {{
                // Ngắt Label
                draggedLabel = null;
                
                // Ngắt Annotation (nếu đang bị dính)
                if (typeof isDraggingAnnotation !== 'undefined' && isDraggingAnnotation) {{
                    isDraggingAnnotation = false;
                    
                    // Reset lại style cho Annotation
                    if(draggedAnnotation) {{
                        draggedAnnotation.label.style.zIndex = 1000;
                        draggedAnnotation = null;
                    }}
                    
                    // Trả lại quyền xoay 3D cho OrbitControls
                    if(controls && currentTool === 'view') {{
                        controls.enabled = true;
                    }}
                }}
            }}
            // Bắt sự kiện trên toàn bộ cửa sổ (Window) để không bị sót
            window.addEventListener('mouseup', endAllDrags);
            window.addEventListener('touchend', endAllDrags);
            window.addEventListener('touchcancel', endAllDrags); // Quan trọng: Xử lý khi có noti/cuộc gọi làm ngắt touch
            window.addEventListener('blur', endAllDrags);        // Xử lý khi tab bị ẩn hoặc switch app
            
            function deleteFloatingLabel(labelData) {{
                // Remove label element
                if(labelData.element && labelData.element.parentElement) {{
                    labelData.element.remove();
                }}
                
                // Remove related 3D objects (lines, meshes)
                labelData.relatedObjects.forEach(obj => {{
                    scene.remove(obj);
                    if(obj.geometry) obj.geometry.dispose();
                    if(obj.material) obj.material.dispose();
                    if(obj.children && obj.children.length > 0) {{
                        obj.children.forEach(c => {{
                            if(c.geometry) c.geometry.dispose();
                            if(c.material) c.material.dispose();
                        }});
                    }}
                    
                    const index = drawnObjects.indexOf(obj);
                    if(index > -1) drawnObjects.splice(index, 1);
                }});
                
                // Remove from floatingLabels array
                const index = floatingLabels.indexOf(labelData);
                if(index > -1) floatingLabels.splice(index, 1);
                
                // Remove from measurements array
                const measureIndex = measurements.findIndex(m => 
                    m.labelData === labelData
                );
                if(measureIndex > -1) measurements.splice(measureIndex, 1);
            }}
            
            function isPointInPoly2D(x, y, poly) {{
                let inside = false;
                for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {{
                    const xi = poly[i].x, yi = poly[i].y;
                    const xj = poly[j].x, yj = poly[j].y;
                    const intersect = ((yi > y) !== (yj > y)) && (x < (xj - xi) * (y - yi) / (yj - yi) + xi);
                    if (intersect) inside = !inside;
                }}
                return inside;
            }}

            // --- AREA CALCULATION (SKIN FLAP) ---
            function calculateArea(points3D) {{
                if (points3D.length < 3) return {{ value: 0, center: new THREE.Vector3(), normal: new THREE.Vector3(0, 0, 1), points2D: [] }};
                
                // 1. Tính vector pháp tuyến và tâm (Newell's method)
                let normal = new THREE.Vector3();
                let center = new THREE.Vector3();
                
                for (let i = 0; i < points3D.length; i++) {{
                    let j = (i + 1) % points3D.length;
                    normal.x += (points3D[i].y - points3D[j].y) * (points3D[i].z + points3D[j].z);
                    normal.y += (points3D[i].z - points3D[j].z) * (points3D[i].x + points3D[j].x);
                    normal.z += (points3D[i].x - points3D[j].x) * (points3D[i].y + points3D[j].y);
                    center.add(points3D[i]);
                }}
                normal.normalize();
                center.divideScalar(points3D.length);

                // Đảm bảo vector pháp tuyến luôn hướng về phía camera (tránh bị ngược vào trong sọ)
                if (typeof camera !== 'undefined' && camera) {{
                    const toCam = camera.position.clone().sub(center).normalize();
                    if (normal.dot(toCam) < 0) {{
                        normal.negate();
                    }}
                }}
                
                // 2. Tạo Quaternion để xoay về mặt phẳng XY
                const alignVector = new THREE.Vector3(0, 0, 1);
                const quaternion = new THREE.Quaternion().setFromUnitVectors(normal, alignVector);
                
                // 3. Chiếu điểm sang 2D
                const points2D = points3D.map(p => {{
                    const vec = p.clone().sub(center).applyQuaternion(quaternion);
                    return new THREE.Vector2(vec.x, vec.y);
                }});
                
                // 4. Tính diện tích 2D (Shoelace formula) làm giá trị cơ bản
                const areaVirtual = THREE.ShapeUtils.area(points2D);
                const areaReal = Math.abs(areaVirtual) * SCALE_FACTOR * SCALE_FACTOR;
                
                return {{
                    value: areaReal,
                    points2D: points2D,
                    center: center,
                    quaternion: quaternion,
                    normal: normal
                }};
            }}
            
            // Tô màu vùng đã chọn (Tạo Flap Mesh 3D ôm sát mặt cong giải phẫu, không bị lõm)
            function fillClosedLoop(points3D, areaData) {{
                const tm = getTargetMesh();
                let surfaceMesh = null;
                let surfaceArea3D = 0;

                if (tm && tm.geometry && tm.geometry.attributes && tm.geometry.attributes.position) {{
                    const geom = tm.geometry;
                    const posAttr = geom.attributes.position;
                    const normAttr = geom.attributes.normal;
                    const indexAttr = geom.index;
                    const matrixWorld = tm.matrixWorld;

                    // 1. Tính bounding box 3D của vùng vẽ để lọc siêu tốc
                    const bMin = new THREE.Vector3(Infinity, Infinity, Infinity);
                    const bMax = new THREE.Vector3(-Infinity, -Infinity, -Infinity);
                    for (let i = 0; i < points3D.length; i++) {{
                        bMin.min(points3D[i]);
                        bMax.max(points3D[i]);
                    }}
                    const bMargin = Math.max(1.0, bMax.distanceTo(bMin) * 0.1);
                    bMin.subScalar(bMargin);
                    bMax.addScalar(bMargin);

                    const vA = new THREE.Vector3();
                    const vB = new THREE.Vector3();
                    const vC = new THREE.Vector3();
                    const triCentroid = new THREE.Vector3();
                    const triNorm = new THREE.Vector3();
                    const edge1 = new THREE.Vector3();
                    const edge2 = new THREE.Vector3();

                    const flapPositions = [];
                    const flapNormals = [];

                    const quat = areaData.quaternion;
                    const center = areaData.center;
                    const poly2D = areaData.points2D;
                    const flapNormal = areaData.normal || new THREE.Vector3(0, 0, 1);

                    const triCount = indexAttr ? (indexAttr.count / 3) : (posAttr.count / 3);

                    for (let t = 0; t < triCount; t++) {{
                        let iA, iB, iC;
                        if (indexAttr) {{
                            iA = indexAttr.getX(t * 3);
                            iB = indexAttr.getX(t * 3 + 1);
                            iC = indexAttr.getX(t * 3 + 2);
                        }} else {{
                            iA = t * 3;
                            iB = t * 3 + 1;
                            iC = t * 3 + 2;
                        }}

                        vA.fromBufferAttribute(posAttr, iA).applyMatrix4(matrixWorld);
                        vB.fromBufferAttribute(posAttr, iB).applyMatrix4(matrixWorld);
                        vC.fromBufferAttribute(posAttr, iC).applyMatrix4(matrixWorld);

                        // Bounding box lọc nhanh
                        if (vA.x < bMin.x && vB.x < bMin.x && vC.x < bMin.x) continue;
                        if (vA.x > bMax.x && vB.x > bMax.x && vC.x > bMax.x) continue;
                        if (vA.y < bMin.y && vB.y < bMin.y && vC.y < bMin.y) continue;
                        if (vA.y > bMax.y && vB.y > bMax.y && vC.y > bMax.y) continue;
                        if (vA.z < bMin.z && vB.z < bMin.z && vC.z < bMin.z) continue;
                        if (vA.z > bMax.z && vB.z > bMax.z && vC.z > bMax.z) continue;

                        edge1.subVectors(vB, vA);
                        edge2.subVectors(vC, vA);
                        triNorm.crossVectors(edge1, edge2);
                        const triCrossLen = triNorm.length();
                        if (triCrossLen <= 1e-8) continue;
                        triNorm.divideScalar(triCrossLen);

                        // Chỉ nhận các tam giác cùng hướng với mặt trước vạt da (loại bỏ mặt sau đầu)
                        if (triNorm.dot(flapNormal) < 0.15) continue;

                        triCentroid.addVectors(vA, vB).add(vC).divideScalar(3.0);
                        const pCen2D = triCentroid.clone().sub(center).applyQuaternion(quat);
                        const pA2D = vA.clone().sub(center).applyQuaternion(quat);
                        const pB2D = vB.clone().sub(center).applyQuaternion(quat);
                        const pC2D = vC.clone().sub(center).applyQuaternion(quat);

                        const inCen = isPointInPoly2D(pCen2D.x, pCen2D.y, poly2D);
                        const inA = isPointInPoly2D(pA2D.x, pA2D.y, poly2D);
                        const inB = isPointInPoly2D(pB2D.x, pB2D.y, poly2D);
                        const inC = isPointInPoly2D(pC2D.x, pC2D.y, poly2D);

                        if (inCen || (inA && inB) || (inB && inC) || (inC && inA)) {{
                            surfaceArea3D += (triCrossLen * 0.5);

                            const nA = normAttr ? new THREE.Vector3().fromBufferAttribute(normAttr, iA).transformDirection(matrixWorld) : triNorm;
                            const nB = normAttr ? new THREE.Vector3().fromBufferAttribute(normAttr, iB).transformDirection(matrixWorld) : triNorm;
                            const nC = normAttr ? new THREE.Vector3().fromBufferAttribute(normAttr, iC).transformDirection(matrixWorld) : triNorm;

                            const offsetDist = Math.max(0.18, currentZoom * 0.0006);

                            flapPositions.push(
                                vA.x + nA.x * offsetDist, vA.y + nA.y * offsetDist, vA.z + nA.z * offsetDist,
                                vB.x + nB.x * offsetDist, vB.y + nB.y * offsetDist, vB.z + nB.z * offsetDist,
                                vC.x + nC.x * offsetDist, vC.y + nC.y * offsetDist, vC.z + nC.z * offsetDist
                            );
                            flapNormals.push(
                                nA.x, nA.y, nA.z,
                                nB.x, nB.y, nB.z,
                                nC.x, nC.y, nC.z
                            );
                        }}
                    }}

                    if (flapPositions.length >= 9) {{
                        const flapGeom = new THREE.BufferGeometry();
                        flapGeom.setAttribute('position', new THREE.Float32BufferAttribute(flapPositions, 3));
                        flapGeom.setAttribute('normal', new THREE.Float32BufferAttribute(flapNormals, 3));

                        const flapMat = new THREE.MeshBasicMaterial({{
                            color: settings.color,
                            transparent: true,
                            opacity: 0.55,
                            side: THREE.DoubleSide,
                            depthTest: true,
                            depthWrite: false,
                            polygonOffset: true,
                            polygonOffsetFactor: -3.0,
                            polygonOffsetUnits: -6.0
                        }});

                        surfaceMesh = new THREE.Mesh(flapGeom, flapMat);
                        surfaceMesh.renderOrder = 998;
                        scene.add(surfaceMesh);
                        drawnObjects.push(surfaceMesh);

                        // Cập nhật diện tích chuẩn mặt cong 3D (geodesic skin surface area)
                        if (surfaceArea3D > 0) {{
                            areaData.value = surfaceArea3D * SCALE_FACTOR * SCALE_FACTOR;
                            areaData.is3DSurfaceArea = true;
                        }}
                        return surfaceMesh;
                    }}
                }}

                // Fallback nếu vẽ ngoài khoảng không: dùng mặt phẳng 2D nhưng depthTest: false để không bao giờ bị lõm
                const shape = new THREE.Shape(areaData.points2D);
                const geometry = new THREE.ShapeGeometry(shape);
                const material = new THREE.MeshBasicMaterial({{
                    color: settings.color,
                    transparent: true,
                    opacity: 0.5,
                    side: THREE.DoubleSide,
                    depthTest: false,
                    depthWrite: false
                }});
                const mesh = new THREE.Mesh(geometry, material);
                const invertQuat = areaData.quaternion.clone().invert();
                mesh.quaternion.copy(invertQuat);
                mesh.position.copy(areaData.center);
                mesh.renderOrder = 998;
                scene.add(mesh);
                drawnObjects.push(mesh);
                return mesh;
            }}
            function measureDistance(p1, p2, mode = 'surface') {{
                const dDirect = p1.distanceTo(p2) * SCALE_FACTOR;
                const projected = projectPointsOnSurface(p1, p2, 40);
                let dSurface = 0;
                for (let i = 0; i < projected.length - 1; i++) {{
                    dSurface += projected[i].distanceTo(projected[i + 1]) * SCALE_FACTOR;
                }}
                if (dSurface < dDirect) dSurface = dDirect;
                const dDelta = dSurface - dDirect;
                const pct = (dDirect > 0) ? ((dDelta / dDirect) * 100) : 0;
                
                // Cập nhật giao diện Measure Box
                const elDirect = document.getElementById('val-direct-dist');
                const elSurface = document.getElementById('val-surface-dist');
                const elDelta = document.getElementById('val-delta-dist');
                const elLegacyVal = document.getElementById('measure-value');
                
                if (elDirect) elDirect.innerText = dDirect.toFixed(2) + ' mm';
                if (elSurface) elSurface.innerText = dSurface.toFixed(2) + ' mm';
                if (elDelta) elDelta.innerText = '+' + dDelta.toFixed(2) + ' mm (+' + pct.toFixed(1) + '%)';
                if (elLegacyVal) elLegacyVal.innerText = (mode === 'direct' ? dDirect : dSurface).toFixed(2) + ' mm';
                
                let rulerObject;
                let mainText = '';
                let subText = '';
                let labelType = '';
                
                if (mode === 'direct') {{
                    rulerObject = drawDirectLine(p1, p2, 0x06b6d4);
                    mainText = dDirect.toFixed(2) + ' mm (Thẳng)';
                    subText = 'Bề mặt: ' + dSurface.toFixed(2) + ' mm';
                    labelType = 'direct-distance';
                }} else {{
                    rulerObject = drawSurfaceLine(p1, p2);
                    mainText = dSurface.toFixed(2) + ' mm (Bề mặt)';
                    subText = 'Thẳng: ' + dDirect.toFixed(2) + ' mm';
                    labelType = 'distance';
                }}
                
                // Tạo floating label tại trung điểm
                const midPoint = new THREE.Vector3().lerpVectors(p1, p2, 0.5);
                const labelData = createFloatingLabel(midPoint, mainText, labelType, subText);
                labelData.relatedObjects = [rulerObject];
                
                // Lưu vào measurements
                measurements.push({{
                    type: (mode === 'direct') ? 'direct-distance' : 'distance',
                    mode: mode,
                    value: (mode === 'direct') ? dDirect : dSurface,
                    directValue: dDirect,
                    surfaceValue: dSurface,
                    deltaValue: dDelta,
                    unit: 'mm',
                    points: [p1.clone(), p2.clone()],
                    projected: projected,
                    labelData: labelData
                }});
                
                setTimeout(() => {{
                    measureMarkers.forEach(m => scene.remove(m));
                    measureMarkers = [];
                }}, 3000);
            }}
            // --- ANGLE MEASUREMENT (CORRECTED: A-B-C LOGIC) ---
            // --- ANGLE MEASUREMENT (FIXED FOR PYTHON F-STRING) ---
            function handleAngleMeasurement(point) {{
                // 1. Tự động Reset: Nếu đã đo xong 3 điểm, chạm tiếp sẽ bắt đầu góc mới
                if (measurePoints.length === 3) {{
                    measureMarkers.forEach(m => scene.remove(m));
                    measureMarkers = [];
                    measurePoints = [];
                    // Xóa đường line tạm cũ
                    if(window.tempAngleLines) {{
                        window.tempAngleLines.forEach(l => scene.remove(l));
                        window.tempAngleLines = [];
                    }}
                    document.getElementById('measure-value').innerText = "0.0°";
                    document.getElementById('info-hud').innerText = "Starting new angle...";
                }}
                // 2. CHỐNG TRÙNG ĐIỂM (QUAN TRỌNG CHO iPAD)
                if (measurePoints.length > 0) {{
                    const lastPoint = measurePoints[measurePoints.length - 1];
                    const dist = point.distanceTo(lastPoint);
                    // Ngưỡng lọc: khoảng 1% độ zoom hiện tại
                    if (dist < currentZoom * 0.01) {{ 
                        console.log("Ignored double tap");
                        return; 
                    }}
                }}
                measurePoints.push(point);
                
                // --- Logic hiển thị màu và tính toán ---
                let markerColor;
                let isVertex = false;
                
                if(measurePoints.length === 1) {{
                    markerColor = 0x4CAF50; // A - Xanh lá
                    document.getElementById('info-hud').innerText = "Point A set. Click Vertex B (Đỉnh góc)";
                }}
                else if(measurePoints.length === 2) {{
                    markerColor = 0xFF0000; // B - Đỏ
                    isVertex = true;
                    document.getElementById('info-hud').innerText = "Vertex B set. Click Point C";
                    
                    // Vẽ cạnh BA
                    const line1 = drawSurfaceLine(measurePoints[1], measurePoints[0]);
                    if(!window.tempAngleLines) window.tempAngleLines = [];
                    window.tempAngleLines.push(line1);
                }}
                else if(measurePoints.length === 3) {{
                    markerColor = 0x2196F3; // C - Xanh dương
                    
                    const pointA = measurePoints[0];
                    const pointB = measurePoints[1];
                    const pointC = measurePoints[2];
                    
                    const vectorBA = pointA.clone().sub(pointB).normalize();
                    const vectorBC = pointC.clone().sub(pointB).normalize();
                    
                    const angleRad = vectorBA.angleTo(vectorBC);
                    const angleDeg = THREE.MathUtils.radToDeg(angleRad);
                    const angleText = angleDeg.toFixed(1) + '°';
                    
                    document.getElementById('measure-value').innerText = angleText;
                    // Chú ý: Dùng ${{ }} cho biến JS trong chuỗi
                    document.getElementById('info-hud').innerText = `∠ABC = ${{angleText}} (Click to start new)`;
                    
                    // Vẽ cạnh BC
                    const line2 = drawSurfaceLine(measurePoints[1], measurePoints[2]);
                    if(!window.tempAngleLines) window.tempAngleLines = [];
                    window.tempAngleLines.push(line2);
                    
                    // Tạo nhãn kết quả
                    const labelData = createFloatingLabel(pointB, '∠' + angleText, 'angle');
                    labelData.relatedObjects = [...window.tempAngleLines];
                    
                    // Lưu vào báo cáo
                    measurements.push({{
                        type: 'angle',
                        value: angleDeg,
                        unit: '°',
                        points: [pointA.clone(), pointB.clone(), pointC.clone()],
                        labelData: labelData
                    }});
                    window.tempAngleLines = [];
                }}
                
                addMarker(point, markerColor, isVertex);
            }}
            // --- EXPORT PDF REPORT ---
            window.exportPDFReport = async function() {{
                const {{ jsPDF }} = window.jspdf;
                const pdf = new jsPDF('p', 'mm', 'a4');
                
                // Hide UI elements temporarily
                document.querySelector('.toolbar').style.display = 'none';
                document.querySelector('.settings-panel').style.display = 'none';
                document.querySelector('.nav-panel').style.display = 'none';
                document.querySelector('.export-panel').style.display = 'none';
                document.querySelector('.info-hud').style.display = 'none';
                
                const captureView = async (viewName) => {{
                    return new Promise((resolve) => {{
                        setView(viewName);
                        setTimeout(async () => {{
                            const canvas = await html2canvas(document.body, {{
                                backgroundColor: '#1a1a1a',
                                scale: 1
                            }});
                            resolve(canvas.toDataURL('image/jpeg', 0.8));
                        }}, 1000);
                    }});
                }};
                
                // Capture 3 views
                const frontImg = await captureView('front');
                const leftImg = await captureView('left');
                const rightImg = await captureView('right');
                
                // Restore UI
                document.querySelector('.toolbar').style.display = 'flex';
                document.querySelector('.nav-panel').style.display = 'block';
                document.querySelector('.export-panel').style.display = 'flex';
                
                // Build PDF
                const pageWidth = 210;
                const pageHeight = 297;
                const margin = 15;
                const imgWidth = (pageWidth - 3 * margin) / 2;
                const imgHeight = imgWidth * 0.75;
                
                // Header
                pdf.setFontSize(20);
                pdf.setTextColor(33, 150, 243);
                pdf.text('HIDU Surgical Planning Report', margin, margin + 10);
                
                pdf.setFontSize(10);
                pdf.setTextColor(100);
                const date = new Date().toLocaleDateString();
                pdf.text(`Date: ${{date}}`, margin, margin + 18);
                
                // Images
                let y = margin + 30;
                pdf.setFontSize(12);
                pdf.setTextColor(0);
                
                pdf.text('Front View', margin, y);
                pdf.addImage(frontImg, 'JPEG', margin, y + 5, imgWidth, imgHeight);
                
                pdf.text('Left Profile', pageWidth - margin - imgWidth, y);
                pdf.addImage(leftImg, 'JPEG', pageWidth - margin - imgWidth, y + 5, imgWidth, imgHeight);
                
                y += imgHeight + 15;
                pdf.text('Right Profile', margin, y);
                pdf.addImage(rightImg, 'JPEG', margin, y + 5, imgWidth, imgHeight);
                
                // Measurements Table
                y += imgHeight + 20;
                if(measurements.length > 0) {{
                    pdf.setFontSize(14);
                    pdf.setTextColor(33, 150, 243);
                    pdf.text('Measurements', margin, y);
                    y += 8;
                    
                    pdf.setFontSize(10);
                    pdf.setTextColor(0);
                    
                    // Group by type
                    const directDistances = measurements.filter(m => m.type === 'direct-distance' || m.mode === 'direct');
                    const surfaceDistances = measurements.filter(m => (m.type === 'distance' && m.mode !== 'direct') || m.mode === 'surface');
                    const angles = measurements.filter(m => m.type === 'angle');
                    const areas = measurements.filter(m => m.type === 'area');
                    
                    if(directDistances.length > 0) {{
                        pdf.setTextColor(6, 182, 212);
                        pdf.text('Direct Distances (Shortest 3D):', margin + 2, y);
                        y += 5;
                        pdf.setTextColor(0);
                        directDistances.forEach((m, i) => {{
                            const val = m.directValue || m.value;
                            const text = `  • #${{i + 1}}: ${{val.toFixed(2)}} mm`;
                            pdf.text(text, margin + 5, y);
                            y += 5;
                        }});
                        y += 2;
                    }}
                    
                    if(surfaceDistances.length > 0) {{
                        pdf.setTextColor(16, 185, 129);
                        pdf.text('Surface Distances (Contour):', margin + 2, y);
                        y += 5;
                        pdf.setTextColor(0);
                        surfaceDistances.forEach((m, i) => {{
                            const sVal = m.surfaceValue || m.value;
                            const dVal = m.directValue || 0;
                            const diff = sVal - dVal;
                            const diffText = (dVal > 0 && diff > 0.01) ? ` (Δ: +${{diff.toFixed(2)}} mm)` : '';
                            const text = `  • #${{i + 1}}: ${{sVal.toFixed(2)}} mm${{diffText}}`;
                            pdf.text(text, margin + 5, y);
                            y += 5;
                        }});
                        y += 2;
                    }}
                    
                    if(angles.length > 0) {{
                        pdf.setTextColor(255, 152, 0);
                        pdf.text('Angles:', margin + 2, y);
                        y += 5;
                        pdf.setTextColor(0);
                        angles.forEach((m, i) => {{
                            const text = `  • ${{m.value.toFixed(1)}}°`;
                            pdf.text(text, margin + 5, y);
                            y += 5;
                        }});
                        y += 2;
                    }}
                    
                    if(areas.length > 0) {{
                        pdf.setTextColor(156, 39, 176);
                        pdf.text('Skin Flap Areas:', margin + 2, y);
                        y += 5;
                        pdf.setTextColor(0);
                        areas.forEach((m, i) => {{
                            const text = `  • ${{m.value.toFixed(1)}} mm² (Flap ${{i + 1}})`;
                            pdf.text(text, margin + 5, y);
                            y += 5;
                        }});
                    }}
                }}
                
                // Annotations
                if(annotations.length > 0) {{
                    y += 5;
                    pdf.setFontSize(14);
                    pdf.setTextColor(33, 150, 243);
                    pdf.text('Annotations', margin, y);
                    y += 8;
                    
                    pdf.setFontSize(10);
                    pdf.setTextColor(0);
                    
                    annotations.forEach((a, i) => {{
                        const input = a.label.querySelector('.annotation-input');
                        const note = input ? input.value || '(No note)' : '(No note)';
                        pdf.text(`${{i + 1}}. ${{note}}`, margin + 5, y);
                        y += 6;
                    }});
                }}
                
                // Footer
                pdf.setFontSize(8);
                pdf.setTextColor(150);
                pdf.text('Generated by HIDU Surgical Planning Studio', margin, pageHeight - 10);
                
                // Save
                pdf.save(`surgical-plan-${{date.split('/').join('-')}}.pdf`);
                
                alert('PDF exported successfully!');
            }};
            
            // --- SAVE PROJECT ---
            window.saveProject = function() {{
                const tm = getTargetMesh();
                const isMeshModified = !!(window.meshGeometryModified || (tm && tm.userData && tm.userData.isCropped));
                
                // Get lighting and surface smoothing settings
                const brightEl = document.getElementById('light-brightness');
                const contrastEl = document.getElementById('light-contrast');
                const shininessEl = document.getElementById('light-shininess');
                const smoothEl = document.getElementById('light-smooth');
                
                const sEl = document.getElementById('color-saturation');
                const expEl = document.getElementById('color-exposure');
                const cEl = document.getElementById('color-contrast');
                const wEl = document.getElementById('color-warmth');
                const tEl = document.getElementById('color-tint');

                const lightingSettings = {{
                    brightness: brightEl ? (parseFloat(brightEl.value) || 1.0) : 1.0,
                    contrast: contrastEl ? (parseFloat(contrastEl.value) || 1.0) : 1.0,
                    shininess: shininessEl ? (parseFloat(shininessEl.value) || 0.0) : 0.0,
                    smoothShading: smoothEl ? !!smoothEl.checked : true,
                    lightPreset: typeof currentLightPreset !== 'undefined' ? currentLightPreset : 'daylight',
                    renderMode: typeof currentRenderMode !== 'undefined' ? currentRenderMode : 'texture',
                    colorTuning: {{
                        saturation: sEl ? (parseFloat(sEl.value) || 1.0) : 1.0,
                        exposure: expEl ? (parseFloat(expEl.value) || 1.0) : 1.0,
                        contrast: cEl ? (parseFloat(cEl.value) || 1.0) : 1.0,
                        warmth: wEl ? (parseFloat(wEl.value) || 0.0) : 0.0,
                        tint: tEl ? (parseFloat(tEl.value) || 0.0) : 0.0
                    }}
                }};
                const projectData = {{
                    version: '2.0',
                    date: new Date().toISOString(),
                    scaleFactor: SCALE_FACTOR,
                    drawnObjects: [],
                    annotations: [],
                    measurements: measurements,
                    lightingSettings: lightingSettings,
                    cropSettings: {{
                        bounds: (typeof cropBounds !== 'undefined' && cropBounds) ? Object.assign({{}}, cropBounds) : null,
                        invert: typeof cropInvert !== 'undefined' ? !!cropInvert : false,
                        isCropped: isMeshModified
                    }},
                    meshData: null,
                    textureBase64: null,
                    textureModified: !!window.textureModified
                }};
                
                // Serialize 3D Mesh Geometry (if mesh exists)
                if (tm && tm.geometry && tm.geometry.attributes && tm.geometry.attributes.position) {{
                    const geom = tm.geometry;
                    const pos = geom.attributes.position;
                    const norm = geom.attributes.normal;
                    const uvs = geom.attributes.uv;
                    const cols = geom.attributes.color;
                    if (pos && pos.count > 0) {{
                        const posArr = [];
                        for (let i = 0; i < pos.array.length; i++) {{
                            posArr.push(Number(pos.array[i].toFixed(3)));
                        }}
                        let normArr = null;
                        if (norm && norm.array) {{
                            normArr = [];
                            for (let i = 0; i < norm.array.length; i++) {{
                                normArr.push(Number(norm.array[i].toFixed(3)));
                            }}
                        }}
                        let uvArr = null;
                        if (uvs && uvs.array) {{
                            uvArr = [];
                            for (let i = 0; i < uvs.array.length; i++) {{
                                uvArr.push(Number(uvs.array[i].toFixed(4)));
                            }}
                        }}
                        let colArr = null;
                        if (cols && cols.array) {{
                            colArr = [];
                            for (let i = 0; i < cols.array.length; i++) {{
                                colArr.push(Number(cols.array[i].toFixed(3)));
                            }}
                        }}
                        projectData.meshData = {{
                            isCropped: isMeshModified,
                            vertexCount: pos.count,
                            triangleCount: pos.count / 3,
                            positions: posArr,
                            normals: normArr,
                            uvs: uvArr,
                            colors: colArr,
                            objText: window.generateCurrentMeshOBJText ? window.generateCurrentMeshOBJText() : null
                        }};
                    }}
                }}
                // Serialize Texture (Photoshop spot healed, ArUco removed, skin smoothed)
                try {{
                    if (!window.healCanvas && typeof window.ensureHealCanvas === 'function') {{
                        window.ensureHealCanvas();
                    }}
                    if (window.healCanvas) {{
                        projectData.textureBase64 = window.healCanvas.toDataURL('image/jpeg', 0.92);
                    }}
                }} catch (texErr) {{
                    console.warn("Could not serialize texture canvas:", texErr);
                }}
                // Serialize drawn objects
                drawnObjects.forEach(obj => {{
                    if(obj.geometry && obj.geometry.attributes && obj.geometry.attributes.position) {{
                        const positions = Array.from(obj.geometry.attributes.position.array);
                        projectData.drawnObjects.push({{
                            type: obj.geometry.type,
                            positions: positions,
                            color: obj.material.color.getHex(),
                            opacity: obj.material.opacity
                        }});
                    }}
                }});
                
                // Serialize annotations
                annotations.forEach(a => {{
                    const input = a.label.querySelector('.annotation-input');
                    projectData.annotations.push({{
                        id: a.id,
                        point3D: {{x: a.point3D.x, y: a.point3D.y, z: a.point3D.z}},
                        offsetX: a.offsetX,
                        offsetY: a.offsetY,
                        text: input ? input.value : '',
                        color: a.marker.material.color.getHex()
                    }});
                }});
                
                // Tự động đồng nhất sang tất cả các Tab trong Streamlit (chỉ cập nhật đồng bộ, không tải file .json)
                if (typeof window.syncProjectToAllTabs === 'function') {{
                    window.syncProjectToAllTabs(projectData);
                }}
                const hud = document.getElementById('info-hud');
                if (hud) {{
                    hud.innerText = "✨ Đã đồng bộ & cập nhật mô hình sang tất cả các Tab!";
                    hud.classList.add('visible');
                    setTimeout(() => {{ hud.classList.remove('visible'); }}, 3000);
                }}
            }};
            
            // --- LOAD PROJECT ---
            window.loadProject = function(event) {{
                const file = event.target.files[0];
                if(!file) return;
                
                const reader = new FileReader();
                reader.onload = function(e) {{
                    try {{
                        const projectData = JSON.parse(e.target.result);
                        
                        // Clear current scene markings and drawings
                        clearAll();
                        
                        // 1. Restore Lighting & Skin Smoothing Settings
                        if (projectData.lightingSettings) {{
                            const ls = projectData.lightingSettings;
                            const bEl = document.getElementById('light-brightness');
                            const cEl = document.getElementById('light-contrast');
                            const sEl = document.getElementById('light-shininess');
                            const smEl = document.getElementById('light-smooth');
                            if (bEl && ls.brightness !== undefined) bEl.value = ls.brightness;
                            if (cEl && ls.contrast !== undefined) cEl.value = ls.contrast;
                            if (sEl && ls.shininess !== undefined) sEl.value = ls.shininess;
                            if (smEl && ls.smoothShading !== undefined) smEl.checked = ls.smoothShading;
                            
                            if (typeof window.updateLightingSettings === 'function') {{
                                window.updateLightingSettings();
                            }}
                            if (ls.lightPreset && typeof window.setLightPreset === 'function') {{
                                window.setLightPreset(ls.lightPreset);
                            }}
                            if (ls.renderMode && typeof window.setRenderMode === 'function') {{
                                window.setRenderMode(ls.renderMode);
                            }}
                            if (typeof window.toggleSurfaceSmoothing === 'function') {{
                                window.toggleSurfaceSmoothing();
                            }}
                            if (ls.colorTuning && typeof window.applyTextureColorTuning === 'function') {{
                                const ct = ls.colorTuning;
                                const sEl = document.getElementById('color-saturation');
                                const expEl = document.getElementById('color-exposure');
                                const ccEl = document.getElementById('color-contrast');
                                const wEl = document.getElementById('color-warmth');
                                const tEl = document.getElementById('color-tint');
                                if (sEl && ct.saturation !== undefined) sEl.value = ct.saturation;
                                if (expEl && ct.exposure !== undefined) expEl.value = ct.exposure;
                                if (ccEl && ct.contrast !== undefined) ccEl.value = ct.contrast;
                                if (wEl && ct.warmth !== undefined) wEl.value = ct.warmth;
                                if (tEl && ct.tint !== undefined) tEl.value = ct.tint;
                                window.applyTextureColorTuning();
                            }}
                        }}
                        // 2. Restore 3D Mesh Geometry (Cropped / Welded / Smoothed)
                        const tm = getTargetMesh();
                        if (projectData.meshData && projectData.meshData.positions && tm) {{
                            const md = projectData.meshData;
                            const positions = new Float32Array(md.positions);
                            const newGeom = new THREE.BufferGeometry();
                            newGeom.setAttribute('position', new THREE.BufferAttribute(positions, 3));
                            
                            if (md.normals && md.normals.length === positions.length) {{
                                newGeom.setAttribute('normal', new THREE.BufferAttribute(new Float32Array(md.normals), 3));
                            }} else {{
                                newGeom.computeVertexNormals();
                            }}
                            
                            if (md.uvs && md.uvs.length === (positions.length / 3) * 2) {{
                                newGeom.setAttribute('uv', new THREE.BufferAttribute(new Float32Array(md.uvs), 2));
                            }}
                            
                            if (md.colors && md.colors.length === positions.length) {{
                                newGeom.setAttribute('color', new THREE.BufferAttribute(new Float32Array(md.colors), 3));
                            }}
                            newGeom.computeBoundingBox();
                            if (typeof clearCropClipping === 'function') {{
                                clearCropClipping();
                            }}
                            if (tm.geometry) tm.geometry.dispose();
                            tm.geometry = newGeom;
                            if (tm.material) tm.material.needsUpdate = true;
                            if (md.isCropped) {{
                                tm.userData.isCropped = true;
                                window.meshGeometryModified = true;
                            }}
                            // Update bounding box and crop controls
                            if (typeof calculateOrigBBox === 'function') calculateOrigBBox();
                            if (typeof setupSliderRanges === 'function') setupSliderRanges();
                            if (projectData.cropSettings && projectData.cropSettings.bounds && typeof cropBounds !== 'undefined') {{
                                Object.assign(cropBounds, projectData.cropSettings.bounds);
                                if (typeof updateCropClipping === 'function') updateCropClipping();
                            }}
                        }}
                        // 3. Restore Healed / Spot-Removed Texture Canvas (Xóa tem ArUco / Làm mịn)
                        if (projectData.textureBase64) {{
                            const texImg = new Image();
                            texImg.onload = function() {{
                                try {{
                                    const w = texImg.naturalWidth || texImg.width || 1024;
                                    const h = texImg.naturalHeight || texImg.height || 1024;
                                    let canvas = window.healCanvas;
                                    if (!canvas) {{
                                        canvas = document.createElement('canvas');
                                        window.healCanvas = canvas;
                                    }}
                                    canvas.width = w;
                                    canvas.height = h;
                                    const ctx = canvas.getContext('2d', {{ willReadFrequently: true }});
                                    ctx.drawImage(texImg, 0, 0);
                                    window.healCtx = ctx;
                                    const canvasTex = new THREE.CanvasTexture(canvas);
                                    canvasTex.encoding = THREE.sRGBEncoding;
                                    canvasTex.wrapS = THREE.ClampToEdgeWrapping;
                                    canvasTex.wrapT = THREE.ClampToEdgeWrapping;
                                    canvasTex.needsUpdate = true;
                                    window.loadedFaceTexture = canvasTex;
                                    if (typeof loadedFaceTexture !== 'undefined') {{
                                        loadedFaceTexture = canvasTex;
                                    }}
                                    if (typeof targetObject !== 'undefined' && targetObject) {{
                                        targetObject.traverse((c) => {{
                                            if (c.isMesh && c.material) {{
                                                c.material.map = canvasTex;
                                                if (c.material.userData) c.material.userData.originalMap = canvasTex;
                                                c.material.needsUpdate = true;
                                            }}
                                        }});
                                    }}
                                    window.textureModified = !!projectData.textureModified;
                                    if (typeof renderer !== 'undefined' && renderer && typeof scene !== 'undefined' && scene && typeof camera !== 'undefined' && camera) {{
                                        renderer.render(scene, camera);
                                    }}
                                }} catch(imgErr) {{
                                    console.warn("Error applying restored texture:", imgErr);
                                }}
                            }};
                            texImg.src = projectData.textureBase64;
                        }}
                        // 4. Restore drawn objects
                        if (projectData.drawnObjects && Array.isArray(projectData.drawnObjects)) {{
                            projectData.drawnObjects.forEach(objData => {{
                                const positions = new Float32Array(objData.positions);
                                const geometry = new THREE.BufferGeometry();
                                geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
                                
                                const material = new THREE.MeshBasicMaterial({{
                                    color: objData.color,
                                    transparent: true,
                                    opacity: objData.opacity,
                                    depthTest: false
                                }});
                                
                                let mesh;
                                if(objData.type === 'TubeGeometry') {{
                                    mesh = new THREE.Mesh(geometry, material);
                                }} else {{
                                    mesh = new THREE.Line(geometry, material);
                                }}
                                
                                mesh.renderOrder = 999;
                                scene.add(mesh);
                                drawnObjects.push(mesh);
                            }});
                        }}
                        
                        // 5. Restore annotations
                        if (projectData.annotations && Array.isArray(projectData.annotations)) {{
                            projectData.annotations.forEach(aData => {{
                                const point3D = new THREE.Vector3(aData.point3D.x, aData.point3D.y, aData.point3D.z);
                                
                                // Create marker
                                const markerGeo = new THREE.SphereGeometry(currentZoom * 0.003, 16, 16);
                                const markerMat = new THREE.MeshBasicMaterial({{ color: aData.color, depthTest: false }});
                                const marker = new THREE.Mesh(markerGeo, markerMat);
                                marker.position.copy(point3D);
                                marker.renderOrder = 1001;
                                scene.add(marker);
                                
                                // Create label
                                const label = document.createElement('div');
                                label.className = 'annotation-label';
                                label.style.background = '#' + aData.color.toString(16).padStart(6, '0');
                                
                                label.innerHTML = `
                                    <div class="annotation-header" onmousedown="startDragAnnotation(event, ${{aData.id}})">
                                        <div style="display:flex; align-items:center;">
                                            <span class="annotation-number" style="background:#${{aData.color.toString(16).padStart(6, '0')}}; color:#fff;">${{aData.id}}</span>
                                            <span style="font-size:11px;">Note #${{aData.id}}</span>
                                        </div>
                                        <i class="material-icons" style="font-size:14px; opacity:0.7;">open_with</i>
                                    </div>
                                    <div class="annotation-body">
                                        <input type="text" 
                                            class="annotation-input" 
                                            placeholder="Enter note..."
                                            value="${{aData.text}}"
                                            onkeydown="event.stopPropagation()"
                                            onmousedown="event.stopPropagation()">
                                    </div>
                                `;
                                
                                document.body.appendChild(label);
                                
                                const annotation = {{
                                    id: aData.id,
                                    point3D: point3D,
                                    marker: marker,
                                    label: label,
                                    offsetX: aData.offsetX,
                                    offsetY: aData.offsetY
                                }};
                                
                                annotations.push(annotation);
                                drawnObjects.push(marker);
                                
                                if(aData.id >= annotationCounter) {{
                                    annotationCounter = aData.id + 1;
                                }}
                                
                                function updatePos() {{
                                    if(!label.parentElement) return;
                                    const pos = toScreenPosition(point3D);
                                    label.style.left = (pos.x + annotation.offsetX) + 'px';
                                    label.style.top = (pos.y + annotation.offsetY) + 'px';
                                    requestAnimationFrame(updatePos);
                                }}
                                updatePos();
                            }});
                        }}
                        
                        // 6. Restore measurements
                        if(projectData.measurements) {{
                            measurements = projectData.measurements;
                        }}
                        
                        if (typeof renderer !== 'undefined' && renderer && typeof scene !== 'undefined' && scene && typeof camera !== 'undefined' && camera) {{
                            renderer.render(scene, camera);
                        }}
                        // Tự động đồng nhất sang tất cả các Tab khi nạp Project
                        if (typeof window.syncProjectToAllTabs === 'function') {{
                            window.syncProjectToAllTabs(projectData);
                        }}
                        alert('✨ Đã nạp Project thành công! Đã phục hồi và đồng nhất mô hình 3D (Cắt gọt / Làm mịn), vân da (Xóa tem ArUco) sang tất cả các Tab.');
                    }} catch(error) {{
                        alert('Error loading project: ' + error.message);
                    }}
                }};
                reader.readAsText(file);
            }};
            
            // --- AUTOMATIC SYNCHRONIZATION TO ALL STREAMLIT TABS ---
            window.syncProjectToAllTabs = function(projectData) {{
                if (!projectData) return;
                const port = typeof SYNC_SERVER_PORT !== 'undefined' ? SYNC_SERVER_PORT : 28501;
                fetch('http://127.0.0.1:' + port + '/sync_project', {{
                    method: 'POST',
                    headers: {{ 'Content-Type': 'application/json' }},
                    body: JSON.stringify(projectData)
                }})
                .then(res => res.json())
                .then(data => {{
                    console.log('Project synchronized to Python bridge:', data);
                    // Trigger Streamlit to rerun via the sync trigger button in parent window
                    try {{
                        const pDoc = window.parent ? window.parent.document : null;
                        if (pDoc) {{
                            const container = pDoc.getElementById('studio-sync-trigger-container');
                            const syncBtn = container ? container.querySelector('button') : null;
                            if (syncBtn) {{
                                syncBtn.click();
                                return;
                            }}
                        }}
                    }} catch(e) {{
                        console.warn('Could not auto-click sync button in parent:', e);
                    }}
                    // Fallback postMessage to parent
                    if (window.parent) {{
                        window.parent.postMessage({{ type: 'ARUCO_STUDIO_PROJECT_SAVED', timestamp: Date.now() }}, '*');
                    }}
                }})
                .catch(err => {{
                    console.warn('Sync bridge fetch error:', err);
                }});
            }};
            
            // --- UTILITIES ---
            window.undo = function() {{
                if (drawnObjects.length > 0) {{
                    const obj = drawnObjects.pop();
                    scene.remove(obj);
                    if(obj.geometry) obj.geometry.dispose();
                    if(obj.material) obj.material.dispose();
                    if(obj.children && obj.children.length > 0) {{
                        obj.children.forEach(c => {{
                            if(c.geometry) c.geometry.dispose();
                            if(c.material) c.material.dispose();
                        }});
                    }}
                    
                    const annotation = annotations.find(a => a.marker === obj);
                    if(annotation) {{
                        annotation.label.remove();
                        annotations = annotations.filter(a => a !== annotation);
                    }}
                    
                    const measIdx = measurements.findIndex(m => m.labelData && m.labelData.relatedObjects && m.labelData.relatedObjects.includes(obj));
                    if(measIdx >= 0) {{
                        const meas = measurements[measIdx];
                        if (meas.labelData && meas.labelData.element && meas.labelData.element.parentElement) {{
                            meas.labelData.element.remove();
                            floatingLabels = floatingLabels.filter(fl => fl !== meas.labelData);
                        }}
                        measurements.splice(measIdx, 1);
                    }}
                }}
            }}
            window.clearAll = function() {{
                if(confirm('Clear all surgical markings and annotations?')) {{
                    while(drawnObjects.length > 0) undo();
                    resetTemp();
                    annotationCounter = 1;
                    measurements = [];
                    
                    // Remove floating labels
                    floatingLabels.forEach(l => {{
                        if(l.element && l.element.parentElement) {{
                            l.element.remove();
                        }}
                    }});
                    floatingLabels = [];
                }}
            }}
            function resetTemp() {{
                tempMeshes.forEach(m => {{
                    scene.remove(m);
                    if(m.geometry) m.geometry.dispose();
                    if(m.material) m.material.dispose();
                }});
                tempMeshes = [];
                
                measurePoints = [];
                measureMarkers.forEach(m => scene.remove(m));
                measureMarkers = [];
                drawPoints = [];
                isDrawing = false;
                isErasing = false;
                
                if(eraserCursor) {{
                    eraserCursor.visible = false;
                }}
                document.getElementById('eraser-size-row').style.display = 'none';
            }}
            // --- VIEW CONTROLS ---
            window.setView = function(v) {{
                const d = currentZoom * 0.8;
                const views = {{
                    'front': {{p: {{x:0, y:0, z:d}}, u: {{x:0, y:1, z:0}}}},
                    'left': {{p: {{x:-d, y:0, z:0}}, u: {{x:0, y:1, z:0}}}},
                    'right': {{p: {{x:d, y:0, z:0}}, u: {{x:0, y:1, z:0}}}},
                    'top': {{p: {{x:0, y:d, z:0}}, u: {{x:0, y:0, z:-1}}}},
                    'bottom': {{p: {{x:0, y:-d, z:0}}, u: {{x:0, y:0, z:1}}}}
                }};
                
                const target = views[v];
                if(!target) return;
                
                new TWEEN.Tween(controls.target)
                    .to({{x:0, y:0, z:0}}, 600)
                    .easing(TWEEN.Easing.Cubic.InOut)
                    .start();
                    
                new TWEEN.Tween(camera.position)
                    .to(target.p, 800)
                    .easing(TWEEN.Easing.Cubic.InOut)
                    .onUpdate(() => {{
                        camera.up.copy(target.u);
                    }})
                    .start();
            }}
            window.rotateCamera = function(direction) {{
                const rotateAmount = Math.PI / 8;
                const currentPos = camera.position.clone();
                const target = controls.target.clone();
                
                let newPos = currentPos.clone().sub(target);
                
                if(direction === 'left') {{
                    const axis = new THREE.Vector3(0, 1, 0);
                    newPos.applyAxisAngle(axis, rotateAmount);
                }}
                else if(direction === 'right') {{
                    const axis = new THREE.Vector3(0, 1, 0);
                    newPos.applyAxisAngle(axis, -rotateAmount);
                }}
                else if(direction === 'up') {{
                    const axis = new THREE.Vector3(1, 0, 0);
                    newPos.applyAxisAngle(axis, rotateAmount);
                }}
                else if(direction === 'down') {{
                    const axis = new THREE.Vector3(1, 0, 0);
                    newPos.applyAxisAngle(axis, -rotateAmount);
                }}
                
                newPos.add(target);
                
                new TWEEN.Tween(camera.position)
                    .to({{x: newPos.x, y: newPos.y, z: newPos.z}}, 400)
                    .easing(TWEEN.Easing.Cubic.Out)
                    .start();
            }}
            window.flipModel = function(axis) {{
                if (!targetObject) return;
                if (axis === 'vertical') {{
                    targetObject.rotation.z += Math.PI;
                }} else if (axis === 'horizontal') {{
                    targetObject.rotation.y += Math.PI;
                }}
                renderer.render(scene, camera);
            }};
            // --- SCREENSHOT FUNCTION (COPY TO CLIPBOARD - PYTHON F-STRING FORMAT) ---
            window.captureScreenshot = async function() {{
                // 1. Ẩn tạm giao diện để ảnh sạch đẹp
                const toolbar = document.querySelector('.toolbar');
                const settings = document.querySelector('.settings-panel');
                const nav = document.querySelector('.nav-panel');
                const exportPanel = document.querySelector('.export-panel');
                const hud = document.getElementById('info-hud');
                const measureBox = document.getElementById('measure-box');
                // Lưu trạng thái cũ
                const origToolbarDisplay = toolbar.style.display;
                const origSettingsDisplay = settings.style.display;
                const origNavDisplay = nav.style.display;
                const origExportDisplay = exportPanel.style.display;
                const origHudDisplay = hud.style.display;
                const origMeasureDisplay = measureBox ? measureBox.style.display : 'none';
                // Ẩn đi
                toolbar.style.display = 'none';
                settings.style.display = 'none';
                nav.style.display = 'none';
                exportPanel.style.display = 'none';
                hud.style.display = 'none';
                if(measureBox) measureBox.style.display = 'none';
                try {{
                    // 2. Chụp màn hình
                    const canvas = await html2canvas(document.body, {{
                        backgroundColor: '#1a1a1a', // Màu nền khớp theme
                        scale: window.devicePixelRatio, // Độ nét cao
                        logging: false,
                        useCORS: true
                    }});
                    // 3. Xử lý Copy vào Clipboard
                    canvas.toBlob(async (blob) => {{
                        try {{
                            // Yêu cầu HTTPS hoặc Localhost mới chạy được lệnh này
                            if (navigator.clipboard && navigator.clipboard.write) {{
                                const item = new ClipboardItem({{ "image/png": blob }});
                                await navigator.clipboard.write([item]);
                                
                                // --- HIỆU ỨNG THÔNG BÁO "COPIED" ---
                                const noti = document.createElement('div');
                                noti.innerHTML = '<i class="material-icons" style="font-size:30px; vertical-align:middle; margin-right:10px;">check_circle</i> COPIED TO CLIPBOARD!';
                                noti.style.position = 'fixed';
                                noti.style.top = '50%';
                                noti.style.left = '50%';
                                noti.style.transform = 'translate(-50%, -50%)';
                                noti.style.background = 'rgba(33, 150, 243, 0.9)';
                                noti.style.color = 'white';
                                noti.style.padding = '20px 40px';
                                noti.style.borderRadius = '50px';
                                noti.style.zIndex = '10000';
                                noti.style.fontSize = '18px';
                                noti.style.fontWeight = '600';
                                noti.style.boxShadow = '0 10px 30px rgba(0,0,0,0.5)';
                                noti.style.display = 'flex';
                                noti.style.alignItems = 'center';
                                noti.style.backdropFilter = 'blur(5px)';
                                
                                document.body.appendChild(noti);
                                
                                // Tự biến mất sau 1.5 giây
                                setTimeout(() => {{
                                    noti.style.transition = 'opacity 0.5s';
                                    noti.style.opacity = '0';
                                    setTimeout(() => noti.remove(), 500);
                                }}, 1500);
                                
                            }} else {{
                                throw new Error("Clipboard API unavailable");
                            }}
                        }} catch (err) {{
                            console.warn("Clipboard failed, downloading file instead:", err);
                            // FALLBACK: Nếu không copy được (do lỗi trình duyệt), tự động tải file về
                            const link = document.createElement('a');
                            const timestamp = new Date().toISOString().replace(/[:.]/g, '-').slice(0, 19);
                            link.download = `hidu-screenshot-${{timestamp}}.png`;
                            link.href = canvas.toDataURL('image/png');
                            link.click();
                            alert("Đã lưu ảnh về máy (Trình duyệt chưa hỗ trợ Copy tự động).");
                        }}
                    }}, 'image/png');
                    
                }} catch (err) {{
                    console.error("Screenshot error:", err);
                    alert("Lỗi chụp màn hình: " + err.message);
                }} finally {{
                    // 4. Khôi phục giao diện cũ
                    toolbar.style.display = origToolbarDisplay;
                    settings.style.display = origSettingsDisplay;
                    nav.style.display = origNavDisplay;
                    exportPanel.style.display = origExportDisplay;
                    hud.style.display = origHudDisplay;
                    if(measureBox) measureBox.style.display = origMeasureDisplay;
                }}
            }}
            init();

            // =========================================================================
            // LIVE CONSULTATION ENGINE (1-LINK REAL-TIME EDITOR & READ-ONLY VIEWER)
            // =========================================================================
            /*__LIVE_VIEWER_CONFIG_PLACEHOLDER__*/
            (function initLiveConsultation() {{
                const liveCfg = window.LIVE_VIEWER_CONFIG || null;
                const syncPort = typeof SYNC_SERVER_PORT !== 'undefined' ? SYNC_SERVER_PORT : 28501;
                const localApiBase = 'http://127.0.0.1:' + syncPort;
                window.liveFollowCamera = true;
                window.viewerSketchMode = false;
                const origSelectToolFn = window.selectTool;

                // --- BỘ ĐÓNG GÓI DỮ LIỆU CHUNG CHO CẢ CHỦ TRÌ & NGƯỜI XEM PHÁC THẢO ---
                function serializeDrawnObjects() {{
                    const out = [];
                    drawnObjects.forEach(rootObj => {{
                        if (!rootObj || typeof rootObj.traverse !== 'function') return;
                        if (annotations.some(a => a.marker === rootObj)) return;
                        rootObj.traverse(obj => {{
                            if (annotations.some(a => a.marker === obj)) return;
                            if (obj.geometry && obj.geometry.attributes && obj.geometry.attributes.position) {{
                                const posArr = obj.geometry.attributes.position.array;
                                const normAttr = obj.geometry.attributes.normal;
                                const idxAttr = obj.geometry.index;
                                out.push({{
                                    type: obj.geometry.type,
                                    isMesh: !!obj.isMesh,
                                    positions: Array.from(posArr).map(v => Number(v.toFixed(3))),
                                    normals: normAttr ? Array.from(normAttr.array).map(v => Number(v.toFixed(3))) : null,
                                    indices: idxAttr ? Array.from(idxAttr.array) : null,
                                    posOffset: [Number(obj.position.x.toFixed(3)), Number(obj.position.y.toFixed(3)), Number(obj.position.z.toFixed(3))],
                                    quat: [Number(obj.quaternion.x.toFixed(4)), Number(obj.quaternion.y.toFixed(4)), Number(obj.quaternion.z.toFixed(4)), Number(obj.quaternion.w.toFixed(4))],
                                    scale: [Number(obj.scale.x.toFixed(3)), Number(obj.scale.y.toFixed(3)), Number(obj.scale.z.toFixed(3))],
                                    depthTest: obj.material ? (obj.material.depthTest !== false) : true,
                                    color: obj.material && obj.material.color ? obj.material.color.getHex() : 0xff3b30,
                                    opacity: obj.material ? obj.material.opacity : 0.95
                                }});
                            }}
                        }});
                    }});
                    return out;
                }}

                function serializeAnnotations() {{
                    return annotations.map(a => {{
                        const input = a.label ? a.label.querySelector('.annotation-input') : null;
                        return {{
                            id: a.id,
                            point3D: {{ x: a.point3D.x, y: a.point3D.y, z: a.point3D.z }},
                            offsetX: a.offsetX,
                            offsetY: a.offsetY,
                            text: input ? input.value : '',
                            color: a.marker && a.marker.material ? a.marker.material.color.getHex() : 0x38bdf8
                        }};
                    }});
                }}

                function serializeFloatingLabels() {{
                    if (typeof floatingLabels === 'undefined' || !Array.isArray(floatingLabels)) return [];
                    return floatingLabels.map(fl => ({{
                        point3D: {{ x: fl.point3D.x, y: fl.point3D.y, z: fl.point3D.z }},
                        text: fl.text || '',
                        subtext: fl.subtext || null,
                        type: fl.type || 'distance',
                        offsetX: fl.offsetX || 0,
                        offsetY: fl.offsetY !== undefined ? fl.offsetY : -30
                    }}));
                }}

                function serializeMeasureBox() {{
                    const mBox = document.getElementById('measure-box');
                    const dualEl = document.getElementById('dual-dist-panel');
                    const singleEl = document.getElementById('measure-value');
                    const lblEl = document.getElementById('measure-label');
                    const dirEl = document.getElementById('val-direct-dist');
                    const surfEl = document.getElementById('val-surface-dist');
                    const delEl = document.getElementById('val-delta-dist');
                    return {{
                        visible: !!(mBox && mBox.style.display !== 'none'),
                        dualVisible: !!(dualEl && dualEl.style.display !== 'none'),
                        singleVisible: !!(singleEl && singleEl.style.display !== 'none'),
                        labelTitle: lblEl ? lblEl.innerText : 'KẾT QUẢ ĐO ĐẠC 3D',
                        singleVal: singleEl ? singleEl.innerText : '',
                        directVal: dirEl ? dirEl.innerText : '0.00 mm',
                        surfaceVal: surfEl ? surfEl.innerText : '0.00 mm',
                        deltaVal: delEl ? delEl.innerText : '+0.00 mm',
                        scaleFactor: typeof SCALE_FACTOR !== 'undefined' ? SCALE_FACTOR : 1.0
                    }};
                }}

                function computeDrawSignature(dObjs, anns, fLabels, mBox) {{
                    let acc = dObjs.length + ':' + anns.length + ':' + fLabels.length;
                    if (dObjs.length > 0) {{
                        const last = dObjs[dObjs.length - 1];
                        const p = last.positions;
                        const p0 = p.length ? p[0] : 0;
                        const pEnd = p.length ? p[p.length - 1] : 0;
                        acc += ':' + p.length + ':' + last.color + ':' + p0 + ':' + pEnd;
                        if (last.posOffset) acc += '@' + last.posOffset.join(',');
                    }}
                    if (anns.length > 0) {{
                        acc += '|A:' + anns.map(a => a.id + ':' + (a.text || '') + ':' + Math.round(a.offsetX || 0) + ',' + Math.round(a.offsetY || 0)).join(';');
                    }}
                    if (fLabels.length > 0) {{
                        acc += '|F:' + fLabels.map(f => (f.text || '') + ':' + (f.subtext || '') + ':' + Math.round(f.offsetX || 0) + ',' + Math.round(f.offsetY || 0)).join(';');
                    }}
                    if (mBox) {{
                        acc += '|M:' + (mBox.visible ? 1 : 0) + ':' + (mBox.directVal || '') + ':' + (mBox.surfaceVal || '') + ':' + (mBox.singleVal || '');
                    }}
                    return acc;
                }}

                function buildCurrentDelta() {{
                    const dObjs = serializeDrawnObjects();
                    const anns = serializeAnnotations();
                    const fLabels = serializeFloatingLabels();
                    const mBox = serializeMeasureBox();
                    return {{
                        cameraPose: (camera && controls) ? {{
                            pos: [Number(camera.position.x.toFixed(2)), Number(camera.position.y.toFixed(2)), Number(camera.position.z.toFixed(2))],
                            target: [Number(controls.target.x.toFixed(2)), Number(controls.target.y.toFixed(2)), Number(controls.target.z.toFixed(2))]
                        }} : null,
                        drawnObjects: dObjs,
                        annotations: anns,
                        floatingLabels: fLabels,
                        measureBox: mBox,
                        drawSig: computeDrawSignature(dObjs, anns, fLabels, mBox),
                        lightingSettings: {{
                            lightPreset: typeof currentLightPreset !== 'undefined' ? currentLightPreset : 'daylight',
                            brightness: parseFloat((document.getElementById('light-brightness') || {{}}).value) || 1.0,
                            contrast: parseFloat((document.getElementById('light-contrast') || {{}}).value) || 1.0,
                            shininess: parseFloat((document.getElementById('light-shininess') || {{}}).value) || 0.0
                        }}
                    }};
                }}

                function updateViewerMeasureCard(mBoxData, fLabelsData, showCard) {{
                    let card = document.getElementById('viewer-live-measure-card');
                    const hasBox = !!(mBoxData && mBoxData.visible);
                    const hasFl = Array.isArray(fLabelsData) && fLabelsData.length > 0;
                    if (!showCard || (!hasBox && !hasFl)) {{
                        if (card) card.style.display = 'none';
                        return;
                    }}
                    if (!card) {{
                        card = document.createElement('div');
                        card.id = 'viewer-live-measure-card';
                        card.style.cssText = 'position:fixed;top:52px;right:8px;left:auto;z-index:9994;background:rgba(15,23,42,0.88);backdrop-filter:blur(12px);border:1px solid rgba(6,182,212,0.45);border-radius:10px;padding:7px 9px;color:#f8fafc;font-family:-apple-system,BlinkMacSystemFont,sans-serif;font-size:10.5px;box-shadow:0 6px 18px rgba(0,0,0,0.45);min-width:150px;max-width:205px;pointer-events:none;';
                        document.body.appendChild(card);
                    }}
                    card.style.display = 'block';
                    let html = '<div style="font-weight:700;color:#67e8f9;font-size:11px;letter-spacing:0.3px;margin-bottom:6px;border-bottom:1px solid rgba(148,163,184,0.2);padding-bottom:4px;">📐 ' + ((mBoxData && mBoxData.labelTitle) || 'KẾT QUẢ ĐO ĐẠC 3D') + '</div>';
                    if (hasBox && mBoxData.dualVisible) {{
                        html += '<div style="display:flex;justify-content:space-between;margin-bottom:3px;"><span style="color:#94a3b8;">📏 Thẳng ngắn nhất:</span><b style="color:#22d3ee;font-family:monospace;">' + (mBoxData.directVal || '0.00 mm') + '</b></div>';
                        html += '<div style="display:flex;justify-content:space-between;margin-bottom:3px;"><span style="color:#94a3b8;">〰️ Ôm sát bề mặt:</span><b style="color:#34d399;font-family:monospace;">' + (mBoxData.surfaceVal || '0.00 mm') + '</b></div>';
                        html += '<div style="display:flex;justify-content:space-between;"><span style="color:#94a3b8;">📈 Chênh lệch Δ:</span><b style="color:#fbbf24;font-family:monospace;">' + (mBoxData.deltaVal || '+0.00 mm') + '</b></div>';
                    }} else if (hasBox && mBoxData.singleVisible) {{
                        html += '<div style="font-size:15px;font-weight:700;color:#fde047;font-family:monospace;">' + (mBoxData.singleVal || '') + '</div>';
                    }}
                    if (hasFl) {{
                        html += '<div style="margin-top:6px;padding-top:5px;border-top:1px dashed rgba(148,163,184,0.25);font-size:11px;color:#cbd5e1;">';
                        fLabelsData.slice(-4).forEach((fl) => {{
                            html += '<div style="margin-top:2px;">• <b>' + (fl.text || '').replace(/</g, '&lt;') + '</b>' + (fl.subtext ? ' <span style="color:#94a3b8;font-size:10px;">(' + fl.subtext.replace(/</g, '&lt;') + ')</span>' : '') + '</div>';
                        }});
                        html += '</div>';
                    }}
                    card.innerHTML = html;
                }}

                function clearSceneMarkingsSilent() {{
                    while (drawnObjects.length > 0) {{
                        const obj = drawnObjects.pop();
                        if (scene) scene.remove(obj);
                        if (obj.geometry) obj.geometry.dispose();
                        if (obj.material) obj.material.dispose();
                        if (obj.children && obj.children.length > 0) {{
                            obj.children.forEach(c => {{
                                if (c.geometry) c.geometry.dispose();
                                if (c.material) c.material.dispose();
                            }});
                        }}
                    }}
                    annotations.forEach(a => {{
                        if (a.label && a.label.parentElement) a.label.remove();
                    }});
                    annotations = [];
                    if (typeof floatingLabels !== 'undefined' && Array.isArray(floatingLabels)) {{
                        floatingLabels.forEach(l => {{
                            if (l.element && l.element.parentElement) l.element.remove();
                        }});
                        floatingLabels = [];
                    }}
                    measurements = [];
                }}

                function applyLiveDelta(delta, forceDraw, restoreCamera) {{
                    if (!delta) return;
                    try {{
                        const isReadOnlyViewer = !!(liveCfg && liveCfg.isViewer && !window.viewerSketchMode);
                        if (((liveCfg && liveCfg.isViewer && window.liveFollowCamera) || restoreCamera) && delta.cameraPose && camera && controls) {{
                            const cp = delta.cameraPose;
                            if (Array.isArray(cp.pos) && cp.pos.length === 3) {{
                                camera.position.set(cp.pos[0], cp.pos[1], cp.pos[2]);
                            }}
                            if (Array.isArray(cp.target) && cp.target.length === 3) {{
                                controls.target.set(cp.target[0], cp.target[1], cp.target[2]);
                            }}
                            controls.update();
                        }}
                        if (delta.lightingSettings) {{
                            const lightSig = JSON.stringify(delta.lightingSettings);
                            if (lightSig !== window._lastAppliedLightSig) {{
                                window._lastAppliedLightSig = lightSig;
                                const ls = delta.lightingSettings;
                                if (ls.lightPreset && typeof applyLightPreset === 'function') {{
                                    applyLightPreset(ls.lightPreset);
                                }}
                                if (typeof applyLightingChanges === 'function') {{
                                    const bEl = document.getElementById('light-brightness');
                                    const cEl = document.getElementById('light-contrast');
                                    const sEl = document.getElementById('light-shininess');
                                    if (bEl && ls.brightness !== undefined) bEl.value = ls.brightness;
                                    if (cEl && ls.contrast !== undefined) cEl.value = ls.contrast;
                                    if (sEl && ls.shininess !== undefined) sEl.value = ls.shininess;
                                    applyLightingChanges();
                                }}
                            }}
                        }}
                        if (forceDraw || delta.drawSig !== window._lastAppliedDrawSig) {{
                            window._lastAppliedDrawSig = delta.drawSig;
                            clearSceneMarkingsSilent();

                            if (Array.isArray(delta.drawnObjects)) {{
                                delta.drawnObjects.forEach(objData => {{
                                    if (!objData || !Array.isArray(objData.positions) || objData.positions.length < 3) return;
                                    const positions = new Float32Array(objData.positions);
                                    const geometry = new THREE.BufferGeometry();
                                    geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
                                    if (Array.isArray(objData.normals) && objData.normals.length === objData.positions.length) {{
                                        geometry.setAttribute('normal', new THREE.BufferAttribute(new Float32Array(objData.normals), 3));
                                    }}
                                    if (Array.isArray(objData.indices) && objData.indices.length > 0) {{
                                        geometry.setIndex(objData.indices);
                                        if (!objData.normals) geometry.computeVertexNormals();
                                    }}
                                    const isMeshType = !!(objData.isMesh || objData.type === 'TubeGeometry' || objData.type === 'SphereGeometry' || objData.type === 'CylinderGeometry');
                                    const useDepthTest = (objData.depthTest !== undefined) ? !!objData.depthTest : true;
                                    const material = isMeshType
                                        ? new THREE.MeshBasicMaterial({{
                                            color: objData.color,
                                            transparent: true,
                                            opacity: objData.opacity !== undefined ? objData.opacity : 0.95,
                                            depthTest: useDepthTest,
                                            depthWrite: false,
                                            polygonOffset: true,
                                            polygonOffsetFactor: -1.5,
                                            polygonOffsetUnits: -3.0,
                                            side: THREE.DoubleSide
                                        }})
                                        : new THREE.LineBasicMaterial({{
                                            color: objData.color,
                                            transparent: true,
                                            opacity: objData.opacity !== undefined ? objData.opacity : 0.95,
                                            depthTest: useDepthTest,
                                            depthWrite: false
                                        }});
                                    const mesh = isMeshType
                                        ? new THREE.Mesh(geometry, material)
                                        : new THREE.Line(geometry, material);
                                    if (Array.isArray(objData.posOffset) && objData.posOffset.length === 3) {{
                                        mesh.position.set(objData.posOffset[0], objData.posOffset[1], objData.posOffset[2]);
                                    }}
                                    if (Array.isArray(objData.quat) && objData.quat.length === 4) {{
                                        mesh.quaternion.set(objData.quat[0], objData.quat[1], objData.quat[2], objData.quat[3]);
                                    }}
                                    if (Array.isArray(objData.scale) && objData.scale.length === 3) {{
                                        mesh.scale.set(objData.scale[0], objData.scale[1], objData.scale[2]);
                                    }}
                                    mesh.renderOrder = 999;
                                    scene.add(mesh);
                                    drawnObjects.push(mesh);
                                }});
                            }}

                            if (Array.isArray(delta.annotations)) {{
                                delta.annotations.forEach(aData => {{
                                    const point3D = new THREE.Vector3(aData.point3D.x, aData.point3D.y, aData.point3D.z);
                                    const markerGeo = new THREE.SphereGeometry(currentZoom * 0.003, 16, 16);
                                    const markerMat = new THREE.MeshBasicMaterial({{ color: aData.color, depthTest: false }});
                                    const marker = new THREE.Mesh(markerGeo, markerMat);
                                    marker.position.copy(point3D);
                                    marker.renderOrder = 1001;
                                    scene.add(marker);

                                    const label = document.createElement('div');
                                    label.className = 'annotation-label';
                                    label.style.background = '#' + aData.color.toString(16).padStart(6, '0');
                                    if (isReadOnlyViewer) label.style.pointerEvents = 'none';
                                    label.innerHTML = `
                                        <div class="annotation-header">
                                            <div style="display:flex; align-items:center;">
                                                <span class="annotation-number" style="background:#${{aData.color.toString(16).padStart(6, '0')}}; color:#fff;">${{aData.id}}</span>
                                                <span style="font-size:11px;">Ghi chú #${{aData.id}}</span>
                                            </div>
                                        </div>
                                        <div class="annotation-body">
                                            <input type="text" class="annotation-input" placeholder="..." readonly />
                                        </div>
                                    `;
                                    const annInputEl = label.querySelector('.annotation-input');
                                    if (annInputEl) {{
                                        annInputEl.value = aData.text || '';
                                        if (!isReadOnlyViewer) annInputEl.removeAttribute('readonly');
                                    }}
                                    document.body.appendChild(label);
                                    const ann = {{ id: aData.id, point3D: point3D, marker: marker, label: label, offsetX: aData.offsetX || 20, offsetY: aData.offsetY || -20 }};
                                    annotations.push(ann);
                                    drawnObjects.push(marker);
                                    function updatePos() {{
                                        if (!label.parentElement) return;
                                        const pos = toScreenPosition(point3D);
                                        label.style.left = (pos.x + ann.offsetX) + 'px';
                                        label.style.top = (pos.y + ann.offsetY) + 'px';
                                        requestAnimationFrame(updatePos);
                                    }}
                                    updatePos();
                                }});
                            }}

                            if (Array.isArray(delta.floatingLabels) && typeof createFloatingLabel === 'function') {{
                                delta.floatingLabels.forEach(flData => {{
                                    const pt = new THREE.Vector3(flData.point3D.x, flData.point3D.y, flData.point3D.z);
                                    const fl = createFloatingLabel(pt, flData.text, flData.type, flData.subtext);
                                    if (fl) {{
                                        fl.offsetX = flData.offsetX || 0;
                                        fl.offsetY = flData.offsetY !== undefined ? flData.offsetY : -30;
                                        if (isReadOnlyViewer && fl.element) {{
                                            const cBtn = fl.element.querySelector('.label-close-btn');
                                            if (cBtn) cBtn.style.display = 'none';
                                        }}
                                    }}
                                }});
                            }}

                            if (delta.measureBox) {{
                                const mb = delta.measureBox;
                                const mBoxEl = document.getElementById('measure-box');
                                const dualEl = document.getElementById('dual-dist-panel');
                                const singleEl = document.getElementById('measure-value');
                                const lblEl = document.getElementById('measure-label');
                                const dirEl = document.getElementById('val-direct-dist');
                                const surfEl = document.getElementById('val-surface-dist');
                                const delEl = document.getElementById('val-delta-dist');
                                if (mBoxEl) mBoxEl.style.display = mb.visible ? 'block' : 'none';
                                if (dualEl) dualEl.style.display = mb.dualVisible ? 'flex' : 'none';
                                if (singleEl) {{
                                    singleEl.style.display = mb.singleVisible ? 'block' : 'none';
                                    singleEl.innerText = mb.singleVal || '';
                                }}
                                if (lblEl && mb.labelTitle) lblEl.innerText = mb.labelTitle;
                                if (dirEl && mb.directVal) dirEl.innerText = mb.directVal;
                                if (surfEl && mb.surfaceVal) surfEl.innerText = mb.surfaceVal;
                                if (delEl && mb.deltaVal) delEl.innerText = mb.deltaVal;
                            }}
                            updateViewerMeasureCard(delta.measureBox || null, delta.floatingLabels || [], isReadOnlyViewer);
                        }}
                        if (renderer && scene && camera) renderer.render(scene, camera);
                    }} catch (err) {{
                        if (typeof console !== 'undefined' && console.warn) console.warn('[Live] applyLiveDelta error:', err);
                    }}
                }}

                function applyLiveMeshDelta(meshDelta) {{
                    if (!meshDelta) return;
                    const tm = typeof getTargetMesh === 'function' ? getTargetMesh() : null;
                    if (meshDelta.positions && tm && tm.geometry) {{
                        const geom = tm.geometry;
                        geom.setAttribute('position', new THREE.BufferAttribute(new Float32Array(meshDelta.positions), 3));
                        if (meshDelta.normals) geom.setAttribute('normal', new THREE.BufferAttribute(new Float32Array(meshDelta.normals), 3));
                        if (meshDelta.uvs) geom.setAttribute('uv', new THREE.BufferAttribute(new Float32Array(meshDelta.uvs), 2));
                        if (meshDelta.colors) geom.setAttribute('color', new THREE.BufferAttribute(new Float32Array(meshDelta.colors), 3));
                        geom.computeBoundingBox();
                        geom.computeBoundingSphere();
                    }}
                    if (meshDelta.textureBase64 && typeof targetObject !== 'undefined' && targetObject) {{
                        const texImg = new Image();
                        texImg.onload = function() {{
                            const canvas = document.createElement('canvas');
                            canvas.width = texImg.naturalWidth || 1024;
                            canvas.height = texImg.naturalHeight || 1024;
                            canvas.getContext('2d').drawImage(texImg, 0, 0);
                            const canvasTex = new THREE.CanvasTexture(canvas);
                            canvasTex.encoding = THREE.sRGBEncoding;
                            canvasTex.needsUpdate = true;
                            targetObject.traverse(c => {{
                                if (c.isMesh && c.material) {{
                                    c.material.map = canvasTex;
                                    c.material.needsUpdate = true;
                                }}
                            }});
                            if (renderer && scene && camera) renderer.render(scene, camera);
                        }};
                        texImg.src = meshDelta.textureBase64;
                    }}
                }}

                if (liveCfg && liveCfg.isViewer) {{
                    // ==================== CHẾ ĐỘ NGƯỜI XEM + TỰ VẼ & GỬI ĐỀ XUẤT ====================
                    currentTool = 'view';
                    window.selectTool = function() {{}};
                    const viewerStyle = document.createElement('style');
                    viewerStyle.id = 'viewer-mobile-clean-css';
                    viewerStyle.textContent = `
                        #nav-panel, #info-hud, .export-panel, #btn-fullscreen-top, #crop-panel, #heal-panel, #refine-panel, .lighting-panel {{ display: none !important; }}
                        #t-lighting, #t-crop, #t-heal, #t-refine, #t-fullscreen {{ display: none !important; }}
                        #settings #measure-box {{ display: none !important; }}
                        .toolbar {{ top: 54px !important; left: 6px !important; padding: 5px 4px !important; gap: 3px !important; transform: scale(0.86) !important; transform-origin: top left !important; max-height: calc((100vh - 126px) / 0.86) !important; overflow-y: auto !important; z-index: 9995 !important; }}
                        .settings-panel {{ position: fixed !important; top: 54px !important; left: 56px !important; right: auto !important; width: 230px !important; max-width: calc(100vw - 68px) !important; max-height: calc(100vh - 130px) !important; padding: 12px 14px !important; gap: 10px !important; overflow-y: auto !important; z-index: 9997 !important; }}
                        @media (min-width: 720px) {{
                            #live-viewer-hud {{ left: 50% !important; right: auto !important; transform: translateX(-50%) !important; width: fit-content !important; gap: 10px !important; padding: 6px 14px !important; }}
                            #viewer-sketch-bar {{ left: 50% !important; right: auto !important; transform: translateX(-50%) !important; width: fit-content !important; gap: 8px !important; padding: 6px 12px !important; }}
                        }}
                    `;
                    document.head.appendChild(viewerStyle);
                    ['.toolbar', '.settings-panel', '.export-panel', '#btn-fullscreen-top', '#crop-panel', '#heal-panel', '#refine-panel', '.lighting-panel', '#nav-panel', '#info-hud'].forEach(sel => {{
                        const el = document.querySelector(sel);
                        if (el) el.style.display = 'none';
                    }});
                    ['#t-lighting', '#t-crop', '#t-heal', '#t-refine', '#t-fullscreen'].forEach(sel => {{
                        const el = document.querySelector(sel);
                        if (el) el.style.display = 'none';
                    }});

                    const bar = document.createElement('div');
                    bar.id = 'live-viewer-hud';
                    bar.style.cssText = 'position:fixed;top:8px;left:8px;right:8px;z-index:9999;display:flex;align-items:center;justify-content:space-between;gap:5px;flex-wrap:wrap;background:rgba(15,23,42,0.92);backdrop-filter:blur(14px);border:1px solid rgba(56,189,248,0.45);border-radius:12px;padding:5px 9px;color:#f8fafc;font-family:-apple-system,BlinkMacSystemFont,sans-serif;font-size:11px;box-shadow:0 6px 20px rgba(0,0,0,0.45);';
                    bar.innerHTML = `
                        <div style="display:inline-flex;align-items:center;gap:5px;flex-wrap:nowrap;">
                            <span id="viewer-mode-label" style="display:inline-flex;align-items:center;gap:5px;font-weight:700;color:#f87171;white-space:nowrap;">
                                <span style="width:8px;height:8px;border-radius:50%;background:#ef4444;box-shadow:0 0 8px #ef4444;display:inline-block;"></span>
                                LIVE
                            </span>
                            <span id="live-viewer-count" style="font-size:10.5px;color:#94a3b8;white-space:nowrap;"></span>
                        </div>
                        <div style="display:inline-flex;align-items:center;gap:5px;flex-wrap:nowrap;">
                            <button id="btn-follow-cam" type="button" style="background:rgba(16,185,129,0.22);border:1px solid #10b981;color:#6ee7b7;border-radius:999px;padding:4px 8px;font-size:10.5px;font-weight:600;cursor:pointer;white-space:nowrap;">🎥 Theo chủ trì</button>
                            <button id="btn-toggle-sketch" type="button" style="background:rgba(139,92,246,0.22);border:1px solid #a78bfa;color:#ddd6fe;border-radius:999px;padding:4px 8px;font-size:10.5px;font-weight:600;cursor:pointer;white-space:nowrap;">✏️ Phác thảo</button>
                            <button type="button" onclick="captureScreenshot()" style="background:rgba(56,189,248,0.18);border:1px solid rgba(56,189,248,0.45);color:#7dd3fc;border-radius:999px;padding:4px 7px;font-size:11px;font-weight:600;cursor:pointer;">📷</button>
                        </div>
                    `;
                    document.body.appendChild(bar);

                    const sketchBar = document.createElement('div');
                    sketchBar.id = 'viewer-sketch-bar';
                    sketchBar.style.cssText = 'display:none;position:fixed;bottom:10px;left:8px;right:8px;top:auto;z-index:9998;align-items:center;gap:6px;flex-wrap:wrap;justify-content:space-between;background:rgba(30,27,75,0.94);backdrop-filter:blur(14px);border:1px solid rgba(167,139,250,0.5);border-radius:12px;padding:6px 8px;color:#f8fafc;font-family:-apple-system,BlinkMacSystemFont,sans-serif;font-size:11.5px;box-shadow:0 8px 24px rgba(0,0,0,0.5);';
                    sketchBar.innerHTML = `
                        <button id="btn-viewer-palette" type="button" style="background:rgba(255,255,255,0.12);border:1px solid rgba(244,114,182,0.55);color:#fbcfe8;border-radius:8px;padding:5px 8px;font-size:11px;font-weight:700;cursor:pointer;white-space:nowrap;">🎨 Màu/Cọ</button>
                        <input id="viewer-author-name" type="text" placeholder="Tên của bạn (VD: BS. Minh)" style="flex:1 1 105px;min-width:85px;background:rgba(15,23,42,0.85);border:1px solid rgba(148,163,184,0.35);color:#f8fafc;border-radius:8px;padding:5px 8px;font-size:11px;outline:none;" />
                        <button id="btn-submit-proposal" type="button" style="background:linear-gradient(135deg,#8b5cf6,#ec4899);border:none;color:#fff;border-radius:8px;padding:5px 10px;font-size:11px;font-weight:700;cursor:pointer;white-space:nowrap;box-shadow:0 4px 12px rgba(139,92,246,0.4);">📤 Gửi Đề Xuất</button>
                        <span id="viewer-proposal-status" style="width:100%;font-size:10.5px;font-weight:600;color:#cbd5e1;text-align:center;display:none;"></span>
                    `;
                    document.body.appendChild(sketchBar);

                    const viewerId = 'v_' + Math.random().toString(36).slice(2, 10);
                    let lastSubmittedProposalId = null;
                    let lastV = -1;
                    let lastMV = -1;
                    let pollInFlight = false;

                    const followBtn = document.getElementById('btn-follow-cam');
                    if (followBtn) {{
                        followBtn.onclick = function() {{
                            window.liveFollowCamera = !window.liveFollowCamera;
                            followBtn.innerText = window.liveFollowCamera ? '🎥 Theo chủ trì' : '🔓 Tự do';
                            followBtn.style.borderColor = window.liveFollowCamera ? '#10b981' : '#f59e0b';
                            followBtn.style.color = window.liveFollowCamera ? '#6ee7b7' : '#fcd34d';
                            followBtn.style.background = window.liveFollowCamera ? 'rgba(16,185,129,0.22)' : 'rgba(245,158,11,0.18)';
                        }};
                    }}

                    const paletteBtn = document.getElementById('btn-viewer-palette');
                    if (paletteBtn) {{
                        paletteBtn.onclick = function() {{
                            const spEl = document.querySelector('.settings-panel');
                            if (spEl) spEl.style.display = (spEl.style.display === 'flex') ? 'none' : 'flex';
                        }};
                    }}

                    const refreshViewerSketchMeasure = function() {{
                        if (!window.viewerSketchMode) return;
                        setTimeout(() => {{
                            if (window.viewerSketchMode) updateViewerMeasureCard(serializeMeasureBox(), serializeFloatingLabels(), true);
                        }}, 40);
                    }};

                    if (renderer && renderer.domElement) {{
                        renderer.domElement.addEventListener('pointerdown', () => {{
                            if (window.viewerSketchMode) {{
                                const spEl = document.querySelector('.settings-panel');
                                if (spEl && spEl.style.display === 'flex') spEl.style.display = 'none';
                            }}
                        }});
                        renderer.domElement.addEventListener('pointerup', refreshViewerSketchMeasure);
                    }}
                    document.addEventListener('mouseup', refreshViewerSketchMeasure);
                    document.addEventListener('touchend', refreshViewerSketchMeasure);
                    document.addEventListener('click', (e) => {{
                        if (e.target && e.target.classList && e.target.classList.contains('label-close-btn')) refreshViewerSketchMeasure();
                    }});
                    const origViewerUndo = window.undo;
                    if (typeof origViewerUndo === 'function') {{
                        window.undo = function() {{ origViewerUndo(); refreshViewerSketchMeasure(); }};
                    }}
                    const origViewerClear = window.clearAll;
                    if (typeof origViewerClear === 'function') {{
                        window.clearAll = function() {{ origViewerClear(); refreshViewerSketchMeasure(); }};
                    }}

                    const sketchBtn = document.getElementById('btn-toggle-sketch');
                    const modeLbl = document.getElementById('viewer-mode-label');
                    if (sketchBtn) {{
                        sketchBtn.onclick = function() {{
                            window.viewerSketchMode = !window.viewerSketchMode;
                            const tb = document.querySelector('.toolbar');
                            const sp = document.querySelector('.settings-panel');
                            if (window.viewerSketchMode) {{
                                window.liveFollowCamera = false;
                                if (followBtn) {{
                                    followBtn.innerText = '🔓 Tự do';
                                    followBtn.style.borderColor = '#f59e0b';
                                    followBtn.style.color = '#fcd34d';
                                    followBtn.style.background = 'rgba(245,158,11,0.18)';
                                }}
                                if (typeof origSelectToolFn === 'function') {{
                                    window.selectTool = function(t) {{
                                        origSelectToolFn(t);
                                        const spEl = document.querySelector('.settings-panel');
                                        if (spEl) spEl.style.display = 'none';
                                    }};
                                }}
                                if (tb) tb.style.display = 'flex';
                                if (sp) sp.style.display = 'none';
                                updateViewerMeasureCard(serializeMeasureBox(), serializeFloatingLabels(), true);
                                sketchBar.style.display = 'flex';
                                sketchBtn.innerText = '👀 Xem Live';
                                sketchBtn.style.background = 'rgba(245,158,11,0.25)';
                                sketchBtn.style.borderColor = '#f59e0b';
                                sketchBtn.style.color = '#fde68a';
                                if (modeLbl) modeLbl.innerHTML = '<span style="width:8px;height:8px;border-radius:50%;background:#a78bfa;box-shadow:0 0 8px #a78bfa;display:inline-block;"></span> PHÁC THẢO';
                            }} else {{
                                if (typeof window.selectTool === 'function') window.selectTool('view');
                                currentTool = 'view';
                                window.selectTool = function() {{}};
                                if (tb) tb.style.display = 'none';
                                if (sp) sp.style.display = 'none';
                                sketchBar.style.display = 'none';
                                sketchBtn.innerText = '✏️ Phác thảo';
                                sketchBtn.style.background = 'rgba(139,92,246,0.22)';
                                sketchBtn.style.borderColor = '#a78bfa';
                                sketchBtn.style.color = '#ddd6fe';
                                if (modeLbl) modeLbl.innerHTML = '<span style="width:8px;height:8px;border-radius:50%;background:#ef4444;box-shadow:0 0 8px #ef4444;display:inline-block;"></span> LIVE';
                                window._lastAppliedDrawSig = null;
                                lastV = -1;
                            }}
                        }};
                    }}

                    const submitBtn = document.getElementById('btn-submit-proposal');
                    const authorInputEl = document.getElementById('viewer-author-name');
                    try {{
                        const savedName = localStorage.getItem('aruco_viewer_author_name');
                        if (savedName && authorInputEl) authorInputEl.value = savedName;
                        if (authorInputEl) {{
                            authorInputEl.addEventListener('input', () => {{
                                try {{ localStorage.setItem('aruco_viewer_author_name', authorInputEl.value); }} catch (e) {{}}
                            }});
                        }}
                    }} catch (e) {{}}

                    if (submitBtn) {{
                        submitBtn.onclick = function() {{
                            const authorInput = document.getElementById('viewer-author-name');
                            const statusSpan = document.getElementById('viewer-proposal-status');
                            const delta = buildCurrentDelta();
                            if ((delta.drawnObjects.length + delta.annotations.length + delta.floatingLabels.length) === 0) {{
                                if (statusSpan) {{
                                    statusSpan.style.display = 'block';
                                    statusSpan.style.color = '#fbbf24';
                                    statusSpan.innerText = '⚠️ Hãy vẽ nét phác thảo hoặc đo mm trên mẫu trước khi gửi';
                                }}
                                return;
                            }}
                            submitBtn.disabled = true;
                            submitBtn.innerText = '⏳ Đang gửi...';
                            const propCtrl = (typeof AbortController !== 'undefined') ? new AbortController() : null;
                            const propT = propCtrl ? setTimeout(() => propCtrl.abort(), 12000) : null;
                            fetch('/live_propose', {{
                                method: 'POST',
                                headers: {{ 'Content-Type': 'application/json' }},
                                signal: propCtrl ? propCtrl.signal : undefined,
                                body: JSON.stringify({{
                                    token: liveCfg.token,
                                    viewerId: viewerId,
                                    authorName: authorInput ? authorInput.value : '',
                                    delta: delta
                                }})
                            }})
                            .then(r => {{ if (!r.ok) throw new Error('HTTP ' + r.status); return r.json(); }})
                            .then(res => {{
                                if (res.status === 'ok') {{
                                    lastSubmittedProposalId = res.proposalId;
                                    if (statusSpan) {{
                                        statusSpan.style.display = 'block';
                                        statusSpan.style.color = '#fde047';
                                        statusSpan.innerText = '⏳ Đã gửi Edit #' + res.proposalId + ' (' + res.author + ') — Đang chờ chủ trì duyệt';
                                    }}
                                }} else if (statusSpan) {{
                                    statusSpan.style.display = 'block';
                                    statusSpan.style.color = '#f87171';
                                    statusSpan.innerText = '❌ ' + (res.message || 'Gửi thất bại');
                                }}
                            }})
                            .catch((err) => {{
                                if (statusSpan) {{
                                    statusSpan.style.display = 'block';
                                    statusSpan.style.color = '#f87171';
                                    statusSpan.innerText = (err && err.name === 'AbortError')
                                        ? '❌ Hết thời gian chờ kết nối — hãy bấm gửi lại'
                                        : '❌ Lỗi kết nối — vui lòng thử lại';
                                }}
                            }})
                            .finally(() => {{
                                if (propT) clearTimeout(propT);
                                submitBtn.disabled = false;
                                submitBtn.innerText = '📤 Gửi Đề Xuất';
                            }});
                        }};
                    }}

                    const isLanHost = /^(localhost|127\.|192\.168\.|10\.|172\.(1[6-9]|2\d|3[01])\.)/i.test(window.location.hostname || '');
                    const basePollMs = isLanHost ? 280 : 480;
                    let consecutiveErrors = 0;
                    let pollTimer = null;

                    function scheduleNextPoll(delayMs) {{
                        if (pollTimer) clearTimeout(pollTimer);
                        pollTimer = setTimeout(runPoll, delayMs);
                    }}

                    function runPoll() {{
                        if (pollInFlight) return;
                        pollInFlight = true;
                        const ctrl = (typeof AbortController !== 'undefined') ? new AbortController() : null;
                        const abortT = ctrl ? setTimeout(() => ctrl.abort(), 8000) : null;
                        let nextDelay = document.hidden ? 1500 : basePollMs;

                        fetch('/live_state?token=' + encodeURIComponent(liveCfg.token) + '&v=' + lastV + '&mv=' + lastMV + '&vid=' + viewerId, {{
                            cache: 'no-store',
                            signal: ctrl ? ctrl.signal : undefined
                        }})
                            .then(r => {{
                                if (!r.ok) throw new Error('HTTP ' + r.status);
                                return r.json();
                            }})
                            .then(res => {{
                                consecutiveErrors = 0;
                                const cnt = document.getElementById('live-viewer-count');
                                if (!res.active) {{
                                    if (cnt) {{
                                        cnt.style.color = '#94a3b8';
                                        cnt.innerText = '• Phiên đã tạm dừng';
                                    }}
                                    return;
                                }}
                                if (cnt) {{
                                    cnt.style.color = '#94a3b8';
                                    cnt.innerText = '• ' + (res.viewerCount || 1) + ' đang xem';
                                }}

                                if (lastSubmittedProposalId && Array.isArray(res.proposals)) {{
                                    const mine = res.proposals.find(p => p.id === lastSubmittedProposalId);
                                    const statusSpan = document.getElementById('viewer-proposal-status');
                                    if (mine && statusSpan) {{
                                        if (mine.status === 'approved') {{
                                            statusSpan.style.display = 'block';
                                            statusSpan.style.color = '#6ee7b7';
                                            statusSpan.innerText = '✅ Đã được chủ trì chấp nhận! (Edit #' + mine.id + ')';
                                        }} else if (mine.status === 'rejected') {{
                                            statusSpan.style.display = 'block';
                                            statusSpan.style.color = '#fca5a5';
                                            statusSpan.innerText = '❌ Chủ trì đã từ chối (Edit #' + mine.id + ')';
                                        }}
                                    }}
                                }}

                                if (!window.viewerSketchMode) {{
                                    if (res.version > lastV) {{
                                        lastV = res.version;
                                        if (res.delta) applyLiveDelta(res.delta, false);
                                    }}
                                    if (res.meshVersion > lastMV) {{
                                        lastMV = res.meshVersion;
                                        if (res.meshDelta) applyLiveMeshDelta(res.meshDelta);
                                    }}
                                }}
                            }})
                            .catch(() => {{
                                consecutiveErrors += 1;
                                const cnt = document.getElementById('live-viewer-count');
                                if (cnt) {{
                                    cnt.style.color = '#fbbf24';
                                    cnt.innerText = '• Đang kết nối lại...';
                                }}
                                nextDelay = Math.min(5000, Math.round(basePollMs * Math.pow(1.6, Math.min(consecutiveErrors, 6))));
                            }})
                            .finally(() => {{
                                if (abortT) clearTimeout(abortT);
                                pollInFlight = false;
                                scheduleNextPoll(nextDelay);
                            }});
                    }}

                    document.addEventListener('visibilitychange', () => {{
                        if (!document.hidden && !pollInFlight) runPoll();
                    }});
                    window.addEventListener('online', () => {{
                        consecutiveErrors = 0;
                        if (!pollInFlight) runPoll();
                    }});
                    if (renderer && renderer.domElement) {{
                        renderer.domElement.addEventListener('webglcontextlost', (e) => {{
                            e.preventDefault();
                            const cnt = document.getElementById('live-viewer-count');
                            if (cnt) {{ cnt.style.color = '#fbbf24'; cnt.innerText = '• Khôi phục 3D...'; }}
                        }}, false);
                        renderer.domElement.addEventListener('webglcontextrestored', () => {{
                            lastV = -1;
                            lastMV = -1;
                            window._lastAppliedDrawSig = null;
                            runPoll();
                        }}, false);
                    }}
                    runPoll();
                }} else {{
                    // ==================== CHẾ ĐỘ BÁC SĨ CHỦ TRÌ (ĐẨY LIVE, KHÔI PHỤC PHIÊN & DUYỆT EDIT 1/2) ====================
                    window._liveActive = false;
                    window._hostBootRestored = false;
                    window._activeConsultView = 'host';
                    window._hostOwnDelta = null;
                    let _pushTimer = null;
                    let _draftTimer = null;
                    let _lastDraftSig = '';
                    let _lastProposalsSig = '';

                    const liveBadge = document.createElement('div');
                    liveBadge.id = 'editor-live-pill';
                    liveBadge.style.cssText = 'display:none;position:fixed;top:14px;left:50%;transform:translateX(-50%);z-index:9998;background:rgba(127,29,29,0.88);backdrop-filter:blur(10px);border:1px solid rgba(248,113,113,0.6);border-radius:999px;padding:5px 14px;color:#fecaca;font-size:12px;font-weight:700;font-family:-apple-system,BlinkMacSystemFont,sans-serif;box-shadow:0 6px 20px rgba(0,0,0,0.35);pointer-events:none;';
                    liveBadge.innerText = '🔴 LIVE HỘI CHẨN ĐANG PHÁT';
                    document.body.appendChild(liveBadge);

                    const propPanel = document.createElement('div');
                    propPanel.id = 'host-proposals-panel';
                    propPanel.style.cssText = 'display:none;position:fixed;bottom:16px;left:50%;transform:translateX(-50%);z-index:9998;background:rgba(15,23,42,0.92);backdrop-filter:blur(14px);border:1px solid rgba(139,92,246,0.55);border-radius:14px;padding:10px 14px;color:#f8fafc;font-family:-apple-system,BlinkMacSystemFont,sans-serif;font-size:12px;box-shadow:0 12px 32px rgba(0,0,0,0.5);min-width:340px;max-width:86vw;max-height:220px;overflow-y:auto;';
                    document.body.appendChild(propPanel);

                    function snapshotHostIfOnHost() {{
                        if (window._activeConsultView === 'host') {{
                            window._hostOwnDelta = buildCurrentDelta();
                        }}
                    }}

                    window.switchToHostPlan = function() {{
                        window._activeConsultView = 'host';
                        if (window._hostOwnDelta) {{
                            applyLiveDelta(window._hostOwnDelta, true);
                        }} else {{
                            window._lastAppliedDrawSig = null;
                        }}
                        window.pushLiveDelta(false);
                        _lastProposalsSig = '';
                    }};

                    window.previewProposal = function(pid) {{
                        snapshotHostIfOnHost();
                        fetch(localApiBase + '/live_proposal?id=' + pid, {{ cache: 'no-store' }})
                            .then(r => r.json())
                            .then(res => {{
                                if (res.status === 'ok' && res.proposal && res.proposal.delta) {{
                                    window._activeConsultView = 'preview_' + pid;
                                    applyLiveDelta(res.proposal.delta, true);
                                    _lastProposalsSig = '';
                                }}
                            }});
                    }};

                    window.reviewProposal = function(pid, action) {{
                        if (action === 'apply' || action === 'approve') {{
                            snapshotHostIfOnHost();
                        }}
                        fetch(localApiBase + '/live_review_proposal', {{
                            method: 'POST',
                            headers: {{ 'Content-Type': 'application/json' }},
                            body: JSON.stringify({{ proposalId: pid, action: action }})
                        }})
                        .then(r => r.json())
                        .then(res => {{
                            if (res.status === 'ok') {{
                                if (action === 'apply' && res.delta) {{
                                    window._activeConsultView = 'edit_' + pid;
                                    applyLiveDelta(res.delta, true);
                                }}
                                _lastProposalsSig = '';
                            }}
                        }});
                    }};

                    function renderHostProposalsPanel(proposals) {{
                        if (!window._liveActive || !Array.isArray(proposals) || proposals.length === 0) {{
                            propPanel.style.display = 'none';
                            return;
                        }}
                        const sig = JSON.stringify(proposals) + '|' + window._activeConsultView;
                        if (sig === _lastProposalsSig) return;
                        _lastProposalsSig = sig;
                        propPanel.style.display = 'block';

                        const pending = proposals.filter(p => p.status === 'pending');
                        const approved = proposals.filter(p => p.status === 'approved');

                        let html = '<div style="display:flex;align-items:center;justify-content:space-between;gap:12px;margin-bottom:8px;border-bottom:1px solid rgba(148,163,184,0.2);padding-bottom:6px;">'
                            + '<span style="font-weight:700;color:#c4b5fd;">🩺 Đề Xuất Hội Chẩn Từ Xa (' + proposals.length + ')</span>'
                            + '<span style="font-size:11px;color:#94a3b8;">Bấm để xem thử, chấp nhận hoặc chuyển Edit</span></div>';

                        html += '<div style="display:flex;flex-wrap:wrap;gap:6px;margin-bottom:' + (pending.length ? '8px' : '2px') + ';">';
                        const isHost = window._activeConsultView === 'host';
                        html += `<button type="button" onclick="switchToHostPlan()" style="background:${{isHost ? 'rgba(16,185,129,0.28)' : 'rgba(51,65,85,0.6)'}};border:1px solid ${{isHost ? '#10b981' : 'rgba(148,163,184,0.35)'}};color:${{isHost ? '#6ee7b7' : '#e2e8f0'}};border-radius:8px;padding:4px 9px;font-size:11.5px;font-weight:700;cursor:pointer;">👨‍⚕️ Bản Chủ Trì</button>`;
                        approved.forEach(p => {{
                            const isAct = window._activeConsultView === ('edit_' + p.id);
                            html += `<button type="button" onclick="reviewProposal(${{p.id}}, 'apply')" style="background:${{isAct ? 'rgba(56,189,248,0.3)' : 'rgba(30,58,138,0.45)'}};border:1px solid ${{isAct ? '#38bdf8' : 'rgba(56,189,248,0.4)'}};color:#e0f2fe;border-radius:8px;padding:4px 9px;font-size:11.5px;font-weight:700;cursor:pointer;">Edit ${{p.id}} • ${{p.author}}</button>`;
                        }});
                        html += '</div>';

                        pending.forEach(p => {{
                            const isPrev = window._activeConsultView === ('preview_' + p.id);
                            html += `<div style="display:flex;align-items:center;justify-content:space-between;gap:8px;background:rgba(30,41,59,0.75);border:1px solid ${{isPrev ? '#f59e0b' : 'rgba(148,163,184,0.22)'}};border-radius:8px;padding:5px 8px;margin-top:5px;">`
                                + `<div><b style="color:#fde047;">Edit ${{p.id}} • ${{p.author}}</b> <span style="color:#94a3b8;font-size:11px;">(${{p.stroke_count}} nét, ${{p.measure_count}} đo, ${{p.note_count}} ghi chú • ${{p.timestamp}})</span></div>`
                                + `<div style="display:flex;gap:5px;flex-shrink:0;">`
                                + `<button type="button" onclick="previewProposal(${{p.id}})" style="background:rgba(245,158,11,0.2);border:1px solid #f59e0b;color:#fde68a;border-radius:6px;padding:3px 7px;font-size:11px;font-weight:600;cursor:pointer;">👁️ Xem thử</button>`
                                + `<button type="button" onclick="reviewProposal(${{p.id}}, 'apply')" style="background:rgba(16,185,129,0.25);border:1px solid #10b981;color:#6ee7b7;border-radius:6px;padding:3px 7px;font-size:11px;font-weight:700;cursor:pointer;">✅ Chấp nhận</button>`
                                + `<button type="button" onclick="reviewProposal(${{p.id}}, 'reject')" style="background:rgba(239,68,68,0.2);border:1px solid #ef4444;color:#fca5a5;border-radius:6px;padding:3px 7px;font-size:11px;font-weight:600;cursor:pointer;">❌</button>`
                                + `</div></div>`;
                        }});

                        propPanel.innerHTML = html;
                    }}

                    window.pushLiveDelta = function(includeMesh) {{
                        if (!window._liveActive || !window._hostBootRestored) return;
                        const delta = buildCurrentDelta();
                        if (window._activeConsultView === 'host') {{
                            window._hostOwnDelta = delta;
                        }}
                        const payload = {{
                            modelSig: typeof STUDIO_MODEL_SIG !== 'undefined' ? STUDIO_MODEL_SIG : '',
                            delta: delta
                        }};
                        if (includeMesh) {{
                            const tm = typeof getTargetMesh === 'function' ? getTargetMesh() : null;
                            const mDelta = {{}};
                            if (tm && tm.geometry && tm.geometry.attributes && tm.geometry.attributes.position) {{
                                const g = tm.geometry;
                                mDelta.positions = Array.from(g.attributes.position.array).map(v => Number(v.toFixed(2)));
                                if (g.attributes.normal) mDelta.normals = Array.from(g.attributes.normal.array).map(v => Number(v.toFixed(2)));
                                if (g.attributes.uv) mDelta.uvs = Array.from(g.attributes.uv.array).map(v => Number(v.toFixed(4)));
                                if (g.attributes.color) mDelta.colors = Array.from(g.attributes.color.array).map(v => Number(v.toFixed(3)));
                            }}
                            if (window.healCanvas) {{
                                try {{ mDelta.textureBase64 = window.healCanvas.toDataURL('image/jpeg', 0.88); }} catch (e) {{}}
                            }}
                            payload.meshDelta = mDelta;
                        }}
                        _lastDraftSig = delta.drawSig || '';
                        fetch(localApiBase + '/live_push', {{
                            method: 'POST',
                            headers: {{ 'Content-Type': 'application/json' }},
                            body: JSON.stringify(payload)
                        }}).catch(() => {{}});
                    }};

                    function sendDraftToBridge() {{
                        if (!window._hostBootRestored) return;
                        const delta = buildCurrentDelta();
                        const sig = delta.drawSig || '';
                        if (sig === _lastDraftSig) return;
                        _lastDraftSig = sig;
                        fetch(localApiBase + '/studio_draft', {{
                            method: 'POST',
                            headers: {{ 'Content-Type': 'application/json' }},
                            body: JSON.stringify({{
                                modelSig: typeof STUDIO_MODEL_SIG !== 'undefined' ? STUDIO_MODEL_SIG : '',
                                delta: delta
                            }})
                        }}).catch(() => {{}});
                    }}

                    function scheduleDraftSave(forceNow) {{
                        if (!window._hostBootRestored) return;
                        if (_draftTimer) clearTimeout(_draftTimer);
                        _draftTimer = setTimeout(sendDraftToBridge, forceNow ? 40 : 750);
                    }}

                    function scheduleLivePush(includeMesh) {{
                        scheduleDraftSave(false);
                        if (!window._liveActive || !window._hostBootRestored) return;
                        if (_pushTimer) clearTimeout(_pushTimer);
                        _pushTimer = setTimeout(() => window.pushLiveDelta(!!includeMesh), 130);
                    }}

                    function restoreHostSessionOnBoot(retryCount) {{
                        if ((typeof targetObject === 'undefined' || !targetObject) && retryCount < 25) {{
                            setTimeout(() => restoreHostSessionOnBoot(retryCount + 1), 150);
                            return;
                        }}
                        fetch(localApiBase + '/live_snapshot', {{ cache: 'no-store' }})
                            .then(r => r.json())
                            .then(snap => {{
                                if (!snap || snap.status !== 'ok') {{
                                    window._hostBootRestored = true;
                                    return;
                                }}
                                const curSig = typeof STUDIO_MODEL_SIG !== 'undefined' ? STUDIO_MODEL_SIG : '';
                                const matchesDraft = snap.hostDraft && snap.hostDraft.delta && (!snap.hostDraft.modelSig || !curSig || snap.hostDraft.modelSig === curSig);
                                const matchesLive = snap.active && snap.delta && (!snap.modelSig || !curSig || snap.modelSig === curSig);
                                const restoreDelta = matchesLive ? snap.delta : (matchesDraft ? snap.hostDraft.delta : null);
                                if (restoreDelta && drawnObjects.length === 0 && annotations.length === 0) {{
                                    const hasContent = (restoreDelta.drawnObjects && restoreDelta.drawnObjects.length) ||
                                        (restoreDelta.annotations && restoreDelta.annotations.length) ||
                                        (restoreDelta.floatingLabels && restoreDelta.floatingLabels.length) ||
                                        (restoreDelta.measureBox && restoreDelta.measureBox.visible);
                                    if (hasContent || matchesLive) {{
                                        applyLiveDelta(restoreDelta, true, true);
                                        window._hostOwnDelta = restoreDelta;
                                        _lastDraftSig = restoreDelta.drawSig || '';
                                    }}
                                }}
                                if (snap.active && snap.meshDelta) {{
                                    applyLiveMeshDelta(snap.meshDelta);
                                }}
                                window._liveActive = !!snap.active;
                                liveBadge.style.display = window._liveActive ? 'block' : 'none';
                                window._hostBootRestored = true;
                                if (snap.active) {{
                                    renderHostProposalsPanel(snap.proposals || []);
                                    if (!snap.delta) window.pushLiveDelta(false);
                                }}
                            }})
                            .catch(() => {{
                                window._hostBootRestored = true;
                            }});
                    }}
                    restoreHostSessionOnBoot(0);

                    setInterval(() => {{
                        fetch(localApiBase + '/live_status', {{ cache: 'no-store' }})
                            .then(r => r.json())
                            .then(st => {{
                                const wasActive = window._liveActive;
                                window._liveActive = !!st.active;
                                liveBadge.style.display = window._liveActive ? 'block' : 'none';
                                if (window._liveActive) {{
                                    const pendCnt = Array.isArray(st.proposals) ? st.proposals.filter(p => p.status === 'pending').length : 0;
                                    liveBadge.innerText = '🔴 LIVE • ' + (st.viewer_count || 0) + ' người xem' + (pendCnt ? ' • 📩 ' + pendCnt + ' chờ duyệt' : '');
                                    renderHostProposalsPanel(st.proposals || []);
                                    const localHasWork = drawnObjects.length > 0 || annotations.length > 0 || (typeof floatingLabels !== 'undefined' && floatingLabels.length > 0);
                                    if (!wasActive && window._hostBootRestored && (!st.has_delta || (st.version === 0 && localHasWork))) {{
                                        window.pushLiveDelta(false);
                                    }}
                                }} else {{
                                    propPanel.style.display = 'none';
                                }}
                            }})
                            .catch(() => {{}});
                    }}, 1800);

                    if (controls) {{
                        controls.addEventListener('change', () => scheduleLivePush(false));
                    }}
                    if (renderer && renderer.domElement) {{
                        renderer.domElement.addEventListener('pointerup', () => scheduleLivePush(false));
                    }}
                    document.addEventListener('input', (e) => {{
                        if (e.target && (e.target.classList && e.target.classList.contains('annotation-input') || e.target.id === 'live-scale-input')) {{
                            scheduleLivePush(false);
                        }}
                    }});
                    document.addEventListener('change', (e) => {{
                        if (e.target && (e.target.classList && e.target.classList.contains('annotation-input') || e.target.id === 'live-scale-input')) {{
                            scheduleLivePush(false);
                        }}
                    }});
                    document.addEventListener('keyup', (e) => {{
                        if (e.target && e.target.classList && e.target.classList.contains('annotation-input')) {{
                            scheduleLivePush(false);
                        }}
                    }});
                    document.addEventListener('mouseup', () => {{ setTimeout(() => scheduleLivePush(false), 30); }});
                    document.addEventListener('touchend', () => {{ setTimeout(() => scheduleLivePush(false), 30); }});
                    document.addEventListener('click', (e) => {{
                        if (e.target && e.target.classList && e.target.classList.contains('label-close-btn')) {{
                            setTimeout(() => scheduleLivePush(false), 30);
                        }}
                    }});
                    const origUndo = window.undo;
                    if (typeof origUndo === 'function') {{
                        window.undo = function() {{ origUndo(); scheduleDraftSave(true); scheduleLivePush(false); }};
                    }}
                    const origClearAll = window.clearAll;
                    if (typeof origClearAll === 'function') {{
                        window.clearAll = function() {{ origClearAll(); scheduleDraftSave(true); scheduleLivePush(false); }};
                    }}
                    const origSaveProject = window.saveProject;
                    if (typeof origSaveProject === 'function') {{
                        window.saveProject = function() {{ origSaveProject(); scheduleDraftSave(true); window.pushLiveDelta(true); }};
                    }}
                }}
            }})();
        </script>
        {live_meet_html}
    </body>
    </html>
    """
    with _STUDIO_SYNC_LOCK:
        prev_sig = _LIVE_SESSION.get("model_sig", "")
        _LIVE_SESSION["base_html"] = html_code
        _LIVE_SESSION["model_sig"] = model_sig
        if prev_sig != model_sig:
            _BRIDGE_STATE["viewer_gz_cache"] = {"key": None, "bytes": b""}
        if prev_sig != model_sig or not os.path.exists(_LIVE_BASEHTML_FILE):
            _save_live_checkpoint_locked(save_base_html=True)
    try:
        components.html(html_code, height=height)
    except Exception:
        pass
    return html_code

def show():
    """
    OPTIMIZED: Only re-render when necessary
    """
    # Check if we need to reload
    if not st.session_state.get('force_reload_tracuu', False):
        # Use cached data if available
        if 'tracuu_last_render' in st.session_state:
            cached_time = st.session_state.tracuu_last_render
            if (time.time() - cached_time) < 1.0:  # Cache for 1 second
                return  # Skip re-render
    
    st.session_state.tracuu_last_render = time.time()
    st.session_state.force_reload_tracuu = False
    
    # Rest of your existing code...
    if 'tracuu_selected' not in st.session_state:
        st.session_state.tracuu_selected = []
    
    st.markdown("""
        <style>
            header[data-testid="stHeader"] {
                background: transparent !important;
                height: 0px !important;
                pointer-events: none;
            }
            .block-container {
                padding-top: 0.5rem !important;
            }
            .studio-title-bar {
                display: flex;
                align-items: center;
                justify-content: space-between;
                padding: 12px 20px;
                background: #ffffff;
                border: 1px solid #e5e7eb;
                border-left: 5px solid #8C1515;
                border-radius: 12px;
                margin-bottom: 14px;
                box-shadow: 0 1px 4px rgba(0, 0, 0, 0.04);
            }
            .studio-title {
                font-size: 1.22rem;
                font-weight: 700;
                color: #111827;
                display: flex;
                align-items: center;
                gap: 12px;
            }
            .studio-subtitle {
                font-size: 0.82rem;
                color: #8C1515;
                font-weight: 600;
                text-transform: uppercase;
                letter-spacing: 0.8px;
            }
            /* High-contrast sidebar inputs and file uploader on white surfaces */
            [data-testid="stSidebar"] [data-testid="stFileUploader"] {
                background-color: #ffffff !important;
                border: 1px solid #cbd5e1 !important;
                border-radius: 8px !important;
                padding: 6px !important;
            }
            [data-testid="stSidebar"] [data-testid="stFileUploader"] * {
                color: #0f172a !important;
            }
            [data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {
                background-color: #ffffff !important;
                border: 1.5px dashed #94a3b8 !important;
                border-radius: 8px !important;
            }
            [data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] * {
                color: #0f172a !important;
            }
            [data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] span {
                color: #0f172a !important;
                font-weight: 600 !important;
            }
            [data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] small {
                color: #475569 !important;
                font-weight: 500 !important;
            }
            [data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button {
                background-color: #f1f5f9 !important;
                color: #0f172a !important;
                border: 1px solid #cbd5e1 !important;
                font-weight: 600 !important;
            }
            [data-testid="stSidebar"] [data-testid="stFileUploaderFileData"] {
                background-color: #ffffff !important;
                border: 1px solid #cbd5e1 !important;
                border-radius: 8px !important;
                padding: 8px 12px !important;
                box-shadow: 0 1px 3px rgba(0,0,0,0.06) !important;
            }
            [data-testid="stSidebar"] [data-testid="stFileUploaderFileData"] * {
                color: #0f172a !important;
            }
            [data-testid="stSidebar"] [data-testid="stFileUploaderFileData"] span {
                color: #0f172a !important;
                font-weight: 700 !important;
                font-size: 0.95rem !important;
            }
            [data-testid="stSidebar"] [data-testid="stFileUploaderFileData"] small {
                color: #475569 !important;
                font-weight: 600 !important;
                font-size: 0.82rem !important;
            }
            [data-testid="stSidebar"] [data-testid="stFileUploaderFileData"] svg {
                fill: #8C1515 !important;
                color: #8C1515 !important;
            }
            [data-testid="stSidebar"] [data-testid="stFileUploaderDeleteBtn"] button {
                color: #8C1515 !important;
            }
            [data-testid="stSidebar"] input,
            [data-testid="stSidebar"] [data-baseweb="input"] input {
                color: #111827 !important;
                background-color: #ffffff !important;
                border: 1px solid #cbd5e1 !important;
                font-weight: 600 !important;
            }
        </style>
        
        <div style="display: flex; justify-content: space-between; align-items: center; padding: 6px 4px; margin-bottom: 8px; font-size: 0.85rem; color: #64748b;">
            <span>📐 <strong>3D Surgical Studio</strong> • Three.js Defect Measurement & Custom Flap Drafting</span>
            <span style="color: #8C1515; font-weight: 600; font-size: 0.78rem; background: #fef2f2; padding: 3px 10px; border-radius: 12px; border: 1px solid #fecaca;">Interactive Topography Active</span>
        </div>
    """, unsafe_allow_html=True)
    if 'scale_factor' not in st.session_state:
        st.session_state['scale_factor'] = 1.0
    # --- SIDEBAR: CLINICAL GUIDE ---
    with st.sidebar:
        render_user_info_sidebar()
        st.header("📐 3D Studio Guide")
        st.markdown("""
        **Drawing Tools:**
        - 🖱️ **View**: Rotate and zoom
        - 🖌️ **Brush**: Freehand drawing (adjustable width)
        - 🧹 **Eraser**: Remove markings
        - 📏 **Line**: Straight surgical lines
        - 📍 **Annotation**: Colored markers with notes
        
        **Measurement Guide:**
        - 📐 **Distance**: Click 2 points (red markers)
        - 📊 **Angle**: 3-step process (A ➔ Vertex B ➔ C)
        - 📐 **Area**: Draw closed loop for flap area (mm²)
        
        **UI Controls:**
        - Click tool twice to toggle settings panel
        - Click "−" button to collapse navigation panel
        - Drag annotation headers to reposition
        """)
    # --- MAIN AREA ---
    pipe_res = st.session_state.get("pipeline_result")
    if pipe_res is not None and ("mesh" in pipe_res or pipe_res.get("recon_obj_text")):
        # Nạp dữ liệu mô hình từ pipeline 1:1 mm
        recon_obj_text = pipe_res.get("recon_obj_text") or ""
        obj_p = pipe_res.get("texture_bundle_info", {}).get("obj_path") or pipe_res.get("out_mesh_path")
        recon_obj_text = ensure_valid_obj_content(recon_obj_text, mesh=pipe_res.get("mesh"), obj_path=obj_p)
        mtl_content = pipe_res.get("texture_bundle_info", {}).get("mtl_content", "")
        tex_b64 = pipe_res.get("texture_bundle_info", {}).get("texture_base64", "")
        if not mtl_content:
            mtl_p = pipe_res.get("texture_bundle_info", {}).get("mtl_path")
            if mtl_p and os.path.exists(mtl_p):
                try:
                    with open(mtl_p, "r", encoding="utf-8", errors="ignore") as fm:
                        mtl_content = fm.read()
                except Exception:
                    mtl_content = ""
        if not tex_b64:
            tex_p = pipe_res.get("texture_bundle_info", {}).get("texture_path")
            if tex_p and os.path.exists(tex_p):
                try:
                    with open(tex_p, "rb") as ft:
                        tex_b64 = make_web_safe_b64(base64.b64encode(ft.read()).decode("utf-8"), max_dim=2048)
                except Exception:
                    tex_b64 = ""
        render_studio_viewer(
            obj_text=recon_obj_text,
            mtl_text=mtl_content,
            scale_factor=1.0,
            height=780,
            texture_b64=tex_b64,
            mesh=pipe_res.get("mesh"),
        )
    else:
        st.markdown(
            """
            <div style="background: rgba(15, 23, 42, 0.04); border: 1.5px dashed #94a3b8; border-radius: 12px; padding: 28px; text-align: center; margin: 18px 0;">
                <div style="font-size: 36px; margin-bottom: 8px;">📐</div>
                <div style="font-weight: 700; color: #1e293b; font-size: 1.15rem; margin-bottom: 6px;">3D Surgical Planning Studio (VSP & Flap)</div>
                <div style="font-size: 0.9rem; color: #64748b; max-width: 620px; margin: 0 auto 16px auto; line-height: 1.6;">
                    Hệ thống hoạt động theo giao thức khép kín <strong>Single Source of Truth (Chuẩn 1:1 mm)</strong>.<br>
                    Mô hình 3D được tự động tính toán từ video quét khuôn mặt phối hợp thước đo ArUco ở <strong>Tab 1</strong>, đảm bảo độ chính xác giải phẫu tuyệt đối và loại bỏ hoàn toàn sai số tỉ lệ từ tệp ngoài.
                </div>
                <div style="background: #ffffff; border: 1px solid #e2e8f0; border-radius: 8px; padding: 14px 20px; display: inline-block; text-align: left; box-shadow: 0 2px 4px rgba(0,0,0,0.03);">
                    <div style="color: #0284c7; font-weight: 600; font-size: 0.9rem; margin-bottom: 6px;">📋 Hướng Dẫn Kích Hoạt:</div>
                    <ol style="margin: 0; padding-left: 20px; color: #334155; font-size: 0.85rem; line-height: 1.7;">
                        <li>Chuyển sang <strong>Tab 1: 🚀 Bảng Phục Dựng & Trình Xem 3D</strong>.</li>
                        <li>Tải lên video bệnh nhân hoặc chọn video mẫu có ArUco Marker.</li>
                        <li>Bấm <strong>▶️ BẮT ĐẦU PHỤC DỰNG 3D KHUÔN MẶT</strong>.</li>
                        <li>Sau khi hoàn tất, quay lại đây để tiến hành phác thảo vạt da và đo đạc phẫu thuật.</li>
                    </ol>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("""
        ### HIDU Surgical Planning Studio
        
        **Professional Features:**
        - ✨ Smooth continuous surface drawing
        - 📍 Draggable colored annotations
        - 📏 Distance & angle measurements
        - 📐 **Skin Flap Area Calculation** (mm²)
        - 🏷️ Draggable floating labels with delete
        - 📄 PDF export with 3 views + data
        - 💾 Save/Load projects (.json)
        - 🎨 Medical color coding
        - 📱 iPad & touch optimized
        - 🎛️ Collapsible UI
        
        **Optimized for:**
        - **Skin Flap Surgery** (area calculation)
        - Rhinoplasty planning
        - Facial reconstructive surgery
        - Tumor excision planning
        - Maxillofacial procedures
        - Pre-operative documentation
        """)
if __name__ == '__main__':
    try:
        st.set_page_config(layout='wide', page_title='ArUco 3D Studio', initial_sidebar_state='collapsed')
    except Exception:
        pass
    show()
