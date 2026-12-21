"""
Module Phòng Hội Chẩn Trực Tuyến (Chat + Voice & Webcam WebRTC + Jitsi Meet dự phòng)
Tự đóng gói HTML/CSS/JS nhúng trực tiếp vào 3D Live Consultation Viewer & Host Studio.
Hoạt động không cần server trung gian hay API key trả phí nhờ signaling qua bridge sẵn có:
  - GET  /live_chat?token=...&since=...
  - POST /live_chat
  - POST /rtc_signal
  - GET  /rtc_poll?token=...&pid=...
"""

import json


def build_live_meet_widget_html(lang: str = "vi") -> str:
    """Return a standalone <style>+<script> widget providing Chat, Voice, and Webcam."""
    is_en = (lang or "vi").lower().startswith("en")
    labels = {
        "title": "Consultation Room" if is_en else "Phòng Hội Chẩn",
        "chat": "Chat",
        "micOn": "Mic" if is_en else "Mic",
        "micMuted": "Muted" if is_en else "Tắt mic",
        "camOn": "Cam" if is_en else "Cam",
        "camOff": "Cam off" if is_en else "Tắt cam",
        "leave": "Leave" if is_en else "Rời gọi",
        "namePh": "Your name (e.g. Dr. Lee)" if is_en else "Tên bác sĩ (VD: BS. Minh)",
        "msgPh": "Type message... (Enter)" if is_en else "Nhập tin nhắn hội chẩn... (Enter)",
        "send": "Send" if is_en else "Gửi",
        "host": "HOST" if is_en else "CHỦ TRÌ",
        "guest": "DR" if is_en else "BS",
        "you": "You" if is_en else "Bạn",
        "jitsi": "Meet" if is_en else "Meet",
        "jitsiTitle": "Open Jitsi Meet (6+ doctors / hospital firewall)" if is_en else "Mở Jitsi Meet (6+ người / mạng chặn P2P)",
        "emptyChat": "No messages yet. Say hello or share surgical notes!" if is_en else "Chưa có tin nhắn. Hãy trao đổi phác đồ phẫu thuật tại đây!",
        "inCall": "In call" if is_en else "Đang gọi",
        "openTab": "↗ Open Mic/Cam Tab" if is_en else "↗ Mở tab Mic/Cam",
        "iframeBlocked": (
            "Browser blocked mic/cam inside Streamlit frame. Click below to join with full audio & video:"
            if is_en
            else "Trình duyệt chặn Mic/Cam trong khung Streamlit. Bấm bên dưới để mở tab riêng có đủ tiếng & hình:"
        ),
        "httpWarn": (
            "Mic/Webcam requires HTTPS or localhost. Use the Cloudflare HTTPS link or Jitsi Meet."
            if is_en
            else "Mic/Webcam cần kết nối HTTPS hoặc localhost. Hãy dùng link Cloudflare HTTPS hoặc Jitsi Meet."
        ),
        "noSession": (
            "Start Live Broadcast first to enable Chat, Voice & Webcam."
            if is_en
            else "Hãy bật Phát Live trước để sử dụng Chat, Voice & Webcam."
        ),
        "micErr": (
            "Unable to access mic/camera. Please allow browser permission."
            if is_en
            else "Không thể truy cập Mic/Camera. Vui lòng cấp quyền trên trình duyệt."
        ),
        "connectedAudioOnly": (
            "Camera unavailable — joined with voice only."
            if is_en
            else "Không có camera — đã tham gia bằng giọng nói."
        ),
        "chips": (
            ["👍 Agreed", "🔍 Zoom nose", "📏 Check meas", "✏️ New Edit"]
            if is_en
            else ["👍 Đồng ý", "🔍 Zoom mũi", "📏 Kiểm tra đo", "✏️ Xem Edit"]
        ),
        "peers": "participants" if is_en else "đang gọi",
        "minimize": "Hide video" if is_en else "Thu gọn hình",
        "expand": "Show video" if is_en else "Hiện hình",
        "camHint": "Camera off" if is_en else "Đã tắt cam",
    }
    labels_json = json.dumps(labels, ensure_ascii=False)

    return f"""
<style id="aruco-live-meet-css">
  #lm-dock {{
    position: fixed;
    bottom: 14px;
    right: 14px;
    z-index: 10020;
    display: none;
    align-items: center;
    gap: 6px;
    background: rgba(15, 23, 42, 0.92);
    backdrop-filter: blur(14px);
    -webkit-backdrop-filter: blur(14px);
    border: 1px solid rgba(56, 189, 248, 0.42);
    border-radius: 999px;
    padding: 5px 8px;
    box-shadow: 0 10px 28px rgba(0, 0, 0, 0.45);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    color: #f8fafc;
  }}
  .lm-btn {{
    display: inline-flex;
    align-items: center;
    gap: 5px;
    border: 1px solid rgba(148, 163, 184, 0.32);
    background: rgba(30, 41, 59, 0.88);
    color: #e2e8f0;
    border-radius: 999px;
    padding: 6px 11px;
    font-size: 11.5px;
    font-weight: 700;
    cursor: pointer;
    position: relative;
    white-space: nowrap;
    transition: all 0.16s ease;
  }}
  .lm-btn:hover {{ background: rgba(51, 65, 85, 0.96); border-color: rgba(125, 211, 252, 0.6); }}
  .lm-btn.active-ok {{ background: rgba(16, 185, 129, 0.24); border-color: #10b981; color: #6ee7b7; }}
  .lm-btn.active-chat {{ background: rgba(56, 189, 248, 0.24); border-color: #38bdf8; color: #bae6fd; }}
  .lm-btn.muted {{ background: rgba(239, 68, 68, 0.22); border-color: #ef4444; color: #fca5a5; }}
  .lm-btn.leave {{ background: #dc2626; border-color: #ef4444; color: #fff; padding: 6px 10px; }}
  .lm-btn.leave:hover {{ background: #b91c1c; }}
  .lm-badge {{
    position: absolute;
    top: -5px;
    right: -4px;
    min-width: 17px;
    height: 17px;
    padding: 0 4px;
    border-radius: 999px;
    background: #ef4444;
    color: #fff;
    font-size: 10px;
    font-weight: 800;
    display: none;
    align-items: center;
    justify-content: center;
    box-shadow: 0 2px 6px rgba(239, 68, 68, 0.55);
  }}
  .lm-badge.show {{ display: inline-flex; }}

  /* Notice banner (permission / HTTPS / audio fallback) */
  #lm-notice {{
    position: fixed;
    bottom: 62px;
    right: 14px;
    z-index: 10022;
    display: none;
    max-width: 310px;
    background: rgba(15, 23, 42, 0.96);
    border: 1px solid rgba(251, 191, 36, 0.6);
    border-radius: 12px;
    padding: 10px 12px;
    color: #fef3c7;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    font-size: 11.5px;
    line-height: 1.45;
    box-shadow: 0 12px 30px rgba(0, 0, 0, 0.55);
  }}
  #lm-notice a, #lm-notice button.lm-notice-act {{
    display: inline-block;
    margin-top: 7px;
    margin-right: 6px;
    background: linear-gradient(135deg, #2563eb, #0ea5e9);
    color: #fff;
    text-decoration: none;
    border: none;
    border-radius: 7px;
    padding: 5px 10px;
    font-size: 11px;
    font-weight: 700;
    cursor: pointer;
  }}

  /* Floating Google Meet-style Video Grid */
  #lm-video-grid {{
    position: fixed;
    top: 56px;
    right: 14px;
    z-index: 10018;
    display: none;
    flex-direction: column;
    gap: 8px;
    width: 196px;
    max-height: calc(100vh - 140px);
    overflow-y: auto;
    padding: 8px;
    background: rgba(15, 23, 42, 0.88);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    border: 1px solid rgba(148, 163, 184, 0.3);
    border-radius: 14px;
    box-shadow: 0 14px 36px rgba(0, 0, 0, 0.5);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  }}
  #lm-video-grid.has-tiles {{ display: flex; }}
  #lm-video-grid.collapsed .lm-tile-wrap {{ display: none; }}
  .lm-vg-hdr {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    font-size: 10.5px;
    font-weight: 700;
    color: #cbd5e1;
    gap: 6px;
  }}
  .lm-vg-toggle {{
    background: rgba(51, 65, 85, 0.75);
    border: 1px solid rgba(148, 163, 184, 0.3);
    color: #e2e8f0;
    border-radius: 6px;
    padding: 2px 6px;
    font-size: 10px;
    cursor: pointer;
  }}
  .lm-tile-wrap {{
    display: flex;
    flex-direction: column;
    gap: 7px;
  }}
  .lm-tile {{
    position: relative;
    width: 100%;
    aspect-ratio: 4 / 3;
    background: #0f172a;
    border: 2px solid rgba(148, 163, 184, 0.28);
    border-radius: 10px;
    overflow: hidden;
    transition: border-color 0.14s ease, box-shadow 0.14s ease;
  }}
  .lm-tile.speaking {{
    border-color: #10b981;
    box-shadow: 0 0 0 2px rgba(16, 185, 129, 0.45), 0 0 14px rgba(16, 185, 129, 0.45);
  }}
  .lm-tile video {{
    width: 100%;
    height: 100%;
    object-fit: cover;
    display: block;
    background: #0b1120;
  }}
  .lm-tile.local video {{ transform: scaleX(-1); }}
  .lm-avatar {{
    position: absolute;
    inset: 0;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    gap: 4px;
    background: linear-gradient(135deg, #1e293b, #0f172a);
    color: #e2e8f0;
  }}
  .lm-avatar-circle {{
    width: 44px;
    height: 44px;
    border-radius: 50%;
    background: linear-gradient(135deg, #2563eb, #7c3aed);
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 16px;
    font-weight: 800;
    color: #fff;
  }}
  .lm-tile-meta {{
    position: absolute;
    left: 5px;
    right: 5px;
    bottom: 5px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 4px;
    pointer-events: none;
  }}
  .lm-tile-name {{
    background: rgba(2, 6, 23, 0.78);
    color: #f8fafc;
    border-radius: 5px;
    padding: 2px 6px;
    font-size: 10px;
    font-weight: 700;
    max-width: 132px;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }}
  .lm-tile-role {{
    color: #fde047;
    margin-right: 3px;
  }}
  .lm-tile-mic {{
    background: rgba(2, 6, 23, 0.78);
    border-radius: 5px;
    padding: 2px 4px;
    font-size: 10px;
  }}

  /* Slide-over Consultation Chat Drawer */
  #lm-chat-drawer {{
    position: fixed;
    right: 14px;
    bottom: 62px;
    width: 310px;
    max-width: calc(100vw - 24px);
    height: 420px;
    max-height: calc(100vh - 132px);
    z-index: 10021;
    display: none;
    flex-direction: column;
    background: rgba(15, 23, 42, 0.96);
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    border: 1px solid rgba(56, 189, 248, 0.45);
    border-radius: 14px;
    overflow: hidden;
    box-shadow: 0 18px 44px rgba(0, 0, 0, 0.55);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    color: #f8fafc;
  }}
  #lm-chat-drawer.open {{ display: flex; }}
  .lm-chat-hdr {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 6px;
    padding: 9px 11px;
    background: rgba(30, 41, 59, 0.9);
    border-bottom: 1px solid rgba(148, 163, 184, 0.22);
  }}
  .lm-chat-title {{
    font-size: 12px;
    font-weight: 800;
    color: #bae6fd;
    display: flex;
    align-items: center;
    gap: 6px;
  }}
  .lm-hdr-actions {{ display: flex; align-items: center; gap: 5px; }}
  .lm-hdr-btn {{
    background: rgba(51, 65, 85, 0.8);
    border: 1px solid rgba(148, 163, 184, 0.3);
    color: #e2e8f0;
    border-radius: 7px;
    padding: 3px 7px;
    font-size: 10.5px;
    font-weight: 700;
    cursor: pointer;
    text-decoration: none;
  }}
  .lm-hdr-btn:hover {{ background: rgba(71, 85, 105, 0.95); }}
  .lm-name-row {{
    padding: 6px 10px;
    border-bottom: 1px solid rgba(148, 163, 184, 0.16);
    background: rgba(15, 23, 42, 0.65);
    display: flex;
    align-items: center;
    gap: 6px;
  }}
  .lm-name-row input {{
    flex: 1;
    background: rgba(30, 41, 59, 0.85);
    border: 1px solid rgba(148, 163, 184, 0.28);
    color: #f8fafc;
    border-radius: 7px;
    padding: 5px 8px;
    font-size: 11px;
    outline: none;
  }}
  .lm-chat-feed {{
    flex: 1;
    overflow-y: auto;
    padding: 10px;
    display: flex;
    flex-direction: column;
    gap: 7px;
  }}
  .lm-msg {{
    display: flex;
    flex-direction: column;
    max-width: 88%;
  }}
  .lm-msg.mine {{ align-self: flex-end; align-items: flex-end; }}
  .lm-msg.other {{ align-self: flex-start; align-items: flex-start; }}
  .lm-msg.sys {{
    align-self: center;
    max-width: 96%;
    background: rgba(139, 92, 246, 0.18);
    border: 1px solid rgba(167, 139, 250, 0.35);
    color: #ddd6fe;
    border-radius: 999px;
    padding: 3px 10px;
    font-size: 10px;
    text-align: center;
  }}
  .lm-msg-meta {{
    font-size: 9.5px;
    color: #94a3b8;
    margin-bottom: 2px;
    padding: 0 2px;
  }}
  .lm-msg-bubble {{
    padding: 6px 10px;
    border-radius: 11px;
    font-size: 11.5px;
    line-height: 1.4;
    word-break: break-word;
    white-space: pre-wrap;
  }}
  .lm-msg.mine .lm-msg-bubble {{
    background: linear-gradient(135deg, #2563eb, #0284c7);
    color: #fff;
    border-bottom-right-radius: 3px;
  }}
  .lm-msg.other .lm-msg-bubble {{
    background: rgba(30, 41, 59, 0.95);
    border: 1px solid rgba(148, 163, 184, 0.25);
    color: #f1f5f9;
    border-bottom-left-radius: 3px;
  }}
  .lm-chips {{
    display: flex;
    gap: 5px;
    padding: 5px 8px;
    overflow-x: auto;
    border-top: 1px solid rgba(148, 163, 184, 0.14);
    background: rgba(15, 23, 42, 0.55);
  }}
  .lm-chip {{
    flex: 0 0 auto;
    background: rgba(30, 41, 59, 0.9);
    border: 1px solid rgba(148, 163, 184, 0.28);
    color: #cbd5e1;
    border-radius: 999px;
    padding: 3px 8px;
    font-size: 10px;
    font-weight: 600;
    cursor: pointer;
    white-space: nowrap;
  }}
  .lm-chip:hover {{ border-color: #38bdf8; color: #fff; }}
  .lm-chat-input-row {{
    display: flex;
    gap: 6px;
    padding: 8px;
    border-top: 1px solid rgba(148, 163, 184, 0.22);
    background: rgba(30, 41, 59, 0.85);
  }}
  .lm-chat-input-row input {{
    flex: 1;
    min-width: 0;
    background: rgba(15, 23, 42, 0.92);
    border: 1px solid rgba(148, 163, 184, 0.3);
    color: #f8fafc;
    border-radius: 8px;
    padding: 6px 9px;
    font-size: 11.5px;
    outline: none;
  }}
  .lm-chat-input-row button {{
    background: linear-gradient(135deg, #2563eb, #0ea5e9);
    border: none;
    color: #fff;
    border-radius: 8px;
    padding: 6px 11px;
    font-size: 11.5px;
    font-weight: 700;
    cursor: pointer;
  }}

  @media (max-width: 719px) {{
    #lm-dock {{
      bottom: 10px;
      right: 8px;
      padding: 4px 6px;
      gap: 4px;
    }}
    body.lm-sketch-open #lm-dock {{
      top: 52px;
      bottom: auto;
      right: 8px;
    }}
    .lm-btn {{ padding: 5px 8px; font-size: 10.5px; }}
    #lm-video-grid {{
      top: 96px;
      right: 8px;
      width: 148px;
      padding: 6px;
    }}
    #lm-chat-drawer {{
      left: 8px;
      right: 8px;
      width: auto;
      bottom: 58px;
      height: 52vh;
    }}
    #lm-notice {{
      left: 8px;
      right: 8px;
      max-width: none;
      bottom: 58px;
    }}
  }}
</style>

<script id="aruco-live-meet-js">
(function() {{
  if (window.__arucoLiveMeetInit) return;
  window.__arucoLiveMeetInit = true;

  const L = {labels_json};
  const liveCfg = window.LIVE_VIEWER_CONFIG || {{ isViewer: false, isHostRoom: false, token: '' }};
  const isViewer = !!liveCfg.isViewer;
  const isHostRoom = !!liveCfg.isHostRoom;
  const isHostRole = (!isViewer) || isHostRoom;
  const bridgePort = (typeof STUDIO_BRIDGE_PORT !== 'undefined' && STUDIO_BRIDGE_PORT) ? STUDIO_BRIDGE_PORT : 28501;
  const apiBase = isViewer ? '' : ('http://127.0.0.1:' + bridgePort);
  const inIframe = (function() {{ try {{ return window.self !== window.top; }} catch (e) {{ return true; }} }})();

  const RTC_CFG = {{
    iceServers: [
      {{ urls: 'stun:stun.l.google.com:19302' }},
      {{ urls: 'stun:stun1.l.google.com:19302' }},
      {{ urls: 'stun:stun2.l.google.com:19302' }}
    ]
  }};

  const myPeerId = (function() {{
    try {{
      let id = sessionStorage.getItem('aruco_meet_pid');
      if (!id) {{
        id = (isHostRole ? 'h_' : 'g_') + Math.random().toString(36).slice(2, 10);
        sessionStorage.setItem('aruco_meet_pid', id);
      }}
      return id;
    }} catch (e) {{
      return (isHostRole ? 'h_' : 'g_') + Math.random().toString(36).slice(2, 10);
    }}
  }})();

  let roomToken = (liveCfg.token || '').toUpperCase();
  let sessionActive = isViewer;
  let hostOpenUrl = '';
  let chatOpen = false;
  let chatMessages = [];
  let chatSeenCount = 0;
  let lastChatId = 0;
  let knownChatCount = 0;

  let inCall = false;
  let localStream = null;
  let micEnabled = false;
  let camEnabled = false;
  let rtcPollTimer = null;
  let rtcPollInFlight = false;
  const pcs = {{}};          // peerId -> RTCPeerConnection
  const remoteMeta = {{}};   // peerId -> {{ name, role, audio, video }}
  const remoteStreams = {{}};// peerId -> MediaStream
  const audioAnalysers = {{}};
  let videoGridCollapsed = false;

  // Build DOM
  const dock = document.createElement('div');
  dock.id = 'lm-dock';
  dock.innerHTML = `
    <button type="button" class="lm-btn" id="lm-btn-mic" title="Mic">🎙️ <span id="lm-mic-lbl">${{L.micOn}}</span></button>
    <button type="button" class="lm-btn" id="lm-btn-cam" title="Webcam">📹 <span id="lm-cam-lbl">${{L.camOn}}</span></button>
    <button type="button" class="lm-btn" id="lm-btn-chat" title="Chat">💬 <span>${{L.chat}}</span><span class="lm-badge" id="lm-chat-badge">0</span></button>
    <button type="button" class="lm-btn leave" id="lm-btn-leave" style="display:none;" title="${{L.leave}}">📞</button>
  `;
  document.body.appendChild(dock);

  const notice = document.createElement('div');
  notice.id = 'lm-notice';
  document.body.appendChild(notice);

  const videoGrid = document.createElement('div');
  videoGrid.id = 'lm-video-grid';
  videoGrid.innerHTML = `
    <div class="lm-vg-hdr">
      <span id="lm-vg-count">📹 0</span>
      <button type="button" class="lm-vg-toggle" id="lm-vg-toggle">${{L.minimize}}</button>
    </div>
    <div class="lm-tile-wrap" id="lm-tile-wrap"></div>
  `;
  document.body.appendChild(videoGrid);

  const chatDrawer = document.createElement('div');
  chatDrawer.id = 'lm-chat-drawer';
  const chipsHtml = (L.chips || []).map(c => `<button type="button" class="lm-chip" data-chip="${{c.replace(/"/g, '&quot;')}}">${{c}}</button>`).join('');
  chatDrawer.innerHTML = `
    <div class="lm-chat-hdr">
      <div class="lm-chat-title">💬 ${{L.title}} <span id="lm-call-pill" style="font-size:10px;color:#6ee7b7;font-weight:700;"></span></div>
      <div class="lm-hdr-actions">
        <a id="lm-jitsi-link" href="#" target="_blank" rel="noopener" class="lm-hdr-btn" title="${{L.jitsiTitle}}">↗ ${{L.jitsi}}</a>
        <button type="button" class="lm-hdr-btn" id="lm-chat-close">✕</button>
      </div>
    </div>
    <div class="lm-name-row">
      <input type="text" id="lm-author-name" placeholder="${{L.namePh}}" maxlength="40" />
    </div>
    <div class="lm-chat-feed" id="lm-chat-feed">
      <div style="color:#64748b;font-size:11px;text-align:center;margin-top:24px;">${{L.emptyChat}}</div>
    </div>
    <div class="lm-chips">${{chipsHtml}}</div>
    <div class="lm-chat-input-row">
      <input type="text" id="lm-chat-input" placeholder="${{L.msgPh}}" maxlength="800" autocomplete="off" />
      <button type="button" id="lm-chat-send">${{L.send}}</button>
    </div>
  `;
  document.body.appendChild(chatDrawer);

  // Sync author name with Sketch Bar if present
  const nameInput = document.getElementById('lm-author-name');
  function getMyName() {{
    const v = (nameInput && nameInput.value ? nameInput.value.trim() : '');
    if (v) return v;
    return isHostRole ? L.host : L.guest;
  }}
  try {{
    const saved = localStorage.getItem('aruco_viewer_author_name');
    if (saved && nameInput) nameInput.value = saved;
    if (nameInput) {{
      nameInput.addEventListener('input', () => {{
        try {{ localStorage.setItem('aruco_viewer_author_name', nameInput.value); }} catch (e) {{}}
        const sk = document.getElementById('viewer-author-name');
        if (sk && sk.value !== nameInput.value) sk.value = nameInput.value;
      }});
    }}
  }} catch (e) {{}}

  // Avoid mobile overlap with Sketch bar
  const sketchObs = new MutationObserver(() => {{
    const skBar = document.getElementById('viewer-sketch-bar');
    const isOpen = !!(skBar && skBar.style.display && skBar.style.display !== 'none');
    document.body.classList.toggle('lm-sketch-open', isOpen);
  }});
  sketchObs.observe(document.body, {{ childList: true, subtree: true, attributes: true, attributeFilter: ['style'] }});

  function updateJitsiHref() {{
    const jl = document.getElementById('lm-jitsi-link');
    if (!jl) return;
    const tok = (roomToken || 'ROOM').replace(/[^A-Z0-9]/gi, '').toUpperCase();
    jl.href = 'https://meet.jit.si/ArUcoVSP-' + tok;
  }}
  updateJitsiHref();

  let noticeTimer = null;
  function showNotice(htmlMsg, timeoutMs) {{
    notice.innerHTML = htmlMsg + '<button type="button" class="lm-hdr-btn" style="position:absolute;top:6px;right:6px;padding:1px 5px;" onclick="document.getElementById(\\'lm-notice\\').style.display=\\'none\\'">✕</button>';
    notice.style.display = 'block';
    if (noticeTimer) clearTimeout(noticeTimer);
    if (timeoutMs) {{
      noticeTimer = setTimeout(() => {{ notice.style.display = 'none'; }}, timeoutMs);
    }}
  }}

  function escHtml(s) {{
    return String(s || '').replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
  }}

  // ==================== CHAT ====================
  function updateChatBadge() {{
    const badge = document.getElementById('lm-chat-badge');
    if (!badge) return;
    if (chatOpen) {{
      chatSeenCount = Math.max(chatSeenCount, knownChatCount, chatMessages.length);
      badge.classList.remove('show');
      return;
    }}
    const unread = Math.max(0, knownChatCount - chatSeenCount);
    if (unread > 0) {{
      badge.innerText = unread > 99 ? '99+' : String(unread);
      badge.classList.add('show');
    }} else {{
      badge.classList.remove('show');
    }}
  }}

  function renderChatMessages() {{
    const feed = document.getElementById('lm-chat-feed');
    if (!feed) return;
    if (!chatMessages.length) {{
      feed.innerHTML = `<div style="color:#64748b;font-size:11px;text-align:center;margin-top:24px;">${{L.emptyChat}}</div>`;
      return;
    }}
    const nearBottom = (feed.scrollHeight - feed.scrollTop - feed.clientHeight) < 70;
    feed.innerHTML = chatMessages.map(m => {{
      if (m.type === 'system') {{
        return `<div class="lm-msg sys">${{escHtml(m.text)}} <span style="opacity:0.65;">• ${{escHtml(m.timestamp || '')}}</span></div>`;
      }}
      const mine = m.senderId === myPeerId;
      const roleTag = m.role === 'host' ? `<span style="color:#fde047;font-weight:700;">[${{L.host}}]</span> ` : '';
      const who = mine ? L.you : escHtml(m.author || L.guest);
      return `
        <div class="lm-msg ${{mine ? 'mine' : 'other'}}">
          <div class="lm-msg-meta">${{roleTag}}${{who}} • ${{escHtml(m.timestamp || '')}}</div>
          <div class="lm-msg-bubble">${{escHtml(m.text)}}</div>
        </div>
      `;
    }}).join('');
    if (nearBottom || chatMessages.length <= 2) {{
      feed.scrollTop = feed.scrollHeight;
    }}
  }}

  function fetchChat() {{
    if (!roomToken) return;
    fetch(apiBase + '/live_chat?token=' + encodeURIComponent(roomToken) + '&since=' + lastChatId, {{ cache: 'no-store' }})
      .then(r => r.ok ? r.json() : null)
      .then(res => {{
        if (!res || !res.active) return;
        const incoming = Array.isArray(res.messages) ? res.messages : [];
        if (incoming.length) {{
          incoming.forEach(m => {{
            const mid = Number(m.id || 0);
            if (mid > lastChatId) {{
              lastChatId = mid;
              chatMessages.push(m);
            }}
          }});
          if (chatMessages.length > 200) chatMessages = chatMessages.slice(-200);
          renderChatMessages();
        }}
        if (typeof res.total === 'number') knownChatCount = res.total;
        updateChatBadge();
      }})
      .catch(() => {{}});
  }}

  function sendChatMessage(rawText) {{
    const txt = String(rawText || '').trim();
    if (!txt) return;
    if (!sessionActive || !roomToken) {{
      showNotice(L.noSession, 3500);
      return;
    }}
    fetch(apiBase + '/live_chat', {{
      method: 'POST',
      headers: {{ 'Content-Type': 'application/json' }},
      body: JSON.stringify({{
        token: roomToken,
        senderId: myPeerId,
        author: getMyName(),
        role: isHostRole ? 'host' : 'guest',
        text: txt
      }})
    }})
    .then(r => r.ok ? r.json() : null)
    .then(res => {{
      if (res && res.status === 'ok' && res.message) {{
        const mid = Number(res.message.id || 0);
        if (mid > lastChatId) {{
          lastChatId = mid;
          chatMessages.push(res.message);
          if (chatMessages.length > 200) chatMessages = chatMessages.slice(-200);
          knownChatCount = Math.max(knownChatCount + 1, chatMessages.length);
          chatSeenCount = knownChatCount;
          renderChatMessages();
          updateChatBadge();
        }}
      }}
    }})
    .catch(() => {{}});
  }}

  document.getElementById('lm-btn-chat').onclick = function() {{
    chatOpen = !chatOpen;
    chatDrawer.classList.toggle('open', chatOpen);
    this.classList.toggle('active-chat', chatOpen);
    if (chatOpen) {{
      fetchChat();
      chatSeenCount = Math.max(knownChatCount, chatMessages.length);
      updateChatBadge();
      setTimeout(() => {{
        const inp = document.getElementById('lm-chat-input');
        if (inp) inp.focus();
      }}, 80);
    }}
  }};
  document.getElementById('lm-chat-close').onclick = function() {{
    chatOpen = false;
    chatDrawer.classList.remove('open');
    document.getElementById('lm-btn-chat').classList.remove('active-chat');
  }};
  document.getElementById('lm-chat-send').onclick = function() {{
    const inp = document.getElementById('lm-chat-input');
    if (inp && inp.value.trim()) {{
      sendChatMessage(inp.value);
      inp.value = '';
    }}
  }};
  document.getElementById('lm-chat-input').addEventListener('keydown', (e) => {{
    if (e.key === 'Enter' && !e.shiftKey) {{
      e.preventDefault();
      document.getElementById('lm-chat-send').click();
    }}
  }});
  chatDrawer.querySelectorAll('.lm-chip').forEach(btn => {{
    btn.addEventListener('click', () => sendChatMessage(btn.getAttribute('data-chip')));
  }});

  // ==================== WEBRTC VOICE & WEBCAM ====================
  function updateCallButtons() {{
    const micBtn = document.getElementById('lm-btn-mic');
    const camBtn = document.getElementById('lm-btn-cam');
    const leaveBtn = document.getElementById('lm-btn-leave');
    const micLbl = document.getElementById('lm-mic-lbl');
    const camLbl = document.getElementById('lm-cam-lbl');

    micBtn.classList.toggle('active-ok', inCall && micEnabled);
    micBtn.classList.toggle('muted', inCall && !micEnabled);
    micLbl.innerText = inCall ? (micEnabled ? L.micOn : L.micMuted) : L.micOn;

    camBtn.classList.toggle('active-ok', inCall && camEnabled);
    camBtn.classList.toggle('muted', inCall && !camEnabled);
    camLbl.innerText = inCall ? (camEnabled ? L.camOn : L.camOff) : L.camOn;

    leaveBtn.style.display = inCall ? 'inline-flex' : 'none';
  }}

  function initials(name) {{
    const parts = String(name || 'DR').trim().split(/\\s+/);
    if (parts.length >= 2) return (parts[0][0] + parts[parts.length - 1][0]).toUpperCase();
    return String(parts[0] || 'D').slice(0, 2).toUpperCase();
  }}

  function attachSpeakingMonitor(peerId, stream) {{
    try {{
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      if (!AudioCtx || !stream || !stream.getAudioTracks().length) return;
      if (audioAnalysers[peerId]) return;
      const ctx = new AudioCtx();
      const src = ctx.createMediaStreamSource(stream);
      const analyser = ctx.createAnalyser();
      analyser.fftSize = 256;
      src.connect(analyser);
      const data = new Uint8Array(analyser.frequencyBinCount);
      audioAnalysers[peerId] = {{ ctx, analyser, data }};
    }} catch (e) {{}}
  }}

  setInterval(() => {{
    if (!inCall) return;
    Object.keys(audioAnalysers).forEach(pid => {{
      const a = audioAnalysers[pid];
      const tile = document.getElementById('lm-tile-' + pid);
      if (!a || !tile) return;
      try {{
        a.analyser.getByteFrequencyData(a.data);
        let sum = 0;
        for (let i = 0; i < a.data.length; i++) sum += a.data[i];
        const avg = sum / a.data.length;
        const isMuted = (pid === myPeerId) ? !micEnabled : (remoteMeta[pid] && remoteMeta[pid].audio === false);
        tile.classList.toggle('speaking', !isMuted && avg > 18);
      }} catch (e) {{}}
    }});
  }}, 180);

  function renderVideoGrid() {{
    const wrap = document.getElementById('lm-tile-wrap');
    const countEl = document.getElementById('lm-vg-count');
    if (!wrap) return;
    const ids = [];
    if (inCall) ids.push(myPeerId);
    Object.keys(remoteMeta).forEach(pid => {{
      if (pid !== myPeerId && !ids.includes(pid)) ids.push(pid);
    }});

    if (!ids.length) {{
      videoGrid.classList.remove('has-tiles');
      wrap.innerHTML = '';
      if (countEl) countEl.innerText = '📹 0';
      return;
    }}
    videoGrid.classList.add('has-tiles');
    if (countEl) countEl.innerText = '📹 ' + ids.length + ' ' + L.peers;

    // Remove stale tiles
    Array.from(wrap.querySelectorAll('.lm-tile')).forEach(el => {{
      const pid = el.getAttribute('data-pid');
      if (!ids.includes(pid)) el.remove();
    }});

    ids.forEach(pid => {{
      const isLocal = (pid === myPeerId);
      const info = isLocal
        ? {{ name: getMyName(), role: isHostRole ? 'host' : 'guest', audio: micEnabled, video: camEnabled }}
        : (remoteMeta[pid] || {{ name: 'Doctor', role: 'guest', audio: true, video: false }});
      const stream = isLocal ? localStream : remoteStreams[pid];
      const hasLiveVideo = !!(stream && stream.getVideoTracks().some(t => t.readyState === 'live' && t.enabled) && info.video !== false);

      let tile = document.getElementById('lm-tile-' + pid);
      if (!tile) {{
        tile = document.createElement('div');
        tile.id = 'lm-tile-' + pid;
        tile.className = 'lm-tile' + (isLocal ? ' local' : '');
        tile.setAttribute('data-pid', pid);
        tile.innerHTML = `
          <video autoplay playsinline ${{isLocal ? 'muted' : ''}}></video>
          <div class="lm-avatar">
            <div class="lm-avatar-circle"></div>
            <div style="font-size:9.5px;color:#94a3b8;">${{L.camHint}}</div>
          </div>
          <div class="lm-tile-meta">
            <div class="lm-tile-name"></div>
            <div class="lm-tile-mic"></div>
          </div>
        `;
        wrap.appendChild(tile);
      }}
      const vidEl = tile.querySelector('video');
      const avEl = tile.querySelector('.lm-avatar');
      const avCir = tile.querySelector('.lm-avatar-circle');
      const nmEl = tile.querySelector('.lm-tile-name');
      const mcEl = tile.querySelector('.lm-tile-mic');

      if (vidEl && stream && vidEl.srcObject !== stream) {{
        vidEl.srcObject = stream;
        vidEl.play().catch(() => {{}});
      }}
      if (avEl) avEl.style.display = hasLiveVideo ? 'none' : 'flex';
      if (vidEl) vidEl.style.opacity = hasLiveVideo ? '1' : '0';
      if (avCir) avCir.innerText = initials(info.name);
      if (nmEl) {{
        const crown = info.role === 'host' ? '<span class="lm-tile-role">★</span>' : '';
        nmEl.innerHTML = crown + escHtml(isLocal ? (info.name + ' (' + L.you + ')') : info.name);
      }}
      if (mcEl) mcEl.innerText = (info.audio === false) ? '🔇' : '🎙️';
    }});
  }}

  document.getElementById('lm-vg-toggle').onclick = function() {{
    videoGridCollapsed = !videoGridCollapsed;
    videoGrid.classList.toggle('collapsed', videoGridCollapsed);
    this.innerText = videoGridCollapsed ? L.expand : L.minimize;
  }};

  function postSignal(type, toId, payload) {{
    if (!roomToken) return Promise.resolve(null);
    return fetch(apiBase + '/rtc_signal', {{
      method: 'POST',
      headers: {{ 'Content-Type': 'application/json' }},
      body: JSON.stringify({{
        token: roomToken,
        fromId: myPeerId,
        toId: toId || '',
        type: type,
        payload: payload || null,
        name: getMyName(),
        role: isHostRole ? 'host' : 'guest',
        audio: micEnabled,
        video: camEnabled
      }})
    }}).then(r => r.ok ? r.json() : null).catch(() => null);
  }}

  function closePeer(pid) {{
    if (pcs[pid]) {{
      try {{ pcs[pid].close(); }} catch (e) {{}}
      delete pcs[pid];
    }}
    if (audioAnalysers[pid]) {{
      try {{ audioAnalysers[pid].ctx.close(); }} catch (e) {{}}
      delete audioAnalysers[pid];
    }}
    delete remoteStreams[pid];
    delete remoteMeta[pid];
  }}

  function ensurePeerConnection(remoteId) {{
    if (pcs[remoteId]) return pcs[remoteId];
    const pc = new RTCPeerConnection(RTC_CFG);
    pcs[remoteId] = pc;

    if (localStream) {{
      localStream.getTracks().forEach(track => pc.addTrack(track, localStream));
    }}

    pc.onicecandidate = (e) => {{
      if (e.candidate) postSignal('candidate', remoteId, e.candidate);
    }};

    pc.ontrack = (e) => {{
      const stream = (e.streams && e.streams[0]) ? e.streams[0] : new MediaStream([e.track]);
      remoteStreams[remoteId] = stream;
      attachSpeakingMonitor(remoteId, stream);
      renderVideoGrid();
    }};

    pc.onconnectionstatechange = () => {{
      if (pc.connectionState === 'failed' || pc.connectionState === 'closed') {{
        closePeer(remoteId);
        renderVideoGrid();
      }}
    }};

    return pc;
  }}

  function initiateOffer(remoteId) {{
    const pc = ensurePeerConnection(remoteId);
    pc.createOffer()
      .then(offer => pc.setLocalDescription(offer).then(() => offer))
      .then(offer => postSignal('offer', remoteId, offer))
      .catch(() => {{}});
  }}

  function handleSignal(sig) {{
    const fromId = sig.fromId;
    if (!fromId || fromId === myPeerId) return;
    if (sig.name || sig.role || typeof sig.audio === 'boolean' || typeof sig.video === 'boolean') {{
      remoteMeta[fromId] = {{
        name: sig.name || (remoteMeta[fromId] && remoteMeta[fromId].name) || 'Doctor',
        role: sig.role || (remoteMeta[fromId] && remoteMeta[fromId].role) || 'guest',
        audio: typeof sig.audio === 'boolean' ? sig.audio : true,
        video: typeof sig.video === 'boolean' ? sig.video : false
      }};
    }}
    const type = sig.type;
    if (type === 'leave') {{
      closePeer(fromId);
      renderVideoGrid();
      return;
    }}
    if (type === 'state') {{
      renderVideoGrid();
      return;
    }}
    if (!inCall) return;

    if (type === 'join') {{
      // Polite-peer deterministic initiation: higher ID sends offer to lower ID
      if (myPeerId > fromId) {{
        initiateOffer(fromId);
      }}
      renderVideoGrid();
      return;
    }}
    if (type === 'offer' && sig.payload) {{
      const pc = ensurePeerConnection(fromId);
      pc.setRemoteDescription(new RTCSessionDescription(sig.payload))
        .then(() => pc.createAnswer())
        .then(ans => pc.setLocalDescription(ans).then(() => ans))
        .then(ans => postSignal('answer', fromId, ans))
        .catch(() => {{}});
      return;
    }}
    if (type === 'answer' && sig.payload && pcs[fromId]) {{
      pcs[fromId].setRemoteDescription(new RTCSessionDescription(sig.payload)).catch(() => {{}});
      return;
    }}
    if (type === 'candidate' && sig.payload && pcs[fromId]) {{
      pcs[fromId].addIceCandidate(new RTCIceCandidate(sig.payload)).catch(() => {{}});
    }}
  }}

  function scheduleRtcPoll() {{
    if (rtcPollTimer) clearTimeout(rtcPollTimer);
    if (!inCall) return;
    rtcPollTimer = setTimeout(pollRtc, 420);
  }}

  function pollRtc() {{
    if (!inCall || !roomToken || rtcPollInFlight) {{
      scheduleRtcPoll();
      return;
    }}
    rtcPollInFlight = true;
    fetch(apiBase + '/rtc_poll?token=' + encodeURIComponent(roomToken) + '&pid=' + encodeURIComponent(myPeerId), {{ cache: 'no-store' }})
      .then(r => r.ok ? r.json() : null)
      .then(res => {{
        if (!res || !res.active) return;
        const peers = res.peers || {{}};
        Object.keys(peers).forEach(pid => {{
          if (pid === myPeerId) return;
          remoteMeta[pid] = peers[pid];
          if (!pcs[pid] && myPeerId > pid) {{
            initiateOffer(pid);
          }}
        }});
        Object.keys(remoteMeta).forEach(pid => {{
          if (!peers[pid]) closePeer(pid);
        }});
        const sigs = Array.isArray(res.signals) ? res.signals : [];
        sigs.forEach(handleSignal);
        renderVideoGrid();
      }})
      .catch(() => {{}})
      .finally(() => {{
        rtcPollInFlight = false;
        scheduleRtcPoll();
      }});
  }}

  function showIframeOrHttpsHelp(reason) {{
    const jitsiUrl = 'https://meet.jit.si/ArUcoVSP-' + (roomToken || 'ROOM').replace(/[^A-Z0-9]/gi, '').toUpperCase();
    if (inIframe && isHostRole) {{
      const url = hostOpenUrl || ('http://127.0.0.1:' + bridgePort + '/host_room?token=' + encodeURIComponent(roomToken));
      showNotice(
        L.iframeBlocked + '<br><a href="' + url + '" target="_blank" rel="noopener">' + L.openTab + '</a>'
        + '<a href="' + jitsiUrl + '" target="_blank" rel="noopener" style="background:#334155;">↗ Jitsi</a>',
        12000
      );
    }} else if (!window.isSecureContext && location.hostname !== 'localhost' && location.hostname !== '127.0.0.1') {{
      showNotice(
        L.httpWarn + '<br><a href="' + jitsiUrl + '" target="_blank" rel="noopener">' + '↗ Jitsi Meet' + '</a>',
        12000
      );
    }} else {{
      showNotice((reason || L.micErr) + '<br><a href="' + jitsiUrl + '" target="_blank" rel="noopener" style="background:#334155;">↗ Jitsi</a>', 8000);
    }}
  }}

  async function ensureCallJoined(wantAudio, wantVideo) {{
    if (!sessionActive || !roomToken) {{
      showNotice(L.noSession, 3500);
      return false;
    }}
    if (inCall) return true;
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {{
      showIframeOrHttpsHelp(L.httpWarn);
      return false;
    }}
    try {{
      try {{
        localStream = await navigator.mediaDevices.getUserMedia({{
          audio: {{ echoCancellation: true, noiseSuppression: true, autoGainControl: true }},
          video: wantVideo ? {{ width: {{ ideal: 480 }}, height: {{ ideal: 360 }}, facingMode: 'user' }} : false
        }});
        micEnabled = !!wantAudio;
        camEnabled = !!wantVideo && localStream.getVideoTracks().length > 0;
      }} catch (vidErr) {{
        if (wantVideo) {{
          // Retry audio-only gracefully when camera is missing or blocked
          localStream = await navigator.mediaDevices.getUserMedia({{ audio: true, video: false }});
          micEnabled = true;
          camEnabled = false;
          showNotice(L.connectedAudioOnly, 4500);
        }} else {{
          throw vidErr;
        }}
      }}

      localStream.getAudioTracks().forEach(t => {{ t.enabled = micEnabled; }});
      localStream.getVideoTracks().forEach(t => {{ t.enabled = camEnabled; }});
      inCall = true;
      attachSpeakingMonitor(myPeerId, localStream);
      updateCallButtons();
      renderVideoGrid();
      await postSignal('join', '', null);
      pollRtc();
      return true;
    }} catch (err) {{
      showIframeOrHttpsHelp(L.micErr);
      return false;
    }}
  }}

  async function toggleMic() {{
    if (!inCall) {{
      await ensureCallJoined(true, false);
      return;
    }}
    micEnabled = !micEnabled;
    if (localStream) localStream.getAudioTracks().forEach(t => {{ t.enabled = micEnabled; }});
    updateCallButtons();
    renderVideoGrid();
    postSignal('state', '', null);
  }}

  async function toggleCam() {{
    if (!inCall) {{
      await ensureCallJoined(true, true);
      return;
    }}
    if (!camEnabled && localStream && localStream.getVideoTracks().length === 0) {{
      // Upgrade audio-only call to include webcam
      try {{
        const vStream = await navigator.mediaDevices.getUserMedia({{
          video: {{ width: {{ ideal: 480 }}, height: {{ ideal: 360 }}, facingMode: 'user' }}
        }});
        const vTrack = vStream.getVideoTracks()[0];
        if (vTrack) {{
          localStream.addTrack(vTrack);
          Object.keys(pcs).forEach(pid => {{
            try {{
              pcs[pid].addTrack(vTrack, localStream);
              initiateOffer(pid);
            }} catch (e) {{}}
          }});
          camEnabled = true;
        }}
      }} catch (e) {{
        showIframeOrHttpsHelp(L.micErr);
        return;
      }}
    }} else {{
      camEnabled = !camEnabled;
      if (localStream) localStream.getVideoTracks().forEach(t => {{ t.enabled = camEnabled; }});
    }}
    updateCallButtons();
    renderVideoGrid();
    postSignal('state', '', null);
  }}

  function leaveCall() {{
    if (!inCall) return;
    inCall = false;
    if (rtcPollTimer) {{ clearTimeout(rtcPollTimer); rtcPollTimer = null; }}
    postSignal('leave', '', null);
    Object.keys(pcs).forEach(closePeer);
    if (localStream) {{
      localStream.getTracks().forEach(t => {{ try {{ t.stop(); }} catch (e) {{}} }});
      localStream = null;
    }}
    micEnabled = false;
    camEnabled = false;
    updateCallButtons();
    renderVideoGrid();
  }}

  document.getElementById('lm-btn-mic').onclick = toggleMic;
  document.getElementById('lm-btn-cam').onclick = toggleCam;
  document.getElementById('lm-btn-leave').onclick = leaveCall;
  window.addEventListener('beforeunload', () => {{
    if (inCall && roomToken && navigator.sendBeacon) {{
      try {{
        navigator.sendBeacon(apiBase + '/rtc_signal', new Blob([JSON.stringify({{
          token: roomToken, fromId: myPeerId, toId: '', type: 'leave'
        }})], {{ type: 'application/json' }}));
      }} catch (e) {{}}
    }}
  }});

  // ==================== ROOM STATUS SYNC (ZERO EXTRA POLLING) ====================
  function syncStatus() {{
    if (!roomToken && isViewer) {{
      dock.style.display = 'none';
      return;
    }}
    fetch(apiBase + (isViewer ? '/live_state?token=' + encodeURIComponent(roomToken) + '&v=999999999&mv=999999999&hb=0' : '/live_status'), {{ cache: 'no-store' }})
      .then(r => r.ok ? r.json() : null)
      .then(st => {{
        if (!st) return;
        sessionActive = !!st.active;
        if (st.token && !isViewer) roomToken = String(st.token).toUpperCase();
        if (st.host_room_url) hostOpenUrl = st.host_room_url;
        dock.style.display = sessionActive ? 'flex' : 'none';
        if (sessionActive) updateJitsiHref();

        const cCount = Number(st.chatCount !== undefined ? st.chatCount : (st.chat_count || 0));
        if (cCount > knownChatCount) {{
          knownChatCount = cCount;
          if (chatOpen) fetchChat();
          updateChatBadge();
        }}
        const rtcCnt = Number(st.rtcPeerCount !== undefined ? st.rtcPeerCount : (st.rtc_peer_count || 0));
        const callPill = document.getElementById('lm-call-pill');
        if (callPill) {{
          callPill.innerText = rtcCnt > 0 ? ('• ' + rtcCnt + ' ' + L.inCall) : '';
        }}
      }})
      .catch(() => {{}});
  }}

  if (isViewer) {{
    dock.style.display = 'flex';
    fetchChat();
  }}
  syncStatus();
  setInterval(syncStatus, 2200);
  updateCallButtons();
}})();
</script>
"""
