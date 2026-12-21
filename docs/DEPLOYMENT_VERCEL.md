# Hướng dẫn triển khai Vercel (Frontend) + Backend FastAPI

## Kiến trúc chuẩn (`facial-reconstruction-dev`)

```text
Trình duyệt ──HTTPS──▶ Vercel (apps/ React + Vite + Three.js)
                          │  /api/* & /api/v1/canvases/*/live (WebSocket)
                          ▼
                       Backend FastAPI (Docker trên VPS / Railway / Render / Cloudflared)
                          ├─ PostgreSQL (user, role, session, job metadata)
                          ├─ WebSocket Collab Hub (3D marks + Chat + WebRTC signaling)
                          └─ Worker CPU/GPU (4K-safe extraction & calibration)
```

## 1. Triển khai Frontend (`apps/`) lên Vercel
1. Đưa thư mục `facial-reconstruction-dev` lên GitHub.
2. Trên Vercel → **New Project** → chọn repo → đặt **Root Directory** = `apps`.
3. Vercel tự đọc `apps/vercel.json`:
   - Build command: `npm run build`
   - Output directory: `dist`
   - Header `Permissions-Policy: camera=(self), microphone=(self), fullscreen=(self)` bật sẵn quyền Mic/Webcam cho hội chẩn từ xa.
4. **Kết nối Backend API**:
   - **Khuyến nghị (HTTP proxy cùng origin, giữ HttpOnly cookie ổn định):** Thêm rewrite trong `apps/vercel.json`:
     ```json
     { "source": "/api/:path*", "destination": "https://api.yourdomain.com/api/:path*" }
     ```
   - **WebSocket trực tiếp:** Đặt biến môi trường `VITE_WS_ORIGIN=wss://api.yourdomain.com` trên Vercel để kết nối `/api/v1/canvases/{job_id}/live` (đồng bộ 3D + Chat + Voice/Webcam).

## 2. Triển khai Backend (`api/`)
- Vercel Serverless **không** chạy trực tiếp được worker OpenCV/Open3D/MediaPipe hoặc WebSocket dài hạn trong RAM.
- Chạy backend bằng Docker trên VPS / Railway / Render / Fly.io hoặc máy trạm có **Cloudflare Named Tunnel**:
  ```bash
  cp -n .env.example .env
  # Điền POSTGRES_PASSWORD, API_BOOTSTRAP_ADMIN_EMAIL, API_BOOTSTRAP_ADMIN_PASSWORD
  docker compose up -d --build
  ```
- Đặt `ORIGIN` / allowed WebSocket origins bao gồm domain Vercel của bạn (`https://your-app.vercel.app`).
