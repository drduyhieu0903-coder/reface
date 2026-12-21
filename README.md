# ArUco Facial Reconstruction Workbench

Ứng dụng nghiên cứu phục dựng khuôn mặt 3D từ video có marker ArUco. Giao diện chính là **React + shadcn/ui + TanStack**; backend **FastAPI** sở hữu các engine CPU/GPU. Không cần và không khởi động Streamlit.

## Kiến trúc

```text
Trình duyệt → apps/ (React) → /api → api/ (FastAPI + PostgreSQL)
                                          └─ worker process riêng cho từng job
                                                ├─ api/engines/cpu/
                                                └─ api/engines/gpu/
```

- `apps/`: TypeScript, React, Vite, shadcn/ui, TanStack Router/Query/Table, Three.js.
- `api/`: đăng nhập email/password, phiên cookie HttpOnly hoặc Bearer có thể thu hồi, upload giới hạn dung lượng, hàng đợi, tiến độ, file kết quả, phân tích và hiệu chuẩn camera.
- PostgreSQL: user/role/session, metadata job và artifact, profile camera theo người dùng. Tệp lớn (video, mesh, texture, báo cáo) nằm trên Docker volume hoặc bucket R2 private, không nằm trong database. Xem [lưu trữ R2](docs_and_research/R2_STORAGE.md).
- `api/engines/cpu/`: thuật toán CPU và tài nguyên marker.
- `api/engines/gpu/`: biến thể NVIDIA/CUDA. Chọn theo từng job; không tự biến GPU job thành CPU success.
- `api/legacy/`: nguồn UI cũ được giữ làm tài liệu tham chiếu VSP; không nằm trong runtime Docker, không phải ứng dụng được hỗ trợ.

Các edition ngôn ngữ riêng và prototype gốc đã được loại bỏ. Ngôn ngữ giao diện không còn quyết định engine xử lý. Xem [migration checklist](docs_and_research/MIGRATION.md) để biết phạm vi và các hạng mục xác minh còn lại.

## Chạy đầy đủ bằng Docker

Yêu cầu Docker Desktop đang chạy; cấp khoảng 8 GB RAM cho thử nghiệm CPU, nên có 16 GB trên máy và đủ dung lượng cho image/model.

```bash
cp -n .env.example .env
# Điền POSTGRES_PASSWORD, API_BOOTSTRAP_ADMIN_EMAIL và API_BOOTSTRAP_ADMIN_PASSWORD.
# Không có mật khẩu mặc định; password admin tối thiểu 12 ký tự.
docker compose up -d --build
```

- Giao diện: **http://localhost:3000**.
- API docs: **http://localhost:8000/docs**.
- Health: **http://localhost:8000/health**.

Đăng nhập bằng email/password admin đã bootstrap, rồi vào **Quản lý người dùng** để tạo tài khoản và cấp một role `admin`, `doctor` hoặc `patient`. Chỉ admin được tạo user/thay role; không có đăng ký công khai. Static `API_KEYS` và chế độ bỏ qua xác thực cũ không còn được dùng. Cookie HttpOnly giữ phiên; API client có thể dùng access token từ login qua header Bearer. Xem [tài khoản và database](docs_and_research/AUTH_DATABASE.md).

Docker gồm `app`, `api`, `db`; chỉ HTTP bind localhost, PostgreSQL ở mạng nội bộ. App gọi API cùng origin qua Nginx nên không cần CORS riêng. Nếu đã có cấu hình cũ, hãy thêm các biến mới, không ghi đè secret hoặc xóa volume.

```bash
docker compose ps
docker compose logs -f api app
docker compose stop
docker compose up -d
```

Build đầu tiên cài thư viện và tải model. Đừng dùng `docker compose down -v` nếu cần giữ dữ liệu. Thông tin bảo mật, volume cũ, reverse proxy và GPU nằm trong [hướng dẫn Docker](deployment-docker.md).

## Phát triển không dùng Docker

Backend yêu cầu Python 3.11; frontend Node.js 22+.

```bash
uv venv --python 3.11 --seed .venv
source .venv/bin/activate
python -m pip install -r api/requirements-dev.txt
python tools/download_cpu_onnx_models.py
# Trước đó cấu hình DATABASE_URL trỏ PostgreSQL riêng và bootstrap admin bằng CLI:
python -m api.manage bootstrap-admin
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Terminal thứ hai:

```bash
cd apps
npm ci
npm run dev -- --host 127.0.0.1
```

Vite proxy `/api` và `/health` đến backend cổng 8000 mặc định. Đặt `API_PROXY_TARGET` nếu backend ở nơi khác. Đặt `API_CORS_ORIGINS` ở backend trùng origin Vite thực tế để qua kiểm tra Origin khi đăng nhập/ghi dữ liệu; không nhúng secret vào bundle frontend. Đăng nhập bằng email/password, refresh sẽ gọi `/api/auth/me` để khôi phục phiên cookie.

## Quy trình sử dụng

1. Đăng nhập tài khoản, thiết lập origin API nếu cần và kiểm tra engine khả dụng.
2. Tải hoặc tạo marker; in đúng 100%, đo cạnh thực tế. Nhập đúng kích thước và dictionary/ID.
3. Có thể hiệu chuẩn camera bằng ảnh nhiều góc, kiểm tra marker trong ảnh trước khi quay.
4. Tạo job với video và engine CPU/GPU. Bắt đầu bằng preset `fast` cho smoke test.
5. Theo dõi tiến độ; xem OBJ/STL/PLY, số liệu và báo cáo sau khi thành công.
6. Tải file riêng hoặc ZIP. Phân tích bất đối xứng từ job hoặc mesh; so sánh hai scan để đánh giá độ lặp lại.

API xử lý mỗi lần một job trong process con để timeout/cancel hoặc native crash không làm dừng HTTP server. Không chạy nhiều Uvicorn worker cùng trỏ một thư mục dữ liệu. Trạng thái/tham số/quyền sở hữu lưu ở PostgreSQL; file nằm trong `data/api/jobs`. Doctor/patient chỉ thấy job của mình, admin thấy mọi job; chưa có quan hệ chia sẻ bác sĩ–bệnh nhân. Video gốc và dữ liệu trung gian bị xóa sau khi job kết thúc; kết quả hết hạn mặc định sau 7 ngày. Giữ cả volume database và file storage khi nâng cấp.

## CPU và GPU

Image mặc định là CPU. API Docker chạy `linux/amd64` vì hiện chưa có wheel PyCOLMAP phù hợp Linux ARM64; Docker Desktop trên Mac Apple Silicon sẽ dùng giả lập x86_64 (chậm hơn), còn frontend vẫn có thể chạy native ARM64. Backend dùng Debian Bookworm/glibc 2.36. Đây là lựa chọn kiến trúc có chủ đích, không phải native CUDA hoặc image ARM64 đã kiểm chứng. GPU Apple không phải NVIDIA CUDA. Cài thêm PyTorch không tự làm wheel PyCOLMAP có CUDA/PatchMatch. Engine GPU chỉ sẵn sàng nếu backend CUDA đầy đủ được xác minh bởi capabilities. Không có fallback giả mạo kết quả GPU. Môi trường NVIDIA cần driver, container runtime nếu dùng Docker, PyTorch CUDA và PyCOLMAP được build có CUDA/PatchMatch; xem [backend API](api/README.md).

## Kiểm thử

```bash
# Dùng database kiểm thử riêng, fixture chỉ tạo/dọn schema ngẫu nhiên của nó.
ARUCO_TEST_DATABASE_URL='<POSTGRESQL_TEST_URL>' python -m pytest -q
ARUCO_TEST_DATABASE_URL='<POSTGRESQL_TEST_URL>' python tools/run_core_tests.py
cd apps
npm run build
npm test
```

Smoke test phục dựng thật là opt-in vì cần video/khung hình có marker và model:

```bash
ARUCO_TEST_DATABASE_URL='<POSTGRESQL_TEST_URL>' ARUCO_TEST_VIDEO=/absolute/path/scan.mp4 python -m pytest api/tests -m slow -q
ARUCO_TEST_FRAMES=/absolute/path/frames python -m pytest tests/test_recon.py -q
```

Không coi test worker giả là bằng chứng pipeline thật đã tái tạo thành công. Không coi việc frontend build được là bằng chứng Docker hoặc CUDA chạy được.

## Giới hạn khoa học và dữ liệu y tế

Đây là công cụ nghiên cứu, không phải thiết bị chẩn đoán đã được chứng nhận. Sai số cạnh marker không đồng nghĩa sai số bề mặt mô mềm; densification CPU là nội suy hình học, không phải CUDA MVS. Phép đo browser chỉ mang đơn vị mm nếu mesh đầu vào đã chuẩn hóa mm. Không gửi dữ liệu bệnh nhân ra dịch vụ AI bên ngoài nếu chưa có cơ sở pháp lý và đồng ý phù hợp.
