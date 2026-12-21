# ArUco 3D Craniofacial API (FastAPI)

HTTP API cho workspace React và các client web/mobile. Scientific engines nằm trong `api/engines/cpu/` và `api/engines/gpu/`; backend không import hay phụ thuộc Streamlit. UI/VSP cũ được bảo tồn trong `api/legacy/` để tham khảo, không phải runtime và chưa phải mọi tương tác phẫu thuật đã được port sang React.

Tài liệu tương tác: `/docs` (Swagger) và `/redoc`.

## Chạy local

Từ thư mục gốc repo:

```bash
uv venv --python 3.11 --seed .venv
uv pip install --python .venv/bin/python -r api/requirements.txt
```

```bash
# Cấu hình DATABASE_URL trỏ PostgreSQL đang chạy, rồi tạo tài khoản đầu tiên:
.venv/bin/python -m api.manage bootstrap-admin
.venv/bin/python -m uvicorn api.main:app --port 8000
```

Mở http://localhost:8000/docs, gọi `/api/auth/login` bằng email/password. API client dùng `access_token` trả về trong **Authorize**; không nhập mật khẩu hay static key cũ. Xem [hướng dẫn tài khoản và database](../docs_and_research/AUTH_DATABASE.md) để cấu hình cookie/CSRF, bootstrap và Docker.

Chạy full stack bằng Docker: xem [deployment-docker.md](../deployment-docker.md). CPU là mặc định; GPU đòi hỏi NVIDIA drivers và COLMAP build có CUDA PatchMatch, không chỉ cài PyTorch.

### Lưu ý dependency trên Apple Silicon

Trong môi trường phát triển Python 3.11 arm64 đã kiểm tra, MediaPipe `0.10.21`
import được và binary `_framework_bindings` là Mach-O universal chứa cả arm64 và
x86_64. Tuy nhiên metadata `WHEEL` của package ghi tag x86_64, nên `uv pip check`
và `pip check` có thể báo package được build cho nền tảng khác. Đây là caveat
metadata của wheel macOS đang dùng, **không phải xác nhận toàn bộ pipeline đã được
kiểm định trên Mac**. Không sửa/bỏ qua metadata để làm check xanh. Các kiểm thử
marker/geometry/API và worker CPU đọc video lỗi đã chạy; reconstruction thành công
trên video quét thật vẫn cần `ARUCO_TEST_VIDEO`. Đã tải và kiểm tra (không cài) wheel
universal2 `0.10.20`: metadata cũng ghi x86_64, nên downgrade đó không sửa cảnh báo.
Chưa tìm được phiên bản thay thế có metadata đúng; không đổi pin backend Linux
chỉ để che cảnh báo này.

## Xác thực

Mọi endpoint dưới `/api/v1` cần phiên tài khoản hợp lệ: cookie HttpOnly hoặc `Authorization: Bearer <access_token>` từ login. `/health` vẫn public. `API_KEYS` và `API_AUTH_DISABLED` không còn xác thực hay mở quyền truy cập.

Các role: `admin`, `doctor`, `patient`; chỉ admin tạo user/cấp role, không có public signup. Doctor/patient chỉ thấy job/file của mình; admin có quyền xem mọi job. Profile camera riêng theo user. Cookie POST/PUT/PATCH/DELETE cần `X-CSRF-Token` từ login hoặc `/me`; logout thu hồi phiên cho cả cookie/Bearer, đổi role thu hồi các phiên hiện có của user đích. Không thể hạ quyền admin cuối cùng.

Token là opaque random và chỉ lưu hash trong PostgreSQL, không phải JWT hoặc password. Frontend chỉ dùng cookie, không lưu access token vào localStorage/sessionStorage. Production HTTPS phải bật `API_COOKIE_SECURE=true`.

## Endpoint

| Method | Path | Chức năng |
|---|---|---|
| POST | `/api/auth/login` | Email/password; đặt cookie và trả access token, CSRF token, user, expires_at |
| POST | `/api/auth/logout` | Thu hồi phiên hiện tại và xóa cookie |
| GET | `/api/auth/me` | User hiện tại, thời hạn, CSRF token |
| GET / POST | `/api/admin/users` | Chỉ admin: danh sách phân trang / tạo user với `name` (1–120 ký tự), `email`, `password`, `role` |
| PATCH | `/api/admin/users/{id}/role` | Chỉ admin: cấp/thay một role hiện tại |
| GET | `/health` | Healthcheck công khai |
| GET | `/api/v1/capabilities` | Engines CPU/GPU khả dụng, lý do không khả dụng và presets |
| GET | `/api/v1/canvases/shared-with-me` | Canvas được chia sẻ với email đang đăng nhập |
| GET | `/api/v1/canvases/{id}` | Thông tin canvas và quyền hiệu lực |
| GET | `/api/v1/canvases/{id}/preview` | Ảnh preview, chỉ dành cho người có quyền canvas |
| GET | `/api/v1/canvases/{id}/shares` | Danh sách chia sẻ (owner/admin) |
| POST | `/api/v1/canvases/{id}/shares` | Thêm/đổi quyền theo email trong JSON (owner/admin) |
| POST | `/api/v1/canvases/{id}/shares/revoke` | Thu hồi theo email trong JSON (owner/admin) |
| GET | `/api/v1/canvases/{id}/audit` | Nhật ký canvas (owner/admin) |
| POST | `/api/v1/reconstructions` | Upload video qua multipart gồm `video`, `options` dạng JSON và hai trường tùy chọn `project_name`, `patient_name`. Trả về `202` và chi tiết job. |
| GET | `/api/v1/reconstructions` | Danh sách job mới nhất trước, kèm `project_name` |
| GET | `/api/v1/reconstructions/{id}` | Trạng thái, tiến độ, `project_name` và `patient_name` |
| GET | `/api/v1/reconstructions/{id}/files` | Danh sách tệp kết quả |
| GET | `/api/v1/reconstructions/{id}/files/{name}` | Tải một tệp |
| GET | `/api/v1/reconstructions/{id}/archive` | Tải toàn bộ kết quả dạng ZIP |
| GET | `/api/v1/reconstructions/{id}/input-video` | Tải video gốc nếu `R2_RETAIN_INPUT_VIDEO=true`; mặc định 404 |
| DELETE | `/api/v1/reconstructions/{id}` | Xóa job; nếu đang chạy thì hủy trước |
| GET | `/api/v1/markers/sheets` | Các tờ marker A4 PDF in sẵn |
| GET | `/api/v1/markers/sheets/{name}` | Tải một tờ PDF |
| POST | `/api/v1/markers` | Sinh một marker PNG (`dictionary`, `marker_id`, `size_mm`, `dpi`) |

Thông tin tài khoản trả về có trường `name`. Tài khoản cũ hoặc tài khoản quản trị khởi tạo có thể có `name: null`.

### Luồng tái tạo 3D

```bash
curl -H "Authorization: Bearer $ACCESS_TOKEN" \
     -F video=@scan.mp4 \
     -F 'options={"preset":"deep","forehead_marker_mm":30,"cheek_marker_mm":15}' \
     http://localhost:8000/api/v1/reconstructions
# → 202 {"id": "...", "status": "queued", "queue_position": 1, ...}

curl -H "Authorization: Bearer $ACCESS_TOKEN" http://localhost:8000/api/v1/reconstructions/<id>
# Client gọi lại endpoint này vài giây một lần cho đến khi status là succeeded hoặc failed
```

Các giá trị `status`: `queued` → `running` → `succeeded` / `failed` / `cancelled`. Khi đang chạy, `stage` lần lượt là `extracting_frames`, `detecting_markers`, `sfm`, `meshing`, `calibrating`, `texturing` (gồm cả khối in 3D), `analysing` (hoàn thiện kết quả và báo cáo quy trình). Danh sách này cố định (`api/schemas.py: JOB_STAGES`); khi job kết thúc `stage` là `null`. Trường `progress` có giá trị từ 0 đến 1.

Video được ghi thẳng vào thư mục job trong lúc nhận (không qua file tạm). Sai định dạng (415) hoặc quá dung lượng (413) bị từ chối ngay khi phát hiện; nếu `Content-Length` đã vượt giới hạn thì bị từ chối trước khi nhận dữ liệu. Các upload đang nhận dở cũng được tính vào giới hạn hàng đợi, nên nhiều upload song song không thể vượt `API_MAX_QUEUED_JOBS`.

Các tham số trong `options` (đều không bắt buộc):

| Tham số | Mặc định | Ghi chú |
|---|---|---|
| `engine` | `cpu` | `cpu` hoặc `gpu`; job GPU không được fallback thành kết quả CPU |
| `preset` | `deep` | CPU theo chế độ của ứng dụng Streamlit gốc: `fast` = Siêu Tốc (45 khung, 1500 SIFT, texture 1024) · `balanced` = Cân Bằng (60 khung, 3500 SIFT, texture 2048) · `deep` = COLMAP Chuyên Sâu, mặc định của app gốc (step 1, 90 khung, 8000 SIFT, lưới subdivision 3 ~30k đỉnh, texture 2048) · `max` = 4K Max (80 khung, 8000 SIFT, texture 4096). COLMAP bật theo độ nét/kết cấu khung hình (≥ 5000 SIFT luôn bật). GPU: `fast` ít khung hình · `balanced`/`deep` mặc định CLI · `max` 4K Max Setting |
| `forehead_marker_mm`, `cheek_marker_mm`, `chin_marker_mm` | 30 / 15 / 15 | Kích thước tem (mm) |
| `marker_sizes` | `null` | Kích thước theo ID marker, ví dụ `{"3": 30, "1": 15}` |
| `aruco_dicts` | `null` | Ví dụ `DICT_6X6_250` |
| `pose_binning` | `false` | Chỉ giữ 1 khung/khoang 15° góc quay đầu (tối đa 8) — quá ít cho giao thoa đa góc, mesh rơi về mô hình đơn góc |
| `expression_mode` | `off` | `balanced` / `strict` / `off`; **chỉ có tác dụng khi `pose_binning=false`** |
| `inpaint_markers` | `false` | Tẩy thẻ ArUco khỏi texture; mặc định tắt như app gốc để giữ thẻ kiểm định 1:1 mm |
| `marker_removal` | `geometry` | Cách tẩy khi `inpaint_markers=true`: `geometry` dựng lại shading dưới thẻ từ normal của mesh 3D (không vệt mờ), `inpaint` là vá ảnh 2D cũ. Thiếu phép chiếu mesh thì `geometry` tự quay về `inpaint` |
| `export_3dprint_solid` | `true` | Xuất khối đặc STL để in 3D |
| `frame_scale`, `frame_step`, `max_frames` | `null` | Override preset, trong giới hạn schema |
| `max_image_dimension` | `1920` | Giới hạn cạnh ảnh; `null` giữ native; preset max của GPU luôn chọn native 4K |
| `colmap` | `false` | Tùy chọn CPU; GPU luôn bắt buộc COLMAP cho dense MVS |
| `deformity_refiner`, `pathology_mode` | `false` | Bật nhánh refiner SVD/ONNX và nhánh bệnh lý |
| `display_mesh` | `false` | Lưới trình diễn thẩm mỹ, không phải geometry đo lường thô |
| `relief_gain` | `6` | Chỉ dùng ở densify/refinement khi cả `deformity_refiner` và `pathology_mode` bật, không phải SfM; giá trị tùy chỉnh bị từ chối nếu thiếu hai cờ |
| `max_protrusion_mm`, `swelling_region`, `swelling_height`, `swelling_radius` | `45`, `right_cheek`, `15`, `28` | Tham số nhánh pathology; các giá trị đều có giới hạn trong schema |

### Lỗi

Mọi lỗi đều trả về cùng một dạng:

```json
{"error": {"code": "queue_full", "message": "Hàng đợi đang đầy, vui lòng thử lại sau.", "detail": null}}
```

`code` là chuỗi tiếng Anh cố định, frontend dựa vào đây để xử lý. `message` là câu tiếng Việt để hiển thị cho người dùng.

Job thất bại có `error` cùng dạng trong `GET /reconstructions/{id}`, với `detail.stage` là bước đang chạy khi lỗi:

| `code` | Ý nghĩa |
|---|---|
| `video_not_found`, `video_unreadable` | Không có hoặc không đọc được video |
| `no_usable_frames` | Không có khung hình sắc nét nào (video mờ, quá ngắn) |
| `marker_not_detected` | Không thấy thẻ ArUco nào, không tái tạo được |
| `frame_extraction_failed`, `marker_detection_failed`, `sfm_failed`, `meshing_failed`, `calibration_failed`, `texturing_failed`, `clinical_analysis_failed` | Lỗi kỹ thuật ở bước tương ứng |
| `timeout`, `interrupted`, `worker_crashed` | Quá thời gian, máy chủ dừng, tiến trình bị dừng đột ngột |
| `reconstruction_failed` | Lỗi không xác định được bước |
| `engine_unavailable` | Engine thiếu dependency/phần cứng CUDA; HTTP 503 khi nộp job, hoặc job failed nếu phần cứng mất sau lúc xếp hàng |
| `gpu_execution_failed` | CUDA PatchMatch không thực thi hoặc không tạo point cloud hợp lệ; không báo GPU thành công bằng kết quả CPU |

## Cấu hình (biến môi trường)

| Biến | Mặc định | Ý nghĩa |
|---|---|---|
| `DATABASE_URL` | (bắt buộc nếu không dùng POSTGRES_HOST) | PostgreSQL URI, psycopg 3; không SQLite |
| `POSTGRES_HOST/PORT/USER/PASSWORD/DB` | — | Tạo URI an toàn từ các thành phần khi DATABASE_URL trống; Compose dùng db:5432 |
| `API_BOOTSTRAP_ADMIN_EMAIL/PASSWORD` | trống | Chỉ tạo tài khoản đầu tiên, không reset tài khoản tồn tại |
| `API_SESSION_TTL_HOURS` | 12 | Thời hạn session |
| `API_COOKIE_SECURE` | false | true cho HTTPS production; false chỉ cho HTTP local |
| `API_CORS_ORIGINS` | rỗng | Các origin của frontend được phép gọi API |
| `API_DATA_DIR` | `<repo>/data/api` | Nơi lưu job |
| `API_MAX_VIDEO_MB` | 1024 | Dung lượng video tối đa |
| `API_MAX_MESH_MB` | 200 | Dung lượng mesh upload tối đa |
| `API_MAX_QUEUED_JOBS` | 10 | Số job chờ tối đa; vượt quá thì trả `429` |
| `API_JOB_TIMEOUT_MIN` | 60 | Thời gian tối đa của một job (phút) |
| `API_RETENTION_DAYS` | 7 | Sau `API_RETENTION_DAYS` ngày, job lỗi/hủy bị xóa; job thành công chỉ giữ lại canvas (mesh, texture, project Studio, ảnh preview), các tệp kết quả khác và video đầu vào lưu trên R2 bị xóa. Canvas chỉ mất khi owner xóa dự án. |
| `R2_BUCKET`, `R2_ENDPOINT`, `R2_ACCESS_KEY_ID`, `R2_SECRET_ACCESS_KEY` | trống | Bật lưu tệp bền vững trên một bucket R2 private; phải đủ cả bốn, thiếu sẽ lỗi khởi động |
| `R2_RETAIN_INPUT_VIDEO` | false | `true` giữ video gốc và mở route tải có xác thực; `false` xóa video tạm sau job |

Xem [R2 storage](../docs_and_research/R2_STORAGE.md) cho bố cục `inputs/`, `models/`, `reports/`, checksum và quy trình xóa.
Engine được chọn qua `options.engine` theo từng job. Các biến `ARUCO_EDITION` / `ARUCO_EDITION_DIR` cũ không còn điều hướng import.

## Cách hoạt động

- PostgreSQL lưu tài khoản/role/session, trạng thái/tham số/chủ sở hữu job, artifact metadata và profile camera. File nằm ở `API_DATA_DIR/jobs/<id>/input`, `output` và `log.txt`, hoặc trong bucket R2 private nếu cấu hình; database không lưu byte video/mesh/texture. `status.json` cũ được nhập một lần để backup, không còn là nguồn trạng thái. Job mới không ghi status JSON.
- Một thread trong process API lấy lần lượt từng job theo thứ tự (mỗi lần một job) và chạy nó trong **process con riêng**. Nhờ vậy có thể hủy hoặc timeout job, và nếu pipeline crash ở tầng native thì API vẫn sống.
- Khi job kết thúc, video gốc và ảnh từng khung hình (`frames/`, `sfm/`) bị xóa ngay. Sau `API_RETENTION_DAYS` ngày, job lỗi/hủy bị xóa; job thành công chỉ giữ lại canvas (mesh, texture, project Studio, ảnh preview), các tệp kết quả khác và video đầu vào lưu trên R2 bị xóa. Canvas chỉ mất khi owner xóa dự án.
- Nếu container khởi động lại, job đang chạy bị chuyển sang `failed` với mã `interrupted`, còn các job đang chờ vẫn được chạy tiếp.

## Engine contract and migration

`GET /api/v1/capabilities` (cùng Bearer auth) trả `{default_engine, engines: [{id, label, available, reason, hardware, dense_method, backend}], presets}`. CPU dùng nội suy hình học; GPU yêu cầu thực thi CUDA PatchMatch. Mỗi worker là process `spawn` riêng và import theo namespace đầy đủ, không sửa `sys.path` hay alias global `pipeline`/`utils`.

Job cũ thiếu `engine` được đọc thành CPU, giữ nguyên đường dẫn file. Lần đầu khởi động, lịch sử JSON nhập vào PostgreSQL theo transaction; job chưa gán chủ chỉ admin thấy. Global camera profile cũ được nhập một lần cho admin ban đầu. Profile camera đã lưu được giữ lại và snapshot vào input và metadata job trước khi xếp hàng. Backend giữ các endpoint khoa học hiện tại với session auth và kiểm tra chủ sở hữu trước truy cập file. Xem [database guide](../docs_and_research/AUTH_DATABASE.md) về migrations và backup cả hai volume.

## Test

```bash
uv pip install --python .venv/bin/python -r api/requirements-dev.txt
ARUCO_TEST_DATABASE_URL='<POSTGRESQL_TEST_URL>' .venv/bin/python -m pytest api/tests
```

Test luồng job dùng một runner giả (`api/tests/fake_runner.py`). Test sinh marker chạy thuật toán ArUco thật. Muốn chạy pipeline tái tạo thật thì trỏ biến môi trường tới một video quét có marker:

```bash
ARUCO_TEST_VIDEO=path/to/scan.mp4 ARUCO_TEST_DATABASE_URL='<POSTGRESQL_TEST_URL>' .venv/bin/python -m pytest api/tests -m slow
```

## WebSocket canvas

`/api/v1/canvases/{job_id}/live` dùng cookie phiên đăng nhập và bắt buộc có Origin cùng nguồn hoặc trong `API_CORS_ORIGINS`; không nhận Bearer để mở socket. Người được chia sẻ chỉ nhận marks và presence của canvas, không có quyền tải file kết quả.

Server gửi `welcome` (marks có UUID, `seq`, `you`, `peers`, `files_version`), rồi phát `op`, `presence`, `cursor`, `role`. Studio đối chiếu `files_version` với header `X-Canvas-Files-Version` của trang mô hình trước khi cho chỉnh lưới. Client gửi `op` (`mark.add`, `mark.update`, `mark.delete`, `cid`, tùy chọn `expect`) hoặc `cursor` (tọa độ local của mesh, tối đa mỗi 50 ms). `marks.reset` chỉ do server phát. Lỗi thao tác trả `nack` (`stale`, `forbidden`, `invalid`, `limit`). Mọi op được đánh số trong transaction PostgreSQL (`canvas_docs`, `canvas_ops`).

Giới hạn: 10 kết nối/canvas, 5000 marks, 256 KiB/tin nhắn. Mã đóng: 4400 sai giao thức, 4401 chưa đăng nhập/Origin không hợp lệ, 4403 thu hồi, 4404 không có quyền hoặc dự án đã xóa, 4429 đầy phòng. Client không tự nối lại các mã 4401/4403/4404/4429; mất mạng tạm thì nối lại, gửi lại thao tác xếp hàng trong 60 giây và nhận state mới từ `welcome`. Undo chỉ tác động marks do chính kết nối đó đã gửi, có `expect` để không ghi đè thay đổi mới của người khác.

Marks tự lưu trong DB. Sau 30 giây không thao tác hoặc khi người cuối rời phòng, server cập nhật marks trong `studio_project.json` nếu file đã tồn tại.

### Khóa và lịch sử phiên bản

Client gửi `lock.request` với `kind` là `mesh` hoặc `texture`. Server trả `lock.granted` với token hoặc `lock.denied` với thông tin người giữ khóa. Server phát `lock` để mọi người thấy trạng thái hiện tại. Khóa có hiệu lực 120 giây. Client gia hạn bằng `lock.renew` mỗi 30 giây và dùng `lock.release` khi hủy thao tác. Ngắt kết nối cũng nhả khóa.

`PUT /api/v1/reconstructions/{id}/studio/project` nhận `X-Canvas-Lock` và `X-Canvas-Reason` (`refine`, `crop`, `weld`, `heal`). Trong phòng đang có người, thiếu token trả 428 và token sai, hết hạn hoặc của tài khoản khác trả 423. API client có thể lưu trực tiếp khi phòng trống và dùng `X-Studio-Base-Saved-At` để phát hiện xung đột. Lưu thành công trả `version`, nhả khóa và phát `snapshot` với `version`, `saved_at` và `by`. Studio tải lưới mới trong khi giữ góc camera của từng người.

| Endpoint dưới `/api/v1/canvases/{id}` | Quyền và kết quả |
|---|---|
| `GET /versions` | Người có quyền canvas xem danh sách phiên bản mới nhất trước |
| `GET /versions/{n}/studio` | Người có quyền canvas xem lưới, texture và marks của phiên bản |
| `POST /versions/{n}/restore` | Quyền Sửa hoặc chủ sở hữu tạo một phiên bản mới từ bản đã chọn |

Khôi phục toàn bộ ghi một phiên bản cho các marks mới phát sinh rồi đặt lại marks theo bản đã chọn. Dùng `keep_marks=true` để giữ marks và chỉ hoàn tác lưới, texture. Khi gửi `X-Canvas-Expect-Files`, giá trị khác phiên bản đang giữ tệp sẽ trả 409 `version_conflict`. Canvas đang khóa trả 423 `canvas_locked`.

Migration `0008_canvas_versions` thêm lịch sử phiên bản. Một phòng mở tạo bản tự động sau 10 phút nếu có thao tác marks mới. Hệ thống giữ v0, 50 bản mới nhất và các bản còn được tham chiếu tệp. Tệp phiên bản có thư mục riêng ở local và tiền tố riêng trên R2. Danh sách file kết quả và ZIP phục vụ các file của job đang dùng.

Chỉ chạy **một process API**, không thêm worker uvicorn: `CanvasHub` giữ phòng/presence/con trỏ trong bộ nhớ. Vite và nginx đều phải proxy WebSocket Upgrade.

Để chạy E2E live, tạo hai tài khoản doctor riêng và một canvas thử nghiệm từ lưới giả lập. Đặt `LIVE_API_SMOKE=1`, `LIVE_CANVAS_JOB_ID`, `LIVE_TEST_EMAIL`, `LIVE_TEST_PASSWORD`, `LIVE_TEST_EDITOR_EMAIL`, `LIVE_TEST_EDITOR_PASSWORD` và `APP_TEST_URL`, rồi chạy `cd apps && npx playwright test live-canvas`. Bộ test sửa marks, thu hồi quyền, làm mịn và khôi phục v0 trên canvas thử nghiệm. Playwright tắt trace cho các bước có phiên đăng nhập.
