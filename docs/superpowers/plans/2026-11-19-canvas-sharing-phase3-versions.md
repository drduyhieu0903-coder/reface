# Chia sẻ canvas — Giai đoạn 3: khóa refine/heal, snapshot và lịch sử phiên bản — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.
> **Codex:** chỉ bắt đầu khi giai đoạn 2 (`2026-11-19-canvas-sharing-phase2-realtime.md`) đã xong. Làm lần lượt từng task, mỗi task một commit.

**Goal:** Chỉnh mesh/texture (refine, cắt, weld, heal) an toàn khi nhiều người cùng mở: một người giữ khóa ngắn, kết quả tự lưu thành snapshot và đẩy cho mọi người; mỗi thay đổi lớn và mỗi 10 phút có hoạt động tạo một phiên bản xem lại/khôi phục được; bỏ nút "Lưu".

**Architecture:** Khóa canvas nằm trong phòng của `CanvasHub` (một khóa cho mỗi canvas, hết hạn 120 s, nhả khi người giữ ngắt kết nối). Sau thao tác nặng, iframe xuất project như nút Lưu cũ; React PUT lên endpoint lưu hiện có kèm token khóa; server lưu file, tạo phiên bản, nhả khóa, phát `snapshot`; các máy khác tải lại iframe và giữ nguyên góc camera. Phiên bản lưu trong bảng `canvas_versions`, file nằm dưới `versions/NNNN/` của job (local + R2), phiên bản chỉ đổi marks trỏ tới file của phiên bản trước.

**Tech Stack:** như giai đoạn 2.

**Spec:** `docs/adr/0002-canvas-sharing.md`

## Global Constraints

- Phụ thuộc giai đoạn 1–2: `require_canvas`, `record`, `CanvasHub`, `DocStore` (`load`, `reset`), `CollabClient`, `STUDIO_MESSAGES`, `COLLAB_BRIDGE`.
- Không thêm dependency mới.
- `studio.html` chỉ sửa qua `build_template.py` rồi sinh lại.
- Migration: `0008_canvas_versions`, `down_revision = "0007_canvas_live"`.
- Khóa: `LOCK_TTL_SECONDS = 120`; heal tự nhả sau `HEAL_IDLE_SECONDS = 20` không có nét heal mới hoặc khi rời công cụ heal.
- Phiên bản định kỳ: `PERIODIC_VERSION_SECONDS = 600`, kiểm tra mỗi 60 s, chỉ tạo khi doc có op mới kể từ phiên bản trước.
- Giữ `VERSION_KEEP = 50` phiên bản gần nhất, luôn giữ v0 và mọi phiên bản đang được phiên bản còn giữ tham chiếu file.
- Lý do phiên bản (`reason`) và nhãn UI:
  `original` "Bản tái tạo gốc", `refine` "Làm mịn", `crop` "Cắt lưới", `weld` "Hàn lưới", `heal` "Vá texture", `periodic` "Tự động", `restore` "Khôi phục từ v{from}" (khi `detail.undo` là true: "Hoàn tác chỉnh lưới về v{from}").
- Audit thêm: `mesh_snapshot` (detail `{"version", "reason"}`), `version_restored` (detail `{"from", "version"}`).
- Message WebSocket mới:

```text
Client → server  {"t":"lock.request", "kind":"mesh"|"texture"}
                 {"t":"lock.release", "token": string}
                 {"t":"lock.renew", "token": string}                         # gia hạn thêm LOCK_TTL_SECONDS; client gửi mỗi 30 s khi đang giữ
Server → client  {"t":"lock.granted", "token": string, "kind"}
                 {"t":"lock.denied", "by": Peer}
                 {"t":"lock", "by": Peer | null, "kind": string | null}     # phát cho cả phòng
                 {"t":"snapshot", "version": int, "saved_at": string, "by": conn | null}
```

- Message iframe mới: parent → iframe `ARUCO_COLLAB_LOCK {by, kind, offline}` (`offline: true` khi WebSocket không ở trạng thái live: khóa công cụ nặng như khi người khác giữ khóa), `ARUCO_COLLAB_LOCK_RESULT {granted, by?}`, `ARUCO_CAMERA_SET {camera}`, `ARUCO_CAMERA_GET {}`; iframe → parent `ARUCO_COLLAB_LOCK_REQUEST {kind, reason}`, `ARUCO_COLLAB_LOCK_RELEASE {}`, `ARUCO_CAMERA {camera}`. `ARUCO_STUDIO_PROJECT` giữ nguyên nhưng thêm trường `reason`.
- Header HTTP mới: `X-Canvas-Lock` (token), `X-Canvas-Reason` (`refine|crop|weld|heal`), `X-Canvas-Expect-Files` (int: phiên bản đang giữ file lưới/texture hiện tại, dùng cho hoàn tác chỉnh lưới); thêm vào CORS `allow_headers`.
- "File của phiên bản n" = file của chính n nếu n có file riêng, nếu không thì của phiên bản `files_from`. `files_version(n)` là số phiên bản thực sự giữ file đó.

## Review Focus

- Người giữ khóa đóng tab giữa chừng → khóa được nhả ngay, người khác refine được — test ở Task 2.
- Hai editor bấm "Làm mịn" cùng lúc → một người được, người kia thấy "{tên} đang chỉnh lưới…" — test ở Task 2 và Task 7.
- Khôi phục phiên bản trong lúc người khác đang vẽ → op của họ trên mark đã biến mất bị `nack stale`, mark mới vẫn thêm được — test ở Task 5.
- Snapshot vượt `max_mesh_mb` → 413 và khóa vẫn được nhả — test ở Task 3.
- Phiên bản thứ 51 → phiên bản cũ nhất không bị tham chiếu bị xóa, v0 còn — test ở Task 4.

---

### Task 1: Bảng phiên bản và lưu file phiên bản

**Files:**
- Create: `api/migrations/versions/0008_canvas_versions.py`, `api/collab/versions.py`
- Modify: `api/collab/models.py`, `api/jobs/store.py`, `api/storage.py` (`object_key` hỗ trợ `kind="version"` → `versions/{job_id}/{NNNN}/{name}`)
- Test: `api/tests/test_canvas_versions.py`

**Interfaces:**
- Produces:
  - Bảng `canvas_versions`: `job_id` (FK `reconstruction_jobs.id` CASCADE) + `version` Integer (PK kép); `reason` String(16); `detail` JSONB nullable; `created_by` Uuid FK users SET NULL; `created_by_name` String(120); `created_at` timestamptz; `files_from` Integer nullable (null = phiên bản này có file riêng); `marks` JSONB (list Mark); `doc_seq` BigInteger (seq của `canvas_docs` lúc tạo); `saved_at` String(32) nullable.
  - `JobStore.save_version_files(job_id: str, version: int, files: dict[str, bytes]) -> None` — ghi vào `job_dir/versions/{version:04d}/`, index artifact `kind="version"`, upload R2 khi bật. File phiên bản không xuất hiện trong `output_metadata`, ZIP, hay `prune_outputs`.
  - Bẫy cần tránh trong `api/jobs/store.py`: `_mark` tìm `ArtifactRecord` theo `job_id` + `name` (PK thật là `relative_path`), và `_index_artifacts` đánh `present=False` mọi row không có trong danh sách file nó quét. Vì vậy row phiên bản dùng `kind="version"`, `name = "versions/{version:04d}/{file}"` (không trùng file output cùng tên), và `_index_artifacts` phải quét cả `versions/` với kind `version`.
  - `JobStore.version_file(job_id: str, version: int, name: str) -> Path | None`
  - `JobStore.delete_version_files(job_id: str, version: int) -> None`
  - `api/collab/versions.py`:
    - `VERSION_KEEP = 50`
    - `@dataclass(frozen=True) class VersionInfo: version: int; reason: str; detail: dict | None; created_by: uuid.UUID | None; created_by_name: str; created_at: datetime; files_version: int; doc_seq: int`
    - `class VersionStore:` `__init__(self, database: Database, jobs: JobStore)`;
      `ensure_original(self, job_id: str) -> None` (tạo v0 `original` từ `ORIGINAL_OBJ/MTL/texture`, marks rỗng, `doc_seq` 0, nếu chưa có);
      `create(self, job_id: str, *, reason: str, marks: list[Mark], doc_seq: int, actor: Principal | None, files: dict[str, bytes] | None = None, files_from: int | None = None, detail: dict | None = None, saved_at: str | None = None) -> int` (gọi `ensure_original` trước; `files` có → file riêng; `files` None + `files_from` có → trỏ tới `files_version(files_from)`; cả hai None → trỏ tới `files_version` của phiên bản mới nhất; sau đó gọi `prune`);
      `files_version(self, job_id: str, version: int) -> int`;
      `list(self, job_id: str) -> list[VersionInfo]` (mới nhất trước);
      `files(self, job_id: str, version: int) -> dict[str, Path]` (đi theo `files_from`);
      `get(self, job_id: str, version: int) -> tuple[VersionInfo, list[Mark]] | None`;
      `latest(self, job_id: str) -> VersionInfo | None`;
      `prune(self, job_id: str) -> list[int]` (theo quy tắc ở Global Constraints; trả các version đã xóa).

- [x] **Step 1: Viết test lỗi**

```python
def test_original_version_is_created_once(settings): ...
def test_marks_only_version_points_to_previous_files(settings): ...   # files(job, 2) trả file của v1
def test_prune_keeps_v0_and_referenced_versions(settings): ...         # 52 phiên bản → còn v0 + 50 mới nhất + v có file được tham chiếu
def test_version_files_are_hidden_from_outputs(settings): ...          # output_metadata và ZIP không chứa versions/
def test_prune_outputs_keeps_versions(settings): ...                   # prune_outputs(keep=canvas) không đụng versions/
def test_saving_outputs_keeps_version_rows_present(settings): ...      # save_outputs sau save_version_files → row version vẫn present
def test_delete_job_removes_version_files(settings): ...               # store.delete → thư mục và row phiên bản mất; canvas_versions mất theo CASCADE
```

- [x] **Step 2–4:** FAIL → cài đặt → PASS
- [x] **Step 5: Commit** `feat(api): canvas version storage`

---

### Task 2: Khóa trong phòng canvas

**Files:**
- Modify: `api/collab/hub.py`
- Test: `api/tests/test_canvas_live.py`

**Interfaces:**
- Consumes: `CanvasHub`, `Peer` (giai đoạn 2).
- Produces:
  - `LOCK_TTL_SECONDS = 120`
  - `@dataclass class CanvasLock: token: str; conn: str; kind: str; expires_at: float`
  - `CanvasHub.__init__` thêm `clock: Callable[[], float] = time.monotonic`.
  - Xử lý `lock.request` (viewer → `nack forbidden` với `cid = ""`; khóa trống hoặc hết hạn → `lock.granted` + phát `lock`; đang bị người khác giữ → `lock.denied`), `lock.release` (token đúng → nhả + phát `{"t":"lock","by":null}`), `lock.renew` (token đúng → `expires_at = clock() + LOCK_TTL_SECONDS`; sai → bỏ qua).
  - Người mới vào phòng khi khóa đang bị giữ nhận `{"t":"lock", ...}` ngay sau `welcome`.
  - `leave` của người giữ khóa → nhả khóa.
  - `def check_lock(self, job_id: str, token: str | None) -> Literal["ok", "locked", "required", "free"]` — `"free"`: phòng không có ai (API client lưu trực tiếp được); `"required"`: phòng có người nhưng không gửi token; `"locked"`: token sai/hết hạn hoặc người khác đang giữ; `"ok"`: token hợp lệ.
  - `def lock_holder(self, job_id: str) -> Peer | None` — người đang giữ khóa còn hạn, hoặc None.
  - `async def release(self, job_id: str, token: str) -> None`
  - `async def broadcast_snapshot(self, job_id: str, version: int, saved_at: str, by: str | None) -> None`
  - `async def broadcast_reset(self, job_id: str, applied: Applied) -> None` (phát op `marks.reset` như op thường).

- [x] **Step 1: Viết test lỗi**

```python
def test_lock_is_exclusive(client): ...                 # A granted; B denied với by.name của A; cả phòng nhận {"t":"lock"}
def test_lock_released_on_disconnect(client): ...        # A đóng socket → B request → granted
def test_lock_expires(client): ...                       # clock giả +121 s → B granted
def test_lock_renew_extends(client): ...                 # A renew ở +100 s; ở +150 s B vẫn denied
def test_late_joiner_sees_current_lock(client): ...
def test_viewer_cannot_lock(client): ...
```

- [x] **Step 2–4:** FAIL → cài đặt → PASS
- [x] **Step 5: Commit** `feat(api): exclusive mesh/texture lock per canvas`

---

### Task 3: Lưu snapshot dưới khóa, tạo phiên bản, phát cho phòng

**Files:**
- Modify: `api/routers/studio_page.py` (chuyển `save_studio_project` thành dùng hub + versions; endpoint đã là `async def`)
- Modify: `api/main.py` (CORS headers; `app.state.canvas_versions = VersionStore(...)`), `api/errors.py`, `api/sharing/service.py` (`AuditAction` thêm `mesh_snapshot`, `version_restored`)
- Test: `api/tests/test_studio_page.py`, `api/tests/test_canvas_live.py`

**Interfaces:**
- Consumes: `check_lock`, `release`, `broadcast_snapshot` (Task 2); `VersionStore.ensure_original`, `create` (Task 1); `DocStore.marks_for_project`, `DocStore.load` (giai đoạn 2).
- Produces: `PUT /reconstructions/{id}/studio/project`:
  1. `require_canvas(edit=True)`.
  2. `check_lock(job_id, header X-Canvas-Lock)`: `"locked"` → 423 `canvas_locked`; `"required"` → 428 `canvas_lock_required`.
  3. Chỉ khi không có token hợp lệ: kiểm tra base `X-Studio-Base-Saved-At` như giai đoạn 1 (cho API client). Có token thì khóa đã tuần tự hóa việc lưu, bỏ qua kiểm tra base.
  4. Lưu file như cũ (marks lấy từ doc). `create(reason=X-Canvas-Reason hoặc "refine", files=<4 file Studio vừa lưu>, marks=<marks của doc>, doc_seq=<doc.seq>, saved_at=<stamp mới>)`.
  5. Audit `mesh_snapshot`.
  6. **Luôn** nhả khóa trong `finally` khi có token hợp lệ (kể cả 413/422).
  7. `broadcast_snapshot(job_id, version, saved_at, by=<conn của người giữ khóa hoặc None>)`.
  8. Trả thêm `"version"` trong body.
- Lỗi mới: `"canvas_locked": "Người khác đang chỉnh lưới hoặc texture. Vui lòng chờ."` (423), `"canvas_lock_required": "Cần giữ khóa chỉnh sửa trước khi lưu lưới hoặc texture."` (428).

- [x] **Step 1: Viết test lỗi**

```python
def test_snapshot_requires_the_lock_when_others_are_connected(worker_client): ...   # 428; token của người khác → 423
def test_snapshot_creates_a_version_and_broadcasts(worker_client): ...              # B nhận {"t":"snapshot","version":1,...}; versions: [1 refine, 0 original]
def test_oversized_snapshot_releases_the_lock(settings): ...                         # 413; lock.request tiếp theo của B → granted
def test_api_client_can_save_when_room_is_empty(worker_client): ...                  # không token, phòng rỗng → 200
```

- [x] **Step 2–4:** FAIL → cài đặt → PASS (cả test cũ)
- [x] **Step 5: Commit** `feat(api): locked studio snapshots create versions`

---

### Task 4: Phiên bản định kỳ

**Files:**
- Modify: `api/collab/hub.py`
- Test: `api/tests/test_canvas_live.py`

**Interfaces:**
- Consumes: `VersionStore.create`, `latest` (Task 1); `DocStore.load` (giai đoạn 2).
- Produces: `CanvasHub.__init__` thêm `versions: VersionStore`, `periodic_seconds: float = 600`, `check_seconds: float = 60`. Mỗi phòng giữ `last_version_at` (theo `clock()`, đặt lúc mở phòng và mỗi khi `broadcast_snapshot` chạy). Mỗi phòng có task gọi `tick` mỗi `check_seconds`: nếu `clock() - last_version_at >= periodic_seconds` và `doc.seq > latest().doc_seq` → `create(reason="periodic", marks=<marks của doc>, doc_seq=doc.seq, actor=None)` (không file, trỏ file phiên bản mới nhất), đặt lại `last_version_at`. Phòng đóng thì dừng task.
- `async def tick(self, job_id: str) -> int | None` — một lần kiểm tra (test gọi trực tiếp với clock giả); trả version mới hoặc None.

- [x] **Step 1: Viết test lỗi**

```python
def test_periodic_version_only_after_new_ops(client): ...   # tick khi chưa có op → None; có op + clock +600 → version reason "periodic"; tick ngay sau → None
```

- [x] **Step 2–4:** FAIL → cài đặt → PASS
- [x] **Step 5: Commit** `feat(api): periodic canvas versions`

---

### Task 5: API phiên bản: danh sách, xem, khôi phục

**Files:**
- Modify: `api/routers/canvases.py`, `api/schemas.py`, `api/routers/studio_page.py` (tách hàm render dùng chung)
- Test: `api/tests/test_canvas_versions.py`

**Interfaces:**
- Consumes: `VersionStore` (Task 1), `DocStore.load`, `reset`, `marks_for_project` (giai đoạn 2), `prepare_project_outputs(raw, marks_override)` (giai đoạn 2), `CanvasHub.lock_holder`, `broadcast_snapshot`, `broadcast_reset` (Task 2).
- Produces:
  - `studio_page.py`: `render_studio_response(request: Request, obj_text: str, mtl_text: str, texture: bytes | None, state: dict | None, extra_headers: dict[str, str]) -> Response` — phần dựng HTML, CSP, gzip hiện có của `studio_page`, dùng lại cho trang phiên bản.

| Method & path | Quyền | Hành vi |
|---|---|---|
| `GET /canvases/{id}/versions` | có quyền canvas | `{"items":[{version, reason, detail, created_by_name, created_at, files_version, mine}]}` mới nhất trước (`mine` = `created_by` là người gọi); tự `ensure_original` |
| `GET /canvases/{id}/versions/{n}/studio` | có quyền canvas | HTML Studio dựng từ file của phiên bản n; state lấy từ `studio_project.json` của file đó (nếu có) với marks thay bằng cột `marks` của n (cùng hàm chuyển marks sang dạng cũ mà `marks_for_project` dùng); 404 `version_not_found` |
| `POST /canvases/{id}/versions/{n}/restore?keep_marks=false` | edit | xem dưới đây |

  - Khôi phục, theo thứ tự:
    1. n không tồn tại → 404 `version_not_found`. `lock_holder` khác None → 423 `canvas_locked`.
    2. Header `X-Canvas-Expect-Files` có và khác `files_version(latest)` → 409 `version_conflict`.
    3. Ghi file đang dùng: `files_version(n) == 0` → `prune_outputs` giữ mọi tên hiện có trừ `STUDIO_OBJ`, `STUDIO_MTL`, `STUDIO_PROJECT` và texture Studio (nếu khác texture gốc), để trang rơi về kết quả gốc. Ngược lại → `keep_marks` false: `save_outputs` với file của n; `keep_marks` true: `prepare_project_outputs(<studio_project.json của n>, marks_override=marks_for_project(job_id))` rồi `save_outputs`.
    4. `keep_marks` false → `DocStore.reset(job_id, marks của n, actor_id)` rồi `broadcast_reset`. `keep_marks` true → không đụng marks.
    5. `create(reason="restore", detail={"from": n, "undo": keep_marks}, files_from=n, marks=<marks của doc sau bước 4>, doc_seq=<doc.seq>, actor=principal)` — không chép file, chỉ trỏ.
    6. Audit `version_restored` (detail `{"from": n, "version": <mới>}`), `broadcast_snapshot(job_id, <mới>, saved_at, by=None)`. Trả `{"version": <mới>}`.
  - `keep_marks=true` là "Hoàn tác chỉnh lưới": đổi lưới/texture về trước thao tác nặng, giữ nguyên marks mọi người vẽ sau đó.
- Lỗi mới: `"version_not_found": "Không tìm thấy phiên bản."`, `"version_conflict": "Canvas đã có phiên bản mới hơn. Vui lòng xem lại lịch sử."`.

- [x] **Step 1: Viết test lỗi**

```python
def test_list_and_view_versions(worker_client): ...           # viewer xem được danh sách và trang v0
def test_restore_creates_a_new_version(worker_client): ...    # restore v1 → v3 reason "restore" detail {"from":1}; v2 vẫn còn
def test_restore_original_drops_studio_files(worker_client): ...  # GET studio sau restore v0 → X-Studio-Source "original"
def test_restore_resets_marks_and_stale_ops(client): ...      # B đang có mark X; restore về bản không có X → B update X → nack stale; B add mark mới → ok
def test_restore_requires_edit(worker_client): ...            # viewer → 403 canvas_read_only; người không có quyền → 404
def test_heavy_undo_keeps_marks(client): ...                  # A refine → v1; B thêm mark; A restore 0?keep_marks=true + Expect-Files 1 → mark của B còn, studio "original"; gửi lại Expect-Files 1 → 409
def test_restore_blocked_while_locked(client): ...            # A giữ khóa → B restore → 423
def test_version_page_uses_version_marks(worker_client): ...  # v2 periodic trỏ file v1 nhưng hiện marks của v2
```

- [x] **Step 2–4:** FAIL → cài đặt → PASS
- [x] **Step 5: Commit** `feat(api): canvas version history endpoints`

---

### Task 6: Template: khóa quanh thao tác nặng, camera, bỏ nút Lưu

**Files:**
- Modify: `api/services/studio_viewer/build_template.py`
- Regenerate: `api/services/studio_viewer/studio.html`
- Test: `api/tests/test_studio_page.py`

**Interfaces:**
- Consumes: message iframe trong Global Constraints; hàm template có sẵn `window.executeMeshRefine`, `window.executeGeometryCrop`, `applyMeshWeldAtPoint`, `apply3DHealAtHit`, `applyBlurAtPixel`, `window.setHealMode`, `window.saveProject`, `window.selectTool`.
- Produces (JS trong template, chỉ có tác dụng khi `window.arucoLive`):
  - `arucoWithLock(kind, reason, run)` — gửi `ARUCO_COLLAB_LOCK_REQUEST {kind, reason}`, chờ `ARUCO_COLLAB_LOCK_RESULT`; được → chạy `run()` rồi gọi `window.saveProject()` để xuất project (message `ARUCO_STUDIO_PROJECT` thêm `reason`); bị từ chối → HUD `"⏳ {by.name} đang chỉnh lưới hoặc texture."`.
  - Bọc: `executeMeshRefine` (kind `mesh`, reason `refine`), `executeGeometryCrop` (`mesh`, `crop`), lần weld đầu tiên trong phiên weld (`mesh`, `weld`), nét heal/blur đầu tiên trong phiên heal (`texture`, `heal`). Phiên weld/heal kết thúc khi rời công cụ hoặc sau `HEAL_IDLE_SECONDS` không có nét mới → xuất project (server nhả khóa khi lưu xong). `run()` ném lỗi hoặc người dùng hủy hộp thoại refine/crop → gửi `ARUCO_COLLAB_LOCK_RELEASE {}`.
  - `ARUCO_COLLAB_LOCK {by, kind, offline}` từ parent: `offline` true hoặc `by` khác mình → vô hiệu hóa nút refine/crop/weld/heal (thêm class `aruco-locked` vào `body`, CSS làm mờ và chặn click); offline thì HUD `"Mất kết nối — tạm khóa chỉnh lưới và vá texture."`; `by` null và không offline → bỏ class.
  - `ARUCO_CAMERA_GET` → trả `ARUCO_CAMERA {camera: {position:[x,y,z], target:[x,y,z], zoom}}`; `ARUCO_CAMERA_SET {camera}` → đặt lại camera/controls.
  - Ẩn nút "Lưu Project" khi `arucoLive` (CSS `body.aruco-live` + class thêm lúc nhận `ARUCO_COLLAB_MODE {live: true}`).

- [x] **Step 1: Viết test lỗi** — kiểm tra các chuỗi `ARUCO_COLLAB_LOCK_REQUEST`, `ARUCO_CAMERA_SET`, `function arucoWithLock`, `body.aruco-locked`, `body.aruco-live` có trong template; `test_studio_template_matches_its_generator` pass.
- [x] **Step 2–4:** FAIL → sửa `build_template.py`, sinh lại `studio.html` → PASS
- [x] **Step 5: Commit** `feat(studio): lock heavy edits and snapshot automatically`

---

### Task 7: Frontend: khóa, snapshot, undo thao tác nặng, lịch sử phiên bản

**Files:**
- Modify: `apps/src/lib/collab-protocol.ts`, `apps/src/lib/collab-client.ts`, `apps/src/components/studio-viewer.tsx`, `apps/src/lib/api.ts`
- Create: `apps/src/components/version-history.tsx`
- Test: `apps/src/lib/collab-client.test.ts`, `apps/src/components/studio-viewer.test.tsx`, `apps/src/components/version-history.test.tsx`

**Interfaces:**
- Consumes: message WebSocket/iframe mới (Global Constraints); endpoint Task 3, Task 5.
- Produces:
  - `CollabClient` thêm `requestLock(kind: "mesh" | "texture"): Promise<{ token: string } | { by: Peer } | { offline: true }>` (không live → `{ offline: true }` ngay), `releaseLock(token: string): void`, và sự kiện `onLock(by: Peer | null, kind: string | null)`, `onSnapshot(version: number, savedAt: string, by: string | null)`. Khi đang giữ token, client tự gửi `lock.renew` mỗi 30 s; dừng khi `releaseLock`, khi nhận `{"t":"lock","by":null}` hoặc khi socket đóng.
  - `StudioViewer`:
    - `ARUCO_COLLAB_LOCK_REQUEST` → `requestLock` → trả `ARUCO_COLLAB_LOCK_RESULT`; giữ token trong ref. `ARUCO_COLLAB_LOCK_RELEASE` → `releaseLock`.
    - `ARUCO_STUDIO_PROJECT` khi live → PUT kèm `X-Canvas-Lock`, `X-Canvas-Reason`; xong (kể cả lỗi) thì xóa token; lỗi → thông báo lỗi API như nút Lưu cũ.
    - `onLock` → gửi `ARUCO_COLLAB_LOCK` vào iframe và hiện trên thanh `"{name} đang chỉnh lưới…"` (kind `mesh`) hoặc `"{name} đang vá texture…"` (kind `texture`).
    - `onStatus` khác live → gửi `ARUCO_COLLAB_LOCK {by: null, kind: null, offline: true}`; về live → gửi lại trạng thái khóa hiện tại với `offline: false`.
    - `onSnapshot` của người khác → gửi `ARUCO_CAMERA_GET`, nhận camera, tải lại trang Studio (source `auto`), sau khi iframe load gửi `ARUCO_CAMERA_SET` rồi `ARUCO_COLLAB_RESET` với `client.marks()`.
    - Bỏ nút "Mở kết quả gốc / Mở bản đã lưu" và dòng "Đã lưu lúc…" khi live; thay bằng nút `"Lịch sử phiên bản"` mở `VersionHistory`.
    - Hoàn tác thao tác nặng: `m = items[0].files_version`; nút `"Hoàn tác chỉnh lưới"` chỉ bật khi phiên bản m có `mine` true và `reason` thuộc `refine|crop|weld|heal` (tức chưa ai chỉnh lưới/texture sau mình; phiên bản `periodic` xen giữa không chặn). Bấm → `POST versions/{m-1}/restore?keep_marks=true` với `X-Canvas-Expect-Files: m`; 409 → thông báo `"Đã có thay đổi mới hơn, hãy dùng lịch sử phiên bản."`. Danh sách phiên bản được tải lại sau mỗi `onSnapshot`.
  - `VersionHistory({ jobId, role, onRestored }: { jobId: string; role: CanvasRole; onRestored(version: number): void })` — dialog `"Lịch sử phiên bản"`; mỗi dòng `"v{n} · {date} · {created_by_name} · {nhãn lý do}"`; nút `"Xem"` mở iframe `/canvases/{id}/versions/{n}/studio` và khi iframe load gửi `ARUCO_COLLAB_MODE {role: "viewer", live: false}` để chỉ đọc; nút `"Khôi phục"` (ẩn với viewer) mở AlertDialog `"Khôi phục v{n}? Canvas hiện tại vẫn được giữ trong lịch sử."` → `POST restore` (không header expect); 423 → `"{tên} đang chỉnh lưới, thử lại sau."`.
  - `api.ts`: `export type CanvasVersion = { version: number; reason: string; detail: Record<string, unknown> | null; created_by_name: string; created_at: string; files_version: number; mine: boolean }`, `versionLabel(v: CanvasVersion): string` (nhãn ở Global Constraints).

- [x] **Step 1: Viết test lỗi**

```ts
it("requests the lock and saves with the token", ...);
it("shows who holds the lock", ...);
it("reloads on a remote snapshot and restores the camera", ...);
it("enables heavy undo only for my latest heavy version", ...);   // periodic sau đó vẫn bật; refine của người khác sau đó → tắt
it("disables heavy tools while offline", ...);
it("renews the lock every 30 seconds while held", ...);
it("lists versions with reason labels and restores after confirmation", ...);
it("hides restore for viewers", ...);
```

- [x] **Step 2–4:** FAIL → cài đặt → PASS (`npm test`, `npx tsc -b`)
- [x] **Step 5: Commit** `feat(apps): mesh locks, snapshots and version history`

---

### Task 8: Kiểm tra toàn bộ giai đoạn 3

**Files:**
- Modify: `apps/e2e/live-canvas.spec.ts`, `docs/adr/0002-canvas-sharing.md` (trạng thái: cả 3 giai đoạn đã triển khai), `api/README.md`, `USER_GUIDE_VI.md` (mục "Chia sẻ canvas")

- [x] **Step 1: Thêm e2e** — A bấm Làm mịn → B thấy "A… đang chỉnh lưới…" và nút làm mịn bị khóa; A xong → B tải lại, mesh mới, camera B giữ nguyên; A mở Lịch sử phiên bản → khôi phục v0 → cả hai thấy kết quả gốc.
- [x] **Step 2:** Chạy toàn bộ test API, frontend, `npm run build`. Expected: pass.
- [x] **Step 3:** Chạy e2e với stack local. Expected: pass; nếu không chạy được, ghi rõ vào mô tả PR.
- [x] **Step 4: Commit** `docs: canvas sharing complete`
