# Chia sẻ canvas — Giai đoạn 1: quyền truy cập theo email — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.
> **Codex:** làm lần lượt từng task, mỗi task một commit, đánh dấu checkbox khi xong. Không làm task của giai đoạn sau. Claude sẽ review cả branch sau khi xong.

**Goal:** Owner/admin chia sẻ canvas Studio của một dự án cho email khác với quyền Xem hoặc Sửa; người nhận đăng nhập đúng email thì mở được canvas, ngoài ra không thấy gì của job.

**Architecture:** Bảng `canvas_shares` (khóa theo job + email đã chuẩn hóa) và `share_audit`. Một hàm `resolve_canvas_access` quyết định vai trò hiệu lực (`owner`/`editor`/`viewer`) cho mọi endpoint canvas; endpoint `/reconstructions/*` giữ nguyên phạm vi owner/admin. Router mới `/api/v1/canvases` phục vụ thông tin canvas, ảnh preview, danh sách share, nhật ký. Lưu Studio có kiểm tra xung đột (409) qua header base. Retention không còn xóa canvas.

**Tech Stack:** FastAPI, SQLAlchemy 2, Alembic, PostgreSQL 17, pytest; React 19, TanStack Router/Query, Radix Dialog/Tabs, Vitest + Testing Library.

**Spec:** `docs/adr/0002-canvas-sharing.md`

## Global Constraints

- Trước khi bắt đầu: working tree sạch, tạo branch `feat/canvas-sharing` từ `dev`.
- Không thêm dependency Python/JS mới ở giai đoạn này.
- Không sửa `api/services/studio_viewer/studio.html` ở giai đoạn này.
- Migration tiếp nối chuỗi hiện có: `0006_canvas_sharing`, `down_revision = "0005_project_names"`.
- Email luôn chuẩn hóa bằng `api.auth.normalize_email` trước khi lưu hoặc so sánh.
- Quyền share: `"viewer"` (Chỉ xem) | `"editor"` (Có thể sửa). Vai trò hiệu lực thêm `"owner"` cho owner và admin.
- Role tài khoản `patient` luôn bị hạ xuống `viewer` lúc truy cập.
- Không có quyền → luôn 404 `job_not_found`, không bao giờ 403, trên mọi endpoint canvas và reconstruction.
- Tối đa 50 email được share trên một canvas (`SHARE_LIMIT = 50`).
- Email không bao giờ nằm trong URL (path/query): share và thu hồi gửi email trong JSON body.
- Lỗi dùng `ApiError(status, code)`; mã mới thêm vào `api/errors.py::MESSAGES` với câu tiếng Việt cho sẵn trong task.
- Chữ trên UI tiếng Việt, dùng đúng chuỗi ghi trong plan.
- Lệnh test API: `ARUCO_TEST_DATABASE_URL=postgresql+psycopg://aruco_test@127.0.0.1:55432/aruco_test .venv/bin/python -m pytest api/tests -q -m "not slow"` (Postgres tạm, không dùng DB dev).
- Lệnh test frontend: `cd apps && npm test` và `cd apps && npx tsc -b`.

## Review Focus

- Email khác hoa/thường hoặc có khoảng trắng (`"  BS.An@Example.COM "`) khi share phải khớp tài khoản `bs.an@example.com` — test ở Task 2.
- Owner xóa dự án đã share → người nhận nhận 404, danh sách "Được chia sẻ với tôi" rỗng, dòng audit vẫn còn — test ở Task 3.
- Patient được share quyền Sửa → chỉ xem được, PUT bị từ chối — test ở Task 2 và Task 4.
- Người được share gọi `/reconstructions/{id}`, `/files`, `/files/{name}`, `/archive`, `/input-video`, `DELETE` → 404 — test ở Task 4.
- Retention chạy trên job đã share quá 7 ngày → canvas vẫn mở được, lần quét thứ hai không đổi gì — test ở Task 5.

---

### Task 1: Bảng `canvas_shares` và `share_audit`

**Files:**
- Create: `api/migrations/versions/0006_canvas_sharing.py`
- Create: `api/sharing/__init__.py` (rỗng)
- Create: `api/sharing/models.py`
- Modify: `api/tests/conftest.py` (chuyển helper `account`, `submit_as`, `complete` từ `api/tests/test_storage_accounts.py` sang đây; file cũ import lại từ conftest)
- Test: `api/tests/test_canvas_sharing.py`

**Interfaces:**
- Produces:
  - `CanvasShareRecord` (`__tablename__ = "canvas_shares"`): `job_id: str` (String(32), FK `reconstruction_jobs.id` ON DELETE CASCADE, PK), `email: str` (String(320), PK), `role: str` (String(8), CHECK `role IN ('viewer','editor')` tên `ck_canvas_shares_role`), `created_by: uuid.UUID | None` (FK `users.id` ON DELETE SET NULL), `created_at: datetime` (timestamptz, default `utcnow`). Index `ix_canvas_shares_email(email)`.
  - `ShareAuditRecord` (`__tablename__ = "share_audit"`): `id: int` (BigInteger, PK, autoincrement), `job_id: str` (String(32), **không** FK để còn lại sau khi job bị xóa), `actor_id: uuid.UUID | None` (FK `users.id` ON DELETE SET NULL), `actor_email: str` (String(320)), `action: str` (String(32)), `detail: dict | None` (JSONB), `at: datetime` (timestamptz, default `utcnow`). Index `ix_share_audit_job_at(job_id, at)`.
  - Cả hai kế thừa `api.models.Base`.
  - Helper test trong conftest: `account(client, role, email) -> tuple[dict, dict]` (user JSON, header Bearer), `submit_as(client, headers, **extra) -> str` (job id), `complete(store, job_id) -> None` (giữ nguyên thân hiện tại, thêm ghi `preview_frontal.png` bytes PNG nhỏ).

- [ ] **Step 1: Viết test lỗi**

```python
def test_shares_cascade_with_job_and_audit_survives(client):
    _, owner = account(client, "doctor", "owner@example.com")
    job_id = submit_as(client, owner)
    store = client.app.state.store
    complete(store, job_id)
    with client.app.state.database.session() as session:
        session.add(CanvasShareRecord(job_id=job_id, email="b@example.com", role="viewer"))
        session.add(ShareAuditRecord(job_id=job_id, actor_email="owner@example.com", action="share_granted"))
    store.delete(job_id)
    with client.app.state.database.session() as session:
        assert session.scalar(select(func.count()).select_from(CanvasShareRecord)) == 0
        assert session.scalar(select(func.count()).select_from(ShareAuditRecord)) == 1

def test_share_role_is_constrained(client):
    # insert role="owner" → IntegrityError
```

- [ ] **Step 2: Chạy test, xác nhận FAIL** (`ImportError: api.sharing.models`)
- [ ] **Step 3: Viết migration và models theo Interfaces.** `downgrade()` drop index rồi drop 2 bảng.
- [ ] **Step 4: Chạy `api/tests/test_canvas_sharing.py` và `api/tests/test_storage_accounts.py`, xác nhận PASS**
- [ ] **Step 5: Commit** `feat(api): add canvas share and audit tables`

---

### Task 2: Giải quyết quyền truy cập canvas

**Files:**
- Create: `api/sharing/access.py`
- Modify: `api/errors.py` (thêm `"canvas_read_only": "Bạn chỉ có quyền xem canvas này."`)
- Test: `api/tests/test_canvas_sharing.py`

**Interfaces:**
- Consumes: `CanvasShareRecord` (Task 1), `api.auth.Principal`, `api.jobs.models.ReconstructionRecord`.
- Produces:
  - `CanvasRole = Literal["owner", "editor", "viewer"]`
  - `@dataclass(frozen=True) class CanvasAccess: job_id: str; role: CanvasRole; owner_id: uuid.UUID | None` với property `can_edit -> bool` (owner hoặc editor) và `can_manage -> bool` (owner).
  - `resolve_canvas_access(session: Session, job_id: str, principal: Principal) -> CanvasAccess | None`. Quy tắc theo thứ tự: job không tồn tại → `None`; `principal.is_admin` → `owner`; `row.owner_id == principal.id` → `owner`; job khác `succeeded` → `None`; có dòng share với `email == normalize_email(principal.email)` → role của dòng, hạ thành `viewer` nếu `principal.role == "patient"`; còn lại `None`.
  - `require_canvas(request: Request, job_id: str, *, edit: bool = False, manage: bool = False) -> CanvasAccess`: dùng `request.state.principal` và `request.app.state.database`; `None` → `ApiError(404, "job_not_found")`; `edit` mà không `can_edit` → `ApiError(403, "canvas_read_only")`; `manage` mà không `can_manage` → `ApiError(403, "forbidden")`.

- [ ] **Step 1: Viết test lỗi** — dựng Principal từ dòng `User` (helper `principal_for(session, email) -> Principal` trong file test).

```python
@pytest.mark.parametrize("share_role, account_role, expected", [
    ("viewer", "doctor", "viewer"),
    ("editor", "doctor", "editor"),
    ("editor", "patient", "viewer"),
])
def test_shared_roles(client, share_role, account_role, expected): ...
    # owner share cho "  BS.An@Example.COM " → tài khoản bs.an@example.com có role expected

def test_owner_and_admin_are_owners(client): ...          # role == "owner", can_manage
def test_stranger_has_no_access(client): ...               # resolve → None
def test_share_before_account_exists(client): ...          # share email chưa có tài khoản, admin tạo tài khoản sau → có quyền
def test_unfinished_job_is_not_shared(client): ...         # job "queued" có dòng share → None với người nhận, owner vẫn "owner"
```

- [ ] **Step 2: Chạy test, xác nhận FAIL**
- [ ] **Step 3: Viết `api/sharing/access.py` theo Interfaces**
- [ ] **Step 4: Chạy test, xác nhận PASS**
- [ ] **Step 5: Commit** `feat(api): resolve effective canvas role`

---

### Task 3: Service share và router `/api/v1/canvases`

**Files:**
- Create: `api/sharing/service.py`
- Create: `api/routers/canvases.py`
- Modify: `api/schemas.py`, `api/main.py` (include router trong vòng lặp `protected`), `api/errors.py`
- Modify: `api/README.md` (bảng endpoint)
- Test: `api/tests/test_canvas_sharing.py`

**Interfaces:**
- Consumes: `resolve_canvas_access`, `require_canvas`, `CanvasAccess` (Task 2).
- Produces (service, mọi hàm nhận `session` đang mở):
  - `SHARE_LIMIT = 50`
  - `AuditAction = Literal["canvas_opened", "share_granted", "share_role_changed", "share_revoked", "studio_saved"]` (giai đoạn 2–3 sẽ mở rộng).
  - `record(session, job_id: str, actor: Principal, action: AuditAction, detail: dict | None = None) -> None`
  - `put_share(session, job_id: str, email: str, role: Literal["viewer", "editor"], actor: Principal) -> Literal["granted", "changed", "unchanged"]` — tự ghi audit `share_granted`/`share_role_changed` (detail `{"email", "role"}`).
  - `revoke_share(session, job_id: str, email: str, actor: Principal) -> bool` — ghi `share_revoked` khi xóa được.
  - `list_shares(session, job_id: str) -> list[dict]` — `{"email", "role", "created_at"}`, sắp theo `created_at`. Không trả thông tin email đã có tài khoản hay chưa.
  - `shared_with(session, principal: Principal) -> list[dict]` — các job `succeeded` share cho email của principal: `{"id", "project_name", "owner_name", "role", "created_at", "shared_at"}`; `owner_name` = `users.name` hoặc email owner; `role` đã áp giới hạn patient.
  - `audit_log(session, job_id: str, limit: int = 200) -> list[dict]` — `{"at", "actor_email", "action", "detail"}`, mới nhất trước.
- Produces (schemas): `ShareRole = Literal["viewer", "editor"]`; `ShareInput(email: str, role: ShareRole)` với validator chuẩn hóa email; `RevokeInput(email: str)`; `ShareItem`, `ShareList`, `SharedCanvas`, `SharedCanvasList`, `CanvasInfo(id, project_name, status, role, owner_name, created_at)`, `AuditItem`, `AuditList`.
- Produces (router, prefix `/canvases`, tag `canvases`):

| Method & path | Quyền | Trả về |
|---|---|---|
| `GET /canvases/shared-with-me` | đăng nhập | `SharedCanvasList` |
| `GET /canvases/{job_id}` | có quyền canvas | `CanvasInfo` |
| `GET /canvases/{job_id}/preview` | có quyền canvas | `preview_frontal.png`, `Cache-Control: private, no-store`; thiếu file → 404 `file_not_found` |
| `GET /canvases/{job_id}/shares` | manage | `ShareList` |
| `POST /canvases/{job_id}/shares` body `ShareInput` | manage | `ShareItem` (upsert) |
| `POST /canvases/{job_id}/shares/revoke` body `RevokeInput` | manage | 204; email không có trong danh sách → 404 `share_not_found` |
| `GET /canvases/{job_id}/audit` | manage | `AuditList` |

- Lỗi mới trong `MESSAGES`:
  - `"share_self": "Không thể chia sẻ cho chính chủ sở hữu dự án."` → 422 khi email trùng email owner.
  - `"share_limit": "Mỗi canvas chỉ chia sẻ tối đa 50 email."` → 409 khi thêm email mới mà đã có 50.
  - `"share_not_found": "Email này chưa được chia sẻ."` → 404.
  - Share job chưa `succeeded` → 409 `job_not_finished` (mã có sẵn).

- [ ] **Step 1: Viết test lỗi**

```python
def test_share_flow(client):
    # owner (doctor) share cho b@example.com quyền viewer
    # b: GET /canvases/shared-with-me → items[0]["id"] == job_id, role "viewer", owner_name "Tên thử nghiệm"
    # b: GET /canvases/{id} → role "viewer"; GET /canvases/{id}/preview → 200
    # b: GET /canvases/{id}/shares → 403 forbidden
    # c (không được share): GET /canvases/{id} → 404 job_not_found
    # owner: POST shares {email: "B@Example.com", role: "editor"} → b thấy role "editor"
    # owner: GET audit → actions ["share_role_changed", "share_granted"] (mới nhất trước)

def test_share_rejects_owner_email_and_limit(client):
    # share cho email owner → 422 share_self
    # 50 email khác nhau OK; email thứ 51 → 409 share_limit; đổi role email thứ 1 vẫn OK

def test_revoke_and_owner_delete(client):
    # revoke b → b GET /canvases/{id} 404; revoke lại → 404 share_not_found
    # share lại cho b, owner DELETE /reconstructions/{id} → b shared-with-me == [], audit rows vẫn còn trong DB

def test_admin_manages_any_canvas(client): ...   # AUTH (admin) POST shares trên job của doctor → 200
```

- [ ] **Step 2: Chạy test, xác nhận FAIL**
- [ ] **Step 3: Viết service, schemas, router; include trong `create_app`**
- [ ] **Step 4: Chạy test, xác nhận PASS**
- [ ] **Step 5: Commit** `feat(api): canvas share endpoints`

---

### Task 4: Studio dùng quyền canvas, chỉ-xem và kiểm tra xung đột khi lưu

**Files:**
- Modify: `api/routers/studio_page.py`
- Modify: `api/main.py` (CORS `allow_headers` thêm `"X-Studio-Base-Saved-At"`; `expose_headers` thêm `"X-Studio-Current-Saved-At"`)
- Modify: `api/errors.py`
- Test: `api/tests/test_canvas_sharing.py`, `api/tests/test_studio_page.py` (test cũ phải vẫn pass)

**Interfaces:**
- Consumes: `require_canvas` (Task 2), `record` (Task 3).
- Produces:
  - `GET /reconstructions/{job_id}/studio`: dùng `require_canvas(request, job_id)` và store nội bộ `request.app.state.store` (không scoped) sau khi đã qua kiểm tra quyền. Ghi audit `canvas_opened`. Header mới `X-Studio-Current-Saved-At` = stamp của bản đã lưu hiện tại (mọi `source`), vắng nếu chưa từng lưu.
  - `PUT /reconstructions/{job_id}/studio/project`: `require_canvas(..., edit=True)`. Header tùy chọn `X-Studio-Base-Saved-At` (`"original"` hoặc stamp). Nếu có header mà khác stamp hiện tại (`"original"` khi chưa có bản lưu) → `ApiError(409, "studio_conflict", detail={"saved_at": <stamp hiện tại hoặc None>})`. Không gửi header = ghi đè. Kiểm tra + ghi chạy dưới khóa riêng từng job: `_save_lock(job_id: str) -> threading.Lock` (dict cấp module, có lock bảo vệ). Ghi audit `studio_saved` (detail `{"saved_at"}`).
  - Lỗi mới: `"studio_conflict": "Người khác đã lưu canvas này sau khi bạn mở. Hãy tải bản mới hoặc ghi đè."`
  - Không đổi gì ở `api/routers/reconstructions.py`: người được share tự động nhận 404 vì store scoped.

- [ ] **Step 1: Viết test lỗi**

```python
def test_viewer_opens_but_cannot_save(worker_client): ...
    # viewer: GET studio 200; PUT project → 403 canvas_read_only
def test_patient_editor_cannot_save(worker_client): ...     # share editor cho patient → PUT 403
def test_editor_saves_with_conflict_check(worker_client):
    # editor PUT với base "original" → 200, saved_at = s1
    # owner PUT với base "original" → 409, detail["saved_at"] == s1
    # owner PUT với base s1 → 200; PUT không header → 200
    # GET studio?source=original → header X-Studio-Current-Saved-At == stamp mới nhất
def test_grantee_sees_only_the_canvas(worker_client):
    # editor: GET /reconstructions/{id}, /files, /files/face_model_calibrated.obj, /archive, /input-video → 404
    # editor: DELETE /reconstructions/{id} → 404, job vẫn còn
def test_stranger_studio_is_404(worker_client): ...
def test_studio_audit(worker_client): ...                   # audit có canvas_opened và studio_saved
```

- [ ] **Step 2: Chạy test, xác nhận FAIL**
- [ ] **Step 3: Sửa `studio_page.py` theo Interfaces**
- [ ] **Step 4: Chạy `test_canvas_sharing.py` + `test_studio_page.py`, xác nhận PASS**
- [ ] **Step 5: Commit** `feat(api): open studio through canvas access`

---

### Task 5: Retention giữ lại canvas

**Files:**
- Modify: `api/services/studio_viewer/__init__.py`
- Modify: `api/jobs/store.py`
- Modify: `api/jobs/worker.py` (`sweep_expired`)
- Modify: `api/README.md` (dòng `API_RETENTION_DAYS`), `deployment-docker.md` (đoạn retention), `.env.example` (comment)
- Test: `api/tests/test_canvas_retention.py`

**Interfaces:**
- Produces:
  - `studio_viewer.canvas_file_names(original_mtl: str | None) -> frozenset[str]` = `{ORIGINAL_OBJ, ORIGINAL_MTL, STUDIO_OBJ, STUDIO_MTL, STUDIO_TEXTURE, STUDIO_PROJECT, "preview_frontal.png"}` ∪ `{texture_name_from_mtl(original_mtl)}` khi có.
  - `JobStore.prune_outputs(job_id: str, keep: frozenset[str]) -> list[str]` — xóa mọi file output không nằm trong `keep` (file local, object R2 qua `_delete_objects`, cập nhật index artifact), xóa `results.zip` cache; trả tên đã xóa, sắp xếp.
  - `JobWorker.sweep_expired() -> int`: job quá hạn có `status == "succeeded"` → nếu chưa có `pruned_at` thì `prune_outputs(job_id, canvas_file_names(<nội dung ORIGINAL_MTL nếu có>))` rồi `store.update(job_id, pruned_at=utcnow())`; job quá hạn khác → `store.delete` như cũ. Trả số job đã prune hoặc xóa.
- Nội dung doc mới: "Sau `API_RETENTION_DAYS` ngày, job lỗi/hủy bị xóa; job thành công chỉ giữ lại canvas (mesh, texture, project Studio, ảnh preview), các tệp kết quả khác bị xóa. Canvas chỉ mất khi owner xóa dự án."

- [ ] **Step 1: Viết test lỗi**

```python
def test_sweep_keeps_the_canvas_of_old_succeeded_jobs(settings): ...
    # job succeeded, finished_at = 8 ngày trước, có reconstruction_report.json + canvas files
    # sweep_expired() == 1; reconstruction_report.json mất; face_model_calibrated.obj, preview còn
    # job payload có pruned_at; người được share GET studio vẫn 200
    # chạy sweep_expired() lần 2 == 0, danh sách file không đổi
def test_sweep_still_deletes_old_failed_jobs(settings): ...   # job failed 8 ngày → biến mất
def test_canvas_file_names_include_original_texture(): ...    # mtl "map_Kd texture.png" → "texture.png" thuộc tập
```

- [ ] **Step 2: Chạy test, xác nhận FAIL**
- [ ] **Step 3: Viết `canvas_file_names`, `prune_outputs`, sửa `sweep_expired`, cập nhật doc**
- [ ] **Step 4: Chạy test, xác nhận PASS**
- [ ] **Step 5: Commit** `feat(api): retention keeps studio canvases`

---

### Task 6: Trang canvas đọc từ `/canvases` và màn hình không có quyền

**Files:**
- Modify: `apps/src/lib/api.ts`
- Create: `apps/src/components/canvas-unavailable.tsx`
- Modify: `apps/src/pages/studio-home.tsx` (`StudioProjectPage`)
- Test: `apps/src/pages/studio-home.test.tsx`

**Interfaces:**
- Produces (`apps/src/lib/api.ts`):

```ts
export type CanvasRole = "owner" | "editor" | "viewer";
export type ShareRole = Exclude<CanvasRole, "owner">;
export type CanvasInfo = { id: string; project_name: string | null; status: Job["status"]; role: CanvasRole; owner_name: string; created_at: string };
export type SharedCanvas = { id: string; project_name: string | null; owner_name: string; role: ShareRole; created_at: string; shared_at: string };
export type CanvasShare = { email: string; role: ShareRole; created_at: string };
export type AuditEvent = { at: string; actor_email: string; action: string; detail: Record<string, unknown> | null };
export const canvasesPath = "/api/v1/canvases";
export const roleText: Record<CanvasRole, string> = { owner: "Chủ sở hữu", editor: "Có thể sửa", viewer: "Chỉ xem" };
```

  - `CanvasUnavailable()` — tiêu đề `"Không tìm thấy dự án hoặc bạn không có quyền"`, dòng `"Đang đăng nhập: {email}"` (từ `useAuth().user.email`), nút `"Đổi tài khoản"` gọi `auth.logout()` (RootLayout tự chuyển về `/login?project=<id>` vì pathname vẫn là `/studio/<id>`).
  - `StudioProjectPage`: query key `["canvas", jobId]`, `json<CanvasInfo>(`${canvasesPath}/${id}`)`; lỗi `ApiError` status 404 → `<CanvasUnavailable />`. Owner xem job chưa xong vẫn thấy trạng thái + link chi tiết như cũ. Người được share thấy badge `roleText[role]` cạnh tiêu đề. Truyền `role` vào `StudioViewer` (Task 9 thêm prop).

- [ ] **Step 1: Viết test lỗi** — mock `fetch` theo URL (không trả cùng một body cho mọi URL).

```tsx
it("shows the unavailable screen with the signed-in email on 404", async () => { ... });
it("shows the role badge for a shared canvas", async () => { ... });   // role viewer → "Chỉ xem"
```

- [ ] **Step 2: `cd apps && npm test -- studio-home`, xác nhận FAIL**
- [ ] **Step 3: Thêm types, component, sửa `StudioProjectPage`**
- [ ] **Step 4: Chạy lại test + `npx tsc -b`, xác nhận PASS**
- [ ] **Step 5: Commit** `feat(apps): open canvases through the canvas API`

---

### Task 7: Mục "Được chia sẻ với tôi"

**Files:**
- Modify: `apps/src/pages/studio-home.tsx`
- Test: `apps/src/pages/studio-home.test.tsx` (sửa mock fetch hiện có để route theo URL: `/canvases/shared-with-me` trả `{ items: [] }` mặc định)

**Interfaces:**
- Consumes: `SharedCanvas`, `canvasesPath`, `roleText` (Task 6).
- Produces:
  - `StudioProjectCard` nhận props `{ id: string; title: string; createdAt: string; previewSrc: string; meta?: string }` (dự án của mình dùng preview `/reconstructions/{id}/files/preview_frontal.png` như cũ; canvas được share dùng `${canvasesPath}/{id}/preview`).
  - Section `aria-label="Được chia sẻ với tôi"`, tiêu đề `"Được chia sẻ với tôi"`, chỉ hiện khi có item; mỗi thẻ có `meta = "{owner_name} · {roleText[role]}"`. Ô tìm kiếm hiện có lọc cả mục này theo tên dự án và tên owner.
  - Người chưa có dự án riêng nhưng có canvas được share vẫn thấy mục này (không bị màn hình upload đầu tiên che mất).

- [ ] **Step 1: Viết test lỗi**

```tsx
it("lists canvases shared with me with owner and role", async () => { ... });
  // link href "/studio/shared-1", text "BS. An · Chỉ xem", img src "/api/v1/canvases/shared-1/preview"
it("filters shared canvases by owner name", async () => { ... });
```

- [ ] **Step 2: Chạy test, xác nhận FAIL**
- [ ] **Step 3: Cài đặt**
- [ ] **Step 4: Chạy test + `tsc`, xác nhận PASS**
- [ ] **Step 5: Commit** `feat(apps): shared-with-me canvases`

---

### Task 8: Hộp thoại Chia sẻ và tab Nhật ký

**Files:**
- Create: `apps/src/components/share-dialog.tsx`
- Modify: `apps/src/pages/studio-home.tsx` (nút trong header của `StudioProjectPage` khi `role === "owner"`)
- Test: `apps/src/components/share-dialog.test.tsx`

**Interfaces:**
- Consumes: `CanvasShare`, `AuditEvent`, `ShareRole`, `canvasesPath` (Task 6); `components/ui/dialog`, `components/ui/tabs`.
- Produces: `ShareDialog({ jobId }: { jobId: string })` — nút mở `"Chia sẻ"`; dialog tiêu đề `"Chia sẻ canvas"`; hai tab `"Người được chia sẻ"` và `"Nhật ký"`.
  - Cảnh báo cố định: `"Người được chia sẻ sẽ thấy mọi nét vẽ, số đo và ghi chú trên canvas."`
  - Form: input label `"Email"`, select quyền (`"Chỉ xem"`/`"Có thể sửa"`, mặc định Chỉ xem), nút `"Thêm"` → `POST shares`.
  - Mỗi dòng: email, select đổi quyền (gửi `POST shares` với role mới), nút `aria-label={`Thu hồi quyền của ${email}`}` → `POST shares/revoke`.
  - Nút `"Sao chép liên kết"` → `navigator.clipboard.writeText(`${location.origin}/studio/${jobId}`)`, sau đó hiện `"Đã sao chép liên kết"`.
  - Tab Nhật ký: mỗi dòng `"{date(at)} · {actor_email} · {label}"`, label: `canvas_opened` "Mở canvas", `share_granted` "Chia sẻ", `share_role_changed` "Đổi quyền", `share_revoked` "Thu hồi quyền", `studio_saved` "Lưu Studio"; action lạ hiện nguyên mã.
  - Lỗi API hiện bằng `ErrorMessage`.

- [ ] **Step 1: Viết test lỗi**

```tsx
it("adds a share with the chosen role", async () => { ... });       // body {"email":"b@example.com","role":"editor"}
it("revokes a share", async () => { ... });                          // POST .../shares/revoke body {"email":"b@example.com"}
it("copies the canvas link", async () => { ... });                   // writeText(".../studio/job-1"), thấy "Đã sao chép liên kết"
it("shows audit labels", async () => { ... });                       // "Thu hồi quyền"
it("shows the API error message", async () => { ... });              // 409 share_limit → câu tiếng Việt
```

- [ ] **Step 2: Chạy test, xác nhận FAIL**
- [ ] **Step 3: Cài đặt**
- [ ] **Step 4: Chạy test + `tsc`, xác nhận PASS**
- [ ] **Step 5: Commit** `feat(apps): share dialog with audit log`

---

### Task 9: StudioViewer theo vai trò và xử lý xung đột khi lưu

**Files:**
- Modify: `apps/src/components/studio-viewer.tsx`
- Test: `apps/src/components/studio-viewer.test.tsx`

**Interfaces:**
- Consumes: `CanvasRole` (Task 6); header `X-Studio-Current-Saved-At`, lỗi 409 `studio_conflict` (Task 4).
- Produces:
  - `StudioViewer({ jobId, role }: { jobId: string; role: CanvasRole })`; `StudioPage` thêm `currentSavedAt: string | null`.
  - `role === "viewer"`: khi nhận `ARUCO_STUDIO_PROJECT` thì trả iframe `ARUCO_STUDIO_SAVE_RESULT` `{ ok: false, message: "Bạn chỉ có quyền xem canvas này." }`, không gọi PUT; thanh trên hiện `"Chỉ xem — thay đổi của bạn không được lưu."`.
  - Lưu: gửi header `X-Studio-Base-Saved-At` = `lastSaved ?? page.data.currentSavedAt ?? "original"`.
  - Gặp 409 `studio_conflict`: trả iframe `ok: false` với message `"Người khác đã lưu lúc {date(detail.saved_at)}. Tải bản mới hoặc ghi đè."`; thanh trên hiện `role="alert"` cùng 2 nút `"Tải bản mới"` (reload frame với source `auto`) và `"Ghi đè"` (gửi lại đúng project vừa lưu, **không** kèm header base). Project đang chờ giữ trong `useRef`.

- [ ] **Step 1: Viết test lỗi**

```tsx
it("refuses saves for viewers without calling the API", async () => { ... });
it("sends the base saved-at header", async () => { ... });          // "original" khi chưa từng lưu
it("offers reload or overwrite on conflict", async () => { ... });  // "Ghi đè" → PUT thứ hai không có header base
```

- [ ] **Step 2: Chạy test, xác nhận FAIL**
- [ ] **Step 3: Cài đặt**
- [ ] **Step 4: Chạy test + `tsc`, xác nhận PASS**
- [ ] **Step 5: Commit** `feat(apps): role-aware studio saving with conflict handling`

---

### Task 10: Kiểm tra toàn bộ giai đoạn 1

**Files:**
- Modify: `docs/adr/0002-canvas-sharing.md` (dòng trạng thái: `Giai đoạn 1 đã triển khai trên branch feat/canvas-sharing.`)

- [ ] **Step 1:** Chạy toàn bộ test API (lệnh trong Global Constraints). Expected: không có test fail.
- [ ] **Step 2:** `cd apps && npm test && npx tsc -b && npm run build`. Expected: pass, build thành công.
- [ ] **Step 3:** Chạy app local, tạo 2 tài khoản doctor A, B. A share dự án cho B quyền Xem → B thấy thẻ trong "Được chia sẻ với tôi", mở được Studio, bấm Lưu bị từ chối; B mở `/reconstructions/<id>` → không tìm thấy. A đổi B thành Có thể sửa, A và B cùng mở, A lưu trước → B lưu nhận lựa chọn "Tải bản mới"/"Ghi đè". Ghi kết quả vào mô tả PR.
- [ ] **Step 4: Commit** `docs: mark canvas sharing phase 1 implemented`
