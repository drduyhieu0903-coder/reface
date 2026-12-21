# Chia sẻ canvas — Giai đoạn 2: marks real-time và presence — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.
> **Codex:** chỉ bắt đầu khi giai đoạn 1 (`2026-11-19-canvas-sharing-phase1-access.md`) đã xong trên branch. Làm lần lượt từng task, mỗi task một commit.

**Goal:** Nhiều người mở cùng một canvas thấy nét vẽ, phép đo, ghi chú của nhau ngay lập tức, thấy avatar và con trỏ 3D của nhau; marks tự lưu, mỗi người undo thao tác của mình, mất mạng ngắn không mất thao tác.

**Architecture:** Server giữ một tài liệu marks cho mỗi canvas (`canvas_docs`) và log thao tác (`canvas_ops`); mọi thao tác đi qua WebSocket `/api/v1/canvases/{id}/live`, server đánh số thứ tự (`seq`) trong transaction rồi phát lại cho cả phòng — thao tác đến sau thắng. `CanvasHub` trong process giữ phòng, presence và con trỏ (một instance API, theo `compose.yml`). Trong trình duyệt, React giữ WebSocket (`CollabClient`) và nói chuyện với iframe Studio qua `postMessage`; iframe được vá qua `build_template.py` để gắn UUID cho mark, phát thao tác, áp thao tác từ xa và vẽ con trỏ.

**Tech Stack:** FastAPI WebSocket (+ thư viện `websockets` cho uvicorn), SQLAlchemy/Alembic/PostgreSQL, pytest + `TestClient.websocket_connect`; React 19, Vitest; three.js trong Studio vendored.

**Spec:** `docs/adr/0002-canvas-sharing.md`

## Global Constraints

- Phụ thuộc giai đoạn 1: `require_canvas`, `resolve_canvas_access`, `CanvasAccess`, `api/sharing/service.record`, router `/canvases`.
- Dependency mới duy nhất: thêm `websockets>=13,<16` vào `api/requirements.txt`.
- Chỉ một process API (hub nằm trong bộ nhớ). Ghi rõ trong `deployment-docker.md`: không chạy nhiều worker uvicorn.
- `studio.html` chỉ được sửa qua `api/services/studio_viewer/build_template.py`, sau đó sinh lại bằng `python -m api.services.studio_viewer.build_template`; test `test_studio_template_matches_its_generator` phải pass.
- Migration: `0007_canvas_live`, `down_revision = "0006_canvas_sharing"`.
- Giới hạn: 10 kết nối mỗi canvas (`ROOM_CAPACITY = 10`); 5000 marks mỗi canvas (`MARK_LIMIT = 5000`); tin nhắn WebSocket tối đa 256 KiB (`MAX_MESSAGE_BYTES = 262144`); số điểm mỗi mark theo `_MAX_MARK_POINTS` hiện có trong `studio_viewer`.
- Mã đóng WebSocket: `4400` sai giao thức, `4401` chưa đăng nhập, `4403` bị thu hồi quyền, `4404` không có quyền hoặc dự án đã xóa, `4429` canvas đầy.
- Con trỏ: client gửi tối đa mỗi 50 ms; server chỉ chuyển tiếp, không lưu.
- Hàng đợi khi mất kết nối: 60 000 ms (`OFFLINE_QUEUE_MS`).
- Tự flush marks ra `studio_project.json`: 30 s sau thao tác cuối (`FLUSH_IDLE_SECONDS = 30`) hoặc khi người cuối rời phòng.
- Camera, chế độ hiển thị, ánh sáng không đồng bộ.
- **Lệch so với ADR (có chủ đích):** giai đoạn 2 vẫn giữ nút "Lưu" của Studio cho owner/editor, nhưng chỉ để lưu mesh/texture (refine/heal); marks không còn phụ thuộc nút Lưu. Giai đoạn 3 bỏ hẳn nút này.
- Tên message iframe (dùng y hệt ở cả TypeScript và JS trong template):
  - Parent → iframe: `ARUCO_COLLAB_MODE {role, live}`, `ARUCO_COLLAB_RESET {marks}`, `ARUCO_COLLAB_APPLY {op}`, `ARUCO_COLLAB_CURSORS {peers}`.
  - Iframe → parent: `ARUCO_COLLAB_OP {op}`, `ARUCO_COLLAB_CURSOR {p}`, `ARUCO_COLLAB_UNDO {}`.
- Chữ UI tiếng Việt đúng như plan.

## Giao thức WebSocket (dùng chung cho mọi task)

```text
Mark      = {id: uuid4 string, kind: "stroke"|"measurement"|"annotation", data: object}
Op        = {type:"mark.add", mark: Mark}
          | {type:"mark.update", id, data}
          | {type:"mark.delete", id}
          | {type:"marks.reset", marks: Mark[]}       # chỉ server phát (giai đoạn 3 dùng khi khôi phục)

Client → server
  {"t":"op", "cid": string, "op": Op, "expect"?: int}   # expect: -1 = mark phải chưa tồn tại; n = seq hiện tại của mark phải bằng n
  {"t":"cursor", "p": [x,y,z] | null}                  # toạ độ local của mesh

Server → client
  {"t":"welcome", "you": Peer, "seq": int, "marks": MarkState[], "peers": Peer[]}   # gửi ngay khi kết nối, kể cả kết nối lại
  {"t":"op", "seq": int, "actor": conn, "cid": string, "op": Op}                   # phát cho cả phòng, gồm cả người gửi
  {"t":"nack", "cid": string, "reason": "stale"|"forbidden"|"invalid"|"limit"}
  {"t":"presence", "peers": Peer[]}
  {"t":"cursor", "conn": string, "p": [x,y,z] | null}
  {"t":"role", "role": "viewer"|"editor"}

Peer      = {conn, name, color, role}
MarkState = Mark + {seq: int, by: conn | null}
```

Dữ liệu `data` theo kind (toạ độ local của mesh, như `studio_state` hiện có):
- `stroke`: `{points: [[x,y,z],...], style}`
- `measurement`: `{type: "distance"|"direct-distance"|"angle"|"area", points, style, offset}`
- `annotation`: `{number: int 1..100000, point, offset, text, color}` (`number` là số hiển thị "Note #n", có thể trùng giữa hai người — chấp nhận được; `id` mới là khóa).

## Review Focus

- Hai người vẽ cùng lúc → cả hai thấy cả hai nét theo cùng thứ tự `seq` — test ở Task 3.
- A xóa mark trong lúc B sửa chữ ghi chú đó → update của B nhận `nack stale`, mark biến mất ở B — test ở Task 2 (store) và Task 6 (client).
- Mất mạng 30 s rồi có lại → thao tác trong hàng đợi gửi lại đúng một lần; gửi trùng `mark.add` bị `nack invalid` mà không nhân đôi mark — test ở Task 2 và Task 6.
- Bị thu hồi quyền khi đang mở → đóng `4403`, Studio chuyển sang màn hình không có quyền — test ở Task 4 và Task 8.
- Viewer gửi thao tác bằng devtools → `nack forbidden`, không có gì được lưu — test ở Task 3.

---

### Task 1: Schema mark/op và kiểm tra dữ liệu

**Files:**
- Create: `api/collab/__init__.py` (rỗng), `api/collab/marks.py`
- Modify: `api/services/studio_viewer/__init__.py`
- Test: `api/tests/test_collab_marks.py`

**Interfaces:**
- Produces:
  - `studio_viewer.mark_data(kind: str, data: object) -> dict` — tái dùng `_stroke`, `_measurement` hiện có; với `annotation` kiểm tra `number` (int 1..100000, không phải bool), `point`, `offset`, `text` (cắt `_MAX_NOTE_CHARS`), `color`. Lỗi → `StudioProjectError("invalid_mark", "Dữ liệu đánh dấu không hợp lệ.")`.
  - `api/collab/marks.py`:
    - `MARK_LIMIT = 5000`
    - `class InvalidOp(ValueError)`
    - `Mark = TypedDict("Mark", {"id": str, "kind": str, "data": dict})`; `MarkState` thêm `seq: int`, `by: str | None`.
    - `parse_client_op(raw: object) -> dict` — chỉ chấp nhận `mark.add`/`mark.update`/`mark.delete`; `id` phải là UUID v4 dạng chuỗi; `data` qua `mark_data`; sai → `InvalidOp`. `marks.reset` từ client → `InvalidOp`.
    - `apply_op(marks: dict[str, MarkState], op: dict, *, seq: int, by: str | None, expect: int | None) -> Literal["ok", "stale", "invalid", "limit"]` — sửa `marks` tại chỗ chỉ khi trả `"ok"`. Quy tắc: add với id đã có → `invalid`; add khi đủ `MARK_LIMIT` → `limit`; update/delete id không có → `stale`; `expect == -1` mà id đã có → `stale`; `expect >= 0` mà `marks[id]["seq"] != expect` → `stale`; `update` ghi đè `data` của mark (kind giữ nguyên); `marks.reset` thay toàn bộ.
    - `seed_marks(project_raw: bytes | None) -> dict[str, MarkState]` — từ `studio_project.json` (qua `studio_viewer.studio_state`), gán `uuid4` cho từng mark, annotation `number` = `id` cũ; `seq = 0`, `by = None`.

- [ ] **Step 1: Viết test lỗi** — test thuần, không cần DB.

```python
def test_add_update_delete_and_stale(): ...
    # add → "ok"; update với expect=seq cũ sau khi có update khác → "stale"; delete id lạ → "stale"
def test_duplicate_add_is_invalid_and_does_not_duplicate(): ...
def test_expect_absent_for_undo_of_delete(): ...      # expect=-1 khi mark đã bị tạo lại → "stale"
def test_limit(): ...                                   # 5000 marks → add thứ 5001 → "limit"
def test_client_cannot_reset(): ...                     # parse_client_op({"type":"marks.reset",...}) → InvalidOp
def test_annotation_data_is_sanitised(): ...            # text dài bị cắt, number=True → InvalidOp
def test_seed_from_saved_project(): ...                 # dùng MARKS trong test_studio_page.py → 6 marks, annotation number == 3
```

- [ ] **Step 2: Chạy, xác nhận FAIL**
- [ ] **Step 3: Cài đặt theo Interfaces**
- [ ] **Step 4: Chạy, xác nhận PASS**
- [ ] **Step 5: Commit** `feat(api): collaborative mark operations`

---

### Task 2: Lưu tài liệu marks và log thao tác

**Files:**
- Create: `api/migrations/versions/0007_canvas_live.py`
- Create: `api/collab/models.py`, `api/collab/docs.py`
- Test: `api/tests/test_collab_docs.py`

**Interfaces:**
- Consumes: `apply_op`, `seed_marks` (Task 1).
- Produces:
  - Bảng `canvas_docs`: `job_id` String(32) PK, FK `reconstruction_jobs.id` ON DELETE CASCADE; `seq` BigInteger; `marks` JSONB (dict id → MarkState); `flushed_seq` BigInteger default 0; `updated_at` timestamptz.
  - Bảng `canvas_ops`: `job_id` (FK CASCADE) + `seq` (PK kép); `actor_id` Uuid FK users SET NULL; `op` JSONB; `at` timestamptz.
  - `@dataclass(frozen=True) class Doc: seq: int; marks: dict[str, MarkState]`
  - `@dataclass(frozen=True) class Applied: seq: int; op: dict` và `@dataclass(frozen=True) class Rejected: reason: str`
  - `class DocStore:`
    - `__init__(self, database: Database, jobs: JobStore)`
    - `load(self, job_id: str) -> Doc` — chưa có dòng thì seed từ `studio_project.json` (nếu có) rồi insert.
    - `apply(self, job_id: str, op: dict, *, expect: int | None, actor_id: uuid.UUID | None, by: str | None) -> Applied | Rejected` — một transaction: `SELECT ... FOR UPDATE` dòng doc, `apply_op` với `seq + 1`, insert `canvas_ops`, cập nhật doc. Rejected không ghi gì.
    - `reset(self, job_id: str, marks: list[Mark], actor_id: uuid.UUID | None) -> Applied` — ghi op `marks.reset` (giai đoạn 3 dùng).
    - `flush(self, job_id: str) -> bool` — nếu `seq > flushed_seq` và có `studio_project.json`: thay khóa `marks` trong project bằng marks hiện tại (dạng cũ `{version:1, strokes, measurements, annotations}`, annotation `id` = `number`), lưu qua `JobStore.save_outputs`, cập nhật `flushed_seq`; trả True khi có ghi.
    - `marks_for_project(self, job_id: str) -> dict | None` — marks dạng cũ để nhúng vào project khi PUT (Task 5).

- [ ] **Step 1: Viết test lỗi** (dùng fixture `settings`, job đã `complete`).

```python
def test_seq_is_monotonic_and_ops_are_logged(settings): ...       # 3 apply → seq 1,2,3; canvas_ops có 3 dòng
def test_rejected_op_writes_nothing(settings): ...                # update id lạ → Rejected("stale"), seq không đổi
def test_concurrent_applies_do_not_lose_updates(settings): ...    # 20 thread cùng apply add → seq == 20, 20 marks
def test_seed_once_from_saved_project(settings): ...              # load 2 lần → cùng id
def test_flush_writes_marks_into_saved_project(settings): ...     # flush → studio_project.json["marks"]["strokes"] có nét mới; flush lần 2 → False
def test_doc_is_deleted_with_job(settings): ...
```

- [ ] **Step 2: Chạy, xác nhận FAIL**
- [ ] **Step 3: Viết migration, models, `DocStore`**
- [ ] **Step 4: Chạy, xác nhận PASS**
- [ ] **Step 5: Commit** `feat(api): persist live canvas marks`

---

### Task 3: Hub phòng canvas và endpoint WebSocket

**Files:**
- Create: `api/collab/hub.py`, `api/collab/ws_auth.py`, `api/routers/canvas_live.py`
- Modify: `api/auth.py` (tách `origin_allowed(origin: str | None, own_origin: str, settings: Settings) -> bool` từ `validate_origin`, `validate_origin` gọi lại nó)
- Modify: `api/main.py` (`app.state.canvas_hub = CanvasHub(DocStore(...))` trong lifespan; include `canvas_live.router` với `prefix=API_PREFIX` **không** kèm dependency HTTP `require_user`)
- Modify: `api/requirements.txt`, `deployment-docker.md`
- Test: `api/tests/test_canvas_live.py`

**Interfaces:**
- Consumes: `DocStore` (Task 2), `parse_client_op` (Task 1), `resolve_canvas_access` (giai đoạn 1).
- Produces:
  - `authenticate_websocket(websocket: WebSocket, settings: Settings) -> Principal | None` — chỉ cookie phiên (`settings.session_cookie_name`), cùng điều kiện phiên như `require_user`; Origin bắt buộc có và phải qua `origin_allowed` (chống cross-site WebSocket hijacking).
  - `ROOM_CAPACITY = 10`; `PEER_COLORS = ("#2349F0", "#E5484D", "#30A46C", "#F76B15", "#8E4EC6", "#0090FF", "#D6409F", "#12A594", "#FFB224", "#6E56CF")` — người vào phòng nhận màu đầu tiên chưa ai dùng.
  - `@dataclass class Peer: conn: str; user_id: uuid.UUID; email: str; name: str; role: CanvasRole; color: str; websocket: WebSocket`
  - `class RoomFull(Exception)`
  - `class CanvasHub:`
    - `__init__(self, docs: DocStore, *, flush_idle_seconds: float = 30.0)`
    - `async join(self, job_id: str, peer: Peer) -> None` — đủ 10 → `RoomFull`; gửi `welcome`; phát `presence`.
    - `async leave(self, job_id: str, conn: str) -> None` — phát `presence`; phòng rỗng → `docs.flush` (qua threadpool).
    - `async handle(self, job_id: str, peer: Peer, message: dict) -> None` — `op`: viewer → `nack forbidden`; `parse_client_op` lỗi → `nack invalid`; `docs.apply` (threadpool); Applied → phát `op` cho cả phòng; Rejected → `nack` cho người gửi. `cursor` → chuyển tiếp cho người khác. Loại khác → đóng `4400`.
    - `async kick(self, job_id: str, email: str, code: int = 4403) -> int`
    - `async set_role(self, job_id: str, email: str, role: Literal["viewer", "editor"]) -> None` — cập nhật peer, gửi `{"t":"role"}`, phát `presence`.
    - `async close_room(self, job_id: str, code: int = 4404) -> None`
    - Thao tác của một phòng được xử lý tuần tự bằng `asyncio.Lock` của phòng để thứ tự phát khớp thứ tự `seq`.
    - Flush khi rảnh: mỗi phòng có task hẹn giờ, reset sau mỗi op, `flush_idle_seconds` không có op → `docs.flush`.
  - `@router.websocket("/canvases/{job_id}/live")`: auth thất bại → close `4401`; không có quyền → `4404`; `RoomFull` → `4429`; tin > 256 KiB → `4400`. Tên hiển thị = `users.name` hoặc phần trước `@` của email.

- [ ] **Step 1: Viết test lỗi** — dùng `client.websocket_connect(url, headers={"Origin": "http://testserver", "Cookie": ...})`; helper `login_cookie(client, email) -> str`.

```python
def test_welcome_contains_marks_and_peers(client): ...
def test_ops_are_broadcast_in_seq_order(client): ...        # A và B mỗi người gửi 5 add xen kẽ → cả hai nhận 10 op cùng thứ tự seq 1..10
def test_viewer_ops_are_forbidden(client): ...              # nack forbidden; GET doc → 0 marks
def test_invalid_payload_is_nacked(client): ...             # data stroke thiếu points → nack invalid
def test_cursor_is_relayed_not_echoed(client): ...
def test_capacity(client): ...                              # kết nối thứ 11 → close 4429
def test_rejects_missing_origin_and_stranger(client): ...   # không Origin → 4401; người lạ → 4404
def test_bearer_header_is_not_accepted(client): ...         # chỉ Authorization Bearer, không cookie → 4401
```

- [ ] **Step 2: Chạy, xác nhận FAIL**
- [ ] **Step 3: Cài đặt; thêm `websockets` vào requirements; ghi chú một process vào `deployment-docker.md`**
- [ ] **Step 4: Chạy, xác nhận PASS**
- [ ] **Step 5: Commit** `feat(api): live canvas websocket hub`

---

### Task 4: Thu hồi, đổi quyền, xóa dự án tác động lên phòng đang mở

**Files:**
- Modify: `api/routers/canvases.py` (endpoint share/revoke chuyển thành `async def`, gọi hub sau khi commit DB)
- Modify: `api/routers/reconstructions.py` (`delete_reconstruction` gọi `close_room` sau khi xóa)
- Test: `api/tests/test_canvas_live.py`

**Interfaces:**
- Consumes: `CanvasHub.kick`, `set_role`, `close_room` (Task 3).
- Produces: revoke → `kick(job_id, email)`; đổi role → `set_role(job_id, email, role)` (patient vẫn bị hạ thành viewer); xóa job → `close_room(job_id)`. `delete_reconstruction` hiện là hàm sync: gọi hub bằng `anyio.from_thread.run(hub.close_room, job_id)`.

- [ ] **Step 1: Viết test lỗi**

```python
def test_revoke_closes_the_socket_with_4403(client): ...
def test_role_change_is_pushed(client): ...       # editor → viewer: nhận {"t":"role","role":"viewer"}, op tiếp theo nack forbidden
def test_delete_project_closes_room_4404(client): ...
```

- [ ] **Step 2–4:** FAIL → cài đặt → PASS
- [ ] **Step 5: Commit** `feat(api): revoke and role changes reach live canvases`

---

### Task 5: Trang Studio và PUT dùng marks từ tài liệu live

**Files:**
- Modify: `api/routers/studio_page.py`, `api/services/studio_viewer/__init__.py`
- Test: `api/tests/test_studio_page.py`

**Interfaces:**
- Consumes: `DocStore.load`, `DocStore.marks_for_project` (Task 2).
- Produces:
  - `GET studio`: trạng thái nhúng (`ARUCO_STATE_B64`) lấy marks từ `DocStore.load` (có `id` UUID cho từng mark; annotation thêm `number`), ánh sáng vẫn lấy từ project đã lưu. `studio_state` nhận thêm tham số `marks: list[Mark] | None`.
  - `PUT studio/project`: trước khi lưu, thay `project["marks"]` trong body bằng `marks_for_project(job_id)` (bỏ qua marks client gửi lên). `prepare_project_outputs(raw: bytes, marks_override: dict | None = None)`.

- [ ] **Step 1: Viết test lỗi**

```python
def test_studio_page_embeds_live_marks_with_ids(worker_client): ...     # apply 1 add qua DocStore → state["marks"][0]["id"] là UUID đó
def test_put_project_keeps_server_marks(worker_client): ...             # PUT với marks khác → studio_project.json chứa marks của doc
```

- [ ] **Step 2–4:** FAIL → cài đặt → PASS (cả test cũ của `test_studio_page.py`)
- [ ] **Step 5: Commit** `feat(api): studio reads marks from the live document`

---

### Task 6: Giao thức client thuần và `CollabClient`

**Files:**
- Create: `apps/src/lib/collab-protocol.ts`, `apps/src/lib/collab-client.ts`
- Test: `apps/src/lib/collab-protocol.test.ts`, `apps/src/lib/collab-client.test.ts`

**Interfaces:**
- Produces (`collab-protocol.ts`): các type `MarkKind`, `Mark`, `MarkState`, `Op`, `Peer`, `ServerMessage`, `ClientMessage` khớp mục "Giao thức WebSocket"; hằng `STUDIO_MESSAGES` chứa 7 tên message iframe; hàm:
  - `applyOp(marks: ReadonlyMap<string, MarkState>, op: Op, seq: number, by: string | null): Map<string, MarkState>` (bất biến, trả map mới).
  - `inverseOf(op: Op, before: MarkState | undefined, seq: number): { op: Op; expect: number }` — add → delete (`expect = seq`); delete → add lại `before` (`expect = -1`); update → update về `before.data` (`expect = seq`).
- Produces (`collab-client.ts`):

```ts
export type CollabStatus = "connecting" | "live" | "offline" | "closed";
export type CloseReason = "revoked" | "not_found" | "full" | "unauthorized";
export type CollabEvents = {
  onWelcome(you: Peer, marks: MarkState[], seq: number): void;
  onOp(op: Op, seq: number, actor: string, own: boolean): void;
  onPeers(peers: Peer[]): void;
  onCursor(conn: string, p: [number, number, number] | null): void;
  onRole(role: "viewer" | "editor"): void;
  onStatus(status: CollabStatus): void;
  onClosed(reason: CloseReason): void;
  onNotice(message: string): void;
  onRejected(cid: string, reason: "stale" | "forbidden" | "invalid" | "limit"): void;  // op của mình bị nack (không tính inverse của undo)
};
export function liveUrl(jobId: string, loc?: Pick<Location, "protocol" | "host">): string; // ws(s)://host/api/v1/canvases/{id}/live
export class CollabClient {
  constructor(url: string, events: CollabEvents, options?: {
    socket?: (url: string) => WebSocket; now?: () => number;
    queueMs?: number;          // mặc định 60000
    backoffMs?: number[];      // mặc định [500, 1000, 2000, 5000, 10000], lặp phần tử cuối
  });
  connect(): void;
  send(op: Op): string;        // trả cid; offline thì xếp hàng
  cursor(p: [number, number, number] | null): void;   // tự throttle 50 ms
  undo(): boolean;             // false khi không còn gì để hoàn tác
  marks(): MarkState[];        // state server đã xác nhận (welcome + các op nhận được)
  close(): void;
}
```

  - Mã đóng → `CloseReason`: 4403 revoked, 4404 not_found, 4429 full, 4401 unauthorized (không tự kết nối lại); mã khác → `offline` và kết nối lại theo backoff.
  - Undo: mỗi op của chính mình khi nhận lại (`own`) thì đẩy `inverseOf` vào stack; `undo()` gửi inverse kèm `expect`; `nack stale` của inverse → bỏ mục đó và `onNotice("Không hoàn tác được vì người khác đã thay đổi đánh dấu này.")`. Ghi chú: thứ tự stack theo thứ tự op của mình được server xác nhận.
  - Mất kết nối: op xếp hàng kèm thời điểm; sau `welcome` của lần kết nối lại, bỏ op cũ hơn `queueMs` (`onNotice("Một số thao tác khi mất kết nối không được lưu.")`), gửi lại phần còn lại theo thứ tự.

- [ ] **Step 1: Viết test lỗi** (WebSocket giả qua option `socket`, đồng hồ giả qua `now`).

```ts
it("inverts add, delete and update", ...);
it("queues while offline and resends after welcome", ...);
it("drops queued ops older than 60s with a notice", ...);
it("undo sends the inverse with expect and reports stale", ...);
it("does not reconnect after 4403 and reports revoked", ...);
it("throttles cursor messages to one per 50ms", ...);
```

- [ ] **Step 2–4:** FAIL → cài đặt → PASS (`npm test -- collab`, `npx tsc -b`)
- [ ] **Step 5: Commit** `feat(apps): live canvas protocol client`

---

### Task 7: Cầu nối cộng tác trong Studio (template)

**Files:**
- Modify: `api/services/studio_viewer/build_template.py` (khối JS mới `COLLAB_BRIDGE` chèn ngay sau `STUDIO_STATE`, cộng thêm các patch trong `PATCHES`)
- Regenerate: `api/services/studio_viewer/studio.html`
- Test: `api/tests/test_studio_page.py`

**Interfaces:**
- Consumes: tên message trong Global Constraints; dạng `Mark` ở mục giao thức; hàm có sẵn trong template: `arucoReplayStroke`, `arucoReplayMeasurement`, `arucoReplayNote`, `arucoToLocal`, `arucoMeshMatrix`, `window.undo`, `window.clearAll`, `eraseAtPoint`, `createAnnotation`, `measureDistance`, `fillClosedLoop`, `window.selectTool`.
- Produces (JS trong template):
  - Mỗi mark có `arucoId` (UUID qua `crypto.randomUUID()`) gắn lúc tạo: record nét vẽ, phần tử `measurements`, phần tử `annotations`. Các hàm replay nhận thêm `id`.
  - `window.arucoLive` (bool), `window.arucoRole`.
  - Phát thao tác (`postMessage ARUCO_COLLAB_OP`) khi `arucoLive` và không đang áp thao tác từ xa (`arucoApplying`): kết thúc nét vẽ → add; tạo phép đo (distance, direct-distance, angle, area) → add; tạo ghi chú → add; sửa chữ ghi chú (sự kiện `change` của `.annotation-input`) → update; kéo nhãn xong → update `offset`; tẩy xóa object → delete theo id; `clearAll` → delete từng mark.
  - `window.undo` khi `arucoLive` → chỉ `postMessage ARUCO_COLLAB_UNDO`, không tự pop `drawnObjects`. Ctrl/Cmd+Z ngoài chế độ heal cũng đi đường này.
  - `arucoRemoveMark(id)` — gỡ object three.js, nhãn DOM, phần tử `measurements`/`annotations` của đúng mark đó (tách từ logic `window.undo`).
  - `arucoApplyRemote(op)` — add → replay theo kind với id; update → gỡ rồi replay (ghi chú: cập nhật chữ và offset tại chỗ); delete → `arucoRemoveMark`; `marks.reset` → gỡ hết rồi replay.
  - Xử lý message từ parent (chỉ nhận khi `event.source === window.parent`): `ARUCO_COLLAB_MODE` (viewer → thêm class `aruco-readonly` vào `body`, `selectTool` chỉ cho phép `'view'`, ẩn các panel heal/refine/crop, nút lưu và các nút công cụ vẽ/đo/ghi chú/tẩy), `ARUCO_COLLAB_RESET`, `ARUCO_COLLAB_APPLY`, `ARUCO_COLLAB_CURSORS`.
  - Con trỏ: `pointermove` raycast lên mesh → `postMessage ARUCO_COLLAB_CURSOR {p}` (toạ độ local), `null` khi rời mesh; con trỏ người khác vẽ bằng khối cầu bán kính 0.8 mm màu `peer.color` kèm nhãn tên (DOM) — gỡ khi peer biến mất.

- [ ] **Step 1: Viết test lỗi**

```python
def test_collab_bridge_is_in_the_generated_template():
    template = build_template.OUTPUT.read_text(encoding="utf-8")
    for needle in ("ARUCO_COLLAB_OP", "ARUCO_COLLAB_APPLY", "ARUCO_COLLAB_RESET", "ARUCO_COLLAB_MODE",
                   "ARUCO_COLLAB_CURSOR", "ARUCO_COLLAB_UNDO", "function arucoRemoveMark", "function arucoApplyRemote",
                   "body.aruco-readonly"):
        assert needle in template
```

- [ ] **Step 2: Chạy, xác nhận FAIL**
- [ ] **Step 3: Viết `COLLAB_BRIDGE` + patch, chạy `python -m api.services.studio_viewer.build_template`**
- [ ] **Step 4: Chạy toàn bộ `api/tests/test_studio_page.py` (gồm `test_studio_template_matches_its_generator`), xác nhận PASS**
- [ ] **Step 5: Commit** `feat(studio): collaboration bridge in the studio template`

---

### Task 8: Nối StudioViewer với phòng live, presence, proxy

**Files:**
- Create: `apps/src/components/canvas-presence.tsx`
- Modify: `apps/src/components/studio-viewer.tsx`, `apps/src/pages/studio-home.tsx`
- Modify: `apps/vite.config.ts` (proxy `/api` thêm `ws: true`)
- Modify: `apps/nginx.conf` (khối `map $http_upgrade $connection_upgrade { default upgrade; '' close; }` đặt ngoài `server`; trong `location /api/` thêm `proxy_set_header Upgrade $http_upgrade;` và `proxy_set_header Connection $connection_upgrade;`)
- Test: `apps/src/components/studio-viewer.test.tsx`, `apps/src/components/canvas-presence.test.tsx`

**Interfaces:**
- Consumes: `CollabClient`, `liveUrl`, `STUDIO_MESSAGES` (Task 6); message iframe (Task 7).
- Produces:
  - `CanvasPresence({ peers, you }: { peers: Peer[]; you: string | null })` — avatar tròn màu `peer.color`, chữ cái đầu của tên, `title="{name} · {roleText[role]}"`; tối đa 5 avatar rồi `+N`.
  - `StudioViewer`: khi iframe load xong → tạo `CollabClient(liveUrl(jobId), …)`; gửi `ARUCO_COLLAB_MODE {role, live: true}`; `onWelcome` → `ARUCO_COLLAB_RESET`; `onOp` của người khác → `ARUCO_COLLAB_APPLY` (op của mình đã có sẵn trong iframe nên bỏ qua); `onRejected` → gửi `ARUCO_COLLAB_RESET` với `client.marks()` để iframe khớp lại state server; `ARUCO_COLLAB_OP` từ iframe → `client.send`; `ARUCO_COLLAB_CURSOR` → `client.cursor`; `ARUCO_COLLAB_UNDO` → `client.undo()` rồi iframe nhận op inverse qua `APPLY`.
  - Thanh trạng thái: `"Đang kết nối…"`, `"Mất kết nối — đang thử lại"` (`offline`), presence khi `live`. `onNotice` hiện trong thanh 6 s.
  - `onClosed("revoked" | "not_found")` → `StudioProjectPage` chuyển sang `<CanvasUnavailable />`; `"full"` → `"Canvas đang đầy (tối đa 10 người). Thử lại sau."`; `"unauthorized"` → gọi `auth.hydrate()`.
  - `onRole` → cập nhật role và gửi lại `ARUCO_COLLAB_MODE`.
  - Nút "Lưu" của Studio (mesh/texture) giữ hành vi giai đoạn 1.

- [ ] **Step 1: Viết test lỗi** (mock `CollabClient` bằng `vi.mock("@/lib/collab-client")`, giả iframe `contentWindow.postMessage`).

```tsx
it("forwards iframe ops to the live client", ...);
it("resets the iframe with server marks on welcome", ...);
it("applies only remote ops to the iframe", ...);
it("shows offline status and notices", ...);
it("shows the unavailable screen when revoked", ...);
it("renders at most five avatars and a +N counter", ...);
```

- [ ] **Step 2–4:** FAIL → cài đặt → PASS (`npm test`, `npx tsc -b`)
- [ ] **Step 5: Commit** `feat(apps): live studio collaboration`

---

### Task 9: Kiểm tra toàn bộ giai đoạn 2

**Files:**
- Create: `apps/e2e/live-canvas.spec.ts` (chạy với stack thật như `live-api.spec.ts`)
- Modify: `docs/adr/0002-canvas-sharing.md` (trạng thái giai đoạn 2), `api/README.md` (mục WebSocket)

- [ ] **Step 1: Viết e2e** — hai `browser.newContext()` đăng nhập A (owner) và B (editor): A tạo ghi chú chữ "sẹo cũ" → B thấy trong ≤ 2 s; B vẽ một nét → A thấy; A bấm Ctrl+Z → nét của A mất ở cả hai, nét của B còn; A thu hồi quyền B → B thấy "Không tìm thấy dự án hoặc bạn không có quyền".
- [ ] **Step 2:** Chạy toàn bộ test API và frontend (lệnh ở giai đoạn 1) + `npm run build`. Expected: pass.
- [ ] **Step 3:** Chạy e2e với stack local (`npx playwright test live-canvas`). Expected: pass. Nếu môi trường không chạy được stack thật, ghi rõ vào mô tả PR.
- [ ] **Step 4: Commit** `test(e2e): live canvas collaboration`
