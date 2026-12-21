# Kiến trúc FE đề xuất — Reface / ArUco Clinical Workbench

> Tài liệu đề xuất (chưa áp dụng). Phạm vi: thư mục `apps/`.
> Mục tiêu: (1) bỏ việc dồn route vào `main.tsx`, (2) chia code theo **feature**, (3) gom **test** vào một thư mục chung.

## 0. Trạng thái thực hiện (nhánh `refactor/fe-features-routes`)

| Bước | Trạng thái |
|---|---|
| 1. Gom test vào `tests/` | Xong |
| 2. Chuyển sang `features/` + `shared/` (nguyên file, không tách) | Xong |
| 3. Tách `lib/api.ts`, gom query key | Xong: `shared/api/{client,types,jobs}.ts`, `shared/i18n/vi.ts`, `features/studio/api.ts`, `features/*/keys.ts` |
| 4. Route file-based + `_session` / `_app` + autoCodeSplitting | Xong. Layout nằm ở `app/session/`, `app/shell/`; `/login` dùng `features/auth/login-route.tsx` |
| 5. Guard sang `beforeLoad` + router context | **Chưa làm** (xem lý do bên dưới) |
| 6. Tách file lớn | Ngoài phạm vi |

Vì sao hoãn bước 5: `AuthProvider` giữ trạng thái auth trong React state (async: `checking → authenticated/anonymous/error`) và cố ý nằm *dưới* router để `/view` không gọi `/api/auth/me`. `beforeLoad` chạy trước khi component mount nên cần chuyển trạng thái auth ra một store ngoài React và nối lại logic hủy request, xóa cache khi 401. Đó là thay đổi nhạy cảm về bảo mật, nên chỉ làm khi có e2e auth đáng tin cậy. Hiện guard vẫn nằm trong `AppLayout`; hành vi giữ nguyên.

Khác biệt nhỏ so với bản gốc: URL không khớp route nào vẫn render 404 *trong* Shell và sau guard (route `$` trong `_app`), như trước.

## 1. Vấn đề hiện tại

| Vấn đề | Chi tiết |
|---|---|
| `main.tsx` quá tải | Gồm QueryClient, toàn bộ route, `RootLayout`, `AuthenticatedLayout`, `Shell`, `AccountMenu` |
| Guard auth nằm ngoài router | Dùng component + `Navigate`; `/view` bị bỏ qua bằng regex `/^\/view\/?$/` |
| `queryClient` export từ entry | Component import ngược từ `main.tsx` → dễ vòng phụ thuộc |
| Chia theo loại (`pages/ components/ lib/`) | Code của một tính năng (vd. studio/collab) rải ở 3 thư mục |
| Test rải khắp `src/` | 16 file `*.test.*` nằm cạnh nguồn, thêm `e2e/` và `src/test/setup.ts` ở chỗ khác |
| `lib/api.ts` (317 dòng) | Trộn HTTP client, kiểu jobs, kiểu canvases, chuỗi tiếng Việt |
| File lớn | `mesh-viewer` 574, `studio-home` 569, `studio-viewer` 504 dòng |

## 2. Routing: file-based + pathless layout

Dùng `@tanstack/router-plugin` (Vite), file trong `src/routes/` là route, plugin sinh `routeTree.gen.ts`.
Bật `autoCodeSplitting: true`; plugin phải đứng **trước** `react()` trong `vite.config.ts`.

```
src/routes/
├─ __root.tsx                       # createRootRouteWithContext<{ queryClient }>, notFound, error
├─ index.tsx                        # redirect → /studio
├─ view.tsx                         # /view  public canvas (NGOÀI AuthProvider → bỏ regex)
├─ _session.tsx                     # pathless: <AuthProvider> + trạng thái checking/error
│  ├─ login.tsx                     # /login?project=   (validateSearch ở đây)
│  └─ _app.tsx                      # pathless: guard đăng nhập + <Shell/> (sidebar)
│     ├─ studio.index.tsx           # /studio
│     ├─ studio.$jobId.tsx          # /studio/:jobId
│     ├─ history.tsx                # /history
│     ├─ markers.tsx                # /markers
│     ├─ reconstructions.index.tsx  # redirect → /studio (route cũ)
│     ├─ reconstructions.$jobId.tsx # /reconstructions/:jobId
│     └─ admin.users.tsx            # /admin/users (+ guard role admin)
```

Quy ước: **file route mỏng** — chỉ khai báo route (`createFileRoute`, `beforeLoad`, `validateSearch`) và import page từ `features/*`. Không viết UI trong `routes/`.

```tsx
// routes/_app/studio.$jobId.tsx  (ví dụ)
import { createFileRoute } from "@tanstack/react-router";
import { StudioProjectPage } from "@/features/studio";

export const Route = createFileRoute("/_session/_app/studio/$jobId")({
  component: StudioProjectPage,
});
```

### Auth guard — làm 2 bước
1. **Bước 1 (ít rủi ro):** giữ `AuthProvider` và logic `checking / error / authenticated` trong component của `_session.tsx` và `_app.tsx`; chỉ đổi cấu trúc file.
2. **Bước 2:** đưa trạng thái auth vào router context, chuyển guard sang `beforeLoad` + `throw redirect({ to: "/login", search: { project } })`. Guard admin của `admin.users.tsx` cũng làm ở đây (backend vẫn là nơi quyết định quyền thật).

## 3. Cấu trúc thư mục theo feature

```
apps/
├─ src/
│  ├─ main.tsx                 # chỉ mount <RouterProvider>
│  ├─ router.tsx               # createRouter({ routeTree, context })
│  ├─ routeTree.gen.ts         # tự sinh — không sửa tay, không review
│  ├─ routes/                  # xem mục 2
│  ├─ app/
│  │  ├─ query-client.ts       # export queryClient (tách khỏi entry)
│  │  └─ shell/                # Shell, AccountMenu, sidebar-layout
│  ├─ features/
│  │  ├─ auth/                 # auth.tsx (AuthProvider/useAuth), login-page
│  │  ├─ studio/               # gallery, project-card, activity, studio-viewer,
│  │  │                        #  version-history, share-dialog, canvas-presence,
│  │  │                        #  canvas-unavailable, public-canvas-page
│  │  ├─ collab/               # collab-client, collab-protocol, studio-collab-bridge
│  │  ├─ reconstruction/       # create-job, job-detail-page, activity-history-page
│  │  ├─ viewer3d/             # mesh-viewer, measurements, obj-materials, lớp Three.js dùng chung
│  │  ├─ markers/              # markers-page
│  │  └─ admin/                # admin-users-page
│  │     (mỗi feature: components/ hooks/ api.ts  index.ts ← public API)
│  ├─ shared/
│  │  ├─ ui/                   # shadcn primitives (alias `ui` trong components.json)
│  │  ├─ components/           # common.tsx (Loading, ErrorMessage…)
│  │  ├─ api/                  # client.ts: request, json, uploadJson, ApiError, CSRF, abort
│  │  ├─ i18n/vi.ts            # statusText, stageText, roleText…
│  │  └─ lib/                  # utils.ts, uuid4.ts
│  ├─ assets/
│  └─ styles.css
├─ tests/                      # xem mục 4
├─ docs/
└─ e2e → chuyển vào tests/e2e
```

Gợi ý ánh xạ từ cấu trúc hiện tại:

| Hiện tại | Chuyển tới |
|---|---|
| `components/auth.tsx`, `pages/login.tsx` | `features/auth/` |
| `pages/studio-home.tsx` (569 dòng) | tách `features/studio/`: gallery, project-card, activity, project-page |
| `components/studio-viewer.tsx` | `features/studio/` (tách hook `useStudioCollab`) |
| `components/version-history`, `share-dialog`, `canvas-presence`, `canvas-unavailable` | `features/studio/` |
| `pages/public-canvas.tsx` | `features/studio/` (route `/view`) |
| `lib/collab-*.ts`, `studio-collab-bridge` | `features/collab/` |
| `components/create-job.tsx`, `pages/job-detail.tsx`, `pages/activity-history.tsx` | `features/reconstruction/` |
| `components/mesh-viewer.tsx`, `lib/measurements.ts`, `lib/obj-materials.ts` | `features/viewer3d/` |
| `pages/markers.tsx` | `features/markers/` |
| `pages/admin-users.tsx` | `features/admin/` |
| `components/ui/*`, `components/common.tsx` | `shared/ui`, `shared/components` |
| `lib/api.ts` | tách: `shared/api/client.ts` + `features/*/api.ts` + `shared/i18n/vi.ts` |
| `lib/utils.ts`, `lib/uuid4.ts` | `shared/lib/` |

### Quy tắc phụ thuộc
- `routes/` → `features/*` → `shared/*`. **Không** ngược lại.
- Feature không import ruột của feature khác; chỉ qua `features/<tên>/index.ts`. Ngoại lệ hợp lý: `studio` → `collab`, `studio` → `viewer3d`.
- `shared/` không biết gì về feature nào.
- Có thể chặn bằng lint (`no-restricted-imports`) sau khi ổn định.

### Gom query key và hooks
- Mỗi feature có `queryKeys` riêng (vd. `["canvas-shares", jobId]`) thay vì chuỗi rải rác; tránh invalidate sai key mà không báo lỗi.
- Bọc `useQuery`/`useMutation` thành hook trong `features/*/hooks/` (alias `@/hooks` hiện khai báo nhưng chưa có thư mục).

## 4. Gom test vào một thư mục

Đề xuất: `apps/tests/`, **phản chiếu cấu trúc `features/`**.

```
apps/tests/
├─ setup.ts                    # (từ src/test/setup.ts)
├─ unit/
│  ├─ auth/            auth.test.tsx
│  ├─ studio/          studio-home.test.tsx, studio-viewer.test.tsx,
│  │                   share-dialog.test.tsx, version-history.test.tsx,
│  │                   canvas-presence.test.tsx
│  ├─ collab/          collab-client.test.ts, collab-protocol.test.ts,
│  │                   studio-collab-bridge.test.ts
│  ├─ reconstruction/  job-detail.test.tsx, workflows.test.tsx
│  ├─ viewer3d/        measurements.test.ts, obj-materials.test.ts
│  ├─ markers/         markers.test.tsx
│  ├─ shell/           sidebar-layout.test.tsx
│  └─ shared/          api.test.ts, uuid4.test.ts
└─ e2e/                        # (từ apps/e2e) auth-fixture, *.spec.ts
```

Việc cần sửa khi chuyển:
- **Import tương đối → alias.** Hiện 16 test dùng `from "./auth"`, `"./api"`… → đổi thành `@/features/...`, `@/shared/...`.
- **`vi.mock("@/lib/...")` phải đổi theo đường dẫn mới** (vd. `@/lib/collab-client`, `@/components/auth`, `@/lib/api`). Nếu quên, mock không khớp module và test lỗi âm thầm hoặc gọi API thật.
- `vite.config.ts` → `test.setupFiles: ["./tests/setup.ts"]`, `test.include: ["tests/unit/**/*.test.{ts,tsx}"]`, `exclude` giữ `tests/e2e/**`.
- `playwright.config.ts` → `testDir: "./tests/e2e"`.
- `tsconfig.json` → `include` thêm `"tests"` (hiện chỉ có `src`, `vite.config.ts`, `playwright.config.ts`).
- `README.md` và `Dockerfile`/CI nếu có tham chiếu `e2e/` hoặc `src/test/`.

Đánh đổi cần biết: đặt test ngoài `src/` mất lợi thế "test nằm cạnh file", đổi lại có một chỗ duy nhất để tìm, và cấu trúc phản chiếu `features/` giữ khả năng định vị. Nếu sau này thấy bất tiện có thể quay lại `__tests__/` trong từng feature.

## 5. Thứ tự thực hiện

Mỗi bước chạy `npm test` và `npm run build` trước khi sang bước sau; làm trên nhánh riêng, commit nhỏ.

1. **Gom test** (mục 4) — cơ học, đường dẫn thay đổi nhưng chưa đổi logic; thiết lập lưới an toàn trước.
2. **Chuyển sang `features/` + `shared/`** theo bảng ánh xạ (dùng `git mv` để giữ lịch sử); cập nhật import và `vi.mock`.
3. **Tách `lib/api.ts`** và gom `queryKeys`.
4. **Thêm router-plugin, tạo `routes/`**, rút gọn `main.tsx`, bỏ regex `/view`, chuyển `queryClient` sang `app/query-client.ts`.
5. **Chuyển guard sang `beforeLoad` + router context** (Auth bước 2).
6. **Tách file lớn** (`studio-home`, `studio-viewer`, `mesh-viewer`) khi chạm tới từng feature.

## 6. Lưu ý quan trọng

- **Giữ `key={auth.version}` trên `Shell`.** Đây là hành vi bảo mật: đổi tài khoản thì remount để state, ảnh, mesh của bệnh nhân cũ không rò sang phiên mới. Cần test bảo vệ trước khi di chuyển (`auth.test.tsx`, e2e `auth.spec.ts`).
- **Cookie `aruco_session` + CSRF trong bộ nhớ** — không thay đổi khi refactor; không chuyển sang localStorage.
- **`routeTree.gen.ts`**: commit hay ignore là quyết định của team; nếu commit thì không sửa tay.
- **Thứ tự plugin Vite**: `tanstackRouter()` trước `react()`.
- **Thư mục `about/`** (entry HTML thứ hai trong `vite.config.ts`) nằm ngoài router, giữ nguyên.
- **Không đổi URL công khai** (`/studio`, `/history`, `/reconstructions/:id`, `/view`, `/login?project=`) — link chia sẻ và e2e đang dựa vào chúng.
- **`mock.log`** đang bị ignore, không cần xử lý.
- Chưa kiểm tra: các test nào import `queryClient` từ `main.tsx`; cần rà trước bước 4.

## 7. Nguồn

Docs TanStack Router (qua Context7): authenticated pathless layout + `beforeLoad`/`redirect`, `createRootRouteWithContext`, `autoCodeSplitting` với `@tanstack/router-plugin/vite`.
