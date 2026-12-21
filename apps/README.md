# ArUco Clinical Workbench

Vietnamese clinical application replacing the Streamlit interface. React 19 + TypeScript + Vite, real shadcn/ui source components (Radix primitives, CVA, Tailwind, `components.json`), TanStack Router/Query/Table, and Three.js.

## Local development

```bash
cd apps
npm ci
npm run dev
```

Open the exact URL printed by Vite (normally http://127.0.0.1:5173). Start the FastAPI backend separately at http://localhost:8000. Vite proxies `/api` and `/health`; override with `API_PROXY_TARGET=http://127.0.0.1:8001 npm run dev` if required. Sign in with the email/password of an account provisioned by an administrator. There is no public registration or static API key setting.

To upload from a phone or iPad on the same Wi-Fi, run `npm run dev:lan` and open `http://<this-computer's-LAN-IP>:5173` on the device. This exposes the dev server (and the proxied API) to the local network, so use it only on a trusted network. On iOS the video picker offers Photo Library, Take Video and Files.

The browser uses only the backend's HttpOnly `aruco_session` cookie (`credentials: include`). Reload hydrates the user through `/api/auth/me`; CSRF is held in memory and sent as `X-CSRF-Token` on API mutations except login. The returned access token is never persisted or used as a browser Bearer credential. Logout revokes the server session. Only administrators see account navigation and can create users or grant one role (`admin`, `doctor`, `patient`); backend authorization remains authoritative.

The browser sends requests to `/api` on the application's current origin. Configure the backend through the Vite proxy in development or Nginx in Docker. Use HTTPS outside local development.

## Docker

Build context must be this directory:

```bash
docker build -t aruco-web ./apps
```

Production Nginx serves the SPA on port 80, proxies `/api/*` and `/health` to the Docker service `api:8000`, streams video uploads without request buffering, and supports history-router deep links. The root Compose stack is owned outside this directory. Nginx upload limit is 1 GB; align it with backend `API_MAX_VIDEO_MB` if changed.

## Features

- `/studio` shows previews of completed projects. Each card opens its editor at `/studio/<jobId>`. The old `/reconstructions` URL redirects to the gallery. `/history` links to job progress and files at `/reconstructions/<jobId>`.

- Real reconstruction list with filtering, sorting, search, capability-aware CPU/GPU selection, video upload, marker overrides, polling and pipeline stage progress.
- Protected result downloads and OBJ/STL/PLY geometry viewer with orbit, reset, wireframe and raycast measurements. Supports direct distance, traced chord polyline, projected polygon area and JSON measurement export. Geometry is not normalized or rescaled: units remain those of the source model.
- Authenticated OBJ/MTL and texture loading limited to backend-enumerated result basenames. External or missing MTL resource URLs cannot cause outbound requests; missing materials are reported with an honest neutral fallback.
- Deletion confirmation. The backend's only cancellation operation is DELETE, so active jobs explicitly say **Hủy và xóa**: cancellation also permanently removes the record/results.
- A4 marker sheets and generated PNG preview/download.
- Empty, disconnected, error and loading states; mobile navigation; native labeled forms and Radix focus-managed dialogs/tabs; reduced-motion support. No fake patient records or stock face meshes are shipped.
- Account changes, session expiry, and protected API 401 responses cancel active transports and query work, clear patient query caches and in-memory CSRF, and remount sensitive routes so old images/analysis/mesh state cannot carry to another identity. A 403 reports a permission error without logging out.

## Validation

```bash
npm run build
npm test
npm run dev -- --port 5173 --strictPort
# In another terminal:
npm run test:e2e
```

Browser tests use installed Google Chrome (`channel: chrome`) and deterministic **network transport fixtures**, not clinical example outputs. They verify responsive empty state, multipart upload/options, progress, cancellation confirmation, auth-aware OBJ/MTL/texture fetching (no external requests) and viewer cleanup. The fixture video/triangle are tests only and never used as application fallback content.

Auth transport fixtures also cover route protection, generic login failures/password clearing, cookie + `/me` reload, logout, admin creation/role grants, doctor UI blocking, 403 handling, last-admin conflicts, self-role revocation, and owner cache isolation. Vitest covers in-memory CSRF, generation/stream abort guards, account cache clearing and all existing clinical workflow/math tests. Fixtures are tests only; production contains no mocked users or authentication bypass.

Do not run live end-to-end checks until the PostgreSQL backend and a test account are ready. Then set `LIVE_API_SMOKE=1`, `LIVE_TEST_EMAIL`, and `LIVE_TEST_PASSWORD` in the environment and run `npm run test:e2e -- tests/e2e/live-api.spec.ts` against that explicitly started backend. To additionally verify real admin creation, role grants, doctor blocking and affected-session revocation, include `tests/e2e/live-auth.spec.ts`; it requires an admin account and creates one uniquely named synthetic account in the disposable test database. These checks verify cookie authentication/reload through the Vite proxy, actual A4 sheets, and retained reconstruction and marker routes. Network tracing is disabled for live tests to avoid retaining credentials/session responses. Live screenshots are recorded at 1440, 768 and 390 pixels.

## Boundaries

Millimetre measurement is valid only for calibrated source files and is not a diagnostic instrument. The traced ruler sums straight chords between selected points; it is **not a computed surface geodesic**. Polygon area is a projected geometric approximation, not an automatically segmented flap area. Clinical reports use actual backend responses and explicit unavailable values rather than invented measurements.

OBJ/MTL textures are supported only when their referenced images are present in the result listing. Retain the ZIP for original assets.

Advanced legacy widgets such as interactive sculpting/deformation brushes, automatic flap design, immersive surgical simulation, LiDAR-specific import and old interface-specific settings are **not claimed as ported**. Measurements are manual, non-diagnostic geometry tools. Full specialized surgical-studio parity requires additional validated contracts and UI work.

Design rationale and screenshot inspection notes are in `.taste-skill/`. No outside photos, fonts, patient images or marketing testimonial assets are loaded.
