# Migration to API engines and React workbench

## Target architecture — implemented

- `apps/`: the supported interactive application, React + TypeScript + Vite, shadcn/ui, TanStack Router/Query/Table and Three.js.
- `api/`: FastAPI HTTP interface, bounded uploads, persistent jobs and isolated worker processes.
- `api/engines/cpu/`: CPU scientific pipeline, CLI, marker assets and tests migrated from the former Vietnamese edition.
- `api/engines/gpu/`: NVIDIA/CUDA computational pipeline, CLI, assets and tests. Selected per job; no CPU fallback mislabeled as GPU success.
- `api/legacy/`: historical UI source kept only as specialized VSP implementation reference, never imported by production or shipped in Docker images.

Both former top-level engine directories have been moved. The separate English edition and original prototype directories have been removed. The workbench is Vietnamese; language is presentation, not a separate computational engine. Retired launchers and source-rewriting tooling are no longer supported commands.

## Acceptance and evidence

- [x] API regression tests pass from the new paths, including actual marker generation, real mesh asymmetry and spawned worker lifecycle.
- [x] CPU/GPU imports coexist without global `pipeline`, `utils` or `asymmetry_engine` aliases; a regression test prohibits Streamlit imports in runtime sources.
- [x] A GPU job requires actual CUDA PatchMatch output; missing hardware, fallback-only execution or empty dense data fail explicitly. Actual GPU success is **not** claimed on this Mac.
- [x] React implements upload, job list/table, progress, errors, deletion/cancellation confirmation and protected output downloads. Transport fixtures exercise lifecycle paths; live checks exercise real API authentication and data routes.
- [x] OBJ/STL/PLY inspection and authenticated OBJ materials/textures are implemented. Manual two-point distance, traced chord polyline and projected polygon area have numerical tests; browser interaction exercises raycasting/export. Polylines are not geodesics and polygon areas are not anatomical surface area.
- [x] Marker PDF/PNG, marker inspection, ephemeral frame previews, camera calibration and profile import/reset have React equivalents and actual API tests.
- [x] Scan repeatability and clinical/AI consultation workflows have React equivalents. External AI requires explicit consent; only whitelisted numerical metrics are sent. Actual report field names are mapped, unknown values are not invented, and model failures are not returned as successful advice.
- [x] Non-destructive Studio crop, refinement, watertight solidification and texture healing operate on real geometry/images. Derived files do not overwrite original job geometry, landmarks or reports; empty/unusable results fail honestly.
- [x] Docker describes React/Nginx + FastAPI, not Streamlit. The API targets AMD64/Bookworm intentionally because native Linux ARM64 lacks a required PyCOLMAP wheel; frontend may remain native ARM64.
- [x] Root test/tool imports and supported commands use the new layout. Source packaging excludes credentials, user data, node_modules, model weights, npm caches and historical UI.
- [x] Final production frontend build passed; 29 unit/component tests and 7 real Chrome browser tests passed after Studio additions, including live API authentication and real synthetic mesh/texture operations. Desktop/tablet/mobile screenshots were visually reviewed.
- [x] Missing real-scan/CUDA/Docker runtime evidence is explicitly disclosed, not represented as tested.

### Frontend verification snapshot

- Production build: passed (lazy 3D chunks still produce size warnings, not a build failure).
- Vitest/RTL: **29 passed**.
- Chrome/Playwright with live API smoke enabled: **7 passed**. Transport fixtures cover lifecycle/measurement flows; real local API calls cover authentication, A4 sheets and Studio operations on synthetic non-patient data.
- Evidence: `apps/.taste-skill/inspect/live-workbench-{1440,768,390}.png` and corresponding Studio captures. An observed Chrome full-page screenshot stitching artefact was reproduced, diagnosed against a singleton DOM and fixed at the capture helper; pixel-repetition and singleton/footer-order regressions now pass.
- The skill's CDP inspector timed out and is not reported as passing; independent real Chrome tests and direct screenshot review provide the browser evidence.
- Verification-only Vite and API servers are stopped after checks so their ports do not conflict with Docker startup.

### Backend verification snapshot

- `python -m pytest -q`: **215 passed, 2 skipped**.
- Additional preserved engine tests: **4 passed**.
- `compileall` of engines, routers, services and tools: passed.
- `docker compose config --quiet`: passed with validation-only API key.
- Linux AMD64/Python 3.11/glibc 2.35 binary-only dependency resolution: passed, 124 packages. Bookworm provides glibc 2.36.
- Native Linux ARM64 dependency resolution: fails because required PyCOLMAP wheels are absent; Compose therefore defaults to `linux/amd64` for the API on Apple Silicon.

These are separate evidence types. Resolving dependencies or passing Python tests does not prove Docker native libraries/model downloads work. Docker daemon is unavailable in this session, so images have not been built or run. Successful real-scan reconstruction tests are opt-in and skipped without the required input video/frames. No NVIDIA device is available.

## Surgical interaction inventory and scope

Ported operational workflows: reconstruction submission and settings, engine discovery, clinical metrics/reports, asymmetry, repeatability, calibration/markers/frames, protected result exports, textured geometry viewer, manual measurement exports, geometry preparation and mask-driven texture editing.

The following specialized historical interactions are preserved as reference, **not claimed as React feature parity**: automatic anatomical landmark drag-and-recompute, automatic skin-surface flap segmentation/planning, tumor sculptor/deformation widgets, full brush painting directly on a 3D texture, automatic clinical re-analysis of arbitrary edited meshes, and the former ad-hoc browser/Python autosync server. The new Studio intentionally returns explicit derived artefacts and preserves original measurement evidence instead of silently overwriting all clinical tabs. Extending these research interactions requires a separate reviewed interface; their source is not lost.

## Clinical integrity

Missing, invalid, non-finite or degenerate landmarks no longer produce fixed example measurements. Failed/empty/no-correspondence ICP no longer produces normal-looking zero asymmetry. Both engines return unavailable values with reasons while preserving valid geometric reconstruction. Valid coordinate-derived calculations remain intact. Alveolar-gap heuristics are labeled as estimates, not direct optical measurements.

Marker edge consistency is not validated soft-tissue surface accuracy. CPU geometric densification is not CUDA PatchMatch MVS. Browser measurements assume input mesh units are millimetres. This is a research tool, not a certified diagnostic device.

## Existing data

Keep the existing `aruco-api-data` volume key and Compose project name to reuse API job data. Removing containers must not delete volumes. Old standalone Streamlit output/config volumes are not automatically converted into API jobs; export existing results and import a camera profile deliberately before retiring old containers.

## Historical material

Archived UI, guides and tooling are reference only. Old edition names, workstation-specific paths and Streamlit commands in those archives are historical, not current startup instructions. See the root README and Docker deployment guide for supported commands. MediaPipe's macOS universal binary imports successfully but its wheel architecture metadata is inconsistent; the API README records that dependency-check caveat without modifying vendor metadata.
