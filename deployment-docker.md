# Docker: React + FastAPI + PostgreSQL

## Local quickstart

Start Docker Desktop, then from the repository root:

```bash
cp -n .env.example .env
nano .env
```

Set **POSTGRES_PASSWORD**, **API_BOOTSTRAP_ADMIN_EMAIL** and **API_BOOTSTRAP_ADMIN_PASSWORD**. There is no default administrator password; use at least 12 characters and generate separate random secrets for database and administrator. Existing environment files must be updated explicitly; `cp -n` does not replace them or add missing fields. Do not commit credentials.

```bash
docker compose config --quiet
docker compose up -d --build
docker compose ps
```

Open **http://localhost:3000** and sign in with the bootstrap administrator email/password. The administrator can create accounts and assign `admin`, `doctor` or `patient`. Static API keys no longer authenticate requests. See [account/database guide](docs_and_research/AUTH_DATABASE.md) for endpoints, cookie/Bearer semantics and first-admin CLI alternative.

| Service | Image/build | Purpose |
| --- | --- | --- |
| `app` | `apps/Dockerfile` | React/Nginx; proxies `/api` and `/health` to `api:8000` |
| `api` | root `Dockerfile` | FastAPI, account/session auth and isolated CPU/GPU reconstruction workers |
| `db` | `postgres:17-bookworm` | PostgreSQL metadata, users, roles, session hashes and per-user camera profiles |

There is no Streamlit/language profile. `compose.override.yml` publishes app `127.0.0.1:3000` and API `127.0.0.1:8000`; PostgreSQL has no published host port. Migrations run on API startup, and API waits for PostgreSQL health. Bootstrap creates only the very first account, never resets an existing password or grants a role to an existing user.

Once the initial admin is created, the bootstrap email/password can be removed from the environment and the API container recreated. Keep the login securely; later users must be created by an administrator. To initialize interactively instead of environment bootstrap:

```bash
docker compose up -d db
docker compose run --rm --no-deps api python -m api.manage bootstrap-admin
```

The CLI reads a hidden password twice, not from command-line arguments. It refuses to create another first account when accounts already exist.

## Resource and platform requirements

First build downloads scientific wheels/models. Model download is not a patient-data upload. Reserve enough disk for caches and allocate at least 8 GB RAM for CPU experiments, more for large reconstruction jobs.

The API intentionally defaults to `linux/amd64`: required PyCOLMAP wheels are not currently available for Linux ARM64. Docker Desktop emulates x86_64 on Apple Silicon. React/Nginx and PostgreSQL may stay native ARM64. The Python base is Debian Bookworm/glibc 2.36; binary scientific dependencies need glibc >=2.35. Do not switch API_PLATFORM to arm64 without verified source/replacement builds.

Apple Metal is not NVIDIA CUDA. GPU jobs require NVIDIA hardware/drivers, compatible CUDA-enabled COLMAP PatchMatch, and a tested GPU image. The default API image is CPU-ready, not a CUDA distribution. Installing PyTorch alone is insufficient; see the backend README and optional GPU requirements.

## Persistent data and upgrading

- **aruco-api-data** retains the existing file-storage volume key. Video/mesh/texture/report bytes stay under `/app/data/api/jobs`; they do not move into PostgreSQL.
- **aruco-postgres-data** stores database files. Do not change the PostgreSQL major version against an existing volume without a planned database upgrade.
- Keep the same Compose project name and back up **both** volumes consistently. Never use `docker compose down -v` to apply an ordinary update.
- Historical `status.json` records are imported once transactionally to PostgreSQL without moving artifact files. Old jobs without owners are visible to admins only. Historical global camera profile is imported once for the initial admin, not shared with newly created users.
- Historical snapshots remain backup material, not live state after import. Modifying them cannot change current job ownership/progress. Invalid metadata stops import rather than silently dropping records; review and back up before correction.
- Standalone Streamlit output/config volumes are not automatically converted into API jobs. Preserve/export their results separately.

After a job, raw video and frame intermediates are removed; the database records artifact metadata/presence, not their bytes. After `API_RETENTION_DAYS` (default 7), failed or cancelled jobs are deleted; succeeded jobs keep only the canvas (mesh, texture, Studio project, preview image) and lose every other output and any retained input video. The canvas is removed only when the owner deletes the project. This is not a medical-record retention system or a substitute for approved backup policy.

Do not run multiple Uvicorn workers/API replicas: the dispatcher and admission gate are still single-instance. PostgreSQL persistence does not imply a distributed queue.

## Logs, migration and shutdown

```bash
docker compose logs -f db api app
docker compose up -d --build
docker compose exec api python -m api.manage upgrade
docker compose stop
docker compose up -d
```

Changing environment values needs container recreation (`docker compose up -d --force-recreate api`), not only `restart`. Do not print the resolved Compose environment or share logs containing secrets; `docker compose config --quiet` is enough for validation.

If old `aruco-vi`/`aruco-en`/`aruco-api` containers exist, retire them deliberately after backup. Orphan removal is a separate reviewed operation, not an automatic destructive startup step.

## Cookie, Origin and production HTTPS

Browser authentication uses `aruco_session` HttpOnly, SameSite=Lax, Path=/api. Login returns a revocable Bearer token for external clients; browser code does not persist it. Cookie mutations require X-CSRF-Token from login or `/me`. Logout revokes the shared session; role changes revoke affected users' sessions. No public signup or authentication-disable switch exists.

For production:

- Set `API_COOKIE_SECURE=true` and serve HTTPS. Local HTTP uses false.
- Use same-site/same-origin proxying. Strict cross-site cookie deployments are not supported by the default SameSite=Lax configuration.
- Preserve Host including port through proxies. When TLS terminates upstream, set `API_CORS_ORIGINS` to the exact public HTTPS app origin for Origin validation; do not trust arbitrary forwarded headers or use wildcard credentialed CORS.
- Keep PostgreSQL private, use least-privilege database accounts, approved backups, secret management and ingress rate limiting. The process-local login limiter is not a distributed security service.
- Static frontend access grants no protected API access. Doctor/patient see only their own jobs; there is no implicit doctor-to-all-patients permission or clinical sharing relationship.
- No Gemini processing occurs automatically; optional AI consultation still requires explicit consent.

The base `compose.yml` has no published host ports. Use a trusted production reverse proxy/override; the local override is not a public deployment configuration. The optional Traefik example is shared infrastructure, not automatically launched. Do not start another proxy on occupied ports 80/443. Align video upload/timeouts with upstream providers' limits.

## Docker credential-helper troubleshooting

On macOS, if BuildKit reports `docker-credential-desktop: executable file not found`, and Docker Desktop exists in Applications, temporarily prepend its tools directory:

```bash
export PATH="/Applications/Docker.app/Contents/Resources/bin:$PATH"
command -v docker-credential-desktop
docker compose up -d --build
```

Persist the PATH adjustment in your shell configuration if required. Do not remove credential storage or paste credentials into chat as a workaround. Keychain errors after fixing PATH are a separate local Desktop/session issue, not proof of an application Dockerfile failure.

## Verification scope

Compose configuration, real PostgreSQL integration tests and production React/browser checks are separate evidence from image builds, clinical reconstruction and NVIDIA execution. A passing suite does not claim medical accuracy, a successful real-scan reconstruction or CUDA support. The account/database guide describes the tested contracts; the earlier migration parity report still documents unported specialized VSP work.

### Canvas real-time

Chỉ chạy một process API, không chạy nhiều worker uvicorn: phòng canvas, presence và con trỏ nằm trong bộ nhớ của `CanvasHub`.
