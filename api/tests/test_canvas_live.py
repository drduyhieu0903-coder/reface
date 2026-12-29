from contextlib import ExitStack
import json

import pytest
from starlette.websockets import WebSocketDisconnect

from api.collab.hub import ROOM_CAPACITY
from api.tests.conftest import ADMIN_PASSWORD, AUTH, account, complete, submit_as
from api.tests.test_collab_marks import stroke


def login_cookie(client, email) -> str:
    cached = getattr(client, "_live_cookies", {})
    if email in cached:
        return cached[email]
    result = client.post("/api/auth/login", json={"email": email, "password": ADMIN_PASSWORD})
    assert result.status_code == 200
    # Use configured name, rather than assume the deployment's cookie name.
    cookie_name = next(iter(result.cookies.keys()))
    cookie = result.cookies[cookie_name]
    client.cookies.clear()
    cached[email] = f"{cookie_name}={cookie}"
    client._live_cookies = cached
    return cached[email]


def room(client, role="editor"):
    _, owner = account(client, "doctor", "live-owner@example.com")
    _, editor = account(client, "doctor", "live-editor@example.com")
    job = submit_as(client, owner)
    complete(client.app.state.store, job)
    assert client.post(f"/api/v1/canvases/{job}/shares", headers=owner,
                       json={"email": "live-editor@example.com", "role": role}).status_code == 200
    return job, owner, editor


def socket(client, job, email="live-owner@example.com", **extra):
    return client.websocket_connect(f"/api/v1/canvases/{job}/live", headers={
        "Origin": "http://testserver", "Cookie": login_cookie(client, email), **extra})


def receive(ws, kind):
    for _ in range(30):
        message = ws.receive_json()
        if message["t"] == kind:
            return message
    raise AssertionError(f"no {kind} message")


def test_welcome_contains_marks_and_peers(client):
    job, _, _ = room(client)
    with socket(client, job) as ws:
        welcome = receive(ws, "welcome")
        assert welcome["seq"] == 0 and welcome["marks"] == []
        assert welcome["you"] in welcome["peers"]
        assert welcome["you"]["role"] == "owner"


def test_guest_link_receives_live_changes_and_disconnects_on_revocation(client):
    job, owner, _ = room(client)
    settings = f"/api/v1/canvases/{job}/public-link"
    token = client.put(settings, headers=owner, json={"enabled": True}).json()["token"]
    with socket(client, job) as editor, client.websocket_connect(
        "/api/v1/public/canvas/live", headers={"Origin": "http://testserver"},
    ) as guest:
        receive(editor, "welcome")
        guest.send_text(token)
        assert guest.receive_json() == {"t": "welcome", "seq": 0, "marks": [], "files_version": 0}
        mark = stroke()
        changes = [
            {"type": "mark.add", "mark": mark},
            {"type": "mark.update", "id": mark["id"], "data": {**mark["data"], "points": [[0, 1, 0], [1, 1, 0]]}},
            {"type": "mark.delete", "id": mark["id"]},
        ]
        for i, op in enumerate(changes, start=1):
            editor.send_json({"t": "op", "cid": str(i), "op": op})
            assert receive(guest, "op") == {"t": "op", "seq": i, "op": op}
            assert receive(editor, "op")["seq"] == i
        saved = save_snapshot(client, job, owner, token=request_lock(editor))
        assert saved.status_code == 200
        assert receive(guest, "snapshot") == {"t": "snapshot", "version": 1}
        public_page = client.get("/api/v1/public/canvas/studio", headers={"Authorization": f"Bearer {token}"})
        assert public_page.headers["X-Canvas-Files-Version"] == "1"
        assert client.put(settings, headers=owner, json={"enabled": False}).status_code == 200
        with pytest.raises(WebSocketDisconnect) as closed:
            guest.receive_json()
        assert closed.value.code == 4404
        editor.send_json({"t": "op", "cid": "after-revoke", "op": {"type": "mark.add", "mark": stroke()}})
        assert receive(editor, "op")["seq"] == 4


def test_guest_socket_rejects_invalid_tokens_and_mutation_messages(client):
    job, owner, _ = room(client)
    settings = f"/api/v1/canvases/{job}/public-link"
    token = client.put(settings, headers=owner, json={"enabled": True}).json()["token"]
    for origin, candidate, code in [
        ("http://testserver", "a" * 43, 4404),
        ("http://untrusted.test", token, 4401),
        ("http://testserver", token, 4403),
    ]:
        with client.websocket_connect("/api/v1/public/canvas/live", headers={"Origin": origin}) as guest:
            if code != 4401:
                guest.send_text(candidate)
            if code == 4403:
                receive(guest, "welcome")
                guest.send_json({"t": "op", "cid": "guest", "op": {"type": "mark.add", "mark": stroke()}})
            with pytest.raises(WebSocketDisconnect) as closed:
                guest.receive_json()
            assert closed.value.code == code
    assert client.app.state.canvas_hub.docs.load(job).marks == {}


def test_ops_are_broadcast_in_seq_order(client):
    job, _, _ = room(client)
    with socket(client, job) as a, socket(client, job, "live-editor@example.com") as b:
        receive(a, "welcome")
        receive(b, "welcome")
        for i in range(5):
            a.send_json({"t": "op", "cid": f"a{i}", "op": {"type": "mark.add", "mark": stroke()}})
            b.send_json({"t": "op", "cid": f"b{i}", "op": {"type": "mark.add", "mark": stroke()}})
        left = [receive(a, "op") for _ in range(10)]
        right = [receive(b, "op") for _ in range(10)]
        assert left == right
        assert [m["seq"] for m in left] == list(range(1, 11))


def test_viewer_ops_are_forbidden(client):
    job, _, _ = room(client, "viewer")
    with socket(client, job, "live-editor@example.com") as ws:
        ws.send_json({"t": "op", "cid": "x", "op": {"type": "mark.add", "mark": stroke()}})
        assert receive(ws, "nack") == {"t": "nack", "cid": "x", "reason": "forbidden"}
        assert client.app.state.canvas_hub.docs.load(job).marks == {}


def test_invalid_payload_is_nacked(client):
    job, _, _ = room(client)
    with socket(client, job) as ws:
        mark = stroke()
        mark["data"].pop("points")
        ws.send_json({"t": "op", "cid": "bad", "op": {"type": "mark.add", "mark": mark}})
        assert receive(ws, "nack")["reason"] == "invalid"


def test_cursor_is_relayed_not_echoed(client):
    job, _, _ = room(client)
    with socket(client, job) as a, socket(client, job, "live-editor@example.com") as b:
        conn = receive(a, "welcome")["you"]["conn"]
        # The handshake completes before auth and join, so wait until B is in the room.
        receive(b, "welcome")
        a.send_json({"t": "cursor", "p": [1, 2, 3]})
        assert receive(b, "cursor") == {"t": "cursor", "conn": conn, "p": [1, 2, 3]}
        a.send_json({"t": "op", "cid": "barrier", "op": {"type": "mark.add", "mark": stroke()}})
        # A's next non-presence message must be its op, never its own cursor.
        while (message := a.receive_json())["t"] == "presence":
            pass
        assert message["t"] == "op"


def test_capacity(client):
    job, _, _ = room(client)
    with ExitStack() as stack:
        for _ in range(ROOM_CAPACITY):
            receive(stack.enter_context(socket(client, job)), "welcome")
        with pytest.raises(WebSocketDisconnect) as error:
            with socket(client, job) as ws:
                ws.receive_json()
        assert error.value.code == 4429


def test_rejects_missing_origin_and_stranger(client):
    job, _, _ = room(client)
    with client.websocket_connect(f"/api/v1/canvases/{job}/live", headers={"Cookie": login_cookie(client, "live-owner@example.com")}) as ws:
        with pytest.raises(WebSocketDisconnect) as error:
            ws.receive_json()
        assert error.value.code == 4401
    account(client, "doctor", "stranger@example.com")
    with socket(client, job, "stranger@example.com") as ws:
        with pytest.raises(WebSocketDisconnect) as error:
            ws.receive_json()
        assert error.value.code == 4404


def test_bearer_header_is_not_accepted(client):
    job, owner, _ = room(client)
    with client.websocket_connect(f"/api/v1/canvases/{job}/live", headers={"Origin": "http://testserver", **owner}) as ws:
        with pytest.raises(WebSocketDisconnect) as error:
            ws.receive_json()
        assert error.value.code == 4401


@pytest.mark.parametrize("payload", ['[]', '{bad', json.dumps({"t": "unknown"}), 'x' * 262145])
def test_protocol_violations_close_4400(client, payload):
    job, _, _ = room(client)
    with socket(client, job) as ws:
        receive(ws, "welcome")
        ws.send_text(payload)
        with pytest.raises(WebSocketDisconnect) as error:
            receive(ws, "anything")
        assert error.value.code == 4400


def test_revoke_closes_the_socket_with_4403(client):
    job, owner, _ = room(client)
    with socket(client, job, "live-editor@example.com") as ws:
        receive(ws, "welcome")
        assert client.post(f"/api/v1/canvases/{job}/shares/revoke", headers=owner,
                           json={"email": "live-editor@example.com"}).status_code == 204
        with pytest.raises(WebSocketDisconnect) as error:
            receive(ws, "op")
        assert error.value.code == 4403


def test_role_change_is_pushed(client):
    job, owner, _ = room(client)
    with socket(client, job, "live-editor@example.com") as ws:
        receive(ws, "welcome")
        assert client.post(f"/api/v1/canvases/{job}/shares", headers=owner,
                           json={"email": "live-editor@example.com", "role": "viewer"}).status_code == 200
        assert receive(ws, "role") == {"t": "role", "role": "viewer"}
        ws.send_json({"t": "op", "cid": "after", "op": {"type": "mark.add", "mark": stroke()}})
        assert receive(ws, "nack")["reason"] == "forbidden"


def request_lock(ws, kind="mesh"):
    ws.send_json({"t": "lock.request", "kind": kind})
    grant = receive(ws, "lock.granted")
    assert grant["kind"] == kind
    return grant["token"]


def test_lock_is_exclusive(client):
    job, _, _ = room(client)
    hub = client.app.state.canvas_hub
    with socket(client, job) as a, socket(client, job, "live-editor@example.com") as b:
        owner = receive(a, "welcome")["you"]
        receive(b, "welcome")
        assert hub.check_lock(job, None) == "required"
        token = request_lock(a)
        state = {"t": "lock", "by": owner, "kind": "mesh"}
        assert receive(a, "lock") == receive(b, "lock") == state
        assert hub.check_lock(job, token) == "ok"
        assert hub.check_lock(job, "invalid") == "locked"
        b.send_json({"t": "lock.request", "kind": "texture"})
        assert receive(b, "lock.denied") == {"t": "lock.denied", "by": owner}
        b.send_json({"t": "lock.release", "token": token})
        b.send_json({"t": "lock.request", "kind": "texture"})
        assert receive(b, "lock.denied")["by"] == owner
        a.send_json({"t": "lock.release", "token": token})
        assert receive(b, "lock")["by"] is None
        assert hub.check_lock(job, token) == "locked"


def test_lock_released_on_disconnect(client):
    job, _, _ = room(client)
    with socket(client, job, "live-editor@example.com") as b:
        receive(b, "welcome")
        with socket(client, job) as a:
            receive(a, "welcome")
            request_lock(a)
            assert receive(b, "lock")["kind"] == "mesh"
        assert receive(b, "lock")["by"] is None
        request_lock(b, "texture")


def test_lock_expires(client):
    job, _, _ = room(client)
    now = [0.0]
    hub = client.app.state.canvas_hub
    hub.clock = lambda: now[0]
    with socket(client, job) as a, socket(client, job, "live-editor@example.com") as b:
        receive(a, "welcome")
        receive(b, "welcome")
        token = request_lock(a)
        now[0] = 121.0
        assert hub.lock_holder(job) is None
        assert hub.check_lock(job, token) == "locked"
        assert request_lock(b) != token


def test_lock_renew_extends(client):
    job, _, _ = room(client)
    now = [0.0]
    client.app.state.canvas_hub.clock = lambda: now[0]
    with socket(client, job) as a, socket(client, job, "live-editor@example.com") as b:
        owner = receive(a, "welcome")["you"]
        receive(b, "welcome")
        token = request_lock(a)
        now[0] = 100.0
        a.send_json({"t": "lock.renew", "token": token})
        a.send_json({"t": "op", "cid": "barrier", "op": {"type": "mark.add", "mark": stroke()}})
        assert receive(a, "op")["cid"] == "barrier"
        now[0] = 150.0
        b.send_json({"t": "lock.request", "kind": "mesh"})
        assert receive(b, "lock.denied")["by"] == owner


def test_late_joiner_sees_current_lock(client):
    job, _, _ = room(client)
    with socket(client, job) as a:
        owner = receive(a, "welcome")["you"]
        request_lock(a, "texture")
        with socket(client, job, "live-editor@example.com") as b:
            assert b.receive_json()["t"] == "welcome"
            assert b.receive_json() == {"t": "lock", "by": owner, "kind": "texture"}


def test_viewer_cannot_lock(client):
    job, _, _ = room(client, "viewer")
    with socket(client, job, "live-editor@example.com") as b:
        b.send_json({"t": "lock.request", "kind": "texture"})
        assert receive(b, "nack") == {"t": "nack", "cid": "", "reason": "forbidden"}


def test_demotion_releases_lock(client):
    job, owner, _ = room(client)
    with socket(client, job) as a, socket(client, job, "live-editor@example.com") as b:
        receive(a, "welcome")
        receive(b, "welcome")
        request_lock(b)
        receive(a, "lock")
        response = client.post(f"/api/v1/canvases/{job}/shares", headers=owner,
                               json={"email": "live-editor@example.com", "role": "viewer"})
        assert response.status_code == 200
        assert receive(a, "lock")["by"] is None
        request_lock(a)


def save_snapshot(client, job, headers, *, token=None, reason=None, base=None, body=None):
    from api.tests.test_studio_page import project

    headers = {**headers, "Content-Type": "application/json"}
    for key, value in {"X-Canvas-Lock": token, "X-Canvas-Reason": reason,
                       "X-Studio-Base-Saved-At": base}.items():
        if value is not None:
            headers[key] = value
    return client.put(f"/api/v1/reconstructions/{job}/studio/project",
                      headers=headers, content=project() if body is None else body)


def test_snapshot_requires_the_lock_when_others_are_connected(client):
    job, owner, editor = room(client)
    with socket(client, job) as a:
        receive(a, "welcome")
        missing = save_snapshot(client, job, owner)
        assert missing.status_code == 428
        assert missing.json()["error"]["code"] == "canvas_lock_required"
        token = request_lock(a)
        other = save_snapshot(client, job, editor, token=token)
        assert other.status_code == 423
        assert other.json()["error"]["code"] == "canvas_locked"
        assert client.app.state.canvas_hub.check_lock(job, token) == "ok"


def test_snapshot_creates_a_version_and_broadcasts(client):
    from api.services.studio_viewer import STUDIO_PROJECT

    job, owner, _ = room(client)
    with socket(client, job) as a, socket(client, job, "live-editor@example.com") as b:
        conn = receive(a, "welcome")["you"]["conn"]
        receive(b, "welcome")
        mark = stroke()
        b.send_json({"t": "op", "cid": "stroke", "op": {"type": "mark.add", "mark": mark}})
        assert receive(a, "op")["seq"] == 1
        token = request_lock(a)
        response = save_snapshot(client, job, owner, token=token, reason="crop", base="ignored")
        assert response.status_code == 200, response.text
        assert response.json()["version"] == 1
        assert receive(b, "snapshot") == {"t": "snapshot", "version": 1,
                                         "saved_at": response.json()["saved_at"], "by": conn}
        versions = client.app.state.canvas_versions
        assert [(v.version, v.reason) for v in versions.list(job)] == [(1, "crop"), (0, "original")]
        info, marks = versions.get(job, 1)
        assert info.doc_seq == 1 and marks[0]["id"] == mark["id"]
        project = json.loads(versions.files(job, 1)[STUDIO_PROJECT].read_bytes())
        assert len(project["marks"]["strokes"]) == 1
        assert client.app.state.canvas_hub.check_lock(job, token) == "locked"


def test_studio_and_welcome_expose_the_current_file_version(client):
    job, owner, _ = room(client)
    path = f"/api/v1/reconstructions/{job}/studio"
    initial = client.get(path, headers=owner)
    assert initial.status_code == 200
    assert initial.headers["X-Canvas-Files-Version"] == "0"
    saved = save_snapshot(client, job, owner)
    assert saved.status_code == 200 and saved.json()["version"] == 1
    with socket(client, job) as a:
        assert receive(a, "welcome")["files_version"] == 1
    assert client.get(path, headers=owner).headers["X-Canvas-Files-Version"] == "1"


def test_locked_snapshot_does_not_share_personal_lighting(client):
    from api.services.studio_viewer import STUDIO_PROJECT
    from api.tests.test_studio_page import LIGHTING, project

    job, owner, _ = room(client)
    with socket(client, job) as a:
        receive(a, "welcome")
        response = save_snapshot(client, job, owner, token=request_lock(a),
                                 body=project(lightingSettings=LIGHTING))
        assert response.status_code == 200
    version = client.app.state.canvas_versions.files(job, response.json()["version"])
    assert "lightingSettings" not in json.loads(version[STUDIO_PROJECT].read_bytes())


@pytest.mark.parametrize("body, status", [(b"x" * (1024 * 1024 + 1), 413), (b"invalid", 422)])
def test_invalid_snapshot_releases_the_lock(settings, body, status):
    from api.tests.conftest import close_client, make_client

    client = make_client(settings, max_mesh_mb=1)
    try:
        job, owner, _ = room(client)
        with socket(client, job) as a, socket(client, job, "live-editor@example.com") as b:
            receive(a, "welcome")
            receive(b, "welcome")
            token = request_lock(a)
            response = save_snapshot(client, job, owner, token=token, body=body)
            assert response.status_code == status
            assert client.app.state.canvas_hub.check_lock(job, token) == "locked"
            assert receive(b, "lock")["kind"] == "mesh"
            assert receive(b, "lock")["by"] is None
            request_lock(b)
    finally:
        close_client(client)


def test_periodic_version_only_after_new_ops(client):
    job, owner, _ = room(client)
    hub = client.app.state.canvas_hub
    versions = client.app.state.canvas_versions
    now = [0.0]
    hub.clock = lambda: now[0]
    with socket(client, job) as a:
        receive(a, "welcome")
        now[0] = 600
        assert client.portal.call(hub.tick, job) is None
        token = request_lock(a)
        assert save_snapshot(client, job, owner, token=token).json()["version"] == 1
        mark = stroke()
        a.send_json({"t": "op", "cid": "stroke", "op": {"type": "mark.add", "mark": mark}})
        assert receive(a, "op")["seq"] == 1
        now[0] = 1199
        assert client.portal.call(hub.tick, job) is None
        now[0] = 1200
        assert client.portal.call(hub.tick, job) == 2
        entry, marks = versions.get(job, 2)
        assert (entry.reason, entry.doc_seq, entry.files_version) == ("periodic", 1, 1)
        assert marks[0]["id"] == mark["id"]
        assert client.portal.call(hub.tick, job) is None
        now[0] = 1800
        assert client.portal.call(hub.tick, job) is None
    assert client.portal.call(hub.tick, job) is None


def test_periodic_version_of_legacy_saved_mesh(client):
    import time
    from api.services.studio_viewer import STUDIO_OBJ, prepare_project_outputs
    from api.tests.test_studio_page import project

    job, _, _ = room(client)
    output = prepare_project_outputs(project().encode())
    client.app.state.store.save_outputs(job, output.files)
    hub = client.app.state.canvas_hub
    hub.periodic_seconds = 0.0
    hub.check_seconds = 0.01
    versions = client.app.state.canvas_versions
    with socket(client, job) as a:
        receive(a, "welcome")
        assert versions.latest(job) is None
        a.send_json({"t": "op", "cid": "stroke", "op": {"type": "mark.add", "mark": stroke()}})
        assert receive(a, "op")["seq"] == 1
        deadline = time.monotonic() + 3
        while versions.latest(job) is None and time.monotonic() < deadline:
            time.sleep(0.01)
        latest = versions.latest(job)
        assert latest is not None and latest.reason == "periodic" and latest.doc_seq == 1
        assert versions.files(job, latest.version)[STUDIO_OBJ].read_bytes() == output.files[STUDIO_OBJ]


@pytest.mark.parametrize("endpoint", ["reconstructions", "canvases"])
def test_delete_project_closes_room_4404(client, endpoint):
    job, owner, _ = room(client)
    with socket(client, job) as ws:
        receive(ws, "welcome")
        assert client.delete(f"/api/v1/{endpoint}/{job}", headers=owner).status_code == 204
        with pytest.raises(WebSocketDisconnect) as error:
            receive(ws, "op")
        assert error.value.code == 4404


def test_room_can_close_when_websocket_transport_is_already_gone(client, monkeypatch):
    from anyio import ClosedResourceError

    job, _, _ = room(client)
    hub = client.app.state.canvas_hub
    with socket(client, job) as ws:
        conn = receive(ws, "welcome")["you"]["conn"]

        async def already_closed(_code):
            raise ClosedResourceError

        monkeypatch.setattr(hub.rooms[job].peers[conn].websocket, "close", already_closed)
        client.portal.call(hub.close_room, job)
        assert job not in hub.rooms


@pytest.mark.parametrize("origin,allowed", [
    ("http://testserver", True), ("http://testserver/", True), ("https://trusted.example", True),
    ("https://evil.example", False), ("null", False), ("http://testserver/path", False),
    ("http://user@testserver", False), ("http://[", False),
])
def test_origin_validation_is_shared_with_http(origin, allowed):
    from api.auth import origin_allowed
    from api.config import Settings
    assert origin_allowed(origin, "http://testserver", Settings(cors_origins=("https://trusted.example",))) is allowed


def test_socket_auth_requires_origin_and_cookie_before_reading_database():
    from fastapi import WebSocket
    from api.collab.ws_auth import authenticate_websocket
    from api.config import Settings
    for headers in ([], [(b"origin", b"http://testserver"), (b"authorization", b"Bearer nope")]):
        websocket = WebSocket({"type": "websocket", "scheme": "ws", "server": ("testserver",80),
            "path": "/api/v1/canvases/a/live", "query_string": b"", "headers": headers}, receive=None, send=None)
        assert authenticate_websocket(websocket, Settings()) is None



def test_last_leave_flushes_marks(client):
    from api.services.studio_viewer import STUDIO_PROJECT
    from api.tests.test_studio_page import project
    job, _, _ = room(client)
    client.app.state.store.save_outputs(job, {STUDIO_PROJECT: project().encode()})
    with socket(client, job) as ws:
        ws.send_json({"t": "op", "cid": "flush", "op": {"type": "mark.add", "mark": stroke()}})
        receive(ws, "op")
    raw = client.app.state.store.output_file(job, STUDIO_PROJECT).read_bytes()
    assert len(json.loads(raw)["marks"]["strokes"]) == 1


def test_idle_flushes_marks(client):
    import time
    from api.services.studio_viewer import STUDIO_PROJECT
    from api.tests.test_studio_page import project
    job, _, _ = room(client)
    client.app.state.store.save_outputs(job, {STUDIO_PROJECT: project().encode()})
    client.app.state.canvas_hub.flush_idle_seconds = 0.02
    with socket(client, job) as ws:
        ws.send_json({"t": "op", "cid": "idle", "op": {"type": "mark.add", "mark": stroke()}})
        receive(ws, "op")
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            saved = json.loads(client.app.state.store.output_file(job, STUDIO_PROJECT).read_bytes())
            if len(saved.get("marks", {}).get("strokes", [])) == 1:
                break
            time.sleep(0.01)
        else:
            pytest.fail("idle flush did not persist the mark")


def test_patient_role_change_stays_viewer(client):
    job, owner, _ = room(client)
    account(client, "patient", "live-patient@example.com")
    body = {"email": "live-patient@example.com", "role": "editor"}
    assert client.post(f"/api/v1/canvases/{job}/shares", headers=owner, json=body).status_code == 200
    with socket(client, job, "live-patient@example.com") as ws:
        assert receive(ws, "welcome")["you"]["role"] == "viewer"
        assert client.post(f"/api/v1/canvases/{job}/shares", headers=owner, json=body).status_code == 200
        assert receive(ws, "role")["role"] == "viewer"


@pytest.mark.parametrize("headers", [
    {"Origin": "http://testserver"},
    {"Cookie": "aruco_session=unused"},
    {"Origin": "https://evil.example", "Cookie": "aruco_session=unused"},
    {"Origin": "http://testserver", "Authorization": "Bearer unused"},
], ids=["no-cookie", "missing-origin", "bad-origin", "bearer-only"])
def test_unauthenticated_socket_accepts_then_closes_with_4401(headers):
    # These credential/Origin failures must not need a database connection.
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from api.config import Settings, get_settings
    from api.routers.canvas_live import router

    app = FastAPI()
    app.dependency_overrides[get_settings] = lambda: Settings()
    app.include_router(router, prefix="/api/v1")
    with TestClient(app) as client:
        with client.websocket_connect("/api/v1/canvases/" + "0" * 32 + "/live", headers=headers) as ws:
            with pytest.raises(WebSocketDisconnect) as error:
                ws.receive_json()
            assert error.value.code == 4401


def test_unknown_job_accepts_then_closes_with_4404(client):
    account(client, "doctor", "live-unknown-job@example.com")
    with socket(client, "0" * 32, "live-unknown-job@example.com") as ws:
        with pytest.raises(WebSocketDisconnect) as error:
            ws.receive_json()
        assert error.value.code == 4404


def test_rtc_relay_broadcasts_star_to_doctors_and_guests_excluding_sender(client):
    job, owner, _ = room(client)
    settings = f"/api/v1/canvases/{job}/public-link"
    token = client.put(settings, headers=owner, json={"enabled": True}).json()["token"]
    with socket(client, job, "live-owner@example.com") as host, \
         socket(client, job, "live-editor@example.com") as doctor, \
         client.websocket_connect("/api/v1/public/canvas/live", headers={"Origin": "http://testserver"}) as guest:
        host_conn = receive(host, "welcome")["you"]["conn"]
        receive(doctor, "welcome")
        guest.send_text(json.dumps({"token": token, "name": "Guest One"}))
        guest_conn = receive(guest, "welcome")["you"]["conn"]

        # Host broadcasts audio relay to "*" -> doctor and guest both receive it
        host.send_json({"t": "rtc.relay", "to": "*", "kind": "audio", "data": "AAAA", "sr": 16000})
        assert receive(doctor, "rtc.relay") == {
            "t": "rtc.relay", "from": host_conn, "kind": "audio", "data": "AAAA", "sr": 16000,
        }
        assert receive(guest, "rtc.relay") == {
            "t": "rtc.relay", "from": host_conn, "kind": "audio", "data": "AAAA", "sr": 16000,
        }

        # Guest broadcasts audio relay to "*" -> host and doctor both receive it
        guest.send_json({"t": "rtc.relay", "to": "*", "kind": "audio", "data": "BBBB", "sr": 16000})
        assert receive(host, "rtc.relay") == {
            "t": "rtc.relay", "from": guest_conn, "kind": "audio", "data": "BBBB", "sr": 16000,
        }
        assert receive(doctor, "rtc.relay") == {
            "t": "rtc.relay", "from": guest_conn, "kind": "audio", "data": "BBBB", "sr": 16000,
        }
