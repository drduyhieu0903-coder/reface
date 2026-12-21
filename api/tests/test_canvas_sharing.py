import uuid

import pytest
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError

from api.auth import Principal, normalize_email
from api.models import User, utcnow
from api.sharing.access import resolve_canvas_access
from api.sharing.models import CanvasShareRecord, ShareAuditRecord
from api.tests.conftest import ADMIN_EMAIL, AUTH, account, submit_as, complete
from api.tests.test_studio_page import finished_job, project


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
    _, owner = account(client, "doctor", "owner@example.com")
    job_id = submit_as(client, owner)
    with pytest.raises(IntegrityError):
        with client.app.state.database.session() as session:
            session.add(CanvasShareRecord(job_id=job_id, email="b@example.com", role="owner"))


def principal_for(session, email):
    user = session.scalar(select(User).where(User.email == normalize_email(email)))
    return Principal(user.id, user.email, user.role, uuid.uuid4(), utcnow(), user.is_active, user.created_at, user.name)


@pytest.mark.parametrize("share_role, account_role, expected", [
    ("viewer", "doctor", "viewer"), ("editor", "doctor", "editor"), ("editor", "patient", "viewer"),
])
def test_shared_roles(client, share_role, account_role, expected):
    _, owner = account(client, "doctor", "owner@example.com")
    account(client, account_role, "bs.an@example.com")
    job_id = submit_as(client, owner)
    complete(client.app.state.store, job_id)
    with client.app.state.database.session() as session:
        session.add(CanvasShareRecord(job_id=job_id, email=normalize_email("  BS.An@Example.COM "), role=share_role))
    with client.app.state.database.session() as session:
        access = resolve_canvas_access(session, job_id, principal_for(session, "bs.an@example.com"))
        assert access.role == expected
        assert access.can_edit == (expected == "editor")
        assert not access.can_manage


def test_owner_and_admin_are_owners(client):
    _, owner = account(client, "doctor", "owner@example.com")
    job_id = submit_as(client, owner)
    with client.app.state.database.session() as session:
        for email in ("owner@example.com", ADMIN_EMAIL):
            access = resolve_canvas_access(session, job_id, principal_for(session, email))
            assert access.role == "owner" and access.can_edit and access.can_manage


def test_stranger_has_no_access(client):
    _, owner = account(client, "doctor", "owner@example.com")
    account(client, "doctor", "other@example.com")
    job_id = submit_as(client, owner)
    complete(client.app.state.store, job_id)
    with client.app.state.database.session() as session:
        principal = principal_for(session, "other@example.com")
        assert resolve_canvas_access(session, job_id, principal) is None
        assert resolve_canvas_access(session, "f" * 32, principal) is None


def test_share_before_account_exists(client):
    _, owner = account(client, "doctor", "owner@example.com")
    job_id = submit_as(client, owner)
    complete(client.app.state.store, job_id)
    with client.app.state.database.session() as session:
        session.add(CanvasShareRecord(job_id=job_id, email="future@example.com", role="editor"))
    account(client, "doctor", "future@example.com")
    with client.app.state.database.session() as session:
        assert resolve_canvas_access(session, job_id, principal_for(session, "future@example.com")).role == "editor"


def test_unfinished_job_is_not_shared(client):
    _, owner = account(client, "doctor", "owner@example.com")
    account(client, "doctor", "other@example.com")
    job_id = submit_as(client, owner)
    with client.app.state.database.session() as session:
        session.add(CanvasShareRecord(job_id=job_id, email="other@example.com", role="editor"))
    with client.app.state.database.session() as session:
        assert resolve_canvas_access(session, job_id, principal_for(session, "other@example.com")) is None
        assert resolve_canvas_access(session, job_id, principal_for(session, "owner@example.com")).role == "owner"


def shared_job(client):
    _, owner = account(client, "doctor", "owner@example.com")
    _, recipient = account(client, "doctor", "b@example.com")
    job_id = submit_as(client, owner)
    complete(client.app.state.store, job_id)
    return job_id, owner, recipient


def grant(client, job_id, owner, role="viewer", email="b@example.com"):
    return client.post(f"/api/v1/canvases/{job_id}/shares", headers=owner, json={"email": email, "role": role})


def test_share_flow(client):
    job_id, owner, recipient = shared_job(client)
    prefix = f"/api/v1/canvases/{job_id}"
    assert grant(client, job_id, owner, email="  B@Example.COM ").status_code == 200
    listed = client.get("/api/v1/canvases/shared-with-me", headers=recipient).json()["items"]
    assert len(listed) == 1
    assert listed[0]["id"] == job_id and listed[0]["role"] == "viewer"
    assert listed[0]["owner_name"] == "Tên thử nghiệm"
    assert client.get(prefix, headers=recipient).json()["role"] == "viewer"
    preview = client.get(prefix + "/preview", headers=recipient)
    assert preview.status_code == 200 and preview.headers["cache-control"] == "private, no-store"
    denied = client.get(prefix + "/shares", headers=recipient)
    assert denied.status_code == 403 and denied.json()["error"]["code"] == "forbidden"
    _, stranger = account(client, "doctor", "stranger@example.com")
    assert client.get(prefix, headers=stranger).json()["error"]["code"] == "job_not_found"
    assert grant(client, job_id, owner, "editor", "B@Example.com").status_code == 200
    assert grant(client, job_id, owner, "editor").status_code == 200
    assert client.get(prefix, headers=recipient).json()["role"] == "editor"
    assert [a["action"] for a in client.get(prefix + "/audit", headers=owner).json()["items"]] == ["share_role_changed", "share_granted"]
    assert set(client.get(prefix + "/shares", headers=owner).json()["items"][0]) == {"email", "role", "created_at"}


def test_share_rejects_owner_email_and_limit(client):
    job_id, owner, _ = shared_job(client)
    response = grant(client, job_id, owner, email="OWNER@example.com")
    assert response.status_code == 422 and response.json()["error"]["code"] == "share_self"
    for n in range(50):
        assert grant(client, job_id, owner, email=f"person{n}@example.com").status_code == 200
    response = grant(client, job_id, owner, email="extra@example.com")
    assert response.status_code == 409 and response.json()["error"]["code"] == "share_limit"
    assert grant(client, job_id, owner, "editor", "person0@example.com").status_code == 200


def test_revoke_and_owner_delete(client):
    job_id, owner, recipient = shared_job(client)
    prefix = f"/api/v1/canvases/{job_id}"
    assert grant(client, job_id, owner).status_code == 200
    assert client.post(prefix + "/shares/revoke", headers=owner, json={"email": " B@EXAMPLE.COM "}).status_code == 204
    assert client.get(prefix, headers=recipient).status_code == 404
    response = client.post(prefix + "/shares/revoke", headers=owner, json={"email": "b@example.com"})
    assert response.status_code == 404 and response.json()["error"]["code"] == "share_not_found"
    assert grant(client, job_id, owner).status_code == 200
    assert client.delete(f"/api/v1/reconstructions/{job_id}", headers=owner).status_code == 204
    assert client.get(prefix, headers=recipient).status_code == 404
    assert client.get("/api/v1/canvases/shared-with-me", headers=recipient).json()["items"] == []
    with client.app.state.database.session() as session:
        assert session.scalar(select(func.count()).select_from(ShareAuditRecord).where(ShareAuditRecord.job_id == job_id)) == 3


def test_admin_manages_any_canvas(client):
    job_id, _, _ = shared_job(client)
    assert grant(client, job_id, AUTH).status_code == 200
    response = grant(client, job_id, AUTH, email="owner@example.com")
    assert response.status_code == 422 and response.json()["error"]["code"] == "share_self"


def test_only_creator_can_delete_completed_studio(client):
    job_id, creator, recipient = shared_job(client)
    canvas = f"/api/v1/canvases/{job_id}"
    reconstruction = f"/api/v1/reconstructions/{job_id}"
    assert grant(client, job_id, creator, "editor").status_code == 200
    assert client.get(canvas, headers=creator).json()["can_delete"] is True
    assert client.get(canvas, headers=recipient).json()["can_delete"] is False
    admin = client.get(canvas, headers=AUTH).json()
    assert admin["role"] == "owner" and admin["can_delete"] is False
    assert client.get(reconstruction, headers=AUTH).json()["can_delete"] is False

    assert client.delete(canvas).status_code == 401
    assert client.delete(canvas, headers=recipient).status_code == 404
    assert client.delete(canvas, headers=AUTH).status_code == 403
    assert client.delete(reconstruction, headers=AUTH).status_code == 403
    assert client.get(canvas, headers=creator).status_code == 200

    pending = submit_as(client, creator)
    assert client.delete(f"/api/v1/canvases/{pending}", headers=creator).status_code == 409
    assert client.delete(f"/api/v1/reconstructions/{pending}", headers=AUTH).status_code == 204
    assert client.delete(canvas, headers=creator).status_code == 204
    assert client.delete(canvas, headers=creator).status_code == 404
    assert client.get(reconstruction, headers=creator).status_code == 404
    assert client.get("/api/v1/canvases/shared-with-me", headers=recipient).json()["items"] == []


def test_share_requires_finished_job_and_valid_email(client):
    _, owner = account(client, "doctor", "owner@example.com")
    job_id = submit_as(client, owner)
    assert grant(client, job_id, owner).json()["error"]["code"] == "job_not_finished"
    assert grant(client, job_id, owner, email="invalid").status_code == 422


def worker_shared_job(client, role="viewer", account_role="doctor"):
    job_id = finished_job(client)
    _, recipient = account(client, account_role, "b@example.com")
    assert grant(client, job_id, AUTH, role).status_code == 200
    return job_id, recipient


def save_as(client, job_id, headers, base=None):
    headers = {**headers, "Content-Type": "application/json"}
    if base is not None:
        headers["X-Studio-Base-Saved-At"] = base
    return client.put(f"/api/v1/reconstructions/{job_id}/studio/project", headers=headers, content=project())


def test_viewer_opens_but_cannot_save(worker_client):
    job_id, viewer = worker_shared_job(worker_client)
    assert worker_client.get(f"/api/v1/reconstructions/{job_id}/studio", headers=viewer).status_code == 200
    response = save_as(worker_client, job_id, viewer)
    assert response.status_code == 403 and response.json()["error"]["code"] == "canvas_read_only"


def test_patient_editor_cannot_save(worker_client):
    job_id, patient = worker_shared_job(worker_client, "editor", "patient")
    assert worker_client.get(f"/api/v1/canvases/{job_id}", headers=patient).json()["role"] == "viewer"
    assert worker_client.get("/api/v1/canvases/shared-with-me", headers=patient).json()["items"][0]["role"] == "viewer"
    response = save_as(worker_client, job_id, patient)
    assert response.status_code == 403 and response.json()["error"]["code"] == "canvas_read_only"


def test_editor_saves_with_conflict_check(worker_client):
    job_id, editor = worker_shared_job(worker_client, "editor")
    saved = save_as(worker_client, job_id, editor, "original")
    assert saved.status_code == 200
    stamp = saved.json()["saved_at"]
    conflict = save_as(worker_client, job_id, AUTH, "original")
    assert conflict.status_code == 409 and conflict.json()["error"]["code"] == "studio_conflict"
    assert conflict.json()["error"]["detail"]["saved_at"] == stamp
    assert save_as(worker_client, job_id, AUTH, stamp).status_code == 200
    latest = save_as(worker_client, job_id, AUTH)
    assert latest.status_code == 200
    page = worker_client.get(f"/api/v1/reconstructions/{job_id}/studio?source=original", headers=editor)
    assert page.headers["X-Studio-Current-Saved-At"] == latest.json()["saved_at"]


def test_grantee_sees_only_the_canvas(worker_client):
    job_id, editor = worker_shared_job(worker_client, "editor")
    prefix = f"/api/v1/reconstructions/{job_id}"
    for suffix in ("", "/files", "/files/face_model_calibrated.obj", "/archive", "/input-video"):
        response = worker_client.get(prefix + suffix, headers=editor)
        assert response.status_code == 404 and response.json()["error"]["code"] == "job_not_found"
    assert worker_client.delete(prefix, headers=editor).status_code == 404
    assert worker_client.app.state.store.read(job_id) is not None


def test_stranger_studio_is_404(worker_client):
    job_id = finished_job(worker_client)
    _, stranger = account(worker_client, "doctor", "stranger@example.com")
    assert worker_client.get(f"/api/v1/reconstructions/{job_id}/studio", headers=stranger).status_code == 404
    assert save_as(worker_client, job_id, stranger).status_code == 404


def test_studio_audit(worker_client):
    job_id, editor = worker_shared_job(worker_client, "editor")
    assert worker_client.get(f"/api/v1/reconstructions/{job_id}/studio", headers=editor).status_code == 200
    assert save_as(worker_client, job_id, editor).status_code == 200
    events = worker_client.get(f"/api/v1/canvases/{job_id}/audit", headers=AUTH).json()["items"]
    assert [e["action"] for e in events] == ["mesh_snapshot", "studio_saved", "canvas_opened", "share_granted"]
    assert events[0]["detail"] == {"version": 1, "reason": "refine"}
    assert events[1]["detail"]["saved_at"]


def test_guest_link_is_opt_in_view_only_and_revocable(client):
    job_id, owner, recipient = shared_job(client)
    settings = f"/api/v1/canvases/{job_id}/public-link"
    public = "/api/v1/public/canvas/studio"
    assert client.get(settings, headers=owner).json() == {"token": None}
    assert client.get(public).status_code == 404
    assert client.put(settings, headers=recipient, json={"enabled": True}).status_code == 404
    assert grant(client, job_id, owner, "editor").status_code == 200
    assert client.put(settings, headers=recipient, json={"enabled": True}).status_code == 403

    enabled = client.put(settings, headers=owner, json={"enabled": True})
    assert enabled.status_code == 200 and enabled.headers["cache-control"] == "private, no-store"
    token = enabled.json()["token"]
    assert client.get(settings, headers=owner).json() == {"token": token}
    assert client.put(settings, headers=owner, json={"enabled": True}).json() == {"token": token}
    guest = {"Authorization": f"Bearer {token}"}
    assert client.head(public, headers=guest).status_code == 204
    rendered = client.get(public, headers=guest)
    assert rendered.status_code == 200
    assert "<body data-guest-view>" in rendered.text
    assert "Content-Security-Policy" in rendered.text and "https://fonts.googleapis.com" not in rendered.text
    assert rendered.headers["cache-control"] == "private, no-store"
    assert "noindex" in rendered.headers["x-robots-tag"]
    assert client.get(f"/api/v1/canvases/{job_id}", headers=guest).status_code == 401
    assert save_as(client, job_id, guest).status_code == 401

    assert client.put(settings, headers=owner, json={"enabled": False}).json() == {"token": None}
    assert client.head(public, headers=guest).status_code == 404
    assert client.get(public, headers=guest).status_code == 404
    rotated = client.put(settings, headers=owner, json={"enabled": True}).json()["token"]
    assert rotated != token
    assert client.get(f"/api/v1/canvases/{job_id}", headers=recipient).json()["role"] == "editor"
    assert client.delete(f"/api/v1/canvases/{job_id}", headers=owner).status_code == 204
    assert client.head(public, headers={"Authorization": f"Bearer {rotated}"}).status_code == 404
