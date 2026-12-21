"""The original Three.js Studio page per job, and saving its projects back into the job."""
from __future__ import annotations

import base64
import json
import re

import cv2
import numpy as np
import pytest

from api.services import studio_viewer as viewer
from api.services.studio_viewer import build_template

from .conftest import AUTH, SAMPLE_OBJ, close_client, make_client, submit, wait_for

TRIANGLE = (
    "v 0 0 0 1 0 0\n"
    "v 10 0 0 0 1 0\n"
    "v 0 10 0 0 0 1\n"
    "vt 0 0\nvt 1 0\nvt 0 1\n"
    "f 1/1 2/2 3/3\n"
)


def finished_job(client) -> str:
    job_id = submit(client).json()["id"]
    assert wait_for(client, job_id, {"succeeded", "failed"})["status"] == "succeeded"
    return job_id


def png_data_url(width: int = 32, height: int = 32) -> str:
    image = np.full((height, width, 3), (40, 120, 200), np.uint8)
    ok, buffer = cv2.imencode(".png", image)
    assert ok
    return "data:image/png;base64," + base64.b64encode(buffer.tobytes()).decode("ascii")


def project(obj_text: str = TRIANGLE, texture: str | None = None, **extra) -> str:
    body = {"version": "2.0", "meshData": {"objText": obj_text}, "measurements": [], **extra}
    if texture is not None:
        body["textureBase64"] = texture
    return json.dumps(body)


def put_project(client, job_id: str, body: str | bytes, content_type: str = "application/json"):
    return client.put(f"/api/v1/reconstructions/{job_id}/studio/project",
                      headers={**AUTH, "Content-Type": content_type}, content=body)


STYLE = {"color": 0x2349F0, "opacity": 0.95, "lineWidth": 0.002, "zoom": 312.5}
MARKS = {
    "version": 1,
    "strokes": [{"points": [[0, 0, 1], [1, 1, 1], [2, 1, 1]], "style": STYLE}],
    "measurements": [
        {"type": "distance", "points": [[0, 0, 0], [5, 0, 0]], "style": STYLE, "offset": [0, -30]},
        {"type": "direct-distance", "points": [[0, 0, 0], [0, 5, 0]], "style": STYLE, "offset": [12, 8]},
        {"type": "angle", "points": [[1, 0, 0], [0, 0, 0], [0, 1, 0]], "style": STYLE, "offset": [0, -30]},
        {"type": "area", "points": [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 0, 0]], "style": STYLE, "offset": [0, -30]},
    ],
    "annotations": [{"id": 3, "point": [1, 2, 3], "offset": [20, -40],
                     "text": '<img src=x onerror="alert(1)"> sẹo cũ', "color": 0xFF5722}],
}
LIGHTING = {"brightness": 1.4, "contrast": 1.1, "shininess": 5, "smoothShading": False,
            "lightPreset": "warm", "renderMode": "clay", "colorTuning": {"saturation": 1.3}}


def embedded_state(html: str) -> dict | None:
    match = re.search(r'const ARUCO_STATE_B64 = "([A-Za-z0-9+/=]*)";', html)
    assert match, "state payload not found in the Studio page"
    return json.loads(base64.b64decode(match.group(1))) if match.group(1) else None


def embedded_obj(html: str) -> str:
    match = re.search(r'const rawOBJText = safeB64DecodeUtf8\("([A-Za-z0-9+/=]*)"\)', html)
    assert match, "OBJ payload not found in the Studio page"
    return base64.b64decode(match.group(1)).decode("utf-8")


# ---- page ------------------------------------------------------------------------
def test_studio_page_requires_auth(client):
    response = client.get("/api/v1/reconstructions/" + "0" * 32 + "/studio")
    assert response.status_code == 401


def test_studio_page_needs_a_finished_job(client):
    job_id = submit(client).json()["id"]
    response = client.get(f"/api/v1/reconstructions/{job_id}/studio", headers=AUTH)
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "job_not_finished"


def test_studio_page_embeds_the_original_mesh_without_cdn(worker_client):
    c = worker_client
    job_id = finished_job(c)
    response = c.get(f"/api/v1/reconstructions/{job_id}/studio", headers=AUTH)
    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith("text/html")
    assert response.headers["x-studio-source"] == "original"
    assert response.headers["x-studio-has-saved"] == "false"
    assert "x-studio-saved-at" not in response.headers
    assert response.headers["content-security-policy"].startswith("sandbox ")
    assert response.headers["cache-control"] == "no-store"
    html = response.text
    assert embedded_obj(html) == SAMPLE_OBJ.read_text(encoding="utf-8")
    assert "__ARUCO_" not in html
    assert "<!--aruco-vendor:" not in html
    # Every CDN library of 61edf04 is inlined. (jsPDF itself mentions a PDFObject CDN URL
    # for output("pdfobjectnewwindow"), which the Studio never calls.)
    assert not re.search(r'<script src="https?:', html)
    assert not any(tag in html for tag in build_template.VENDOR_TAGS)
    assert "function initDraggablePanels" in html
    assert 'id="aruco-design"' in html


def test_studio_page_is_gzipped_when_accepted(worker_client):
    c = worker_client
    job_id = finished_job(c)
    response = c.get(f"/api/v1/reconstructions/{job_id}/studio", headers={**AUTH, "Accept-Encoding": "gzip"})
    assert response.status_code == 200
    assert response.headers["content-encoding"] == "gzip"
    assert "THREE" in response.text  # transparently decoded by the client


def test_studio_page_height_is_bounded(worker_client):
    c = worker_client
    job_id = finished_job(c)
    assert c.get(f"/api/v1/reconstructions/{job_id}/studio?height=100", headers=AUTH).status_code == 422
    response = c.get(f"/api/v1/reconstructions/{job_id}/studio?height=900", headers=AUTH)
    assert response.status_code == 200
    assert "const canvasH = window.innerHeight || 900;" in response.text


def test_saved_source_without_a_saved_project_is_404(worker_client):
    c = worker_client
    job_id = finished_job(c)
    response = c.get(f"/api/v1/reconstructions/{job_id}/studio?source=saved", headers=AUTH)
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "file_not_found"


# ---- saving ----------------------------------------------------------------------
def test_save_project_then_reopen_saved_and_original(worker_client):
    c = worker_client
    job_id = finished_job(c)
    saved = put_project(c, job_id, project(texture=png_data_url()))
    assert saved.status_code == 200, saved.text
    result = saved.json()
    assert result["vertices"] == 3 and result["faces"] == 1 and result["has_texture"] is True
    assert result["files"] == sorted([viewer.STUDIO_OBJ, viewer.STUDIO_MTL, viewer.STUDIO_TEXTURE,
                                      viewer.STUDIO_PROJECT])

    names = {f["name"] for f in c.get(f"/api/v1/reconstructions/{job_id}/files", headers=AUTH).json()["items"]}
    assert set(result["files"]) <= names
    texture = c.get(f"/api/v1/reconstructions/{job_id}/files/{viewer.STUDIO_TEXTURE}", headers=AUTH)
    assert texture.content[:3] == b"\xff\xd8\xff"  # PNG upload stored as JPEG

    page = c.get(f"/api/v1/reconstructions/{job_id}/studio", headers=AUTH)
    assert page.headers["x-studio-source"] == "saved"
    assert page.headers["x-studio-has-saved"] == "true"
    assert page.headers["x-studio-saved-at"] == result["saved_at"]
    obj = embedded_obj(page.text)
    assert f"# saved_at: {result['saved_at']}" in obj
    assert "v 0 0 0 1 0 0" in obj  # per-vertex colour survives the round trip
    assert f"mtllib {viewer.STUDIO_MTL}" in obj

    original = c.get(f"/api/v1/reconstructions/{job_id}/studio?source=original", headers=AUTH)
    assert original.headers["x-studio-source"] == "original"
    assert original.headers["x-studio-has-saved"] == "true"
    assert embedded_obj(original.text) == SAMPLE_OBJ.read_text(encoding="utf-8")


def test_saved_project_reopens_with_its_marks_and_view(worker_client):
    c = worker_client
    job_id = finished_job(c)
    # A pre-live saved project is seeded once; later PUT bodies cannot replace marks.
    c.app.state.store.save_outputs(job_id, viewer.prepare_project_outputs(
        project(marks=MARKS, lightingSettings=LIGHTING).encode()).files)
    state = embedded_state(c.get(f"/api/v1/reconstructions/{job_id}/studio", headers=AUTH).text)
    assert len(state["marks"]) == 6
    notes = [m for m in state["marks"] if m["kind"] == "annotation"]
    assert notes[0]["data"]["number"] == 3
    assert notes[0]["data"]["text"] == MARKS["annotations"][0]["text"]
    assert state["lighting"] == {"brightness": 1.4, "contrast": 1.1, "shininess": 5.0, "smoothShading": False,
                                 "lightPreset": "warm", "renderMode": "clay"}
    response = put_project(c, job_id, project(marks={}, lightingSettings=LIGHTING))
    assert response.status_code == 200
    assert response.json()["version"] == 2
    baseline, marks = c.app.state.canvas_versions.get(job_id, 1)
    assert baseline.detail == {"legacy": True} and marks == state["marks"]
    assert embedded_state(c.get(f"/api/v1/reconstructions/{job_id}/studio", headers=AUTH).text)["marks"] == state["marks"]
    original = c.get(f"/api/v1/reconstructions/{job_id}/studio?source=original", headers=AUTH)
    assert embedded_state(original.text)["marks"] == state["marks"]


def test_studio_state_drops_marks_it_cannot_replay():
    bad_style = dict(STYLE, opacity=3)
    raw = json.dumps({
        "version": "2.0",
        "lightingSettings": {"brightness": "1e9", "lightPreset": "disco", "renderMode": "<script>",
                             "smoothShading": "yes", "contrast": 0.8},
        "marks": {
            "strokes": [
                {"points": [[0, 0, 0]], "style": STYLE},  # one point is no stroke
                {"points": [[0, 0, 0], [1, 1, 1]], "style": bad_style},
                {"points": [[0, 0, 0], [1, "1", 1]], "style": STYLE},
                {"points": [[0, 0, 0], [1, 1, 1]], "style": STYLE},
                "not a mark",
            ],
            "measurements": [
                {"type": "angle", "points": [[0, 0, 0], [1, 0, 0]], "style": STYLE, "offset": [0, 0]},
                {"type": "volume", "points": [[0, 0, 0], [1, 0, 0]], "style": STYLE, "offset": [0, 0]},
                {"type": "distance", "points": [[0, 0, 0], [1e9, 0, 0]], "style": STYLE, "offset": [0, 0]},
                {"type": "distance", "points": [[0, 0, 0], [1, 0, 0]], "style": dict(STYLE, color=True), "offset": [0, 0]},
                {"type": "distance", "points": [[0, 0, 0], [1, 0, 0]], "style": STYLE, "offset": [0, 0]},
            ],
            "annotations": [
                {"id": 0, "point": [0, 0, 0], "offset": [0, 0], "text": "", "color": 1},
                {"id": 2, "point": [0, 0, 0], "offset": [0, 0], "text": None, "color": 1},
                {"id": 4, "point": [0, 0, 0], "offset": [0, 0], "text": "x" * 5000, "color": 1},
            ],
        },
    }).encode()
    state = viewer.studio_state(raw)
    assert state["lighting"] == {"contrast": 0.8}
    assert state["strokes"] == [{"points": [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]], "style": STYLE}]
    assert [m["points"][1] for m in state["measurements"]] == [[1.0, 0.0, 0.0]]
    assert [(n["id"], len(n["text"])) for n in state["annotations"]] == [(4, 2000)]


def test_studio_state_of_old_or_broken_projects():
    assert viewer.studio_state(b"{not json") is None
    assert viewer.studio_state(b"[]") is None
    assert viewer.studio_state(json.dumps({"version": "2.0"}).encode()) is None
    # Saved before marks were recorded: only the view settings come back.
    old = viewer.studio_state(json.dumps({"version": "2.0", "lightingSettings": {"renderMode": "texture"},
                                          "measurements": [{"type": "distance", "value": 3}]}).encode())
    assert old == {"lighting": {"renderMode": "texture"}, "strokes": [], "measurements": [], "annotations": []}


def test_save_project_without_texture(worker_client):
    c = worker_client
    job_id = finished_job(c)
    response = put_project(c, job_id, project())
    assert response.status_code == 200, response.text
    assert response.json()["has_texture"] is False
    assert viewer.STUDIO_TEXTURE not in response.json()["files"]
    mtl = c.get(f"/api/v1/reconstructions/{job_id}/files/{viewer.STUDIO_MTL}", headers=AUTH).text
    assert "map_Kd" not in mtl


def test_api_client_can_save_when_room_is_empty(worker_client):
    job_id = finished_job(worker_client)
    response = put_project(worker_client, job_id, project())
    assert response.status_code == 200
    assert response.json()["version"] == 1


@pytest.mark.parametrize(("body", "code"), [
    ("not json", "invalid_project"),
    (json.dumps(["list"]), "invalid_project"),
    (json.dumps({"version": "2.0"}), "invalid_mesh"),
    (project("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 9\n"), "invalid_mesh"),
    (project("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\ncall something\n"), "invalid_mesh"),
    (project(texture="data:image/gif;base64,R0lGOD"), "invalid_texture"),
    (project(texture=png_data_url(4, 4)), "invalid_texture"),
])
def test_save_project_rejects_invalid_payloads(worker_client, body, code):
    c = worker_client
    job_id = finished_job(c)
    response = put_project(c, job_id, body)
    assert response.status_code == 422, response.text
    assert response.json()["error"]["code"] == code
    names = {f["name"] for f in c.get(f"/api/v1/reconstructions/{job_id}/files", headers=AUTH).json()["items"]}
    assert viewer.STUDIO_OBJ not in names


def test_save_project_requires_json_content_type(worker_client):
    c = worker_client
    job_id = finished_job(c)
    response = put_project(c, job_id, project(), content_type="text/plain")
    assert response.status_code == 415
    assert response.json()["error"]["code"] == "unsupported_file_type"


def test_save_project_requires_auth(worker_client):
    c = worker_client
    job_id = finished_job(c)
    response = c.put(f"/api/v1/reconstructions/{job_id}/studio/project",
                     headers={"Content-Type": "application/json"}, content=project())
    assert response.status_code == 401


def test_save_project_size_limit(settings):
    from api.tests.fake_runner import run_job

    c = make_client(settings, target=run_job, max_mesh_mb=1)
    try:
        job_id = finished_job(c)
        padding = "# " + "x" * (1024 * 1024) + "\n"
        response = put_project(c, job_id, project(padding + TRIANGLE))
        assert response.status_code == 413
        assert response.json()["error"]["code"] == "file_too_large"
    finally:
        close_client(c)


# ---- units -----------------------------------------------------------------------
def test_sanitize_obj_keeps_vertex_colours_and_drops_foreign_material():
    obj, vertices, faces = viewer.sanitize_obj("mtllib evil.mtl\nusemtl x\no face\n" + TRIANGLE, "STAMP")
    assert (vertices, faces) == (3, 1)
    lines = obj.splitlines()
    assert lines[:4] == ["# ArUco Face 3D Studio - saved project mesh", "# saved_at: STAMP",
                         f"mtllib {viewer.STUDIO_MTL}", "usemtl default"]
    assert "v 10 0 0 0 1 0" in lines
    assert "evil.mtl" not in obj


@pytest.mark.parametrize("obj", [
    "v 0 0 0 1 0 0 9\nv 1 0 0\nv 0 1 0\nf 1 2 3\n",  # too many vertex numbers
    "v 0 0 nan\nv 1 0 0\nv 0 1 0\nf 1 2 3\n",
    "v 0 0 0\nv 1 0 0\nf 1 2\n",
    "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1/4 2 3\n",  # texture index out of range
])
def test_sanitize_obj_rejects_malformed_meshes(obj):
    with pytest.raises(viewer.StudioProjectError) as error:
        viewer.sanitize_obj(obj, "STAMP")
    assert error.value.code == "invalid_mesh"


def test_decode_texture_keeps_jpeg_and_converts_png():
    png = viewer.decode_texture(png_data_url())
    assert png[:3] == b"\xff\xd8\xff"
    ok, jpeg = cv2.imencode(".jpg", np.zeros((20, 20, 3), np.uint8))
    raw = jpeg.tobytes()
    assert viewer.decode_texture("data:image/jpeg;base64," + base64.b64encode(raw).decode()) == raw
    with pytest.raises(viewer.StudioProjectError):
        viewer.decode_texture("data:image/png;base64,@@@")


def test_render_studio_html_fills_every_placeholder():
    html = viewer.render_studio_html(TRIANGLE, "newmtl a\nmap_Kd ../../etc/tex.jpg\n", None, height=640)
    assert "__ARUCO_" not in html
    assert embedded_obj(html) == TRIANGLE
    mtl = re.search(r'const rawMTL = safeB64DecodeUtf8\("([A-Za-z0-9+/=]*)"\)', html)
    assert mtl and "map_Kd" not in base64.b64decode(mtl.group(1)).decode()
    assert viewer.texture_name_from_mtl("newmtl a\nmap_Kd C:\\x\\..\\tex.jpg\n") == "tex.jpg"


# ---- the generated template ------------------------------------------------------
def test_studio_template_matches_its_generator():
    """studio.html must be exactly what build_template.py produces from 61edf04."""
    try:
        source = build_template.original_source()
    except Exception as exc:  # shallow clone without the source commit
        pytest.skip(f"61edf04 not available: {exc}")
    expected = build_template.patch(build_template.extract_template(source))
    assert viewer.TEMPLATE_PATH.read_text(encoding="utf-8") == expected


def test_studio_template_supports_locked_edits_and_camera_restore():
    template = viewer.TEMPLATE_PATH.read_text(encoding="utf-8")
    for marker in ("ARUCO_COLLAB_LOCK_REQUEST", "ARUCO_COLLAB_LOCK_RESULT", "ARUCO_COLLAB_LOCK_RELEASE",
                   "ARUCO_CAMERA_SET", "ARUCO_CAMERA_GET", "function arucoWithLock",
                   "body.aruco-locked", "body.aruco-live", "HEAL_IDLE_MS = 20000"):
        assert marker in template


def test_studio_template_fixes_and_theme():
    template = viewer.TEMPLATE_PATH.read_text(encoding="utf-8")
    # 61edf04 called initDraggablePanels() without defining it: no render loop at all.
    assert "function initDraggablePanels()" in template
    # OBJ export keeps per-vertex colours (vertex-colour mode after Save Project).
    assert "const cols = geom.attributes.color;" in template
    assert "uniqueCols" in template
    # Save goes to the parent page, never to the Streamlit 127.0.0.1 bridge.
    assert "ARUCO_STUDIO_PROJECT" in template and "sync_project" not in template
    # Saved projects keep and replay their marks.
    assert "projectData.marks = window.arucoCollectMarks();" in template
    assert "selectTool('view');\n                arucoRestoreState();" in template
    assert template.count("arucoStyle: arucoStyle(),") == 3  # surface/direct distance, angle, area
    # A restored clay/skin/... mode survives the texture loading afterwards.
    assert "if (currentRenderMode !== 'texture') window.setRenderMode(currentRenderMode);" in template
    # DESIGN.md: flat chrome, the original accent palettes remapped.
    assert "linear-gradient" not in template
    leftovers = sorted({hex_ for hex_ in re.findall(r"#[0-9a-f]{6}\b", template) if hex_ in build_template.HEX_MAP})
    assert leftovers == []
    assert "new THREE.Color(0x0a0d15)" in template  # ink-950 viewport
    # The only network reference is the Google Fonts stylesheet the app shell loads too.
    assert re.findall(r"https?://[^\s\"')]+", template.replace(build_template.FONT_LINKS, "")) == []


def test_saved_at_distinguishes_saves_in_the_same_second(monkeypatch):
    from datetime import datetime, timezone

    class Clock:
        microsecond = 0

        @classmethod
        def now(cls, tz):
            cls.microsecond += 1
            return datetime(2026, 11, 19, 1, 2, 3, cls.microsecond, tzinfo=timezone.utc)

    monkeypatch.setattr(viewer, "datetime", Clock)
    first = viewer.prepare_project_outputs(project().encode())
    second = viewer.prepare_project_outputs(project().encode())
    assert first.saved_at != second.saved_at
    assert viewer.saved_at(first.files[viewer.STUDIO_OBJ].decode()) == first.saved_at


def test_studio_page_renders_outside_the_save_lock(worker_client, monkeypatch):
    from api.routers import studio_page

    job_id = finished_job(worker_client)
    original = studio_page.viewer.render_studio_html

    def render(*args, **kwargs):
        assert not studio_page._save_lock(job_id).locked()
        return original(*args, **kwargs)

    monkeypatch.setattr(studio_page.viewer, "render_studio_html", render)
    response = worker_client.get(f"/api/v1/reconstructions/{job_id}/studio", headers=AUTH)
    assert response.status_code == 200


def test_studio_page_embeds_live_marks_with_ids(worker_client):
    from api.tests.test_collab_marks import stroke
    job_id = finished_job(worker_client)
    mark = stroke()
    worker_client.app.state.canvas_hub.docs.apply(job_id, {"type": "mark.add", "mark": mark},
                                                expect=None, actor_id=None, by="a")
    response = worker_client.get(f"/api/v1/reconstructions/{job_id}/studio", headers=AUTH)
    assert embedded_state(response.text)["marks"][0]["id"] == mark["id"]


def test_put_project_keeps_server_marks(worker_client):
    from api.tests.test_collab_marks import stroke
    job_id = finished_job(worker_client)
    mark = stroke()
    worker_client.app.state.canvas_hub.docs.apply(job_id, {"type": "mark.add", "mark": mark},
                                                expect=None, actor_id=None, by="a")
    response = put_project(worker_client, job_id, project(marks=MARKS))
    assert response.status_code == 200
    raw = worker_client.app.state.store.output_file(job_id, viewer.STUDIO_PROJECT).read_bytes()
    saved = json.loads(raw)["marks"]
    assert saved["strokes"] == [mark["data"]]
    assert saved["annotations"] == []


def test_prepare_project_outputs_overrides_client_marks():
    outputs = viewer.prepare_project_outputs(project(marks=MARKS).encode(), marks_override={"version": 1, "strokes": []})
    assert json.loads(outputs.files[viewer.STUDIO_PROJECT])["marks"] == {"version": 1, "strokes": []}


def test_collab_bridge_is_in_the_generated_template():
    template = build_template.OUTPUT.read_text(encoding="utf-8")
    for needle in ("ARUCO_COLLAB_OP", "ARUCO_COLLAB_APPLY", "ARUCO_COLLAB_RESET", "ARUCO_COLLAB_MODE",
                   "ARUCO_COLLAB_CURSOR", "ARUCO_COLLAB_UNDO", "function arucoRemoveMark", "function arucoApplyRemote",
                   "body.aruco-readonly"):
        assert needle in template
