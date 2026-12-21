from concurrent.futures import ThreadPoolExecutor
from zipfile import ZipFile

import pytest

from api.jobs.store import JobStore, new_job_id
from api.services.studio_viewer import ORIGINAL_MTL, ORIGINAL_OBJ, STUDIO_MTL, STUDIO_OBJ
from api.tests.conftest import AUTH, account, complete
from api.tests.test_canvas_live import receive, request_lock, room, save_snapshot, socket
from api.tests.test_canvas_sharing import worker_shared_job
from api.tests.test_collab_marks import stroke
from api.tests.test_r2_storage import FakeS3, storage_config
from api.tests.test_studio_page import TRIANGLE, embedded_obj, embedded_state, project
from api.storage import R2Storage, StorageError


@pytest.fixture
def version_job(settings):
    from api.collab.versions import VersionStore

    jobs = JobStore(settings.jobs_dir, settings.database_url)
    job_id = new_job_id()
    jobs.create(job_id, "scan.mp4", {})
    (jobs.output_dir(job_id) / ORIGINAL_MTL).write_text("map_Kd texture.png\n")
    complete(jobs, job_id)
    return jobs, job_id, VersionStore(jobs.database, jobs)


def test_original_version_is_created_once(version_job):
    jobs, job_id, versions = version_job
    versions.ensure_original(job_id)
    original = versions.get(job_id, 0)
    versions.ensure_original(job_id)
    assert versions.list(job_id) == [original[0]]
    assert original[0].reason == "original"
    assert original[0].doc_seq == 0 and original[1] == []
    files = versions.files(job_id, 0)
    assert set(files) == {ORIGINAL_OBJ, ORIGINAL_MTL, "texture.png"}
    assert files[ORIGINAL_OBJ].read_bytes() == jobs.output_file(job_id, ORIGINAL_OBJ).read_bytes()


def test_marks_only_version_points_to_previous_files(version_job):
    _, job_id, versions = version_job
    assert versions.create(job_id, reason="refine", marks=[], doc_seq=0, actor=None,
                           files={STUDIO_OBJ: b"edited"}) == 1
    for seq in (1, 2):
        assert versions.create(job_id, reason="periodic", marks=[], doc_seq=seq, actor=None) == seq + 1
    assert versions.files_version(job_id, 3) == 1
    assert versions.files(job_id, 2) == versions.files(job_id, 1)
    assert versions.files(job_id, 2)[STUDIO_OBJ].read_bytes() == b"edited"


def test_prune_keeps_v0_and_referenced_versions(version_job):
    jobs, job_id, versions = version_job
    for number in range(1, 4):
        versions.create(job_id, reason="refine", marks=[], doc_seq=0, actor=None,
                        files={STUDIO_OBJ: str(number).encode()})
    for number in range(4, 54):
        versions.create(job_id, reason="periodic", marks=[], doc_seq=number, actor=None)
    assert {item.version for item in versions.list(job_id)} == {0, *range(3, 54)}
    assert jobs.version_file(job_id, 1, STUDIO_OBJ) is None
    assert jobs.version_file(job_id, 2, STUDIO_OBJ) is None
    assert versions.files(job_id, 53)[STUDIO_OBJ].read_bytes() == b"3"


def test_version_files_are_hidden_from_outputs(version_job):
    jobs, job_id, _ = version_job
    jobs.save_version_files(job_id, 1, {STUDIO_OBJ: b"historical"})
    assert STUDIO_OBJ not in {item["name"] for item in jobs.output_metadata(job_id)}
    with ZipFile(jobs.archive_file(job_id)) as archive:
        assert STUDIO_OBJ not in archive.namelist()
        assert not any(name.startswith("versions/") for name in archive.namelist())


def test_prune_outputs_keeps_versions(version_job):
    jobs, job_id, _ = version_job
    jobs.save_version_files(job_id, 1, {STUDIO_OBJ: b"historical"})
    jobs.save_outputs(job_id, {STUDIO_OBJ: b"current"})
    jobs.prune_outputs(job_id, frozenset({ORIGINAL_OBJ}))
    assert jobs.output_file(job_id, STUDIO_OBJ) is None
    assert jobs.version_file(job_id, 1, STUDIO_OBJ).read_bytes() == b"historical"


def test_saving_outputs_keeps_version_rows_present(version_job):
    jobs, job_id, _ = version_job
    jobs.save_version_files(job_id, 1, {STUDIO_OBJ: b"historical"})
    jobs.save_outputs(job_id, {STUDIO_OBJ: b"current"})
    jobs.update(job_id, progress=1.0)
    row, = jobs._artifact_rows(job_id, kind="version")
    assert row.name == f"versions/0001/{STUDIO_OBJ}"
    assert row.present


def test_delete_job_removes_version_files(version_job):
    jobs, job_id, versions = version_job
    versions.ensure_original(job_id)
    jobs.delete(job_id)
    assert not jobs.job_dir(job_id).exists()
    assert jobs._artifact_rows(job_id, kind="version") == []
    assert versions.list(job_id) == []


def test_concurrent_versions_receive_distinct_numbers(version_job):
    _, job_id, versions = version_job

    def create(number):
        return versions.create(job_id, reason="refine", marks=[], doc_seq=0, actor=None,
                               files={STUDIO_OBJ: str(number).encode()})

    with ThreadPoolExecutor(max_workers=4) as pool:
        assert sorted(pool.map(create, range(4))) == [1, 2, 3, 4]
    assert len(versions.list(job_id)) == 5


def test_r2_version_files_are_restored_after_cache_eviction(settings):
    fake = FakeS3()
    config = storage_config()
    jobs = JobStore(settings.jobs_dir, settings.database_url, storage=R2Storage(config, client=fake))
    job_id = new_job_id()
    jobs.create(job_id, "scan.mp4", {})
    jobs.save_version_files(job_id, 1, {STUDIO_OBJ: b"historical"})
    row, = jobs._artifact_rows(job_id, kind="version")
    assert row.object_key == f"versions/{job_id}/0001/{STUDIO_OBJ}"
    jobs.version_file(job_id, 1, STUDIO_OBJ).unlink()
    jobs.save_outputs(job_id, {STUDIO_OBJ: b"current"})
    assert jobs.version_file(job_id, 1, STUDIO_OBJ).read_bytes() == b"historical"
    jobs.delete_version_files(job_id, 1)
    assert jobs.version_file(job_id, 1, STUDIO_OBJ) is None
    assert jobs._artifact_rows(job_id, kind="version") == []


def test_failed_publication_does_not_leave_a_version(settings):
    from api.collab.versions import VersionStore

    fake = FakeS3()
    jobs = JobStore(settings.jobs_dir, settings.database_url,
                    storage=R2Storage(storage_config(), client=fake))
    job_id = new_job_id()
    jobs.create(job_id, "scan.mp4", {})
    complete(jobs, job_id)
    jobs.publish_outputs(job_id)
    versions = VersionStore(jobs.database, jobs)
    versions.ensure_original(job_id)
    files = {STUDIO_OBJ: b"updated"}

    def fail():
        raise StorageError()

    with pytest.raises(StorageError):
        versions.create(job_id, reason="refine", marks=[], doc_seq=0, actor=None, files=files, publish=fail)
    assert versions.latest(job_id).version == 0
    assert all("/0001/" not in key for _, key in fake.objects)
    assert versions.create(job_id, reason="refine", marks=[], doc_seq=0, actor=None, files=files,
                           publish=lambda: jobs.save_outputs(job_id, files)) == 1
    assert jobs.output_file(job_id, STUDIO_OBJ).read_bytes() == b"updated"
    assert versions.files(job_id, 1)[STUDIO_OBJ].read_bytes() == b"updated"


def test_r2_upload_failure_keeps_the_entire_previous_output_set(settings, monkeypatch):
    from api.collab.versions import VersionStore

    fake = FakeS3()
    config = storage_config()
    jobs = JobStore(settings.jobs_dir, settings.database_url, storage=R2Storage(config, client=fake))
    job_id = new_job_id()
    jobs.create(job_id, "scan.mp4", {})
    complete(jobs, job_id)
    jobs.publish_outputs(job_id)
    versions = VersionStore(jobs.database, jobs)
    versions.ensure_original(job_id)
    previous = {STUDIO_OBJ: b"original-obj", STUDIO_MTL: b"original-mtl"}
    assert versions.create(job_id, reason="refine", marks=[], doc_seq=0, actor=None, files=previous,
                           publish=lambda: jobs.save_outputs(job_id, previous)) == 1
    archived = jobs.archive_file(job_id).read_bytes()
    upload = fake.upload_file
    failure_keys = []

    def fail_second_current(filename, bucket, key, **options):
        if not key.startswith("versions/"):
            failure_keys.append(key)
            if len(failure_keys) == 2:
                raise RuntimeError("second current upload failed")
        return upload(filename, bucket, key, **options)

    monkeypatch.setattr(fake, "upload_file", fail_second_current)
    newer = {STUDIO_OBJ: b"changed-obj", STUDIO_MTL: b"changed-mtl"}
    with pytest.raises(StorageError):
        versions.create(job_id, reason="crop", marks=[], doc_seq=0, actor=None, files=newer,
                        publish=lambda: jobs.save_outputs(job_id, newer))
    assert len(failure_keys) == 2 and versions.latest(job_id).version == 1
    assert jobs.archive_file(job_id).read_bytes() == archived
    for name, expected in previous.items():
        cached = jobs.output_file(job_id, name)
        assert cached.read_bytes() == expected
        cached.unlink()
        assert jobs.output_file(job_id, name).read_bytes() == expected


def test_local_install_failure_rolls_back_all_outputs(version_job, monkeypatch):
    from pathlib import Path

    jobs, job_id, _ = version_job
    previous = {STUDIO_OBJ: b"previous-obj", STUDIO_MTL: b"previous-mtl"}
    jobs.save_outputs(job_id, previous)
    replace = Path.replace
    fail = [True]

    def fail_during_second_install(source, target):
        if target == jobs.output_dir(job_id) / STUDIO_MTL and fail[0]:
            fail[0] = False
            raise OSError("second rename failed")
        return replace(source, target)

    monkeypatch.setattr(Path, "replace", fail_during_second_install)
    with pytest.raises(OSError):
        jobs.save_outputs(job_id, {STUDIO_OBJ: b"new-obj", STUDIO_MTL: b"new-mtl"})
    for name, expected in previous.items():
        assert jobs.output_file(job_id, name).read_bytes() == expected


def test_retention_retries_an_interrupted_version_cleanup(settings, monkeypatch):
    from api.collab import versions as version_module

    fake = FakeS3()
    config = storage_config()
    jobs = JobStore(settings.jobs_dir, settings.database_url, storage=R2Storage(config, client=fake))
    job_id = new_job_id()
    jobs.create(job_id, "scan.mp4", {})
    complete(jobs, job_id)
    jobs.publish_outputs(job_id)
    versions = version_module.VersionStore(jobs.database, jobs)
    monkeypatch.setattr(version_module, "VERSION_KEEP", 1)
    versions.create(job_id, reason="refine", marks=[], doc_seq=0, actor=None, files={STUDIO_OBJ: b"old"})
    key = f"versions/{job_id}/0001/{STUDIO_OBJ}"
    delete = fake.delete_object
    failed = [False]

    def interrupt(Bucket, Key):
        if Key == key and not failed[0]:
            failed[0] = True
            raise RuntimeError("temporary delete error")
        return delete(Bucket, Key)

    monkeypatch.setattr(fake, "delete_object", interrupt)
    versions.create(job_id, reason="refine", marks=[], doc_seq=0, actor=None, files={STUDIO_OBJ: b"new"})
    assert versions.get(job_id, 1) is None
    assert fake.objects[(config.bucket, key)] == b"old"
    versions.prune(job_id)
    assert (config.bucket, key) not in fake.objects
    assert jobs.version_file(job_id, 1, STUDIO_OBJ) is None


def test_retention_does_not_take_over_a_failed_job_deletion(settings):
    from api.collab.versions import VersionStore

    fake = FakeS3()
    jobs = JobStore(settings.jobs_dir, settings.database_url,
                    storage=R2Storage(storage_config(), client=fake))
    job_id = new_job_id()
    jobs.create(job_id, "scan.mp4", {})
    complete(jobs, job_id)
    jobs.publish_outputs(job_id)
    versions = VersionStore(jobs.database, jobs)
    versions.ensure_original(job_id)
    fake.fail_with = RuntimeError("temporary outage")
    with pytest.raises(StorageError):
        jobs.delete(job_id)
    fake.fail_with = None
    assert versions.prune(job_id) == []
    assert jobs.version_file(job_id, 0, ORIGINAL_OBJ) is not None


def versions_url(job_id):
    return f"/api/v1/canvases/{job_id}/versions"


def restore(client, job_id, number, headers, *, keep_marks=False, expected=None):
    if expected is not None:
        headers = {**headers, "X-Canvas-Expect-Files": str(expected)}
    return client.post(f"{versions_url(job_id)}/{number}/restore", headers=headers,
                       params={"keep_marks": keep_marks})


def test_list_and_view_versions(worker_client):
    job_id, recipient = worker_shared_job(worker_client)
    listing = worker_client.get(versions_url(job_id), headers=recipient)
    assert listing.status_code == 200, listing.text
    original, = listing.json()["items"]
    assert (original["version"], original["reason"], original["files_version"], original["mine"]) == (0, "original", 0, False)
    page = worker_client.get(f"{versions_url(job_id)}/0/studio", headers={**recipient, "Accept-Encoding": "gzip"})
    assert page.status_code == 200
    assert page.headers["Content-Encoding"] == "gzip"
    assert page.headers["Content-Security-Policy"].startswith("sandbox ")
    assert embedded_state(page.text)["marks"] == []
    missing = worker_client.get(f"{versions_url(job_id)}/99/studio", headers=recipient)
    assert missing.status_code == 404 and missing.json()["error"]["code"] == "version_not_found"


def test_restore_creates_a_new_version(client):
    job_id, owner, _ = room(client)
    assert save_snapshot(client, job_id, owner).json()["version"] == 1
    new_mesh = TRIANGLE.replace("v 10 0 0", "v 11 0 0")
    assert save_snapshot(client, job_id, owner, reason="crop", body=project(new_mesh)).json()["version"] == 2
    response = restore(client, job_id, 1, owner)
    assert response.status_code == 200, response.text
    assert response.json() == {"version": 3}
    history = client.get(versions_url(job_id), headers=owner).json()["items"]
    assert [item["version"] for item in history] == [3, 2, 1, 0]
    assert history[0]["reason"] == "restore"
    assert history[0]["detail"] == {"from": 1, "undo": False}
    assert history[0]["files_version"] == 1 and history[0]["mine"]
    assert "v 11 0 0" in embedded_obj(client.get(f"{versions_url(job_id)}/2/studio", headers=owner).text)
    studio = client.get(f"/api/v1/reconstructions/{job_id}/studio", headers=owner)
    assert "v 10 0 0" in embedded_obj(studio.text)
    audit = client.get(f"/api/v1/canvases/{job_id}/audit", headers=owner).json()["items"]
    assert next(e for e in audit if e["action"] == "version_restored")["detail"] == {"from": 1, "version": 3}


def test_restore_original_drops_studio_files(client):
    from api.services.studio_viewer import STUDIO_MTL, STUDIO_PROJECT, STUDIO_TEXTURE
    from api.tests.test_studio_page import png_data_url

    job_id, owner, _ = room(client)
    assert save_snapshot(client, job_id, owner, body=project(texture=png_data_url())).status_code == 200
    response = restore(client, job_id, 0, owner)
    assert response.status_code == 200, response.text
    prefix = f"/api/v1/reconstructions/{job_id}"
    studio = client.get(prefix + "/studio", headers=owner)
    assert studio.headers["X-Studio-Source"] == "original"
    names = {item["name"] for item in client.get(prefix + "/files", headers=owner).json()["items"]}
    assert {STUDIO_OBJ, STUDIO_MTL, STUDIO_PROJECT, STUDIO_TEXTURE}.isdisjoint(names)
    assert {ORIGINAL_OBJ, "preview_frontal.png", "reconstruction_report.json"} <= names


def test_restore_resets_marks_and_stale_ops(client):
    job_id, owner, _ = room(client)
    with socket(client, job_id, "live-editor@example.com") as b:
        receive(b, "welcome")
        mark = stroke()
        b.send_json({"t": "op", "cid": "old", "op": {"type": "mark.add", "mark": mark}})
        assert receive(b, "op")["seq"] == 1
        response = restore(client, job_id, 0, owner)
        assert response.status_code == 200, response.text
        reset = receive(b, "op")
        assert reset["seq"] == 2 and reset["op"] == {"type": "marks.reset", "marks": []}
        assert receive(b, "snapshot")["version"] == response.json()["version"]
        b.send_json({"t": "op", "cid": "stale", "expect": 1,
                     "op": {"type": "mark.update", "id": mark["id"], "data": mark["data"]}})
        assert receive(b, "nack")["reason"] == "stale"
        b.send_json({"t": "op", "cid": "new", "op": {"type": "mark.add", "mark": stroke()}})
        assert receive(b, "op")["seq"] == 3


def test_restore_keeps_recent_marks_recoverable_in_history(client):
    job_id, owner, _ = room(client)
    assert save_snapshot(client, job_id, owner).json()["version"] == 1
    with socket(client, job_id, "live-editor@example.com") as b:
        receive(b, "welcome")
        mark = stroke()
        b.send_json({"t": "op", "cid": "unsnapshotted", "op": {"type": "mark.add", "mark": mark}})
        assert receive(b, "op")["seq"] == 1
        response = restore(client, job_id, 0, owner)
        assert response.status_code == 200
        assert response.json()["version"] == 3
        prior, marks = client.app.state.canvas_versions.get(job_id, 2)
        assert prior.files_version == 1 and marks[0]["id"] == mark["id"]
        assert restore(client, job_id, 2, owner).status_code == 200
        assert mark["id"] in client.app.state.canvas_hub.docs.load(job_id).marks


def test_restore_requires_edit(worker_client):
    job_id, recipient = worker_shared_job(worker_client)
    _, outsider = account(worker_client, "doctor", "not-shared@example.com")
    read_only = restore(worker_client, job_id, 0, recipient)
    assert read_only.status_code == 403 and read_only.json()["error"]["code"] == "canvas_read_only"
    assert restore(worker_client, job_id, 0, outsider).status_code == 404
    assert worker_client.get(versions_url(job_id), headers=outsider).status_code == 404
    assert worker_client.get(f"{versions_url(job_id)}/0/studio", headers=outsider).status_code == 404


def test_heavy_undo_keeps_marks(client):
    job_id, owner, _ = room(client)
    with socket(client, job_id) as a, socket(client, job_id, "live-editor@example.com") as b:
        receive(a, "welcome")
        receive(b, "welcome")
        assert save_snapshot(client, job_id, owner, token=request_lock(a)).json()["version"] == 1
        receive(b, "snapshot")
        mark = stroke()
        b.send_json({"t": "op", "cid": "keep", "op": {"type": "mark.add", "mark": mark}})
        assert receive(b, "op")["seq"] == 1
        response = restore(client, job_id, 0, owner, keep_marks=True, expected=1)
        assert response.status_code == 200, response.text
        assert receive(b, "snapshot")["version"] == 2
        assert client.app.state.canvas_hub.docs.load(job_id).seq == 1
        studio = client.get(f"/api/v1/reconstructions/{job_id}/studio", headers=owner)
        assert studio.headers["X-Studio-Source"] == "original"
        assert embedded_state(studio.text)["marks"][0]["id"] == mark["id"]
        conflict = restore(client, job_id, 0, owner, keep_marks=True, expected=1)
        assert conflict.status_code == 409 and conflict.json()["error"]["code"] == "version_conflict"


def test_restore_blocked_while_locked(client):
    job_id, _, editor = room(client)
    with socket(client, job_id) as a:
        peer = receive(a, "welcome")["you"]
        request_lock(a)
        denied = restore(client, job_id, 0, editor)
        assert denied.status_code == 423
        assert denied.json()["error"]["detail"]["by"] == peer


def test_version_page_uses_version_marks(client):
    job_id, owner, _ = room(client)
    assert save_snapshot(client, job_id, owner).json()["version"] == 1
    mark = stroke()
    versions = client.app.state.canvas_versions
    assert versions.create(job_id, reason="periodic", marks=[mark], doc_seq=1, actor=None) == 2
    old = client.get(f"{versions_url(job_id)}/1/studio", headers=owner)
    newer = client.get(f"{versions_url(job_id)}/2/studio", headers=owner)
    assert newer.status_code == 200, newer.text
    assert embedded_obj(old.text) == embedded_obj(newer.text)
    assert embedded_state(old.text)["marks"] == []
    assert embedded_state(newer.text)["marks"][0]["id"] == mark["id"]
