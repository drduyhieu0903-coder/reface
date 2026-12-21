from datetime import datetime, timedelta, timezone

from api.jobs.worker import JobWorker
from api.services import studio_viewer as viewer
from api.tests.conftest import account, submit_as, complete


def test_sweep_keeps_the_canvas_of_old_succeeded_jobs(client, settings):
    _, owner = account(client, "doctor", "owner@example.com")
    _, recipient = account(client, "doctor", "b@example.com")
    job_id = submit_as(client, owner)
    store = client.app.state.store
    complete(store, job_id)
    (store.output_dir(job_id) / viewer.ORIGINAL_MTL).write_text("newmtl face\nmap_Kd texture.png\n")
    assert client.post(f"/api/v1/canvases/{job_id}/shares", headers=owner, json={"email": "b@example.com", "role": "viewer"}).status_code == 200
    store.update(job_id, finished_at=(datetime.now(timezone.utc) - timedelta(days=8)).isoformat())
    store.archive_file(job_id)
    worker = JobWorker(store, settings)
    assert worker.sweep_expired() == 1
    names = {p.name for p in store.output_files(job_id)}
    assert "reconstruction_report.json" not in names
    assert {viewer.ORIGINAL_OBJ, viewer.ORIGINAL_MTL, "texture.png", "preview_frontal.png"} <= names
    assert not (store.job_dir(job_id) / "results.zip").exists()
    assert store.read(job_id)["pruned_at"]
    assert client.get(f"/api/v1/reconstructions/{job_id}/studio", headers=recipient).status_code == 200
    assert worker.sweep_expired() == 0
    assert {p.name for p in store.output_files(job_id)} == names


def test_sweep_still_deletes_old_failed_jobs(client, settings):
    _, owner = account(client, "doctor", "owner@example.com")
    job_id = submit_as(client, owner)
    store = client.app.state.store
    store.update(job_id, status="failed", finished_at=(datetime.now(timezone.utc) - timedelta(days=8)).isoformat())
    assert JobWorker(store, settings).sweep_expired() == 1
    assert store.read(job_id) is None


def test_canvas_file_names_include_original_texture():
    assert viewer.canvas_file_names("newmtl face\nmap_Kd texture.png\n") == frozenset({
        viewer.ORIGINAL_OBJ, viewer.ORIGINAL_MTL, viewer.STUDIO_OBJ, viewer.STUDIO_MTL,
        viewer.STUDIO_TEXTURE, viewer.STUDIO_PROJECT, "preview_frontal.png", "texture.png"})
    assert "texture.png" not in viewer.canvas_file_names(None)


def test_prune_removes_durable_outputs_and_archive_but_keeps_canvas(settings):
    from sqlalchemy import select
    from api.jobs.models import ArtifactRecord
    from api.jobs.store import JobStore
    from api.storage import R2Storage
    from api.tests.test_r2_storage import FakeS3, storage_config

    fake = FakeS3()
    config = storage_config()
    store = JobStore(settings.jobs_dir, settings.database_url,
                     storage_config=config, storage=R2Storage(config, client=fake))
    job_id = "c" * 32
    store.create(job_id, "scan.mp4", {})
    complete(store, job_id)
    store.publish_outputs(job_id)
    store.archive_file(job_id)
    # The report is durable even after its local processing cache is evicted.
    (store.output_dir(job_id) / "reconstruction_report.json").unlink()
    keep = viewer.canvas_file_names("map_Kd texture.png\n")
    assert store.prune_outputs(job_id, keep) == ["reconstruction_report.json", "results.zip"]
    assert {item["name"] for item in store.output_metadata(job_id)} == {
        viewer.ORIGINAL_OBJ, "texture.png", "preview_frontal.png"}
    assert not (store.job_dir(job_id) / "results.zip").exists()
    assert any(key.endswith("/reconstruction_report.json") for key in fake.deleted)
    assert any(key.endswith("/results.zip") for key in fake.deleted)
    with store.database.session() as session:
        rows = session.scalars(select(ArtifactRecord).where(
            ArtifactRecord.job_id == job_id, ArtifactRecord.kind == "output"))
        assert all(row.present == (row.name in keep) for row in rows)
    assert store.prune_outputs(job_id, keep) == []


def test_prune_and_purge_remove_retained_input_video(settings):
    from api.jobs.store import JobStore
    from api.storage import R2Storage, object_key
    from api.tests.test_r2_storage import FakeS3, storage_config

    fake = FakeS3()
    config = storage_config(retain_input_video=True)
    store = JobStore(settings.jobs_dir, settings.database_url,
                     storage_config=config, storage=R2Storage(config, client=fake))
    job_id = "d" * 32
    store.input_dir(job_id).mkdir(parents=True)
    (store.input_dir(job_id) / "video.mp4").write_bytes(b"synthetic input video")
    store.create(job_id, "scan.mp4", {})
    complete(store, job_id)
    store.publish_outputs(job_id)
    store.delete_inputs(job_id)
    key = object_key(job_id, "video.mp4", "input")
    assert (config.bucket, key) in fake.objects
    # Opening a retained video hydrates a local copy which must expire too.
    assert store.retained_input_video(job_id).read_bytes() == b"synthetic input video"
    keep = viewer.canvas_file_names("map_Kd texture.png\n")
    store.prune_outputs(job_id, keep)
    assert key not in fake.deleted  # Output pruning also serves version restore.
    assert store.purge_inputs(job_id) == ["video.mp4"]
    assert key in fake.deleted
    assert (config.bucket, key) not in fake.objects
    assert store.retained_input_video(job_id) is None
    assert not store.input_dir(job_id).exists()
    assert {item["name"] for item in store.output_metadata(job_id)} == {
        viewer.ORIGINAL_OBJ, "texture.png", "preview_frontal.png"}
    assert store.purge_inputs(job_id) == []


def test_sweep_removes_retained_video_through_the_api(client, settings, monkeypatch):
    from api.storage import R2Storage
    from api.tests.test_r2_storage import FakeS3, storage_config

    fake = FakeS3()
    config = storage_config(retain_input_video=True)
    store = client.app.state.store
    monkeypatch.setattr(store, "storage_config", config)
    monkeypatch.setattr(store, "storage", R2Storage(config, client=fake))
    _, owner = account(client, "doctor", "owner@example.com")
    job_id = submit_as(client, owner)
    complete(store, job_id)
    store.publish_outputs(job_id)
    store.delete_inputs(job_id)
    path = f"/api/v1/reconstructions/{job_id}/input-video"
    assert client.get(path, headers=owner).status_code == 200
    store.update(job_id, finished_at=(datetime.now(timezone.utc) - timedelta(days=8)).isoformat())
    worker = JobWorker(store, settings)
    assert worker.sweep_expired() == 1
    response = client.get(path, headers=owner)
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "file_not_found"
    assert client.get(f"/api/v1/reconstructions/{job_id}/studio", headers=owner).status_code == 200
    assert store.read(job_id)["pruned_at"]
    assert worker.sweep_expired() == 0


def test_purge_inputs_removes_local_files_and_reindexes(client):
    from sqlalchemy import select
    from api.jobs.models import ArtifactRecord

    _, owner = account(client, "doctor", "owner@example.com")
    job_id = submit_as(client, owner)
    store = client.app.state.store
    complete(store, job_id)
    # Remove unindexed files as well as the indexed upload.
    (store.input_dir(job_id) / "extra.json").write_text("{}")
    assert store.purge_inputs(job_id) == ["extra.json", "video.mp4"]
    assert not store.input_dir(job_id).exists()
    with store.database.session() as session:
        rows = list(session.scalars(select(ArtifactRecord).where(
            ArtifactRecord.job_id == job_id, ArtifactRecord.kind == "input")))
        assert rows and all(not row.present for row in rows)
    assert store.output_file(job_id, viewer.ORIGINAL_OBJ) is not None
    assert store.purge_inputs(job_id) == []


def test_purge_inputs_propagates_storage_errors_and_sweep_retries(settings):
    import pytest
    from api.jobs.store import JobStore
    from api.storage import R2Storage, StorageError
    from api.tests.test_r2_storage import FakeS3, storage_config

    fake = FakeS3()
    config = storage_config(retain_input_video=True)
    store = JobStore(settings.jobs_dir, settings.database_url,
                     storage_config=config, storage=R2Storage(config, client=fake))
    job_id = "e" * 32
    store.input_dir(job_id).mkdir(parents=True)
    (store.input_dir(job_id) / "video.mp4").write_bytes(b"synthetic input video")
    store.create(job_id, "scan.mp4", {})
    complete(store, job_id)
    store.publish_outputs(job_id)
    store.delete_inputs(job_id)
    # Ensure the failure comes from purging inputs, after output pruning succeeds.
    store.prune_outputs(job_id, viewer.canvas_file_names("map_Kd texture.png\n"))
    store.update(job_id, finished_at=(datetime.now(timezone.utc) - timedelta(days=8)).isoformat())
    fake.fail_with = RuntimeError("synthetic storage failure")
    with pytest.raises(StorageError):
        store.purge_inputs(job_id)
    worker = JobWorker(store, settings)
    assert worker.sweep_expired() == 0
    assert not store.read(job_id).get("pruned_at")
    fake.fail_with = None
    assert worker.sweep_expired() == 1
    assert store.read(job_id)["pruned_at"]
    assert store.retained_input_video(job_id) is None
