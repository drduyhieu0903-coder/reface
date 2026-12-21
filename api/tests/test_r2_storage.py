"""R2 storage contract with a fake S3 transport: no network or real credentials."""
from __future__ import annotations

import hashlib
import io
import uuid

import pytest

from api.jobs.store import JobStore, utcnow
from api.storage import (R2Storage, StorageConfig, StorageError, StorageObjectMissing,
                         StoredObject, build_storage, classify_artifact, object_key, safe_name)

ENDPOINT = "https://example.invalid.r2.cloudflarestorage.com"


class FakeS3:
    def __init__(self):
        self.objects: dict[tuple[str, str], bytes] = {}
        self.uploads: list[dict] = []
        self.deleted: list[str] = []
        self.fail_with: Exception | None = None

    def upload_file(self, filename, bucket, key, ExtraArgs=None, Config=None):
        if self.fail_with:
            raise self.fail_with
        body = open(filename, "rb").read()
        self.objects[(bucket, key)] = body
        self.uploads.append({"file": filename, "bucket": bucket, "key": key,
                             "ContentType": (ExtraArgs or {}).get("ContentType"), "Config": Config})

    def download_file(self, bucket, key, filename):
        if self.fail_with:
            raise self.fail_with
        try:
            body = self.objects[(bucket, key)]
        except KeyError:
            raise _client_error(404, "NoSuchKey") from None
        with open(filename, "wb") as output:
            output.write(body)

    def delete_object(self, Bucket, Key):
        if self.fail_with:
            raise self.fail_with
        self.objects.pop((Bucket, Key), None)
        self.deleted.append(Key)


def _client_error(status: int, code: str):
    from botocore.exceptions import ClientError

    return ClientError({"Error": {"Code": code, "Message": "synthetic storage response"},
                        "ResponseMetadata": {"HTTPStatusCode": status}}, "Operation")


def storage_config(**overrides):
    values = dict(bucket="test-bucket", endpoint=ENDPOINT, access_key_id="test-access",
                  secret_access_key="test-secret", retain_input_video=False)
    values.update(overrides)
    return StorageConfig(**values)


@pytest.fixture
def fake():
    return FakeS3()


@pytest.fixture
def r2(fake):
    return R2Storage(storage_config(), client=fake)


def test_local_mode_when_all_r2_values_are_blank():
    config = StorageConfig()
    assert not config.enabled
    assert build_storage(config) is None
    assert build_storage(None) is None
    assert "test-secret" not in repr(storage_config())


@pytest.mark.parametrize("missing", ["bucket", "endpoint", "access_key_id", "secret_access_key"])
def test_partial_configuration_fails_without_leaking_secrets(missing):
    with pytest.raises(ValueError) as excinfo:
        storage_config(**{missing: ""})
    assert "test-secret" not in str(excinfo.value)
    assert "test-access" not in str(excinfo.value)


@pytest.mark.parametrize("endpoint", [
    "http://example.invalid", "https://user:pw@example.invalid", "https://example.invalid/bucket",
    "https://example.invalid?x=1",
])
def test_endpoint_must_be_plain_https(endpoint):
    with pytest.raises(ValueError):
        storage_config(endpoint=endpoint)


def test_worker_payload_round_trip_and_no_public_acl(r2, fake, tmp_path):
    source = tmp_path / "face.obj"
    source.write_text("v 0 0 0\n")
    stored = r2.upload_file(source, "models/" + "a" * 32 + "/face.obj")
    assert isinstance(stored, StoredObject)
    assert stored.bucket == "test-bucket"
    assert stored.sha256 == hashlib.sha256(source.read_bytes()).hexdigest()
    assert stored.size_bytes == source.stat().st_size
    assert stored.content_type.startswith("text/plain")
    call = fake.uploads[0]
    assert call["Config"].multipart_threshold is not None
    assert "ACL" not in call
    payload = storage_config().to_worker_dict()
    assert StorageConfig.from_worker_dict(payload) == storage_config()
    assert "test-secret" not in repr(StorageConfig.from_worker_dict(payload))


def test_download_verifies_checksum_and_removes_partial_file(r2, fake, tmp_path):
    key = "models/" + "a" * 32 + "/face.obj"
    fake.objects[("test-bucket", key)] = b"valid bytes"
    destination = tmp_path / "output" / "face.obj"
    r2.download_file(key, destination, expected_sha256=hashlib.sha256(b"valid bytes").hexdigest(),
                     expected_size=11)
    assert destination.read_bytes() == b"valid bytes"
    fake.objects[("test-bucket", key)] = b"tampered content"
    with pytest.raises(StorageError):
        r2.download_file(key, destination, expected_sha256=hashlib.sha256(b"valid bytes").hexdigest())
    assert destination.read_bytes() == b"valid bytes"
    assert not list(destination.parent.glob("*.part"))


def test_missing_object_and_generic_failure_are_distinct(r2, fake, tmp_path):
    with pytest.raises(StorageObjectMissing):
        r2.download_file("models/missing.obj", tmp_path / "missing.obj")
    fake.fail_with = RuntimeError("connect timeout")
    with pytest.raises(StorageError) as excinfo:
        r2.upload_file(tmp_path / "x.obj", "models/x.obj")
    assert not isinstance(excinfo.value, StorageObjectMissing)
    assert excinfo.value.code == "storage_unavailable"


def test_delete_is_idempotent(r2, fake):
    r2.delete_object("models/does-not-exist.obj")
    r2.delete_object("models/does-not-exist.obj")
    assert fake.deleted


@pytest.mark.parametrize("name,kind,prefix", [
    ("video.mp4", "input", "inputs"),
    ("face_model_calibrated.obj", "output", "models"),
    ("face_model_calibrated.mtl", "output", "models"),
    ("texture.png", "output", "models"),
    ("reconstruction_report.json", "output", "reports"),
    ("asymmetry_report.pdf", "output", "reports"),
    ("landmarks.csv", "output", "reports"),
    ("results.zip", "output", "reports"),
])
def test_object_keys_use_one_bucket_with_three_prefixes(name, kind, prefix):
    job_id = "b" * 32
    assert object_key(job_id, name, kind) == f"{prefix}/{job_id}/{name}"
    assert classify_artifact(name, kind) == prefix


@pytest.mark.parametrize("name", ["../secret.obj", "a/b.obj", "..", "", "bad\\name.obj", "x\x00.obj"])
def test_unsafe_names_are_rejected(name):
    with pytest.raises(ValueError):
        safe_name(name)


def test_unicode_artifact_name_is_allowed():
    assert object_key("c" * 32, "khuôn-mặt.obj") == "models/" + "c" * 32 + "/khuôn-mặt.obj"


def test_timeout_and_retry_configuration_is_bounded():
    client = R2Storage(storage_config()).client  # real boto3 client, no network request
    config = client.meta.config
    # botocore normalizes max_attempts=3 into total_max_attempts=4 (initial try + retries).
    assert config.retries["mode"] == "standard"
    assert config.retries["total_max_attempts"] == 4
    assert config.connect_timeout == 10
    assert config.s3["addressing_style"] == "path"
    assert client.meta.endpoint_url == ENDPOINT


# ---- JobStore integration (real PostgreSQL fixture from conftest) -----------


def _job(store, job_id):
    store.input_dir(job_id).mkdir(parents=True)
    store.output_dir(job_id).mkdir(parents=True)
    (store.input_dir(job_id) / "video.mp4").write_bytes(b"private video bytes")
    store.create(job_id, "video.mp4", {})


def _complete(store, job_id, files):
    for name, body in files.items():
        path = store.output_dir(job_id) / name
        path.write_bytes(body)
    store.update(job_id, status="succeeded", stage=None, progress=1.0, finished_at=utcnow())


@pytest.fixture
def r2_store(settings, fake):
    # The fake transport is injected; no boto3 network client is ever built here.
    adapter = R2Storage(storage_config(), client=fake)
    store = JobStore(settings.jobs_dir, settings.database_url,
                     storage_config=storage_config(), storage=adapter)
    store.import_legacy()
    return store


def test_publish_indexes_objects_without_putting_bytes_in_database(r2_store, fake):
    store = r2_store
    job_id = str(uuid.uuid4()).replace("-", "")
    _job(store, job_id)
    _complete(store, job_id, {"face.obj": b"mesh", "texture.png": b"pixels",
                              "report.pdf": b"%PDF", "results.zip": b"PK"})
    published = store.publish_outputs(job_id)
    assert published == 4
    listing = store.output_metadata(job_id)
    assert {item["name"] for item in listing} == {"face.obj", "texture.png", "report.pdf", "results.zip"}
    assert {item["size_bytes"] for item in listing} == {4, 6, 4, 2}
    keys = {key for (_bucket, key) in fake.objects}
    assert f"models/{job_id}/face.obj" in keys
    assert f"reports/{job_id}/report.pdf" in keys
    with store.database.session() as session:
        from sqlalchemy import select
        from api.jobs.models import ArtifactRecord
        rows = list(session.scalars(select(ArtifactRecord).where(ArtifactRecord.job_id == job_id)))
        assert rows and all(row.storage_state == "ready" for row in rows if row.kind == "output")
        assert all(not hasattr(row, "content") for row in rows)


def test_publish_before_succeeded_like_runner_lists_outputs(r2_store, fake):
    # The runner publishes first and only then marks the job succeeded.
    store = r2_store
    job_id = str(uuid.uuid4()).replace("-", "")
    _job(store, job_id)
    (store.output_dir(job_id) / "face_model_calibrated.obj").write_bytes(b"mesh")
    assert store.publish_outputs(job_id) == 1
    store.update(job_id, status="succeeded", stage=None, progress=1.0, finished_at=utcnow())
    assert store.output_metadata(job_id) == [{"name": "face_model_calibrated.obj", "size_bytes": 4}]


def test_listing_does_not_download_and_download_restores_purged_outputs(r2_store, fake):
    store = r2_store
    job_id = str(uuid.uuid4()).replace("-", "")
    _job(store, job_id)
    _complete(store, job_id, {"texture.png": b"pixels"})
    store.publish_outputs(job_id)
    (store.output_dir(job_id) / "texture.png").unlink()
    downloads_before = len(fake.deleted)
    assert store.output_metadata(job_id) == [{"name": "texture.png", "size_bytes": 6}]
    assert store.output_file(job_id, "texture.png").read_bytes() == b"pixels"
    assert store.output_file(job_id, "texture.png").read_bytes() == b"pixels"
    assert len(fake.deleted) == downloads_before


def test_upload_failure_is_recorded_and_never_reported_as_ready(r2_store, fake):
    store = r2_store
    job_id = str(uuid.uuid4()).replace("-", "")
    _job(store, job_id)
    _complete(store, job_id, {"report.pdf": b"%PDF"})
    fake.fail_with = RuntimeError("network down")
    with pytest.raises(StorageError):
        store.publish_outputs(job_id)
    fake.fail_with = None
    with store.database.session() as session:
        from sqlalchemy import select
        from api.jobs.models import ArtifactRecord
        row = session.scalar(select(ArtifactRecord).where(
            ArtifactRecord.job_id == job_id, ArtifactRecord.name == "report.pdf"))
        assert row.storage_state == "error"
        assert row.last_error == "storage_unavailable"
    assert store.output_metadata(job_id) == []


def test_input_retention_policy_controls_object_and_access(r2_store, fake):
    store = r2_store
    retained = str(uuid.uuid4()).replace("-", "")
    _job(store, retained)
    store.delete_inputs(retained)
    # Default policy: no durable input object, no retained download.
    assert not any(key.startswith("inputs/") for _b, key in fake.objects)
    assert store.retained_input_video(retained) is None

    keeping = JobStore(
        store.root,
        storage_config=storage_config(retain_input_video=True),
        storage=R2Storage(storage_config(retain_input_video=True), client=fake),
        database=store.database,
    )
    job_id = str(uuid.uuid4()).replace("-", "")
    _job(keeping, job_id)
    keeping.publish_retained_input(job_id)
    keeping.delete_inputs(job_id)
    assert any(key == f"inputs/{job_id}/video.mp4" for _b, key in fake.objects)
    # The local ephemeral copy is gone; access hydrates from the retained object.
    assert not (keeping.input_dir(job_id) / "video.mp4").exists()
    restored = keeping.retained_input_video(job_id)
    assert restored.read_bytes() == b"private video bytes"


def test_delete_removes_objects_and_rows_but_can_defer_on_failure(r2_store, fake):
    store = r2_store
    job_id = str(uuid.uuid4()).replace("-", "")
    _job(store, job_id)
    _complete(store, job_id, {"report.pdf": b"%PDF"})
    store.publish_outputs(job_id)
    fake.fail_with = RuntimeError("offline")
    with pytest.raises(StorageError):
        store.delete(job_id)
    store.delete(job_id, strict=False)
    with store.database.session() as session:
        from sqlalchemy import select
        from api.jobs.models import ArtifactRecord, ReconstructionRecord
        assert session.get(ReconstructionRecord, job_id) is not None
        states = {row.storage_state for row in session.scalars(
            select(ArtifactRecord).where(ArtifactRecord.job_id == job_id))}
        assert "delete_pending" in states
    fake.fail_with = None
    store.delete(job_id)
    assert store.read(job_id) is None
    assert not fake.objects
