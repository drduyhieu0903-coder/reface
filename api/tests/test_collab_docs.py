from concurrent.futures import ThreadPoolExecutor
import json
from uuid import uuid4

from sqlalchemy import func, select

from api.collab.docs import Applied, DocStore, Rejected
from api.collab.models import CanvasDocRecord, CanvasOpRecord
from api.tests.conftest import AUTH, complete, submit_as
from api.tests.test_collab_marks import stroke
from api.tests.test_studio_page import MARKS, project
from api.services.studio_viewer import STUDIO_PROJECT


def setup_doc(client, saved=False):
    job = submit_as(client, AUTH)
    complete(client.app.state.store, job)
    if saved:
        client.app.state.store.save_outputs(job, {STUDIO_PROJECT: project(marks=MARKS).encode()})
    return job, DocStore(client.app.state.database, client.app.state.store)


def add(docs, job, mark=None):
    return docs.apply(job, {"type": "mark.add", "mark": mark or stroke()}, expect=None, actor_id=None, by="a")


def test_seq_is_monotonic_and_ops_are_logged(client):
    job, docs = setup_doc(client)
    assert [add(docs, job).seq for _ in range(3)] == [1, 2, 3]
    with client.app.state.database.session() as session:
        assert session.scalar(select(func.count()).select_from(CanvasOpRecord).where(CanvasOpRecord.job_id == job)) == 3


def test_rejected_op_writes_nothing(client):
    job, docs = setup_doc(client)
    assert docs.apply(job, {"type": "mark.update", "id": str(uuid4()), "data": {}}, expect=None, actor_id=None, by="a") == Rejected("stale")
    mark = stroke()
    assert isinstance(add(docs, job, mark), Applied)
    assert add(docs, job, mark) == Rejected("invalid")
    assert docs.apply(job, {"type": "mark.delete", "id": mark["id"]}, expect=None, actor_id=None, by="a").seq == 2
    assert docs.apply(job, {"type": "mark.update", "id": mark["id"], "data": mark["data"]}, expect=None, actor_id=None, by="b") == Rejected("stale")
    assert docs.load(job).seq == 2


def test_concurrent_applies_do_not_lose_updates(client):
    job, docs = setup_doc(client)
    with ThreadPoolExecutor(max_workers=10) as pool:
        results = list(pool.map(lambda _: add(docs, job), range(20)))
    assert sorted(r.seq for r in results) == list(range(1, 21))
    assert len(docs.load(job).marks) == 20


def test_seed_once_from_saved_project(client):
    job, docs = setup_doc(client, True)
    first = docs.load(job)
    assert len(first.marks) == 6
    assert docs.load(job) == first


def test_flush_writes_marks_into_saved_project(client):
    job, docs = setup_doc(client, True)
    mark = stroke()
    add(docs, job, mark)
    assert docs.flush(job)
    raw = client.app.state.store.output_file(job, STUDIO_PROJECT).read_bytes()
    assert len(json.loads(raw)["marks"]["strokes"]) == 2
    assert not docs.flush(job)


def test_doc_is_deleted_with_job(client):
    job, docs = setup_doc(client)
    add(docs, job)
    client.app.state.store.delete(job)
    with client.app.state.database.session() as session:
        assert session.get(CanvasDocRecord, job) is None
        assert session.scalar(select(func.count()).select_from(CanvasOpRecord).where(CanvasOpRecord.job_id == job)) == 0
