import copy
import json
from uuid import uuid4

import pytest

from api.collab.marks import MARK_LIMIT, InvalidOp, apply_op, parse_client_op, seed_marks
from api.tests.test_studio_page import MARKS, STYLE


def stroke():
    return {"id": str(uuid4()), "kind": "stroke", "data": {"points": [[0, 0, 0], [1, 1, 1]], "style": STYLE}}


def apply(marks, op, seq=1, expect=None):
    return apply_op(marks, op, seq=seq, by="a", expect=expect)


def test_add_update_delete_and_stale():
    marks, mark = {}, stroke()
    assert apply(marks, parse_client_op({"type": "mark.add", "mark": mark})) == "ok"
    update = parse_client_op({"type": "mark.update", "id": mark["id"], "data": mark["data"]})
    assert apply(marks, update, 2, 1) == "ok"
    before = copy.deepcopy(marks)
    assert apply(marks, update, 3, 1) == "stale"
    assert marks == before
    assert apply(marks, {"type": "mark.delete", "id": str(uuid4())}) == "stale"
    assert apply(marks, {"type": "mark.delete", "id": mark["id"]}, 3, 2) == "ok"
    assert marks == {}


def test_duplicate_add_is_invalid_and_does_not_duplicate():
    marks, mark = {}, stroke()
    op = {"type": "mark.add", "mark": mark}
    assert apply(marks, op) == "ok"
    assert apply(marks, op, 2) == "invalid"
    assert len(marks) == 1


def test_expect_absent_for_undo_of_delete():
    mark = stroke()
    marks = {mark["id"]: {**mark, "seq": 4, "by": "b"}}
    assert apply(marks, {"type": "mark.add", "mark": mark}, 5, -1) == "stale"


def test_limit():
    marks = {str(i): {} for i in range(MARK_LIMIT)}
    assert apply(marks, {"type": "mark.add", "mark": stroke()}) == "limit"
    assert len(marks) == 5000


def test_client_cannot_reset():
    with pytest.raises(InvalidOp):
        parse_client_op({"type": "marks.reset", "marks": []})


def test_annotation_data_is_sanitised():
    data = {**MARKS["annotations"][0], "number": 3, "text": "x" * 3000}
    mark = {"id": str(uuid4()), "kind": "annotation", "data": data}
    assert len(parse_client_op({"type": "mark.add", "mark": mark})["mark"]["data"]["text"]) == 2000
    data["number"] = True
    with pytest.raises(InvalidOp):
        parse_client_op({"type": "mark.add", "mark": mark})


def test_seed_from_saved_project():
    marks = seed_marks(json.dumps({"marks": MARKS}).encode())
    assert len(marks) == 6
    assert next(m["data"]["number"] for m in marks.values() if m["kind"] == "annotation") == 3
    assert all(m["seq"] == 0 and m["by"] is None for m in marks.values())


@pytest.mark.parametrize("ident", [str(uuid4()).upper(), "not-a-uuid", 1])
def test_invalid_ids(ident):
    with pytest.raises(InvalidOp):
        parse_client_op({"type": "mark.delete", "id": ident})


def test_update_data_must_match_the_existing_mark_kind():
    marks, mark = {}, stroke()
    apply(marks, {"type": "mark.add", "mark": mark})
    before = copy.deepcopy(marks)
    update = parse_client_op({"type": "mark.update", "id": mark["id"],
                              "data": {**mark["data"], "type": "distance", "offset": [0, 0]}})
    assert apply(marks, update, 2) == "invalid"
    assert marks == before



def test_add_accepts_a_canonical_fallback_generated_uuid4():
    # Bytes 00,11,...,ff with the RFC 4122 version/variant bits applied.
    mark = {**stroke(), "id": "00112233-4455-4677-8899-aabbccddeeff"}
    parsed = parse_client_op({"type": "mark.add", "mark": mark})
    assert parsed["mark"]["id"] == "00112233-4455-4677-8899-aabbccddeeff"
