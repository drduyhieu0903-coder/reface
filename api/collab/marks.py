"""Validated mark operations shared by persistence and the live transport."""
from __future__ import annotations

from copy import deepcopy
from typing import Literal, TypedDict
from uuid import UUID, uuid4

from api.services.studio_viewer import StudioProjectError, mark_data, studio_state

MARK_LIMIT = 5000


class InvalidOp(ValueError):
    pass


Mark = TypedDict("Mark", {"id": str, "kind": str, "data": dict})
MarkState = TypedDict("MarkState", {"id": str, "kind": str, "data": dict, "seq": int, "by": str | None})


def _id(value: object) -> str:
    if not isinstance(value, str):
        raise InvalidOp
    try:
        parsed = UUID(value)
    except ValueError:
        raise InvalidOp from None
    if parsed.version != 4 or str(parsed) != value:
        raise InvalidOp
    return value


def parse_client_op(raw: object) -> dict:
    try:
        if not isinstance(raw, dict):
            raise InvalidOp
        kind = raw.get("type")
        if kind == "mark.add":
            mark = raw.get("mark")
            if not isinstance(mark, dict):
                raise InvalidOp
            return {"type": kind, "mark": {"id": _id(mark.get("id")), "kind": mark.get("kind"),
                                          "data": mark_data(mark.get("kind"), mark.get("data"))}}
        if kind == "mark.delete":
            return {"type": kind, "id": _id(raw.get("id"))}
        if kind == "mark.update":
            data = raw.get("data")
            if not isinstance(data, dict):
                raise InvalidOp
            # Updates intentionally omit kind; its shape selects the validator.
            inferred = "annotation" if "number" in data else "measurement" if "type" in data else "stroke"
            return {"type": kind, "id": _id(raw.get("id")), "data": mark_data(inferred, data)}
        raise InvalidOp
    except (StudioProjectError, TypeError):
        raise InvalidOp from None


def apply_op(marks: dict[str, MarkState], op: dict, *, seq: int, by: str | None,
             expect: int | None) -> Literal["ok", "stale", "invalid", "limit"]:
    kind = op["type"]
    if kind == "marks.reset":
        replacement = {m["id"]: {**deepcopy(m), "seq": seq, "by": by} for m in op["marks"]}
        marks.clear()
        marks.update(replacement)
        return "ok"
    ident = op["mark"]["id"] if kind == "mark.add" else op["id"]
    before = marks.get(ident)
    if expect == -1 and before is not None:
        return "stale"
    if expect is not None and expect >= 0 and (before is None or before["seq"] != expect):
        return "stale"
    if kind == "mark.add":
        if before is not None:
            return "invalid"
        if len(marks) >= MARK_LIMIT:
            return "limit"
        marks[ident] = {**deepcopy(op["mark"]), "seq": seq, "by": by}
    elif kind in {"mark.update", "mark.delete"}:
        if before is None:
            return "stale"
        if kind == "mark.delete":
            del marks[ident]
        else:
            try:
                data = mark_data(before["kind"], op["data"])
            except StudioProjectError:
                return "invalid"
            # parse_client_op validated the update's inferred shape. It must
            # also be canonical for this stored kind, so broadcasts and the DB
            # cannot disagree about fields discarded by a different validator.
            if data != op["data"]:
                return "invalid"
            marks[ident] = {**before, "data": data, "seq": seq, "by": by}
    else:
        return "invalid"
    return "ok"


def seed_marks(project_raw: bytes | None) -> dict[str, MarkState]:
    state = studio_state(project_raw) if project_raw else None
    result = {}
    for plural, kind in (("strokes", "stroke"), ("measurements", "measurement"), ("annotations", "annotation")):
        for data in (state or {}).get(plural, []):
            data = dict(data)
            if kind == "annotation":
                data["number"] = data.pop("id")
            ident = str(uuid4())
            result[ident] = {"id": ident, "kind": kind, "data": data, "seq": 0, "by": None}
    return result
