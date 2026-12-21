import { expect, it } from "vitest";
import { applyOp, inverseOf, type Mark, type MarkState } from "@/features/collab/collab-protocol";

export const mark: Mark = { id: "7c1291e4-0587-4e60-9ac2-d1395e956f88", kind: "annotation", data: { number: 1, point: [0, 0, 0], offset: [0, 0], text: "sẹo cũ", color: 0 } };

it("inverts add, delete and update", () => {
  const before: MarkState = { ...mark, seq: 1, by: "a" };
  expect(inverseOf({ type: "mark.add", mark }, undefined, 2)).toEqual({ op: { type: "mark.delete", id: mark.id }, expect: 2 });
  expect(inverseOf({ type: "mark.delete", id: mark.id }, before, 2)).toEqual({ op: { type: "mark.add", mark }, expect: -1 });
  expect(inverseOf({ type: "mark.update", id: mark.id, data: {} }, before, 2)).toEqual({ op: { type: "mark.update", id: mark.id, data: mark.data }, expect: 2 });
});

it("applies operations immutably and resets the whole document", () => {
  const empty = new Map<string, MarkState>();
  const added = applyOp(empty, { type: "mark.add", mark }, 1, "a");
  expect(empty.size).toBe(0);
  const updated = applyOp(added, { type: "mark.update", id: mark.id, data: { ...mark.data, text: "new" } }, 2, "b");
  expect(added.get(mark.id)?.data.text).toBe("sẹo cũ");
  expect(updated.get(mark.id)?.seq).toBe(2);
  expect(applyOp(updated, { type: "mark.delete", id: mark.id }, 3, "a").size).toBe(0);
  expect(applyOp(updated, { type: "marks.reset", marks: [] }, 4, null).size).toBe(0);
});
