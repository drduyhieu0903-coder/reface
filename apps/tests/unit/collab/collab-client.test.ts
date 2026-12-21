import { afterEach, expect, it, vi } from "vitest";
import { CollabClient, liveUrl, type CollabEvents } from "@/features/collab/collab-client";
import type { Peer } from "@/features/collab/collab-protocol";

const mark = { id: "7c1291e4-0587-4e60-9ac2-d1395e956f88", kind: "stroke" as const, data: { points: [[0, 0, 0], [1, 1, 1]] } };
const you: Peer = { conn: "a", name: "A", color: "#2349F0", role: "owner" };
class Socket {
  readyState = 1;
  onmessage: ((event: { data: string }) => void) | null = null;
  onclose: ((event: { code: number }) => void) | null = null;
  onerror: (() => void) | null = null;
  sent: Record<string, unknown>[] = [];
  send(data: string) { this.sent.push(JSON.parse(data)); }
  close() { this.readyState = 3; }
  receive(data: unknown) { this.onmessage?.({ data: JSON.stringify(data) }); }
  disconnect(code = 1006) { this.readyState = 3; this.onclose?.({ code }); }
}
function setup() {
  vi.useFakeTimers();
  const events: CollabEvents = {
    onWelcome: vi.fn(), onOp: vi.fn(), onPeers: vi.fn(), onCursor: vi.fn(), onRole: vi.fn(),
    onStatus: vi.fn(), onClosed: vi.fn(), onNotice: vi.fn(), onRejected: vi.fn(),
    onLock: vi.fn(), onSnapshot: vi.fn(),
  };
  const sockets: Socket[] = [];
  const client = new CollabClient("ws://test/live", events, { socket: () => {
    const ws = new Socket(); sockets.push(ws); return ws as unknown as WebSocket;
  }, now: () => Date.now() });
  client.connect();
  const welcome = (ws = sockets.at(-1)!, marks: unknown[] = []) => ws.receive({ t: "welcome", you, peers: [you], marks, seq: 0 });
  return { client, events, sockets, welcome };
}
afterEach(() => vi.useRealTimers());

it("builds a same-host websocket URL", () => {
  expect(liveUrl("job", { protocol: "https:", host: "example.com" })).toBe("wss://example.com/api/v1/canvases/job/live");
});
it("queues while offline and resends after welcome", () => {
  const { client, sockets, welcome } = setup();
  welcome(); sockets[0].disconnect();
  client.send({ type: "mark.add", mark });
  vi.advanceTimersByTime(500);
  expect(sockets[1].sent).toEqual([]);
  welcome(); expect(sockets[1].sent).toHaveLength(1);
  welcome(); expect(sockets[1].sent).toHaveLength(1);
  client.close();
});
it("drops queued ops older than 60s with a notice", () => {
  const { client, sockets, welcome, events } = setup();
  client.send({ type: "mark.add", mark });
  vi.advanceTimersByTime(60001); welcome();
  expect(sockets[0].sent).toHaveLength(0);
  expect(events.onNotice).toHaveBeenCalledWith("Một số thao tác khi mất kết nối không được lưu.");
  client.close();
});
it("undo sends the inverse with expect and reports stale", () => {
  const { client, sockets, welcome, events } = setup(); welcome();
  const cid = client.send({ type: "mark.add", mark });
  sockets[0].receive({ t: "op", seq: 1, actor: "a", cid, op: { type: "mark.add", mark } });
  expect(client.undo()).toBe(true);
  expect(sockets[0].sent[1]).toMatchObject({ op: { type: "mark.delete", id: mark.id }, expect: 1 });
  sockets[0].receive({ t: "nack", cid: sockets[0].sent[1].cid, reason: "stale" });
  expect(events.onNotice).toHaveBeenCalledWith("Không hoàn tác được vì người khác đã thay đổi đánh dấu này.");
  expect(events.onRejected).not.toHaveBeenCalled();
  expect(client.undo()).toBe(false); client.close();
});
it("does not reconnect after 4403 and reports revoked", () => {
  const { client, sockets, events } = setup(); sockets[0].disconnect(4403);
  vi.advanceTimersByTime(20000);
  expect(sockets).toHaveLength(1); expect(events.onClosed).toHaveBeenCalledWith("revoked"); client.close();
});
it("throttles cursor messages to one per 50ms", () => {
  const { client, sockets, welcome } = setup(); welcome();
  client.cursor([0, 0, 0]); client.cursor([1, 1, 1]);
  expect(sockets[0].sent).toHaveLength(1);
  vi.advanceTimersByTime(50); client.cursor(null);
  expect(sockets[0].sent).toHaveLength(2); client.close();
});
it("keeps a remote deletion when my queued update is stale", () => {
  const { client, sockets, welcome, events } = setup(); welcome(sockets[0], [{ ...mark, seq: 1, by: "b" }]);
  sockets[0].receive({ t: "op", seq: 2, actor: "b", cid: "delete", op: { type: "mark.delete", id: mark.id } });
  const cid = client.send({ type: "mark.update", id: mark.id, data: mark.data });
  sockets[0].receive({ t: "nack", cid, reason: "stale" });
  expect(client.marks()).toEqual([]); expect(events.onRejected).toHaveBeenCalledWith(cid, "stale"); client.close();
});
it("retries an unacknowledged add once after reconnect without duplicating the document", () => {
  const { client, sockets, welcome, events } = setup(); welcome();
  const cid = client.send({ type: "mark.add", mark }); sockets[0].disconnect();
  vi.advanceTimersByTime(500); welcome(sockets[1], [{ ...mark, seq: 1, by: "old" }]);
  expect(sockets[1].sent).toHaveLength(1);
  sockets[1].receive({ t: "nack", cid, reason: "invalid" });
  expect(client.marks()).toHaveLength(1); expect(events.onRejected).toHaveBeenCalledWith(cid, "invalid"); client.close();
});

it("undoes successive own edits of the same mark without treating my undo as a remote edit", () => {
  const { client, sockets, welcome } = setup(); welcome();
  const add = { type: "mark.add" as const, mark };
  const cid1 = client.send(add);
  sockets[0].receive({ t: "op", seq: 1, actor: "a", cid: cid1, op: add });
  const update = { type: "mark.update" as const, id: mark.id, data: { ...mark.data, text: "changed" } };
  const cid2 = client.send(update);
  sockets[0].receive({ t: "op", seq: 2, actor: "a", cid: cid2, op: update });
  client.undo();
  const inverse = sockets[0].sent.at(-1)!;
  sockets[0].receive({ t: "op", seq: 3, actor: "a", cid: inverse.cid, op: inverse.op });
  client.undo();
  expect(sockets[0].sent.at(-1)).toMatchObject({ op: { type: "mark.delete", id: mark.id }, expect: 3 });
  client.close();
});

it("renews the lock every 30 seconds while held", async () => {
  const { client, sockets, welcome, events } = setup();
  welcome();
  const result = client.requestLock("mesh");
  expect(sockets[0].sent).toEqual([{ t: "lock.request", kind: "mesh" }]);
  sockets[0].receive({ t: "lock.granted", kind: "mesh", token: "lease" });
  expect(await result).toEqual({ token: "lease" });
  sockets[0].receive({ t: "lock", by: you, kind: "mesh" });
  expect(events.onLock).toHaveBeenCalledWith(you, "mesh");
  vi.advanceTimersByTime(29999);
  expect(sockets[0].sent).toHaveLength(1);
  vi.advanceTimersByTime(30001);
  expect(sockets[0].sent.slice(1)).toEqual([
    { t: "lock.renew", token: "lease" }, { t: "lock.renew", token: "lease" },
  ]);
  sockets[0].receive({ t: "lock", by: null, kind: null });
  vi.advanceTimersByTime(30000);
  expect(sockets[0].sent).toHaveLength(3);
  client.close();
});

it("reports who denied a lock and unblocks a pending request on disconnect", async () => {
  const { client, sockets, welcome } = setup();
  expect(await client.requestLock("texture")).toEqual({ offline: true });
  welcome();
  const peer: Peer = { ...you, conn: "b", name: "B" };
  const denied = client.requestLock("texture");
  sockets[0].receive({ t: "lock.denied", by: peer });
  expect(await denied).toEqual({ by: peer });
  const pending = client.requestLock("mesh");
  sockets[0].disconnect();
  expect(await pending).toEqual({ offline: true });
  client.close();
});

it("releases its token and forwards a snapshot", async () => {
  const { client, sockets, welcome, events } = setup();
  welcome();
  const result = client.requestLock("texture");
  sockets[0].receive({ t: "lock.granted", kind: "texture", token: "lease" });
  expect(await result).toEqual({ token: "lease" });
  client.releaseLock("lease");
  expect(sockets[0].sent.at(-1)).toEqual({ t: "lock.release", token: "lease" });
  vi.advanceTimersByTime(30000);
  expect(sockets[0].sent).toHaveLength(2);
  sockets[0].receive({ t: "snapshot", version: 2, saved_at: "stamp", by: null });
  expect(events.onSnapshot).toHaveBeenCalledWith(2, "stamp", null);
  client.close();
});
