import { uuid4 } from "@/shared/lib/uuid4";
import { appPath } from "@/shared/lib/basepath";
import { json } from "@/shared/api/client";
import { tx } from "@/shared/i18n/locale";
import { applyOp, inverseOf, type ActiveModel, type ChatMessage, type ClientMessage, type DicomSyncState, type LockKind, type MarkState, type Op, type Peer, type PlanItem, type PlanPhase, type PlanStatus, type Rejection, type RtcPeerState, type RtcRelayKind, type RtcSignalKind, type ServerMessage, type StudioCamera } from "@/features/collab/collab-protocol";

export const OFFLINE_QUEUE_MS = 60000;
export type CollabStatus = "connecting" | "live" | "offline" | "closed";
export type CloseReason = "revoked" | "not_found" | "full" | "unauthorized";
export type CollabEvents = {
  onWelcome(you: Peer, marks: MarkState[], seq: number, filesVersion?: number): void;
  onOp(op: Op, seq: number, actor: string | null, own: boolean): void;
  onPeers(peers: Peer[]): void;
  onCursor(conn: string, p: [number, number, number] | null): void;
  onRole(role: "viewer" | "editor"): void;
  onStatus(status: CollabStatus): void;
  onClosed(reason: CloseReason): void;
  onNotice(message: string): void;
  onRejected(cid: string, reason: Rejection): void;
  onLock(by: Peer | null, kind: LockKind | null): void;
  onSnapshot(version: number, savedAt: string, by: string | null): void;
  onChatHistory?(messages: ChatMessage[]): void;
  onChat?(message: ChatMessage): void;
  onPlanHistory?(items: PlanItem[]): void;
  onPlanAdd?(item: PlanItem): void;
  onPlanUpdate?(item: PlanItem): void;
  onPlanDelete?(id: number): void;
  onModelSwitch?(model: ActiveModel, by: string): void;
  onActiveModel?(model: ActiveModel | null): void;
  onRtcPeers?(peers: Record<string, RtcPeerState>): void;
  onRtcSignal?(from: string, kind: RtcSignalKind, payload: Record<string, unknown> | null): void;
  onRtcRelay?(from: string, kind: RtcRelayKind, data: string, sr?: number): void;
  onRtcHands?(hands: string[], info?: { by?: string; conn?: string; raised?: boolean }): void;
  onRtcMuteAll?(by: string, from: string): void;
  onCameraSync?(camera: StudioCamera, by: string): void;
  onDicomSync?(state: DicomSyncState, by?: string): void;
};
const SAFE_WSS_RE = /^wss:\/\/[a-z0-9-]+(?:\.[a-z0-9-]+)+(:\d+)?$/i;

function isLocalHost(host: string): boolean {
  const h = host.split(":")[0].toLowerCase();
  return h === "localhost" || h === "127.0.0.1" || h === "[::1]" || h === "test";
}

export async function resolveRuntimeWsOrigin(loc: Pick<Location, "protocol" | "host"> = window.location): Promise<string | null> {
  if (isLocalHost(loc.host)) return null;
  for (const endpoint of [appPath("/api/v1/tunnel"), appPath("/tunnel.json")]) {
    try {
      const ctrl = new AbortController();
      const timer = setTimeout(() => ctrl.abort(), 2500);
      const res = await fetch(`${endpoint}?_t=${Date.now()}`, {
        cache: "no-store",
        credentials: "omit",
        signal: ctrl.signal,
      }).finally(() => clearTimeout(timer));
      if (res.ok) {
        const data = (await res.json()) as { ws_origin?: unknown; ws?: unknown };
        const candidate = String(data.ws_origin || data.ws || "").trim().replace(/\/+$/, "");
        if (SAFE_WSS_RE.test(candidate)) return candidate;
      }
    } catch {
      /* fall through to next discovery source */
    }
  }
  const envWs = (import.meta.env.VITE_WS_ORIGIN as string | undefined)?.trim().replace(/\/+$/, "");
  if (envWs && SAFE_WSS_RE.test(envWs)) return envWs;
  return null;
}

export function liveUrl(jobId: string, loc: Pick<Location, "protocol" | "host"> = window.location): string {
  const wsOrigin = (import.meta.env.VITE_WS_ORIGIN as string | undefined)?.trim().replace(/\/+$/, "");
  const path = `/api/v1/canvases/${encodeURIComponent(jobId)}/live`;
  if (wsOrigin) return `${wsOrigin}${path}`;
  return `${loc.protocol === "https:" ? "wss" : "ws"}://${loc.host}${appPath(path)}`;
}
type Pending = { message: Extract<ClientMessage, { t: "op" }>; at: number; undo: boolean; sent: boolean };
type LockResult = { token: string } | { by: Peer } | { offline: true };
type LockRequest = { kind: LockKind; resolve: (result: LockResult) => void; timer: ReturnType<typeof setTimeout> };
const LOCK_RENEW_MS = 30000;
const LOCK_REQUEST_MS = 10000;
type Options = { socket?: (url: string) => WebSocket; now?: () => number; queueMs?: number; backoffMs?: number[] };
export class CollabClient {
  private ws: WebSocket | null = null;
  private status: CollabStatus = "closed";
  private stopped = false;
  private timer: ReturnType<typeof setTimeout> | null = null;
  private attempt = 0;
  private state = new Map<string, MarkState>();
  private pending = new Map<string, Pending>();
  private history: { op: Op; expect: number }[] = [];
  private you: Peer | null = null;
  private lastCursor = -Infinity;
  private seq = 0;
  private lockRequest: LockRequest | null = null;
  private lockToken: string | null = null;
  private lockTimer: ReturnType<typeof setInterval> | null = null;
  private socket: (url: string) => WebSocket;
  private hasCustomSocket: boolean;
  private now: () => number;
  private queueMs: number;
  private backoffMs: number[];
  constructor(private url: string, private events: CollabEvents, options: Options = {}) {
    this.hasCustomSocket = Boolean(options.socket);
    this.socket = options.socket ?? ((url) => new WebSocket(url));
    this.now = options.now ?? Date.now;
    this.queueMs = options.queueMs ?? OFFLINE_QUEUE_MS;
    this.backoffMs = options.backoffMs?.length ? options.backoffMs : [500, 1000, 2000, 5000, 10000];
  }
  private setStatus(status: CollabStatus) { this.status = status; this.events.onStatus(status); }
  connect(): void {
    if (this.ws || this.timer) return;
    this.stopped = false;
    this.setStatus("connecting");
    this.open();
  }
  private crossOriginJobId(targetUrl: string): string | null {
    try {
      const target = new URL(targetUrl);
      if (target.host === window.location.host) return null;
      const match = target.pathname.match(/^\/api\/v1\/canvases\/([^/]+)\/live$/);
      return match ? decodeURIComponent(match[1]) : null;
    } catch {
      return null;
    }
  }
  private async resolveTargetUrl(): Promise<string> {
    // Only perform dynamic tunnel discovery when using default browser-created WebSocket on non-localhost.
    if (this.hasCustomSocket) return this.url;
    try {
      const parsed = new URL(this.url);
      if (isLocalHost(parsed.host) || isLocalHost(window.location.host)) return this.url;
      const dynamicOrigin = await resolveRuntimeWsOrigin();
      if (dynamicOrigin) return `${dynamicOrigin}${parsed.pathname}${parsed.search}`;
    } catch {
      /* keep original url */
    }
    return this.url;
  }
  private attachSocket(ws: WebSocket, authTicket: string | null): void {
    this.ws = ws;
    if (authTicket) {
      ws.onopen = () => {
        if (this.ws !== ws || this.stopped) return;
        try { ws.send(JSON.stringify({ t: "auth", ticket: authTicket })); }
        catch { ws.close(); }
      };
    }
    ws.onmessage = (event) => {
      if (this.ws !== ws || this.stopped) return;
      let message: ServerMessage;
      try { message = JSON.parse(event.data); } catch { return; }
      this.receive(message);
    };
    ws.onclose = (event) => { if (this.ws === ws && !this.stopped) this.disconnected(event.code); };
    ws.onerror = () => { ws.close(); };
  }
  private open(): void {
    if (this.stopped) return;
    if (this.hasCustomSocket) {
      const crossJobId = this.crossOriginJobId(this.url);
      if (!crossJobId) {
        let ws: WebSocket;
        try { ws = this.socket(this.url); } catch { this.disconnected(1006); return; }
        this.attachSocket(ws, null);
        return;
      }
    }
    void this.resolveTargetUrl().then((targetUrl) => {
      if (this.stopped) return;
      const crossJobId = this.crossOriginJobId(targetUrl);
      if (crossJobId) {
        void json<{ ticket: string }>("/api/auth/ws-ticket", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ job_id: crossJobId }),
        })
          .then(({ ticket }) => {
            if (this.stopped) return;
            let ws: WebSocket;
            try { ws = this.socket(targetUrl); } catch { this.disconnected(1006); return; }
            this.attachSocket(ws, ticket);
          })
          .catch(() => {
            if (!this.stopped) this.disconnected(1006);
          });
        return;
      }
      let ws: WebSocket;
      try { ws = this.socket(targetUrl); } catch { this.disconnected(1006); return; }
      this.attachSocket(ws, null);
    });
  }
  private disconnected(code: number): void {
    this.ws = null;
    this.finishLockRequest({ offline: true });
    this.clearLock();
    for (const item of this.pending.values()) item.sent = false;
    const reasons: Record<number, CloseReason> = { 4403: "revoked", 4404: "not_found", 4429: "full", 4401: "unauthorized" };
    if (reasons[code]) {
      this.stopped = true; this.pending.clear(); this.setStatus("closed"); this.events.onClosed(reasons[code]); return;
    }
    this.setStatus("offline");
    const delay = this.backoffMs[Math.min(this.attempt++, this.backoffMs.length - 1)];
    this.timer = setTimeout(() => { this.timer = null; this.open(); }, delay);
  }
  private receive(message: ServerMessage): void {
    switch (message.t) {
      case "welcome": {
        this.you = message.you; this.seq = message.seq;
        this.state = new Map(message.marks.map((mark) => [mark.id, mark]));
        this.attempt = 0; this.setStatus("live");
        this.events.onWelcome(message.you, this.marks(), message.seq, message.files_version);
        this.events.onPeers(message.peers);
        if (message.chat) this.events.onChatHistory?.(message.chat);
        if (message.plan) this.events.onPlanHistory?.(message.plan);
        if (message.active_model !== undefined) this.events.onActiveModel?.(message.active_model);
        if (message.dicom_state) this.events.onDicomSync?.(message.dicom_state);
        if (message.rtc_peers) this.events.onRtcPeers?.(message.rtc_peers);
        if (message.rtc_hands) this.events.onRtcHands?.(message.rtc_hands);
        let dropped = false;
        for (const [cid, item] of this.pending) {
          if (this.now() - item.at > this.queueMs) { this.pending.delete(cid); dropped = true; }
          else if (!item.sent) this.transmit(item);
        }
        if (dropped) this.events.onNotice(tx("Some offline changes could not be saved.", "Một số thao tác khi mất kết nối không được lưu."));
        break;
      }
      case "op": {
        if (message.seq <= this.seq) break;
        const before = message.op.type === "marks.reset" ? undefined : this.state.get(message.op.type === "mark.add" ? message.op.mark.id : message.op.id);
        const pending = this.pending.get(message.cid);
        const own = message.actor === this.you?.conn;
        this.state = applyOp(this.state, message.op, message.seq, message.actor);
        this.seq = message.seq;
        if (own) {
          this.pending.delete(message.cid);
          if (!pending?.undo && message.op.type !== "marks.reset") this.history.push(inverseOf(message.op, before, message.seq));
          else if (pending?.undo && message.op.type !== "marks.reset") {
            // My successful inverse advances the mark too. Rebase the next
            // inverse for this mark; another actor's edit is never rebased.
            const id = message.op.type === "mark.add" ? message.op.mark.id : message.op.id;
            for (let i = this.history.length - 1; i >= 0; i--) {
              const entry = this.history[i];
              if (entry.op.type !== "marks.reset" && (entry.op.type === "mark.add" ? entry.op.mark.id : entry.op.id) === id) {
                if (entry.expect >= 0) entry.expect = message.seq;
                break;
              }
            }
          }
        }
        if (message.op.type === "marks.reset") this.history = [];
        this.events.onOp(message.op, message.seq, message.actor, own);
        break;
      }
      case "nack": {
        if (message.cid === "") {
          this.finishLockRequest({ offline: true });
          break;
        }
        const item = this.pending.get(message.cid);
        this.pending.delete(message.cid);
        if (item?.undo) {
          if (message.reason === "stale") this.events.onNotice(tx("Could not undo because another user modified this mark.", "Không hoàn tác được vì người khác đã thay đổi đánh dấu này."));
        } else this.events.onRejected(message.cid, message.reason);
        break;
      }
      case "presence": this.events.onPeers(message.peers); break;
      case "cursor": this.events.onCursor(message.conn, message.p); break;
      case "role":
        if (this.you) this.you.role = message.role;
        if (message.role === "viewer") {
          if (this.lockToken) this.releaseLock(this.lockToken);
          this.finishLockRequest({ offline: true });
        }
        this.events.onRole(message.role);
        break;
      case "lock.granted":
        if (this.lockRequest?.kind !== message.kind) {
          this.sendControl({ t: "lock.release", token: message.token });
          break;
        }
        this.clearLock();
        this.lockToken = message.token;
        this.lockTimer = setInterval(() => {
          this.sendControl({ t: "lock.renew", token: message.token });
        }, LOCK_RENEW_MS);
        this.finishLockRequest({ token: message.token });
        break;
      case "lock.denied":
        this.finishLockRequest({ by: message.by });
        break;
      case "lock":
        if (!message.by || message.by.conn !== this.you?.conn) this.clearLock();
        this.events.onLock(message.by, message.kind);
        break;
      case "snapshot":
        this.events.onSnapshot(message.version, message.saved_at, message.by);
        break;
      case "chat.msg":
        this.events.onChat?.(message.msg);
        break;
      case "plan.add":
        this.events.onPlanAdd?.(message.item);
        break;
      case "plan.update":
        this.events.onPlanUpdate?.(message.item);
        break;
      case "plan.delete":
        this.events.onPlanDelete?.(message.id);
        break;
      case "model.switch":
        this.events.onModelSwitch?.({ job_id: message.job_id, title: message.title }, message.by);
        break;
      case "rtc.peers":
        this.events.onRtcPeers?.(message.peers);
        break;
      case "rtc.signal":
        this.events.onRtcSignal?.(message.from, message.kind, message.payload);
        break;
      case "rtc.relay":
        this.events.onRtcRelay?.(message.from, message.kind, message.data, message.sr);
        break;
      case "rtc.hands":
        this.events.onRtcHands?.(message.hands, { by: message.by, conn: message.conn, raised: message.raised });
        break;
      case "rtc.mute_all":
        this.events.onRtcMuteAll?.(message.by, message.from);
        break;
      case "camera.sync":
        this.events.onCameraSync?.(message.camera, message.by);
        break;
      case "dicom.sync":
        this.events.onDicomSync?.(message.state, message.by);
        break;
    }
  }
  private sendControl(message: ClientMessage): boolean {
    const ws = this.ws;
    if (this.status !== "live" || ws?.readyState !== 1) return false;
    try { ws.send(JSON.stringify(message)); return true; }
    catch { ws.close(); return false; }
  }
  private finishLockRequest(result: LockResult): void {
    const pending = this.lockRequest;
    if (!pending) return;
    clearTimeout(pending.timer);
    this.lockRequest = null;
    pending.resolve(result);
  }
  private clearLock(): void {
    if (this.lockTimer !== null) clearInterval(this.lockTimer);
    this.lockTimer = null;
    this.lockToken = null;
  }
  requestLock(kind: LockKind): Promise<LockResult> {
    if (this.status !== "live" || this.lockRequest || this.lockToken || this.you?.role === "viewer") {
      return Promise.resolve({ offline: true });
    }
    return new Promise(resolve => {
      const timer = setTimeout(() => {
        this.finishLockRequest({ offline: true });
        this.ws?.close();
      }, LOCK_REQUEST_MS);
      this.lockRequest = { kind, resolve, timer };
      if (!this.sendControl({ t: "lock.request", kind })) this.finishLockRequest({ offline: true });
    });
  }
  releaseLock(token: string): void {
    if (this.lockToken !== token) return;
    this.clearLock();
    this.sendControl({ t: "lock.release", token });
  }
  private transmit(item: Pending): void {
    if (this.status !== "live" || this.ws?.readyState !== 1) return;
    try { this.ws.send(JSON.stringify(item.message)); item.sent = true; }
    catch { this.ws.close(); }
  }
  private enqueue(op: Op, undo: boolean, expect?: number): string {
    const cid = uuid4();
    const item: Pending = { message: { t: "op", cid, op, ...(expect !== undefined ? { expect } : {}) }, at: this.now(), undo, sent: false };
    if (!this.stopped) { this.pending.set(cid, item); this.transmit(item); }
    return cid;
  }
  send(op: Op): string { return this.enqueue(op, false); }
  cursor(p: [number, number, number] | null): void {
    if (this.status !== "live" || this.ws?.readyState !== 1 || this.now() - this.lastCursor < 50) return;
    this.lastCursor = this.now(); this.ws.send(JSON.stringify({ t: "cursor", p }));
  }
  sendChat(text: string): boolean {
    const clean = text.trim().slice(0, 800);
    if (!clean) return false;
    return this.sendControl({ t: "chat.send", text: clean });
  }
  sendRtcState(active: boolean, audio: boolean, video: boolean): boolean {
    return this.sendControl({ t: "rtc.state", active, audio, video });
  }
  sendRtcSignal(to: string, kind: RtcSignalKind, payload: Record<string, unknown> | null): boolean {
    return this.sendControl({ t: "rtc.signal", to, kind, payload });
  }
  sendRtcRelay(to: string, kind: RtcRelayKind, data: string, sr?: number): boolean {
    return this.sendControl({ t: "rtc.relay", to, kind, data, ...(sr ? { sr } : {}) });
  }
  sendRtcHand(raised: boolean): boolean {
    return this.sendControl({ t: "rtc.hand", raised });
  }
  sendMuteAll(): boolean {
    return this.sendControl({ t: "rtc.mute_all" });
  }
  sendCameraSync(camera: StudioCamera): boolean {
    return this.sendControl({ t: "camera.sync", camera });
  }
  sendDicomSync(state: DicomSyncState): boolean {
    return this.sendControl({ t: "dicom.sync", state });
  }
  sendPlanAdd(phase: PlanPhase, text: string, modelLabel?: string | null, status?: PlanStatus): boolean {
    const clean = text.trim().slice(0, 500);
    if (!clean) return false;
    return this.sendControl({ t: "plan.add", phase, text: clean, model_label: modelLabel ?? null, status });
  }
  sendPlanUpdate(id: number, patch: { phase?: PlanPhase; text?: string; status?: PlanStatus }): boolean {
    return this.sendControl({ t: "plan.update", id, ...patch });
  }
  sendPlanDelete(id: number): boolean {
    return this.sendControl({ t: "plan.delete", id });
  }
  sendModelSwitch(jobId: string, title?: string): boolean {
    return this.sendControl({ t: "model.switch", job_id: jobId, title });
  }
  undo(): boolean {
    if (Array.from(this.pending.values()).some(item => item.undo)) return false;
    const inverse = this.history.pop();
    if (!inverse || this.stopped) return false;
    this.enqueue(inverse.op, true, inverse.expect); return true;
  }
  marks(): MarkState[] { return Array.from(this.state.values()); }
  close(): void {
    this.stopped = true;
    if (this.lockToken) this.releaseLock(this.lockToken);
    this.finishLockRequest({ offline: true });
    if (this.timer) clearTimeout(this.timer);
    this.timer = null;
    const ws = this.ws; this.ws = null; ws?.close();
    this.pending.clear(); this.history = []; this.setStatus("closed");
  }
}
