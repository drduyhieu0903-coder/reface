import { reconstructionKeys } from "@/features/reconstruction";
import { studioKeys } from "@/features/studio/keys";
import { useCallback, useEffect, useMemo, useRef, useState, type CSSProperties } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { History, Layers, Loader2, Maximize2, Minimize2, MoreHorizontal, Undo2 } from "lucide-react";
import { ApiError, json, request, requestDirect } from "@/shared/api/client";
import { canvasesPath, isCanvasEditReason, listCanvasVersions, restoreCanvasVersion, type CanvasEditReason, type SharedCanvas } from "@/features/studio/api";
import { jobsPath } from "@/shared/api/jobs";
import { type CanvasRole, type Job } from "@/shared/api/types";
import { CollabClient, liveUrl, type ActiveModel, type ChatMessage, type CloseReason, type CollabStatus, type DicomSyncState, type DicomViewMode, type PlanItem, type RtcPeerState } from "@/features/collab";
import { STUDIO_MESSAGES, type LockKind, type Op, type Peer, type StudioCamera } from "@/features/collab";
import { CanvasPresence } from "@/features/studio/canvas-presence";
import { DicomMprPanel, computeThreeSlotStyle, type DicomSliceMessage } from "@/features/studio/dicom-mpr-panel";
import { StudioMeet, type IncomingRtcRelay, type IncomingRtcSignal, type SwitchableModel } from "@/features/studio/studio-meet";
import { VersionHistory } from "@/features/studio/version-history";
import { Button } from "@/shared/ui/button";
import { Dialog, DialogContent, DialogTitle, DialogTrigger } from "@/shared/ui/dialog";
import { ErrorMessage, Loading } from "@/shared/components/common";
import { getLocale, tx, useLocale } from "@/shared/i18n/locale";
import { getTheme, setTheme, useTheme } from "@/shared/theme/theme";

/** Height used by the original Studio renderer. */
export const STUDIO_HEIGHT = 780;
// A same-origin frame lets html2canvas clone the document for exports. The
// HTML comes from the vendored template with mesh and texture data encoded.
const SANDBOX = "allow-scripts allow-same-origin allow-downloads allow-modals allow-popups";
const CAMERA_TIMEOUT_MS = 350;

type StudioSaveResult = { version: number; saved_at: string };
type LockState = { by: Peer | null; kind: LockKind | null };
type Lease = { token: string; reason: CanvasEditReason };

export const studioPath = (jobId: string) => `${jobsPath}/${encodeURIComponent(jobId)}/studio`;

async function loadStudio(jobId: string, signal: AbortSignal) {
  const path = `${studioPath(jobId)}?source=auto&height=${STUDIO_HEIGHT}`;
  let response = await requestDirect(path, { signal });
  let html = await response.text();
  if (html.includes("<title>Serveo - Warning</title>")) {
    response = await request(path, { signal });
    html = await response.text();
  }
  const header = response.headers.get("X-Canvas-Files-Version");
  return {
    html,
    saved: response.headers.get("X-Studio-Source") === "saved",
    filesVersion: header === null ? null : Number(header),
  };
}

function isCamera(value: unknown): value is StudioCamera {
  if (typeof value !== "object" || value === null) return false;
  const camera = value as Partial<StudioCamera>;
  const isVector = (vector: unknown) =>
    Array.isArray(vector) && vector.length === 3 && vector.every(Number.isFinite);
  return isVector(camera.position) && isVector(camera.target) &&
    typeof camera.zoom === "number" && Number.isFinite(camera.zoom) && camera.zoom > 0;
}

export function StudioViewer({ jobId, role, onClosed }: {
  jobId: string; role: CanvasRole; onClosed?: (reason: CloseReason) => void;
}) {
  const { locale, t } = useLocale();
  const { theme } = useTheme();
  const client = useQueryClient();
  const [effectiveRole, setEffectiveRole] = useState(role);
  const [status, setStatus] = useState<CollabStatus>("connecting");
  const [peers, setPeers] = useState<Peer[]>([]);
  const [you, setYou] = useState<string | null>(null);
  const [lockState, setLockState] = useState<LockState>({ by: null, kind: null });
  const [notice, setNotice] = useState("");
  const [closedMessage, setClosedMessage] = useState("");
  const [frameLoad, setFrameLoad] = useState(0);
  const [locallySaved, setLocallySaved] = useState(false);
  const [saveError, setSaveError] = useState("");
  const [undoError, setUndoError] = useState("");
  const [chatMessages, setChatMessages] = useState<ChatMessage[]>([]);
  const [planItems, setPlanItems] = useState<PlanItem[]>([]);
  const [activeModel, setActiveModel] = useState<ActiveModel | null>(null);
  const [remoteDicomState, setRemoteDicomState] = useState<DicomSyncState | null>(null);
  const [dicomLayout, setDicomLayout] = useState<{ active: boolean; viewMode: DicomViewMode; useMeshStudio: boolean }>({ active: false, viewMode: "2x2", useMeshStudio: false });
  const [requestedDicomMode, setRequestedDicomMode] = useState<{ seq: number; mode: DicomViewMode } | null>(null);
  const dicomModeSeqRef = useRef(0);
  const latestDicomSliceRef = useRef<DicomSliceMessage | null>(null);
  const [rtcPeers, setRtcPeers] = useState<Record<string, RtcPeerState>>({});
  const rtcSignalBusRef = useRef<((sig: IncomingRtcSignal) => void) | null>(null);
  const rtcRelayBusRef = useRef<((pkt: IncomingRtcRelay) => void) | null>(null);
  const [raisedHands, setRaisedHands] = useState<string[]>([]);
  const [muteAllEvent, setMuteAllEvent] = useState<{ seq: number; by: string } | null>(null);
  const [followCamera, setFollowCamera] = useState(role === "viewer");
  const followCameraRef = useRef(followCamera);
  followCameraRef.current = followCamera;
  const syncingCameraRef = useRef(false);
  const muteAllSeqRef = useRef(0);
  const rtcSeqRef = useRef(0);
  // Focus mode (phones): the frame covers the screen; asked for by the Studio's own
  // "Toàn màn hình" button, since iPhone Safari cannot make the frame fullscreen.
  const [focused, setFocused] = useState(false);
  const focusedRef = useRef(false);
  const shell = useRef<HTMLDivElement>(null);
  const frame = useRef<HTMLIFrameElement>(null);
  const room = useRef({
    connection: null as CollabClient | null, status: "connecting" as CollabStatus, role,
    you: null as string | null, peers: [] as Peer[], lock: { by: null, kind: null } as LockState,
  });
  const cursors = useRef(new Map<string, [number, number, number] | null>());
  const optimistic = useRef<string[]>([]);
  const lease = useRef<Lease | null>(null);
  const askingForLock = useRef(false);
  const saving = useRef<AbortController | null>(null);
  const noticeTimer = useRef<ReturnType<typeof setTimeout> | null>(null);
  const frameState = useRef({
    ready: false, refreshing: false, camera: null as StudioCamera | null,
    timer: null as ReturnType<typeof setTimeout> | null,
    filesVersion: null as number | null,
  });
  const latestSnapshot = useRef(-1);
  const closedRef = useRef(onClosed);
  closedRef.current = onClosed;

  const displayJobId = activeModel?.job_id || jobId;
  const isAlternateModel = displayJobId !== jobId;

  const page = useQuery({
    queryKey: studioKeys.page(displayJobId, frameLoad),
    queryFn: ({ signal }) => loadStudio(displayJobId, signal),
    staleTime: Infinity,
    gcTime: 10 * 60_000,
    refetchOnWindowFocus: false,
    placeholderData: (prev) => prev,
  });
  const ownJobs = useQuery({
    queryKey: reconstructionKeys.jobs,
    queryFn: ({ signal }) => json<{ items: Job[] }>(jobsPath, { signal }),
    enabled: status === "live" && effectiveRole !== "viewer",
    staleTime: 30_000,
  });
  const sharedJobs = useQuery({
    queryKey: studioKeys.shared,
    queryFn: ({ signal }) => json<{ items: SharedCanvas[] }>(`${canvasesPath}/shared-with-me`, { signal }),
    enabled: status === "live" && effectiveRole !== "viewer",
    staleTime: 30_000,
  });
  const availableModels = useMemo<SwitchableModel[]>(() => {
    const byId = new Map<string, SwitchableModel>();
    const ownItems = Array.isArray(ownJobs.data?.items) ? ownJobs.data.items : [];
    ownItems
      .filter((j) => j.status === "succeeded")
      .forEach((j) => {
        byId.set(j.id, {
          id: j.id,
          title: (j.project_name || j.input_filename || j.id).trim(),
          subtitle: /\.(stl|ply|obj)$/i.test(j.input_filename || "")
            ? tx("3D Model (CBCT / IOS / Scan)", "Mô hình 3D (CBCT / IOS / Scan)")
            : tx("3D Face Reconstruction", "Tái tạo 3D khuôn mặt"),
        });
      });
    const sharedItems = Array.isArray(sharedJobs.data?.items) ? sharedJobs.data.items : [];
    sharedItems.forEach((s) => {
      if (!byId.has(s.id)) {
        byId.set(s.id, {
          id: s.id,
          title: (s.project_name || s.id).trim(),
          subtitle: s.owner_name ? tx(`Shared by ${s.owner_name}`, `Chia sẻ bởi ${s.owner_name}`) : tx("Shared model", "Mô hình được chia sẻ"),
        });
      }
    });
    return Array.from(byId.values());
  }, [ownJobs.data, sharedJobs.data, locale]);
  const primaryModelTitle = useMemo(
    () => availableModels.find((m) => m.id === jobId)?.title || tx("Primary case", "Ca chính"),
    [availableModels, jobId, locale],
  );
  const versions = useQuery({
    queryKey: studioKeys.versions(jobId),
    queryFn: ({ signal }) => listCanvasVersions(jobId, signal),
    enabled: status === "live" && effectiveRole !== "viewer",
  });

  function post(type: string, fields: object = {}) {
    frame.current?.contentWindow?.postMessage({ type, ...fields }, "*");
  }
  function postLock() {
    const current = room.current;
    const offline = current.status !== "live";
    const by = offline || current.lock.by?.conn === current.you ? null : current.lock.by;
    post(STUDIO_MESSAGES.LOCK, { by, kind: by ? current.lock.kind : null, offline });
  }
  function renderCursors() {
    post(STUDIO_MESSAGES.CURSORS, { peers: room.current.peers.filter(peer => peer.conn !== room.current.you)
      .map(peer => ({ ...peer, p: cursors.current.get(peer.conn) ?? null })) });
  }
  function loadNextFrame(camera: StudioCamera | null) {
    const current = frameState.current;
    if (current.timer !== null) clearTimeout(current.timer);
    current.timer = null;
    current.ready = false;
    if (camera) current.camera = camera;
    setLocallySaved(false);
    setFrameLoad(value => value + 1);
  }
  function reloadLatest() {
    const current = frameState.current;
    current.refreshing = true;
    if (current.timer !== null) return;
    if (current.ready && frame.current?.contentWindow) {
      current.timer = setTimeout(() => loadNextFrame(null), CAMERA_TIMEOUT_MS);
      post(STUDIO_MESSAGES.CAMERA_GET);
    } else loadNextFrame(null);
  }
  function updateVersionLists() {
    void client.invalidateQueries({ queryKey: studioKeys.versions(jobId) });
    void client.invalidateQueries({ queryKey: studioKeys.audit(jobId) });
    void client.invalidateQueries({ queryKey: reconstructionKeys.files(jobId) });
  }
  function applySnapshot(version: number, by: string | null) {
    if (version <= latestSnapshot.current) return;
    latestSnapshot.current = version;
    updateVersionLists();
    if (by !== null && by === room.current.you) setLocallySaved(true);
    else reloadLatest();
  }

  function connectLive() {
    const current = room.current;
    const connection = new CollabClient(liveUrl(jobId), {
      onWelcome: (me, marks, _seq, filesVersion) => {
        const reconnected = current.you !== null;
        current.you = me.conn;
        current.role = me.role;
        setYou(me.conn);
        setEffectiveRole(me.role);
        optimistic.current = [];
        post(STUDIO_MESSAGES.MODE, { role: me.role, live: true });
        post(STUDIO_MESSAGES.RESET, { marks });
        postLock();
        if (reconnected || (filesVersion !== undefined && filesVersion !== frameState.current.filesVersion)) {
          reloadLatest();
          updateVersionLists();
        }
      },
      onOp: (op, _seq, _actor, own) => {
        const index = own ? optimistic.current.indexOf(JSON.stringify(op)) : -1;
        if (index >= 0) optimistic.current.splice(index, 1);
        else post(STUDIO_MESSAGES.APPLY, { op });
      },
      onPeers: items => {
        current.peers = items;
        setPeers(items);
        const present = new Set(items.map(peer => peer.conn));
        for (const conn of cursors.current.keys()) if (!present.has(conn)) cursors.current.delete(conn);
        renderCursors();
      },
      onCursor: (conn, p) => { cursors.current.set(conn, p); renderCursors(); },
      onRole: next => {
        current.role = next;
        setEffectiveRole(next);
        post(STUDIO_MESSAGES.MODE, { role: next, live: true });
        void client.invalidateQueries({ queryKey: studioKeys.canvas(jobId) });
      },
      onStatus: next => {
        current.status = next;
        setStatus(next);
        if (next !== "live") {
          lease.current = null;
          current.lock = { by: null, kind: null };
          setLockState(current.lock);
        }
        postLock();
      },
      onClosed: reason => {
        if (reason === "full") setClosedMessage(tx("Canvas is full. Please try again later.", "Canvas đang đầy. Vui lòng thử lại sau."));
        closedRef.current?.(reason);
      },
      onNotice: message => {
        setNotice(message);
        if (noticeTimer.current !== null) clearTimeout(noticeTimer.current);
        noticeTimer.current = setTimeout(() => setNotice(""), 6000);
      },
      onRejected: () => {
        optimistic.current = [];
        post(STUDIO_MESSAGES.RESET, { marks: connection.marks() });
      },
      onLock: (by, kind) => {
        current.lock = { by, kind };
        setLockState(current.lock);
        postLock();
        if (lease.current && by?.conn !== current.you && saving.current === null) {
          lease.current = null;
          reloadLatest();
        }
      },
      onSnapshot: (version, _savedAt, by) => applySnapshot(version, by),
      onChatHistory: (items) => setChatMessages(items),
      onChat: (msg) => setChatMessages((prev) => (prev.some((m) => m.id === msg.id) ? prev : [...prev.slice(-199), msg])),
      onPlanHistory: (items) => setPlanItems(items),
      onPlanAdd: (item) => setPlanItems((prev) => (prev.some((p) => p.id === item.id) ? prev : [...prev.slice(-199), item])),
      onPlanUpdate: (item) => setPlanItems((prev) => prev.map((p) => (p.id === item.id ? item : p))),
      onPlanDelete: (id) => setPlanItems((prev) => prev.filter((p) => p.id !== id)),
      onActiveModel: (model) => setActiveModel(model && model.job_id !== jobId ? model : null),
      onModelSwitch: (model, by) => {
        setActiveModel(model.job_id === jobId ? null : model);
        setRemoteDicomState(null);
        latestDicomSliceRef.current = null;
        setNotice(tx(`🧊 ${by} switched to model: ${model.title}`, `🧊 ${by} đã chuyển sang mô hình: ${model.title}`));
        if (noticeTimer.current !== null) clearTimeout(noticeTimer.current);
        noticeTimer.current = setTimeout(() => setNotice(""), 4500);
      },
      onDicomSync: (nextState) => setRemoteDicomState(nextState),
      onRtcPeers: (items) => setRtcPeers(items),
      onRtcSignal: (from, kind, payload) => {
        rtcSeqRef.current += 1;
        rtcSignalBusRef.current?.({ seq: rtcSeqRef.current, from, kind, payload });
      },
      onRtcRelay: (from, kind, data, sr) => {
        rtcRelayBusRef.current?.({ from, kind, data, sr });
      },
      onRtcHands: (hands) => setRaisedHands(hands),
      onRtcMuteAll: (by) => {
        muteAllSeqRef.current += 1;
        setMuteAllEvent({ seq: muteAllSeqRef.current, by });
      },
      onCameraSync: (camera, by) => {
        if (!followCameraRef.current || !isCamera(camera)) return;
        post(STUDIO_MESSAGES.CAMERA_SET, { camera });
        setNotice(tx(`👁️ Following ${by}'s 3D view`, `👁️ Đang theo góc nhìn 3D của ${by}`));
        if (noticeTimer.current !== null) clearTimeout(noticeTimer.current);
        noticeTimer.current = setTimeout(() => setNotice(""), 3500);
      },
    });
    current.connection = connection;
    connection.connect();
  }

  function frameLoaded() {
    const current = frameState.current;
    current.ready = true;
    current.refreshing = false;
    current.filesVersion = page.data?.filesVersion ?? null;
    post(STUDIO_MESSAGES.MODE, { role: isAlternateModel ? "viewer" : room.current.role, live: true });
    post(STUDIO_MESSAGES.FOCUS_STATE, { on: focusedRef.current });
    post(STUDIO_MESSAGES.LANG, { lang: getLocale() });
    post(STUDIO_MESSAGES.THEME, { theme: getTheme() });
    if (latestDicomSliceRef.current) {
      post(STUDIO_MESSAGES.DICOM_SLICE, { slice: latestDicomSliceRef.current });
    }
    postLock();
    if (!room.current.connection) connectLive();
    if (current.camera) {
      post(STUDIO_MESSAGES.CAMERA_SET, { camera: current.camera });
      current.camera = null;
    }
    const connection = room.current.connection;
    if (connection && room.current.status === "live" && !isAlternateModel) {
      post(STUDIO_MESSAGES.RESET, { marks: connection.marks() });
    }
    renderCursors();
  }

  async function askForLock(target: Window, kind: LockKind, reason: CanvasEditReason) {
    const current = room.current;
    const connection = current.connection;
    if (!connection || current.status !== "live" || current.role === "viewer" ||
        frameState.current.refreshing || askingForLock.current || lease.current || saving.current) {
      target.postMessage({ type: STUDIO_MESSAGES.LOCK_RESULT, granted: false }, "*");
      return;
    }
    askingForLock.current = true;
    try {
      const result = await connection.requestLock(kind);
      const frameChanged = frame.current?.contentWindow !== target || room.current.connection !== connection;
      const canUseLease = !frameChanged && room.current.status === "live" &&
        frameState.current.ready && !frameState.current.refreshing;
      if ("token" in result && canUseLease) lease.current = { token: result.token, reason };
      else if ("token" in result) connection.releaseLock(result.token);
      if (!frameChanged) target.postMessage({
        type: STUDIO_MESSAGES.LOCK_RESULT, granted: "token" in result && canUseLease,
        ...("by" in result ? { by: result.by } : {}),
      }, "*");
    } finally {
      askingForLock.current = false;
    }
  }

  const save = useMutation({
    mutationFn: async ({ project, lock, signal }: { project: string; lock: Lease; signal: AbortSignal }) => {
      const response = await request(`${studioPath(jobId)}/project`, {
        method: "PUT", body: project, signal,
        headers: { "Content-Type": "application/json", "X-Canvas-Lock": lock.token, "X-Canvas-Reason": lock.reason },
      });
      return response.json() as Promise<StudioSaveResult>;
    },
  });
  function releaseLock() {
    const lock = lease.current;
    lease.current = null;
    if (lock) room.current.connection?.releaseLock(lock.token);
  }
  async function saveProject(project: string, reason: unknown, target: Window) {
    const reply = (ok: boolean, message: string) =>
      target.postMessage({ type: STUDIO_MESSAGES.SAVE_RESULT, ok, message }, "*");
    if (room.current.role === "viewer") {
      reply(false, tx("You have view-only access to this canvas.", "Bạn chỉ có quyền xem canvas này."));
      return;
    }
    const lock = lease.current;
    if (saving.current) return;
    if (!lock || lock.reason !== reason || room.current.status !== "live") {
      reply(false, tx("An edit lock is required before saving.", "Cần giữ khóa chỉnh sửa trước khi lưu."));
      if (lock) releaseLock();
      return;
    }
    const connection = room.current.connection;
    const controller = new AbortController();
    saving.current = controller;
    setSaveError("");
    try {
      const result = await save.mutateAsync({ project, lock, signal: controller.signal });
      if (controller.signal.aborted) return;
      applySnapshot(result.version, room.current.you);
      reply(true, tx("Version saved.", "Đã lưu phiên bản."));
    } catch (error) {
      if (controller.signal.aborted) return;
      if (error instanceof ApiError && error.status === 404) {
        closedRef.current?.("not_found");
        return;
      }
      const message = error instanceof Error ? error.message : String(error);
      setSaveError(message);
      reply(false, message);
      reloadLatest();
    } finally {
      if (lease.current?.token === lock.token) lease.current = null;
      connection?.releaseLock(lock.token);
      if (saving.current === controller) saving.current = null;
    }
  }

  const messageRef = useRef(onMessage);
  messageRef.current = onMessage;
  function onMessage(event: MessageEvent) {
    const target = frame.current?.contentWindow;
    if (!target || event.source !== target || !event.data || typeof event.data !== "object") return;
    const data = event.data;
    const current = room.current;
    switch (data.type) {
      case STUDIO_MESSAGES.OP:
        if (current.role !== "viewer" && current.connection && data.op && typeof data.op === "object") {
          optimistic.current.push(JSON.stringify(data.op));
          current.connection.send(data.op as Op);
        }
        break;
      case STUDIO_MESSAGES.CURSOR: current.connection?.cursor(data.p); break;
      case STUDIO_MESSAGES.UNDO: current.connection?.undo(); break;
      case STUDIO_MESSAGES.LOCK_REQUEST:
        if ((data.kind === "mesh" || data.kind === "texture") && isCanvasEditReason(data.reason)) {
          void askForLock(target, data.kind, data.reason);
        }
        break;
      case STUDIO_MESSAGES.LOCK_RELEASE:
        if (!saving.current) releaseLock();
        break;
      case STUDIO_MESSAGES.CAMERA:
        if (syncingCameraRef.current) {
          syncingCameraRef.current = false;
          if (isCamera(data.camera)) {
            current.connection?.sendCameraSync?.(data.camera);
            setNotice(tx("Synced 3D view for everyone in the room.", "Đã đồng bộ góc nhìn 3D cho cả phòng."));
            if (noticeTimer.current !== null) clearTimeout(noticeTimer.current);
            noticeTimer.current = setTimeout(() => setNotice(""), 3500);
          }
          break;
        }
        if (frameState.current.timer !== null) loadNextFrame(isCamera(data.camera) ? data.camera : null);
        break;
      case STUDIO_MESSAGES.PROJECT:
        if (typeof data.project === "string") void saveProject(data.project, data.reason, target);
        break;
      case STUDIO_MESSAGES.FOCUS: setFocused(data.on === true); break;
      case STUDIO_MESSAGES.THEME:
        if (data.theme === "light" || data.theme === "dark") setTheme(data.theme);
        break;
    }
  }
  useEffect(() => {
    const listen = (event: MessageEvent) => messageRef.current(event);
    window.addEventListener("message", listen);
    return () => {
      window.removeEventListener("message", listen);
      saving.current?.abort();
      room.current.connection?.close();
      room.current.connection = null;
      if (noticeTimer.current !== null) clearTimeout(noticeTimer.current);
      if (frameState.current.timer !== null) clearTimeout(frameState.current.timer);
    };
  }, [jobId]);

  useEffect(() => {
    focusedRef.current = focused;
    post(STUDIO_MESSAGES.FOCUS_STATE, { on: focused });
    if (!focused) {
      if (document.fullscreenElement && document.fullscreenElement === shell.current) {
        void document.exitFullscreen().catch(() => {});
      }
      return;
    }
    // Fullscreen the whole .studio-shell (iframe + StudioMeet overlay) so mic/cam controls,
    // guest video tiles, chat, and livestream QR stay visible above the 3D viewport.
    const element = shell.current;
    if (element && document.fullscreenEnabled && !document.fullscreenElement) {
      void element.requestFullscreen().catch(() => {});
    }
    const leave = (event: KeyboardEvent) => { if (event.key === "Escape") setFocused(false); };
    const fullscreenChange = () => { if (!document.fullscreenElement) setFocused(false); };
    window.addEventListener("keydown", leave);
    document.addEventListener("fullscreenchange", fullscreenChange);
    return () => {
      window.removeEventListener("keydown", leave);
      document.removeEventListener("fullscreenchange", fullscreenChange);
    };
  }, [focused]);

  // Tell the Studio how much of the frame the on-screen keyboard (or the screen edge)
  // hides, so its note field on phones stays just above the keyboard.
  useEffect(() => {
    const viewport = window.visualViewport;
    if (!viewport) return;
    const report = () => {
      const element = frame.current;
      if (!element) return;
      const hidden = element.getBoundingClientRect().bottom - (viewport.offsetTop + viewport.height);
      post(STUDIO_MESSAGES.KEYBOARD, { inset: Math.max(0, Math.round(hidden)) });
    };
    viewport.addEventListener("resize", report);
    viewport.addEventListener("scroll", report);
    window.addEventListener("scroll", report, { passive: true });
    return () => {
      viewport.removeEventListener("resize", report);
      viewport.removeEventListener("scroll", report);
      window.removeEventListener("scroll", report);
    };
  }, []);

  useEffect(() => {
    post(STUDIO_MESSAGES.LANG, { lang: locale });
  }, [locale]);

  useEffect(() => {
    post(STUDIO_MESSAGES.THEME, { theme });
  }, [theme]);

  const handleDicomSlice = useCallback((slice: DicomSliceMessage | null) => {
    latestDicomSliceRef.current = slice;
    frame.current?.contentWindow?.postMessage({ type: STUDIO_MESSAGES.DICOM_SLICE, slice }, "*");
  }, []);

  const handleBroadcastDicom = useCallback((next: DicomSyncState) => {
    room.current.connection?.sendDicomSync?.(next);
  }, []);

  const handlePinDicomToPlan = useCallback((summaryText: string) => {
    room.current.connection?.sendPlanAdd?.("preop", summaryText, activeModel?.title || primaryModelTitle);
  }, [activeModel?.title, primaryModelTitle]);

  const handleDicomLayoutChange = useCallback((info: { active: boolean; viewMode: DicomViewMode; useMeshStudio: boolean }) => {
    setDicomLayout((prev) => (prev.active === info.active && prev.viewMode === info.viewMode && prev.useMeshStudio === info.useMeshStudio ? prev : info));
  }, []);

  const requestDicomViewMode = useCallback((mode: DicomViewMode) => {
    dicomModeSeqRef.current += 1;
    setRequestedDicomMode({ seq: dicomModeSeqRef.current, mode });
  }, []);

  const items = versions.data?.items ?? [];
  const filesVersion = items[0]?.files_version;
  const latestHeavy = items.find(item => item.version === filesVersion);
  const canUndo = latestHeavy?.mine === true && isCanvasEditReason(latestHeavy.reason) &&
    items.some(item => item.version === latestHeavy.version - 1);
  const undo = useMutation({
    mutationFn: (version: number) => restoreCanvasVersion(jobId, version - 1, version),
    onMutate: () => setUndoError(""),
    onSuccess: ({ version }) => applySnapshot(version, null),
    onError: error => {
      if (error instanceof ApiError && error.status === 409) {
        setUndoError(tx("A newer version exists. Use version history instead.", "Đã có thay đổi mới hơn, hãy dùng lịch sử phiên bản."));
        updateVersionLists();
      } else setUndoError(error instanceof Error ? error.message : String(error));
    },
  });
  const otherEditor = lockState.by && lockState.by.conn !== you ? lockState.by : null;
  const connectionNotice = page.isPending
    ? t("Loading 3D model…", "Đang tải mô hình 3D…")
    : status === "connecting"
      ? t("Connecting live room…", "Đang kết nối phòng hội chẩn…")
      : status === "offline"
        ? t("Disconnected — retrying…", "Mất kết nối — đang thử lại")
        : closedMessage;
  const showingSaved = locallySaved || page.data?.saved;
  const [moreOpen, setMoreOpen] = useState(false);
  const [historyOpen, setHistoryOpen] = useState(false);
  const undoDisabled = !canUndo || status !== "live" || !!lockState.by || save.isPending || undo.isPending || page.isPending;
  const undoMesh = () => { if (latestHeavy) undo.mutate(latestHeavy.version); };
  // The frame's height is a CSS variable so narrow screens can size it to the viewport;
  // the Studio page follows the frame's own height.
  const frameHeight = { "--studio-height": `${STUDIO_HEIGHT}px` } as CSSProperties;

  return (
    <div ref={shell} className={focused ? "studio-shell is-focused" : "studio-shell"}>
      <div className="studio-bar">
        <div className="studio-meta">
          {connectionNotice && <span className="studio-save" role="status">{connectionNotice}</span>}
          {status === "live" && <CanvasPresence peers={peers} you={you} />}
          {page.data && showingSaved && <span className="status status-succeeded">
            <span />{t("Saved in Studio", "Bản đã lưu từ Studio")}
          </span>}
          {otherEditor && <span className="studio-save" role="status">
            {otherEditor.name} {lockState.kind === "texture" ? t("is editing texture…", "đang vá texture…") : t("is editing mesh…", "đang chỉnh lưới…")}
          </span>}
          {save.isPending && <span className="studio-save" role="status">
            <Loader2 className="animate-spin" size={14} /> {t("Saving version…", "Đang lưu phiên bản…")}
          </span>}
          {notice && <span className="studio-save" role="status">{notice}</span>}
          {saveError && <span className="studio-save error" role="alert">{saveError}</span>}
          {undoError && <span className="studio-save error" role="alert">{undoError}</span>}
        </div>
        <div className="studio-actions">
          <Button
            variant="outline"
            size="sm"
            onClick={() => setFocused((v) => !v)}
            aria-label={focused ? t("Exit fullscreen", "Thoát toàn màn hình") : t("Fullscreen", "Toàn màn hình")}
            title={focused ? t("Exit fullscreen", "Thoát toàn màn hình") : t("Fullscreen", "Toàn màn hình")}
          >
            {focused ? <Minimize2 size={14} aria-hidden="true" /> : <Maximize2 size={14} aria-hidden="true" />}
            <span>{focused ? t("Exit", "Thoát") : t("Fullscreen", "Toàn màn hình")}</span>
          </Button>
          {effectiveRole !== "viewer" && <Button variant="outline" size="sm" disabled={undoDisabled} onClick={undoMesh}>
            {t("Undo mesh edit", "Hoàn tác chỉnh lưới")}
          </Button>}
          <VersionHistory jobId={jobId} role={effectiveRole} onRestored={version => applySnapshot(version, null)}
            open={historyOpen} onOpenChange={setHistoryOpen} />
        </div>
        {/* Phones: the two actions live in a sheet behind one button. */}
        <Dialog open={moreOpen} onOpenChange={setMoreOpen}>
          <DialogTrigger asChild>
            <Button variant="outline" size="icon" className="studio-more" aria-label={t("More actions", "Thao tác khác")}>
              <MoreHorizontal aria-hidden="true" />
            </Button>
          </DialogTrigger>
          <DialogContent className="action-sheet max-w-sm" aria-describedby={undefined}>
            <DialogTitle className="text-base font-semibold">{t("Canvas actions", "Thao tác với canvas")}</DialogTitle>
            <div className="action-sheet-list">
              <button type="button" onClick={() => { setMoreOpen(false); setFocused((v) => !v); }}>
                {focused ? <Minimize2 aria-hidden="true" /> : <Maximize2 aria-hidden="true" />}
                <span>{focused ? t("Exit fullscreen", "Thoát toàn màn hình") : t("Fullscreen", "Toàn màn hình")}
                  <small>{t("Expand the 3D studio across your screen.", "Mở rộng khung 3D toàn màn hình.")}</small>
                </span>
              </button>
              {effectiveRole !== "viewer" && <button type="button" disabled={undoDisabled}
                onClick={() => { setMoreOpen(false); undoMesh(); }}>
                <Undo2 aria-hidden="true" />
                <span>{t("Undo mesh edit", "Hoàn tác chỉnh lưới")}
                  {!canUndo && <small>{t("No mesh edit of yours to undo yet.", "Chưa có lần chỉnh lưới nào của bạn để hoàn tác.")}</small>}
                </span>
              </button>}
              <button type="button" onClick={() => { setMoreOpen(false); setHistoryOpen(true); }}>
                <History aria-hidden="true" />
                <span>{t("Version history", "Lịch sử phiên bản")}<small>{t("View and restore saved versions.", "Xem và khôi phục các bản đã lưu.")}</small></span>
              </button>
            </div>
          </DialogContent>
        </Dialog>
      </div>
      <div className="studio-stage" style={frameHeight}>
        {isAlternateModel && activeModel && (
          <div className="pointer-events-none absolute inset-x-0 top-3 z-40 flex justify-center px-3">
            <div className="pointer-events-auto flex items-center gap-2 rounded-full border border-violet-400/60 bg-slate-950/90 px-3 py-1 text-[11px] font-semibold text-violet-100 shadow-lg backdrop-blur">
              <Layers size={12} className="text-violet-300" />
              <span className="max-w-52 truncate">{t(`Viewing: ${activeModel.title} · Call active`, `Đang xem kèm: ${activeModel.title} · Giữ nguyên phòng họp`)}</span>
              {(effectiveRole === "owner" || effectiveRole === "editor") && (
                <button
                  type="button"
                  onClick={() => room.current.connection?.sendModelSwitch?.(jobId, primaryModelTitle)}
                  className="rounded-full bg-violet-600 px-2 py-0.5 text-[10px] text-white hover:bg-violet-500"
                >
                  {t("Back to primary", "Về ca chính")}
                </button>
              )}
            </div>
          </div>
        )}
        {page.isPending ? (
          <div className="studio-placeholder scan-sweep">
            <Loading text={frameLoad ? t("Loading new version…", "Đang tải phiên bản mới…") : t("Loading 3D Studio…", "Đang tải Studio 3D…")} />
          </div>
        ) : page.isError ? <ErrorMessage error={page.error} retry={() => page.refetch()} /> : (
          <iframe
            ref={frame}
            onLoad={frameLoaded}
            key={`${displayJobId}-${frameLoad}`}
            title="Studio 3D"
            className="studio-frame"
            srcDoc={page.data.html}
            sandbox={SANDBOX}
            allow="fullscreen; clipboard-write"
            style={{ ...frameHeight, ...computeThreeSlotStyle(dicomLayout.active, dicomLayout.viewMode, 44, 58, dicomLayout.useMeshStudio) }}
          />
        )}
        {dicomLayout.active && dicomLayout.useMeshStudio && (dicomLayout.viewMode === "2x2" || dicomLayout.viewMode === "3d_slices" || dicomLayout.viewMode === "row") && (
          <div className="pointer-events-none absolute top-[54px] left-2.5 z-30 flex items-center gap-1.5">
            <span className="rounded-md bg-slate-950/85 px-2 py-0.5 text-[10px] font-semibold text-white shadow backdrop-blur">
              {t("3D render", "Mô hình 3D")}
            </span>
            <button
              type="button"
              onClick={() => requestDicomViewMode("3d")}
              className="pointer-events-auto rounded-md bg-slate-950/85 p-1 text-slate-200 shadow backdrop-blur hover:bg-slate-800 hover:text-white"
              title={t("Maximize 3D render", "Phóng to mô hình 3D")}
              aria-label={t("Maximize 3D render", "Phóng to mô hình 3D")}
            >
              <Maximize2 size={12} />
            </button>
          </div>
        )}
        <DicomMprPanel
          jobId={jobId}
          activeModelId={displayJobId}
          enabled={Boolean(page.data)}
          canSync={status === "live" && (effectiveRole === "owner" || effectiveRole === "editor")}
          followRemote={followCamera}
          remoteState={remoteDicomState}
          requestedViewMode={requestedDicomMode}
          isFullscreen={focused}
          onToggleFullscreen={() => setFocused((v) => !v)}
          onWorkspaceLayoutChange={handleDicomLayoutChange}
          onBroadcastState={handleBroadcastDicom}
          onSliceChange={handleDicomSlice}
          onPinToPlan={status === "live" ? handlePinDicomToPlan : undefined}
        />
        <StudioMeet
          jobId={jobId}
          live={status === "live"}
          you={you}
          peers={peers}
          messages={chatMessages}
          planItems={planItems}
          onAddPlan={(phase, text, modelLabel) => room.current.connection?.sendPlanAdd?.(phase, text, modelLabel)}
          onUpdatePlan={(id, patch) => room.current.connection?.sendPlanUpdate?.(id, patch)}
          onDeletePlan={(id) => room.current.connection?.sendPlanDelete?.(id)}
          activeModel={activeModel}
          primaryModelTitle={primaryModelTitle}
          availableModels={availableModels}
          onSwitchModel={(modelId, title) => room.current.connection?.sendModelSwitch?.(modelId, title)}
          rtcPeers={rtcPeers}
          signalBusRef={rtcSignalBusRef}
          relayBusRef={rtcRelayBusRef}
          onSendChat={(text) => room.current.connection?.sendChat?.(text)}
          onRtcState={(active, audio, video) => room.current.connection?.sendRtcState?.(active, audio, video)}
          onRtcSignal={(to, kind, payload) => room.current.connection?.sendRtcSignal?.(to, kind, payload)}
          onRtcRelay={(to, kind, data, sr) => room.current.connection?.sendRtcRelay?.(to, kind, data, sr)}
          canLivestream={effectiveRole === "owner"}
          canModerate={effectiveRole === "owner" || effectiveRole === "editor"}
          raisedHands={raisedHands}
          onToggleHand={(raised) => room.current.connection?.sendRtcHand?.(raised)}
          onMuteAll={() => room.current.connection?.sendMuteAll?.()}
          muteAllEvent={muteAllEvent}
          onSyncCamera={() => {
            if (!frameState.current.ready || !frame.current?.contentWindow) return;
            syncingCameraRef.current = true;
            post(STUDIO_MESSAGES.CAMERA_GET);
          }}
          followCamera={followCamera}
          onToggleFollowCamera={() => setFollowCamera((v) => !v)}
          overlayMode="stage"
        />
      </div>
    </div>
  );
}
