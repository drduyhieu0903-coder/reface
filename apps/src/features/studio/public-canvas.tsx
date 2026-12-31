import { studioKeys } from "@/features/studio/keys";
import { useQuery } from "@tanstack/react-query";
import { Eye, Maximize2, Minimize2, Pencil, User, X } from "lucide-react";
import { useRouterState } from "@tanstack/react-router";
import { useCallback, useEffect, useRef, useState } from "react";
import { Loading } from "@/shared/components/common";
import { LanguageToggle } from "@/shared/components/language-toggle";
import { ThemeToggle } from "@/shared/components/theme-toggle";
import { getLocale, tx, useLocale } from "@/shared/i18n/locale";
import { getTheme, setTheme, useTheme } from "@/shared/theme/theme";
import { appPath } from "@/shared/lib/basepath";
import { Button } from "@/shared/ui/button";
import { DicomMprPanel, computeThreeSlotStyle, type DicomSliceMessage } from "@/features/studio/dicom-mpr-panel";
import { StudioMeet, type IncomingRtcRelay, type IncomingRtcSignal } from "@/features/studio/studio-meet";
import {
  applyOp,
  resolveRuntimeWsOrigin,
  STUDIO_MESSAGES,
  type ActiveModel,
  type ChatMessage,
  type DicomSyncState,
  type DicomViewMode,
  type Mark,
  type MarkState,
  type Op,
  type Peer,
  type PlanItem,
  type RtcPeerState,
  type RtcRelayKind,
  type RtcSignalKind,
  type StudioCamera,
} from "@/features/collab";

const publicStudioPath = "/api/v1/public/canvas/studio";

type GuestEvent =
  | {
      t: "welcome";
      seq: number;
      marks: Mark[];
      files_version: number;
      you?: Peer;
      peers?: Peer[];
      chat?: ChatMessage[];
      plan?: PlanItem[];
      active_model?: ActiveModel | null;
      dicom_state?: DicomSyncState | null;
      rtc_peers?: Record<string, RtcPeerState>;
      rtc_hands?: string[];
    }
  | { t: "op"; seq: number; op: Op }
  | { t: "snapshot"; version: number }
  | { t: "presence"; peers: Peer[] }
  | { t: "cursor"; conn: string; p: [number, number, number] | null }
  | { t: "chat.msg"; msg: ChatMessage }
  | { t: "plan.add"; item: PlanItem }
  | { t: "plan.update"; item: PlanItem }
  | { t: "plan.delete"; id: number }
  | { t: "model.switch"; job_id: string; title: string; by: string }
  | { t: "rtc.peers"; peers: Record<string, RtcPeerState> }
  | { t: "rtc.hands"; hands: string[]; by?: string; conn?: string; raised?: boolean }
  | { t: "rtc.mute_all"; by: string; from: string }
  | { t: "camera.sync"; from: string; by: string; camera: StudioCamera }
  | { t: "dicom.sync"; from: string; by: string; state: DicomSyncState }
  | { t: "rtc.signal"; from: string; kind: RtcSignalKind; payload: Record<string, unknown> | null }
  | { t: "rtc.relay"; from: string; kind: RtcRelayKind; data: string; sr?: number };

async function resolvePublicWsUrl(): Promise<string> {
  const dynamicOrigin = await resolveRuntimeWsOrigin();
  if (dynamicOrigin) return `${dynamicOrigin}/api/v1/public/canvas/live`;
  const wsOrigin = (import.meta.env.VITE_WS_ORIGIN as string | undefined)?.trim().replace(/\/+$/, "");
  if (wsOrigin) return `${wsOrigin}/api/v1/public/canvas/live`;
  const scheme = location.protocol === "https:" ? "wss:" : "ws:";
  return `${scheme}//${location.host}${appPath("/api/v1/public/canvas/live")}`;
}

async function publicStudio(token: string, signal: AbortSignal, method: "GET" | "HEAD", modelId?: string) {
  const canonicalUrl = modelId && method === "GET"
    ? `${publicStudioPath}?model_id=${encodeURIComponent(modelId)}`
    : publicStudioPath;
  const fallbackFetch = () => fetch(appPath(canonicalUrl), {
    method, signal, credentials: "omit", cache: "no-store", referrerPolicy: "no-referrer",
    headers: { Authorization: `Bearer ${token}` },
  });
  if (method === "GET") {
    try {
      const wsOrigin = await resolveRuntimeWsOrigin();
      const httpOrigin = wsOrigin ? wsOrigin.replace(/^wss:/i, "https:") : null;
      if (httpOrigin) {
        const directRes = await fetch(`${httpOrigin}${canonicalUrl}`, {
          method, signal, credentials: "omit", cache: "no-store", referrerPolicy: "no-referrer",
          headers: { Authorization: `Bearer ${token}` },
        });
        if (directRes.ok && directRes.headers.has("X-Canvas-Files-Version")) {
          return directRes;
        }
      }
    } catch (err) {
      if (err instanceof DOMException && err.name === "AbortError") throw err;
    }
  }
  return fallbackFetch();
}

export function PublicCanvasPage() {
  const token = useRouterState({ select: (state) => state.location.hash });
  return <PublicCanvas key={token} token={token} />;
}

function defaultGuestName(): string {
  return tx("Guest Doctor", "Bác sĩ khách");
}

function loadGuestName(): string {
  try {
    return sessionStorage.getItem("reface_guest_name") || defaultGuestName();
  } catch {
    return defaultGuestName();
  }
}

function PublicCanvas({ token }: { token: string }) {
  const { locale, t } = useLocale();
  const { theme } = useTheme();
  const valid = /^[A-Za-z0-9_-]{43}$/.test(token);
  const iframe = useRef<HTMLIFrameElement>(null);
  const socketRef = useRef<WebSocket | null>(null);
  const marks = useRef<Map<string, MarkState> | null>(null);
  const cursorsRef = useRef(new Map<string, [number, number, number] | null>());
  const peersRef = useRef<Peer[]>([]);
  const youRef = useRef<string | null>(null);
  const rtcSeqRef = useRef(0);
  const muteAllSeqRef = useRef(0);
  const pendingRtcSignalsRef = useRef<IncomingRtcSignal[]>([]);

  const [filesVersion, setFilesVersion] = useState<number>();
  const [revoked, setRevoked] = useState(false);
  const [live, setLive] = useState(false);
  const [you, setYou] = useState<string | null>(null);
  const [peers, setPeers] = useState<Peer[]>([]);
  const [chatMessages, setChatMessages] = useState<ChatMessage[]>([]);
  const [planItems, setPlanItems] = useState<PlanItem[]>([]);
  const [activeModel, setActiveModel] = useState<ActiveModel | null>(null);
  const [remoteDicomState, setRemoteDicomState] = useState<DicomSyncState | null>(null);
  const [dicomLayout, setDicomLayout] = useState<{ active: boolean; viewMode: DicomViewMode; useMeshStudio: boolean }>({ active: false, viewMode: "2x2", useMeshStudio: false });
  const [isFullscreen, setIsFullscreen] = useState(false);
  const [requestedDicomMode, setRequestedDicomMode] = useState<{ seq: number; mode: DicomViewMode } | null>(null);
  const dicomModeSeqRef = useRef(0);
  const latestDicomSliceRef = useRef<DicomSliceMessage | null>(null);
  const activeModelRef = useRef<ActiveModel | null>(null);
  activeModelRef.current = activeModel;
  const [rtcPeers, setRtcPeers] = useState<Record<string, RtcPeerState>>({});
  const [raisedHands, setRaisedHands] = useState<string[]>([]);
  const [muteAllEvent, setMuteAllEvent] = useState<{ seq: number; by: string } | null>(null);
  const rtcSignalBusRef = useRef<((sig: IncomingRtcSignal) => void) | null>(null);
  const rtcRelayBusRef = useRef<((pkt: IncomingRtcRelay) => void) | null>(null);
  const [followCamera, setFollowCamera] = useState(true);
  const followCameraRef = useRef(followCamera);
  followCameraRef.current = followCamera;
  const [guestName, setGuestName] = useState(loadGuestName);
  const guestNameRef = useRef(guestName);
  guestNameRef.current = guestName;
  const [statusToast, setStatusToast] = useState(() =>
    tx(
      "View-only 3D mode · Tap Mic or Speaker below to talk.",
      "Bạn đang ở chế độ Chỉ xem 3D · Bấm Mic hoặc Loa bên dưới để đàm thoại.",
    ),
  );

  useEffect(() => {
    if (!statusToast) return;
    const t = setTimeout(() => setStatusToast(""), 6000);
    return () => clearTimeout(t);
  }, [statusToast]);

  const activeModelId = activeModel?.job_id ?? "";
  const canvas = useQuery<{ html: string; version: number; modelId: string } | null>({
    queryKey: studioKeys.publicCanvas(`${token}:${activeModelId}`),
    enabled: valid,
    staleTime: Infinity,
    gcTime: 0,
    retry: false,
    placeholderData: (prev) => prev,
    queryFn: async ({ signal }) => {
      const response = await publicStudio(token, signal, "GET", activeModelId || undefined);
      if (response.status === 404) return null;
      if (!response.ok) throw new Error(tx("Unable to load canvas.", "Không thể tải canvas."));
      return {
        html: await response.text(),
        version: Number(response.headers.get("X-Canvas-Files-Version")),
        modelId: activeModelId,
      };
    },
  });
  const access = useQuery({
    queryKey: studioKeys.publicAccess(token),
    enabled: Boolean(canvas.data) && !revoked,
    refetchInterval: ({ state }) => state.data === false ? false : 15_000,
    refetchOnWindowFocus: true,
    gcTime: 0,
    retry: false,
    queryFn: async ({ signal }) => {
      const response = await publicStudio(token, signal, "HEAD");
      if (response.status === 404) return false;
      if (!response.ok) throw new Error(tx("Unable to verify link.", "Không thể kiểm tra liên kết."));
      return true;
    },
  });

  const renderCursors = useCallback(() => {
    iframe.current?.contentWindow?.postMessage({
      type: STUDIO_MESSAGES.CURSORS,
      peers: peersRef.current
        .filter((peer) => peer.conn !== youRef.current)
        .map((peer) => ({ ...peer, p: cursorsRef.current.get(peer.conn) ?? null })),
    }, "*");
  }, []);

  const syncMarks = useCallback(() => {
    iframe.current?.contentWindow?.postMessage({
      type: STUDIO_MESSAGES.LANG, lang: getLocale(),
    }, "*");
    iframe.current?.contentWindow?.postMessage({
      type: STUDIO_MESSAGES.THEME, theme: getTheme(),
    }, "*");
    if (latestDicomSliceRef.current) {
      iframe.current?.contentWindow?.postMessage({
        type: STUDIO_MESSAGES.DICOM_SLICE, slice: latestDicomSliceRef.current,
      }, "*");
    }
    if (marks.current && !activeModelRef.current) {
      iframe.current?.contentWindow?.postMessage({
        type: STUDIO_MESSAGES.RESET, marks: [...marks.current.values()],
      }, "*");
    }
    renderCursors();
  }, [renderCursors]);

  useEffect(() => {
    iframe.current?.contentWindow?.postMessage({
      type: STUDIO_MESSAGES.LANG, lang: locale,
    }, "*");
  }, [locale]);

  useEffect(() => {
    iframe.current?.contentWindow?.postMessage({
      type: STUDIO_MESSAGES.THEME, theme,
    }, "*");
  }, [theme]);

  useEffect(() => {
    const onMsg = (event: MessageEvent) => {
      if (event.source !== iframe.current?.contentWindow || !event.data || typeof event.data !== "object") return;
      if (event.data.type === STUDIO_MESSAGES.THEME && (event.data.theme === "light" || event.data.theme === "dark")) {
        setTheme(event.data.theme);
      }
    };
    window.addEventListener("message", onMsg);
    return () => window.removeEventListener("message", onMsg);
  }, []);

  const { data, refetch } = canvas;
  useEffect(() => {
    if (data && filesVersion !== undefined && filesVersion > data.version) void refetch();
  }, [filesVersion, data, refetch]);

  // Drain any WebRTC signals that arrived while the 3D HTML was still loading on mobile/tablet.
  useEffect(() => {
    if (!data || !rtcSignalBusRef.current || pendingRtcSignalsRef.current.length === 0) return;
    const queued = pendingRtcSignalsRef.current.splice(0, pendingRtcSignalsRef.current.length);
    queued.forEach((sig) => rtcSignalBusRef.current?.(sig));
  }, [data]);

  const sendJson = useCallback((payload: object) => {
    const ws = socketRef.current;
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify(payload));
    }
  }, []);

  const handleDicomSlice = useCallback((slice: DicomSliceMessage | null) => {
    latestDicomSliceRef.current = slice;
    iframe.current?.contentWindow?.postMessage({ type: STUDIO_MESSAGES.DICOM_SLICE, slice }, "*");
  }, []);

  const handlePinDicomToPlan = useCallback((summaryText: string) => {
    sendJson({ t: "plan.add", phase: "note", text: summaryText, model_label: activeModelRef.current?.title || null });
  }, [sendJson]);

  useEffect(() => {
    const onFsChange = () => setIsFullscreen(Boolean(document.fullscreenElement));
    document.addEventListener("fullscreenchange", onFsChange);
    return () => document.removeEventListener("fullscreenchange", onFsChange);
  }, []);

  const toggleFullscreen = useCallback(() => {
    if (document.fullscreenElement) {
      void document.exitFullscreen().catch(() => setIsFullscreen(false));
    } else if (document.documentElement.requestFullscreen) {
      void document.documentElement.requestFullscreen().catch(() => setIsFullscreen((v) => !v));
    } else {
      setIsFullscreen((v) => !v);
    }
  }, []);

  const handleDicomLayoutChange = useCallback((info: { active: boolean; viewMode: DicomViewMode; useMeshStudio: boolean }) => {
    setDicomLayout((prev) => (prev.active === info.active && prev.viewMode === info.viewMode && prev.useMeshStudio === info.useMeshStudio ? prev : info));
  }, []);

  const requestDicomViewMode = useCallback((mode: DicomViewMode) => {
    dicomModeSeqRef.current += 1;
    setRequestedDicomMode({ seq: dicomModeSeqRef.current, mode });
  }, []);

  const unavailable = !valid || canvas.data === null || access.data === false || revoked;
  useEffect(() => {
    if (unavailable) return;
    let socket: WebSocket;
    let reconnect: ReturnType<typeof setTimeout>;
    let stopped = false;
    let attempt = 0;
    let seq = -1;
    const connect = () => {
      void resolvePublicWsUrl().then((targetWsUrl) => {
        if (stopped) return;
        socket = new WebSocket(targetWsUrl);
        socketRef.current = socket;
        socket.onopen = () => {
          socket.send(JSON.stringify({ token, name: guestNameRef.current.trim() || defaultGuestName() }));
        };
        socket.onmessage = ({ data }) => {
        const message = JSON.parse(data) as GuestEvent;
        if (message.t === "welcome") {
          attempt = 0;
          seq = message.seq;
          setLive(true);
          if (message.you) {
            youRef.current = message.you.conn;
            setYou(message.you.conn);
          }
          if (message.peers) {
            peersRef.current = message.peers;
            setPeers(message.peers);
          }
          if (message.chat) setChatMessages(message.chat);
          if (message.plan) setPlanItems(message.plan);
          if (message.active_model !== undefined) setActiveModel(message.active_model);
          if (message.dicom_state) setRemoteDicomState(message.dicom_state);
          if (message.rtc_peers) setRtcPeers(message.rtc_peers);
          if (message.rtc_hands) setRaisedHands(message.rtc_hands);
          marks.current = new Map(message.marks.map((mark) => [mark.id, { ...mark, seq, by: null }]));
          setFilesVersion(message.files_version);
          syncMarks();
        } else if (message.t === "op" && marks.current && message.seq > seq) {
          seq = message.seq;
          marks.current = applyOp(marks.current, message.op, seq, null);
          iframe.current?.contentWindow?.postMessage({ type: STUDIO_MESSAGES.APPLY, op: message.op }, "*");
        } else if (message.t === "snapshot") {
          setFilesVersion(message.version);
        } else if (message.t === "presence") {
          peersRef.current = message.peers;
          setPeers(message.peers);
          const present = new Set(message.peers.map((p) => p.conn));
          for (const conn of cursorsRef.current.keys()) {
            if (!present.has(conn)) cursorsRef.current.delete(conn);
          }
          renderCursors();
        } else if (message.t === "cursor") {
          cursorsRef.current.set(message.conn, message.p);
          renderCursors();
        } else if (message.t === "chat.msg") {
          setChatMessages((prev) => (prev.some((m) => m.id === message.msg.id) ? prev : [...prev.slice(-199), message.msg]));
        } else if (message.t === "plan.add") {
          setPlanItems((prev) => (prev.some((p) => p.id === message.item.id) ? prev : [...prev.slice(-199), message.item]));
        } else if (message.t === "plan.update") {
          setPlanItems((prev) => prev.map((p) => (p.id === message.item.id ? message.item : p)));
        } else if (message.t === "plan.delete") {
          setPlanItems((prev) => prev.filter((p) => p.id !== message.id));
        } else if (message.t === "model.switch") {
          setActiveModel({ job_id: message.job_id, title: message.title });
          setRemoteDicomState(null);
          latestDicomSliceRef.current = null;
          setStatusToast(tx(`🧊 ${message.by} switched to model: ${message.title}`, `🧊 ${message.by} đã chuyển sang mô hình: ${message.title}`));
        } else if (message.t === "dicom.sync") {
          setRemoteDicomState(message.state);
        } else if (message.t === "rtc.peers") {
          setRtcPeers(message.peers);
        } else if (message.t === "rtc.hands") {
          setRaisedHands(message.hands);
        } else if (message.t === "rtc.mute_all") {
          muteAllSeqRef.current += 1;
          setMuteAllEvent({ seq: muteAllSeqRef.current, by: message.by });
        } else if (message.t === "camera.sync") {
          if (followCameraRef.current) {
            iframe.current?.contentWindow?.postMessage({ type: STUDIO_MESSAGES.CAMERA_SET, camera: message.camera }, "*");
            setStatusToast(tx(`👁️ Following ${message.by}'s 3D view`, `👁️ Đang theo góc nhìn 3D của ${message.by}`));
          }
        } else if (message.t === "rtc.signal") {
          rtcSeqRef.current += 1;
          const sig: IncomingRtcSignal = {
            seq: rtcSeqRef.current,
            from: message.from,
            kind: message.kind,
            payload: message.payload,
          };
          if (rtcSignalBusRef.current) {
            rtcSignalBusRef.current(sig);
          } else {
            if (message.kind === "leave") {
              pendingRtcSignalsRef.current = pendingRtcSignalsRef.current.filter((s) => s.from !== message.from);
            }
            pendingRtcSignalsRef.current.push(sig);
            if (pendingRtcSignalsRef.current.length > 64) {
              pendingRtcSignalsRef.current.splice(0, pendingRtcSignalsRef.current.length - 64);
            }
          }
        } else if (message.t === "rtc.relay") {
          rtcRelayBusRef.current?.({ from: message.from, kind: message.kind, data: message.data, sr: message.sr });
        }
      };
        socket.onclose = ({ code }) => {
          setLive(false);
          if (stopped) return;
          if (code === 4404) setRevoked(true);
          else reconnect = setTimeout(connect, Math.min(500 * 2 ** attempt++, 10000));
        };
      });
    };
    connect();
    return () => {
      stopped = true;
      setLive(false);
      clearTimeout(reconnect);
      socketRef.current = null;
      socket?.close();
    };
  }, [token, unavailable, syncMarks, renderCursors]);

  function updateGuestName(val: string) {
    setGuestName(val);
    try {
      sessionStorage.setItem("reface_guest_name", val);
    } catch { /* ignore */ }
    if (live && val.trim()) {
      sendJson({ t: "guest.name", name: val.trim().slice(0, 40) });
    }
  }

  useEffect(() => {
    const nextDefault = locale === "vi" ? "Bác sĩ khách" : "Guest Doctor";
    const prevDefault = locale === "vi" ? "Guest Doctor" : "Bác sĩ khách";
    if (guestNameRef.current === prevDefault) {
      setGuestName(nextDefault);
      try {
        sessionStorage.removeItem("reface_guest_name");
      } catch { /* ignore */ }
      if (live) {
        sendJson({ t: "guest.name", name: nextDefault });
      }
    }
  }, [locale, live, sendJson]);

  if (unavailable) {
    return <main className="auth-page" id="main-content">
      <section className="surface auth-panel">
        <h1>{t("Link is no longer available", "Liên kết không còn khả dụng")}</h1>
        <p className="hint mt-3">{t("Request a new link from the project owner.", "Hãy xin liên kết mới từ người đã chia sẻ dự án.")}</p>
      </section>
    </main>;
  }
  if (canvas.isError) {
    return <main className="auth-page" id="main-content">
      <section className="surface auth-panel">
        <h1>{t("Unable to load canvas", "Không thể tải canvas")}</h1>
        <Button className="mt-5" onClick={() => void canvas.refetch()}>{t("Retry", "Thử lại")}</Button>
      </section>
    </main>;
  }
  if (!canvas.data) return <main className="auth-page" id="main-content"><Loading text={t("Loading 3D consultation room…", "Đang tải phòng hội chẩn 3D…")} /></main>;

  return (
    <main id="main-content" className="public-canvas">
      {/* Immersive floating top bar — single compact row, safe-area aware for phones & tablets */}
      <header
        className="pointer-events-none fixed inset-x-0 top-0 z-40 flex flex-nowrap items-center justify-between gap-1.5 sm:gap-2"
        style={{
          paddingTop: "max(0.625rem, env(safe-area-inset-top, 0px))",
          paddingLeft: "max(0.625rem, env(safe-area-inset-left, 0px))",
          paddingRight: "max(0.625rem, env(safe-area-inset-right, 0px))",
        }}
      >
        <div className="pointer-events-auto flex shrink-0 items-center gap-1.5 rounded-full border border-cyan-400/30 bg-slate-950/90 px-2.5 py-1.5 text-white shadow-xl backdrop-blur sm:gap-2 sm:px-3">
          <img src={appPath("/brand/reco-monogram.webp")} alt="RECO" width={20} height={20} className="size-5 shrink-0 object-contain" />
          <h1 className="whitespace-nowrap text-xs font-bold tracking-tight text-white sm:text-sm">
            <span className="sm:hidden">{t("RECO Consult", "RECO Hội chẩn")}</span>
            <span className="hidden sm:inline">{t("RECO 3D Consultation", "Phòng hội chẩn RECO 3D")}</span>
          </h1>
          <span
            className={`inline-flex shrink-0 items-center gap-1 rounded-full px-1.5 py-0.5 text-[10px] font-semibold sm:px-2 sm:text-[11px] ${
              live ? "bg-emerald-500/20 text-emerald-300" : "bg-amber-500/20 text-amber-200"
            }`}
          >
            <span className={`h-1.5 w-1.5 rounded-full ${live ? "animate-pulse bg-emerald-400" : "bg-amber-400"}`} />
            {live ? `LIVE · ${peers.length}` : t("Connecting…", "Đang kết nối…")}
          </span>
        </div>

        <div className="pointer-events-auto flex min-w-0 shrink items-center gap-1.5 rounded-full border border-slate-700/70 bg-slate-950/85 px-2 py-1 text-slate-200 shadow-xl backdrop-blur sm:gap-2 sm:px-2.5">
          <ThemeToggle variant="dark" compact />
          <LanguageToggle variant="dark" />
          <button
            type="button"
            onClick={toggleFullscreen}
            className="inline-flex h-8 w-8 shrink-0 items-center justify-center rounded-full border border-slate-700/80 bg-slate-900/90 text-slate-200 hover:bg-slate-800 hover:text-white"
            title={isFullscreen ? t("Exit fullscreen", "Thoát toàn màn hình") : t("Fullscreen", "Toàn màn hình")}
            aria-label={isFullscreen ? t("Exit fullscreen", "Thoát toàn màn hình") : t("Fullscreen", "Toàn màn hình")}
          >
            {isFullscreen ? <Minimize2 size={14} /> : <Maximize2 size={14} />}
          </button>
          <label className="inline-flex min-h-8 min-w-0 items-center gap-1 rounded-full border border-slate-700/80 bg-slate-900/90 px-2.5 py-0.5 sm:gap-1.5 sm:py-1">
            <User size={13} className="shrink-0 text-sky-300" />
            <input
              value={guestName}
              onChange={(e) => updateGuestName(e.target.value)}
              placeholder={t("Your name", "Tên của bạn")}
              maxLength={40}
              aria-label={t("Your display name", "Tên hiển thị của bạn")}
              className="w-24 min-w-0 bg-transparent text-base font-medium leading-none text-white outline-none placeholder:text-slate-500 sm:w-32 sm:text-xs"
            />
            <Pencil size={11} className="shrink-0 text-slate-400" aria-hidden="true" />
          </label>
          <span className="hidden items-center gap-1 pr-1 text-[11px] font-medium text-slate-300 md:inline-flex">
            <Eye size={13} className="text-sky-300" aria-hidden="true" /> {t("View only", "Chỉ xem 3D")}
          </span>
        </div>
      </header>

      {/* Subtle auto-dismiss status toast */}
      {statusToast && (
        <div
          className="pointer-events-none fixed inset-x-0 z-40 flex justify-center px-3"
          style={{ top: "calc(3.5rem + env(safe-area-inset-top, 0px))" }}
        >
          <div className="pointer-events-auto flex w-fit max-w-full items-center gap-2 rounded-full border border-sky-400/40 bg-slate-950/92 px-3.5 py-1.5 text-[11px] font-medium text-sky-100 shadow-lg backdrop-blur">
            <span className="line-clamp-2 sm:truncate">{statusToast}</span>
            <button
              type="button"
              onClick={() => setStatusToast("")}
              className="shrink-0 rounded-full p-1 text-slate-400 hover:bg-slate-800 hover:text-white"
              aria-label={t("Dismiss notice", "Đóng hướng dẫn")}
            >
              <X size={13} />
            </button>
          </div>
        </div>
      )}

      <iframe
        key={`${canvas.data.modelId}-${canvas.data.version}`}
        ref={iframe}
        title={t("3D consultation canvas", "Canvas 3D hội chẩn")}
        srcDoc={canvas.data.html}
        onLoad={syncMarks}
        sandbox="allow-scripts"
        referrerPolicy="no-referrer"
        style={computeThreeSlotStyle(dicomLayout.active, dicomLayout.viewMode, 56 + 44, 58, dicomLayout.useMeshStudio)}
      />
      {dicomLayout.active && dicomLayout.useMeshStudio && (dicomLayout.viewMode === "2x2" || dicomLayout.viewMode === "3d_slices" || dicomLayout.viewMode === "row") && (
        <div className="pointer-events-none fixed top-[110px] left-2.5 z-30 flex items-center gap-1.5">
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
        jobId={token.slice(0, 16)}
        publicToken={token}
        activeModelId={activeModelId || undefined}
        enabled={Boolean(canvas.data)}
        topOffsetPx={56}
        canSync={false}
        followRemote={followCamera}
        remoteState={remoteDicomState}
        requestedViewMode={requestedDicomMode}
        isFullscreen={isFullscreen}
        onToggleFullscreen={toggleFullscreen}
        onWorkspaceLayoutChange={handleDicomLayoutChange}
        onSliceChange={handleDicomSlice}
        onPinToPlan={live ? handlePinDicomToPlan : undefined}
      />
      <StudioMeet
        jobId={token.slice(0, 16)}
        live={live}
        you={you}
        peers={peers}
        messages={chatMessages}
        planItems={planItems}
        onAddPlan={(phase, text, modelLabel) => sendJson({ t: "plan.add", phase, text, model_label: modelLabel ?? null })}
        onUpdatePlan={(id, patch) => sendJson({ t: "plan.update", id, ...patch })}
        onDeletePlan={(id) => sendJson({ t: "plan.delete", id })}
        activeModel={activeModel}
        rtcPeers={rtcPeers}
        signalBusRef={rtcSignalBusRef}
        relayBusRef={rtcRelayBusRef}
        onSendChat={(text) => sendJson({ t: "chat.send", text })}
        onRtcState={(active, audio, video) => sendJson({ t: "rtc.state", active, audio, video })}
        onRtcSignal={(to, kind, payload) => sendJson({ t: "rtc.signal", to, kind, payload })}
        onRtcRelay={(to, kind, data, sr) => sendJson({ t: "rtc.relay", to, kind, data, ...(sr ? { sr } : {}) })}
        raisedHands={raisedHands}
        onToggleHand={(raised) => sendJson({ t: "rtc.hand", raised })}
        muteAllEvent={muteAllEvent}
        followCamera={followCamera}
        onToggleFollowCamera={() => {
          setFollowCamera((v) => {
            const next = !v;
            setStatusToast(next
              ? tx("👁️ Following host's 3D view.", "👁️ Đã bật theo góc nhìn 3D của bác sĩ chủ trì.")
              : tx("🔄 Free orbit mode enabled.", "🔄 Bạn đang ở chế độ tự xoay mô hình 3D."));
            return next;
          });
        }}
        overlayMode="stage"
      />
    </main>
  );
}
