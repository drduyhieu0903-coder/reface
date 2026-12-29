import { useEffect, useMemo, useRef, useState, type MutableRefObject } from "react";
import { appPath } from "@/shared/lib/basepath";
import {
  ArrowLeftRight,
  Check,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  ClipboardList,
  Copy,
  ExternalLink,
  Eye,
  FileDown,
  GripHorizontal,
  Hand,
  Layers,
  LayoutGrid,
  MessageSquare,
  Mic,
  MicOff,
  Minimize2,
  MonitorOff,
  MonitorUp,
  PhoneOff,
  Radio,
  RefreshCw,
  Send,
  SwitchCamera,
  Trash2,
  Users,
  Video,
  VideoOff,
  Volume2,
  VolumeX,
  WifiOff,
  X,
} from "lucide-react";
import { QRCodeSVG } from "qrcode.react";
import type { ActiveModel, ChatMessage, Peer, PlanItem, PlanPhase, PlanStatus, RtcPeerState, RtcRelayKind, RtcSignalKind } from "@/features/collab";
import { canvasesPath } from "@/features/studio/api";
import { json } from "@/shared/api/client";
import { roleText } from "@/shared/i18n/vi";
import { tx, useLocale } from "@/shared/i18n/locale";

function buildRtcConfig(): RTCConfiguration {
  const servers: RTCIceServer[] = [
    { urls: "stun:stun.l.google.com:19302" },
    { urls: "stun:stun1.l.google.com:19302" },
    { urls: "stun:stun2.l.google.com:19302" },
  ];
  const rawJson = import.meta.env.VITE_ICE_SERVERS_JSON as string | undefined;
  if (rawJson) {
    try {
      const parsed = JSON.parse(rawJson);
      if (Array.isArray(parsed)) servers.push(...(parsed as RTCIceServer[]));
    } catch { /* ignore invalid optional JSON */ }
  }
  const turnUrl = import.meta.env.VITE_TURN_URL as string | undefined;
  if (turnUrl) {
    const turnUser = import.meta.env.VITE_TURN_USERNAME as string | undefined;
    const turnCred = import.meta.env.VITE_TURN_CREDENTIAL as string | undefined;
    servers.push({
      urls: turnUrl.split(",").map((u) => u.trim()).filter(Boolean),
      ...(turnUser ? { username: turnUser } : {}),
      ...(turnCred ? { credential: turnCred } : {}),
    });
  }
  return { iceServers: servers, iceCandidatePoolSize: 4 };
}

const RTC_CONFIG: RTCConfiguration = buildRtcConfig();

const QUICK_CHIPS_EN = ["👍 Agreed", "🔍 Zoom nose", "📏 Check measure", "✏️ See mark", "🔊 Audio clear"];
const QUICK_CHIPS_VI = ["👍 Đồng ý", "🔍 Zoom mũi", "📏 Kiểm tra đo", "✏️ Xem đánh dấu", "🔊 Nghe rõ"];

const PLAN_PHASE_META: Record<PlanPhase, { labelEn: string; labelVi: string; color: string }> = {
  preop: { labelEn: "Pre-op", labelVi: "Tiền phẫu", color: "bg-sky-500/20 text-sky-200 border-sky-400/40" },
  osteotomy: { labelEn: "Osteotomy", labelVi: "Cắt xương", color: "bg-amber-500/20 text-amber-200 border-amber-400/40" },
  fixation: { labelEn: "Fixation", labelVi: "Cố định", color: "bg-violet-500/20 text-violet-200 border-violet-400/40" },
  postop: { labelEn: "Follow-up", labelVi: "Theo dõi", color: "bg-emerald-500/20 text-emerald-200 border-emerald-400/40" },
  note: { labelEn: "Note", labelVi: "Ý kiến", color: "bg-slate-700/70 text-slate-200 border-slate-500/40" },
};

const PLAN_STATUS_META: Record<PlanStatus, { labelEn: string; labelVi: string; cls: string }> = {
  proposed: { labelEn: "Proposed", labelVi: "Đề xuất", cls: "bg-amber-500/20 text-amber-200 border-amber-400/50" },
  approved: { labelEn: "Approved", labelVi: "Thống nhất", cls: "bg-emerald-500/20 text-emerald-200 border-emerald-400/50" },
  done: { labelEn: "Done", labelVi: "Hoàn tất", cls: "bg-sky-500/20 text-sky-200 border-sky-400/50" },
};

export type SwitchableModel = { id: string; title: string; subtitle?: string };

export type IncomingRtcSignal = {
  seq: number;
  from: string;
  kind: RtcSignalKind;
  payload: Record<string, unknown> | null;
};

export type IncomingRtcRelay = {
  from: string;
  kind: RtcRelayKind;
  data: string;
  sr?: number;
};

type PeerConnStatus = "connecting" | "connected" | "reconnecting" | "failed";
type DrawerTab = "chat" | "plan" | "people";

function serializeDesc(desc: RTCSessionDescriptionInit): Record<string, unknown> {
  return { type: desc.type, sdp: desc.sdp ?? "" };
}

type StudioMeetProps = {
  jobId: string;
  live: boolean;
  you: string | null;
  peers: Peer[];
  messages: ChatMessage[];
  planItems?: PlanItem[];
  onAddPlan?: (phase: PlanPhase, text: string, modelLabel?: string | null) => void;
  onUpdatePlan?: (id: number, patch: { phase?: PlanPhase; text?: string; status?: PlanStatus }) => void;
  onDeletePlan?: (id: number) => void;
  activeModel?: ActiveModel | null;
  primaryModelTitle?: string;
  availableModels?: SwitchableModel[];
  onSwitchModel?: (modelId: string, title?: string) => void;
  rtcPeers: Record<string, RtcPeerState>;
  incomingSignal?: IncomingRtcSignal | null;
  /** Imperative FIFO delivery ref so rapid WebRTC offer/answer/ICE bursts are never dropped by React batching. */
  signalBusRef?: MutableRefObject<((sig: IncomingRtcSignal) => void) | null>;
  /** Automatic fallback media relay bus used when 5G/CGNAT blocks direct STUN P2P WebRTC. */
  relayBusRef?: MutableRefObject<((pkt: IncomingRtcRelay) => void) | null>;
  onSendChat: (text: string) => void;
  onRtcState: (active: boolean, audio: boolean, video: boolean) => void;
  onRtcSignal: (to: string, kind: RtcSignalKind, payload: Record<string, unknown> | null) => void;
  onRtcRelay?: (to: string, kind: RtcRelayKind, data: string, sr?: number) => void;
  canLivestream?: boolean;
  canModerate?: boolean;
  raisedHands?: string[];
  onToggleHand?: (raised: boolean) => void;
  onMuteAll?: () => void;
  muteAllEvent?: { seq: number; by: string } | null;
  onSyncCamera?: () => void;
  followCamera?: boolean;
  onToggleFollowCamera?: () => void;
  /** "stage" anchors overlays inside the 3D container (never covering the app sidebar). */
  overlayMode?: "fixed" | "stage";
};

function initials(name: string): string {
  const parts = name.trim().split(/\s+/);
  if (parts.length >= 2) return (parts[0][0] + parts[parts.length - 1][0]).toLocaleUpperCase("vi");
  return (parts[0] || "BS").slice(0, 2).toLocaleUpperCase("vi");
}

function formatClock(iso: string): string {
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return "";
  return d.toLocaleTimeString("vi-VN", { hour: "2-digit", minute: "2-digit" });
}

function mediaErrorMessage(err: unknown): string {
  const name = err instanceof DOMException || err instanceof Error ? err.name : "";
  if (name === "NotAllowedError" || name === "PermissionDeniedError") {
    return tx(
      "Browser blocked Mic/Camera access. Click the lock icon in the address bar to allow permissions.",
      "Trình duyệt đang chặn quyền Mic/Camera. Hãy bấm biểu tượng ổ khóa trên thanh địa chỉ để cho phép.",
    );
  }
  if (name === "NotFoundError" || name === "DevicesNotFoundError") {
    return tx(
      "No microphone or camera found on this device.",
      "Không tìm thấy thiết bị Micro hoặc Camera trên máy này.",
    );
  }
  if (name === "NotReadableError" || name === "TrackStartError") {
    return tx(
      "Mic/Camera is in use by another app (Zoom/Meet/Zalo).",
      "Micro/Camera đang được ứng dụng khác (Zoom/Meet/Zalo) sử dụng.",
    );
  }
  return tx(
    "Unable to access Mic/Camera. Check device permissions and try again.",
    "Không thể truy cập Mic/Camera. Hãy kiểm tra quyền thiết bị hoặc thử lại.",
  );
}

/**
 * Always-mounted off-screen <audio> sink per remote peer so collapsing or hiding
 * the video tiles NEVER interrupts live voice playback. Avoids `display: none`
 * (`hidden`) because iOS/iPadOS Safari throttles hidden media elements.
 */
function RemoteAudioSink({
  conn,
  stream,
  audioOn,
  muted,
  unlockSeq,
  registerEl,
  onAudioBlocked,
}: {
  conn: string;
  stream: MediaStream | null;
  audioOn: boolean;
  muted: boolean;
  unlockSeq: number;
  registerEl: (conn: string, el: HTMLAudioElement | null) => void;
  onAudioBlocked: () => void;
}) {
  const ref = useRef<HTMLAudioElement>(null);

  useEffect(() => {
    const el = ref.current;
    registerEl(conn, el);
    return () => registerEl(conn, null);
  }, [conn, registerEl]);

  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    el.autoplay = true;
    el.setAttribute("playsinline", "");
    el.setAttribute("webkit-playsinline", "");
    el.volume = 1;
    el.muted = muted;

    const getAudioTracks = () =>
      stream ? stream.getAudioTracks().filter((t) => t.readyState !== "ended") : [];

    const bindAndPlay = (forceRebind = false) => {
      const audioTracks = getAudioTracks();
      if (audioTracks.length === 0) {
        if (el.srcObject) el.srcObject = null;
        return;
      }
      // Attach an audio-only MediaStream so a dead/muted remote video track never stalls Firefox/Safari audio playout.
      const prevStream = el.srcObject as MediaStream | null;
      const prevIds = prevStream?.getAudioTracks?.().map((t) => t.id).sort().join(",") ?? "";
      const nextIds = audioTracks.map((t) => t.id).sort().join(",");
      if (forceRebind || !prevStream || prevIds !== nextIds || (prevStream.getVideoTracks?.().length ?? 0) > 0) {
        el.srcObject = new MediaStream(audioTracks);
      }
      if (!muted) {
        const p = el.play?.();
        if (p && typeof p.catch === "function") {
          void p.catch(() => onAudioBlocked());
        }
      }
    };

    bindAndPlay(false);
    if (!stream) return;
    const tracks = stream.getAudioTracks();
    // On recvonly -> sendrecv renegotiation, Firefox/Safari may need a fresh srcObject bind to reset decoder playout.
    const handleUnmute = () => bindAndPlay(true);
    const handleAddTrack = () => bindAndPlay(true);
    tracks.forEach((t) => t.addEventListener("unmute", handleUnmute));
    stream.addEventListener?.("addtrack", handleAddTrack);
    return () => {
      tracks.forEach((t) => t.removeEventListener("unmute", handleUnmute));
      stream.removeEventListener?.("addtrack", handleAddTrack);
    };
  }, [stream, audioOn, muted, unlockSeq, onAudioBlocked]);

  return (
    <audio
      ref={ref}
      autoPlay
      playsInline
      aria-hidden="true"
      className="pointer-events-none fixed left-0 top-0 h-px w-px opacity-0"
    />
  );
}

function pcm16ToBase64(samples: Float32Array, srcRate: number, dstRate: number): string {
  const ratio = srcRate / dstRate;
  const outLen = Math.max(1, Math.floor(samples.length / ratio));
  const bytes = new Uint8Array(outLen * 2);
  const view = new DataView(bytes.buffer);
  for (let i = 0; i < outLen; i++) {
    const start = Math.floor(i * ratio);
    const end = Math.min(samples.length, Math.max(start + 1, Math.floor((i + 1) * ratio)));
    let sum = 0;
    for (let j = start; j < end; j++) sum += samples[j];
    const s = Math.max(-1, Math.min(1, sum / (end - start)));
    view.setInt16(i * 2, s < 0 ? s * 0x8000 : s * 0x7fff, true);
  }
  let bin = "";
  for (let i = 0; i < bytes.length; i++) bin += String.fromCharCode(bytes[i]);
  return btoa(bin);
}

function base64ToFloat32(b64: string): Float32Array {
  const bin = atob(b64);
  const len = Math.floor(bin.length / 2);
  const bytes = new Uint8Array(len * 2);
  for (let i = 0; i < bytes.length; i++) bytes[i] = bin.charCodeAt(i);
  const view = new DataView(bytes.buffer);
  const out = new Float32Array(len);
  for (let i = 0; i < len; i++) {
    out[i] = view.getInt16(i * 2, true) / 0x8000;
  }
  return out;
}

function VideoTile({
  stream,
  relayFrame,
  name,
  color,
  roleLabel,
  isLocal,
  mirror,
  audioOn,
  videoOn,
  speaking,
  level,
  handRaised,
  connStatus,
  large,
  onRetry,
}: {
  stream: MediaStream | null;
  relayFrame?: string | null;
  name: string;
  color: string;
  roleLabel: string;
  isLocal: boolean;
  mirror: boolean;
  audioOn: boolean;
  videoOn: boolean;
  speaking: boolean;
  level: number;
  handRaised: boolean;
  connStatus?: PeerConnStatus;
  large?: boolean;
  onRetry?: () => void;
}) {
  const { t } = useLocale();
  const ref = useRef<HTMLVideoElement>(null);
  const [, setTrackRev] = useState(0);
  const [hasFrame, setHasFrame] = useState(false);

  useEffect(() => {
    if (!stream) return;
    const bump = () => setTrackRev((v) => v + 1);
    const playOnUnmute = () => {
      bump();
      const el = ref.current;
      if (el) {
        const p = el.play?.();
        if (p && typeof p.catch === "function") void p.catch(() => {});
      }
    };
    const tracks = stream.getTracks();
    tracks.forEach((t) => {
      t.addEventListener("unmute", playOnUnmute);
      t.addEventListener("mute", bump);
      t.addEventListener("ended", bump);
    });
    stream.addEventListener?.("addtrack", playOnUnmute);
    stream.addEventListener?.("removetrack", bump);
    return () => {
      tracks.forEach((t) => {
        t.removeEventListener("unmute", playOnUnmute);
        t.removeEventListener("mute", bump);
        t.removeEventListener("ended", bump);
      });
      stream.removeEventListener?.("addtrack", playOnUnmute);
      stream.removeEventListener?.("removetrack", bump);
    };
  }, [stream]);

  const showVideo = Boolean(
    videoOn && stream && stream.getVideoTracks().some((t) => t.readyState === "live" && t.enabled),
  );

  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    el.muted = true;
    el.setAttribute("playsinline", "");
    el.setAttribute("webkit-playsinline", "");
    if (el.srcObject !== stream) {
      el.srcObject = stream;
      setHasFrame(false);
    }
    if (!showVideo) {
      setHasFrame(false);
      return;
    }
    if (el.videoWidth > 0 && el.videoHeight > 0) {
      setHasFrame(true);
    }
    const p = el.play?.();
    if (p && typeof p.catch === "function") void p.catch(() => {});
  }, [stream, showVideo, videoOn]);

  const failed = !isLocal && connStatus === "failed";
  const reconnecting = !isLocal && connStatus === "reconnecting";
  const connecting = !isLocal && !stream && connStatus !== "connected" && !failed;
  const showRelayVideo = !isLocal && failed && videoOn && Boolean(relayFrame);
  const waitingFirstFrame = showVideo && !failed && !reconnecting && !hasFrame && !isLocal;
  const videoVisible = showVideo && !failed && (isLocal || hasFrame);
  const hasAnyVideo = videoVisible || showRelayVideo;
  const barPct = Math.min(100, Math.round((level / 70) * 100));

  return (
    <div
      className={`relative overflow-hidden rounded-xl border-2 bg-slate-950 transition ${
        large ? "h-full min-h-[180px] w-full aspect-video" : "aspect-[4/3] w-full"
      } ${
        speaking
          ? "border-emerald-400 shadow-[0_0_16px_rgba(52,211,153,0.65)]"
          : handRaised
            ? "border-amber-400 shadow-[0_0_10px_rgba(251,191,36,0.45)]"
            : failed
              ? "border-rose-500/80"
              : reconnecting
                ? "border-amber-500/70"
                : "border-slate-700/80"
      }`}
    >
      {/* Video tile is ALWAYS muted — remote audio plays exclusively through RemoteAudioSink */}
      <video
        ref={ref}
        autoPlay
        playsInline
        muted
        onLoadedData={(e) => {
          if (e.currentTarget.videoWidth > 0) setHasFrame(true);
        }}
        onPlaying={(e) => {
          if (e.currentTarget.videoWidth > 0) setHasFrame(true);
        }}
        onResize={(e) => {
          setHasFrame(e.currentTarget.videoWidth > 0 && e.currentTarget.videoHeight > 0);
        }}
        className={`h-full w-full object-cover ${mirror ? "scale-x-[-1]" : ""} ${videoVisible ? "opacity-100" : "opacity-0"}`}
      />
      {showRelayVideo && (
        <img
          src={relayFrame!}
          alt={t(`${name}'s camera`, `Camera của ${name}`)}
          className="absolute inset-0 h-full w-full object-cover"
        />
      )}
      {!hasAnyVideo && (
        <div className="absolute inset-0 flex flex-col items-center justify-center gap-1.5 bg-slate-900 px-2 text-center text-slate-200">
          <span
            className={`inline-flex items-center justify-center rounded-full font-bold text-white transition-transform ${
              large ? "h-16 w-16 text-xl" : "h-10 w-10 text-sm"
            } ${speaking ? "scale-105 ring-2 ring-emerald-400/80" : ""}`}
            style={{ backgroundColor: color || "#2563eb" }}
          >
            {initials(name)}
          </span>
          <span className={large ? "text-xs text-slate-300" : "text-[10px] text-slate-400"}>
            {failed
              ? t("Direct video blocked", "Mạng chặn video trực tiếp")
              : reconnecting
                ? t("Reconnecting…", "Đang kết nối lại…")
                : waitingFirstFrame
                  ? t("Waiting for video…", "Đang nhận hình ảnh…")
                  : connecting
                    ? t("Connecting…", "Đang kết nối…")
                    : t("Camera off", "Đã tắt camera")}
          </span>
          {failed && onRetry && (
            <div className="mt-0.5 flex flex-wrap items-center justify-center gap-1">
              <button
                type="button"
                onClick={onRetry}
                className="inline-flex items-center gap-1 rounded-md bg-sky-600 px-2 py-0.5 text-[10px] font-semibold text-white hover:bg-sky-500"
              >
                <RefreshCw size={10} /> {t("Retry", "Thử lại")}
              </button>
            </div>
          )}
        </div>
      )}
      {handRaised && (
        <span
          className="absolute left-1.5 top-1.5 rounded-full bg-amber-400 px-1.5 py-0.5 text-[10px] font-bold text-slate-950 shadow"
          title={t("Hand raised", "Đang giơ tay phát biểu")}
        >
          ✋ {t("Raised", "Giơ tay")}
        </span>
      )}
      {showRelayVideo && (
        <span
          className="absolute right-1.5 top-1.5 inline-flex items-center gap-1 rounded-full bg-amber-500/90 px-1.5 py-0.5 text-[9px] font-bold text-slate-950 shadow"
          title={t("Streaming camera & audio via server relay (4G/5G NAT bypass)", "Đang truyền camera & âm thanh qua máy chủ trung chuyển (vượt chặn 4G/5G)")}
        >
          Relay
        </span>
      )}
      {reconnecting && (
        <span
          className="absolute right-1.5 top-1.5 inline-flex items-center gap-0.5 rounded-full bg-amber-500/90 px-1.5 py-0.5 text-[9px] font-bold text-slate-950 shadow"
          title={t("Weak network — reconnecting automatically", "Tín hiệu mạng chập chờn — đang tự động kết nối lại")}
        >
          <WifiOff size={9} /> {t("Weak signal", "Mạng yếu")}
        </span>
      )}
      <div className="pointer-events-none absolute inset-x-1.5 bottom-1.5 flex items-center justify-between gap-1">
        <span className={`truncate rounded-md bg-slate-950/80 px-1.5 py-0.5 font-semibold text-white backdrop-blur-sm ${large ? "text-xs" : "text-[10px]"}`}>
          {name} {isLocal ? t("(You)", "(Bạn)") : ""} · {roleLabel}
        </span>
        <span className="rounded-md bg-slate-950/80 p-0.5 text-white backdrop-blur-sm">
          {audioOn ? (
            <Mic size={large ? 13 : 11} className={speaking ? "text-emerald-300" : "text-emerald-400"} />
          ) : (
            <MicOff size={large ? 13 : 11} className="text-rose-400" />
          )}
        </span>
      </div>
      {/* Subtle live audio level bar */}
      {audioOn && (
        <div className="pointer-events-none absolute inset-x-0 bottom-0 h-0.5 bg-slate-800/70">
          <div
            className="h-full bg-emerald-400 transition-[width] duration-150"
            style={{ width: `${speaking ? Math.max(barPct, 18) : barPct}%` }}
          />
        </div>
      )}
    </div>
  );
}

export function StudioMeet({
  jobId,
  live,
  you,
  peers,
  messages,
  planItems = [],
  onAddPlan,
  onUpdatePlan,
  onDeletePlan,
  activeModel = null,
  primaryModelTitle,
  availableModels = [],
  onSwitchModel,
  rtcPeers,
  incomingSignal = null,
  signalBusRef,
  relayBusRef,
  onSendChat,
  onRtcState,
  onRtcSignal,
  onRtcRelay,
  canLivestream = false,
  canModerate = false,
  raisedHands = [],
  onToggleHand,
  onMuteAll,
  muteAllEvent = null,
  onSyncCamera,
  followCamera = false,
  onToggleFollowCamera,
  overlayMode = "fixed",
}: StudioMeetProps) {
  const { isEn, t } = useLocale();
  const quickChips = isEn ? QUICK_CHIPS_EN : QUICK_CHIPS_VI;
  const resolvedPrimaryTitle = primaryModelTitle ?? t("Primary case", "Ca chính");
  const pos = overlayMode === "stage" ? "absolute" : "fixed";
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [drawerTab, setDrawerTab] = useState<DrawerTab>("chat");
  const [modelsOpen, setModelsOpen] = useState(false);
  const [modelSearch, setModelSearch] = useState("");
  const [planPhase, setPlanPhase] = useState<PlanPhase>(canModerate ? "osteotomy" : "note");
  const [planDraft, setPlanDraft] = useState("");
  const [sharingScreen, setSharingScreen] = useState(false);
  const screenTrackRef = useRef<MediaStreamTrack | null>(null);
  const savedCamTrackRef = useRef<MediaStreamTrack | null>(null);
  const [liveModalOpen, setLiveModalOpen] = useState(false);
  const [liveToken, setLiveToken] = useState<string | null>(null);
  const [liveBusy, setLiveBusy] = useState(false);
  const [liveError, setLiveError] = useState("");
  const [copiedLive, setCopiedLive] = useState(false);
  const [seenCount, setSeenCount] = useState(0);
  const [draft, setDraft] = useState("");
  const [inCall, setInCall] = useState(false);
  const [micOn, setMicOn] = useState(false);
  const [camOn, setCamOn] = useState(false);
  const [facingMode, setFacingMode] = useState<"user" | "environment">("user");
  const [speakerMuted, setSpeakerMuted] = useState(false);
  const [gridCollapsed, setGridCollapsed] = useState(false);
  const [gridExpanded, setGridExpanded] = useState(false);
  const [gridSide, setGridSide] = useState<"left" | "right">("left");
  const [dragOffset, setDragOffset] = useState<{ x: number; y: number }>({ x: 0, y: 0 });
  const dragRef = useRef<{ id: number; startX: number; startY: number; origX: number; origY: number } | null>(null);
  const [notice, setNotice] = useState("");
  const [localStream, setLocalStream] = useState<MediaStream | null>(null);
  const [remoteStreams, setRemoteStreams] = useState<Record<string, MediaStream>>({});
  const [relayFrames, setRelayFrames] = useState<Record<string, string>>({});
  const [connStatuses, setConnStatuses] = useState<Record<string, PeerConnStatus>>({});
  const [speakingMap, setSpeakingMap] = useState<Record<string, boolean>>({});
  const [levelMap, setLevelMap] = useState<Record<string, number>>({});
  const [audioBlocked, setAudioBlocked] = useState(false);
  const [unlockSeq, setUnlockSeq] = useState(0);
  const [relayReady, setRelayReady] = useState(false);
  const [hasRelayAudio, setHasRelayAudio] = useState(false);
  const hasRelayAudioRef = useRef(false);
  hasRelayAudioRef.current = hasRelayAudio;

  const localStreamRef = useRef<MediaStream | null>(null);
  const pcsRef = useRef<Record<string, RTCPeerConnection>>({});
  const remoteStreamsRef = useRef<Record<string, MediaStream>>({});
  remoteStreamsRef.current = remoteStreams;
  const remoteTracksRef = useRef<Record<string, MediaStreamTrack[]>>({});
  const iceQueuesRef = useRef<Record<string, RTCIceCandidateInit[]>>({});
  const restartAttemptsRef = useRef<Record<string, number>>({});
  const pendingRenegotiateRef = useRef<Record<string, boolean>>({});
  const signalChainsRef = useRef<Record<string, Promise<void>>>({});
  const pendingRelayAudioRef = useRef<Record<string, Array<{ data: string; sr: number }>>>({});
  const relayAudioTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const relayCaptureRef = useRef<{ src: MediaStreamAudioSourceNode; proc: ScriptProcessorNode; gain: GainNode } | null>(null);
  const handleSignalRef = useRef<(sig: IncomingRtcSignal) => void>(() => {});
  const liveRef = useRef(live);
  liveRef.current = live;
  const youRef = useRef(you);
  youRef.current = you;
  const analysersRef = useRef<Record<string, { source: MediaStreamAudioSourceNode; analyser: AnalyserNode; data: Uint8Array<ArrayBuffer>; trackId: string; clonedTrack?: MediaStreamTrack | null }>>({});
  const sharedAudioCtxRef = useRef<AudioContext | null>(null);
  const remoteAudioElsRef = useRef<Map<string, HTMLAudioElement>>(new Map());
  const registerAudioEl = useMemo(
    () => (conn: string, el: HTMLAudioElement | null) => {
      if (el) remoteAudioElsRef.current.set(conn, el);
      else remoteAudioElsRef.current.delete(conn);
    },
    [],
  );
  const feedRef = useRef<HTMLDivElement>(null);
  const onRtcSignalRef = useRef(onRtcSignal);
  onRtcSignalRef.current = onRtcSignal;
  const onRtcRelayRef = useRef(onRtcRelay);
  onRtcRelayRef.current = onRtcRelay;
  const relayPlayTimeRef = useRef<Record<string, number>>({});
  const speakerMutedRef = useRef(speakerMuted);
  speakerMutedRef.current = speakerMuted;
  const onRtcStateRef = useRef(onRtcState);
  onRtcStateRef.current = onRtcState;
  const micRef = useRef(micOn);
  micRef.current = micOn;
  const camRef = useRef(camOn);
  camRef.current = camOn;
  const inCallRef = useRef(inCall);
  inCallRef.current = inCall;
  const rtcPeersRef = useRef(rtcPeers);
  rtcPeersRef.current = rtcPeers;
  const lastMuteSeqRef = useRef(0);

  const chatOpen = drawerOpen && drawerTab === "chat";
  const peerMap = useMemo(() => new Map(peers.map((p) => [p.conn, p])), [peers]);
  const handSet = useMemo(() => new Set(raisedHands), [raisedHands]);
  const myHandRaised = Boolean(you && handSet.has(you));
  const currentModelLabel = activeModel?.title || resolvedPrimaryTitle;
  const currentModelId = activeModel?.job_id || jobId;
  const filteredModels = useMemo(() => {
    const q = modelSearch.trim().toLocaleLowerCase("vi");
    if (!q) return availableModels;
    return availableModels.filter((m) =>
      `${m.title} ${m.subtitle ?? ""} ${m.id}`.toLocaleLowerCase("vi").includes(q),
    );
  }, [availableModels, modelSearch]);
  const approvedPlanCount = useMemo(() => planItems.filter((p) => p.status !== "proposed").length, [planItems]);
  const unread = chatOpen ? 0 : Math.max(0, messages.length - seenCount);
  const rtcCount = Object.keys(rtcPeers).length;
  const mySpeaking = Boolean(you && inCall && micOn && speakingMap[you]);

  // Keep participant list ordered: raised hands -> active speakers/callers -> others
  const sortedPeers = useMemo(() => {
    return [...peers].sort((a, b) => {
      const ha = handSet.has(a.conn) ? 1 : 0;
      const hb = handSet.has(b.conn) ? 1 : 0;
      if (ha !== hb) return hb - ha;
      const sa = speakingMap[a.conn] ? 1 : 0;
      const sb = speakingMap[b.conn] ? 1 : 0;
      if (sa !== sb) return sb - sa;
      const ca = (a.conn === you ? inCall : a.conn in rtcPeers) ? 1 : 0;
      const cb = (b.conn === you ? inCall : b.conn in rtcPeers) ? 1 : 0;
      if (ca !== cb) return cb - ca;
      const ra = a.role === "owner" ? 2 : a.role === "editor" ? 1 : 0;
      const rb = b.role === "owner" ? 2 : b.role === "editor" ? 1 : 0;
      if (ra !== rb) return rb - ra;
      return a.name.localeCompare(b.name, "vi");
    });
  }, [peers, handSet, speakingMap, rtcPeers, inCall, you]);

  useEffect(() => {
    if (chatOpen) {
      setSeenCount(messages.length);
      if (feedRef.current) feedRef.current.scrollTop = feedRef.current.scrollHeight;
    }
  }, [chatOpen, messages.length]);

  useEffect(() => {
    if (!notice) return;
    const t = setTimeout(() => setNotice(""), 5500);
    return () => clearTimeout(t);
  }, [notice]);

  // React to host Mute-All broadcast
  useEffect(() => {
    if (!muteAllEvent || muteAllEvent.seq <= lastMuteSeqRef.current) return;
    lastMuteSeqRef.current = muteAllEvent.seq;
    if (inCallRef.current) {
      localStreamRef.current?.getAudioTracks().forEach((t) => { t.enabled = false; });
      setMicOn(false);
      onRtcStateRef.current(true, false, camRef.current);
    }
    setNotice(tx(`🔇 ${muteAllEvent.by} muted everyone in the room.`, `🔇 ${muteAllEvent.by} đã tắt mic toàn phòng.`));
  }, [muteAllEvent]);

  function playRelayAudioChunk(fromConn: string, b64: string, srRaw?: number) {
    const ctx = getSharedAudioContext();
    if (!ctx) return;
    const samples = base64ToFloat32(b64);
    if (samples.length === 0) return;
    const sr = srRaw && srRaw >= 8000 && srRaw <= 48000 ? srRaw : 16000;
    const buf = ctx.createBuffer(1, samples.length, sr);
    buf.getChannelData(0).set(samples);
    const src = ctx.createBufferSource();
    src.buffer = buf;
    src.connect(ctx.destination);
    const now = ctx.currentTime;
    let nextAt = relayPlayTimeRef.current[fromConn] ?? 0;
    if (nextAt < now || nextAt - now > 0.6) nextAt = now + 0.04;
    src.start(nextAt);
    relayPlayTimeRef.current[fromConn] = nextAt + buf.duration;
    // Drive speaking indicator for relayed voice
    let energy = 0;
    for (let i = 0; i < samples.length; i += 8) energy += Math.abs(samples[i]);
    const avg = (energy / Math.max(1, samples.length / 8)) * 255;
    setSpeakingMap((prev) => ({ ...prev, [fromConn]: avg > 10 }));
    setLevelMap((prev) => ({ ...prev, [fromConn]: Math.min(100, Math.round(avg)) }));
  }

  function flushPendingRelayAudio() {
    const ctx = sharedAudioCtxRef.current;
    if (!ctx || ctx.state !== "running" || speakerMutedRef.current) return;
    const queued = pendingRelayAudioRef.current;
    pendingRelayAudioRef.current = {};
    Object.entries(queued).forEach(([fromConn, chunks]) => {
      if (hasActiveWebRtcAudio(fromConn)) return;
      chunks.forEach((c) => {
        try { playRelayAudioChunk(fromConn, c.data, c.sr); } catch { /* noop */ }
      });
    });
  }

  function hasActiveWebRtcAudio(fromConn: string): boolean {
    const pc = pcsRef.current[fromConn];
    if (!pc) return false;
    const connected =
      pc.connectionState === "connected" ||
      pc.iceConnectionState === "connected" ||
      pc.iceConnectionState === "completed";
    if (!connected) return false;
    const trs = typeof pc.getTransceivers === "function" ? pc.getTransceivers() : [];
    if (trs.length > 0) {
      const hasReceivingAudio = trs.some((tr) => {
        if ((tr as { stopped?: boolean }).stopped) return false;
        const kind = tr.receiver?.track?.kind ?? tr.sender?.track?.kind;
        if (kind !== "audio") return false;
        const dir = tr.currentDirection;
        return dir === undefined || dir === "sendrecv" || dir === "recvonly";
      });
      if (!hasReceivingAudio) return false;
    }
    const stream = remoteStreamsRef.current[fromConn];
    if (!stream) return false;
    const hasLiveUnmutedTrack = stream
      .getAudioTracks()
      .some((t) => t.readyState === "live" && t.enabled !== false && !(t as { muted?: boolean }).muted);
    if (!hasLiveUnmutedTrack) return false;
    const el = remoteAudioElsRef.current.get(fromConn);
    if (!el || el.paused || el.muted) return false;
    // Firefox sets RTCRtpReceiver.track.muted=false immediately even with 0 incoming RTP frames;
    // verify actual media playout progress when real transceivers are present.
    if (trs.length > 0 && !(el.currentTime > 0.05)) return false;
    return true;
  }

  function playAllRemoteAudioSync() {
    const muted = speakerMutedRef.current;
    let anyBlocked = false;
    remoteAudioElsRef.current.forEach((el) => {
      el.muted = muted;
      if (el.srcObject && !muted) {
        const p = el.play?.();
        if (p && typeof p.catch === "function") {
          void p.catch(() => {
            anyBlocked = true;
            setAudioBlocked(true);
          });
        }
      }
    });
    if (!anyBlocked) setAudioBlocked(false);
    const ctx = getSharedAudioContext();
    if (ctx && (ctx.state as string) !== "running") {
      void ctx.resume().then(() => {
        setAudioBlocked(false);
        flushPendingRelayAudio();
      }).catch(() => {
        if (hasRelayAudioRef.current || Object.keys(rtcPeersRef.current).some((c) => c !== youRef.current)) {
          setAudioBlocked(true);
        }
      });
    } else if (ctx && ctx.state === "running") {
      flushPendingRelayAudio();
    }
  }

  function getSharedAudioContext(): AudioContext | null {
    const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
    if (!AudioCtx) return null;
    if (!sharedAudioCtxRef.current || sharedAudioCtxRef.current.state === "closed") {
      try {
        const ctx = new AudioCtx();
        ctx.onstatechange = () => {
          const st = ctx.state as string;
          if (liveRef.current && !speakerMutedRef.current && (st === "suspended" || st === "interrupted")) {
            void ctx.resume?.().catch(() => {});
          }
        };
        sharedAudioCtxRef.current = ctx;
      } catch {
        return null;
      }
    }
    return sharedAudioCtxRef.current;
  }

  function disposeAnalyser(conn: string) {
    const a = analysersRef.current[conn];
    if (!a) return;
    try { a.source.disconnect(); } catch { /* noop */ }
    try { a.analyser.disconnect(); } catch { /* noop */ }
    try { a.clonedTrack?.stop?.(); } catch { /* noop */ }
    delete analysersRef.current[conn];
  }

  function attachAnalyser(conn: string, stream: MediaStream) {
    try {
      const audioTrack = stream.getAudioTracks()[0];
      if (!audioTrack) return;
      const existing = analysersRef.current[conn];
      if (existing) {
        if (existing.trackId === audioTrack.id) {
          const ctx = sharedAudioCtxRef.current;
          if (ctx && ctx.state === "suspended") void ctx.resume().catch(() => {});
          return;
        }
        disposeAnalyser(conn);
      }
      const isRemote = conn !== youRef.current;
      // Never wrap a live remote WebRTC track directly in createMediaStreamSource —
      // on WebKit/Safari and some Chromium builds it silences <audio srcObject> output.
      let clonedTrack: MediaStreamTrack | null = null;
      let trackForAnalyser: MediaStreamTrack;
      if (typeof audioTrack.clone === "function") {
        clonedTrack = audioTrack.clone();
        trackForAnalyser = clonedTrack;
      } else if (isRemote) {
        return;
      } else {
        trackForAnalyser = audioTrack;
      }
      const ctx = getSharedAudioContext();
      if (!ctx) {
        try { clonedTrack?.stop?.(); } catch { /* noop */ }
        return;
      }
      const source = ctx.createMediaStreamSource(new MediaStream([trackForAnalyser]));
      const analyser = ctx.createAnalyser();
      analyser.fftSize = 256;
      source.connect(analyser);
      analysersRef.current[conn] = {
        source,
        analyser,
        data: new Uint8Array(analyser.frequencyBinCount),
        trackId: audioTrack.id,
        clonedTrack,
      };
    } catch {
      /* ignore audio context restrictions */
    }
  }

  function syncReceiverTracks(remoteConn: string, pc: RTCPeerConnection, extraTracks: MediaStreamTrack[] = []) {
    const prevTracks = remoteTracksRef.current[remoteConn] ?? [];
    const extraTrackIds = new Set(extraTracks.filter(Boolean).map((t) => t.id));
    const trs = typeof pc.getTransceivers === "function" ? pc.getTransceivers() : [];
    const receiverTracks = trs.length > 0
      ? trs
          .filter((tr) => {
            if ((tr as { stopped?: boolean }).stopped) return false;
            const track = tr.receiver?.track;
            if (!track) return false;
            if (extraTrackIds.has(track.id)) return true;
            const dir = tr.currentDirection;
            return dir !== "sendonly" && dir !== "inactive" && dir !== "stopped";
          })
          .map((tr) => tr.receiver.track)
          .filter((t): t is MediaStreamTrack => Boolean(t))
      : (typeof pc.getReceivers === "function"
          ? pc.getReceivers().map((r) => r.track).filter((t): t is MediaStreamTrack => Boolean(t))
          : []);
    const byId = new Map<string, MediaStreamTrack>();
    [...prevTracks, ...receiverTracks, ...extraTracks].forEach((t) => {
      if (t && t.readyState !== "ended") byId.set(t.id, t);
    });
    const merged = Array.from(byId.values());
    if (merged.length === 0) return;
    const prevIds = prevTracks.map((t) => t.id).sort().join(",");
    const nextIds = merged.map((t) => t.id).sort().join(",");
    remoteTracksRef.current[remoteConn] = merged;
    if (prevIds !== nextIds || extraTracks.length > 0) {
      const fresh = new MediaStream(merged);
      attachAnalyser(remoteConn, fresh);
      setRemoteStreams((prev) => ({ ...prev, [remoteConn]: fresh }));
    } else {
      // Unified Plan reuses receiver track IDs on recvonly -> sendrecv upgrades; nudge paused audio elements.
      const el = remoteAudioElsRef.current.get(remoteConn);
      if (el && el.srcObject && el.paused && !speakerMutedRef.current) {
        const p = el.play?.();
        if (p && typeof p.catch === "function") {
          void p.catch(() => setAudioBlocked(true));
        }
      }
    }
  }

  function flushIceQueue(conn: string, pc: RTCPeerConnection) {
    const queue = iceQueuesRef.current[conn];
    if (!queue || queue.length === 0) return;
    iceQueuesRef.current[conn] = [];
    queue.forEach((cand) => {
      void pc.addIceCandidate(new RTCIceCandidate(cand)).catch(() => {});
    });
  }

  function closePeer(conn: string) {
    const pc = pcsRef.current[conn];
    if (pc) {
      try { pc.close(); } catch { /* noop */ }
      delete pcsRef.current[conn];
    }
    delete remoteTracksRef.current[conn];
    delete iceQueuesRef.current[conn];
    delete restartAttemptsRef.current[conn];
    delete pendingRenegotiateRef.current[conn];
    delete signalChainsRef.current[conn];
    delete pendingRelayAudioRef.current[conn];
    disposeAnalyser(conn);
    setRemoteStreams((prev) => {
      if (!(conn in prev)) return prev;
      const next = { ...prev };
      delete next[conn];
      return next;
    });
    setRelayFrames((prev) => {
      if (!(conn in prev)) return prev;
      const next = { ...prev };
      delete next[conn];
      return next;
    });
    delete relayPlayTimeRef.current[conn];
    setConnStatuses((prev) => {
      if (!(conn in prev)) return prev;
      const next = { ...prev };
      delete next[conn];
      return next;
    });
    setSpeakingMap((prev) => {
      if (!(conn in prev)) return prev;
      const next = { ...prev };
      delete next[conn];
      return next;
    });
    setLevelMap((prev) => {
      if (!(conn in prev)) return prev;
      const next = { ...prev };
      delete next[conn];
      return next;
    });
  }

  function ensurePc(remoteConn: string, recvOnlyIfNoLocal = false): RTCPeerConnection {
    if (pcsRef.current[remoteConn]) return pcsRef.current[remoteConn];
    const pc = new RTCPeerConnection(RTC_CONFIG);
    pcsRef.current[remoteConn] = pc;
    setConnStatuses((prev) => ({ ...prev, [remoteConn]: "connecting" }));

    const ls = localStreamRef.current;
    if (ls) {
      ls.getTracks().forEach((track) => pc.addTrack(track, ls));
    } else if (recvOnlyIfNoLocal && typeof pc.addTransceiver === "function") {
      pc.addTransceiver("audio", { direction: "recvonly" });
      pc.addTransceiver("video", { direction: "recvonly" });
    }
    pc.onicecandidate = (e) => {
      if (e.candidate) onRtcSignalRef.current(remoteConn, "candidate", e.candidate.toJSON() as Record<string, unknown>);
    };
    pc.ontrack = (e) => {
      // Accumulate tracks cleanly per peer so audio/video arriving separately never drop each other.
      const incoming = e.streams?.[0]?.getTracks() ?? [];
      syncReceiverTracks(remoteConn, pc, [...incoming, e.track]);
    };
    const handleState = () => {
      const state = pc.connectionState;
      const iceState = pc.iceConnectionState;
      if (state === "connected" || iceState === "connected" || iceState === "completed") {
        restartAttemptsRef.current[remoteConn] = 0;
        syncReceiverTracks(remoteConn, pc);
        setConnStatuses((prev) => ({ ...prev, [remoteConn]: "connected" }));
        setRelayFrames((prev) => {
          if (!(remoteConn in prev)) return prev;
          const next = { ...prev };
          delete next[remoteConn];
          return next;
        });
      } else if (state === "disconnected" || iceState === "disconnected") {
        setConnStatuses((prev) => ({ ...prev, [remoteConn]: "reconnecting" }));
      } else if (state === "failed" || iceState === "failed") {
        const attempts = restartAttemptsRef.current[remoteConn] ?? 0;
        if (attempts < 1 && typeof pc.restartIce === "function") {
          restartAttemptsRef.current[remoteConn] = attempts + 1;
          setConnStatuses((prev) => ({ ...prev, [remoteConn]: "reconnecting" }));
          try {
            pc.restartIce();
            void pc
              .createOffer({ iceRestart: true })
              .then((offer) => pc.setLocalDescription(offer).then(() => offer))
              .then((offer) => onRtcSignalRef.current(remoteConn, "offer", serializeDesc(offer)))
              .catch((err) => {
                console.warn("[Reface RTC] ICE restart failed:", err);
                setConnStatuses((prev) => ({ ...prev, [remoteConn]: "failed" }));
              });
          } catch {
            setConnStatuses((prev) => ({ ...prev, [remoteConn]: "failed" }));
          }
        } else {
          // Keep the tile visible with a clear Retry / Jitsi fallback instead of silently disappearing.
          setConnStatuses((prev) => ({ ...prev, [remoteConn]: "failed" }));
        }
      } else if (state === "closed") {
        closePeer(remoteConn);
      }
    };
    pc.onconnectionstatechange = handleState;
    pc.oniceconnectionstatechange = handleState;
    pc.onsignalingstatechange = () => {
      if (pc.signalingState === "stable") flushPendingRenegotiation(remoteConn, pc);
    };
    return pc;
  }

  function enableReceiveOnTransceivers(pc: RTCPeerConnection) {
    if (typeof pc.getTransceivers !== "function") return;
    pc.getTransceivers().forEach((tr) => {
      if ((tr as { stopped?: boolean }).stopped) return;
      try {
        if (tr.direction === "sendonly") tr.direction = "sendrecv";
        else if (tr.direction === "inactive") tr.direction = "recvonly";
      } catch { /* noop */ }
    });
  }

  function sendOffer(remoteConn: string, recvOnlyIfNoLocal = false) {
    const pc = ensurePc(remoteConn, recvOnlyIfNoLocal);
    enableReceiveOnTransceivers(pc);
    void pc
      .createOffer()
      .then((offer) => pc.setLocalDescription(offer).then(() => offer))
      .then((offer) => onRtcSignalRef.current(remoteConn, "offer", serializeDesc(offer)))
      .catch((err) => console.warn("[Reface RTC] createOffer failed:", err));
  }

  function retryPeer(conn: string) {
    closePeer(conn);
    if (!live || !you) return;
    sendOffer(conn, !inCallRef.current);
  }

  function flushPendingRenegotiation(conn: string, pc: RTCPeerConnection) {
    if (!pendingRenegotiateRef.current[conn] || pc.signalingState !== "stable") return;
    delete pendingRenegotiateRef.current[conn];
    sendOffer(conn);
  }

  async function ensureLocalTracksOnPc(pc: RTCPeerConnection, ls: MediaStream) {
    const transceivers = (typeof pc.getTransceivers === "function" ? pc.getTransceivers() : []).filter(
      (tr) => !(tr as { stopped?: boolean }).stopped,
    );
    const replacements: Promise<unknown>[] = [];
    ls.getTracks().forEach((track) => {
      const existing = transceivers.find(
        (tr) => (tr.sender?.track?.kind ?? tr.receiver?.track?.kind) === track.kind,
      );
      if (existing) {
        try { existing.direction = "sendrecv"; } catch { /* noop */ }
        if (typeof (existing.sender as { setStreams?: (...s: MediaStream[]) => void } | undefined)?.setStreams === "function") {
          try { (existing.sender as { setStreams: (...s: MediaStream[]) => void }).setStreams(ls); } catch { /* noop */ }
        }
        if (typeof existing.sender?.replaceTrack === "function" && existing.sender.track !== track) {
          replacements.push(existing.sender.replaceTrack(track).catch(() => {}));
        }
      } else {
        pc.addTrack(track, ls);
      }
    });
    if (replacements.length > 0) await Promise.all(replacements);
  }

  async function upgradePeerWithLocalStream(conn: string, pc: RTCPeerConnection, ls: MediaStream) {
    if (pc.connectionState === "failed" || pc.connectionState === "closed" || pc.iceConnectionState === "failed") {
      closePeer(conn);
      sendOffer(conn);
      return;
    }
    await ensureLocalTracksOnPc(pc, ls);
    if (pcsRef.current[conn] !== pc) return;
    if (pc.signalingState !== "stable") {
      pendingRenegotiateRef.current[conn] = true;
      return;
    }
    sendOffer(conn);
  }

  // Deterministic offers + Auto Listen-Only ("Nghe & Xem ngay") for viewers/QR guests
  useEffect(() => {
    if (!live || !you) return;
    const fallbackTimers: ReturnType<typeof setTimeout>[] = [];
    Object.keys(rtcPeers).forEach((conn) => {
      if (conn === you || pcsRef.current[conn]) return;
      if (inCall) {
        if (you > conn) {
          sendOffer(conn);
        } else {
          // Safety net: if the peer with higher conn id never sends an offer, initiate after 1.8s.
          fallbackTimers.push(
            setTimeout(() => {
              if (liveRef.current && inCallRef.current && !pcsRef.current[conn]) {
                sendOffer(conn);
              }
            }, 1800),
          );
        }
      } else {
        sendOffer(conn, true);
      }
    });
    // Keep listen-only viewer PCs alive as long as they remain in the room (`peerMap`).
    Object.keys(pcsRef.current).forEach((conn) => {
      if (!(conn in rtcPeers) && !peerMap.has(conn)) closePeer(conn);
    });
    return () => {
      fallbackTimers.forEach((id) => clearTimeout(id));
    };
  }, [live, inCall, you, rtcPeers, peerMap]);

  // Re-announce active mic/cam state after any WebSocket reconnect so remote peers never go stale.
  useEffect(() => {
    if (live && you && inCallRef.current) {
      onRtcStateRef.current(true, micRef.current, camRef.current);
    }
  }, [live, you]);

  // Process every incoming WebRTC signal strictly FIFO per peer (never dropped by React batching).
  handleSignalRef.current = (sig: IncomingRtcSignal) => {
    const myConn = youRef.current;
    if (!myConn || sig.from === myConn) return;
    const { from, kind, payload } = sig;
    if (kind === "leave") {
      closePeer(from);
      return;
    }
    if (!liveRef.current || !payload) return;
    const prev = signalChainsRef.current[from] ?? Promise.resolve();
    signalChainsRef.current[from] = prev
      .then(async () => {
        if (kind === "offer") {
          const pc = ensurePc(from, !inCallRef.current);
          const polite = myConn < from;
          if (pc.signalingState !== "stable") {
            if (!polite) return;
            try { await pc.setLocalDescription({ type: "rollback" } as RTCSessionDescriptionInit); } catch { /* noop */ }
          }
          await pc.setRemoteDescription(new RTCSessionDescription(payload as unknown as RTCSessionDescriptionInit));
          flushIceQueue(from, pc);
          if (localStreamRef.current) {
            await ensureLocalTracksOnPc(pc, localStreamRef.current);
          }
          // Ensure Unified Plan answerer accepts incoming audio/video when a recvonly viewer turns on Mic/Cam later.
          enableReceiveOnTransceivers(pc);
          const ans = await pc.createAnswer();
          await pc.setLocalDescription(ans);
          syncReceiverTracks(from, pc);
          onRtcSignalRef.current(from, "answer", serializeDesc(ans));
          flushPendingRenegotiation(from, pc);
        } else if (kind === "answer") {
          const pc = pcsRef.current[from];
          if (!pc) return;
          if (pc.signalingState !== "have-local-offer" && pc.signalingState !== "stable") return;
          if (pc.signalingState === "stable" && pc.remoteDescription?.type) return;
          await pc.setRemoteDescription(new RTCSessionDescription(payload as unknown as RTCSessionDescriptionInit));
          flushIceQueue(from, pc);
          syncReceiverTracks(from, pc);
          flushPendingRenegotiation(from, pc);
        } else if (kind === "candidate") {
          const pc = pcsRef.current[from];
          const candInit = payload as unknown as RTCIceCandidateInit;
          if (pc && pc.remoteDescription && pc.remoteDescription.type) {
            await pc.addIceCandidate(new RTCIceCandidate(candInit)).catch((err) => {
              console.warn("[Reface RTC] addIceCandidate failed:", err);
            });
          } else {
            if (!iceQueuesRef.current[from]) iceQueuesRef.current[from] = [];
            if (iceQueuesRef.current[from].length < 128) {
              iceQueuesRef.current[from].push(candInit);
            }
          }
        }
      })
      .catch((err) => {
        console.warn("[Reface RTC] signal failed:", kind, err);
      });
  };

  useEffect(() => {
    if (!signalBusRef) return;
    signalBusRef.current = (sig) => handleSignalRef.current(sig);
    return () => {
      signalBusRef.current = null;
    };
  }, [signalBusRef]);

  // Receive fallback WS media relay (video JPEG + 16kHz PCM16 voice) when 5G/NAT blocks direct P2P.
  useEffect(() => {
    if (!relayBusRef) return;
    relayBusRef.current = (pkt) => {
      const myConn = youRef.current;
      if (!myConn || pkt.from === myConn || !liveRef.current) return;
      if (pkt.kind === "video") {
        if (!pkt.data.startsWith("data:image/jpeg;base64,")) return;
        setRelayFrames((prev) => (prev[pkt.from] === pkt.data ? prev : { ...prev, [pkt.from]: pkt.data }));
      } else if (pkt.kind === "audio") {
        setHasRelayAudio(true);
        if (relayAudioTimerRef.current) clearTimeout(relayAudioTimerRef.current);
        relayAudioTimerRef.current = setTimeout(() => setHasRelayAudio(false), 4000);
        if (speakerMutedRef.current) return;
        // Zero-echo guard: skip relayed PCM when direct WebRTC audio is live and playing.
        if (hasActiveWebRtcAudio(pkt.from)) return;
        try {
          const ctx = getSharedAudioContext();
          if (!ctx) return;
          const sr = pkt.sr && pkt.sr >= 8000 && pkt.sr <= 48000 ? pkt.sr : 16000;
          if (ctx.state === "suspended") {
            setAudioBlocked(true);
            const buf = pendingRelayAudioRef.current[pkt.from] ?? [];
            buf.push({ data: pkt.data, sr });
            if (buf.length > 3) buf.splice(0, buf.length - 3);
            pendingRelayAudioRef.current[pkt.from] = buf;
            void ctx.resume().then(() => {
              setAudioBlocked(false);
              flushPendingRelayAudio();
            }).catch(() => {});
            return;
          }
          playRelayAudioChunk(pkt.from, pkt.data, sr);
        } catch { /* ignore malformed relay chunk */ }
      }
    };
    return () => {
      relayBusRef.current = null;
      if (relayAudioTimerRef.current) {
        clearTimeout(relayAudioTimerRef.current);
        relayAudioTimerRef.current = null;
      }
    };
  }, [relayBusRef]);

  // Proactive fast fallback:
  // - Audio WS relay runs immediately (0ms) whenever mic is ON and anyone else is in the room,
  //   reusing the already-unlocked shared AudioContext (fixes iOS/mobile suspended capture & Firefox one-way P2P).
  // - Video WS relay activates immediately on failed/reconnecting, or after 2.2s if any peer isn't connected.
  const remotePeerConns = useMemo(
    () => peers.filter((p) => p.conn !== you).map((p) => p.conn),
    [peers, you],
  );
  const hasDegradedRemotePeer = remotePeerConns.some(
    (c) => connStatuses[c] === "failed" || connStatuses[c] === "reconnecting",
  );
  const hasUnconnectedRemotePeer = remotePeerConns.some((c) => connStatuses[c] !== "connected");
  const audioRelayActive = Boolean(live && inCall && micOn && remotePeerConns.length > 0);

  useEffect(() => {
    if (!live || !inCall || !camOn || !hasUnconnectedRemotePeer) {
      setRelayReady(false);
      return;
    }
    if (hasDegradedRemotePeer) {
      setRelayReady(true);
      return;
    }
    const timer = setTimeout(() => setRelayReady(true), 2200);
    return () => clearTimeout(timer);
  }, [live, inCall, camOn, hasUnconnectedRemotePeer, hasDegradedRemotePeer]);

  // 1. Video relay loop (~5.5 fps, 288x216 JPEG q=0.55)
  useEffect(() => {
    if (!live || !inCall || !camOn || !relayReady || !onRtcRelayRef.current) return;
    let stopped = false;
    let vidTimer: ReturnType<typeof setInterval> | null = null;
    let offVideo: HTMLVideoElement | null = null;
    const ls = localStreamRef.current;
    if (ls && ls.getVideoTracks().some((t) => t.readyState === "live" && t.enabled)) {
      offVideo = document.createElement("video");
      offVideo.muted = true;
      offVideo.playsInline = true;
      offVideo.srcObject = ls;
      void offVideo.play?.()?.catch(() => {});
      const canvas = document.createElement("canvas");
      canvas.width = 288;
      canvas.height = 216;
      const ctx2d = canvas.getContext("2d");
      vidTimer = setInterval(() => {
        if (stopped || !camRef.current || !offVideo || !ctx2d || !onRtcRelayRef.current) return;
        if (offVideo.readyState < 2 || offVideo.videoWidth === 0 || offVideo.videoHeight === 0) return;
        const aspect = offVideo.videoWidth / offVideo.videoHeight;
        let dw = canvas.width;
        let dh = Math.round(dw / Math.max(0.2, aspect));
        if (dh > canvas.height) {
          dh = canvas.height;
          dw = Math.round(dh * aspect);
        }
        const ox = Math.floor((canvas.width - dw) / 2);
        const oy = Math.floor((canvas.height - dh) / 2);
        ctx2d.fillStyle = "#020617";
        ctx2d.fillRect(0, 0, canvas.width, canvas.height);
        ctx2d.drawImage(offVideo, ox, oy, dw, dh);
        const dataUrl = canvas.toDataURL("image/jpeg", 0.55);
        if (dataUrl.length <= 60000) {
          onRtcRelayRef.current("*", "video", dataUrl);
        }
      }, 180);
    }
    return () => {
      stopped = true;
      if (vidTimer) clearInterval(vidTimer);
      if (offVideo) offVideo.srcObject = null;
    };
  }, [live, inCall, camOn, relayReady, localStream]);

  // 2. Audio relay capture (16kHz mono PCM16, 2048-sample chunks ~128ms) reusing the unlocked shared AudioContext
  useEffect(() => {
    if (!audioRelayActive || !onRtcRelayRef.current) return;
    const ls = localStreamRef.current;
    const audioTrack = ls?.getAudioTracks().find((t) => t.readyState === "live" && t.enabled);
    if (!audioTrack) return;
    let stopped = false;
    let silentChunks = 0;
    let capSrc: MediaStreamAudioSourceNode | null = null;
    let capProc: ScriptProcessorNode | null = null;
    let silentGain: GainNode | null = null;
    try {
      const capCtx = getSharedAudioContext();
      if (capCtx && typeof capCtx.createScriptProcessor === "function") {
        if ((capCtx.state as string) !== "running") {
          void capCtx.resume?.().catch(() => {});
        }
        capSrc = capCtx.createMediaStreamSource(new MediaStream([audioTrack]));
        capProc = capCtx.createScriptProcessor(2048, 1, 1);
        silentGain = capCtx.createGain();
        silentGain.gain.value = 0;
        capProc.onaudioprocess = (e) => {
          if (stopped || !micRef.current || !onRtcRelayRef.current || capCtx.state === "closed") return;
          const pcm = e.inputBuffer.getChannelData(0);
          let peak = 0;
          for (let i = 0; i < pcm.length; i++) {
            const v = Math.abs(pcm[i]);
            if (v > peak) peak = v;
          }
          // Light silence gate: always transmit speech, word tails (3 chunks), and initial warmup frames.
          if (peak >= 0.0012) {
            silentChunks = 0;
          } else {
            silentChunks += 1;
            if (silentChunks > 3) return;
          }
          const b64 = pcm16ToBase64(pcm, capCtx.sampleRate, 16000);
          if (b64.length <= 60000) {
            onRtcRelayRef.current("*", "audio", b64, 16000);
          }
        };
        capSrc.connect(capProc);
        capProc.connect(silentGain);
        silentGain.connect(capCtx.destination);
        relayCaptureRef.current = { src: capSrc, proc: capProc, gain: silentGain };
      }
    } catch { /* ignore if audio capture restricted */ }

    return () => {
      stopped = true;
      try { capProc?.disconnect(); } catch { /* noop */ }
      try { capSrc?.disconnect(); } catch { /* noop */ }
      try { silentGain?.disconnect(); } catch { /* noop */ }
      if (relayCaptureRef.current?.proc === capProc) {
        relayCaptureRef.current = null;
      }
    };
  }, [audioRelayActive, localStream]);

  useEffect(() => {
    if (!incomingSignal) return;
    handleSignalRef.current(incomingSignal);
  }, [incomingSignal]);

  // Active-speaker & level detector
  useEffect(() => {
    if (!live || (!inCall && rtcCount === 0)) return;
    const id = setInterval(() => {
      const nextSpeak: Record<string, boolean> = {};
      const nextLevel: Record<string, number> = {};
      Object.entries(analysersRef.current).forEach(([conn, a]) => {
        try {
          a.analyser.getByteFrequencyData(a.data);
          let sum = 0;
          for (let i = 0; i < a.data.length; i++) sum += a.data[i];
          const avg = sum / a.data.length;
          const muted = conn === you ? !micRef.current : rtcPeersRef.current[conn]?.audio === false;
          nextLevel[conn] = muted ? 0 : avg;
          nextSpeak[conn] = !muted && avg > 16;
        } catch {
          nextLevel[conn] = 0;
          nextSpeak[conn] = false;
        }
      });
      setSpeakingMap(nextSpeak);
      setLevelMap(nextLevel);
    }, 180);
    return () => clearInterval(id);
  }, [live, inCall, rtcCount, you]);

  // Clean up on unmount
  useEffect(() => {
    return () => {
      if (relayAudioTimerRef.current) {
        clearTimeout(relayAudioTimerRef.current);
        relayAudioTimerRef.current = null;
      }
      Object.keys(pcsRef.current).forEach(closePeer);
      Object.keys(analysersRef.current).forEach(disposeAnalyser);
      if (sharedAudioCtxRef.current && sharedAudioCtxRef.current.state !== "closed") {
        try { void sharedAudioCtxRef.current.close(); } catch { /* noop */ }
        sharedAudioCtxRef.current = null;
      }
      if (localStreamRef.current) {
        localStreamRef.current.getTracks().forEach((t) => { try { t.stop(); } catch { /* noop */ } });
        localStreamRef.current = null;
      }
    };
  }, []);

  function unlockAudio() {
    setAudioBlocked(false);
    setSpeakerMuted(false);
    speakerMutedRef.current = false;
    // Play synchronously within the user gesture stack so iOS/iPadOS Safari allows output immediately.
    remoteAudioElsRef.current.forEach((el) => {
      el.muted = false;
      if (el.srcObject) {
        const p = el.play?.();
        if (p && typeof p.catch === "function") {
          void p.catch(() => setAudioBlocked(true));
        }
      }
    });
    const ctx = getSharedAudioContext();
    if (ctx && ctx.state === "suspended") {
      void ctx.resume().then(() => {
        setAudioBlocked(false);
        flushPendingRelayAudio();
      }).catch(() => {});
    } else if (ctx && ctx.state === "running") {
      flushPendingRelayAudio();
    }
    setUnlockSeq((s) => s + 1);
  }

  async function joinCall(wantAudio: boolean, wantVideo: boolean) {
    if (!live) {
      setNotice(tx("Not connected to the live room.", "Chưa kết nối phòng trực tuyến."));
      return;
    }
    if (!navigator.mediaDevices?.getUserMedia) {
      setNotice(tx("HTTPS or localhost is required to enable Mic/Camera.", "Trình duyệt cần HTTPS hoặc localhost để bật Mic/Webcam."));
      return;
    }
    // Synchronously unlock any remote <audio> elements & shared AudioContext inside this tap gesture (iOS Safari!).
    playAllRemoteAudioSync();
    try {
      let stream: MediaStream;
      let nextAudio = wantAudio;
      let nextVideo = wantVideo;
      const audioConstraint: MediaTrackConstraints = {
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
      };
      try {
        stream = await navigator.mediaDevices.getUserMedia({
          audio: audioConstraint,
          video: wantVideo ? { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: { ideal: facingMode } } : false,
        });
        nextVideo = wantVideo && stream.getVideoTracks().length > 0;
      } catch (err) {
        if (wantVideo) {
          // Retry with unconstrained camera (fixes OverconstrainedError on some iPads/Android tablets) before audio-only.
          try {
            stream = await navigator.mediaDevices.getUserMedia({ audio: audioConstraint, video: true });
            nextVideo = stream.getVideoTracks().length > 0;
          } catch {
            stream = await navigator.mediaDevices.getUserMedia({ audio: audioConstraint, video: false });
            nextAudio = true;
            nextVideo = false;
            setNotice(tx("Camera unavailable — joined with voice only.", "Không mở được camera — đã vào bằng giọng nói."));
          }
        } else {
          throw err;
        }
      }
      stream.getAudioTracks().forEach((t) => { t.enabled = nextAudio; });
      stream.getVideoTracks().forEach((t) => { t.enabled = nextVideo; });
      // Re-resume shared AudioContext right after getUserMedia switches iOS AVAudioSession to PlayAndRecord.
      const unlockedCtx = getSharedAudioContext();
      if (unlockedCtx && (unlockedCtx.state as string) !== "running") {
        void unlockedCtx.resume?.().then(() => {
          setAudioBlocked(false);
          flushPendingRelayAudio();
        }).catch(() => {});
      }
      localStreamRef.current = stream;
      setLocalStream(stream);
      micRef.current = nextAudio;
      camRef.current = nextVideo;
      inCallRef.current = true;
      setMicOn(nextAudio);
      setCamOn(nextVideo);
      setInCall(true);
      setGridCollapsed(false);
      setAudioBlocked(false);
      setUnlockSeq((s) => s + 1);
      if (you) attachAnalyser(you, stream);
      await Promise.all(
        Object.entries(pcsRef.current).map(([conn, pc]) => upgradePeerWithLocalStream(conn, pc, stream)),
      );
      onRtcStateRef.current(true, nextAudio, nextVideo);
    } catch (err) {
      setNotice(mediaErrorMessage(err));
    }
  }

  async function toggleMic() {
    if (!inCall) {
      await joinCall(true, false);
      return;
    }
    const next = !micRef.current;
    micRef.current = next;
    localStreamRef.current?.getAudioTracks().forEach((t) => { t.enabled = next; });
    setMicOn(next);
    onRtcStateRef.current(true, next, camRef.current);
  }

  async function toggleCam() {
    if (!inCall) {
      await joinCall(true, true);
      return;
    }
    const ls = localStreamRef.current;
    if (!camRef.current && ls && ls.getVideoTracks().length === 0) {
      playAllRemoteAudioSync();
      try {
        let vs: MediaStream;
        try {
          vs = await navigator.mediaDevices.getUserMedia({
            video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: { ideal: facingMode } },
          });
        } catch {
          vs = await navigator.mediaDevices.getUserMedia({ video: true });
        }
        const vt = vs.getVideoTracks()[0];
        if (vt) {
          const unlockedCtx = getSharedAudioContext();
          if (unlockedCtx && (unlockedCtx.state as string) !== "running") {
            void unlockedCtx.resume?.().then(() => {
              setAudioBlocked(false);
              flushPendingRelayAudio();
            }).catch(() => {});
          }
          // Build a fresh MediaStream reference so VideoTile re-binds srcObject and paints immediately.
          const refreshed = new MediaStream([...ls.getTracks(), vt]);
          localStreamRef.current = refreshed;
          setLocalStream(refreshed);
          setGridCollapsed(false);
          camRef.current = true;
          await Promise.all(
            Object.entries(pcsRef.current).map(([conn, pc]) => upgradePeerWithLocalStream(conn, pc, refreshed)),
          );
          setCamOn(true);
          onRtcStateRef.current(true, micRef.current, true);
          return;
        }
      } catch (err) {
        setNotice(mediaErrorMessage(err));
        return;
      }
    }
    const next = !camRef.current;
    camRef.current = next;
    ls?.getVideoTracks().forEach((t) => { t.enabled = next; });
    if (next) setGridCollapsed(false);
    setCamOn(next);
    onRtcStateRef.current(true, micRef.current, next);
  }

  async function flipCamera() {
    if (!inCall || !navigator.mediaDevices?.getUserMedia) return;
    const nextFacing = facingMode === "user" ? "environment" : "user";
    try {
      const vs = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: nextFacing },
      });
      const newTrack = vs.getVideoTracks()[0];
      if (!newTrack) return;
      const old = localStreamRef.current;
      const audioTracks = old ? old.getAudioTracks() : [];
      old?.getVideoTracks().forEach((t) => { try { t.stop(); } catch { /* noop */ } });
      const refreshed = new MediaStream([...audioTracks, newTrack]);
      localStreamRef.current = refreshed;
      setLocalStream(refreshed);
      setFacingMode(nextFacing);
      camRef.current = true;
      setCamOn(true);
      Object.entries(pcsRef.current).forEach(([conn, pc]) => {
        void upgradePeerWithLocalStream(conn, pc, refreshed);
      });
      onRtcStateRef.current(true, micRef.current, true);
    } catch (err) {
      setNotice(mediaErrorMessage(err));
    }
  }

  function stopScreenShare() {
    const st = screenTrackRef.current;
    screenTrackRef.current = null;
    if (st) {
      st.onended = null;
      try { st.stop(); } catch { /* noop */ }
    }
    setSharingScreen(false);
    const old = localStreamRef.current;
    if (!old) return;
    const audioTracks = old.getAudioTracks();
    const restoreCam = savedCamTrackRef.current;
    savedCamTrackRef.current = null;
    if (restoreCam && restoreCam.readyState === "live") {
      restoreCam.enabled = true;
      const refreshed = new MediaStream([...audioTracks, restoreCam]);
      localStreamRef.current = refreshed;
      setLocalStream(refreshed);
      camRef.current = true;
      setCamOn(true);
      Object.entries(pcsRef.current).forEach(([conn, pc]) => {
        void upgradePeerWithLocalStream(conn, pc, refreshed);
      });
      onRtcStateRef.current(true, micRef.current, true);
    } else {
      const refreshed = new MediaStream([...audioTracks]);
      localStreamRef.current = refreshed;
      setLocalStream(refreshed);
      camRef.current = false;
      setCamOn(false);
      onRtcStateRef.current(true, micRef.current, false);
    }
  }

  async function toggleScreenShare() {
    if (sharingScreen) {
      stopScreenShare();
      return;
    }
    if (!live) {
      setNotice(tx("Not connected to the live room.", "Chưa kết nối phòng trực tuyến."));
      return;
    }
    if (!navigator.mediaDevices?.getDisplayMedia) {
      setNotice(tx("Screen sharing is not supported in this browser.", "Trình duyệt này chưa hỗ trợ chia sẻ màn hình."));
      return;
    }
    try {
      const display = await navigator.mediaDevices.getDisplayMedia({ video: true, audio: false });
      const screenTrack = display.getVideoTracks()[0];
      if (!screenTrack) return;
      screenTrackRef.current = screenTrack;
      const current = localStreamRef.current;
      const prevCam = current?.getVideoTracks()[0] ?? null;
      savedCamTrackRef.current = prevCam && prevCam !== screenTrack ? prevCam : null;
      const audioTracks = current ? current.getAudioTracks() : [];
      const refreshed = new MediaStream([...audioTracks, screenTrack]);
      localStreamRef.current = refreshed;
      setLocalStream(refreshed);
      setSharingScreen(true);
      setInCall(true);
      setGridCollapsed(false);
      camRef.current = true;
      setCamOn(true);
      screenTrack.onended = () => stopScreenShare();
      Object.entries(pcsRef.current).forEach(([conn, pc]) => {
        void upgradePeerWithLocalStream(conn, pc, refreshed);
      });
      onRtcStateRef.current(true, micRef.current, true);
      setNotice(tx("Sharing your screen live in the consultation room.", "Đang chia sẻ màn hình trực tiếp trong phòng hội chẩn."));
    } catch (err) {
      const name = err instanceof DOMException || err instanceof Error ? err.name : "";
      if (name !== "NotAllowedError" && name !== "AbortError") {
        setNotice(tx("Unable to start screen sharing.", "Không thể bắt đầu chia sẻ màn hình."));
      }
    }
  }

  function leaveCall() {
    if (screenTrackRef.current) {
      screenTrackRef.current.onended = null;
      try { screenTrackRef.current.stop(); } catch { /* noop */ }
      screenTrackRef.current = null;
    }
    if (savedCamTrackRef.current) {
      try { savedCamTrackRef.current.stop(); } catch { /* noop */ }
      savedCamTrackRef.current = null;
    }
    setSharingScreen(false);
    setInCall(false);
    setMicOn(false);
    setCamOn(false);
    setGridExpanded(false);
    setDragOffset({ x: 0, y: 0 });
    onRtcSignalRef.current("", "leave", null);
    onRtcStateRef.current(false, false, false);
    Object.keys(pcsRef.current).forEach(closePeer);
    localStreamRef.current?.getTracks().forEach((t) => { try { t.stop(); } catch { /* noop */ } });
    localStreamRef.current = null;
    setLocalStream(null);
  }

  function toggleDrawer(tab: DrawerTab) {
    setModelsOpen(false);
    if (drawerOpen && drawerTab === tab) {
      setDrawerOpen(false);
    } else {
      setDrawerTab(tab);
      setDrawerOpen(true);
    }
  }

  function submitPlanItem() {
    const clean = planDraft.trim();
    if (!clean || !onAddPlan) return;
    if (!live) {
      setNotice(tx("Not connected to the live room.", "Chưa kết nối phòng trực tuyến."));
      return;
    }
    onAddPlan(planPhase, clean, currentModelLabel);
    setPlanDraft("");
  }

  function cyclePlanStatus(item: PlanItem) {
    if (!canModerate || !onUpdatePlan) return;
    const next: PlanStatus =
      item.status === "proposed" ? "approved" : item.status === "approved" ? "done" : "proposed";
    onUpdatePlan(item.id, { status: next });
  }

  function exportPlanMarkdown() {
    const lines = isEn
      ? [
          `# Surgical Consultation & Planning Notes`,
          `- **Primary model:** ${resolvedPrimaryTitle}`,
          `- **Active model:** ${currentModelLabel}`,
          `- **Exported:** ${new Date().toLocaleString("en-GB")}`,
          `- **Participants (${peers.length}):** ${peers.map((p) => `${p.name} (${roleText[p.role]})`).join(", ")}`,
          ``,
          `## Surgical Plan & Clinical Notes (${planItems.length})`,
        ]
      : [
          `# Biên bản Hội chẩn & Kế hoạch Phẫu thuật`,
          `- **Mô hình chính:** ${resolvedPrimaryTitle}`,
          `- **Đang trình chiếu:** ${currentModelLabel}`,
          `- **Thời gian xuất:** ${new Date().toLocaleString("vi-VN")}`,
          `- **Thành viên tham dự (${peers.length}):** ${peers.map((p) => `${p.name} (${roleText[p.role]})`).join(", ")}`,
          ``,
          `## Kế hoạch & Ý kiến bác sĩ (${planItems.length})`,
        ];
    if (planItems.length === 0) {
      lines.push(isEn ? `_(No plan items recorded yet)_` : `_(Chưa có mục kế hoạch nào được ghi nhận)_`);
    } else {
      planItems.forEach((it, idx) => {
        const phaseMeta = PLAN_PHASE_META[it.phase];
        const phase = phaseMeta ? (isEn ? phaseMeta.labelEn : phaseMeta.labelVi) : it.phase;
        const stMeta = PLAN_STATUS_META[it.status];
        const st = stMeta ? (isEn ? stMeta.labelEn : stMeta.labelVi) : it.status;
        const mod = it.model_label ? (isEn ? ` | Model: ${it.model_label}` : ` | Mô hình: ${it.model_label}`) : "";
        lines.push(`${idx + 1}. **[${st}] [${phase}]** ${it.text} — _${it.name}${mod}_ (${formatClock(it.at)})`);
      });
    }
    const blob = new Blob([lines.join("\n")], { type: "text/markdown;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = isEn ? `consultation-plan-${jobId.slice(0, 8)}.md` : `bien-ban-hoi-chan-${jobId.slice(0, 8)}.md`;
    a.click();
    URL.revokeObjectURL(url);
    setNotice(tx("Exported consultation notes (.md).", "Đã xuất biên bản hội chẩn (.md)."));
  }

  function submitChat(text: string) {
    const clean = text.trim();
    if (!clean) return;
    if (!live) {
      setNotice(tx("Not connected to the live room.", "Chưa kết nối phòng trực tuyến."));
      return;
    }
    onSendChat(clean);
    setDraft("");
  }

  const liveUrl = liveToken ? `${window.location.origin}${appPath("/view")}#${liveToken}` : "";

  async function openLivestream() {
    setLiveModalOpen(true);
    setLiveError("");
    setCopiedLive(false);
    if (liveToken) return;
    setLiveBusy(true);
    try {
      const data = await json<{ token: string | null }>(
        `${canvasesPath}/${encodeURIComponent(jobId)}/public-link`,
        {
          method: "PUT",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ enabled: true }),
        },
      );
      if (data.token) setLiveToken(data.token);
      else setLiveError(tx("Unable to create room link.", "Không thể tạo liên kết phòng họp."));
    } catch (err) {
      setLiveError(err instanceof Error ? err.message : tx("Unable to start Livestream.", "Không thể bật Livestream."));
    } finally {
      setLiveBusy(false);
    }
  }

  async function stopLivestream() {
    setLiveBusy(true);
    setLiveError("");
    try {
      await json<{ token: string | null }>(
        `${canvasesPath}/${encodeURIComponent(jobId)}/public-link`,
        {
          method: "PUT",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ enabled: false }),
        },
      );
      setLiveToken(null);
      setLiveModalOpen(false);
      setNotice(tx("Livestream stopped and guest link revoked.", "Đã tắt Livestream và thu hồi liên kết khách mời."));
    } catch (err) {
      setLiveError(err instanceof Error ? err.message : tx("Unable to stop Livestream.", "Không thể tắt Livestream."));
    } finally {
      setLiveBusy(false);
    }
  }

  async function copyLiveLink() {
    if (!liveUrl) return;
    try {
      await navigator.clipboard.writeText(liveUrl);
      setCopiedLive(true);
      setTimeout(() => setCopiedLive(false), 2500);
    } catch {
      setNotice(tx("Copy the URL directly from the link box.", "Hãy sao chép trực tiếp đường dẫn trong ô liên kết."));
    }
  }

  const activeTileConns = useMemo(() => {
    const list: string[] = [];
    if (inCall && you) list.push(you);
    Object.keys(rtcPeers).forEach((conn) => {
      if (conn !== you && !list.includes(conn)) list.push(conn);
    });
    return list;
  }, [inCall, you, rtcPeers]);

  const activeSpeakerConn = useMemo(() => {
    const found = activeTileConns.find((c) => speakingMap[c]);
    return found ?? activeTileConns[0] ?? null;
  }, [activeTileConns, speakingMap]);

  const hasRemoteCallers = activeTileConns.some((c) => c !== you);
  const hasFailedPeer = Object.values(connStatuses).some((st) => st === "failed");

  // Eagerly unlock Web Audio & remote <audio> on the user's first gesture (including clicks into the 3D iframe).
  useEffect(() => {
    if (!live || speakerMuted) return;
    const maybeUnlock = () => {
      const ctx = sharedAudioCtxRef.current;
      if (audioBlocked || !ctx || ctx.state === "suspended") {
        playAllRemoteAudioSync();
      }
    };
    const onBlur = () => {
      // Fires when user clicks directly into the 3D Studio <iframe>.
      if (document.activeElement?.tagName === "IFRAME") {
        maybeUnlock();
      }
    };
    document.addEventListener("pointerdown", maybeUnlock, { capture: true, passive: true });
    document.addEventListener("pointerup", maybeUnlock, { capture: true, passive: true });
    document.addEventListener("click", maybeUnlock, { capture: true, passive: true });
    document.addEventListener("touchend", maybeUnlock, { capture: true, passive: true });
    document.addEventListener("keydown", maybeUnlock, { capture: true, passive: true });
    window.addEventListener("blur", onBlur);
    return () => {
      document.removeEventListener("pointerdown", maybeUnlock, true);
      document.removeEventListener("pointerup", maybeUnlock, true);
      document.removeEventListener("click", maybeUnlock, true);
      document.removeEventListener("touchend", maybeUnlock, true);
      document.removeEventListener("keydown", maybeUnlock, true);
      window.removeEventListener("blur", onBlur);
    };
  }, [live, speakerMuted, audioBlocked]);

  return (
    <>
      {/* Always-mounted remote audio playback pool (survives grid collapse & avoids display:none WebKit block) */}
      {Object.entries(remoteStreams).map(([conn, stream]) => (
        <RemoteAudioSink
          key={conn}
          conn={conn}
          stream={stream}
          audioOn={Boolean(rtcPeers[conn]?.audio ?? true)}
          muted={speakerMuted}
          unlockSeq={unlockSeq}
          registerEl={registerAudioEl}
          onAudioBlocked={() => setAudioBlocked(true)}
        />
      ))}

      {/* Browser Autoplay Audio Unlock Pill */}
      {audioBlocked && (hasRemoteCallers || hasRelayAudio) && !speakerMuted && (
        <div
          className={`pointer-events-none ${pos} inset-x-0 z-50 flex justify-center px-3`}
          style={{ bottom: "calc(4.85rem + env(safe-area-inset-bottom, 0px))" }}
        >
          <button
            type="button"
            onClick={unlockAudio}
            className="pointer-events-auto inline-flex min-h-10 items-center gap-1.5 rounded-full border border-emerald-400 bg-emerald-600 px-4 py-2 text-xs font-bold text-white shadow-2xl hover:bg-emerald-500"
          >
            <Volume2 size={14} /> {t("Tap to enable room audio", "Bấm để bật âm thanh hội chẩn")}
          </button>
        </div>
      )}

      {/* Notice toast */}
      {notice && (
        <div
          className={`pointer-events-none ${pos} inset-x-0 z-50 flex justify-center px-3`}
          style={{ bottom: "calc(4.85rem + env(safe-area-inset-bottom, 0px))" }}
        >
          <div className="pointer-events-auto w-fit max-w-full rounded-xl border border-amber-400/60 bg-slate-950/95 px-3.5 py-2 text-xs text-amber-100 shadow-2xl backdrop-blur">
            <div className="flex items-start justify-between gap-2.5">
              <span>{notice}</span>
              <button type="button" onClick={() => setNotice("")} className="shrink-0 rounded p-0.5 text-amber-300 hover:text-white" aria-label={t("Dismiss notice", "Đóng thông báo")}>
                <X size={14} />
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Google Meet / Zalo Video Gallery: Floating Draggable Strip OR Expanded Full-Stage Grid */}
      {activeTileConns.length > 0 && gridExpanded ? (
        <div
          className={`${pos} inset-x-2 z-40 flex flex-col overflow-hidden rounded-2xl border border-sky-400/40 bg-slate-950/94 text-white shadow-2xl backdrop-blur-md sm:inset-x-5`}
          style={{
            top: "calc(3.75rem + env(safe-area-inset-top, 0px))",
            bottom: "calc(4.85rem + env(safe-area-inset-bottom, 0px))",
          }}
        >
          <div className="flex items-center justify-between gap-2 border-b border-slate-800 px-3 py-2 text-xs font-semibold text-slate-100">
            <span className="truncate">{t(`📹 Live video · ${activeTileConns.length} in call`, `📹 Hội chẩn video trực tiếp · ${activeTileConns.length} người`)}</span>
            <div className="flex shrink-0 items-center gap-1.5">
              {hasFailedPeer && (
                <button
                  type="button"
                  onClick={() => {
                    Object.keys(connStatuses).forEach((conn) => {
                      if (connStatuses[conn] === "failed") retryPeer(conn);
                    });
                  }}
                  className="inline-flex items-center gap-1 rounded-lg bg-rose-600 px-2 py-1 text-[11px] font-semibold text-white hover:bg-rose-500"
                  title={t("Reconnect audio and camera", "Kết nối lại âm thanh và camera với các bác sĩ bị chặn mạng")}
                >
                  <RefreshCw size={12} /> {t("Reconnect", "Kết nối lại")}
                </button>
              )}
              {inCall && camOn && (
                <button
                  type="button"
                  onClick={() => void flipCamera()}
                  className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-800 px-2 py-1 text-[11px] text-slate-200 hover:bg-slate-700 hover:text-white"
                  title={t("Switch front / rear camera", "Đổi camera trước / sau")}
                  aria-label={t("Switch camera", "Đổi camera")}
                >
                  <SwitchCamera size={12} /> <span className="hidden sm:inline">{t("Flip cam", "Đổi cam")}</span>
                </button>
              )}
              {canModerate && onMuteAll && rtcCount > 0 && (
                <button
                  type="button"
                  onClick={onMuteAll}
                  className="inline-flex items-center gap-1 rounded-lg border border-rose-500/50 bg-rose-900/50 px-2 py-1 text-[11px] text-rose-200 hover:bg-rose-700 hover:text-white"
                  title={t("Mute all microphones", "Tắt mic toàn phòng")}
                  aria-label={t("Mute all", "Tắt mic toàn phòng")}
                >
                  <MicOff size={12} /> <span className="hidden sm:inline">{t("Mute all", "Tắt mic cả phòng")}</span>
                </button>
              )}
              <button
                type="button"
                onClick={() => setGridExpanded(false)}
                className="inline-flex items-center gap-1 rounded-lg bg-sky-600 px-2.5 py-1 text-[11px] font-semibold text-white hover:bg-sky-500"
                title={t("Minimize video back to corner", "Thu nhỏ video về góc để tương tác mô hình 3D")}
                aria-label={t("Back to 3D", "Quay lại 3D")}
              >
                <Minimize2 size={12} /> {t("Back to 3D", "Quay lại 3D")}
              </button>
            </div>
          </div>
          <div
            className={`grid flex-1 place-items-center gap-2.5 overflow-y-auto p-3 ${
              activeTileConns.length <= 1
                ? "mx-auto w-full max-w-2xl grid-cols-1"
                : activeTileConns.length === 2
                  ? "grid-cols-1 md:grid-cols-2"
                  : "grid-cols-1 sm:grid-cols-2 lg:grid-cols-3"
            }`}
          >
            {activeTileConns.map((conn) => {
              const info = peerMap.get(conn);
              const isLocal = conn === you;
              const st = isLocal ? { audio: micOn, video: camOn } : (rtcPeers[conn] ?? { audio: true, video: false });
              return (
                <VideoTile
                  key={conn}
                  stream={isLocal ? localStream : (remoteStreams[conn] ?? null)}
                  relayFrame={isLocal ? null : (relayFrames[conn] ?? null)}
                  name={info?.name ?? t("Doctor", "Bác sĩ")}
                  color={info?.color ?? "#2563eb"}
                  roleLabel={info ? roleText[info.role] : t("Guest", "Khách")}
                  isLocal={isLocal}
                  mirror={isLocal && !sharingScreen && facingMode === "user"}
                  audioOn={st.audio}
                  videoOn={st.video}
                  speaking={Boolean(speakingMap[conn])}
                  level={levelMap[conn] ?? 0}
                  handRaised={handSet.has(conn)}
                  connStatus={connStatuses[conn]}
                  large
                  onRetry={!isLocal ? () => retryPeer(conn) : undefined}
                />
              );
            })}
          </div>
        </div>
      ) : activeTileConns.length > 0 ? (
        <div
          className={`${pos} z-40 flex flex-col gap-2 rounded-2xl border border-slate-700/80 bg-slate-950/92 p-2 text-white shadow-2xl backdrop-blur ${
            gridCollapsed ? "w-auto" : "w-36 sm:w-52 lg:w-60"
          } ${gridSide === "left" ? "left-2.5 sm:left-20" : "right-2.5 sm:right-48"}`}
          style={{
            top: "calc(3.75rem + env(safe-area-inset-top, 0px))",
            transform: `translate3d(${dragOffset.x}px, ${dragOffset.y}px, 0)`,
          }}
        >
          <div
            className="flex cursor-grab items-center justify-between gap-1.5 text-[11px] font-semibold text-slate-200 active:cursor-grabbing"
            style={{ touchAction: "none" }}
            onPointerDown={(e) => {
              if ((e.target as HTMLElement).closest("button")) return;
              dragRef.current = { id: e.pointerId, startX: e.clientX, startY: e.clientY, origX: dragOffset.x, origY: dragOffset.y };
              e.currentTarget.setPointerCapture?.(e.pointerId);
            }}
            onPointerMove={(e) => {
              if (!dragRef.current || dragRef.current.id !== e.pointerId) return;
              const dx = e.clientX - dragRef.current.startX;
              const dy = e.clientY - dragRef.current.startY;
              setDragOffset({ x: dragRef.current.origX + dx, y: dragRef.current.origY + dy });
            }}
            onPointerUp={(e) => {
              if (dragRef.current?.id === e.pointerId) dragRef.current = null;
            }}
          >
            {gridCollapsed && activeSpeakerConn ? (
              <div className="flex items-center gap-1.5 pr-1">
                <span
                  className={`inline-flex h-5 w-5 items-center justify-center rounded-full text-[9px] font-bold text-white ${
                    speakingMap[activeSpeakerConn] ? "ring-2 ring-emerald-400" : ""
                  }`}
                  style={{ backgroundColor: peerMap.get(activeSpeakerConn)?.color ?? "#2563eb" }}
                >
                  {initials(peerMap.get(activeSpeakerConn)?.name ?? "BS")}
                </span>
                <span className="max-w-24 truncate text-[11px]">
                  {t(`${activeTileConns.length} in call`, `${activeTileConns.length} đang gọi`)}
                </span>
              </div>
            ) : (
              <span className="inline-flex items-center gap-1 truncate">
                <GripHorizontal size={12} className="shrink-0 text-slate-400" />
                <span>{t(`${activeTileConns.length} in call`, `${activeTileConns.length} đang gọi`)}</span>
              </span>
            )}
            <div className="flex shrink-0 items-center gap-1">
              <button
                type="button"
                onClick={() => {
                  setGridCollapsed(false);
                  setGridExpanded(true);
                }}
                className="rounded-md bg-sky-600/85 p-1.5 text-white hover:bg-sky-500 sm:p-1"
                title={t("Expand video grid", "Mở chế độ lưới Google Meet / Zalo")}
                aria-label={t("Expand video grid", "Phóng to lưới video")}
              >
                <LayoutGrid size={12} />
              </button>
              {!gridCollapsed && inCall && camOn && (
                <button
                  type="button"
                  onClick={() => void flipCamera()}
                  className="rounded-md bg-slate-800 p-1.5 text-slate-300 hover:bg-slate-700 hover:text-white sm:p-1"
                  title={t("Switch front / rear camera", "Đổi camera trước / sau")}
                  aria-label={t("Switch camera", "Đổi camera")}
                >
                  <SwitchCamera size={12} />
                </button>
              )}
              {!gridCollapsed && (
                <button
                  type="button"
                  onClick={() => {
                    setDragOffset({ x: 0, y: 0 });
                    setGridSide((s) => (s === "left" ? "right" : "left"));
                  }}
                  className="rounded-md bg-slate-800 p-1.5 text-slate-300 hover:bg-slate-700 hover:text-white sm:p-1"
                  title={gridSide === "left" ? t("Move to right", "Chuyển sang phải") : t("Move to left", "Chuyển sang trái")}
                  aria-label={t("Move video strip", "Đổi vị trí khung video")}
                >
                  <ArrowLeftRight size={12} />
                </button>
              )}
              {canModerate && onMuteAll && rtcCount > 0 && !gridCollapsed && (
                <button
                  type="button"
                  onClick={onMuteAll}
                  className="rounded-md bg-rose-900/70 p-1.5 text-rose-200 hover:bg-rose-700 hover:text-white sm:p-1"
                  title={t("Mute all microphones", "Tắt mic toàn phòng")}
                  aria-label={t("Mute all", "Tắt mic toàn phòng")}
                >
                  <MicOff size={12} />
                </button>
              )}
              <button
                type="button"
                onClick={() => setGridCollapsed((v) => !v)}
                className="rounded-md bg-slate-800 p-1.5 text-slate-300 hover:bg-slate-700 hover:text-white sm:p-1"
                title={gridCollapsed ? t("Show video (audio stays on)", "Hiện video (âm thanh vẫn phát)") : t("Hide video (audio stays on)", "Thu gọn video (âm thanh vẫn phát)")}
                aria-label={gridCollapsed ? t("Show video", "Hiện video") : t("Hide video", "Thu gọn video")}
              >
                {gridCollapsed ? <ChevronDown size={13} /> : <ChevronUp size={13} />}
              </button>
            </div>
          </div>
          {!gridCollapsed && (
            <div className="flex max-h-[56vh] flex-col gap-2 overflow-y-auto pr-0.5">
              {activeTileConns.map((conn) => {
                const info = peerMap.get(conn);
                const isLocal = conn === you;
                const st = isLocal ? { audio: micOn, video: camOn } : (rtcPeers[conn] ?? { audio: true, video: false });
                return (
                  <VideoTile
                    key={conn}
                    stream={isLocal ? localStream : (remoteStreams[conn] ?? null)}
                    relayFrame={isLocal ? null : (relayFrames[conn] ?? null)}
                    name={info?.name ?? t("Doctor", "Bác sĩ")}
                    color={info?.color ?? "#2563eb"}
                    roleLabel={info ? roleText[info.role] : t("Guest", "Khách")}
                    isLocal={isLocal}
                    mirror={isLocal && !sharingScreen && facingMode === "user"}
                    audioOn={st.audio}
                    videoOn={st.video}
                    speaking={Boolean(speakingMap[conn])}
                    level={levelMap[conn] ?? 0}
                    handRaised={handSet.has(conn)}
                    connStatus={connStatuses[conn]}
                    onRetry={!isLocal ? () => retryPeer(conn) : undefined}
                  />
                );
              })}
            </div>
          )}
        </div>
      ) : null}

      {/* Persistent Room Multi-Model Switcher Popover (switch Facial Scan / CBCT / IOS without leaving meeting!) */}
      {modelsOpen && canModerate && onSwitchModel && (
        <div
          className={`${pos} inset-x-2 z-50 flex max-h-[min(58dvh,420px)] flex-col overflow-hidden rounded-2xl border border-sky-400/50 bg-slate-950/96 text-slate-100 shadow-2xl backdrop-blur sm:left-3 sm:right-auto sm:w-80`}
          style={{ bottom: "calc(4.85rem + env(safe-area-inset-bottom, 0px))" }}
        >
          <div className="flex items-center justify-between border-b border-slate-800 bg-slate-900/90 px-3 py-2">
            <div className="flex items-center gap-1.5 text-xs font-bold text-sky-200">
              <Layers size={13} />
              <span>{t("Switch 3D Model (stay in call)", "Chuyển mô hình 3D (giữ nguyên phòng họp)")}</span>
            </div>
            <button
              type="button"
              onClick={() => setModelsOpen(false)}
              className="rounded-md p-1 text-slate-400 hover:bg-slate-800 hover:text-white"
              aria-label={t("Close model list", "Đóng danh sách mô hình")}
            >
              <X size={13} />
            </button>
          </div>
          <div className="border-b border-slate-800/80 p-2">
            <input
              value={modelSearch}
              onChange={(e) => setModelSearch(e.target.value)}
              placeholder={t("Search Facial Scan, CBCT, IOS…", "Tìm ca Facial Scan, CBCT, IOS...")}
              className="w-full rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-2 text-base text-white outline-none focus:border-sky-500 sm:py-1.5 sm:text-xs"
            />
          </div>
          <ul className="flex-1 space-y-1 overflow-y-auto p-2">
            <li>
              <button
                type="button"
                onClick={() => {
                  onSwitchModel(jobId, resolvedPrimaryTitle);
                  setModelsOpen(false);
                }}
                className={`flex w-full items-center justify-between gap-2 rounded-xl border px-2.5 py-2 text-left text-xs transition ${
                  currentModelId === jobId
                    ? "border-emerald-400/70 bg-emerald-500/15 text-emerald-100"
                    : "border-slate-800 bg-slate-900/60 text-slate-200 hover:border-sky-400/60"
                }`}
              >
                <div className="min-w-0">
                  <div className="truncate font-semibold">{resolvedPrimaryTitle}</div>
                  <div className="text-[10px] text-slate-400">{t("Primary room case", "Ca chính của phòng họp")}</div>
                </div>
                {currentModelId === jobId && (
                  <span className="shrink-0 rounded-full bg-emerald-500/25 px-2 py-0.5 text-[10px] font-bold text-emerald-200">
                    {t("Active", "Đang xem")}
                  </span>
                )}
              </button>
            </li>
            {filteredModels
              .filter((m) => m.id !== jobId)
              .map((m) => {
                const isActive = currentModelId === m.id;
                return (
                  <li key={m.id}>
                    <button
                      type="button"
                      onClick={() => {
                        onSwitchModel(m.id, m.title);
                        setModelsOpen(false);
                      }}
                      className={`flex w-full items-center justify-between gap-2 rounded-xl border px-2.5 py-2 text-left text-xs transition ${
                        isActive
                          ? "border-emerald-400/70 bg-emerald-500/15 text-emerald-100"
                          : "border-slate-800 bg-slate-900/60 text-slate-200 hover:border-sky-400/60"
                      }`}
                    >
                      <div className="min-w-0">
                        <div className="truncate font-semibold">{m.title}</div>
                        {m.subtitle && <div className="truncate text-[10px] text-slate-400">{m.subtitle}</div>}
                      </div>
                      {isActive && (
                        <span className="shrink-0 rounded-full bg-emerald-500/25 px-2 py-0.5 text-[10px] font-bold text-emerald-200">
                          {t("Active", "Đang xem")}
                        </span>
                      )}
                    </button>
                  </li>
                );
              })}
            {filteredModels.filter((m) => m.id !== jobId).length === 0 && (
              <li className="py-4 text-center text-[11px] text-slate-500">{t("No other 3D models found.", "Không tìm thấy mô hình 3D khác.")}</li>
            )}
          </ul>
        </div>
      )}

      {/* Unified Tabbed Consultation Drawer (Phone bottom sheet; Tablet/Desktop right panel) */}
      {drawerOpen && (
        <div
          className={`${pos} inset-x-2 z-50 flex h-[min(56dvh,450px)] flex-col overflow-hidden rounded-2xl border border-sky-400/40 bg-slate-950/96 text-slate-100 shadow-2xl backdrop-blur sm:left-auto sm:right-3 sm:h-[min(68dvh,460px)] sm:w-[22.5rem]`}
          style={{ bottom: "calc(4.85rem + env(safe-area-inset-bottom, 0px))" }}
        >
          <div className="flex items-center justify-between gap-1 border-b border-slate-800 bg-slate-900/90 px-2 py-2">
            <div role="tablist" aria-label={t("Consultation panel", "Bảng hội chẩn")} className="flex items-center gap-0.5 rounded-lg bg-slate-950/80 p-0.5 text-[11px] font-semibold">
              <button
                type="button"
                role="tab"
                aria-selected={drawerTab === "chat"}
                onClick={() => setDrawerTab("chat")}
                className={`inline-flex min-h-8 items-center gap-1 rounded-md px-2.5 py-1 transition sm:min-h-0 sm:px-2 ${
                  drawerTab === "chat" ? "bg-sky-600 text-white" : "text-slate-300 hover:text-white"
                }`}
              >
                <MessageSquare size={12} /> Chat
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={drawerTab === "plan"}
                onClick={() => setDrawerTab("plan")}
                className={`inline-flex min-h-8 items-center gap-1 rounded-md px-2.5 py-1 transition sm:min-h-0 sm:px-2 ${
                  drawerTab === "plan" ? "bg-sky-600 text-white" : "text-slate-300 hover:text-white"
                }`}
              >
                <ClipboardList size={12} /> {t("Plan", "Kế hoạch")}{planItems.length > 0 ? ` (${planItems.length})` : ""}
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={drawerTab === "people"}
                onClick={() => setDrawerTab("people")}
                className={`inline-flex min-h-8 items-center gap-1 rounded-md px-2.5 py-1 transition sm:min-h-0 sm:px-2 ${
                  drawerTab === "people" ? "bg-sky-600 text-white" : "text-slate-300 hover:text-white"
                }`}
              >
                <Users size={12} /> ({peers.length})
              </button>
            </div>
            <button
              type="button"
              onClick={() => setDrawerOpen(false)}
              className="inline-flex h-8 w-8 items-center justify-center rounded-md text-slate-400 hover:bg-slate-800 hover:text-white sm:h-auto sm:w-auto sm:p-1"
              aria-label={t("Close panel", "Đóng bảng hội chẩn")}
            >
              <X size={15} />
            </button>
          </div>

          {drawerTab === "plan" ? (
            <div className="flex flex-1 flex-col overflow-hidden">
              <div className="flex items-center justify-between gap-2 border-b border-slate-800 bg-slate-900/60 px-3 py-1.5 text-[10.5px]">
                <span className="truncate text-slate-300">
                  {t(`${approvedPlanCount}/${planItems.length} approved`, `${approvedPlanCount}/${planItems.length} đã thống nhất`)}
                </span>
                <button
                  type="button"
                  onClick={exportPlanMarkdown}
                  className="inline-flex shrink-0 items-center gap-1 rounded-md border border-slate-700 bg-slate-800 px-2 py-0.5 font-semibold text-sky-200 hover:border-sky-400 hover:text-white"
                  title={t("Download consultation & surgical plan (.md)", "Tải xuống biên bản hội chẩn & kế hoạch phẫu thuật (.md)")}
                >
                  <FileDown size={11} /> {t("Export notes", "Xuất biên bản")}
                </button>
              </div>
              <ul className="flex-1 space-y-2 overflow-y-auto p-2.5">
                {planItems.length === 0 ? (
                  <li className="mt-8 px-3 text-center text-xs text-slate-500">
                    {t(
                      "No surgical steps or notes yet. Add a proposal below so the team can align directly on the 3D model.",
                      "Chưa có ý kiến hay bước phẫu thuật nào. Ghi đề xuất bên dưới để cả ê-kíp cùng thống nhất trực tiếp trên mô hình 3D!",
                    )}
                  </li>
                ) : (
                  planItems.map((item) => {
                    const phase = PLAN_PHASE_META[item.phase] ?? PLAN_PHASE_META.note;
                    const statusMeta = PLAN_STATUS_META[item.status] ?? PLAN_STATUS_META.proposed;
                    const phaseLabel = isEn ? phase.labelEn : phase.labelVi;
                    const statusLabel = isEn ? statusMeta.labelEn : statusMeta.labelVi;
                    const canDelete = Boolean(onDeletePlan && (canModerate || item.conn === you));
                    return (
                      <li key={item.id} className="rounded-xl border border-slate-800 bg-slate-900/75 p-2.5 text-xs">
                        <div className="flex items-center justify-between gap-1.5">
                          <div className="flex flex-wrap items-center gap-1">
                            <span className={`rounded-full border px-1.5 py-0.5 text-[9.5px] font-semibold ${phase.color}`}>
                              {phaseLabel}
                            </span>
                            {canModerate && onUpdatePlan ? (
                              <button
                                type="button"
                                onClick={() => cyclePlanStatus(item)}
                                className={`inline-flex items-center gap-0.5 rounded-full border px-1.5 py-0.5 text-[9.5px] font-semibold transition hover:brightness-110 ${statusMeta.cls}`}
                                title={t("Click to cycle: Proposed → Approved → Done", "Bấm để chuyển: Đề xuất → Thống nhất → Hoàn tất")}
                              >
                                <CheckCircle2 size={9} /> {statusLabel}
                              </button>
                            ) : (
                              <span className={`rounded-full border px-1.5 py-0.5 text-[9.5px] font-semibold ${statusMeta.cls}`}>
                                {statusLabel}
                              </span>
                            )}
                          </div>
                          {canDelete && (
                            <button
                              type="button"
                              onClick={() => onDeletePlan?.(item.id)}
                              className="rounded p-0.5 text-slate-500 hover:bg-rose-950/60 hover:text-rose-300"
                              aria-label={t("Delete plan item", "Xóa mục kế hoạch")}
                            >
                              <Trash2 size={11} />
                            </button>
                          )}
                        </div>
                        <p className="mt-1.5 whitespace-pre-wrap break-words text-xs leading-snug text-slate-100">
                          {item.text}
                        </p>
                        <div className="mt-1.5 flex flex-wrap items-center justify-between gap-1 text-[10px] text-slate-400">
                          <span>
                            {item.name} · {formatClock(item.at)}
                          </span>
                          {item.model_label && (
                            <span className="max-w-36 truncate rounded bg-slate-800 px-1.5 py-0.5 text-[9.5px] text-sky-300">
                              🧊 {item.model_label}
                            </span>
                          )}
                        </div>
                      </li>
                    );
                  })
                )}
              </ul>
              {onAddPlan && (
                <form
                  className="space-y-1.5 border-t border-slate-800 bg-slate-900/90 p-2"
                  onSubmit={(e) => {
                    e.preventDefault();
                    submitPlanItem();
                  }}
                >
                  <div className="flex items-center gap-1.5">
                    <select
                      value={planPhase}
                      onChange={(e) => setPlanPhase(e.target.value as PlanPhase)}
                      aria-label={t("Plan phase", "Giai đoạn kế hoạch")}
                      className="min-h-9 rounded-lg border border-slate-700 bg-slate-950 px-2 py-1 text-sm font-medium text-slate-200 outline-none focus:border-sky-500 sm:min-h-0 sm:text-[11px]"
                    >
                      <option value="preop">{t("Pre-op", "Tiền phẫu")}</option>
                      <option value="osteotomy">{t("Osteotomy", "Cắt xương")}</option>
                      <option value="fixation">{t("Fixation", "Cố định")}</option>
                      <option value="postop">{t("Follow-up", "Theo dõi")}</option>
                      <option value="note">{t("Note", "Ý kiến")}</option>
                    </select>
                    <span className="truncate text-[10px] text-slate-400">{t("Model:", "Gắn với:")} {currentModelLabel}</span>
                  </div>
                  <div className="flex gap-1.5">
                    <input
                      value={planDraft}
                      onChange={(e) => setPlanDraft(e.target.value)}
                      placeholder={t("Add surgical step or clinical note…", "Nhập bước mổ hoặc ý kiến hội chẩn…")}
                      maxLength={500}
                      className="min-h-10 min-w-0 flex-1 rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-base text-white outline-none focus:border-sky-500 sm:min-h-0 sm:text-xs"
                    />
                    <button
                      type="submit"
                      disabled={!planDraft.trim() || !live}
                      className="inline-flex min-h-10 min-w-10 shrink-0 items-center justify-center rounded-lg bg-emerald-600 px-2.5 py-1.5 text-xs font-semibold text-white hover:bg-emerald-500 disabled:opacity-50 sm:min-h-0 sm:min-w-0"
                      aria-label={t("Add to plan", "Ghi vào kế hoạch")}
                    >
                      <Send size={14} />
                    </button>
                  </div>
                </form>
              )}
            </div>
          ) : drawerTab === "chat" ? (
            <>
              {raisedHands.length > 0 && (
                <div className="flex flex-wrap items-center gap-1 border-b border-amber-500/30 bg-amber-950/40 px-3 py-1.5 text-[10px] text-amber-200">
                  <span>✋ {t("Hands raised:", "Đang giơ tay:")}</span>
                  {raisedHands.map((conn) => (
                    <span key={conn} className="rounded bg-amber-500/20 px-1.5 py-0.5 font-semibold">
                      {peerMap.get(conn)?.name ?? t("Guest", "Khách")}
                    </span>
                  ))}
                </div>
              )}

              <div ref={feedRef} className="flex-1 space-y-2 overflow-y-auto p-3">
                {messages.length === 0 ? (
                  <p className="mt-10 text-center text-xs text-slate-500">
                    {t("No messages yet. Start discussing the surgical plan here.", "Chưa có tin nhắn. Hãy trao đổi phác đồ phẫu thuật tại đây!")}
                  </p>
                ) : (
                  messages.map((m) => {
                    const mine = m.conn === you;
                    return (
                      <div key={m.id} className={`flex flex-col ${mine ? "items-end" : "items-start"}`}>
                        <span className="mb-0.5 text-[10px] text-slate-400">
                          {mine ? t("You", "Bạn") : m.name} · {formatClock(m.at)}
                        </span>
                        <div
                          className={`max-w-[85%] whitespace-pre-wrap break-words rounded-xl px-2.5 py-1.5 text-xs ${
                            mine
                              ? "rounded-br-sm bg-sky-600 text-white"
                              : "rounded-bl-sm border border-slate-700/80 bg-slate-800 text-slate-100"
                          }`}
                        >
                          {m.text}
                        </div>
                      </div>
                    );
                  })
                )}
              </div>

              <div className="flex gap-1.5 overflow-x-auto border-t border-slate-800/80 bg-slate-900/60 px-2.5 py-1.5">
                {quickChips.map((chip) => (
                  <button
                    key={chip}
                    type="button"
                    onClick={() => submitChat(chip)}
                    className="shrink-0 rounded-full border border-slate-700 bg-slate-800 px-2.5 py-0.5 text-[10px] font-medium text-slate-200 hover:border-sky-400 hover:text-white"
                  >
                    {chip}
                  </button>
                ))}
              </div>

              <form
                className="flex gap-1.5 border-t border-slate-800 bg-slate-900/90 p-2"
                onSubmit={(e) => {
                  e.preventDefault();
                  submitChat(draft);
                }}
              >
                <input
                  value={draft}
                  onChange={(e) => setDraft(e.target.value)}
                  placeholder={t("Type a message… (Enter)", "Nhập tin nhắn... (Enter)")}
                  maxLength={800}
                  className="min-h-10 min-w-0 flex-1 rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-base text-white outline-none focus:border-sky-500 sm:min-h-0 sm:text-xs"
                />
                <button
                  type="submit"
                  disabled={!draft.trim() || !live}
                  className="inline-flex min-h-10 min-w-10 items-center justify-center gap-1 rounded-lg bg-sky-600 px-2.5 py-1.5 text-xs font-semibold text-white hover:bg-sky-500 disabled:opacity-50 sm:min-h-0 sm:min-w-0"
                  aria-label={t("Send message", "Gửi tin nhắn")}
                >
                  <Send size={14} />
                </button>
              </form>
            </>
          ) : (
            <div className="flex flex-1 flex-col overflow-hidden">
              {(canModerate || canLivestream) && (
                <div className="flex flex-wrap items-center gap-1.5 border-b border-slate-800 bg-slate-900/60 px-3 py-2">
                  {canLivestream && (
                    <button
                      type="button"
                      onClick={() => void openLivestream()}
                      className="inline-flex items-center gap-1 rounded-lg border border-rose-500/50 bg-rose-500/15 px-2.5 py-1 text-[11px] font-semibold text-rose-200 hover:bg-rose-600 hover:text-white"
                    >
                      <Radio size={12} /> {liveToken ? t("Room QR", "Mã QR phòng") : t("Invite QR", "Mời bằng QR")}
                    </button>
                  )}
                  {canModerate && onMuteAll && rtcCount > 0 && (
                    <button
                      type="button"
                      onClick={onMuteAll}
                      className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-800 px-2.5 py-1 text-[11px] font-semibold text-rose-200 hover:bg-rose-700 hover:text-white"
                    >
                      <MicOff size={12} /> {t("Mute all", "Tắt mic cả phòng")}
                    </button>
                  )}
                </div>
              )}

              <ul className="flex-1 space-y-1.5 overflow-y-auto p-2.5">
                {sortedPeers.map((peer) => {
                  const isSelf = peer.conn === you;
                  const calling = isSelf ? inCall : peer.conn in rtcPeers;
                  const pAudio = isSelf ? micOn : Boolean(rtcPeers[peer.conn]?.audio);
                  const pVideo = isSelf ? camOn : Boolean(rtcPeers[peer.conn]?.video);
                  const pSpeaking = Boolean(speakingMap[peer.conn]);
                  const pHand = handSet.has(peer.conn);
                  return (
                    <li
                      key={peer.conn}
                      className={`flex items-center justify-between gap-2 rounded-xl border px-2.5 py-2 text-xs ${
                        pSpeaking
                          ? "border-emerald-500/60 bg-emerald-950/30"
                          : pHand
                            ? "border-amber-500/50 bg-amber-950/30"
                            : "border-slate-800/80 bg-slate-900/60"
                      }`}
                    >
                      <div className="flex min-w-0 items-center gap-2">
                        <span
                          className={`inline-flex h-7 w-7 shrink-0 items-center justify-center rounded-full text-[10px] font-bold text-white ${
                            pSpeaking ? "ring-2 ring-emerald-400" : ""
                          }`}
                          style={{ backgroundColor: peer.color || "#2563eb" }}
                        >
                          {initials(peer.name)}
                        </span>
                        <div className="min-w-0">
                          <div className="truncate font-semibold text-white">
                            {peer.name} {isSelf && <span className="text-[10px] font-normal text-sky-300">{t("(You)", "(Bạn)")}</span>}
                          </div>
                          <div className="truncate text-[10px] text-slate-400">
                            {roleText[peer.role]}
                            {pSpeaking ? t(" · Speaking…", " · Đang nói…") : calling ? t(" · In call", " · Đang đàm thoại") : t(" · Listening", " · Đang nghe")}
                          </div>
                        </div>
                      </div>
                      <div className="flex shrink-0 items-center gap-1">
                        {pHand && (
                          <span className="rounded bg-amber-400/90 px-1 py-0.5 text-[10px]" title={t("Hand raised", "Đang giơ tay")}>
                            ✋
                          </span>
                        )}
                        {calling ? (
                          <>
                            <span title={pAudio ? t("Mic on", "Mic bật") : t("Mic muted", "Mic tắt")}>
                              {pAudio ? <Mic size={13} className="text-emerald-400" /> : <MicOff size={13} className="text-rose-400" />}
                            </span>
                            {pVideo && (
                              <span title={t("Camera on", "Camera bật")}>
                                <Video size={13} className="text-sky-400" />
                              </span>
                            )}
                          </>
                        ) : (
                          <span className="text-[10px] text-slate-500">{t("Listen only", "Chỉ nghe")}</span>
                        )}
                      </div>
                    </li>
                  );
                })}
                {peers.length === 0 && (
                  <li className="py-8 text-center text-xs text-slate-500">{t("No participants online yet.", "Chưa có người tham dự trực tuyến.")}</li>
                )}
              </ul>
            </div>
          )}
        </div>
      )}

      {/* Livestream Invite Modal with QR Code & Shareable Link */}
      {liveModalOpen && (
        <div
          className="fixed inset-0 z-[60] flex items-center justify-center bg-slate-950/70 p-4 backdrop-blur-sm"
          onClick={() => setLiveModalOpen(false)}
        >
          <div
            className="relative w-full max-w-md rounded-2xl border border-rose-400/40 bg-slate-950 p-5 text-slate-100 shadow-2xl"
            onClick={(e) => e.stopPropagation()}
          >
            <button
              type="button"
              onClick={() => setLiveModalOpen(false)}
              className="absolute right-3.5 top-3.5 rounded-lg p-1 text-slate-400 hover:bg-slate-800 hover:text-white"
              title={t("Close", "Đóng")}
            >
              <X size={16} />
            </button>

            <div className="flex items-center gap-2">
              <span className="inline-flex h-2.5 w-2.5 animate-pulse rounded-full bg-rose-500" />
              <h2 className="text-base font-bold text-white">{t("Livestream Consultation Room", "Phòng hội chẩn Livestream")}</h2>
            </div>
            <p className="mt-1 text-xs text-slate-400">
              {t(
                `Scan the QR code or share the link so doctors can join the 3D model with live Mic, Camera, and Chat (${peers.length} online).`,
                `Quét mã QR hoặc gửi liên kết cho bác sĩ/người tham dự để vào xem mô hình 3D kèm Mic, Camera và Chat trực tiếp (${peers.length} người đang online).`,
              )}
            </p>

            {liveError && (
              <div className="mt-3 rounded-lg border border-rose-500/40 bg-rose-950/50 px-3 py-2 text-xs text-rose-200">
                {liveError}
              </div>
            )}

            {liveBusy && !liveToken ? (
              <div className="my-8 text-center text-xs text-slate-300">{t("Starting consultation room…", "Đang khởi tạo phòng hội chẩn…")}</div>
            ) : liveUrl ? (
              <div className="mt-4 flex flex-col items-center gap-3">
                <div className="rounded-2xl bg-white p-3.5 shadow-lg">
                  <QRCodeSVG value={liveUrl} size={200} level="M" includeMargin={false} />
                </div>

                <div className="flex flex-wrap items-center justify-center gap-1.5 text-[10px] font-medium text-slate-300">
                  <span className="rounded-full border border-slate-700 bg-slate-900 px-2 py-0.5">🧊 {t("Synced 3D", "3D đồng bộ")}</span>
                  <span className="rounded-full border border-slate-700 bg-slate-900 px-2 py-0.5">🖱 {t("3D Cursors", "Con trỏ 3D")}</span>
                  <span className="rounded-full border border-slate-700 bg-slate-900 px-2 py-0.5">🎤 Mic</span>
                  <span className="rounded-full border border-slate-700 bg-slate-900 px-2 py-0.5">📷 Camera</span>
                  <span className="rounded-full border border-slate-700 bg-slate-900 px-2 py-0.5">💬 Chat</span>
                </div>

                <div className="flex w-full items-center gap-1.5">
                  <input
                    readOnly
                    value={liveUrl}
                    onFocus={(e) => e.currentTarget.select()}
                    className="min-w-0 flex-1 rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-xs text-slate-200 outline-none focus:border-sky-500"
                  />
                  <button
                    type="button"
                    onClick={() => void copyLiveLink()}
                    className="inline-flex shrink-0 items-center gap-1 rounded-lg bg-sky-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-sky-500"
                  >
                    {copiedLive ? <Check size={13} /> : <Copy size={13} />}
                    <span>{copiedLive ? t("Copied", "Đã chép") : t("Copy", "Sao chép")}</span>
                  </button>
                </div>

                <div className="flex w-full items-center justify-between gap-2 border-t border-slate-800 pt-3">
                  <a
                    href={liveUrl}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-800"
                  >
                    <ExternalLink size={12} /> {t("Open guest view", "Mở thử trang khách")}
                  </a>
                  <button
                    type="button"
                    disabled={liveBusy}
                    onClick={() => void stopLivestream()}
                    className="inline-flex items-center gap-1 rounded-lg border border-rose-500/60 bg-rose-600/20 px-3 py-1.5 text-xs font-semibold text-rose-200 hover:bg-rose-600 hover:text-white disabled:opacity-50"
                  >
                    {t("Stop Livestream", "Tắt Livestream")}
                  </button>
                </div>
              </div>
            ) : null}
          </div>
        </div>
      )}

      {/* Centered Google Meet–style Floating Dock (flex-centered, safe-area aware for phones & tablets) */}
      <div
        className={`pointer-events-none ${pos} inset-x-0 bottom-0 z-50 flex justify-center`}
        style={{
          paddingBottom: "max(0.75rem, env(safe-area-inset-bottom, 0px))",
          paddingLeft: "max(0.5rem, env(safe-area-inset-left, 0px))",
          paddingRight: "max(0.5rem, env(safe-area-inset-right, 0px))",
        }}
      >
      <div className="meet-dock-scroll pointer-events-auto flex max-w-full items-center gap-1 overflow-x-auto rounded-full border border-sky-400/40 bg-slate-950/92 px-2 py-1.5 text-xs font-semibold text-white shadow-2xl backdrop-blur sm:gap-1.5 sm:px-2.5 [&>button]:min-h-9 [&>button]:min-w-9 [&>button]:justify-center sm:[&>button]:min-h-0 sm:[&>button]:min-w-0">
        {canLivestream && (
          <button
            type="button"
            onClick={() => void openLivestream()}
            className={`inline-flex shrink-0 items-center gap-1 rounded-full border px-2.5 py-1.5 transition ${
              liveToken
                ? "border-rose-400 bg-rose-600 text-white shadow-[0_0_10px_rgba(244,63,94,0.6)]"
                : "border-rose-500/60 bg-rose-500/20 text-rose-200 hover:bg-rose-600 hover:text-white"
            }`}
            title={t("Start Livestream — create invite link & QR code", "Phát Livestream — tạo Link & mã QR mời người tham dự")}
          >
            <Radio size={13} className={liveToken ? "animate-pulse" : ""} />
            <span className="hidden sm:inline">{liveToken ? "LIVE" : "Livestream"}</span>
          </button>
        )}

        {canModerate && onSyncCamera && (
          <button
            type="button"
            onClick={onSyncCamera}
            disabled={!live}
            className="inline-flex shrink-0 items-center gap-1 rounded-full border border-sky-500/50 bg-sky-500/15 px-2.5 py-1.5 text-sky-200 transition hover:bg-sky-600 hover:text-white disabled:opacity-50"
            title={t("Sync your current 3D view with everyone", "Đồng bộ góc nhìn 3D hiện tại tới toàn phòng")}
          >
            <Eye size={13} />
            <span className="hidden md:inline">{t("Sync 3D", "Đồng bộ 3D")}</span>
          </button>
        )}

        {!canModerate && onToggleFollowCamera && (
          <button
            type="button"
            onClick={onToggleFollowCamera}
            className={`inline-flex shrink-0 items-center gap-1 rounded-full border px-2.5 py-1.5 transition ${
              followCamera
                ? "border-sky-400 bg-sky-500/25 text-sky-100"
                : "border-slate-700 bg-slate-800 text-slate-300 hover:bg-slate-700"
            }`}
            title={t("Follow the host's 3D view automatically", "Tự động đi theo góc nhìn 3D của bác sĩ chủ trì")}
          >
            <Eye size={13} />
            <span className="hidden sm:inline">{followCamera ? t("Follow", "Theo góc") : t("Free orbit", "Tự xoay")}</span>
          </button>
        )}

        <button
          type="button"
          onClick={() => {
            if (speakerMuted) unlockAudio();
            else setSpeakerMuted(true);
          }}
          className={`inline-flex shrink-0 items-center gap-1 rounded-full border px-2 py-1.5 transition ${
            speakerMuted
              ? "border-amber-500/70 bg-amber-500/20 text-amber-200"
              : "border-slate-700 bg-slate-800 text-slate-200 hover:bg-slate-700"
          }`}
          title={speakerMuted ? t("Unmute room audio", "Bật loa nghe âm thanh phòng") : t("Mute room audio", "Tắt loa phòng")}
          aria-label={speakerMuted ? t("Unmute speaker", "Bật loa") : t("Mute speaker", "Tắt loa")}
        >
          {speakerMuted ? <VolumeX size={13} /> : <Volume2 size={13} />}
        </button>

        <button
          type="button"
          onClick={() => void toggleMic()}
          className={`inline-flex shrink-0 items-center gap-1 rounded-full border px-2.5 py-1.5 transition ${
            inCall && micOn
              ? mySpeaking
                ? "border-emerald-300 bg-emerald-500/35 text-emerald-100 shadow-[0_0_12px_rgba(52,211,153,0.55)]"
                : "border-emerald-500 bg-emerald-500/20 text-emerald-300"
              : inCall && !micOn
                ? "border-rose-500 bg-rose-500/20 text-rose-300"
                : "border-slate-700 bg-slate-800 text-slate-200 hover:bg-slate-700"
          }`}
          title={t("Voice (Mic)", "Voice (Micro)")}
        >
          {inCall && !micOn ? <MicOff size={13} /> : <Mic size={13} />}
          <span>{inCall ? (micOn ? "Mic" : t("Muted", "Tắt")) : "Mic"}</span>
        </button>

        <button
          type="button"
          onClick={() => void toggleCam()}
          className={`inline-flex shrink-0 items-center gap-1 rounded-full border px-2.5 py-1.5 transition ${
            inCall && camOn
              ? "border-emerald-500 bg-emerald-500/20 text-emerald-300"
              : inCall && !camOn
                ? "border-rose-500 bg-rose-500/20 text-rose-300"
                : "border-slate-700 bg-slate-800 text-slate-200 hover:bg-slate-700"
          }`}
          title={t("Camera", "Webcam")}
        >
          {inCall && !camOn ? <VideoOff size={13} /> : <Video size={13} />}
          <span className="hidden sm:inline">Cam</span>
        </button>

        {onToggleHand && (
          <button
            type="button"
            onClick={() => onToggleHand(!myHandRaised)}
            disabled={!live}
            className={`relative inline-flex shrink-0 items-center gap-1 rounded-full border px-2 py-1.5 transition disabled:opacity-50 ${
              myHandRaised
                ? "border-amber-400 bg-amber-500/25 text-amber-200"
                : "border-slate-700 bg-slate-800 text-slate-200 hover:bg-slate-700"
            }`}
            title={myHandRaised ? t("Lower hand", "Hạ tay") : t("Raise hand", "Giơ tay phát biểu")}
            aria-label={myHandRaised ? t("Lower hand", "Hạ tay") : t("Raise hand", "Giơ tay")}
          >
            <Hand size={13} />
            {raisedHands.length > 0 && !myHandRaised && (
              <span className="absolute -right-1 -top-1 inline-flex h-4 min-w-4 items-center justify-center rounded-full bg-amber-500 px-1 text-[10px] font-bold text-slate-950">
                {raisedHands.length}
              </span>
            )}
          </button>
        )}

        {canModerate && onSwitchModel && (
          <button
            type="button"
            onClick={() => {
              setDrawerOpen(false);
              setModelsOpen((v) => !v);
            }}
            disabled={!live}
            className={`inline-flex shrink-0 items-center gap-1 rounded-full border px-2.5 py-1.5 transition disabled:opacity-50 ${
              modelsOpen || (activeModel && activeModel.job_id !== jobId)
                ? "border-violet-400 bg-violet-500/25 text-violet-100"
                : "border-slate-700 bg-slate-800 text-slate-200 hover:bg-slate-700"
            }`}
            title={t("Switch between Facial Scan / CBCT / IOS models without leaving the call", "Chuyển sang mô hình Facial Scan / CBCT / IOS khác mà không rời phòng họp")}
            aria-label={t("Switch 3D model", "Chuyển mô hình 3D")}
          >
            <Layers size={13} />
            <span className="hidden lg:inline">{t("Models", "Mô hình")}</span>
          </button>
        )}

        {typeof navigator !== "undefined" && Boolean(navigator.mediaDevices?.getDisplayMedia) && (
          <button
            type="button"
            onClick={() => void toggleScreenShare()}
            className={`inline-flex shrink-0 items-center gap-1 rounded-full border px-2.5 py-1.5 transition ${
              sharingScreen
                ? "border-sky-400 bg-sky-600 text-white"
                : "border-slate-700 bg-slate-800 text-slate-200 hover:bg-slate-700"
            }`}
            title={sharingScreen ? t("Stop screen sharing", "Dừng chia sẻ màn hình") : t("Share screen (no login required)", "Chia sẻ màn hình (Zoom-style, không cần đăng nhập)")}
            aria-label={sharingScreen ? t("Stop screen sharing", "Dừng chia sẻ màn hình") : t("Share screen", "Chia sẻ màn hình")}
          >
            {sharingScreen ? <MonitorOff size={13} /> : <MonitorUp size={13} />}
            <span className="hidden xl:inline">{sharingScreen ? t("Stop", "Dừng") : "Share"}</span>
          </button>
        )}

        <button
          type="button"
          onClick={() => toggleDrawer("plan")}
          className={`relative inline-flex shrink-0 items-center gap-1 rounded-full border px-2.5 py-1.5 transition ${
            drawerOpen && drawerTab === "plan"
              ? "border-emerald-400 bg-emerald-500/25 text-emerald-100"
              : "border-slate-700 bg-slate-800 text-slate-200 hover:bg-slate-700"
          }`}
          title={t("Surgical plan & clinical notes", "Kế hoạch phẫu thuật & Ý kiến bác sĩ")}
          aria-label={t("Surgical plan", "Kế hoạch phẫu thuật")}
        >
          <ClipboardList size={13} />
          <span className="hidden md:inline">{t("Plan", "Kế hoạch")}</span>
          {planItems.length > 0 && (
            <span className="inline-flex h-4 min-w-4 items-center justify-center rounded-full bg-emerald-500 px-1 text-[9.5px] font-bold text-slate-950">
              {planItems.length}
            </span>
          )}
        </button>

        <button
          type="button"
          onClick={() => toggleDrawer("people")}
          className={`relative inline-flex shrink-0 items-center gap-1 rounded-full border px-2.5 py-1.5 transition ${
            drawerOpen && drawerTab === "people"
              ? "border-sky-400 bg-sky-500/20 text-sky-200"
              : "border-slate-700 bg-slate-800 text-slate-200 hover:bg-slate-700"
          }`}
          title={t("Participants", "Danh sách người tham dự")}
          aria-label={t("Participants", "Người tham dự")}
        >
          <Users size={13} />
          <span className="text-[11px]">{peers.length}</span>
        </button>

        <button
          type="button"
          onClick={() => toggleDrawer("chat")}
          className={`relative inline-flex shrink-0 items-center gap-1 rounded-full border px-2.5 py-1.5 transition ${
            chatOpen
              ? "border-sky-400 bg-sky-500/20 text-sky-200"
              : "border-slate-700 bg-slate-800 text-slate-200 hover:bg-slate-700"
          }`}
          title={t("Consultation chat", "Chat hội chẩn")}
        >
          <MessageSquare size={13} />
          <span className="hidden sm:inline">Chat</span>
          {unread > 0 && (
            <span className="absolute -right-1 -top-1 inline-flex h-4 min-w-4 items-center justify-center rounded-full bg-rose-500 px-1 text-[10px] font-bold text-white">
              {unread > 99 ? "99+" : unread}
            </span>
          )}
        </button>

        {inCall && (
          <button
            type="button"
            onClick={leaveCall}
            className="inline-flex shrink-0 items-center rounded-full border border-rose-500 bg-rose-600 px-2.5 py-1.5 text-white hover:bg-rose-500"
            title={t("Leave call", "Rời cuộc gọi")}
            aria-label={t("Leave call", "Rời cuộc gọi")}
          >
            <PhoneOff size={13} />
          </button>
        )}
      </div>
      </div>
    </>
  );
}
