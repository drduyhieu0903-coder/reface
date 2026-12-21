import { studioKeys } from "@/features/studio/keys";
import { useQuery } from "@tanstack/react-query";
import { Eye } from "lucide-react";
import { useRouterState } from "@tanstack/react-router";
import { useCallback, useEffect, useRef, useState } from "react";
import { Loading } from "@/shared/components/common";
import { Button } from "@/shared/ui/button";
import { applyOp, STUDIO_MESSAGES, type Mark, type MarkState, type Op } from "@/features/collab";

const publicStudioPath = "/api/v1/public/canvas/studio";
type GuestEvent =
  | { t: "welcome"; seq: number; marks: Mark[]; files_version: number }
  | { t: "op"; seq: number; op: Op }
  | { t: "snapshot"; version: number };

function publicStudio(token: string, signal: AbortSignal, method: "GET" | "HEAD") {
  return fetch(publicStudioPath, {
    method, signal, credentials: "omit", cache: "no-store", referrerPolicy: "no-referrer",
    headers: { Authorization: `Bearer ${token}` },
  });
}

export function PublicCanvasPage() {
  const token = useRouterState({ select: (state) => state.location.hash });
  return <PublicCanvas key={token} token={token} />;
}

function PublicCanvas({ token }: { token: string }) {
  const valid = /^[A-Za-z0-9_-]{43}$/.test(token);
  const iframe = useRef<HTMLIFrameElement>(null);
  const marks = useRef<Map<string, MarkState> | null>(null);
  const [filesVersion, setFilesVersion] = useState<number>();
  const [revoked, setRevoked] = useState(false);
  const canvas = useQuery({
    queryKey: studioKeys.publicCanvas(token),
    enabled: valid,
    staleTime: Infinity,
    gcTime: 0,
    retry: false,
    queryFn: async ({ signal }) => {
      const response = await publicStudio(token, signal, "GET");
      if (response.status === 404) return null;
      if (!response.ok) throw new Error("Không thể tải canvas.");
      return { html: await response.text(), version: Number(response.headers.get("X-Canvas-Files-Version")) };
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
      if (!response.ok) throw new Error("Không thể kiểm tra liên kết.");
      return true;
    },
  });

  const syncMarks = useCallback(() => {
    if (marks.current) {
      iframe.current?.contentWindow?.postMessage({
        type: STUDIO_MESSAGES.RESET, marks: [...marks.current.values()],
      }, "*");
    }
  }, []);
  const { data, refetch } = canvas;
  useEffect(() => {
    if (data && filesVersion !== undefined && filesVersion > data.version) void refetch();
  }, [filesVersion, data, refetch]);

  const unavailable = !valid || canvas.data === null || access.data === false || revoked;
  useEffect(() => {
    if (unavailable) return;
    let socket: WebSocket;
    let reconnect: ReturnType<typeof setTimeout>;
    let stopped = false;
    let attempt = 0;
    let seq = -1;
    const connect = () => {
      const scheme = location.protocol === "https:" ? "wss:" : "ws:";
      socket = new WebSocket(`${scheme}//${location.host}/api/v1/public/canvas/live`);
      socket.onopen = () => socket.send(token);
      socket.onmessage = ({ data }) => {
        const message = JSON.parse(data) as GuestEvent;
        if (message.t === "welcome") {
          attempt = 0;
          seq = message.seq;
          marks.current = new Map(message.marks.map((mark) => [mark.id, { ...mark, seq, by: null }]));
          setFilesVersion(message.files_version);
          syncMarks();
        } else if (message.t === "op" && marks.current && message.seq > seq) {
          seq = message.seq;
          marks.current = applyOp(marks.current, message.op, seq, null);
          iframe.current?.contentWindow?.postMessage({ type: STUDIO_MESSAGES.APPLY, op: message.op }, "*");
        } else if (message.t === "snapshot") {
          setFilesVersion(message.version);
        }
      };
      socket.onclose = ({ code }) => {
        if (stopped) return;
        if (code === 4404) setRevoked(true);
        else reconnect = setTimeout(connect, Math.min(500 * 2 ** attempt++, 10000));
      };
    };
    connect();
    return () => {
      stopped = true;
      clearTimeout(reconnect);
      socket.close();
    };
  }, [token, unavailable, syncMarks]);

  if (unavailable) {
    return <main className="auth-page" id="main-content">
      <section className="surface auth-panel">
        <h1>Liên kết không còn khả dụng</h1>
        <p className="hint mt-3">Hãy xin liên kết mới từ người đã chia sẻ dự án.</p>
      </section>
    </main>;
  }
  if (canvas.isError) {
    return <main className="auth-page" id="main-content">
      <section className="surface auth-panel">
        <h1>Không thể tải canvas</h1>
        <Button className="mt-5" onClick={() => void canvas.refetch()}>Thử lại</Button>
      </section>
    </main>;
  }
  if (!canvas.data) return <main className="auth-page" id="main-content"><Loading text="Đang tải canvas…" /></main>;

  return (
    <main id="main-content" className="public-canvas">
      <header className="flex items-center justify-between gap-3">
        <h1 className="text-xl">Canvas 3D</h1>
        <span className="inline-flex items-center gap-1.5 text-sm text-muted-foreground">
          <Eye size={16} aria-hidden="true" /> Chỉ xem
        </span>
      </header>
      <iframe key={canvas.data.version} ref={iframe} title="Canvas 3D chỉ xem" srcDoc={canvas.data.html}
        onLoad={syncMarks} sandbox="allow-scripts" referrerPolicy="no-referrer" />
    </main>
  );
}
