import { useEffect, useRef, useState, type CSSProperties, type PointerEvent } from "react";
import bustUrl from "@/assets/reface-login.webp";
import { useLocale } from "@/shared/i18n/locale";

// Toạ độ theo pixel của ảnh gốc 1122 × 1402. Độ sâu (z) là số minh hoạ cho panel thương hiệu.
const W = 1122;
const H = 1402;

type Landmark = { id: string; nameEn: string; nameVi: string; x: number; y: number; z: number };

const LANDMARKS: Landmark[] = [
  { id: "g", nameEn: "Glabella", nameVi: "Glabella", x: 778, y: 398, z: 14.2 },
  { id: "en", nameEn: "Medial canthus", nameVi: "Khoé mắt trong", x: 738, y: 452, z: 8.6 },
  { id: "zy", nameEn: "Zygoma", nameVi: "Gò má", x: 572, y: 520, z: 6.1 },
  { id: "prn", nameEn: "Pronasale", nameVi: "Đỉnh mũi", x: 884, y: 548, z: 21.4 },
  { id: "al", nameEn: "Nasal ala", nameVi: "Cánh mũi", x: 818, y: 578, z: 15.8 },
  { id: "t", nameEn: "Tragion", nameVi: "Tragion", x: 398, y: 604, z: -2.3 },
  { id: "ls", nameEn: "Upper lip", nameVi: "Môi trên", x: 866, y: 642, z: 17.9 },
  { id: "ch", nameEn: "Cheilion", nameVi: "Khoé miệng", x: 764, y: 680, z: 11.2 },
  { id: "go", nameEn: "Gonion", nameVi: "Góc hàm", x: 476, y: 712, z: 1.7 },
  { id: "pg", nameEn: "Pogonion", nameVi: "Cằm", x: 872, y: 792, z: 16.5 },
].sort((a, b) => a.y - b.y);

// Cạnh lưới nối các điểm mốc: nét gạch khi chưa quét, nét liền khi cả hai đầu đã quét.
const EDGES: [string, string][] = [
  ["g", "en"], ["en", "prn"], ["g", "prn"], ["en", "zy"], ["en", "al"], ["prn", "al"],
  ["zy", "al"], ["zy", "t"], ["t", "go"], ["zy", "ch"], ["al", "ls"], ["al", "ch"],
  ["ls", "ch"], ["ch", "pg"], ["ls", "pg"], ["go", "ch"], ["go", "pg"], ["zy", "go"],
];

const byId = Object.fromEntries(LANDMARKS.map((l) => [l.id, l]));
const SWEEP_TOP = 0.2;
const SWEEP_BOTTOM = 0.62;

export function LoginScanPanel() {
  const { isEn, t } = useLocale();
  const frameRef = useRef<HTMLDivElement>(null);
  const pointerRef = useRef(false);
  const [scanY, setScanY] = useState(SWEEP_BOTTOM * H);
  const [focus, setFocus] = useState<Landmark | null>(null);

  // Tia quét tự chạy khi không có con trỏ; giữ yên nếu người dùng muốn giảm chuyển động.
  useEffect(() => {
    if (!window.matchMedia || window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    let raf = 0;
    let start = performance.now();
    const period = 5200;
    const tick = (now: number) => {
      if (pointerRef.current) {
        start = now;
      } else {
        const t = ((now - start) % period) / period;
        const eased = t < 0.8 ? t / 0.8 : 1; // quét xuống rồi dừng một nhịp ở cuối
        setScanY((SWEEP_TOP + (SWEEP_BOTTOM - SWEEP_TOP) * eased) * H);
      }
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, []);

  function track(event: PointerEvent<HTMLDivElement>) {
    const box = frameRef.current?.getBoundingClientRect();
    if (!box) return;
    const x = ((event.clientX - box.left) / box.width) * W;
    const y = ((event.clientY - box.top) / box.height) * H;
    pointerRef.current = true;
    setScanY(Math.min(Math.max(y, 0), H));
    let nearest: Landmark | null = null;
    let best = 120 * 120;
    for (const l of LANDMARKS) {
      const d = (l.x - x) ** 2 + (l.y - y) ** 2;
      if (d < best) {
        best = d;
        nearest = l;
      }
    }
    setFocus(nearest);
  }

  function release() {
    pointerRef.current = false;
    setFocus(null);
  }

  const scanned = LANDMARKS.filter((l) => l.y <= scanY);
  const shown = focus ?? scanned.at(-1) ?? null;
  const progress = scanY / H;

  return (
    <div className="login-scan" aria-hidden="true">
      <div
        ref={frameRef}
        className="login-scan-frame"
        style={{ "--scan-y": `${progress * 100}%` } as CSSProperties}
        onPointerMove={track}
        onPointerDown={track}
        onPointerLeave={release}
        onPointerCancel={release}
      >
        <img src={bustUrl} alt="" draggable={false} />
        <div className="login-scan-trail" />
        <svg viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none">
          {EDGES.map(([a, b]) => {
            const p = byId[a];
            const q = byId[b];
            const done = p.y <= scanY && q.y <= scanY;
            return (
              <line
                key={`${a}-${b}`}
                x1={p.x}
                y1={p.y}
                x2={q.x}
                y2={q.y}
                className={done ? "is-done" : undefined}
              />
            );
          })}
          {LANDMARKS.map((l) => {
            const done = l.y <= scanY;
            const active = shown?.id === l.id;
            return (
              <g
                key={l.id}
                transform={`translate(${l.x} ${l.y})`}
                className={active ? "is-active" : done ? "is-done" : undefined}
              >
                <circle r="22" className="halo" />
                <circle r="7" />
              </g>
            );
          })}
        </svg>
        <div className="login-scan-line" />
      </div>

      <div className="login-scan-readout">
        <div>
          <span>{shown ? (isEn ? shown.nameEn : shown.nameVi) : t("Waiting for scan", "Đang chờ tia quét")}</span>
          <strong>
            {shown
              ? `${shown.z > 0 ? "+" : ""}${isEn ? shown.z.toFixed(1) : shown.z.toFixed(1).replace(".", ",")} mm`
              : "—"}
          </strong>
        </div>
        <div>
          <span>{t("Landmarks scanned", "Điểm mốc đã quét")}</span>
          <strong>
            {scanned.length}/{LANDMARKS.length}
          </strong>
        </div>
      </div>
    </div>
  );
}
