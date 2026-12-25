import { useEffect, useRef, useState } from "react";
import { Bell, BellRing, Check } from "lucide-react";
import { stageText } from "@/shared/i18n/vi";
import { tx, useLocale } from "@/shared/i18n/locale";
import type { Job } from "@/shared/api/types";
import { parseDate, progressFraction, progressPercent, projectName } from "@/shared/lib/utils";
import { Status } from "@/shared/components/common";
import { reconstructionStages } from "./progress-text";

/** What each step does, in words a clinician reads at a glance. */
const stageHint: Record<string, string> = {
  get extracting_frames() { return tx("Extracting sharp frames from video", "Tách các khung hình rõ nét từ video"); },
  get detecting_markers() { return tx("Detecting ArUco marker board in each frame", "Tìm bảng marker ArUco trong từng khung"); },
  get sfm() { return tx("Building 3D point cloud from multiple views", "Dựng đám mây điểm 3D từ nhiều góc nhìn"); },
  get meshing() { return tx("Reconstructing a continuous surface mesh", "Nối các điểm thành bề mặt liền"); },
  get calibrating() { return tx("Scaling geometry to real millimetres", "Quy đổi kích thước về milimét thật"); },
  get texturing() { return tx("Projecting skin texture onto the surface", "Phủ màu da từ khung hình lên bề mặt"); },
  get analysing() { return tx("Checking quality and packaging outputs", "Kiểm tra chất lượng và đóng gói kết quả"); },
};

type RunJob = Pick<Job, "status" | "stage" | "progress" | "queue_position" | "started_at">;

/** Seconds as "4:05" or "1:02:05". */
export function clock(seconds: number) {
  const s = Math.max(0, Math.floor(seconds));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const pad = (n: number) => String(n).padStart(2, "0");
  return h ? `${h}:${pad(m)}:${pad(s % 60)}` : `${m}:${pad(s % 60)}`;
}

/** Rough time left from the pace so far; null until there is enough progress to judge. */
export function remainingSeconds(elapsed: number, fraction: number) {
  if (fraction < 0.05 || fraction >= 1 || elapsed <= 0) return null;
  return (elapsed * (1 - fraction)) / fraction;
}

function remainingText(seconds: number | null) {
  if (seconds == null) return tx("Estimating…", "Đang ước tính…");
  if (seconds < 60) return tx("< 1 min left", "Còn dưới 1 phút");
  const minutes = Math.round(seconds / 60);
  if (minutes < 60) return tx(`~${minutes} min left`, `Còn khoảng ${minutes} phút`);
  return tx(`~${Math.floor(minutes / 60)}h ${minutes % 60}m left`, `Còn khoảng ${Math.floor(minutes / 60)} giờ ${minutes % 60} phút`);
}

function useNow(active: boolean) {
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    if (!active) return;
    const id = window.setInterval(() => setNow(Date.now()), 1000);
    return () => window.clearInterval(id);
  }, [active]);
  return now;
}

/** How far the current step's segment is filled: the overall fraction spread evenly over the steps. */
function segmentFill(index: number, current: number, fraction: number) {
  if (index < current) return 1;
  if (index > current) return 0;
  const within = fraction * reconstructionStages.length - current;
  return Math.min(0.92, Math.max(0.08, within));
}

export function RunPanel({ job }: { job: RunJob }) {
  const { t } = useLocale();
  const running = job.status === "running";
  const current = running ? reconstructionStages.indexOf(job.stage || "") : -1;
  const fraction = progressFraction(job.progress);
  const now = useNow(running);
  const started = parseDate(job.started_at);
  const elapsed = running && started ? (now - started.getTime()) / 1000 : null;
  const stageName = job.stage ? stageText[job.stage] || job.stage : null;

  return (
    <section className="run-panel surface" aria-labelledby="run-title">
      <header className="run-head">
        <div className="run-head-main">
          <div className="run-eyebrow">
            <Status job={job} />
            {current >= 0 && (
              <span className="mono">{t(`Step ${current + 1}/${reconstructionStages.length}`, `Bước ${current + 1}/${reconstructionStages.length}`)}</span>
            )}
          </div>
          <h2 id="run-title">
            {running
              ? stageName || t("Processing", "Đang xử lý")
              : job.queue_position
                ? t(`Queued · position ${job.queue_position} in queue`, `Đang chờ · vị trí ${job.queue_position} trong hàng đợi`)
                : t("Waiting for processor", "Đang chờ bộ xử lý")}
          </h2>
        </div>
        <div className="run-head-figure">
          <strong className="mono">{progressPercent(job.progress)}<small>%</small></strong>
          {running && (
            <span className="run-time">
              {elapsed != null && <span className="mono">{clock(elapsed)} {t("elapsed", "đã chạy")}</span>}
              {elapsed != null && <span>{remainingText(remainingSeconds(elapsed, fraction))}</span>}
            </span>
          )}
        </div>
      </header>

      <div
        className="run-segments"
        role="progressbar"
        aria-label={t("Reconstruction progress", "Tiến trình tái tạo")}
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={progressPercent(job.progress)}
        aria-valuetext={current >= 0 ? t(`${progressPercent(job.progress)}%, step ${current + 1}/${reconstructionStages.length}`, `${progressPercent(job.progress)}%, bước ${current + 1}/${reconstructionStages.length}`) : undefined}
      >
        {reconstructionStages.map((stage, index) => (
          <span
            key={stage}
            className={index === current ? "run-active" : index < current ? "run-done" : undefined}
            style={{ "--fill": segmentFill(index, current, fraction) } as React.CSSProperties}
          />
        ))}
      </div>

      <div className="run-body">
        <ol className="run-timeline" aria-label={t("Processing steps", "Các bước xử lý")}>
          {reconstructionStages.map((stage, index) => {
            const state = index < current ? "done" : index === current ? "active" : "pending";
            return (
              <li key={stage} className={`run-step run-${state}`} aria-current={state === "active" ? "step" : undefined}>
                <span className="run-step-dot" aria-hidden="true">
                  {state === "done" ? <Check size={12} strokeWidth={3} /> : state === "active" ? <span /> : null}
                </span>
                <div>
                  <strong>{stageText[stage] || stage}</strong>
                  {state === "active" ? (
                    <span className="run-step-note">{stageHint[stage]}</span>
                  ) : state === "done" ? (
                    <span className="run-step-note">{t("Completed", "Hoàn tất")}</span>
                  ) : null}
                </div>
              </li>
            );
          })}
        </ol>
        <StagePreview stage={running ? job.stage : null} />
      </div>

      <footer className="run-foot">
        <p className="hint">{t("You can leave this page; processing continues in the background.", "Bạn có thể rời trang; máy chủ vẫn tiếp tục xử lý.")}</p>
        <NotifyButton />
      </footer>
    </section>
  );
}

/* ---------------------------------------------------------------------------
   Preview: an illustration of what the current step does to the scan. When the
   API exposes a real preview frame for the step, it replaces the drawing.
   ------------------------------------------------------------------------- */

// Deterministic points inside the face outline, so the cloud is stable between renders.
const facePoints = (() => {
  const points: [number, number][] = [];
  let seed = 7;
  const rand = () => ((seed = (seed * 9301 + 49297) % 233280) / 233280);
  while (points.length < 140) {
    const x = rand() * 2 - 1;
    const y = rand() * 2 - 1;
    if (x * x + y * y <= 1) points.push([100 + x * 52, 92 + y * 68]);
  }
  return points;
})();

function FaceOutline() {
  return <ellipse cx="100" cy="92" rx="56" ry="72" className="pv-outline" />;
}

function PreviewArt({ stage }: { stage: string }) {
  switch (stage) {
    case "extracting_frames":
      return (
        <g className="pv-frames">
          {[0, 1, 2, 3, 4].map((i) => (
            <g key={i} transform={`translate(${-14 + i * 46} 52)`}>
              <rect width="40" height="80" rx="4" className="pv-frame" style={{ animationDelay: `${i * 0.25}s` }} />
              <ellipse cx="20" cy="40" rx="11" ry="16" className="pv-outline" />
            </g>
          ))}
        </g>
      );
    case "detecting_markers":
      return (
        <g>
          <FaceOutline />
          {[[20, 30], [150, 30], [20, 130], [150, 130]].map(([x, y], i) => (
            <g key={i} transform={`translate(${x} ${y})`}>
              <rect width="30" height="30" className="pv-marker" />
              <rect x="7" y="7" width="8" height="8" className="pv-marker-bit" />
              <rect x="15" y="15" width="8" height="8" className="pv-marker-bit" />
              <rect x="-5" y="-5" width="40" height="40" className="pv-lock" style={{ animationDelay: `${i * 0.4}s` }} />
            </g>
          ))}
        </g>
      );
    case "sfm":
      return (
        <g>
          {facePoints.map(([x, y], i) => (
            <circle key={i} cx={x} cy={y} r="1.6" className="pv-point" style={{ animationDelay: `${(i % 28) * 0.08}s` }} />
          ))}
        </g>
      );
    case "meshing":
      return (
        <g>
          {facePoints.slice(0, 70).map(([x, y], i, all) => {
            const [nx, ny] = all[(i * 7 + 3) % all.length];
            return <line key={i} x1={x} y1={y} x2={nx} y2={ny} className="pv-edge" style={{ animationDelay: `${(i % 20) * 0.06}s` }} />;
          })}
          <FaceOutline />
        </g>
      );
    case "calibrating":
      return (
        <g>
          <FaceOutline />
          <line x1="44" y1="176" x2="156" y2="176" className="pv-ruler" />
          {Array.from({ length: 9 }, (_, i) => (
            <line key={i} x1={44 + i * 14} y1="170" x2={44 + i * 14} y2={i % 2 ? 176 : 166} className="pv-ruler" />
          ))}
          <text x="100" y="160" className="pv-label">112 mm</text>
        </g>
      );
    case "texturing":
      return (
        <g>
          <defs>
            <radialGradient id="pv-skin" cx="45%" cy="40%" r="65%">
              <stop offset="0%" stopColor="#f1c7a8" />
              <stop offset="100%" stopColor="#9a6a52" />
            </radialGradient>
          </defs>
          <ellipse cx="100" cy="92" rx="56" ry="72" fill="url(#pv-skin)" className="pv-paint" />
          <FaceOutline />
        </g>
      );
    default:
      return (
        <g>
          <FaceOutline />
          {[[78, 74], [122, 74], [100, 100], [84, 128], [116, 128]].map(([x, y], i) => (
            <circle key={i} cx={x} cy={y} r="3" className="pv-landmark" style={{ animationDelay: `${i * 0.2}s` }} />
          ))}
        </g>
      );
  }
}

function StagePreview({ stage }: { stage: string | null }) {
  const { t } = useLocale();
  return (
    <figure className="run-preview viewfinder" aria-hidden="true">
      <span className="run-preview-tag">{stage ? t("Current step", "Minh họa bước hiện tại") : t("Not started", "Chưa bắt đầu")}</span>
      {stage ? (
        <svg viewBox="0 0 200 184" key={stage}>
          <PreviewArt stage={stage} />
        </svg>
      ) : (
        <div className="run-preview-idle">{t("Waiting for processor to start", "Đang chờ bộ xử lý nhận ca")}</div>
      )}
      {stage && <span className="run-preview-sweep" />}
    </figure>
  );
}

/* ---------------------------------------------------------------------------
   Completion notice: a browser notification and a live tab title.
   ------------------------------------------------------------------------- */

const notifyKey = "reconstruction-notify";

function NotifyButton() {
  const { t } = useLocale();
  const supported = typeof window !== "undefined" && "Notification" in window;
  const [on, setOn] = useState(() => supported && Notification.permission === "granted" && sessionStorage.getItem(notifyKey) === "1");
  if (!supported) return null;
  const denied = Notification.permission === "denied";
  return (
    <button
      type="button"
      className="run-notify"
      aria-pressed={on}
      disabled={denied}
      title={denied ? t("Browser notifications are blocked", "Trình duyệt đang chặn thông báo") : undefined}
      onClick={async () => {
        if (on) {
          sessionStorage.removeItem(notifyKey);
          setOn(false);
          return;
        }
        const permission = Notification.permission === "granted" ? "granted" : await Notification.requestPermission();
        if (permission === "granted") {
          sessionStorage.setItem(notifyKey, "1");
          setOn(true);
        }
      }}
    >
      {on ? <BellRing size={16} /> : <Bell size={16} />}
      {on ? t("Notifying when done", "Sẽ báo khi xong") : t("Notify when done", "Báo tôi khi xong")}
    </button>
  );
}

/** Puts the percentage in the tab title while a case runs, and notifies once it ends if asked. */
export function useRunWatch(job: (RunJob & Pick<Job, "id" | "project_name" | "created_at">) | undefined) {
  const previous = useRef<Job["status"] | null>(null);
  const active = job?.status === "running" || job?.status === "queued";
  const percent = job ? progressPercent(job.progress) : 0;
  const name = job ? projectName(job) : "";

  useEffect(() => {
    if (!job || !active) return;
    const original = document.title;
    document.title = job.status === "running"
      ? `(${percent}%) ${name}`
      : `(${tx("Queued", "Đang chờ")}) ${name}`;
    return () => {
      document.title = original;
    };
  }, [active, job?.status, percent, name]);

  useEffect(() => {
    if (!job) return;
    const was = previous.current;
    previous.current = job.status;
    if (!was || (was !== "running" && was !== "queued") || active) return;
    if (!("Notification" in window) || Notification.permission !== "granted" || sessionStorage.getItem(notifyKey) !== "1") return;
    new Notification(
      job.status === "succeeded"
        ? tx("Reconstruction complete", "Tái tạo hoàn tất")
        : tx("Reconstruction stopped", "Tái tạo đã dừng"),
      {
        body: job.status === "succeeded"
          ? tx(`${name} is ready to review.`, `${name} đã sẵn sàng để xem.`)
          : tx(`${name}: ${job.status === "failed" ? "processing failed" : "cancelled"}.`, `${name}: ${job.status === "failed" ? "xử lý thất bại" : "đã hủy"}.`),
      },
    );
  }, [job?.status]);
}
