import { clsx, type ClassValue } from "clsx";
import { twMerge } from "tailwind-merge";
import type { Job } from "@/shared/api/types";
import { tx } from "@/shared/i18n/locale";
export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs));
}
export function bytes(n: number) {
  return n < 1048576
    ? `${(n / 1024).toFixed(0)} KB`
    : `${(n / 1048576).toFixed(1)} MB`;
}
const dateTime = new Intl.DateTimeFormat("vi-VN", {
  day: "2-digit",
  month: "2-digit",
  year: "numeric",
  hour: "2-digit",
  minute: "2-digit",
});

/** Parse an API timestamp; null when absent or unparseable so callers never render "Invalid Date". */
export function parseDate(value: string | null | undefined): Date | null {
  if (!value) return null;
  const parsed = new Date(value);
  return Number.isNaN(parsed.getTime()) ? null : parsed;
}

/** The app's single timestamp format: "27/11/2026 09:30". */
export function date(value: string | null | undefined) {
  const parsed = parseDate(value);
  if (!parsed) return "—";
  const part = Object.fromEntries(dateTime.formatToParts(parsed).map((p) => [p.type, p.value]));
  return `${part.day}/${part.month}/${part.year} ${part.hour}:${part.minute}`;
}

/** Job progress arrives as a 0..1 fraction; clamp it so a bad value can't render "4500%". */
export function progressFraction(value: number | null | undefined) {
  if (typeof value !== "number" || !Number.isFinite(value)) return 0;
  return Math.min(1, Math.max(0, value));
}

export function progressPercent(value: number | null | undefined) {
  return Math.round(progressFraction(value) * 100);
}

/** "CPU · BALANCED"-style engine/preset label that omits whatever the API left out. */
export function engineLabel(options: Partial<Pick<Job["options"], "engine" | "preset">> | null | undefined) {
  return [options?.engine || "cpu", options?.preset].filter(Boolean).join(" · ").toUpperCase();
}

const projectDay = new Intl.DateTimeFormat("en-GB", {
  day: "2-digit",
  month: "2-digit",
  timeZone: "Asia/Ho_Chi_Minh",
});

export function projectName(job: Pick<Job, "id" | "project_name" | "created_at">) {
  return job.project_name?.trim()
    || `${tx("Scan", "Bản quét")} ${parseDate(job.created_at) ? `${projectDay.format(parseDate(job.created_at)!)} · ` : ""}${job.id.slice(0, 8).toUpperCase()}`;
}

/** Accent-insensitive text for Vietnamese search: "nguyen" finds "Nguyễn". */
export function searchText(value: string) {
  return value.toLocaleLowerCase("vi-VN").normalize("NFD").replace(/\p{M}/gu, "").replace(/đ/g, "d");
}

/** Every term of the query appears somewhere in the given fields. */
export function matchesSearch(query: string, fields: (string | null | undefined)[]) {
  const terms = searchText(query.trim()).split(/\s+/).filter(Boolean);
  if (!terms.length) return true;
  const text = searchText(fields.filter(Boolean).join(" "));
  return terms.every((term) => text.includes(term));
}

/** Wall time between two timestamps: "45s", "12 min", "1h 5m" (or Vietnamese when locale is "vi"); null when unknown. */
export function duration(start: string | null | undefined, end: string | null | undefined) {
  const from = parseDate(start);
  const to = parseDate(end);
  if (!from || !to || to < from) return null;
  const seconds = Math.round((to.getTime() - from.getTime()) / 1000);
  if (seconds < 60) return tx(`${seconds}s`, `${seconds} giây`);
  const minutes = Math.round(seconds / 60);
  if (minutes < 60) return tx(`${minutes} min`, `${minutes} phút`);
  const hours = Math.floor(minutes / 60);
  return minutes % 60
    ? tx(`${hours}h ${minutes % 60}m`, `${hours} giờ ${minutes % 60} phút`)
    : tx(`${hours}h`, `${hours} giờ`);
}
