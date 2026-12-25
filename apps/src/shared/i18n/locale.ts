import { useSyncExternalStore } from "react";

export type Locale = "en" | "vi";

export const LOCALE_STORAGE_KEY = "reface.lang";

const listeners = new Set<() => void>();

export function readStoredLocale(): Locale {
  try {
    const raw = window.localStorage.getItem(LOCALE_STORAGE_KEY);
    return raw === "vi" ? "vi" : "en";
  } catch {
    return "en";
  }
}

let currentLocale: Locale = typeof window !== "undefined" ? readStoredLocale() : "en";

function syncHtmlLang(locale: Locale) {
  if (typeof document !== "undefined") {
    document.documentElement.lang = locale;
  }
}

syncHtmlLang(currentLocale);

export function getLocale(): Locale {
  return currentLocale;
}

export function setLocale(next: Locale, persist = true): void {
  const normalized: Locale = next === "vi" ? "vi" : "en";
  if (persist) {
    try {
      window.localStorage.setItem(LOCALE_STORAGE_KEY, normalized);
    } catch {
      /* ignore storage errors in private/restricted browsers */
    }
  }
  syncHtmlLang(normalized);
  if (currentLocale === normalized) return;
  currentLocale = normalized;
  listeners.forEach((listener) => listener());
}

export function subscribeLocale(listener: () => void): () => void {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}

export function tx(en: string, vi: string, locale?: Locale): string {
  return (locale ?? currentLocale) === "vi" ? vi : en;
}

export function useLocale() {
  const locale = useSyncExternalStore<Locale>(subscribeLocale, getLocale, () => "en");
  const isEn = locale === "en";
  const t = (en: string, vi: string) => (locale === "vi" ? vi : en);
  const toggleLocale = () => setLocale(locale === "en" ? "vi" : "en");
  return { locale, isEn, setLocale, toggleLocale, t };
}

const API_ERROR_EN: Record<string, string> = {
  studio_conflict: "Another user saved this canvas after you opened it. Reload the latest version or overwrite.",
  share_self: "You cannot share a project with its owner.",
  share_limit: "Each canvas can be shared with up to 50 email addresses.",
  share_not_found: "This email does not have access.",
  canvas_read_only: "You have view-only access to this canvas.",
  unauthorized: "You are not signed in or your session has expired.",
  forbidden: "You do not have permission to perform this action.",
  csrf_failed: "Request could not be verified. Please reload the page.",
  storage_unavailable: "File storage is temporarily unavailable. Please try again later.",
  storage_object_missing: "This file is no longer available in storage.",
  storage_not_configured: "File storage is not configured on the server.",
  not_found: "Resource not found.",
  job_not_found: "Case not found.",
  file_not_found: "Output file not found.",
  job_not_finished: "Processing has not finished yet.",
  job_failed: "Processing failed. No results are available.",
  result_not_available: "The requested output is not available for this case.",
  canvas_locked: "Another clinician is editing the mesh or texture. Please wait.",
  canvas_lock_required: "An edit lock is required before saving mesh or texture changes.",
  version_not_found: "Version not found.",
  version_conflict: "A newer version exists. Please review version history.",
  queue_full: "The processing queue is full. Please try again later.",
  file_too_large: "Uploaded file exceeds the maximum allowed size.",
  unsupported_file_type: "Unsupported file format.",
  invalid_options: "Invalid reconstruction options.",
  engine_unavailable: "Selected processing engine is unavailable on this server.",
  gpu_execution_failed: "CUDA Dense MVS failed; GPU jobs will not fall back to CPU.",
  validation_error: "Invalid request data.",
  invalid_input: "Invalid input.",
  invalid_marker: "Invalid marker settings.",
  invalid_project: "Invalid Studio project data.",
  invalid_mesh: "Invalid 3D mesh in Studio project.",
  invalid_texture: "Invalid texture in Studio project.",
  invalid_mark: "Invalid annotation data.",
  method_not_allowed: "HTTP method not supported.",
  internal_error: "Unexpected server error.",
  video_not_found: "Source video file was not found.",
  video_unreadable: "Could not read the uploaded video (corrupted file or unsupported codec).",
  no_usable_frames: "Could not extract sharp frames from the video.",
  marker_not_detected: "No ArUco markers were detected in the video.",
  frame_extraction_failed: "Frame extraction failed.",
  marker_detection_failed: "ArUco marker detection failed.",
  sfm_failed: "3D reconstruction (SfM) failed.",
  meshing_failed: "Surface meshing failed.",
  calibration_failed: "1:1 mm scale calibration failed.",
  texturing_failed: "Texture mapping or 3D print export failed.",
  clinical_analysis_failed: "Finalizing reconstruction output failed.",
  reconstruction_failed: "3D reconstruction failed.",
  timeout: "Processing timed out.",
};

const VI_DIACRITIC_RE = /[\u00c0-\u024f\u1e00-\u1eff]/;

export function translateApiError(
  code: string | undefined,
  fallbackMessage: string,
  locale?: Locale,
): string {
  const active = locale ?? currentLocale;
  if (active === "vi") return fallbackMessage;
  if (code && API_ERROR_EN[code]) return API_ERROR_EN[code];
  if (fallbackMessage && !VI_DIACRITIC_RE.test(fallbackMessage)) return fallbackMessage;
  return "Request failed. Please try again.";
}
