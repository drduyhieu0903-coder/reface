import type { CanvasRole } from "@/shared/api/types";

export type MarkKind = "stroke" | "measurement" | "annotation";
export type Mark = { id: string; kind: MarkKind; data: Record<string, unknown> };
export type MarkState = Mark & { seq: number; by: string | null };
export type Op = { type: "mark.add"; mark: Mark } | { type: "mark.update"; id: string; data: Record<string, unknown> } | { type: "mark.delete"; id: string } | { type: "marks.reset"; marks: Mark[] };
export type Peer = { conn: string; name: string; color: string; role: CanvasRole };
export type LockKind = "mesh" | "texture";
export type ChatMessage = {
  id: number; conn: string; name: string; color: string; role: CanvasRole; text: string; at: string;
};
export type PlanPhase = "preop" | "osteotomy" | "fixation" | "postop" | "note";
export type PlanStatus = "proposed" | "approved" | "done";
export type PlanItem = {
  id: number; conn: string; name: string; color: string; role: CanvasRole; guest?: boolean;
  phase: PlanPhase; text: string; status: PlanStatus; model_label?: string | null; at: string;
};
export type ActiveModel = { job_id: string; title: string };
export type DicomClipAxis = "none" | "axial" | "coronal" | "sagittal";
export type DicomViewMode =
  | "2x2"
  | "3d_slices"
  | "row"
  | "3d"
  | "axial"
  | "coronal"
  | "sagittal"
  | "panoramic"
  | "ceph"
  | "tmj"
  | "transverse";
export type DicomFilterMode = "normal" | "sharpen" | "contrast";
export type DicomCephOrient = "lateral" | "lateral_r" | "lateral_l" | "frontal";
export type DicomCephMode = "radiograph" | "mip" | "soft";
export type DicomRender3dMode = "bone" | "ivory" | "teeth" | "soft_bone" | "xray" | "airway";
export type DicomSyncState = {
  axial: number;
  coronal: number;
  sagittal: number;
  wl: number;
  ww: number;
  preset: string;
  clip_axis: DicomClipAxis;
  clip_flip: boolean;
  show_planes: boolean;
  mip: boolean;
  view_mode?: DicomViewMode;
  crosshairs?: boolean;
  invert?: boolean;
  filter?: DicomFilterMode;
  pano_curve?: [number, number][] | null;
  pano_thickness_mm?: number;
  pano_mip?: boolean;
  pano_pos?: number;
  ceph_orient?: DicomCephOrient;
  ceph_mode?: DicomCephMode;
  ceph_tilt?: number;
  tmj_angle?: number;
  tmj_offset?: number;
  render3d_mode?: DicomRender3dMode;
  render3d_thresh?: number;
  render3d_opacity?: number;
  use_mesh_studio?: boolean;
};
export type RtcPeerState = { audio: boolean; video: boolean };
export type RtcSignalKind = "offer" | "answer" | "candidate" | "leave";
export type RtcRelayKind = "video" | "audio";
export type StudioCamera = {
  position: [number, number, number]; target: [number, number, number]; zoom: number;
  lighting?: {
    brightness: number; contrast: number; shininess: number; smoothShading: boolean;
    lightPreset: string; renderMode: string;
  };
};
export type Rejection = "stale" | "forbidden" | "invalid" | "limit";
export type ServerMessage =
  | { t: "welcome"; you: Peer; seq: number; marks: MarkState[]; peers: Peer[]; files_version?: number; chat?: ChatMessage[]; plan?: PlanItem[]; active_model?: ActiveModel | null; dicom_state?: DicomSyncState | null; rtc_peers?: Record<string, RtcPeerState>; rtc_hands?: string[] }
  | { t: "op"; seq: number; actor: string | null; cid: string; op: Op }
  | { t: "nack"; cid: string; reason: Rejection }
  | { t: "presence"; peers: Peer[] }
  | { t: "cursor"; conn: string; p: [number, number, number] | null }
  | { t: "role"; role: "viewer" | "editor" }
  | { t: "lock.granted"; token: string; kind: LockKind }
  | { t: "lock.denied"; by: Peer }
  | { t: "lock"; by: Peer | null; kind: LockKind | null }
  | { t: "snapshot"; version: number; saved_at: string; by: string | null }
  | { t: "chat.msg"; msg: ChatMessage }
  | { t: "plan.add"; item: PlanItem }
  | { t: "plan.update"; item: PlanItem }
  | { t: "plan.delete"; id: number }
  | { t: "model.switch"; job_id: string; title: string; by: string }
  | { t: "rtc.peers"; peers: Record<string, RtcPeerState> }
  | { t: "rtc.signal"; from: string; kind: RtcSignalKind; payload: Record<string, unknown> | null }
  | { t: "rtc.relay"; from: string; kind: RtcRelayKind; data: string; sr?: number }
  | { t: "rtc.hands"; hands: string[]; by?: string; conn?: string; raised?: boolean }
  | { t: "rtc.mute_all"; by: string; from: string }
  | { t: "camera.sync"; from: string; by: string; camera: StudioCamera }
  | { t: "dicom.sync"; from: string; by: string; state: DicomSyncState };
export type ClientMessage =
  | { t: "op"; cid: string; op: Op; expect?: number }
  | { t: "cursor"; p: [number, number, number] | null }
  | { t: "lock.request"; kind: LockKind }
  | { t: "lock.release" | "lock.renew"; token: string }
  | { t: "chat.send"; text: string }
  | { t: "plan.add"; phase: PlanPhase; text: string; model_label?: string | null; status?: PlanStatus }
  | { t: "plan.update"; id: number; phase?: PlanPhase; text?: string; status?: PlanStatus }
  | { t: "plan.delete"; id: number }
  | { t: "model.switch"; job_id: string; title?: string }
  | { t: "rtc.state"; active: boolean; audio: boolean; video: boolean }
  | { t: "rtc.signal"; to: string; kind: RtcSignalKind; payload: Record<string, unknown> | null }
  | { t: "rtc.relay"; to: string; kind: RtcRelayKind; data: string; sr?: number }
  | { t: "rtc.hand"; raised: boolean }
  | { t: "rtc.mute_all" }
  | { t: "camera.sync"; camera: StudioCamera }
  | { t: "dicom.sync"; state: DicomSyncState };
export const STUDIO_MESSAGES = {
  MODE: "ARUCO_COLLAB_MODE", RESET: "ARUCO_COLLAB_RESET", APPLY: "ARUCO_COLLAB_APPLY", CURSORS: "ARUCO_COLLAB_CURSORS",
  OP: "ARUCO_COLLAB_OP", CURSOR: "ARUCO_COLLAB_CURSOR", UNDO: "ARUCO_COLLAB_UNDO",
  LOCK: "ARUCO_COLLAB_LOCK", LOCK_REQUEST: "ARUCO_COLLAB_LOCK_REQUEST",
  LOCK_RELEASE: "ARUCO_COLLAB_LOCK_RELEASE", LOCK_RESULT: "ARUCO_COLLAB_LOCK_RESULT",
  CAMERA: "ARUCO_CAMERA", CAMERA_GET: "ARUCO_CAMERA_GET", CAMERA_SET: "ARUCO_CAMERA_SET",
  PROJECT: "ARUCO_STUDIO_PROJECT", SAVE_RESULT: "ARUCO_STUDIO_SAVE_RESULT",
  FOCUS: "ARUCO_STUDIO_FOCUS", FOCUS_STATE: "ARUCO_STUDIO_FOCUS_STATE", KEYBOARD: "ARUCO_STUDIO_KEYBOARD",
  LANG: "ARUCO_STUDIO_LANG",
  THEME: "ARUCO_STUDIO_THEME",
  DICOM_SLICE: "ARUCO_DICOM_SLICE",
} as const;

export function applyOp(marks: ReadonlyMap<string, MarkState>, op: Op, seq: number, by: string | null): Map<string, MarkState> {
  const result = op.type === "marks.reset" ? new Map<string, MarkState>() : new Map(marks);
  switch (op.type) {
    case "mark.add": result.set(op.mark.id, { ...op.mark, seq, by }); break;
    case "mark.update": {
      const before = result.get(op.id);
      if (before) result.set(op.id, { ...before, data: op.data, seq, by });
      break;
    }
    case "mark.delete": result.delete(op.id); break;
    case "marks.reset": for (const mark of op.marks) result.set(mark.id, { ...mark, seq, by }); break;
  }
  return result;
}
export function inverseOf(op: Op, before: MarkState | undefined, seq: number): { op: Op; expect: number } {
  if (op.type === "mark.add") return { op: { type: "mark.delete", id: op.mark.id }, expect: seq };
  if (!before) throw new Error("An inverse requires the previous mark");
  if (op.type === "mark.delete") return { op: { type: "mark.add", mark: { id: before.id, kind: before.kind, data: before.data } }, expect: -1 };
  if (op.type === "mark.update") return { op: { type: "mark.update", id: op.id, data: before.data }, expect: seq };
  throw new Error("A reset has no per-user inverse");
}
