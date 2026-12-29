// DTO types shared by several features.
export type Engine = "cpu" | "gpu";
export type ModelType = "facial" | "cbct" | "ios" | "organ";
export type Options = {
  engine: Engine;
  preset: "fast" | "balanced" | "deep" | "max";
  forehead_marker_mm: number;
  cheek_marker_mm: number;
  chin_marker_mm: number;
  marker_sizes?: Record<string, number>;
  aruco_dicts?: string;
  pose_binning: boolean;
  expression_mode: "balanced" | "strict" | "off";
  inpaint_markers: boolean;
  export_3dprint_solid: boolean;
};
export type Job = {
  id: string;
  status: "queued" | "running" | "succeeded" | "failed" | "cancelled";
  stage: string | null;
  progress: number;
  queue_position: number | null;
  input_filename: string;
  project_name?: string | null;
  patient_name?: string | null;
  model_type?: ModelType | null;
  can_delete?: boolean | null;
  options: Options;
  created_at: string;
  started_at?: string | null;
  finished_at?: string | null;
  error?: { code: string; message: string; detail: unknown } | null;
};
export type JobDetail = Job & { patient_name?: string | null; can_delete: boolean };
export type OutputFile = { name: string; size_bytes: number; url: string };
export type Capabilities = {
  engines: {
    id: Engine;
    available: boolean;
    reason?: string | null;
    name?: string;
  }[];
};
export type Role = "admin" | "doctor" | "patient";
export type User = {
  id: string;
  email: string;
  name: string | null;
  role: Role;
  is_active: boolean;
  created_at: string;
};
export type AuthSession = { user: User; csrf_token: string; expires_at: string };
export type CanvasRole = "owner" | "editor" | "viewer";
export type ShareRole = Exclude<CanvasRole, "owner">;
