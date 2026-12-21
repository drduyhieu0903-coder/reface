import type { Job } from "./types";
export const jobsPath = "/api/v1/reconstructions";
export const filePath = (id: string, name: string) =>
  `${jobsPath}/${encodeURIComponent(id)}/files/${encodeURIComponent(name)}`;
export const activeJob = (job: Pick<Job, "status">) =>
  job.status === "queued" || job.status === "running";
