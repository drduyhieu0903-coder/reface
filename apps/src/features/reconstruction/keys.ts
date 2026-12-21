export const reconstructionKeys = {
  jobs: ["jobs"] as const,
  capabilities: ["capabilities"] as const,
  job: (jobId: string) => ["job", jobId] as const,
  files: (jobId: string) => ["files", jobId] as const,
};
