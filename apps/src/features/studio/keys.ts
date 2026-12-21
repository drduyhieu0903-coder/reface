export const studioKeys = {
  shared: ["canvases", "shared-with-me"] as const,
  canvas: (jobId: string) => ["canvas", jobId] as const,
  audit: (jobId: string) => ["canvas-audit", jobId] as const,
  shares: (jobId: string) => ["canvas-shares", jobId] as const,
  publicLink: (jobId: string) => ["canvas-public-link", jobId] as const,
  versions: (jobId: string) => ["canvas-versions", jobId] as const,
  page: (jobId: string, frameLoad: unknown) => ["studio-page", jobId, frameLoad] as const,
  publicCanvas: (token: unknown) => ["public-canvas", token] as const,
  publicAccess: (token: unknown) => ["public-canvas-access", token] as const,
};
