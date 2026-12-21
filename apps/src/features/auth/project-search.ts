/** Validates the `?project=<jobId>` search param used to return to a project after login. */
export function projectSearch(search: Record<string, unknown>) {
  const project = search.project;
  return { project: typeof project === "string" && /^[a-zA-Z0-9_-]{1,64}$/.test(project) ? project : undefined };
}
