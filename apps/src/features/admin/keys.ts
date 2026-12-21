export const adminKeys = {
  users: ["admin-users"] as const,
  usersPage: (offset: number) => ["admin-users", offset] as const,
};
