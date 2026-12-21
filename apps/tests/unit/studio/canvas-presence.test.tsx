import { render, screen } from "@testing-library/react";
import { expect, it } from "vitest";
import { CanvasPresence } from "@/features/studio/canvas-presence";

it("renders at most five avatars and a +N counter", () => {
  render(<CanvasPresence you="0" peers={Array.from({ length: 7 }, (_, i) => ({ conn: String(i), name: `BS ${i}`, color: "#2349F0", role: "editor" as const }))} />);
  expect(screen.getAllByTitle(/BS .* · Có thể sửa/)).toHaveLength(5);
  expect(screen.getByText("+2")).toBeVisible();
});

it.each([
  { name: "Bác sĩ A", email: "a@example.com", initial: "A" },
  { name: "Nguyễn Văn Bình", email: "binh@example.com", initial: "B" },
  { name: "  ", email: "linh@example.com", initial: "L" },
])("uses the given-name initial for '$name', falling back to email", ({ name, email, initial }) => {
  const peer = { conn: "a", name, email, color: "#2349F0", role: "editor" as const };
  render(<CanvasPresence peers={[peer]} you={null} />);
  expect(screen.getByText(initial)).toHaveAttribute("title", `${name} · Có thể sửa`);
});
