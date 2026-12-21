import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, expect, it, vi } from "vitest";
import { SidebarLayout } from "@/app/shell/sidebar-layout";

afterEach(() => {
  vi.unstubAllGlobals();
  document.body.style.overflow = "";
});

function mount(narrow = false) {
  const listeners = new Set<() => void>();
  const media = {
    matches: narrow,
    addEventListener: (_: string, listener: () => void) => listeners.add(listener),
    removeEventListener: (_: string, listener: () => void) => listeners.delete(listener),
  };
  vi.stubGlobal("matchMedia", vi.fn(() => media));
  class TestPointerEvent extends MouseEvent {
    pointerId: number;
    pointerType: string;
    isPrimary: boolean;
    constructor(type: string, init: PointerEventInit = {}) {
      super(type, init);
      this.pointerId = init.pointerId ?? 1;
      this.pointerType = init.pointerType ?? "touch";
      this.isPrimary = init.isPrimary ?? true;
    }
  }
  vi.stubGlobal("PointerEvent", TestPointerEvent);
  const view = render(
    <SidebarLayout sidebar={<>
      <a href="#home">ArUco</a>
      <nav><a href="#markers">Marker</a></nav>
      <details><summary>Tài khoản</summary><button>Đăng xuất</button></details>
    </>}>
      <h1>Nội dung</h1>
      <button>Tạo phiên</button>
    </SidebarLayout>,
  );
  return {
    ...view,
    aside: view.container.querySelector("aside")!,
    main: view.container.querySelector(".app-main")!,
    resize: (value: boolean) => act(() => {
      media.matches = value;
      listeners.forEach((listener) => listener());
    }),
  };
}

function swipe(target: Element, from: [number, number], to: [number, number], cancelled = false) {
  fireEvent.pointerDown(target, { pointerId: 1, button: 0, clientX: from[0], clientY: from[1] });
  fireEvent.pointerMove(target, { pointerId: 1, clientX: to[0], clientY: to[1] });
  const end = { pointerId: 1, clientX: to[0], clientY: to[1] };
  if (cancelled) fireEvent.pointerCancel(target, end);
  else fireEvent.pointerUp(target, end);
}

it("collapses and restores the desktop sidebar without moving account actions elsewhere", async () => {
  const { aside, container } = mount();
  expect(aside).toHaveClass("sidebar-open");
  const closer = screen.getByRole("button", { name: "Ẩn điều hướng" });
  expect(closer).toHaveAttribute("aria-expanded", "true");
  await userEvent.click(closer);
  expect(aside).toHaveAttribute("inert");
  expect(aside).toHaveAttribute("aria-hidden", "true");
  expect(container.querySelector(".app-shell")).toHaveClass("sidebar-collapsed");
  const opener = screen.getByRole("button", { name: "Mở điều hướng" });
  expect(opener).toHaveFocus();
  expect(opener).toHaveAttribute("aria-expanded", "false");
  await userEvent.keyboard("{Enter}");
  expect(aside).toHaveClass("sidebar-open");
  expect(screen.getByRole("button", { name: "Ẩn điều hướng" })).toHaveFocus();
  expect(container.querySelectorAll(".sidebar-toggle")).toHaveLength(1);
  expect(within(aside).getByText("Tài khoản")).toBeInTheDocument();
});

it("locks the mobile background, traps focus through account disclosure, and restores focus on Escape", async () => {
  document.body.style.overflow = "auto";
  const { main } = mount(true);
  const opener = screen.getByRole("button", { name: "Mở điều hướng" });
  await userEvent.click(opener);
  const dialog = screen.getByRole("dialog", { name: "Thanh điều hướng" });
  const firstControl = within(dialog).getByRole("button", { name: "Ẩn điều hướng" });
  await waitFor(() => expect(firstControl).toHaveFocus());
  expect(main).toHaveAttribute("inert");
  expect(document.body.style.overflow).toBe("hidden");
  fireEvent.keyDown(window, { key: "Tab", shiftKey: true });
  expect(within(dialog).getByText("Tài khoản")).toHaveFocus();
  await userEvent.click(within(dialog).getByText("Tài khoản"));
  firstControl.focus();
  fireEvent.keyDown(window, { key: "Tab", shiftKey: true });
  expect(within(dialog).getByRole("button", { name: "Đăng xuất" })).toHaveFocus();
  fireEvent.keyDown(window, { key: "Tab" });
  expect(firstControl).toHaveFocus();
  fireEvent.keyDown(window, { key: "Escape" });
  expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
  expect(main).not.toHaveAttribute("inert");
  expect(document.body.style.overflow).toBe("auto");
  expect(screen.getByRole("button", { name: "Mở điều hướng" })).toHaveFocus();
});

it("closes mobile navigation with the corner toggle and restores the opener", async () => {
  const { aside, main } = mount(true);
  await userEvent.click(screen.getByRole("button", { name: "Mở điều hướng" }));
  await userEvent.click(screen.getByRole("button", { name: "Ẩn điều hướng" }));
  expect(aside).toHaveAttribute("aria-hidden", "true");
  expect(main).not.toHaveAttribute("inert");
  expect(screen.getByRole("button", { name: "Mở điều hướng" })).toHaveFocus();
  expect(document.body.style.overflow).toBe("");
});

it("closes mobile navigation after following a link", async () => {
  const { aside } = mount(true);
  await userEvent.click(screen.getByRole("button", { name: "Mở điều hướng" }));
  await userEvent.click(within(aside).getByRole("link", { name: "Marker" }));
  expect(aside).toHaveAttribute("aria-hidden", "true");
  expect(document.body.style.overflow).toBe("");
});

it("releases modal state on resize and retains the desktop collapsed state", async () => {
  const { aside, main, resize } = mount(true);
  await userEvent.click(screen.getByRole("button", { name: "Mở điều hướng" }));
  resize(false);
  expect(aside).toHaveClass("sidebar-open");
  expect(aside).not.toHaveAttribute("aria-modal");
  expect(main).not.toHaveAttribute("inert");
  expect(document.body.style.overflow).toBe("");
  await userEvent.click(within(aside).getByRole("button", { name: "Ẩn điều hướng" }));
  resize(true);
  resize(false);
  expect(aside).toHaveAttribute("aria-hidden", "true");
});

it("opens from the edge handle and closes with a horizontal swipe", () => {
  const { aside } = mount(true);
  swipe(screen.getByRole("button", { name: "Mở điều hướng" }), [8, 300], [150, 305]);
  expect(aside).toHaveClass("sidebar-open");
  swipe(aside, [200, 300], [70, 305]);
  expect(aside).toHaveAttribute("aria-hidden", "true");
});

it("ignores vertical scrolling, short swipes, cancelled drags, and gestures on account controls", async () => {
  const { aside } = mount(true);
  const handle = screen.getByRole("button", { name: "Mở điều hướng" });
  swipe(handle, [8, 300], [20, 430]);
  swipe(handle, [8, 300], [35, 302]);
  swipe(handle, [8, 300], [150, 302], true);
  expect(aside).toHaveAttribute("aria-hidden", "true");
  fireEvent.click(handle, { detail: 1 });
  expect(aside).toHaveAttribute("aria-hidden", "true");
  fireEvent.click(handle, { detail: 0 });
  expect(aside).toHaveClass("sidebar-open");
  swipe(within(aside).getByText("Tài khoản"), [200, 300], [20, 300]);
  swipe(aside, [200, 300], [180, 450]);
  expect(aside).toHaveClass("sidebar-open");
});
