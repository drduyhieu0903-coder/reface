import { useEffect, useRef, useState, type MouseEvent, type PointerEvent, type ReactNode } from "react";
import { PanelLeftClose, PanelLeftOpen } from "lucide-react";
import { useLocale } from "@/shared/i18n/locale";

const MOBILE_QUERY = "(max-width:850px)";
type Drag = {
  pointerId: number;
  startX: number;
  startY: number;
  width: number;
  fromOpen: boolean;
  active: boolean;
};

export function SidebarLayout({ sidebar, children }: { sidebar: ReactNode; children: ReactNode }) {
  const { t } = useLocale();
  const [narrow, setNarrow] = useState(() => window.matchMedia(MOBILE_QUERY).matches);
  const [mobileOpen, setMobileOpen] = useState(false);
  const [desktopOpen, setDesktopOpen] = useState(true);
  const [dragOffset, setDragOffset] = useState<number | null>(null);
  const sidebarRef = useRef<HTMLElement>(null);
  const toggleRef = useRef<HTMLButtonElement>(null);
  const restoreFocus = useRef(false);
  const drag = useRef<Drag | null>(null);
  const lastDrag = useRef(-Infinity);
  const open = narrow ? mobileOpen : desktopOpen;
  const modalOpen = narrow && open;

  function changeOpen(value: boolean) {
    restoreFocus.current = value
      ? document.activeElement === toggleRef.current
      : narrow || !!sidebarRef.current?.contains(document.activeElement);
    if (narrow) setMobileOpen(value);
    else setDesktopOpen(value);
  }

  useEffect(() => {
    const media = window.matchMedia(MOBILE_QUERY);
    const resize = () => {
      restoreFocus.current = !!sidebarRef.current?.contains(document.activeElement);
      drag.current = null;
      setDragOffset(null);
      setMobileOpen(false);
      setNarrow(media.matches);
    };
    media.addEventListener("change", resize);
    return () => media.removeEventListener("change", resize);
  }, []);

  useEffect(() => {
    if (restoreFocus.current) {
      toggleRef.current?.focus();
      restoreFocus.current = false;
    }
  }, [open]);

  useEffect(() => {
    if (!modalOpen) return;
    const previousOverflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    const focusable = () => Array.from(
      sidebarRef.current?.querySelectorAll<HTMLElement>("a[href],button,summary") || [],
    ).filter((element) => {
      const closedDetails = element.closest("details:not([open])");
      return element.tabIndex >= 0 && !element.matches(":disabled")
        && (!closedDetails || element.tagName === "SUMMARY");
    });
    const focusFrame = requestAnimationFrame(() => focusable()[0]?.focus());
    const handleKey = (event: KeyboardEvent) => {
      if (event.key === "Escape" && !document.querySelector('[role="dialog"][data-state="open"]')) {
        event.preventDefault();
        restoreFocus.current = true;
        setMobileOpen(false);
      }
      if (event.key === "Tab") {
        const elements = focusable();
        const first = elements[0], last = elements[elements.length - 1];
        if (event.shiftKey && document.activeElement === first) {
          event.preventDefault();
          last?.focus();
        } else if (!event.shiftKey && document.activeElement === last) {
          event.preventDefault();
          first?.focus();
        }
      }
    };
    window.addEventListener("keydown", handleKey);
    return () => {
      cancelAnimationFrame(focusFrame);
      document.body.style.overflow = previousOverflow;
      window.removeEventListener("keydown", handleKey);
    };
  }, [modalOpen]);

  function startDrag(event: PointerEvent<HTMLElement>, fromOpen: boolean) {
    if (event.button !== 0 || event.isPrimary === false) return;
    const target = event.target as Element;
    if (fromOpen) {
      if (event.pointerType === "mouse" || target.closest("button,input,select,textarea,summary,[contenteditable=true]")) return;
    }
    drag.current = {
      pointerId: event.pointerId,
      startX: event.clientX,
      startY: event.clientY,
      width: sidebarRef.current?.getBoundingClientRect().width || 248,
      fromOpen,
      active: false,
    };
    if (!fromOpen) {
      event.currentTarget.setPointerCapture?.(event.pointerId);
    }
  }

  function moveDrag(event: PointerEvent<HTMLElement>) {
    const gesture = drag.current;
    if (!gesture || gesture.pointerId !== event.pointerId) return;
    const dx = event.clientX - gesture.startX;
    const dy = event.clientY - gesture.startY;
    if (!gesture.active) {
      if (Math.abs(dy) > 10 && Math.abs(dy) > Math.abs(dx)) {
        drag.current = null;
        return;
      }
      if (Math.abs(dx) < 10) return;
      gesture.active = true;
      event.currentTarget.setPointerCapture?.(event.pointerId);
    }
    event.preventDefault();
    setDragOffset(Math.max(-gesture.width, Math.min(0, (gesture.fromOpen ? 0 : -gesture.width) + dx)));
  }

  function finishDrag(event: PointerEvent<HTMLElement>, cancelled = false) {
    const gesture = drag.current;
    if (!gesture || gesture.pointerId !== event.pointerId) return;
    drag.current = null;
    setDragOffset(null);
    if (!gesture.active) return;
    lastDrag.current = performance.now();
    if (event.currentTarget.hasPointerCapture?.(event.pointerId)) event.currentTarget.releasePointerCapture(event.pointerId);
    if (cancelled) return;
    const dx = event.clientX - gesture.startX;
    const threshold = Math.min(80, gesture.width * 0.3);
    if (gesture.fromOpen && dx <= -threshold) changeOpen(false);
    if (!gesture.fromOpen && dx >= threshold) changeOpen(true);
  }

  const pointerHandlers = {
    onPointerMove: moveDrag,
    onPointerUp: (event: PointerEvent<HTMLElement>) => finishDrag(event),
    onPointerCancel: (event: PointerEvent<HTMLElement>) => finishDrag(event, true),
    onClickCapture: (event: MouseEvent<HTMLElement>) => {
      if (event.detail > 0 && performance.now() - lastDrag.current < 350) {
        event.preventDefault();
        event.stopPropagation();
      }
    },
  };

  const toggle = (
    <button
      type="button"
      className="sidebar-toggle"
      ref={toggleRef}
      aria-label={open ? t("Hide navigation", "Ẩn điều hướng") : t("Open navigation", "Mở điều hướng")}
      title={open ? t("Hide navigation", "Ẩn điều hướng") : t("Open navigation", "Mở điều hướng")}
      aria-controls="app-sidebar"
      aria-expanded={open}
      {...pointerHandlers}
      onPointerDown={(event) => startDrag(event, open)}
      onClick={() => changeOpen(!open)}
    >
      {open ? <PanelLeftClose size={20} aria-hidden="true" /> : <PanelLeftOpen size={20} aria-hidden="true" />}
    </button>
  );

  return (
    <div className={"app-shell" + (open ? "" : " sidebar-collapsed")}>
      <a href="#main-content" className="skip-link">{t("Skip to main content", "Đến nội dung chính")}</a>
      <aside
        id="app-sidebar"
        ref={sidebarRef}
        className={"sidebar" + (open ? " sidebar-open" : "") + (dragOffset !== null ? " sidebar-dragging" : "")}
        style={dragOffset === null ? undefined : { transform: "translateX(" + dragOffset + "px)" }}
        inert={!open}
        aria-hidden={!open}
        role={modalOpen ? "dialog" : undefined}
        aria-modal={modalOpen || undefined}
        aria-label={t("Sidebar", "Thanh điều hướng")}
        {...pointerHandlers}
        onPointerDown={(event) => startDrag(event, true)}
        onClick={(event) => {
          if (narrow && (event.target as Element).closest("a[href]")) changeOpen(false);
        }}
        onKeyDown={(event) => {
          if (!narrow && event.key === "Escape") changeOpen(false);
        }}
      >
        {open && toggle}
        {sidebar}
      </aside>
      {modalOpen && <div className="mobile-scrim" aria-hidden="true" onClick={() => changeOpen(false)} />}
      {!open && toggle}
      <div className="app-main" inert={modalOpen}>
        <main id="main-content" tabIndex={-1}>{children}</main>
      </div>
    </div>
  );
}
