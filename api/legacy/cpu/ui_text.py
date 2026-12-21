"""
Presentation-only text layer for the Streamlit UI.

The source strings of this app carry decorative emoji and ALL-CAPS labels, and
some of those strings are also compared in application logic (preset names,
mode options). To restyle the interface without touching that logic, this
module rewrites text *at render time only*:

* emoji -> Material Symbols (the icon font Streamlit already ships), or removed
  when purely decorative;
* runs of ALL-CAPS words -> sentence case, keeping acronyms (VSP, ICP, 3D...);
* widget option values are never changed, only how they are displayed.

`install()` wraps the Streamlit element methods once per process and resets
the module-level `st.*` aliases on every rerun, so wrappers never stack.
"""
from __future__ import annotations

import functools
import re
import textwrap
from typing import Any, Callable, Optional

import streamlit as st

# ---------------------------------------------------------------------------
# Emoji -> Material Symbols name. None = decorative, drop it.
# Status names are coloured (ok / warn / err / accent / muted).
# ---------------------------------------------------------------------------
EMOJI_ICON: dict[str, Optional[str]] = {
    "▶": "play_arrow", "◀": "arrow_back",
    "✅": "check_circle", "✔": "check", "✓": "check", "☑": "check_box",
    "❌": "cancel", "✖": "close", "⛔": "block", "🚫": "block",
    "⚠": "warning", "❗": "error", "❓": "help",
    "🟢": "radio_button_checked", "🔴": "radio_button_checked",
    "🟡": "radio_button_checked", "🟠": "radio_button_checked",
    "🔵": "radio_button_checked", "⚪": "radio_button_unchecked",
    "📐": "straighten", "📏": "straighten", "📊": "bar_chart", "📈": "trending_up",
    "📉": "trending_down", "📥": "download", "📤": "upload", "💾": "save",
    "📂": "folder_open", "📁": "folder", "📄": "description", "📑": "article",
    "📋": "assignment", "📚": "menu_book", "🔄": "sync", "🔁": "repeat",
    "♻": "restart_alt", "🔍": "search", "🔎": "search", "🔬": "biotech",
    "🧪": "science", "🧬": "genetics", "🧠": "psychology", "🤖": "smart_toy",
    "👁": "visibility", "📷": "photo_camera", "📸": "photo_camera",
    "📹": "videocam", "🎥": "videocam", "🎬": "movie", "🖼": "image",
    "🖨": "print", "✂": "content_cut", "🔒": "lock", "🔓": "lock_open",
    "🛡": "shield", "⚙": "settings", "🔧": "build", "🛠": "handyman",
    "🎛": "tune", "💡": "lightbulb", "📌": "push_pin", "📍": "location_on",
    "🗺": "map", "🌐": "language", "⏱": "timer", "⏳": "hourglass_top",
    "⌛": "hourglass_bottom", "🚀": "play_arrow", "⚡": "bolt",
    "✨": "auto_fix_high", "🏆": "workspace_premium", "👑": "workspace_premium",
    "⭐": "star", "🌟": "star", "💎": "diamond", "🎯": "adjust",
    "🩺": "stethoscope", "⚕": "medical_services", "👶": "child_care",
    "👤": "person", "🧑": "person", "👃": "face", "🗿": "view_in_ar",
    "🏛": "grid_view", "🏔": "landscape", "🎨": "palette",
    "🖥": "desktop_windows", "🛰": "satellite_alt", "🪞": "flip", "🎭": "flip",
    "⚖": "balance", "📦": "inventory_2", "🏷": "label", "🏁": "flag",
    "🧼": "cleaning_services", "🧴": "cleaning_services", "🔗": "link",
    "📝": "edit_note", "🗑": "delete", "➕": "add", "➖": "remove",
    "🔥": None, "💥": None, "🎉": None, "🎈": None, "👈": None, "👉": None,
    "🌈": None, "😊": None, "🙂": None, "👍": None,
}
STATUS_TONE = {
    "✅": "ok", "✔": "ok", "✓": "ok", "☑": "ok", "🟢": "ok",
    "❌": "err", "✖": "err", "⛔": "err", "🚫": "err", "❗": "err", "🔴": "err",
    "⚠": "warn", "🟡": "warn", "🟠": "warn",
    "🔵": "accent", "⚪": "muted",
}
MD_COLOR = {"ok": "green", "err": "red", "warn": "orange", "accent": "primary", "muted": "gray"}

_EMOJI_RE = re.compile(
    "(?:[\U0001F300-\U0001FAFF☀-➓➕-➿⬀-⯿⌀-⏿▶◀]"
    "[\U0001F3FB-\U0001F3FF]?️?(?:‍[\U0001F300-\U0001FAFF☀-➿]️?)*)"
)
_ARROW_RE = re.compile("➔️?")  # heavy arrow -> plain arrow
_SPACE_RE = re.compile(r"[ \t]{2,}")


def _base(e: str) -> str:
    return e.replace("️", "")[:1] if e else e


def _icon_for(e: str) -> tuple[Optional[str], Optional[str]]:
    b = _base(e)
    return EMOJI_ICON.get(b), STATUS_TONE.get(b)


# ---------------------------------------------------------------------------
# ALL-CAPS -> sentence case (acronyms preserved)
# ---------------------------------------------------------------------------
_KEEP = {
    "VSP", "ICP", "AI", "RGB", "RGBD", "PDF", "COLMAP", "SFM", "RMSE", "STL", "OBJ", "PLY",
    "CPU", "GPU", "ID", "DPI", "ZIP", "MP4", "MOV", "SVD", "MVS", "CT", "CBCT", "FAS",
    "NAM", "UPV", "HD", "CMU", "K", "OK", "API", "JSON", "CSV", "PNG", "JPG", "JPEG",
    "UV", "HQ", "MIP", "DICT", "RANSAC", "PNP", "SIFT", "ORB", "TPS", "ICC", "CV", "SD",
    "IOU", "VR", "AR", "UI", "UX", "MRI", "FDI", "ISO", "TMJ", "NME", "HU", "LAB",
    "XYZ", "RX", "ICC", "TRE", "FRE", "PCA", "IR", "LED", "USB", "ONNX", "CUDA", "VS",
    "ADA", "AAOMS", "ACPA", "WHO", "MBA", "SSIM", "PSNR", "EXIF", "QA", "QC", "SOP",
}
_SPECIAL = {
    "ARUCO": "ArUco", "MM": "mm", "CM": "cm", "MEDIAPIPE": "MediaPipe", "GEMINI": "Gemini",
    "FARKAS": "Farkas", "LEGALMED": "LegalMed", "OPEN3D": "Open3D", "TRIMESH": "Trimesh",
    "CHARUCO": "ChArUco", "ICP%": "ICP%", "PX": "px", "DEG": "deg",
}
_WORD_RE = re.compile(r"\S+")
_LETTER_RE = re.compile(r"[^\W\d_]")


def _core(tok: str) -> str:
    return re.sub(r"^[^\w]+|[^\w%]+$", "", tok)


def _is_caps_word(tok: str) -> bool:
    c = _core(tok)
    letters = _LETTER_RE.findall(c)
    return len(letters) >= 2 and c.upper() == c and c.lower() != c


# Short ASCII-only caps words are treated as acronyms (MAE, MAPE, SDK...) unless
# they are ordinary words listed here.
_STOP = {
    "A", "AN", "AND", "THE", "OF", "TO", "IN", "ON", "FOR", "WITH", "BY", "OR", "AT", "IS",
    "ARE", "BE", "NO", "NOT", "ALL", "NEW", "RUN", "SET", "USE", "MODE", "SCAN", "DATA",
    "FILE", "LOAD", "SAVE", "VIEW", "MESH", "FACE", "AUTO", "FULL", "HIGH", "LOW", "TEST",
    "STEP", "TAB", "MAP", "FIT", "ONE", "TWO", "FROM", "INTO", "YOUR", "THIS", "THAT",
    "NOW", "OFF", "OUT", "UP", "DOWN", "LEFT", "TOP", "MAX", "MIN", "BEST", "FAST", "SLOW",
    "LIVE", "DEMO", "PASS", "FAIL", "GOOD", "POOR", "HIGH", "REAL", "TRUE", "SIZE", "AREA",
    "CHO", "CAO", "SAU", "THEO", "KHI", "VAN", "VOI", "CON", "LAI", "BAN", "TAI", "CHI",
}


def _is_neutral(tok: str) -> bool:
    c = _core(tok)
    letters = _LETTER_RE.findall(c)
    acronym_like = c.isascii() and 2 <= len(letters) <= 4 and c.upper() == c and c.upper() not in _STOP
    return (
        (not letters) or bool(re.search(r"\d", c)) or c.upper() in _KEEP
        or c.upper() in _SPECIAL or acronym_like
    )


def _lower_tok(tok: str) -> str:
    c = _core(tok)
    cu = c.upper()
    if cu in _SPECIAL:
        return tok.replace(c, _SPECIAL[cu])
    letters = _LETTER_RE.findall(c)
    if cu in _KEEP or re.search(r"\d", c) or (c.isascii() and 2 <= len(letters) <= 4 and cu not in _STOP):
        return tok
    return tok.lower()


def tame_caps(text: str) -> str:
    """Turn runs of two or more ALL-CAPS words into sentence case."""
    if not text or not any(ch.isupper() for ch in text):
        return text
    toks = list(_WORD_RE.finditer(text))
    if len(toks) < 2:
        return text
    out = []
    last = 0
    i = 0
    while i < len(toks):
        j = i
        caps = 0
        while j < len(toks) and (_is_caps_word(toks[j].group()) or _is_neutral(toks[j].group())):
            if _is_caps_word(toks[j].group()) and not _is_neutral(toks[j].group()):
                caps += 1
            j += 1
        if caps >= 2:
            start = toks[i].start()
            out.append(text[last:start])
            prev = text[:start].rstrip()
            sentence_start = (
                (not prev) or prev[-1] in ".:!?(\n>\"'“—–-*#[" or not _LETTER_RE.search(prev[-40:])
                or toks[i].group()[0] in "'\"“‘(["
            )
            seg = []
            for k in range(i, j):
                seg.append(_lower_tok(toks[k].group()))
                if k < j - 1:
                    seg.append(text[toks[k].end():toks[k + 1].start()])
            s = "".join(seg)
            if sentence_start:
                m = _LETTER_RE.search(s)
                if m:
                    s = s[: m.start()] + s[m.start()].upper() + s[m.start() + 1:]
            out.append(s)
            last = toks[j - 1].end()
            i = j
        else:
            i += 1
    out.append(text[last:])
    return "".join(out)


# ---------------------------------------------------------------------------
# Text transforms per rendering context
# ---------------------------------------------------------------------------
def plain(text: Any) -> Any:
    """Plain text (no markdown): drop emoji, tame caps."""
    if not isinstance(text, str):
        return text
    s = _ARROW_RE.sub("→", text)
    s = _EMOJI_RE.sub("", s)
    s = tame_caps(s)
    return _SPACE_RE.sub(" ", s).strip()


def md(text: Any) -> Any:
    """Markdown text: emoji -> :material/...: shortcodes (coloured for status), tame caps."""
    if not isinstance(text, str) or not text:
        return text
    parts = re.split(r"(`[^`]*`)", text)
    for idx in range(0, len(parts), 2):
        s = _ARROW_RE.sub("→", parts[idx])
        s = tame_caps(s)

        def rep(m: re.Match) -> str:
            name, tone = _icon_for(m.group(0))
            if not name:
                return ""
            code = f":material/{name}:"
            return f":{MD_COLOR[tone]}[{code}]" if tone else code

        s = _EMOJI_RE.sub(rep, s)
        parts[idx] = _SPACE_RE.sub(" ", s)
    return "".join(parts)


_TAG_RE = re.compile(r"(<[^>]+>)")


def html(text: str) -> str:
    """HTML (+ markdown) body: emoji in text nodes -> <span class="ms">, tame caps."""
    if "<style" in text or "<script" in text:
        return text
    chunks = _TAG_RE.split(text)
    for idx in range(0, len(chunks), 2):
        s = chunks[idx]
        if not s.strip():
            continue
        s = _ARROW_RE.sub("→", s)
        s = tame_caps(s)

        def rep(m: re.Match) -> str:
            name, tone = _icon_for(m.group(0))
            if not name:
                return ""
            cls = f"ms ms-{tone}" if tone else "ms"
            return f'<span class="{cls}">{name}</span>'

        s = _EMOJI_RE.sub(rep, s)
        chunks[idx] = _SPACE_RE.sub(" ", s)
    return "".join(chunks)


def split_icon(label: Any) -> tuple[Optional[str], Any]:
    """For labels: a leading emoji becomes a widget icon; the rest is markdown-cleaned."""
    if not isinstance(label, str):
        return None, label
    s = label.lstrip()
    m = _EMOJI_RE.match(s)
    icon = None
    if m:
        name, _tone = _icon_for(m.group(0))
        if name:
            icon = f":material/{name}:"
        s = s[m.end():]
    return icon, md(s.strip())


def option_label(fn: Callable[[Any], Any]) -> Callable[[Any], str]:
    @functools.wraps(fn)
    def _fmt(x: Any) -> str:
        return plain(str(fn(x)))
    return _fmt


# ---------------------------------------------------------------------------
# Wrapping Streamlit
# ---------------------------------------------------------------------------
_LABEL_MD = {
    "checkbox", "toggle", "slider", "number_input", "text_input", "text_area", "file_uploader",
    "date_input", "time_input", "color_picker", "camera_input", "status", "popover",
}
_ICON_LABEL = {"button", "download_button", "form_submit_button", "link_button", "expander", "popover"}
_OPTIONS = {"radio": 3, "selectbox": 3, "multiselect": 3, "select_slider": 3, "pills": None, "segmented_control": None}
_BODY_MD = {"caption", "title", "header", "subheader", "toast"}
_ALERTS = {"info", "success", "warning", "error"}


def _clean_help(kwargs: dict) -> None:
    if isinstance(kwargs.get("help"), str):
        kwargs["help"] = md(kwargs["help"])


def _make_wrapper(name: str, orig: Callable) -> Callable:
    @functools.wraps(orig)
    def wrapper(self, *args, **kwargs):
        try:
            args = list(args)
            _clean_help(kwargs)
            if name == "markdown":
                body_in_kw = "body" in kwargs
                body = kwargs["body"] if body_in_kw else (args[0] if args else None)
                if isinstance(body, str):
                    if kwargs.get("unsafe_allow_html"):
                        body = html(textwrap.dedent(body).strip())
                    else:
                        body = md(body)
                    if body_in_kw:
                        kwargs["body"] = body
                    else:
                        args[0] = body
            elif name in _ALERTS:
                key = "body"
                body = kwargs.get(key, args[0] if args else None)
                if isinstance(body, str):
                    icon, rest = split_icon(body)
                    if icon and not kwargs.get("icon"):
                        kwargs["icon"] = icon
                    if key in kwargs:
                        kwargs[key] = rest
                    else:
                        args[0] = rest
            elif name in _ICON_LABEL:
                lab = kwargs.get("label", args[0] if args else None)
                if isinstance(lab, str):
                    icon, rest = split_icon(lab)
                    if icon and not kwargs.get("icon"):
                        kwargs["icon"] = icon
                    if "label" in kwargs:
                        kwargs["label"] = rest
                    else:
                        args[0] = rest
            elif name in _LABEL_MD or name in _OPTIONS:
                if "label" in kwargs:
                    kwargs["label"] = split_icon(kwargs["label"])[1]
                elif args:
                    args[0] = split_icon(args[0])[1]
                if name in _OPTIONS:
                    pos = _OPTIONS[name]
                    if "format_func" in kwargs:
                        kwargs["format_func"] = option_label(kwargs["format_func"])
                    elif pos is not None and len(args) > pos:
                        args[pos] = option_label(args[pos])
                    else:
                        kwargs["format_func"] = option_label(str)
            elif name in _BODY_MD:
                if "body" in kwargs:
                    kwargs["body"] = md(kwargs["body"])
                elif args:
                    args[0] = md(args[0])
            elif name == "metric":
                if "label" in kwargs:
                    kwargs["label"] = md(kwargs["label"])
                elif args:
                    args[0] = md(args[0])
                for i, k in ((1, "value"), (2, "delta")):
                    if k in kwargs:
                        kwargs[k] = plain(kwargs[k])
                    elif len(args) > i:
                        args[i] = plain(args[i])
            elif name == "tabs":
                tabs = kwargs.get("tabs", args[0] if args else None)
                if isinstance(tabs, (list, tuple)):
                    new = [md(t) if isinstance(t, str) else t for t in tabs]
                    if "tabs" in kwargs:
                        kwargs["tabs"] = new
                    else:
                        args[0] = new
            elif name == "write":
                args = [md(a) if isinstance(a, str) else a for a in args]
        except Exception:
            pass  # never let presentation cleanup break the app
        return orig(self, *args, **kwargs)

    wrapper._ui_text_wrapped = True  # type: ignore[attr-defined]
    return wrapper


_ALL = (
    {"markdown", "metric", "tabs", "write"} | _ALERTS | _ICON_LABEL | _LABEL_MD | set(_OPTIONS) | _BODY_MD
)


def install() -> None:
    """Idempotent: patch DeltaGenerator once, then re-point st.* aliases each rerun."""
    from streamlit.delta_generator import DeltaGenerator

    for name in _ALL:
        fn = getattr(DeltaGenerator, name, None)
        if fn is None or getattr(fn, "_ui_text_wrapped", False):
            continue
        setattr(DeltaGenerator, name, _make_wrapper(name, fn))

    main = getattr(st, "_main", None)
    if main is not None:
        for name in _ALL:
            if hasattr(main, name):
                setattr(st, name, getattr(main, name))

    # st.spinner is a module-level context manager, not a DeltaGenerator method
    pristine = getattr(st, "_ui_text_spinner", None)
    if pristine is None:
        pristine = st.spinner
        st._ui_text_spinner = pristine  # type: ignore[attr-defined]

    def spinner(text: str = "In progress...", *a, **k):
        return pristine(plain(text) if isinstance(text, str) else text, *a, **k)

    st.spinner = spinner
