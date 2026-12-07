"""Path inputs for the app: type with Tab completion (like a shell), or browse in a folder dialog.

`PathPicker(kind=...)` with kind
    "bag"   a ROS 2 bag: a dir with metadata.yaml, a dir of .mcap / .db3 files, or one such file
    "file"  a file with one of `exts`
    "dir"   any directory (e.g. a landmark survey: a dir of bags)
Typing updates the completion list from the file system: Tab accepts the greyed-out suggestion (directories end
in "/", so Tab, Tab walks down the tree). "~" is expanded but kept as typed.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Callable

from nicegui import ui

BAG_EXTS = (".mcap", ".db3")
MAX_ENTRIES = 400


def is_bag(p: Path) -> bool:
    p = Path(p)
    if p.is_file():
        return p.suffix.lower() in BAG_EXTS
    if not p.is_dir():
        return False
    if (p / "metadata.yaml").is_file():
        return True
    try:
        return any(c.suffix.lower() in BAG_EXTS for c in p.iterdir())
    except OSError:
        return False


def expand(text: str | Path | None) -> Path | None:
    text = str(text or "").strip()
    return Path(os.path.expandvars(os.path.expanduser(text))) if text else None


def _entries(d: Path) -> list[os.DirEntry]:
    try:
        with os.scandir(d) as it:
            es = [e for e in it if not e.name.startswith(".")]
    except OSError:
        return []
    return sorted(es, key=lambda e: (not _is_dir(e), e.name.lower()))[:MAX_ENTRIES]


def _is_dir(e: os.DirEntry) -> bool:
    try:
        return e.is_dir()
    except OSError:
        return False


def completions(text: str, kind: str, exts: tuple[str, ...] = ()) -> list[str]:
    """Completion candidates for a typed path, spelled the way it was typed (so the client's prefix match works)."""
    if not text:
        return []
    if text == "~":
        text = "~/"
    head, sep, tail = text.rpartition("/")
    d = expand(head + "/") if sep else Path.cwd()  # no "/": a name in the cwd
    if d is None or not d.is_dir():
        return []
    out = []
    for e in _entries(d):
        if not e.name.lower().startswith(tail.lower()):
            continue
        typed = (head + "/" if sep else "") + e.name
        if _is_dir(e):
            out.append(typed + "/")
        elif kind == "bag" and Path(e.name).suffix.lower() in BAG_EXTS:
            out.append(typed)
        elif kind == "file" and (not exts or Path(e.name).suffix.lower() in exts):
            out.append(typed)
    return out


class PathPicker:
    def __init__(self, label: str, kind: str = "file", exts: tuple[str, ...] = (), start: Path | None = None,
                 value: str | Path | None = None, on_change: Callable[[Path | None], None] | None = None,
                 optional: bool = False):
        self.kind, self.exts, self.start, self.optional = kind, tuple(e.lower() for e in exts), start, optional
        self._on_change = on_change
        with ui.row().classes("w-full no-wrap items-center gap-1"):
            self.input = ui.input(label, value=str(value or ""), autocomplete=[]) \
                .props("dense clearable spellcheck=false").classes("grow mono")
            self.input.on_value_change(lambda e: self._changed(e.value))
            ui.button(icon="folder_open", on_click=self.browse).props("dense flat").tooltip("browse")
        self.status = ui.label("").classes("text-xs text-grey-7 break-all")
        self._changed(self.input.value)

    # ---- value ----
    @property
    def path(self) -> Path | None:
        return expand(self.input.value)

    def set(self, p: Path | str | None):
        self.input.set_value(str(p or ""))

    def valid(self) -> bool:
        p = self.path
        if p is None:
            return self.optional
        if self.kind == "bag":
            return is_bag(p)
        if self.kind == "dir":
            return p.is_dir()
        return p.is_file() and (not self.exts or p.suffix.lower() in self.exts)

    def _changed(self, text: str | None):
        text = text or ""
        self.input.set_autocomplete(completions(text, self.kind, self.exts))
        p = self.path
        if p is None:
            msg, ok = ("optional" if self.optional else ""), True
        elif not p.exists():
            msg, ok = "doesn't exist (yet)", False
        elif self.valid():
            msg, ok = {"bag": "✓ bag", "dir": "✓ folder", "file": "✓ file"}[self.kind], True
        elif self.kind == "bag":
            msg, ok = "not a bag (no metadata.yaml / .mcap / .db3)", False
        elif self.kind == "dir":
            msg, ok = "not a folder", False
        else:
            msg, ok = f"expected {' / '.join(self.exts) or 'a file'}", False
        self.status.set_text(msg)
        self.status.classes(replace="text-xs break-all " + ("text-grey-7" if ok else "text-negative"))
        if self._on_change:
            self._on_change(p if self.valid() else None)

    # ---- browser dialog ----
    def browse(self):
        p = self.path
        cur = {"dir": None}
        if p is not None and p.is_dir() and not (self.kind == "bag" and is_bag(p)):
            cur["dir"] = p
        elif p is not None and p.parent.is_dir():
            cur["dir"] = p.parent
        else:
            cur["dir"] = Path(self.start or Path.home())
        cur["dir"] = cur["dir"].resolve()

        with ui.dialog() as dlg, ui.card().classes("w-[760px] max-w-[95vw] p-2 gap-1"):
            with ui.row().classes("w-full items-center no-wrap gap-1"):
                ui.button(icon="arrow_upward", on_click=lambda: go(cur["dir"].parent)).props("dense flat") \
                    .tooltip("parent folder")
                ui.button(icon="home", on_click=lambda: go(Path.home())).props("dense flat")
                where = ui.input(value=str(cur["dir"]), autocomplete=[]).props("dense spellcheck=false") \
                    .classes("grow mono")
                where.on_value_change(lambda e: where.set_autocomplete(completions(e.value or "", "dir")))
                where.on("keydown.enter", lambda: go(expand(where.value)))
            hint = {"bag": "click a bag (or a .mcap / .db3) to pick it; other folders open",
                    "dir": "click folders to open them, then “Select this folder”",
                    "file": f"click a {' / '.join(self.exts) or 'file'} to pick it"}[self.kind]
            ui.label(hint).classes("text-xs text-grey-7")

            @ui.refreshable
            def listing():
                d = cur["dir"]
                es = _entries(d)
                if not es:
                    ui.label("(empty or unreadable)").classes("text-grey-6 q-pa-sm")
                with ui.list().props("dense separator").classes("w-full"):
                    for e in es:
                        ep = Path(e.path)
                        isdir = _is_dir(e)
                        bag = self.kind == "bag" and is_bag(ep)
                        pickable = bag or (not isdir and self.kind == "file"
                                           and (not self.exts or ep.suffix.lower() in self.exts))
                        if not isdir and not pickable:
                            if self.kind == "dir" or self.kind == "bag":
                                continue  # only folders / bags matter here
                            # files with other extensions: shown greyed so the folder doesn't look empty
                        icon = "inventory_2" if bag else ("folder" if isdir else
                                                          ("movie" if ep.suffix.lower() in (".mp4", ".mov", ".mkv",
                                                                                            ".avi", ".m4v", ".webm")
                                                           else "description"))
                        with ui.item(on_click=lambda ep=ep, pickable=pickable, isdir=isdir:
                                     pick(ep) if pickable else (go(ep) if isdir else None)) \
                                .classes("" if (pickable or isdir) else "text-grey-5"):
                            with ui.item_section().props("avatar"):
                                ui.icon(icon, color="primary" if pickable else None)
                            with ui.item_section():
                                ui.item_label(e.name + ("/" if isdir and not bag else ""))

            def go(d: Path | None):
                if d is None or not d.is_dir():
                    ui.notify(f"not a folder: {d}", type="warning")
                    return
                cur["dir"] = d.resolve()
                where.set_value(str(cur["dir"]))
                listing.refresh()

            def pick(ep: Path):
                self.set(ep)
                dlg.close()

            with ui.scroll_area().classes("w-full h-[55vh] border"):
                listing()
            with ui.row().classes("w-full justify-end gap-1"):
                if self.kind in ("dir", "bag"):
                    ui.button("Select this folder", on_click=lambda: pick(cur["dir"])).props("dense flat") \
                        .bind_visibility_from(cur, "dir", backward=lambda d: self.kind == "dir" or is_bag(d))
                ui.button("Cancel", on_click=dlg.close).props("dense flat")
        dlg.open()
