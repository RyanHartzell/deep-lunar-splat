"""Start page: continue a labeling session, or start one from one of the three supported sources.

    MastCam bag                    a ROS 2 bag with the camera topic(s): extract a clip, label it
    MP4 video                      a third-party video (no rover data, no costmap tools)
    MastCam + Rosey bag + survey   the MastCam bag, the rover bag (/tf, mocap pose, /robot_description) and a
                                   landmark survey (optionally a URDF): the Costmap tab is set up with them, so
                                   landmarks can be projected into the clip and seeded as labels

`build(cfg, start)` lays the page out; `start(selection)` is awaited with one of
    {"mode": "session", "clip": Path}
    {"mode": "mastcam", "bag": Path}
    {"mode": "video", "video": Path}
    {"mode": "triplet", "bag": Path, "rover_bag": Path, "survey": Path, "urdf": Path | None}
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Awaitable, Callable

from nicegui import run, ui

from .clip import SESSION_NAME, VIDEO_EXTS, list_clips
from .pickers import PathPicker, is_bag

STAMP_RE = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}-\d{2}-\d{2}")
MODE_LABEL = {"mastcam": "MastCam", "video": "video", "triplet": "MastCam + rover + costmap"}


def guess_rover_bag(mastcam_bag: Path) -> Path | None:
    """The rover bag recorded alongside a MastCam bag: a sibling bag with the same start time in its name
    (mastcam_bags_2026-11-12T23-55-36 -> roseybag_2026-11-12T23-55-36), preferring rover-looking names."""
    b = Path(mastcam_bag)
    d = b if b.is_dir() else b.parent
    m = STAMP_RE.search(d.name)
    if not m:
        return None
    cands = [p for p in d.parent.iterdir() if p != d and m.group(0) in p.name and is_bag(p)]
    cands.sort(key=lambda p: (not any(k in p.name.lower() for k in ("rose", "rover", "robot")), p.name))
    return cands[0] if cands else None


def scan_sessions(labels_root: Path) -> list[dict]:
    """One row per extracted clip under labels_root, newest activity first."""
    rows = []
    for root in list_clips(labels_root):
        try:
            meta = json.loads((root / "clip.json").read_text())
        except (OSError, ValueError):
            continue
        n_obj, saved, mtime = 0, "", (root / "clip.json").stat().st_mtime
        lp = root / "labels.json"
        if lp.is_file():
            mtime = lp.stat().st_mtime
            try:
                d = json.loads(lp.read_text())
                n_obj, saved = len(d.get("objects", [])), d.get("saved_at", "")
            except (OSError, ValueError):
                saved = "unreadable labels.json"
        sess = {}
        if (root / SESSION_NAME).is_file():
            try:
                sess = json.loads((root / SESSION_NAME).read_text())
            except (OSError, ValueError):
                pass
        src = meta.get("source", "bag")
        mode = sess.get("mode") or ("video" if src == "video" else "mastcam")
        source = Path(meta.get("video") or meta.get("bag") or "?")
        rows.append({"path": str(root), "name": str(root.relative_to(labels_root)), "mode": MODE_LABEL.get(mode, mode),
                     "source": source.name, "topic": meta.get("topic") or "", "frames": len(meta.get("frames", [])),
                     "objects": n_obj, "saved": saved.replace("T", " ") if saved else "never",
                     "mtime": mtime, "when": time.strftime("%Y-%m-%d %H:%M", time.localtime(mtime))})
    rows.sort(key=lambda r: -r["mtime"])
    return rows


def build(cfg, start: Callable[[dict], Awaitable[None]], current: Callable[[], str | None]):
    """Lay out the landing page in the current container. `current()` names the open session (or None)."""

    async def go(sel: dict):
        await start(sel)

    with ui.column().classes("w-full max-w-[1400px] mx-auto gap-3 p-4"):
        with ui.row().classes("w-full items-end gap-3"):
            with ui.column().classes("gap-0"):
                ui.label("Start a labeling session").classes("text-h5")
                ui.label(f"labels + clips are written under {cfg.labels_root}").classes("text-xs text-grey-7 mono")
            ui.space()
            back = ui.button("", icon="arrow_forward", on_click=lambda: go({"mode": "back"})) \
                .props("color=primary outline no-caps")

        def update_back():
            cur = current()
            back.set_visibility(bool(cur))
            back.set_text(f"back to {cur}" if cur else "")

        # ---------------- existing sessions ----------------
        with ui.card().classes("w-full p-3 gap-1"):
            with ui.row().classes("w-full items-center gap-2"):
                ui.icon("history")
                ui.label("Continue a session").classes("text-weight-bold text-lg")
                ui.space()
                flt = ui.input(placeholder="filter").props("dense clearable").classes("w-64")
                ui.button(icon="refresh", on_click=lambda: refresh_sessions()).props("dense flat").tooltip("rescan")
            cols = [{"name": "name", "label": "session (clip dir)", "field": "name", "align": "left", "sortable": True},
                    {"name": "mode", "label": "type", "field": "mode", "align": "left", "sortable": True},
                    {"name": "source", "label": "source", "field": "source", "align": "left", "sortable": True},
                    {"name": "frames", "label": "frames", "field": "frames", "sortable": True},
                    {"name": "objects", "label": "objects", "field": "objects", "sortable": True},
                    {"name": "when", "label": "last change", "field": "when", "sortable": True}]
            table = ui.table(columns=cols, rows=[], row_key="path", pagination={"rowsPerPage": 8}) \
                .props("dense flat bordered").classes("w-full cursor-pointer")
            flt.bind_value(table, "filter")
            table.on("rowClick", lambda e: go({"mode": "session", "clip": Path(e.args[1]["path"])}))
            with ui.row().classes("w-full items-start no-wrap gap-2"):
                other = PathPicker("…or a clip dir somewhere else (has clip.json)", kind="dir", start=cfg.labels_root)
                ui.button("Open", on_click=lambda: open_other()).props("dense")

            async def open_other():
                p = other.path
                if p is None or not (p / "clip.json").is_file():
                    ui.notify("pick a clip dir (it contains clip.json)", type="warning")
                    return
                await go({"mode": "session", "clip": p})

            async def refresh_sessions():
                table.rows = await run.io_bound(scan_sessions, cfg.labels_root)
                table.update()
                update_back()

        # ---------------- new sessions ----------------
        with ui.row().classes("w-full no-wrap items-stretch gap-3"):
            with ui.card().classes("w-1/3 p-3 gap-1"):
                with ui.row().classes("items-center gap-2"):
                    ui.icon("photo_camera")
                    ui.label("New: MastCam bag").classes("text-weight-bold text-lg")
                ui.label("Pick a bag, then an image topic + frame range to extract as a clip.") \
                    .classes("text-xs text-grey-7")
                mc = PathPicker("MastCam bag", kind="bag", start=cfg.bag_root)
                ui.space()
                ui.button("Open bag", icon="arrow_forward", on_click=lambda: (
                    go({"mode": "mastcam", "bag": mc.path}) if mc.valid() else ui.notify("pick a bag", type="warning"))) \
                    .props("color=primary")

            with ui.card().classes("w-1/3 p-3 gap-1"):
                with ui.row().classes("items-center gap-2"):
                    ui.icon("movie")
                    ui.label("New: video").classes("text-weight-bold text-lg")
                ui.label("A single MP4 (or MOV / MKV ...): third-party views of the test bed or rover drives. "
                         "Not synced to any rover data, so no costmap projections.").classes("text-xs text-grey-7")
                vid = PathPicker("video file", kind="file", exts=VIDEO_EXTS, start=cfg.bag_root)
                ui.space()
                ui.button("Open video", icon="arrow_forward", on_click=lambda: (
                    go({"mode": "video", "video": vid.path}) if vid.valid()
                    else ui.notify("pick a video file", type="warning"))).props("color=primary")

            with ui.card().classes("w-1/3 p-3 gap-1"):
                with ui.row().classes("items-center gap-2"):
                    ui.icon("map")
                    ui.label("New: MastCam + Rosey bag + costmap").classes("text-weight-bold text-lg")
                ui.label("Label with surveyed landmarks: the rover bag gives TF + the mocap pose, the survey the "
                         "landmarks (Costmap tab).").classes("text-xs text-grey-7")

                def on_mastcam(p: Path | None):
                    if p is not None and not rover.input.value:
                        g = guess_rover_bag(p)
                        if g:
                            rover.set(g)

                tri_mc = PathPicker("MastCam bag", kind="bag", start=cfg.bag_root, on_change=on_mastcam)
                rover = PathPicker("Rosey bag (/tf, mocap pose, /robot_description)", kind="bag", start=cfg.bag_root)
                survey = PathPicker("landmark survey (dir of rock / crater / flag bags)", kind="dir",
                                    start=cfg.survey_root, value=cfg.survey or "")
                urdf = PathPicker("URDF (optional: blank = /robot_description in the rover bag)", kind="file",
                                  exts=(".urdf", ".xml", ".xacro"), start=cfg.urdf.parent if cfg.urdf else None,
                                  value=cfg.urdf or "", optional=True)

                async def open_triplet():
                    bad = [n for n, pk in (("MastCam bag", tri_mc), ("Rosey bag", rover), ("survey", survey),
                                           ("URDF", urdf)) if not pk.valid()]
                    if bad:
                        ui.notify("check: " + ", ".join(bad), type="warning")
                        return
                    await go({"mode": "triplet", "bag": tri_mc.path, "rover_bag": rover.path,
                              "survey": survey.path, "urdf": urdf.path})

                ui.button("Open", icon="arrow_forward", on_click=open_triplet).props("color=primary")

    return refresh_sessions
