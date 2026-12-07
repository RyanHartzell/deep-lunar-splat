"""NiceGUI front end: a start page (continue a session, or open a MastCam bag / a video / MastCam + rover bag +
landmark survey), then extract a clip, click / box objects, and SAM 2 propagates.

Mouse on the frame:  click = positive point, shift+click (or "- point" mode) = negative point,
                     drag = box.  Prompts go to the active object.
Only the selected object's prompts are drawn; every object's mask is.
Keys:  a/d or arrows  prev/next frame (shift = 10)     n  new thing   t  new stuff (current class)
       u  undo last prompt (active object, this frame)  p  propagate   s  save        m  toggle masks
       i  include / skip the active object in propagation         w  cycle the window direction (→ ← ↔)
Timeline: click = go to that frame + object.  The shaded band is the window the next Propagate covers.
Propagate tracks the included (checked) objects over the window (N frames from this one, forward / backward /
both): each from its prompts inside the window and, with "seed from masks here", from its mask on this frame.
Masks outside the window, and of objects not tracked, are kept.
"""

from __future__ import annotations

import asyncio
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from nicegui import app, run, ui

from . import bag as bagio
from . import costmap_tab, landing, render
from .clip import (Clip, extract_clip, extract_video_clip, list_clips, read_session, read_video_frame, video_info,
                   write_mp4, write_session)
from .prompts import Prompt
from .sam2_tracker import MODELS, Sam2Tracker
from .store import STUFF, THING, UNKNOWN, LabelStore, decode

RAM_PER_FRAME_MB = 12  # SAM 2 session keeps each frame as 3x1024x1024 fp32 on CPU


@dataclass
class Config:
    bag_root: Path
    labels_root: Path
    categories: list[str]
    model: str = "base-plus"
    bf16: bool = True
    rotate_180: bool = True       # camera mounted upside down: rotate frames on extraction
    survey_root: Path = Path("data/surveys")   # scanned for landmark surveys (Costmap tab)
    survey: Path | None = None                 # survey loaded when the Costmap tab opens
    urdf: Path | None = None                   # robot URDF for TF (Costmap tab)
    autosave_sec: float = 15.0                 # checkpoint labels this often when they changed (0 = off)
    video_max_width: int = 1920                # video frames wider than this are downscaled on extraction
    prop_frames: int = 15                      # default propagation reach (frames from the current one)
    max_window: int = 16                       # SAM 2 holds at most this many frames: the propagation window cap


@dataclass
class State:
    cfg: Config
    view: str = "landing"                  # "landing" (start page) or "main"
    source: str | None = None              # "bag" / "video": what the Source card extracts clips from
    session_ctx: dict = field(default_factory=dict)   # landing-page setup, written to each new clip's session.json
    video: Path | None = None
    video_meta: dict | None = None
    bag: Path | None = None
    image_topics: list = field(default_factory=list)
    info_topics: list = field(default_factory=list)
    topic: str | None = None
    topic_times: np.ndarray | None = None
    clip: Clip | None = None
    store: LabelStore | None = None
    tracker: Sam2Tracker | None = None
    session_clip: Path | None = None       # clip currently loaded in the SAM 2 session
    frame: int = 0
    active: int | None = None
    new_class: str = ""
    classes: list[str] = field(default_factory=list)   # every class name known this session
    class_kinds: dict = field(default_factory=dict)     # class -> "stuff" for stuff classes this session
    click_mode: str = "+ point"
    show_masks: bool = True
    busy: str = ""
    progress: float = 0.0
    cancel: bool = False
    excluded: set = field(default_factory=set)          # objects left out of propagation (unchecked)
    prop_dir: str = "fwd"                               # propagation window: "fwd" / "bwd" / "both" from the frame
    prop_frames: int = 15                               # ... this many frames (capped by Config.max_window)
    prop_anchor: bool = True                            # seed from the included objects' masks on this frame
    cmap: object = None                                 # Costmap tab state (costmap_tab.CState)
    tab: str = "Label"
    _cache: OrderedDict = field(default_factory=OrderedDict)

    def rgb(self, i: int) -> np.ndarray:
        if i not in self._cache:
            self._cache[i] = self.clip.load_rgb(i)
            if len(self._cache) > 48:
                self._cache.popitem(last=False)
        self._cache.move_to_end(i)
        return self._cache[i]


S: State | None = None


def build(cfg: Config):
    """Create the app state and return the root page function for `ui.run(root)`."""
    global S
    S = State(cfg, new_class=cfg.categories[0], prop_frames=cfg.prop_frames,
              classes=list(cfg.categories) + ([UNKNOWN] if UNKNOWN not in cfg.categories else []))

    def index():
        S.tab = "Label"
        S.view = "landing"
        ui.add_css(".mono{font-family:ui-monospace,monospace;font-size:12px}"
                   ".nicegui-interactive-image img{-webkit-user-drag:none;user-select:none}")
        mouse = {"down": None}

        # ---------------- helpers ----------------
        def notify_err(e: Exception):
            ui.notify(f"{type(e).__name__}: {e}", type="negative", multi_line=True, timeout=8000)

        async def job(label: str, fn, *args, wait: bool = False):
            """Run fn in a worker thread with the progress bar; one job at a time. A second job is refused (a
            double click), or with `wait` (steps the app chains itself) queued until the running one ends."""
            if S.busy and wait:
                while S.busy:
                    await asyncio.sleep(0.1)
            if S.busy:
                ui.notify(f"busy: {S.busy}", type="warning")
                return None
            S.busy, S.progress, S.cancel = label, 0.0, False
            try:
                return await run.io_bound(fn, *args)
            except Exception as e:  # surface every failure in the UI, keep the app alive
                notify_err(e)
                return None
            finally:
                S.busy = ""

        def set_progress(p: float):
            S.progress = p

        def scale() -> float:
            return render.display_scale(S.clip.size_hw[1]) if S.clip else 1.0

        def labels_by_id() -> dict[int, str]:
            return {o.id: f"{'' if S.store.is_stuff(o.id) else f'#{o.id} '}{o.category}"
                          f"{(':' + o.tag) if o.tag else ''}" for o in S.store.objects.values()}

        def redraw():
            if not S.clip:
                img.set_source(render.to_data_url(np.zeros((360, 640, 3), np.uint8)))
                frame_info.set_text("no clip open")
                update_timeline()
                return
            st = S.store
            colors = {oid: st.color(oid) for oid in st.objects}
            active_prompts = st.prompts_on(S.frame, S.active) if S.active is not None else []
            rgb = render.overlay(S.rgb(S.frame), st.get_masks(S.frame), colors, labels_by_id(),
                                 active_prompts, S.active, S.show_masks)
            img.set_source(render.to_data_url(rgb))
            f = S.clip.frames[S.frame]
            src = (f"video frame {f['video_idx']}   t {f['stamp_ns'] / 1e9:.3f}s" if S.clip.is_video else
                   f"bag idx {f['bag_idx']}   stamp {f['stamp_ns'] / 1e9:.3f}s   {f['frame_id']}")
            frame_info.set_text(f"frame {S.frame}/{len(S.clip) - 1}   {src}   "
                                f"objects here {len(st.masks.get(S.frame, {}))}")
            prompted.refresh()
            update_timeline()

        tl = {"key": None, "geom": None}

        def update_timeline(force: bool = False):
            """Re-render the objects x frames heatmap when labels changed; always move the frame cursor."""
            if not S.clip or not S.store.objects:
                timeline_img.set_visibility(False)
                timeline_hint.set_text("no objects yet" if S.clip else "")
                return
            st = S.store
            rows = sorted(st.objects)
            prompted_by = {oid: st.prompted_frames(oid) for oid in rows}
            key = (id(st), st.version, tuple(rows), tuple(sorted(S.excluded)),
                   S.active, tuple((o, tuple(v)) for o, v in sorted(prompted_by.items())),
                   tuple(st.objects[o].category for o in rows))
            if force or key != tl["key"]:
                rgb, geom = render.timeline(len(S.clip), rows, st.areas(), {oid: st.color(oid) for oid in rows},
                                            labels_by_id(), prompted_by, S.excluded, S.active)
                timeline_img.set_source(render.to_png_data_url(rgb))
                tl["key"], tl["geom"] = key, geom
                inc = [o for o in rows if o not in S.excluded]
                timeline_hint.set_text(f"{len(inc)}/{len(rows)} objects included in propagation")
            timeline_img.set_visibility(True)
            g = tl["geom"]
            x = g.x_of(S.frame + 0.5)
            lo, hi = prop_window()
            x0, x1 = g.x_of(lo), g.x_of(hi + 1)
            timeline_img.content = (
                f'<rect x="{x0}" y="0" width="{max(x1 - x0, 1)}" height="{g.height}" fill="#ffd54f" '
                f'fill-opacity="0.10" stroke="#ffd54f" stroke-opacity="0.8" stroke-width="2" stroke-dasharray="6 4"/>'
                f'<line x1="{x}" x2="{x}" y1="0" y2="{g.height}" stroke="#ffffff" '
                f'stroke-width="{max(1, g.cw // 3)}" stroke-opacity="0.85"/>')
            window_label.set_text(f"window: frames {lo}–{hi} ({hi - lo + 1})")

        def on_timeline_mouse(e):
            g = tl["geom"]
            if not S.clip or g is None or e.type != "mousedown":
                return
            f, oid = g.hit(e.image_x, e.image_y)
            if f is None:
                return
            if oid is not None and oid != S.active:
                S.active = oid
                objects_panel.refresh()
            goto(f)

        def goto(i: int):
            if not S.clip:
                return
            S.frame = int(np.clip(i, 0, len(S.clip) - 1))
            if slider.value != S.frame:
                slider.value = S.frame  # triggers on_change -> redraw
            else:
                redraw()

        # ---------------- source (bag / video) + clip ----------------
        def show_source():
            """Show the Source card controls for the current source."""
            kind = S.source
            path = S.video if kind == "video" else S.bag
            src_label.set_text(str(path) if path else "no source: pick one on the start page (home)")
            src_icon.name = {"bag": "inventory_2", "video": "movie"}.get(kind, "help_outline")
            src_icon.update()
            mode = S.session_ctx.get("mode")
            src_mode.set_text({"triplet": "MastCam + Rosey bag + costmap", "mastcam": "MastCam bag",
                               "video": "video (no rover data)"}.get(mode, ""))
            bag_group.set_visibility(kind == "bag")
            bag_ctrls.set_visibility(kind == "bag" and bool(S.image_topics))
            bag_load_btn.set_visibility(kind == "bag" and not S.image_topics)
            video_group.set_visibility(kind == "video")

        async def open_bag(path: Path) -> bool:
            path = Path(path).expanduser()
            if not path.exists():
                ui.notify(f"not found: {path}", type="warning")
                return False
            res = await job("reading bag", bagio.list_topics, path)
            if res is None:
                return False
            S.source, S.bag, S.video, S.video_meta = "bag", path, None, None
            S.image_topics, S.info_topics = res
            S.topic, S.topic_times = None, None
            topic_select.set_options({t.topic: f"{t.topic}  [{t.msgtype.split('/')[-1]}, {t.count}]"
                                      for t in S.image_topics})
            info_select.set_options({"": "(none)"} | {t.topic: t.topic for t in S.info_topics})
            info_select.value = S.info_topics[0].topic if S.info_topics else ""
            show_source()
            if not S.image_topics:
                ui.notify("no sensor_msgs Image / CompressedImage topics in this bag", type="warning")
            else:
                topic_select.value = S.image_topics[0].topic
            return True

        async def on_topic(e):
            if not e.value or not S.bag:
                return
            times = await job("indexing topic", bagio.index_topic, S.bag, e.value, wait=True)
            if times is None:
                return
            S.topic, S.topic_times = e.value, times
            n = len(times)
            rng._props["max"] = max(n - 1, 1)
            rng.value = {"min": 0, "max": min(n - 1, 299)}
            rng.update()
            update_clip_estimate()

        def update_clip_estimate():
            if S.topic_times is None or not rng.value:
                return
            a, b, s = int(rng.value["min"]), int(rng.value["max"]), max(int(stride.value or 1), 1)
            n = len(range(a, b + 1, s))
            t = S.topic_times
            dur = (t[b] - t[a]) / 1e9 if len(t) else 0
            hz = (len(t) - 1) / ((t[-1] - t[0]) / 1e9) if len(t) > 1 and t[-1] > t[0] else 0
            clip_est.set_text(f"{len(t)} msgs @ ~{hz:.1f} Hz | clip: {n} frames, {dur:.1f}s, "
                              f"~{n * RAM_PER_FRAME_MB / 1024:.1f} GB RAM in SAM 2")
            clip_est.classes(replace="text-sm " + ("text-negative" if n > 600 else "text-grey-8"))

        async def open_video(path: Path) -> bool:
            path = Path(path).expanduser()
            info = await job("reading video", video_info, path)
            if info is None:
                return False
            S.source, S.video, S.video_meta, S.bag = "video", path.resolve(), info, None
            S.image_topics, S.info_topics, S.topic, S.topic_times = [], [], None, None
            n = info["frames"]
            vrng._props["max"] = max(n - 1, 1)
            vrng.value = {"min": 0, "max": min(n - 1, 299)}
            vrng.update()
            show_source()
            update_video_estimate()
            return True

        def video_window() -> tuple[int, int, int]:
            return int(vrng.value["min"]), int(vrng.value["max"]), max(int(vstride.value or 1), 1)

        def update_video_estimate():
            if not S.video_meta or not vrng.value:
                return
            a, b, s = video_window()
            m = S.video_meta
            n = len(range(a, b + 1, s))
            mw = int(vmaxw.value or 0)
            w, h = m["width"], m["height"]
            if mw and w > mw:
                w, h = mw, round(h * mw / w)
            vclip_est.set_text(f"{m['frames']} frames @ {m['fps']:.2f} fps ({m['duration_s']:.0f}s, "
                               f"{m['width']}×{m['height']}) | clip: {n} frames, {(b - a) / m['fps']:.1f}s, "
                               f"{w}×{h}, ~{n * RAM_PER_FRAME_MB / 1024:.1f} GB RAM in SAM 2")
            vclip_est.classes(replace="text-sm " + ("text-negative" if n > 600 else "text-grey-8"))
            request_video_preview()

        vprev = {"want": None, "busy": False}

        def request_video_preview():
            if S.video is None:
                return
            vprev["want"] = (S.video, *video_window()[:2], bool(vrotate.value))
            if not vprev["busy"]:
                asyncio.create_task(_video_preview_loop())

        async def _video_preview_loop():
            vprev["busy"] = True
            try:
                while vprev["want"] is not None:
                    path, a, b, rot = vprev["want"]
                    vprev["want"] = None

                    def grab():
                        out = []
                        for i in (a, b):
                            im = read_video_frame(path, i, 320)
                            out.append(np.ascontiguousarray(im[::-1, ::-1]) if rot else im)
                        return out
                    try:
                        ims = await run.io_bound(grab)
                    except Exception:
                        continue
                    for el, im in zip((vthumb_a, vthumb_b), ims):
                        el.set_source(render.to_data_url(im, 80))
            finally:
                vprev["busy"] = False

        async def do_extract():
            if S.source == "video":
                if not S.video_meta:
                    ui.notify("open a video first", type="warning")
                    return
                a, b, s = video_window()
                clip = await job("extracting video frames + mp4", extract_video_clip, cfg.labels_root, S.video,
                                 a, b, s, set_progress, bool(vrotate.value), int(vmaxw.value or 0) or None)
            else:
                if S.topic is None:
                    ui.notify("open a bag and pick an image topic first", type="warning")
                    return
                a, b, s = int(rng.value["min"]), int(rng.value["max"]), max(int(stride.value or 1), 1)
                clip = await job("extracting frames + mp4", extract_clip, cfg.labels_root, S.bag, S.topic, a, b, s,
                                 info_select.value or None, set_progress, bool(rotate_sw.value))
            if clip:
                if S.session_ctx:
                    write_session(clip.root, S.session_ctx)
                await open_clip(clip)

        def save_current():
            if S.store and S.store.needs_full_save:
                S.store.save(S.tracker.model_id if S.tracker else "")

        def close_clip():
            save_current()
            S.clip, S.store, S._cache, S.active, S.excluded = None, None, OrderedDict(), None, set()
            clip_select.set_value(None)
            set_costmap_enabled(True)
            objects_panel.refresh()
            redraw()

        async def open_clip(clip: Clip):
            save_current()
            S.clip, S._cache = clip, OrderedDict()
            S.store = LabelStore(clip, cfg.categories)
            if S.store.recovered_from_backup:
                ui.notify(f"{', '.join(S.store.recovered_from_backup)} couldn't be read; loaded the previous save "
                          f"(.bak) instead", type="warning", multi_line=True, timeout=0, close_button=True)
            S.excluded = set()
            S.active = next(iter(S.store.objects), None)
            for c in S.classes:  # classes typed earlier this session carry over to the new clip
                if c not in S.store.categories and c not in cfg.categories:
                    S.store.categories.append(c)
            for c, k in S.class_kinds.items():  # and so do stuff classes, unless this clip uses c as a thing
                if k == STUFF and not any(o.category == c for o in S.store.objects.values()):
                    S.store.kinds[c] = STUFF
            S.class_kinds.update({c: S.store.kind_of(c) for c in S.store.categories})
            refresh_classes()
            slider._props["max"] = max(len(clip) - 1, 1)
            slider.update()
            S.frame = 0
            slider.value = 0
            clip_select.set_options(clip_options(), value=str(clip.root))
            objects_panel.refresh()
            redraw()
            set_costmap_enabled(not clip.is_video)
            # the session's source + setup: the Source card offers more clips from the same bag / video
            ctx = read_session(clip.root) or {"mode": "video" if clip.is_video else "mastcam"}
            S.session_ctx = ctx
            if clip.is_video:
                if S.video != clip.source_path:
                    S.source, S.video, S.video_meta, S.bag = "video", clip.source_path, None, None
                    if clip.source_path.is_file():
                        try:
                            S.video_meta = video_info(clip.source_path)
                            vrng._props["max"] = max(S.video_meta["frames"] - 1, 1)
                            vrng.value = {"min": clip.meta["first"], "max": clip.meta["last"]}
                            vrng.update()
                        except ValueError:
                            S.video_meta = None
            elif S.bag != clip.source_path:
                S.source, S.bag, S.video, S.video_meta = "bag", clip.source_path, None, None
                S.image_topics, S.info_topics, S.topic, S.topic_times = [], [], None, None
            show_source()
            if ctx.get("mode") == "triplet":
                await cmap.preset(survey=ctx.get("survey"), rover_bag=ctx.get("rover_bag"), urdf=ctx.get("urdf"))
            else:
                cmap.unpin()
            ui.notify(f"opened {clip.root.relative_to(cfg.labels_root) if clip.root.is_relative_to(cfg.labels_root) else clip.root}: "
                      f"{len(clip)} frames, {len(S.store.objects)} objects")

        def clip_options():
            return {str(p): str(p.relative_to(cfg.labels_root)) for p in list_clips(cfg.labels_root)}

        async def on_clip_select(e):
            if e.value and (not S.clip or str(S.clip.root) != e.value):
                await open_clip(Clip.open(Path(e.value)))

        async def do_write_mp4():
            if not S.clip:
                ui.notify("open a clip first", type="warning")
                return
            p = await job("writing mp4", write_mp4, S.clip)
            if p:
                ui.notify(f"wrote {p.relative_to(cfg.labels_root)}", type="positive")

        def set_costmap_enabled(on: bool):
            if on:
                costmap_tab_el.props(remove="disable")
            else:
                costmap_tab_el.props("disable")
                if S.tab == "Costmap":
                    tabs.set_value("Label")

        def range_numbers(r):
            """first / last number inputs kept in sync with range slider `r` (long topics / videos: the slider alone
            is too coarse). Returns the slider -> inputs sync function."""
            with ui.row().classes("items-center gap-2 no-wrap"):
                a = ui.number("first", min=0, step=1, format="%d").props("dense").classes("w-28")
                b = ui.number("last", min=0, step=1, format="%d").props("dense").classes("w-28")

            def to_range(edited):
                if a.value is None or b.value is None:
                    return
                top = int(r._props.get("max", 1))
                lo_, hi_ = max(0, min(top, int(a.value))), max(0, min(top, int(b.value)))
                if lo_ > hi_:  # the edited end pushes the other one along, keeping the clip length
                    span = r.value["max"] - r.value["min"] if r.value else 0
                    if edited is a:
                        hi_ = min(top, lo_ + span)
                    else:
                        lo_ = max(0, hi_ - span)
                if r.value != {"min": lo_, "max": hi_}:
                    r.value = {"min": lo_, "max": hi_}
                else:
                    from_range()

            def from_range():
                v = r.value or {"min": 0, "max": 0}
                if a.value != v["min"]:
                    a.value = v["min"]
                if b.value != v["max"]:
                    b.value = v["max"]

            a.on("blur", lambda: to_range(a)).on("keydown.enter", lambda: to_range(a))
            b.on("blur", lambda: to_range(b)).on("keydown.enter", lambda: to_range(b))
            return from_range

        # ---------------- landing ----------------
        def show_view(view: str):
            S.view = view
            landing_view.set_visibility(view == "landing")
            main_view.set_visibility(view == "main")
            tabs.set_visibility(view == "main")
            home_btn.set_visibility(view == "main")
            if view == "landing":
                asyncio.create_task(refresh_sessions())
            else:
                redraw()

        def current_name() -> str | None:
            if not S.clip:
                return None
            r = S.clip.root
            return str(r.relative_to(cfg.labels_root)) if r.is_relative_to(cfg.labels_root) else r.name

        async def start(sel: dict):
            mode = sel["mode"]
            if mode == "back":
                show_view("main")
                return
            tabs.set_value("Label")
            if mode == "session":
                try:
                    clip = Clip.open(sel["clip"])
                except (OSError, ValueError) as e:
                    notify_err(e)
                    return
                show_view("main")
                await open_clip(clip)
                return
            close_clip()
            if mode == "video":
                S.session_ctx = {"mode": "video"}
                show_view("main")
                await open_video(sel["video"])
            else:
                S.session_ctx = {"mode": mode}
                if mode == "triplet":
                    S.session_ctx |= {k: str(sel[k]) if sel.get(k) else None for k in ("rover_bag", "survey", "urdf")}
                show_view("main")
                if await open_bag(sel["bag"]):
                    if mode == "triplet":
                        await cmap.preset(survey=sel["survey"], rover_bag=sel["rover_bag"], urdf=sel.get("urdf"))
                    else:
                        cmap.unpin()
            show_source()

        # ---------------- model ----------------
        def _ensure_tracker(model_key: str, window: tuple[int, int]):
            if S.tracker is None or S.tracker.model_id != MODELS.get(model_key, model_key):
                S.tracker, S.session_clip = None, None
                set_progress(0.1)
                S.tracker = Sam2Tracker(model_key, bf16=cfg.bf16)
            if S.session_clip != S.clip.root or not S.tracker.covers(*window):
                S.session_clip = None
                lo, hi = window
                S.tracker.set_video((S.clip.load_rgb(i) for i in range(lo, hi + 1)), set_progress,
                                    n_frames=hi - lo + 1, first=lo)
                S.session_clip = S.clip.root

        def _ready(window) -> bool:
            return bool(S.tracker and S.session_clip == S.clip.root and S.tracker.covers(*window)
                        and S.tracker.model_id == MODELS.get(model_select.value))

        async def ensure_tracker(window: tuple[int, int] | None = None) -> bool:
            """Model loaded and the SAM 2 session holding `window` (default: the propagation window here)."""
            if not S.clip:
                ui.notify("open a clip first", type="warning")
                return False
            window = window or prop_window()
            if _ready(window):
                return True
            loaded = S.tracker is not None and S.tracker.model_id == MODELS.get(model_select.value)
            await job(f"loading frames {window[0]}–{window[1]}" if loaded else
                      f"loading SAM 2.1 {model_select.value} + frames {window[0]}–{window[1]}",
                      _ensure_tracker, model_select.value, window)
            ok = _ready(window)
            model_status.set_text(f"{S.tracker.model_id} ({'bf16' if S.tracker.bf16 else 'fp32'})" if ok else "not loaded")
            return ok

        # ---------------- classes ----------------
        def register_class(name) -> str | None:
            """Add a typed class name to this session (and the open clip). Returns the cleaned name."""
            name = " ".join(str(name or "").split())
            if not name:
                return None
            if S.store:
                S.store.add_category(name)
            if name not in S.classes:
                S.classes.append(name)
            return name

        def refresh_classes():
            if S.store:
                S.classes = S.store.categories + [c for c in S.classes if c not in S.store.categories]
            if S.new_class not in S.classes:
                S.new_class = S.classes[0]
            class_select.set_options(list(S.classes), value=S.new_class)
            stuff = [c for c in S.classes if S.class_kinds.get(c) == STUFF]
            kinds_hint.set_text("stuff classes: " + (", ".join(stuff) if stuff else "none yet")
                                + " · every other class is a thing class")
            objects_panel.refresh()

        def on_new_class(e):
            name = register_class(e.value)
            if name is None:
                return
            S.new_class = name
            if e.value != name or name not in class_select.options:
                refresh_classes()

        def set_object_class(o, value):
            if register_class(value) is None:
                return
            try:
                name = S.store.set_category(o.id, value)
            except ValueError as e:
                ui.notify(str(e), type="warning")
                objects_panel.refresh()  # put the card's dropdown back
                return
            S.class_kinds[name] = S.store.kind_of(name)
            refresh_classes()
            redraw()

        # ---------------- objects / prompts ----------------
        def new_object(kind: str = THING):
            """A new thing instance, or a new region of the current class as stuff (no instance)."""
            if not S.store:
                return
            if not S.new_class:
                ui.notify("pick or type a class first", type="warning")
                return
            try:
                o = S.store.new_object(S.new_class, kind=kind)
            except ValueError as e:
                ui.notify(str(e), type="warning")
                return
            S.class_kinds[o.category] = kind
            refresh_classes()
            S.active = o.id
            objects_panel.refresh()
            redraw()

        def select_object(oid: int):
            if oid not in S.store.objects:  # click bubbled from that object's delete button
                return
            S.active = oid
            objects_panel.refresh()
            redraw()

        def delete_object(oid: int):
            S.store.delete_object(oid)
            S.excluded.discard(oid)
            S.active = next(iter(S.store.objects), None)
            objects_panel.refresh()
            redraw()

        def set_included(oids, include: bool):
            for oid in oids:
                (S.excluded.discard if include else S.excluded.add)(oid)
            objects_panel.refresh()
            redraw()

        def include_only(oids):
            S.excluded = set(S.store.objects) - set(oids) if S.store else set()
            objects_panel.refresh()
            redraw()

        async def preview_after_edit():
            """Re-run SAM 2 on this frame for every object prompted here (no tracking memory)."""
            if not await ensure_tracker():
                return
            # pin the frame / store / object now: the user may move on (keys still work) while SAM 2 runs
            store, frame, active = S.store, S.frame, S.active
            here = store.prompts_on(frame)
            prompted_ids = {p.obj_id for p in here}
            touched = prompted_ids | ({active} if active else set())
            masks = await job("segmenting", S.tracker.preview, frame, here)
            if masks is None or S.store is not store:
                return
            store.set_masks(frame, {oid: masks.get(oid, np.zeros(store.clip.size_hw, bool)) for oid in touched
                                    if oid in store.objects}, replace=False)
            objects_panel.refresh()
            redraw()

        async def on_mouse(e):
            if not S.clip or S.busy:
                return
            k = 1.0 / scale()
            x, y = e.image_x * k, e.image_y * k
            if e.type == "mousedown":
                mouse["down"] = (x, y)
                return
            if e.type != "mouseup" or mouse["down"] is None:
                return
            (x0, y0), mouse["down"] = mouse["down"], None
            if S.active is None or S.active not in S.store.objects:
                new_object()
            h, w = S.clip.size_hw
            if abs(x - x0) > 6 * k and abs(y - y0) > 6 * k:
                box = [max(0.0, min(x0, x)), max(0.0, min(y0, y)), min(w - 1.0, max(x0, x)), min(h - 1.0, max(y0, y))]
                S.store.add_prompt(Prompt(S.frame, S.active, "box", box))
            else:
                neg = e.shift or S.click_mode == "- point"
                S.store.add_prompt(Prompt(S.frame, S.active, "point", [x0, y0], positive=not neg))
            await preview_after_edit()

        async def undo():
            if S.store and S.active and S.store.undo_prompt(S.frame, S.active):
                if S.store.prompts_on(S.frame, S.active):
                    await preview_after_edit()
                else:
                    S.store.set_masks(S.frame, {S.active: np.zeros(S.clip.size_hw, bool)}, replace=False)
                    redraw()

        async def clear_here():
            if S.store and S.active:
                S.store.clear_prompts(S.frame, S.active)
                S.store.set_masks(S.frame, {S.active: np.zeros(S.clip.size_hw, bool)}, replace=False)
                objects_panel.refresh()
                redraw()

        # ---------------- propagation / save ----------------
        def prop_window() -> tuple[int, int]:
            """[lo, hi] frames the next Propagate covers: N frames forward / backward / both ways from this one,
            at most cfg.max_window frames in all (the SAM 2 session holds only this window)."""
            n = len(S.clip) if S.clip else 1
            f, W = S.frame, max(int(cfg.max_window), 2)
            k = min(max(int(S.prop_frames or 0), 1), W - 1)
            if S.prop_dir == "both":
                k = min(k, (W - 1) // 2)
            lo = f if S.prop_dir == "fwd" else max(0, f - k)
            hi = f if S.prop_dir == "bwd" else min(n - 1, f + k)
            return lo, hi

        def set_prop(**kw):
            for k, v in kw.items():
                setattr(S, k, v)
            update_timeline()

        def _propagate(store: LabelStore, prompts, window, anchors):
            """Track the objects with prompts / anchors over `window`; their masks there are replaced frame by
            frame, everything else is untouched."""
            plan = S.tracker.plan(prompts, window, anchors)
            total, done, frames = max(sum(hi - lo + 1 for lo, _, hi in plan.values()), 1), 0, set()
            for f, masks in S.tracker.propagate(prompts, window, anchors, cancel=lambda: S.cancel):
                store.set_masks(f, masks, replace=False)
                done += len(masks)
                frames.add(f)
                S.progress = done / total
            store.save(S.tracker.model_id)
            return len(plan), len(frames)

        async def propagate():
            if not S.store or not S.store.objects:
                ui.notify("add objects + prompts first", type="warning")
                return
            store, frame = S.store, S.frame
            lo, hi = prop_window()
            oids = [oid for oid in sorted(store.objects) if oid not in S.excluded]
            prompts = [p for p in store.prompts if p.obj_id in oids and lo <= p.frame <= hi]
            anchors = {}
            if S.prop_anchor:
                here = store.masks.get(frame, {})
                prompted_here = {p.obj_id for p in prompts if p.frame == frame}
                anchors = {oid: (frame, decode(here[oid])) for oid in oids if oid in here and oid not in prompted_here}
            tracked = {p.obj_id for p in prompts} | set(anchors)
            if not tracked:
                ui.notify(f"nothing to track in frames {lo}–{hi}: no included object has prompts there"
                          + (" or a mask on this frame" if S.prop_anchor else ""), type="warning")
                return
            if not await ensure_tracker((lo, hi)):
                return
            res = await job("propagating", _propagate, store, prompts, (lo, hi), anchors)
            if res is not None:
                skipped = len(store.objects) - res[0]
                ui.notify(f"propagated {res[0]} objects over frames {lo}–{hi} ({res[1]} frames)"
                          f"{f', {skipped} left as they were' if skipped else ''} "
                          f"({'cancelled, ' if S.cancel else ''}saved)",
                          type="positive" if not S.cancel else "warning")
            objects_panel.refresh()
            redraw()

        async def save():
            if not S.store:
                return
            p = await job("saving", S.store.save, S.tracker.model_id if S.tracker else "")
            if p:
                ui.notify(f"saved {p.relative_to(cfg.labels_root)} + masks/*.png", type="positive")

        def after_seed():
            """Objects were added from outside the Label tab (Costmap tab seeding)."""
            S.class_kinds.update({c: S.store.kind_of(c) for c in S.store.categories})
            for c in S.store.categories:
                if c not in S.classes:
                    S.classes.append(c)
            refresh_classes()
            redraw()

        # ---------------- keyboard ----------------
        async def on_key(e):
            if not e.action.keydown or not S.clip or S.tab != "Label" or S.view != "main":
                return
            k = e.key.name if hasattr(e.key, "name") else str(e.key)
            step = 10 if e.modifiers.shift else 1
            if k in ("ArrowRight", "d", "D"):
                goto(S.frame + step)
            elif k in ("ArrowLeft", "a", "A"):
                goto(S.frame - step)
            elif k == "n":
                new_object(THING)
            elif k == "t":
                new_object(STUFF)
            elif k == "u":
                await undo()
            elif k == "p":
                await propagate()
            elif k == "s":
                await save()
            elif k == "m":
                S.show_masks = not S.show_masks
                redraw()
            elif k == "w":
                nxt = {"fwd": "bwd", "bwd": "both", "both": "fwd"}[S.prop_dir]
                dir_toggle.set_value(nxt)
            elif k == "i" and S.active in S.store.objects:
                set_included([S.active], S.active in S.excluded)

        # ---------------- layout ----------------
        ui.keyboard(on_key=on_key)
        with ui.header().classes("items-center py-0 bg-grey-9"):
            home_btn = ui.button(icon="home", on_click=lambda: show_view("landing")) \
                .props("flat dense round color=white").tooltip("start page: sessions + sources")
            ui.label("SAM 2 labeler").classes("text-lg cursor-pointer").on("click", lambda: show_view("landing"))
            with ui.tabs().props("dense inline-label") as tabs:
                ui.tab("Label", icon="brush")
                costmap_tab_el = ui.tab("Costmap", icon="map")
            ui.space()
            ui.label().bind_text_from(S, "busy").classes("text-amber-4")
            save_status = ui.label("").classes("text-xs text-grey-5 q-mx-sm")

            def update_save_status():
                st = S.store
                if st is None:
                    save_status.set_text("")
                elif st.dirty:
                    save_status.set_text("● unsaved changes" + (f" (autosave every {cfg.autosave_sec:g}s)"
                                                                if cfg.autosave_sec > 0 else ""))
                    save_status.classes(replace="text-xs text-amber-5 q-mx-sm")
                elif st.last_saved:
                    save_status.set_text(f"saved {time.strftime('%H:%M:%S', time.localtime(st.last_saved))}")
                    save_status.classes(replace="text-xs text-grey-5 q-mx-sm")
                else:
                    save_status.set_text("")

            ui.timer(1.0, update_save_status)
            ui.button("Cancel", on_click=lambda: setattr(S, "cancel", True)).props("flat dense color=amber") \
                .bind_visibility_from(S, "busy", backward=lambda b: b == "propagating")
        progress = ui.linear_progress(show_value=False).props("instant-feedback").classes("w-full")
        progress.bind_value_from(S, "progress").bind_visibility_from(S, "busy", backward=bool)

        async def on_tab(e):
            S.tab = e.value
            if e.value == "Costmap":
                await cmap.on_show()
            else:
                redraw()

        landing_view = ui.column().classes("w-full")
        with landing_view:
            refresh_sessions = landing.build(cfg, start, current_name)
        main_view = ui.column().classes("w-full gap-0")
        with main_view, ui.tab_panels(tabs, value="Label", on_change=on_tab, animated=False).classes("w-full"):
            with ui.tab_panel("Label").classes("p-0"):
                with ui.row().classes("w-full no-wrap items-start gap-3 p-2"):
                    # ---- left: source + clip + model ----
                    with ui.column().classes("w-80 shrink-0 gap-1"):
                        with ui.card().classes("w-full p-2 gap-1"):
                            with ui.row().classes("w-full items-center no-wrap gap-1"):
                                src_icon = ui.icon("help_outline")
                                ui.label("Source").classes("text-weight-bold")
                                src_mode = ui.label("").classes("text-xs text-grey-7")
                                ui.space()
                                ui.button("change", on_click=lambda: show_view("landing")).props("dense flat size=sm")
                            src_label = ui.label("").classes("mono break-all text-xs")
                            with ui.column().classes("w-full gap-1") as bag_group:
                                bag_load_btn = ui.button("Load topics (extract more clips)",
                                                         on_click=lambda: open_bag(S.bag) if S.bag else None) \
                                    .props("dense flat")
                                with ui.column().classes("w-full gap-1") as bag_ctrls:
                                    topic_select = ui.select({}, label="image topic", on_change=on_topic) \
                                        .classes("w-full").mark("topic")
                                    info_select = ui.select({"": "(none)"}, value="",
                                                            label="camera_info topic (saved with clip)").classes("w-full")
                                    ui.label("message range (topic indices)").classes("text-xs text-grey-7")
                                    rng = ui.range(min=0, max=1, value={"min": 0, "max": 1},
                                                   on_change=lambda: (update_clip_estimate(), rng_nums()))\
                                        .props("label")
                                    rng_nums = range_numbers(rng)
                                    with ui.row().classes("items-center gap-2"):
                                        stride = ui.number("stride", value=1, min=1, step=1,
                                                           on_change=lambda: update_clip_estimate()).classes("w-24")
                                        rotate_sw = ui.switch("rotate 180°", value=cfg.rotate_180) \
                                            .tooltip("camera mounted upside down: frames are rotated when extracted")
                                    clip_est = ui.label("").classes("text-sm text-grey-8")
                                    ui.button("Extract clip", on_click=do_extract).props("dense color=primary")
                            with ui.column().classes("w-full gap-1") as video_group:
                                ui.label("frame range (video frames)").classes("text-xs text-grey-7")
                                vrng = ui.range(min=0, max=1, value={"min": 0, "max": 1},
                                                on_change=lambda: (update_video_estimate(), vrng_nums())) \
                                    .props("label").mark("video_range")
                                vrng_nums = range_numbers(vrng)
                                with ui.row().classes("w-full no-wrap gap-1"):
                                    vthumb_a = ui.image().classes("w-1/2").tooltip("first frame")
                                    vthumb_b = ui.image().classes("w-1/2").tooltip("last frame")
                                with ui.row().classes("items-center gap-2"):
                                    vstride = ui.number("stride", value=1, min=1, step=1,
                                                        on_change=lambda: update_video_estimate()).classes("w-20")
                                    vmaxw = ui.number("max width px", value=cfg.video_max_width, min=0, step=64,
                                                      on_change=lambda: update_video_estimate()).classes("w-28") \
                                        .tooltip("wider frames are downscaled (0 = keep full size); SAM 2 runs at "
                                                 "1024 px anyway")
                                    vrotate = ui.switch("rotate 180°", value=False,
                                                        on_change=lambda: request_video_preview())
                                vclip_est = ui.label("").classes("text-sm text-grey-8")
                                ui.button("Extract clip", on_click=do_extract).props("dense color=primary")
                        with ui.card().classes("w-full p-2 gap-1"):
                            ui.label("Sessions (clips)").classes("text-weight-bold")
                            clip_select = ui.select(clip_options(), label=f"extracted under {cfg.labels_root}",
                                                    on_change=on_clip_select).classes("w-full")
                            ui.button("Write MP4", on_click=do_write_mp4).props("dense flat") \
                                .tooltip("(re)write clip.mp4 in the clip dir (done automatically on extraction)")
                        with ui.card().classes("w-full p-2 gap-1"):
                            ui.label("SAM 2.1").classes("text-weight-bold")
                            model_select = ui.select(list(MODELS), value=cfg.model, label="checkpoint").classes("w-full").mark("model")
                            model_status = ui.label("not loaded").classes("mono")
                            ui.button("Load model + window", on_click=lambda: ensure_tracker()).props("dense") \
                                .tooltip(f"load SAM 2 and the frames of the propagation window here (≤ {cfg.max_window})")
                        ui.label("Landmark prompts / masks from a survey: Costmap tab").classes("text-xs text-grey-7 px-1")

                    # ---- centre: frame ----
                    with ui.column().classes("grow gap-1 min-w-0"):
                        with ui.row().classes("items-center gap-2 w-full"):
                            ui.toggle(["+ point", "- point"], value=S.click_mode,
                                      on_change=lambda e: setattr(S, "click_mode", e.value)).props("dense")
                            ui.label("drag = box · shift+click = negative").classes("text-xs text-grey-7")
                            ui.space()
                            ui.button("Undo (u)", on_click=undo).props("dense flat")
                            ui.button("Clear obj on frame", on_click=clear_here).props("dense flat")
                            ui.switch("masks (m)", value=True, on_change=lambda e: (setattr(S, "show_masks", e.value), redraw()))
                            ui.button("Propagate (p)", on_click=propagate).props("dense color=primary")
                            ui.button("Save (s)", on_click=save).props("dense")
                        img = ui.interactive_image(on_mouse=on_mouse, events=["mousedown", "mouseup"], cross="#ffffff80").mark("frame") \
                            .classes("w-full")
                        with ui.row().classes("items-center w-full no-wrap gap-2"):
                            ui.button(icon="chevron_left", on_click=lambda: goto(S.frame - 1)).props("dense flat")
                            slider = ui.slider(min=0, max=1, value=0, on_change=lambda e: (setattr(S, "frame", int(e.value)), redraw())) \
                                .classes("grow").props("label")
                            ui.button(icon="chevron_right", on_click=lambda: goto(S.frame + 1)).props("dense flat")
                        frame_info = ui.label("").classes("mono")
                        with ui.card().classes("w-full p-2 gap-1"):
                            with ui.row().classes("items-center gap-2 w-full"):
                                ui.label("Object timeline").classes("text-weight-bold")
                                timeline_hint = ui.label("").classes("text-xs text-grey-7")
                                ui.space()
                                ui.label("objects:").classes("text-xs text-grey-7")
                                ui.button("all", on_click=lambda: include_only(S.store.objects if S.store else [])) \
                                    .props("dense flat size=sm").tooltip("include every object")
                                ui.button("none", on_click=lambda: include_only([])).props("dense flat size=sm")
                                ui.button("active only", on_click=lambda: include_only([S.active] if S.active else [])) \
                                    .props("dense flat size=sm")
                                ui.button("in view", on_click=lambda: include_only(
                                    [o for o in S.store.objects if o in S.store.masks.get(S.frame, {})
                                     or S.frame in S.store.prompted_frames(o)] if S.store else [])) \
                                    .props("dense flat size=sm").tooltip("objects with a mask or prompt on this frame")
                            with ui.row().classes("items-center gap-2 w-full"):
                                ui.label("Propagate window:").classes("text-xs text-grey-7")
                                dir_toggle = ui.toggle({"fwd": "→ forward", "bwd": "← backward", "both": "↔ both"},
                                                       value=S.prop_dir,
                                                       on_change=lambda e: set_prop(prop_dir=e.value)) \
                                    .props("dense no-caps size=sm").tooltip("direction from the current frame (w)")
                                ui.number("frames", value=min(S.prop_frames, cfg.max_window - 1), min=1,
                                          max=cfg.max_window - 1, step=1, format="%d",
                                          on_change=lambda e: set_prop(prop_frames=int(e.value or 1))) \
                                    .props("dense").classes("w-24") \
                                    .tooltip(f"how far from the current frame (each way for ↔); the window is at most "
                                             f"{cfg.max_window} frames (SAM 2 holds only that window), so propagate "
                                             f"long ranges in chunks")
                                ui.switch("seed from masks here", value=S.prop_anchor,
                                          on_change=lambda e: set_prop(prop_anchor=bool(e.value))) \
                                    .props("dense").tooltip(
                                        "objects with a mask on this frame (and no prompts here) start from that mask, "
                                        "so you can propagate a stretch, check it, and continue from its last frame")
                                window_label = ui.label("").classes("text-xs text-amber-8")
                            with ui.element("div").classes("w-full").style("max-height:45vh;overflow-y:auto"):
                                timeline_img = ui.interactive_image(on_mouse=on_timeline_mouse, events=["mousedown"]) \
                                    .classes("w-full").style("image-rendering:pixelated;cursor:pointer").mark("timeline")
                            ui.label("cell brightness = mask area (vs. that object's largest) · white ticks = prompts · "
                                     "dim row = skipped by propagate · top strip = objects per frame · "
                                     "dashed band = propagate window") \
                                .classes("text-xs text-grey-7")

                        @ui.refreshable
                        def prompted():
                            if not S.store:
                                return
                            with ui.row().classes("gap-1 items-center"):
                                ui.label("prompted frames:").classes("text-xs text-grey-7")
                                for f in S.store.prompted_frames():
                                    ui.chip(str(f), on_click=lambda f=f: goto(f)).props(
                                        "dense clickable" + (" color=primary text-color=white" if f == S.frame else ""))
                        prompted()
                        ui.label(__doc__.split("\n\n", 1)[1]).classes("mono whitespace-pre text-grey-7")

                    # ---- right: objects ----
                    with ui.column().classes("w-80 shrink-0 gap-1"):
                        with ui.card().classes("w-full p-2 gap-1"):
                            ui.label("New label class").classes("text-weight-bold")
                            class_select = ui.select(list(S.classes), value=S.new_class, label="pick, or type a new class + Enter",
                                                     with_input=True, new_value_mode="add-unique", on_change=on_new_class) \
                                .props("dense").classes("w-full").mark("new_class")
                            with ui.row().classes("gap-1"):
                                ui.button("New thing (n)", on_click=lambda: new_object(THING)).props("dense") \
                                    .tooltip("a countable object: its own instance (#id)")
                                ui.button("New stuff (t)", on_click=lambda: new_object(STUFF)).props("dense outline") \
                                    .tooltip("an uncountable region of the class: no instance id; all regions of a "
                                             "stuff class are merged per frame on export")
                            kinds_hint = ui.label("").classes("text-xs text-grey-7")

                        @ui.refreshable
                        def objects_panel():
                            if not S.store:
                                return
                            n = len(S.clip)
                            for o in sorted(S.store.objects.values(), key=lambda o: o.id):
                                r, g, b = S.store.color(o.id)
                                active = o.id == S.active
                                with ui.card().classes("w-full p-1 gap-0" + (" bg-blue-1" if active else "")) \
                                        .on("click", lambda oid=o.id: select_object(oid)):
                                    with ui.row().classes("items-center gap-1 no-wrap w-full"):
                                        ui.element("div").style(f"width:14px;height:14px;border-radius:3px;"
                                                                f"background:rgb({r},{g},{b})")
                                        if S.store.is_stuff(o.id):
                                            ui.badge("stuff", color="grey-7").tooltip(
                                                f"region {o.id} of a stuff class (no instance on export)")
                                        else:
                                            ui.label(f"#{o.id}").classes("text-weight-bold")
                                        ui.select(list(S.store.categories), value=o.category, with_input=True,
                                                  new_value_mode="add-unique",
                                                  on_change=lambda e, o=o: set_object_class(o, e.value)) \
                                            .props("dense borderless").classes("w-28")
                                        ui.label(f"{S.store.coverage(o.id)}/{n}").classes("text-xs text-grey-7") \
                                            .tooltip("frames with a mask")
                                        ui.space()
                                        ui.checkbox(value=o.id not in S.excluded,
                                                    on_change=lambda e, oid=o.id: set_included([oid], e.value)) \
                                            .props("dense size=xs").tooltip("include in propagation (i)")
                                        ui.button(icon="delete", on_click=lambda oid=o.id: delete_object(oid)) \
                                            .props("dense flat size=sm")
                                    ui.input(placeholder="tag (open-set name / notes)", value=o.tag,
                                             on_change=lambda e, o=o: (setattr(o, "tag", e.value), setattr(S.store, "dirty", True))) \
                                        .props("dense").classes("w-full")
                        with ui.scroll_area().classes("w-full h-[70vh]"):
                            objects_panel()
            with ui.tab_panel("Costmap").classes("p-0"):
                cmap = costmap_tab.build(S, cfg, costmap_tab.Hooks(job=job, goto=goto, after_seed=after_seed,
                                                                           notify_err=notify_err))

        ui.timer(1.0, lambda: update_timeline() if S.busy == "propagating" else None)
        refresh_classes()
        show_source()
        show_view("main" if S.view == "main" else "landing")

    @app.on_shutdown
    def _save_on_exit():
        if S and S.store and S.store.needs_full_save:
            S.store.save(S.tracker.model_id if S.tracker else "")

    async def _autosave_loop():
        """Server-side checkpoint loop (keeps going with no browser tab open): JSON only, in a worker thread."""
        while True:
            await asyncio.sleep(cfg.autosave_sec)
            st = S.store if S else None
            if st is None or not st.dirty:
                continue
            try:
                await run.io_bound(st.autosave, S.tracker.model_id if S.tracker else "")
            except Exception as e:  # never let a failed checkpoint take the app down
                print(f"[labeler] autosave failed: {type(e).__name__}: {e}", flush=True)

    if cfg.autosave_sec > 0:
        app.on_startup(lambda: asyncio.create_task(_autosave_loop()))

    return index
