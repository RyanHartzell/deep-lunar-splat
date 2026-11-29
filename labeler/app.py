"""NiceGUI front end: pick a bag + image topic, extract a clip, click / box objects, SAM 2 propagates.

Mouse on the frame:  click = positive point, shift+click (or "- point" mode) = negative point,
                     drag = box.  Prompts go to the active object.
Only the selected object's prompts are drawn; every object's mask is.
Keys:  a/d or arrows  prev/next frame (shift = 10)     n  new thing   t  new stuff (current class)
       u  undo last prompt (active object, this frame)  p  propagate   s  save        m  toggle masks
"""

from __future__ import annotations

import asyncio
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from nicegui import app, run, ui

from . import bag as bagio
from . import render
from .clip import Clip, extract_clip, list_clips, write_mp4
from .prompts import PROMPT_SOURCES, Prompt
from .sam2_tracker import MODELS, Sam2Tracker
from .store import STUFF, THING, UNKNOWN, LabelStore

RAM_PER_FRAME_MB = 12  # SAM 2 session keeps each frame as 3x1024x1024 fp32 on CPU


@dataclass
class Config:
    bag_root: Path
    labels_root: Path
    categories: list[str]
    model: str = "base-plus"
    bf16: bool = True
    rotate_180: bool = True       # camera mounted upside down: rotate frames on extraction
    gt_bags: Path | None = None   # for ProjectedGTPromptSource (stub)
    urdf: Path | None = None


@dataclass
class State:
    cfg: Config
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
    S = State(cfg, new_class=cfg.categories[0],
              classes=list(cfg.categories) + ([UNKNOWN] if UNKNOWN not in cfg.categories else []))

    def index():
        ui.add_css(".mono{font-family:ui-monospace,monospace;font-size:12px}"
                   ".nicegui-interactive-image img{-webkit-user-drag:none;user-select:none}")
        mouse = {"down": None}

        # ---------------- helpers ----------------
        def notify_err(e: Exception):
            ui.notify(f"{type(e).__name__}: {e}", type="negative", multi_line=True, timeout=8000)

        async def job(label: str, fn, *args):
            """Run fn in a worker thread with the progress bar; one job at a time."""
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
                return
            st = S.store
            colors = {oid: st.color(oid) for oid in st.objects}
            active_prompts = st.prompts_on(S.frame, S.active) if S.active is not None else []
            rgb = render.overlay(S.rgb(S.frame), st.get_masks(S.frame), colors, labels_by_id(),
                                 active_prompts, S.active, S.show_masks)
            img.set_source(render.to_data_url(rgb))
            f = S.clip.frames[S.frame]
            frame_info.set_text(f"frame {S.frame}/{len(S.clip) - 1}   bag idx {f['bag_idx']}   "
                                f"stamp {f['stamp_ns'] / 1e9:.3f}s   {f['frame_id']}   "
                                f"objects here {len(st.masks.get(S.frame, {}))}")
            prompted.refresh()

        def goto(i: int):
            if not S.clip:
                return
            S.frame = int(np.clip(i, 0, len(S.clip) - 1))
            if slider.value != S.frame:
                slider.value = S.frame  # triggers on_change -> redraw
            else:
                redraw()

        # ---------------- bag / clip ----------------
        def bag_options():
            return {str(p): str(p.relative_to(cfg.bag_root)) if p.is_relative_to(cfg.bag_root) else str(p)
                    for p in bagio.find_bags(cfg.bag_root)}

        async def open_bag():
            path = Path(bag_path.value or bag_select.value or "").expanduser()
            if not path.exists():
                ui.notify(f"not found: {path}", type="warning")
                return
            res = await job("reading bag", bagio.list_topics, path)
            if res is None:
                return
            S.bag, (S.image_topics, S.info_topics) = path, res
            topic_select.set_options({t.topic: f"{t.topic}  [{t.msgtype.split('/')[-1]}, {t.count}]"
                                      for t in S.image_topics})
            info_select.set_options({"": "(none)"} | {t.topic: t.topic for t in S.info_topics})
            info_select.value = S.info_topics[0].topic if S.info_topics else ""
            if not S.image_topics:
                ui.notify("no sensor_msgs Image / CompressedImage topics in this bag", type="warning")
            else:
                topic_select.value = S.image_topics[0].topic

        async def on_topic(e):
            if not e.value or not S.bag:
                return
            times = await job("indexing topic", bagio.index_topic, S.bag, e.value)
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

        async def do_extract():
            if S.topic is None:
                ui.notify("open a bag and pick an image topic first", type="warning")
                return
            a, b, s = int(rng.value["min"]), int(rng.value["max"]), max(int(stride.value or 1), 1)
            clip = await job("extracting frames + mp4", extract_clip, cfg.labels_root, S.bag, S.topic, a, b, s,
                             info_select.value or None, set_progress, bool(rotate_sw.value))
            if clip:
                open_clip(clip)

        def open_clip(clip: Clip):
            if S.store and S.store.dirty:
                S.store.save(S.tracker.model_id if S.tracker else "")
            S.clip, S._cache = clip, OrderedDict()
            S.store = LabelStore(clip, cfg.categories)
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
            ui.notify(f"opened {clip.root.relative_to(cfg.labels_root)}: {len(clip)} frames, "
                      f"{len(S.store.objects)} objects")

        def clip_options():
            return {str(p): str(p.relative_to(cfg.labels_root)) for p in list_clips(cfg.labels_root)}

        def on_clip_select(e):
            if e.value and (not S.clip or str(S.clip.root) != e.value):
                open_clip(Clip.open(Path(e.value)))

        async def do_write_mp4():
            if not S.clip:
                ui.notify("open a clip first", type="warning")
                return
            p = await job("writing mp4", write_mp4, S.clip)
            if p:
                ui.notify(f"wrote {p.relative_to(cfg.labels_root)}", type="positive")

        # ---------------- model ----------------
        def _ensure_tracker(model_key: str):
            if S.tracker is None or S.tracker.model_id != MODELS.get(model_key, model_key):
                S.tracker, S.session_clip = None, None
                set_progress(0.1)
                S.tracker = Sam2Tracker(model_key, bf16=cfg.bf16)
            if S.session_clip != S.clip.root:
                S.tracker.set_video((S.clip.load_rgb(i) for i in range(len(S.clip))), set_progress)
                S.session_clip = S.clip.root

        async def ensure_tracker() -> bool:
            if not S.clip:
                ui.notify("open a clip first", type="warning")
                return False
            if S.tracker and S.session_clip == S.clip.root and S.tracker.model_id == MODELS.get(model_select.value):
                return True
            await job(f"loading SAM 2.1 {model_select.value} + clip", _ensure_tracker, model_select.value)
            ok = S.tracker is not None and S.session_clip == S.clip.root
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
            S.active = next(iter(S.store.objects), None)
            objects_panel.refresh()
            redraw()

        async def preview_after_edit():
            """Re-run SAM 2 on this frame for every object prompted here (no tracking memory)."""
            if not await ensure_tracker():
                return
            here = S.store.prompts_on(S.frame)
            prompted_ids = {p.obj_id for p in here}
            touched = prompted_ids | ({S.active} if S.active else set())
            masks = await job("segmenting", S.tracker.preview, S.frame, here)
            if masks is None:
                return
            S.store.set_masks(S.frame, {oid: masks.get(oid, np.zeros(S.clip.size_hw, bool)) for oid in touched},
                              replace=False)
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

        # ---------------- propagation / sources / save ----------------
        def _propagate(prompts):
            n = len(S.clip)
            done = 0
            for f, masks in S.tracker.propagate(prompts, cancel=lambda: S.cancel):
                S.store.set_masks(f, masks, replace=True)
                done += 1
                S.progress = done / n
            S.store.save(S.tracker.model_id)
            return done

        async def propagate():
            if not S.store or not S.store.prompts:
                ui.notify("add prompts first", type="warning")
                return
            if not await ensure_tracker():
                return
            prompts = [p for p in S.store.prompts if p.obj_id in S.store.objects]
            done = await job("propagating", _propagate, prompts)
            if done is not None:
                ui.notify(f"propagated {done} frames ({'cancelled, ' if S.cancel else ''}saved)",
                          type="positive" if not S.cancel else "warning")
            objects_panel.refresh()
            redraw()

        async def save():
            if not S.store:
                return
            p = await job("saving", S.store.save, S.tracker.model_id if S.tracker else "")
            if p:
                ui.notify(f"saved {p.relative_to(cfg.labels_root)} + masks/*.png", type="positive")

        async def run_source(name: str):
            if not S.clip:
                ui.notify("open a clip first", type="warning")
                return
            try:
                source = PROMPT_SOURCES[name](gt_bag_dir=cfg.gt_bags, urdf_path=cfg.urdf)
                seeds = await run.io_bound(source.seed, S.clip)
            except NotImplementedError as e:
                ui.notify(str(e), type="info", multi_line=True, timeout=10000)
                return
            except Exception as e:
                notify_err(e)
                return
            ids = S.store.add_seeds(seeds)
            ui.notify(f"{name}: {len(ids)} objects seeded; Propagate to track them", type="positive")
            objects_panel.refresh()
            redraw()

        # ---------------- keyboard ----------------
        async def on_key(e):
            if not e.action.keydown or not S.clip:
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

        # ---------------- layout ----------------
        ui.keyboard(on_key=on_key)
        with ui.header().classes("items-center py-1 bg-grey-9"):
            ui.label("Rosbag SAM 2 labeler").classes("text-lg")
            ui.space()
            ui.label().bind_text_from(S, "busy").classes("text-amber-4")
            ui.button("Cancel", on_click=lambda: setattr(S, "cancel", True)).props("flat dense color=amber") \
                .bind_visibility_from(S, "busy", backward=lambda b: b == "propagating")
        progress = ui.linear_progress(show_value=False).props("instant-feedback").classes("w-full")
        progress.bind_value_from(S, "progress").bind_visibility_from(S, "busy", backward=bool)

        with ui.row().classes("w-full no-wrap items-start gap-3 p-2"):
            # ---- left: source + clip + model ----
            with ui.column().classes("w-80 shrink-0 gap-1"):
                with ui.card().classes("w-full p-2 gap-1"):
                    ui.label("Bag").classes("text-weight-bold")
                    bag_select = ui.select(bag_options(), label=f"bags under {cfg.bag_root}").classes("w-full")
                    bag_path = ui.input("…or path to bag dir / .mcap / .db3").classes("w-full").mark("bag_path")
                    with ui.row().classes("gap-1"):
                        ui.button("Open bag", on_click=open_bag).props("dense")
                        ui.button(icon="refresh", on_click=lambda: bag_select.set_options(bag_options())) \
                            .props("dense flat").tooltip("rescan bag root")
                    topic_select = ui.select({}, label="image topic", on_change=on_topic).classes("w-full").mark("topic")
                    info_select = ui.select({"": "(none)"}, value="", label="camera_info topic (saved with clip)") \
                        .classes("w-full")
                    ui.label("message range (topic indices)").classes("text-xs text-grey-7")
                    rng = ui.range(min=0, max=1, value={"min": 0, "max": 1},
                                   on_change=lambda: update_clip_estimate()).props("label")
                    with ui.row().classes("items-center gap-2"):
                        stride = ui.number("stride", value=1, min=1, step=1, on_change=lambda: update_clip_estimate()) \
                            .classes("w-24")
                        rotate_sw = ui.switch("rotate 180°", value=cfg.rotate_180) \
                            .tooltip("camera mounted upside down: frames are rotated when extracted")
                    clip_est = ui.label("").classes("text-sm text-grey-8")
                    ui.button("Extract clip", on_click=do_extract).props("dense color=primary")
                with ui.card().classes("w-full p-2 gap-1"):
                    ui.label("Clips").classes("text-weight-bold")
                    clip_select = ui.select(clip_options(), label=f"extracted under {cfg.labels_root}",
                                            on_change=on_clip_select).classes("w-full")
                    ui.button("Write MP4", on_click=do_write_mp4).props("dense flat") \
                        .tooltip("(re)write clip.mp4 in the clip dir (done automatically on extraction)")
                with ui.card().classes("w-full p-2 gap-1"):
                    ui.label("SAM 2.1").classes("text-weight-bold")
                    model_select = ui.select(list(MODELS), value=cfg.model, label="checkpoint").classes("w-full").mark("model")
                    model_status = ui.label("not loaded").classes("mono")
                    ui.button("Load model + clip", on_click=ensure_tracker).props("dense")
                with ui.card().classes("w-full p-2 gap-1"):
                    ui.label("Prompt sources").classes("text-weight-bold")
                    for name in PROMPT_SOURCES:
                        ui.button(f"Seed from {name}", on_click=lambda n=name: run_source(n)) \
                            .props("dense flat").tooltip("stub: projects GT rock/crater tops via TF + camera_info")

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
                                ui.button(icon="delete", on_click=lambda oid=o.id: delete_object(oid)) \
                                    .props("dense flat size=sm")
                            ui.input(placeholder="tag (open-set name / notes)", value=o.tag,
                                     on_change=lambda e, o=o: (setattr(o, "tag", e.value), setattr(S.store, "dirty", True))) \
                                .props("dense").classes("w-full")
                with ui.scroll_area().classes("w-full h-[70vh]"):
                    objects_panel()

        refresh_classes()
        redraw()

    @app.on_shutdown
    def _save_on_exit():
        if S and S.store and S.store.dirty:
            S.store.save(S.tracker.model_id if S.tracker else "")

    return index
