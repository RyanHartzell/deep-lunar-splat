"""SAM 2.1 video tracking through transformers' Sam2VideoModel, driven by a list of `Prompt`s.

The transformers session only keeps a prompt as a conditioning frame when that frame has not been
tracked yet; a click on an already-propagated frame is stored as an ordinary tracked output and is
overwritten on the next propagation. So this wrapper treats the label store's prompts as the source
of truth and rebuilds tracking from them each time:
  * `preview(frame)`   reset tracking, add only that frame's prompts, run one frame (fast, interactive)
  * `propagate()`      over a frame window [lo, hi]: one tracking session per object, each conditioned
                       on that object's prompted frames inside the window and/or a mask it already has
                       (an "anchor", e.g. the accepted mask on the frame propagation starts from); every
                       object is tracked forward from its first conditioning frame to hi, then backward
                       from it to lo.
The per-object sessions share the base session's preprocessed frames and its vision-feature cache, and
are stepped frame by frame in lockstep, so the image encoder still runs once per frame no matter how many
objects are visible there. (Objects are
independent in SAM 2: the joint session also runs each object separately and only batches memory encoding.)
"""

from __future__ import annotations

import contextlib
import gc
import threading
from collections import defaultdict
from dataclasses import dataclass
from typing import Callable, Iterable, Iterator

import numpy as np
import torch
from PIL import Image

from .prompts import Prompt

MODELS = {
    "tiny": "facebook/sam2.1-hiera-tiny",
    "small": "facebook/sam2.1-hiera-small",
    "base-plus": "facebook/sam2.1-hiera-base-plus",
    "large": "facebook/sam2.1-hiera-large",
}
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

FRAME_BYTES = 3 * 1024 * 1024 * 4          # one preprocessed frame in the session (1024x1024 fp32)
FEATURE_BYTES = 2 * 2 ** 20                # per-frame tracking memory (mask memory + outputs) per object, roughly


def _check_ram(n_frames: int, headroom_gb: float = 1.5):
    """Refuse a clip whose frames + feature cache can't fit in the RAM available now (swapping freezes the UI)."""
    try:
        avail = next(int(l.split()[1]) * 1024 for l in open("/proc/meminfo") if l.startswith("MemAvailable"))
    except (OSError, StopIteration):
        return
    need = n_frames * (FRAME_BYTES + FEATURE_BYTES) + headroom_gb * 2 ** 30
    if need > avail:
        raise MemoryError(f"{n_frames} frames need ~{need / 2**30:.1f} GB for the SAM 2 session, only "
                          f"{avail / 2**30:.1f} GB available: extract with a larger stride / shorter range")


class Sam2Tracker:
    def __init__(self, model_key: str = "base-plus", bf16: bool = True):
        from transformers import Sam2VideoModel, Sam2VideoProcessor

        self.model_id = MODELS.get(model_key, model_key)
        model, info = Sam2VideoModel.from_pretrained(self.model_id, dtype=torch.float32, output_loading_info=True)
        if info.get("missing_keys"):
            raise RuntimeError(f"{self.model_id} is missing {len(info['missing_keys'])} parameters")
        self.model = model.to(DEVICE).eval()
        self.proc = Sam2VideoProcessor.from_pretrained(self.model_id)
        self.session = None
        self.hw: tuple[int, int] | None = None
        self.lo, self.hi = 0, -1                 # clip frames [lo, hi] held by the session (a window, not the clip)
        self.lock = threading.Lock()  # one GPU job at a time
        # bf16 autocast: ~3x faster on an RTX 4070 laptop with the same masks (synthetic clip: mean IoU
        # 0.9566 vs 0.9567 fp32). Weights stay fp32. Entered per step because autocast is thread-local.
        self.bf16 = bf16 and DEVICE == "cuda"

    def _amp(self):
        return torch.autocast("cuda", dtype=torch.bfloat16) if self.bf16 else contextlib.nullcontext()

    def _steps(self, it: Iterator):
        it = iter(it)
        while True:
            with self._amp():
                out = next(it, None)
            if out is None:
                return
            yield out

    # ---- session ----
    def set_video(self, frames: Iterable[np.ndarray], progress: Callable[[float], None] | None = None,
                  n_frames: int | None = None, batch: int = 8, first: int = 0):
        """Load RGB frames into a new session; `first` is the clip index of the first one (the session holds a
        window of the clip: every method takes / returns clip indices and maps them to the window). Frames are stored on CPU (12 MB each at 1024x1024 fp32);
        per-frame tracking state also lives on CPU so long clips don't exhaust an 8 GB GPU.

        Frames are preprocessed `batch` at a time and appended to the session: the processor's peak is ~32 MB per
        frame it is given (full-resolution float copies before the resize), so one call on a whole 1080p clip
        needed ~7 GB on top of the stored frames and pushed a 16 GB machine into swap."""
        with self.lock:
            # the previous clip's frames + feature cache would otherwise stay alive until the new session is built
            self.session, self.hw, self.lo, self.hi = None, None, 0, -1
            gc.collect()
            if DEVICE == "cuda":
                torch.cuda.empty_cache()
            if n_frames:
                _check_ram(n_frames)
            session = self.proc.init_video_session(
                video=None, inference_device=DEVICE, inference_state_device="cpu",
                processing_device="cpu", video_storage_device="cpu", dtype=torch.float32)
            buf, done = [], 0

            def flush():
                nonlocal done
                out = self.proc.video_processor(videos=[Image.fromarray(f) for f in buf], device="cpu",
                                                return_tensors="pt")
                for px in out.pixel_values_videos[0]:
                    session.add_new_frame(px)
                done += len(buf)
                buf.clear()
                if progress:
                    progress(0.5 + 0.5 * done / n_frames if n_frames else 0.75)

            for f in frames:
                if self.hw is None:
                    self.hw = f.shape[:2]
                buf.append(f)
                if len(buf) == batch:
                    flush()
            if buf:
                flush()
            if not done:
                raise ValueError("no frames to load")
            session.video_height, session.video_width = self.hw
            self.session, self.lo, self.hi = session, int(first), int(first) + done - 1
            if progress:
                progress(1.0)

    @property
    def num_frames(self) -> int:
        return self.session.num_frames if self.session is not None else 0

    def covers(self, lo: int, hi: int) -> bool:
        """The session holds clip frames lo..hi."""
        return self.session is not None and self.lo <= lo and hi <= self.hi

    def _require_session(self):
        if self.session is None:
            raise RuntimeError("no video loaded in the SAM 2 session")

    def _object_session(self):
        """An empty tracking session that shares the base session's frames and vision-feature cache."""
        from transformers import Sam2VideoInferenceSession

        b = self.session
        s = Sam2VideoInferenceSession(video_height=b.video_height, video_width=b.video_width,
                                      inference_device=b.inference_device,
                                      inference_state_device=b.inference_state_device,
                                      video_storage_device=b.video_storage_device, dtype=b.dtype)
        s.processed_frames = b.processed_frames  # same dict: no copy of the clip
        s.cache = b.cache                        # frame f is encoded once for every object stepped on f
        return s

    def _add_frame_prompts(self, frame: int, prompts: list[Prompt], session=None) -> list[int]:
        """Register every object's prompts for one frame, then mark them all as new inputs."""
        session = session or self.session
        by_obj: dict[int, list[Prompt]] = defaultdict(list)
        for p in prompts:
            by_obj[p.obj_id].append(p)
        added = []
        for oid, ps in sorted(by_obj.items()):
            boxes = [p for p in ps if p.kind == "box"]
            pts = [p for p in ps if p.kind == "point"]
            kw = {}
            if boxes:
                kw["input_boxes"] = [[boxes[-1].xy]]
            if pts:
                kw["input_points"] = [[[p.xy for p in pts]]]
                kw["input_labels"] = [[[1 if p.positive else 0 for p in pts]]]
            if not kw:
                continue
            self.proc.add_inputs_to_inference_session(inference_session=session, frame_idx=frame,
                                                      obj_ids=oid, **kw)
            added.append(oid)
        session.obj_with_new_inputs = list(added)  # each add call overwrites this; restore all
        return added

    def _to_masks(self, out) -> dict[int, np.ndarray]:
        m = self.proc.post_process_masks([out.pred_masks.float()], original_sizes=[list(self.hw)], binarize=True)[0]
        m = m[:, 0].cpu().numpy() > 0.5
        return {int(o): mk for o, mk in zip(out.object_ids, m)}

    # ---- inference ----
    @torch.inference_mode()
    def preview(self, frame: int, prompts: list[Prompt]) -> dict[int, np.ndarray]:
        """Masks on `frame` from that frame's prompts alone (no tracking memory)."""
        self._require_session()
        prompts = [p for p in prompts if p.frame == frame]
        if not prompts:
            return {}
        if not self.covers(frame, frame):
            raise RuntimeError(f"frame {frame} isn't in the loaded SAM 2 window {self.lo}–{self.hi}")
        with self.lock:
            self.session.reset_tracking_data()
            if not self._add_frame_prompts(frame - self.lo, prompts):
                return {}
            with self._amp():
                out = self.model(inference_session=self.session, frame_idx=frame - self.lo)
            return self._to_masks(out)

    @staticmethod
    def plan(prompts: list[Prompt], window: tuple[int, int],
             anchors: dict[int, tuple[int, np.ndarray]] | None = None) -> dict[int, tuple[int, int, int]]:
        """{obj_id: (lo, start, hi)} for every object with a prompt inside `window` (inclusive) or an anchor
        mask there: it is tracked over the window, forward from its first conditioning frame `start` and
        backward from it. Prompts outside the window are ignored."""
        lo, hi = int(window[0]), int(window[1])
        frames: dict[int, list[int]] = defaultdict(list)
        for p in prompts:
            if lo <= p.frame <= hi:
                frames[p.obj_id].append(p.frame)
        for oid, (f, _) in (anchors or {}).items():
            if lo <= f <= hi:
                frames[oid].append(f)
        return {oid: (lo, min(fs), hi) for oid, fs in frames.items()}

    @torch.inference_mode()
    def propagate(self, prompts: list[Prompt], window: tuple[int, int] | None = None,
                  anchors: dict[int, tuple[int, np.ndarray]] | None = None,
                  cancel: Callable[[], bool] = lambda: False) -> Iterator[tuple[int, dict[int, np.ndarray]]]:
        """Yield (frame, {obj_id: mask}) over `window` (inclusive, default the whole clip) for every object with
        prompts inside it or an anchor ({obj_id: (frame, bool mask)}: a mask used as a conditioning frame, unless
        the object also has prompts on that frame, which win). A frame is yielded once per sweep with the objects
        stepped on it: the forward sweep first (ascending), then the backward sweep (descending, frames before
        each object's first conditioning frame only)."""
        self._require_session()
        window = window or (self.lo, self.hi)
        lo, hi = max(self.lo, int(window[0])), min(self.hi, int(window[1]))
        L = self.lo                              # clip index -> session index: f - L
        prompts = [p for p in prompts if lo <= p.frame <= hi]
        anchors = {oid: a for oid, a in (anchors or {}).items() if lo <= a[0] <= hi}
        by_obj: dict[int, list[Prompt]] = defaultdict(list)
        for p in prompts:
            by_obj[p.obj_id].append(p)
        plan = self.plan(prompts, (lo, hi), anchors)
        if not plan:
            return
        with self.lock:
            tracks = []
            for oid in sorted(plan):
                sess = self._object_session()
                by_frame: dict[int, list[Prompt]] = defaultdict(list)
                for p in by_obj[oid]:
                    by_frame[p.frame - L].append(p)
                cond = set(by_frame)
                if oid in anchors and anchors[oid][0] - L not in by_frame:
                    cond.add(anchors[oid][0] - L)
                for f in sorted(cond):  # every prompted / anchored frame becomes a conditioning frame
                    if f in by_frame:
                        added = self._add_frame_prompts(f, by_frame[f], sess)
                    else:
                        self.proc.add_inputs_to_inference_session(inference_session=sess, frame_idx=f, obj_ids=[oid],
                                                                  input_masks=[np.asarray(anchors[oid][1], bool)])
                        added = [oid]
                    if added:
                        with self._amp():
                            self.model(inference_session=sess, frame_idx=f)
                if sess.get_obj_num():
                    tracks.append(_Track(oid, sess, *(x - L for x in plan[oid])))
            if not tracks:
                return

            def step(f: int, active: list[_Track], reverse: bool) -> dict[int, np.ndarray]:
                masks = {}
                for t in active:
                    with self._amp():
                        out = self.model(inference_session=t.session, frame_idx=f, reverse=reverse)
                    masks.update(self._to_masks(out))
                return masks

            for f in range(min(t.start for t in tracks), max(t.hi for t in tracks) + 1):
                active = [t for t in tracks if t.start <= f <= t.hi]
                if active:
                    yield f + L, step(f, active, False)
                if cancel():
                    return
            for f in range(max(t.start for t in tracks) - 1, min(t.lo for t in tracks) - 1, -1):
                active = [t for t in tracks if t.lo <= f < t.start]
                if active:
                    yield f + L, step(f, active, True)
                if cancel():
                    return


@dataclass
class _Track:
    obj_id: int
    session: object
    lo: int       # tracked over [lo, hi]
    start: int    # first conditioning frame: forward from here to hi, backward from here to lo
    hi: int
