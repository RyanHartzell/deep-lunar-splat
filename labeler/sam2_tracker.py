"""SAM 2.1 video tracking through transformers' Sam2VideoModel, driven by a list of `Prompt`s.

The transformers session only keeps a prompt as a conditioning frame when that frame has not been
tracked yet; a click on an already-propagated frame is stored as an ordinary tracked output and is
overwritten on the next propagation. So this wrapper treats the label store's prompts as the source
of truth and rebuilds tracking from them each time:
  * `preview(frame)`   reset tracking, add only that frame's prompts, run one frame (fast, interactive)
  * `propagate()`      reset tracking, add every prompted frame as a conditioning frame (ascending),
                       then propagate forward from the first prompted frame and backward to frame 0.
Reset keeps the session's cached frames (the expensive preprocessing), so both are cheap to repeat.
"""

from __future__ import annotations

import contextlib
import threading
from collections import defaultdict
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
    def set_video(self, frames: Iterable[np.ndarray], progress: Callable[[float], None] | None = None):
        """Load RGB frames into a new session. Frames are stored on CPU (12 MB each at 1024x1024 fp32);
        per-frame tracking state also lives on CPU so long clips don't exhaust an 8 GB GPU."""
        with self.lock:
            frames = [Image.fromarray(f) for f in frames]
            if progress:
                progress(0.5)
            self.hw = (frames[0].height, frames[0].width)
            self.session = self.proc.init_video_session(
                video=frames, inference_device=DEVICE, inference_state_device="cpu",
                processing_device="cpu", video_storage_device="cpu", dtype=torch.float32)
            if progress:
                progress(1.0)

    @property
    def num_frames(self) -> int:
        return self.session.num_frames if self.session is not None else 0

    def _require_session(self):
        if self.session is None:
            raise RuntimeError("no video loaded in the SAM 2 session")

    def _add_frame_prompts(self, frame: int, prompts: list[Prompt]) -> list[int]:
        """Register every object's prompts for one frame, then mark them all as new inputs."""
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
            self.proc.add_inputs_to_inference_session(inference_session=self.session, frame_idx=frame,
                                                      obj_ids=oid, **kw)
            added.append(oid)
        self.session.obj_with_new_inputs = list(added)  # each add call overwrites this; restore all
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
        with self.lock:
            self.session.reset_tracking_data()
            if not self._add_frame_prompts(frame, prompts):
                return {}
            with self._amp():
                out = self.model(inference_session=self.session, frame_idx=frame)
            return self._to_masks(out)

    @torch.inference_mode()
    def propagate(self, prompts: list[Prompt], frame_range: tuple[int, int] | None = None,
                  cancel: Callable[[], bool] = lambda: False) -> Iterator[tuple[int, dict[int, np.ndarray]]]:
        """Yield (frame, {obj_id: mask}) over the clip (or `frame_range`, inclusive), conditioned on
        every prompted frame. Forward from the first prompted frame, then backward from it."""
        self._require_session()
        n = self.num_frames
        lo, hi = frame_range or (0, n - 1)
        by_frame: dict[int, list[Prompt]] = defaultdict(list)
        for p in prompts:
            by_frame[p.frame].append(p)
        if not by_frame:
            return
        with self.lock:
            self.session.reset_tracking_data()
            for f in sorted(by_frame):
                if self._add_frame_prompts(f, by_frame[f]):
                    with self._amp():
                        self.model(inference_session=self.session, frame_idx=f)
            start = max(lo, min(by_frame))
            fwd = self.model.propagate_in_video_iterator(inference_session=self.session, start_frame_idx=start,
                                                         max_frame_num_to_track=hi - start)
            for out in self._steps(fwd):
                yield out.frame_idx, self._to_masks(out)
                if cancel():
                    return
            if start > lo:
                bwd = self.model.propagate_in_video_iterator(inference_session=self.session, start_frame_idx=start,
                                                             max_frame_num_to_track=start - lo, reverse=True)
                for out in self._steps(bwd):
                    if out.frame_idx != start:
                        yield out.frame_idx, self._to_masks(out)
                    if cancel():
                        return
