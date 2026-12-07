"""Burn a clip's saved masks + labels into its video: <clip_dir>/clip.mp4 -> <clip_dir>/overlay.mp4.

    python -m labeler.overlay data/labels/<bag>/<topic>/<first>-<last>_s<stride>[_r180]
    python -m labeler.overlay <clip_dir> --prompts --alpha 0.5 --no-hud

Reads only what the labeler saved (clip.json, annotations.json, labels.json, clip.mp4), so no bag, GPU or
SAM 2 is needed. Masks come from the COCO RLEs in annotations.json, i.e. exactly what was exported: things
one per track id, stuff merged per (class, tag) and drawn under the things. Colours and label text match the
labeling app. If clip.mp4 is missing, frames/*.jpg are used instead.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np

from . import render
from .prompts import Prompt
from .store import PALETTE, STUFF, decode

OUT_NAME = "overlay.mp4"


def _fps(meta: dict) -> float:
    fr = meta["frames"]
    for key in ("stamp_ns", "log_time_ns"):
        dt = (fr[-1][key] - fr[0][key]) / 1e9 if len(fr) > 1 else 0
        if dt > 0:
            return (len(fr) - 1) / dt
    return 10.0


def _source_frames(root: Path, n: int, hw: tuple[int, int]):
    """Yield RGB frames 0..n-1 from clip.mp4 (cropped to the clip size, ffmpeg may have padded it to even
    dimensions), or from frames/*.jpg when there is no mp4."""
    h, w = hw
    mp4 = root / "clip.mp4"
    if mp4.is_file():
        cap = cv2.VideoCapture(str(mp4))
        if not cap.isOpened():
            raise RuntimeError(f"could not open {mp4}")
        try:
            for i in range(n):
                ok, bgr = cap.read()
                if not ok:
                    raise RuntimeError(f"{mp4} ended after {i} frames, clip.json lists {n}")
                yield cv2.cvtColor(bgr[:h, :w], cv2.COLOR_BGR2RGB)
        finally:
            cap.release()
    else:
        print(f"no {mp4.name}, reading frames/*.jpg")
        for i in range(n):
            bgr = cv2.imread(str(root / "frames" / f"{i:06d}.jpg"), cv2.IMREAD_COLOR)
            if bgr is None:
                raise FileNotFoundError(root / "frames" / f"{i:06d}.jpg")
            yield cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


class _Writer:
    """H.264 / yuv420p via an ffmpeg pipe (same settings as clip.mp4), else OpenCV mp4v."""

    def __init__(self, path: Path, fps: float, hw: tuple[int, int]):
        h, w = hw
        self.proc = self.vw = None
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg:
            self.proc = subprocess.Popen(
                [ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                 "-framerate", f"{fps:.6f}", "-i", "-", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                 "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
                 "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE)
        else:
            self.vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            if not self.vw.isOpened():
                raise RuntimeError("OpenCV could not open an mp4 writer; install ffmpeg")

    def write(self, rgb: np.ndarray):
        if self.proc:
            self.proc.stdin.write(np.ascontiguousarray(rgb).tobytes())
        else:
            self.vw.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

    def close(self):
        if self.proc:
            self.proc.stdin.close()
            if self.proc.wait() != 0:
                raise RuntimeError(f"ffmpeg exited with code {self.proc.returncode}")
        else:
            self.vw.release()


def _hud(img: np.ndarray, i: int, n: int, frame: dict, count: int):
    t = (frame["stamp_ns"] - frame.get("_t0", frame["stamp_ns"])) / 1e9
    src = f"bag {frame['bag_idx']}" if "bag_idx" in frame else f"video {frame.get('video_idx', '?')}"
    s = f"frame {i}/{n - 1}  {src}  t={t:7.2f}s  {count} obj"
    org = (8, img.shape[0] - 10)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)


def make_overlay(root: Path, out: Path | None = None, alpha: float = render.ALPHA, show_labels: bool = True,
                 show_prompts: bool = False, hud: bool = True) -> Path:
    root = Path(root)
    meta = json.loads((root / "clip.json").read_text())
    coco_path, labels_path = root / "annotations.json", root / "labels.json"
    if not coco_path.is_file():
        raise FileNotFoundError(f"{coco_path} (save the clip in the labeler first)")
    coco = json.loads(coco_path.read_text())
    labels = json.loads(labels_path.read_text()) if labels_path.is_file() else {}
    frames, hw = meta["frames"], tuple(meta["size_hw"])
    n = len(frames)
    t0 = frames[0]["stamp_ns"]

    cats = {c["id"]: c for c in coco["categories"]}
    objects = {int(o["id"]): o for o in labels.get("objects", [])}
    kinds = labels.get("category_kinds", {})
    cat_index = {name: i for i, name in enumerate(labels.get("categories", [c["name"] for c in coco["categories"]]))}

    def stuff_color(cat_name: str, cat_id: int):  # same rule as LabelStore.color
        i = cat_index.get(cat_name, cat_id - 1)
        return PALETTE[-1 - i % len(PALETTE)]

    # Per frame: {key: annotation}; things keyed by track id (> 0), stuff by a negative key per (class, tag).
    stuff_keys: dict[tuple[int, str], int] = {}
    per_frame: dict[int, dict[int, dict]] = {}
    colors: dict[int, tuple] = {}
    names: dict[int, str] = {}
    for a in coco["annotations"]:
        cat = cats[a["category_id"]]
        tag = a.get("tag") or ""
        if a.get("track_id") is not None:
            key = int(a["track_id"])
            colors[key] = PALETTE[(key - 1) % len(PALETTE)]
            names[key] = f"#{key} {cat['name']}" + (f":{tag}" if tag else "")
        else:
            key = stuff_keys.setdefault((cat["id"], tag), -1 - len(stuff_keys))
            colors[key] = stuff_color(cat["name"], cat["id"])
            names[key] = cat["name"] + (f":{tag}" if tag else "")
        per_frame.setdefault(a["image_id"], {})[key] = a["segmentation"]

    prompts_by_frame: dict[int, list[Prompt]] = {}
    if show_prompts:
        for p in labels.get("prompts", []):
            p = Prompt.from_dict(p)
            o = objects.get(p.obj_id)
            if o is None:
                continue
            if kinds.get(o["category"]) == STUFF:  # prompt colour = its stuff class colour
                colors.setdefault(p.obj_id, stuff_color(o["category"], cat_index.get(o["category"], 0) + 1))
            prompts_by_frame.setdefault(p.frame, []).append(p)

    out = Path(out) if out else root / OUT_NAME
    tmp = out.with_suffix(".tmp.mp4")
    fps = _fps(meta)
    print(f"{root}: {n} frames @ {fps:.2f} fps, {len(coco['annotations'])} annotations -> {out}")
    old_alpha = render.ALPHA
    render.ALPHA = alpha
    writer = _Writer(tmp, fps, hw)
    try:
        for i, rgb in enumerate(_source_frames(root, n, hw)):
            rles = per_frame.get(frames[i]["clip_idx"], {})
            # stuff first so things are drawn on top, matching semantic/*.png
            masks = {k: decode(rles[k]) for k in sorted(rles, key=lambda k: (k > 0, k))}
            img = render.overlay(rgb, masks, colors, names if show_labels else {k: "" for k in masks},
                                 prompts_by_frame.get(i, []), active=None)
            if hud:
                _hud(img, i, n, {**frames[i], "_t0": t0}, len(masks))
            writer.write(img)
            if (i + 1) % 50 == 0 or i + 1 == n:
                print(f"  {i + 1}/{n}", end="\r", flush=True)
        print()
    except BaseException:
        try:
            writer.close()
        finally:
            tmp.unlink(missing_ok=True)
        raise
    finally:
        render.ALPHA = old_alpha
    writer.close()
    tmp.replace(out)
    return out


def main():
    ap = argparse.ArgumentParser(prog="python -m labeler.overlay",
                                 description="Render saved masks/annotations over a clip's clip.mp4 -> overlay.mp4")
    ap.add_argument("clip_dirs", nargs="+", type=Path, help="clip dir(s) containing clip.json + annotations.json")
    ap.add_argument("-o", "--out", type=Path, default=None, help=f"output path (default <clip_dir>/{OUT_NAME}; "
                                                                 "only with one clip dir)")
    ap.add_argument("--alpha", type=float, default=render.ALPHA, help=f"mask opacity (default {render.ALPHA})")
    ap.add_argument("--prompts", action="store_true", help="also draw the saved click / box prompts")
    ap.add_argument("--no-labels", action="store_true", help="don't draw class / track-id text")
    ap.add_argument("--no-hud", action="store_true", help="don't draw the frame / time line")
    a = ap.parse_args()
    if a.out and len(a.clip_dirs) > 1:
        ap.error("--out only works with a single clip dir")
    for d in a.clip_dirs:
        make_overlay(d, a.out, alpha=a.alpha, show_labels=not a.no_labels, show_prompts=a.prompts,
                     hud=not a.no_hud)


if __name__ == "__main__":
    main()
