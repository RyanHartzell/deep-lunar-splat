"""A clip: a contiguous, optionally strided run of frames pulled from one image topic of one bag.

On disk (everything the later embedding / vocab pipeline needs, no bag access required):

    <labels_root>/<bag>/<topic_slug>/<first>-<last>_s<stride>/
        clip.json            bag path, topic, camera_info, image rotation, per-frame bag index + header stamp + frame_id
        frames/000000.jpg    decoded RGB frames, named by clip index (already rotated, see below)
        clip.mp4             the same frames as an H.264 video, for viewing / sharing
        labels.json          objects (track id -> class / open-set tag) and the prompts that produced them
        annotations.json     COCO: one image per frame, one RLE annotation per (frame, object)
        masks/000000.png     uint16 instance-id map per frame (0 = background, things only), convenience view
        semantic/000000.png  uint16 category-id map per frame (0 = background, things + stuff)

Rotation: with `rotate_180` (the default, our camera is mounted upside down) every decoded frame is rotated
180 degrees before it is written, so all pixel coordinates in this dir (prompts, masks, COCO) are in the
upright image. clip.json keeps the *raw* camera_info; raw pixel (u, v) = (W-1-u', H-1-v') for upright (u', v'),
see `prompts.rotate_uv_180`.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from . import bag as bagio

FRAME_EXT = ".jpg"
JPEG_QUALITY = 95
MP4_NAME = "clip.mp4"


def topic_slug(topic: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", topic).strip("_") or "root"


def clip_dir(labels_root: Path, bag: Path, topic: str, first: int, last: int, stride: int,
             rotate_180: bool = False) -> Path:
    name = Path(bag).name.removesuffix(".mcap").removesuffix(".db3")
    rot = "_r180" if rotate_180 else ""  # rotated and unrotated extractions of a range never share a dir
    return Path(labels_root) / name / topic_slug(topic) / f"{first:06d}-{last:06d}_s{stride}{rot}"


@dataclass
class Clip:
    root: Path
    meta: dict

    @property
    def frames(self) -> list[dict]:
        return self.meta["frames"]

    def __len__(self) -> int:
        return len(self.meta["frames"])

    @property
    def size_hw(self) -> tuple[int, int]:
        return tuple(self.meta["size_hw"])

    @property
    def rotation_deg(self) -> int:
        return int(self.meta.get("image_rotation_deg", 0))

    @property
    def mp4_path(self) -> Path:
        return self.root / MP4_NAME

    def fps(self) -> float:
        """Playback rate matching the clip's real timing (header stamps, falling back to log times)."""
        fr = self.frames
        for key in ("stamp_ns", "log_time_ns"):
            dt = (fr[-1][key] - fr[0][key]) / 1e9 if len(fr) > 1 else 0
            if dt > 0:
                return (len(fr) - 1) / dt
        return 10.0

    def frame_path(self, i: int) -> Path:
        return self.root / "frames" / f"{i:06d}{FRAME_EXT}"

    def load_rgb(self, i: int) -> np.ndarray:
        bgr = cv2.imread(str(self.frame_path(i)), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(self.frame_path(i))
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    @classmethod
    def open(cls, root: Path) -> "Clip":
        root = Path(root)
        return cls(root, json.loads((root / "clip.json").read_text()))


def extract_clip(labels_root: Path, bag: Path, topic: str, first: int, last: int, stride: int,
                 camera_info_topic: str | None = None,
                 progress: Callable[[float], None] | None = None, rotate_180: bool = True) -> Clip:
    """Decode bag messages first..last (inclusive, topic-relative) every `stride` into a clip dir,
    rotating each frame 180 degrees if `rotate_180`, and write clip.mp4.
    Reuses an existing complete extraction of the same range (adding its mp4 if missing)."""
    root = clip_dir(labels_root, bag, topic, first, last, stride, rotate_180)
    if (root / "clip.json").is_file():
        clip = Clip.open(root)
        if not clip.mp4_path.is_file():
            write_mp4(clip)
        return clip
    indices = list(range(first, last + 1, stride))
    (root / "frames").mkdir(parents=True, exist_ok=True)
    frames, hw = [], None
    for fr in bagio.iter_frames(bag, topic, indices):
        rgb = cv2.rotate(fr.rgb, cv2.ROTATE_180) if rotate_180 else fr.rgb
        hw = hw or rgb.shape[:2]
        if rgb.shape[:2] != hw:
            raise ValueError(f"frame size changed mid-clip at bag index {fr.bag_idx}")
        cv2.imwrite(str(root / "frames" / f"{fr.clip_idx:06d}{FRAME_EXT}"),
                    cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        frames.append({"clip_idx": fr.clip_idx, "bag_idx": fr.bag_idx, "log_time_ns": fr.log_time_ns,
                       "stamp_ns": fr.stamp_ns, "frame_id": fr.frame_id})
        if progress:
            progress(0.95 * len(frames) / len(indices))
    if not frames:
        raise ValueError(f"no frames decoded from {topic} in [{first}, {last}]")
    msgtype = next(t.msgtype for t in bagio.list_topics(bag)[0] if t.topic == topic)
    meta = {"bag": str(Path(bag).resolve()), "topic": topic, "msgtype": msgtype,
            "first": first, "last": last, "stride": stride, "size_hw": list(hw),
            "image_rotation_deg": 180 if rotate_180 else 0,  # frames are rotated; camera_info below is raw
            "camera_info_topic": camera_info_topic,
            "camera_info": bagio.read_camera_info(bag, camera_info_topic) if camera_info_topic else None,
            "frames": frames}
    clip = Clip(root, meta)
    write_mp4(clip)
    (root / "clip.json").write_text(json.dumps(meta, indent=1))  # written last: marks extraction complete
    if progress:
        progress(1.0)
    return clip


def write_mp4(clip: Clip) -> Path:
    """Encode frames/*.jpg to clip.mp4 at the clip's real frame rate. Uses ffmpeg (H.264, yuv420p,
    faststart: plays in browsers, VLC, PowerPoint...) when it's on PATH, else OpenCV's mp4v encoder."""
    out, fps = clip.mp4_path, clip.fps()
    tmp = out.with_suffix(".tmp.mp4")
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-framerate", f"{fps:.6f}",
                        "-i", str(clip.root / "frames" / f"%06d{FRAME_EXT}"),
                        "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",  # yuv420p needs even dimensions
                        "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
                        "-movflags", "+faststart", str(tmp)], check=True)
    else:
        h, w = clip.size_hw
        vw = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        if not vw.isOpened():
            raise RuntimeError("OpenCV could not open an mp4 writer; install ffmpeg")
        try:
            for i in range(len(clip)):
                vw.write(cv2.imread(str(clip.frame_path(i)), cv2.IMREAD_COLOR))
        finally:
            vw.release()
    tmp.replace(out)
    return out


def list_clips(labels_root: Path) -> list[Path]:
    return sorted(p.parent for p in Path(labels_root).glob("*/*/*/clip.json"))
