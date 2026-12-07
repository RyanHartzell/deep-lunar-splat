"""A clip: a contiguous, optionally strided run of frames pulled from one image topic of one bag, or from an
MP4 (or any video OpenCV / ffmpeg reads) that isn't synced to any rover data (third-party views of the test bed).

On disk (everything the later embedding / vocab pipeline needs, no bag / video access required):

    <labels_root>/<bag>/<topic_slug>/<first>-<last>_s<stride>[_r180]/          (bag clips)
    <labels_root>/<video dir>__<video stem>/video/<first>-<last>_s<stride>[_r180][_w<max width>]/   (video clips)
        clip.json            source ("bag" / "video"), bag path + topic + camera_info (bag) or video path (video),
                             image rotation, per frame: bag index + header stamp + frame_id (bag) or
                             video frame index + presentation time (video, as stamp_ns from the video start)
        session.json         optional: how the session was set up on the landing page (rover bag, survey, URDF)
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


VIDEO_EXTS = (".mp4", ".mov", ".m4v", ".mkv", ".avi", ".webm")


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
    def source(self) -> str:
        """"bag" (a ROS image topic: timestamps, camera_info, TF) or "video" (a bare video, no rover data)."""
        return self.meta.get("source", "bag")

    @property
    def is_video(self) -> bool:
        return self.source == "video"

    @property
    def source_path(self) -> Path:
        return Path(self.meta["video"] if self.is_video else self.meta["bag"])

    def source_index(self, i: int) -> int:
        """Index of clip frame i in its source (message index within the topic, or video frame index)."""
        return source_index(self.frames[i])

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
    meta = {"source": "bag", "bag": str(Path(bag).resolve()), "topic": topic, "msgtype": msgtype,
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


def source_index(frame: dict) -> int:
    return frame["bag_idx"] if "bag_idx" in frame else frame["video_idx"]


# ---------------- video clips ----------------
def is_video_file(path: Path) -> bool:
    return Path(path).is_file() and Path(path).suffix.lower() in VIDEO_EXTS


def video_info(path: Path) -> dict:
    """{"frames", "fps", "width", "height", "duration_s"} (frame count as reported by the container)."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"OpenCV can't open {path}")
    try:
        n, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), float(cap.get(cv2.CAP_PROP_FPS) or 0)
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        cap.release()
    if n <= 0:
        raise ValueError(f"{path}: no frame count in the container")
    return {"frames": n, "fps": fps or 30.0, "width": w, "height": h, "duration_s": n / (fps or 30.0)}


def read_video_frame(path: Path, index: int, max_width: int | None = None) -> np.ndarray:
    """One RGB frame (for previews), optionally downscaled to max_width."""
    cap = cv2.VideoCapture(str(path))
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        ok, bgr = cap.read()
    finally:
        cap.release()
    if not ok:
        raise ValueError(f"could not read frame {index} of {path}")
    return cv2.cvtColor(_fit_width(bgr, max_width), cv2.COLOR_BGR2RGB)


def _fit_width(img: np.ndarray, max_width: int | None) -> np.ndarray:
    if max_width and img.shape[1] > max_width:
        s = max_width / img.shape[1]
        img = cv2.resize(img, (max_width, max(2, int(round(img.shape[0] * s)))), interpolation=cv2.INTER_AREA)
    return img


def video_clip_dir(labels_root: Path, video: Path, first: int, last: int, stride: int, rotate_180: bool = False,
                   max_width: int | None = None) -> Path:
    video = Path(video).resolve()
    name = f"{topic_slug(video.parent.name)}__{topic_slug(video.stem)}"
    rot = "_r180" if rotate_180 else ""
    w = f"_w{max_width}" if max_width else ""
    return Path(labels_root) / name / "video" / f"{first:06d}-{last:06d}_s{stride}{rot}{w}"


def extract_video_clip(labels_root: Path, video: Path, first: int, last: int, stride: int,
                       progress: Callable[[float], None] | None = None, rotate_180: bool = False,
                       max_width: int | None = 1920) -> Clip:
    """Decode video frames first..last (inclusive) every `stride` into a clip dir, downscaling frames wider than
    `max_width` (SAM 2 works at 1024 px anyway; full-res 4K masks only make every redraw / save slower) and
    rotating 180 degrees if asked. stamp_ns = presentation time from the start of the video."""
    video = Path(video).resolve()
    root = video_clip_dir(labels_root, video, first, last, stride, rotate_180, max_width)
    if (root / "clip.json").is_file():
        clip = Clip.open(root)
        if not clip.mp4_path.is_file():
            write_mp4(clip)
        return clip
    info = video_info(video)
    last = min(last, info["frames"] - 1)
    want = list(range(first, last + 1, stride))
    if not want:
        raise ValueError(f"empty frame range [{first}, {last}]")
    (root / "frames").mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    frames, hw = [], None
    try:
        if first > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, first)
        k = int(cap.get(cv2.CAP_PROP_POS_FRAMES) or first)  # index of the next frame read
        wset = set(want)
        while k <= last:
            if k in wset:
                ok, bgr = cap.read()
                if not ok:
                    break
                t_ms = cap.get(cv2.CAP_PROP_POS_MSEC)  # after the read: time of the frame just decoded
                bgr = _fit_width(bgr, max_width)
                if rotate_180:
                    bgr = cv2.rotate(bgr, cv2.ROTATE_180)
                hw = hw or bgr.shape[:2]
                if bgr.shape[:2] != hw:
                    raise ValueError(f"frame size changed mid-clip at video frame {k}")
                ci = len(frames)
                cv2.imwrite(str(root / "frames" / f"{ci:06d}{FRAME_EXT}"), bgr, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
                t_ns = int(round((t_ms if (t_ms and t_ms > 0) or k == 0 else k * 1000 / info["fps"]) * 1e6))
                frames.append({"clip_idx": ci, "video_idx": k, "stamp_ns": t_ns, "log_time_ns": t_ns, "frame_id": ""})
                if progress:
                    progress(0.95 * len(frames) / len(want))
            elif not cap.grab():
                break
            k += 1
    finally:
        cap.release()
    if not frames:
        raise ValueError(f"no frames decoded from {video.name} in [{first}, {last}]")
    ts = [f["stamp_ns"] for f in frames]
    if any(b <= a for a, b in zip(ts, ts[1:])):  # unreliable container times: use the nominal rate
        for f in frames:
            f["stamp_ns"] = f["log_time_ns"] = int(round(f["video_idx"] * 1e9 / info["fps"]))
    meta = {"source": "video", "video": str(video), "bag": None, "topic": None, "msgtype": None,
            "first": first, "last": frames[-1]["video_idx"], "stride": stride, "size_hw": list(hw),
            "image_rotation_deg": 180 if rotate_180 else 0, "max_width": max_width,
            "video_size_wh": [info["width"], info["height"]], "video_fps": info["fps"],
            "camera_info_topic": None, "camera_info": None, "frames": frames}
    clip = Clip(root, meta)
    write_mp4(clip)
    (root / "clip.json").write_text(json.dumps(meta, indent=1))
    if progress:
        progress(1.0)
    return clip


# ---------------- session info (landing page setup) ----------------
SESSION_NAME = "session.json"


def read_session(root: Path) -> dict:
    p = Path(root) / SESSION_NAME
    try:
        return json.loads(p.read_text()) if p.is_file() else {}
    except (OSError, ValueError):
        return {}


def write_session(root: Path, info: dict):
    cur = read_session(root)
    cur.update({k: (str(v) if isinstance(v, Path) else v) for k, v in info.items()})
    (Path(root) / SESSION_NAME).write_text(json.dumps(cur, indent=1))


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
