"""Reading camera streams out of ROS 2 (Jazzy) bags with `rosbags`.

Two passes keep this cheap on large bags:
  1. `index_topic` walks the topic once without deserializing, recording each message's log time.
  2. `iter_frames` deserializes and decodes only the messages that fall in a chosen clip.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np
from rosbags.highlevel import AnyReader
from rosbags.typesys import Stores, get_typestore

IMAGE_TYPES = ("sensor_msgs/msg/Image", "sensor_msgs/msg/CompressedImage")
CAMERA_INFO_TYPE = "sensor_msgs/msg/CameraInfo"
TYPESTORE = get_typestore(Stores.ROS2_JAZZY)  # fallback for bags without embedded message definitions


@dataclass
class TopicInfo:
    topic: str
    msgtype: str
    count: int


@dataclass
class Frame:
    clip_idx: int        # index within the extracted clip
    bag_idx: int         # index of the message within its topic
    log_time_ns: int     # bag receive time
    stamp_ns: int        # header.stamp (what TF lookups / GT alignment should use)
    frame_id: str        # header.frame_id (camera optical frame, for projection later)
    rgb: np.ndarray      # HxWx3 uint8


def find_bags(root: Path, max_depth: int = 3) -> list[Path]:
    """Bag directories (ROS 2: a dir with metadata.yaml) or bare .mcap/.db3 files under `root`."""
    root = Path(root)
    if not root.is_dir():
        return []
    found: list[Path] = []

    def walk(d: Path, depth: int):
        if (d / "metadata.yaml").is_file():
            found.append(d)
            return
        for p in sorted(d.iterdir()):
            if p.is_dir() and depth < max_depth:
                walk(p, depth + 1)
            elif p.suffix in (".mcap", ".db3") and not (d / "metadata.yaml").is_file():
                found.append(p)

    walk(root, 0)
    return found


def open_reader(bag: Path) -> AnyReader:
    return AnyReader([Path(bag)], default_typestore=TYPESTORE)


def list_topics(bag: Path) -> tuple[list[TopicInfo], list[TopicInfo]]:
    """(image topics, camera_info topics) in the bag."""
    with open_reader(bag) as r:
        topics = [TopicInfo(t, info.msgtype, info.msgcount) for t, info in sorted(r.topics.items())]
    return ([t for t in topics if t.msgtype in IMAGE_TYPES],
            [t for t in topics if t.msgtype == CAMERA_INFO_TYPE])


def index_topic(bag: Path, topic: str) -> np.ndarray:
    """Log times (ns) of every message on `topic`, in bag order. No deserialization."""
    with open_reader(bag) as r:
        conns = [c for c in r.connections if c.topic == topic]
        if not conns:
            raise KeyError(f"topic {topic!r} not in {bag}")
        return np.fromiter((t for _, t, _ in r.messages(connections=conns)), dtype=np.int64)


def index_stamps(bag: Path, topic: str) -> tuple[np.ndarray, np.ndarray]:
    """(header stamps, log times) in ns of every message on `topic`, in bag order, without deserializing: for
    messages that start with a std_msgs/Header (Image, CompressedImage, ...) the stamp is the first 8 CDR bytes
    after the 4-byte encapsulation header."""
    stamps, logs = [], []
    with open_reader(bag) as r:
        conns = [c for c in r.connections if c.topic == topic]
        if not conns:
            raise KeyError(f"topic {topic!r} not in {bag}")
        for _, t, raw in r.messages(connections=conns):
            dt = "<i4" if raw[1] & 1 else ">i4"  # encapsulation id: odd = little endian
            sec = int(np.frombuffer(raw, dt, 1, 4)[0])
            nsec = int(np.frombuffer(raw, dt.replace("i", "u"), 1, 8)[0])
            stamps.append(sec * 10**9 + nsec)
            logs.append(t)
    return np.asarray(stamps, np.int64), np.asarray(logs, np.int64)


def decode_image(msg, msgtype: str) -> np.ndarray:
    """sensor_msgs Image / CompressedImage -> HxWx3 uint8 RGB."""
    if msgtype.endswith("CompressedImage"):
        img = cv2.imdecode(np.frombuffer(msg.data, np.uint8), cv2.IMREAD_UNCHANGED)
        if img is None:
            raise ValueError(f"could not decode CompressedImage (format {msg.format!r})")
        return _to_rgb8(img, "bgr8" if img.ndim == 3 and img.shape[2] == 3 else
                        "bgra8" if img.ndim == 3 else "mono16" if img.dtype == np.uint16 else "mono8")

    enc = msg.encoding.lower()
    h, w, step = msg.height, msg.width, msg.step
    depth16 = enc in ("mono16", "16uc1") or enc.endswith("16")
    dtype = np.dtype(">u2" if msg.is_bigendian else "<u2") if depth16 else np.dtype(np.uint8)
    buf = np.frombuffer(bytes(msg.data), dtype=dtype)
    row = buf.reshape(h, step // dtype.itemsize)
    ch = (step // dtype.itemsize) // w
    img = row[:, : w * ch].reshape(h, w, ch) if ch > 1 else row[:, :w]
    return _to_rgb8(np.ascontiguousarray(img), enc)


def _to_rgb8(img: np.ndarray, enc: str) -> np.ndarray:
    if img.dtype != np.uint8:  # 16-bit mono/bayer: stretch to 8 bit for display + SAM
        img = cv2.normalize(img.astype(np.float32), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    bayer = {"bayer_rggb8": cv2.COLOR_BayerRG2RGB, "bayer_bggr8": cv2.COLOR_BayerBG2RGB,
             "bayer_gbrg8": cv2.COLOR_BayerGB2RGB, "bayer_grbg8": cv2.COLOR_BayerGR2RGB}
    for k, code in bayer.items():
        if enc.startswith(k[:-1]):
            return cv2.cvtColor(img, code)
    if img.ndim == 2 or img.shape[2] == 1:
        return cv2.cvtColor(img.reshape(img.shape[:2]), cv2.COLOR_GRAY2RGB)
    if enc.startswith("bgra"):
        return cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)
    if enc.startswith("rgba"):
        return cv2.cvtColor(img, cv2.COLOR_RGBA2RGB)
    if enc.startswith("bgr"):
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img[..., :3].copy()  # rgb8 / 8UC3 assumed RGB


def iter_frames(bag: Path, topic: str, bag_indices: list[int]) -> Iterator[Frame]:
    """Decode the messages at `bag_indices` (sorted, topic-relative) from `topic`."""
    wanted = {b: i for i, b in enumerate(sorted(bag_indices))}
    last = max(wanted) if wanted else -1
    with open_reader(bag) as r:
        conns = [c for c in r.connections if c.topic == topic]
        for k, (conn, t, raw) in enumerate(r.messages(connections=conns)):
            if k > last:
                break
            if k not in wanted:
                continue
            msg = r.deserialize(raw, conn.msgtype)
            yield Frame(clip_idx=wanted[k], bag_idx=k, log_time_ns=int(t),
                        stamp_ns=int(msg.header.stamp.sec) * 10**9 + int(msg.header.stamp.nanosec),
                        frame_id=str(msg.header.frame_id), rgb=decode_image(msg, conn.msgtype))


def read_camera_info(bag: Path, topic: str) -> dict | None:
    """First CameraInfo on `topic` as plain lists (K, D, R, P, size, distortion model)."""
    with open_reader(bag) as r:
        conns = [c for c in r.connections if c.topic == topic]
        for conn, _, raw in r.messages(connections=conns):
            m = r.deserialize(raw, conn.msgtype)
            return {"frame_id": m.header.frame_id, "width": int(m.width), "height": int(m.height),
                    "distortion_model": m.distortion_model, "K": np.asarray(m.k, float).tolist(),
                    "D": np.asarray(m.d, float).tolist(), "R": np.asarray(m.r, float).tolist(),
                    "P": np.asarray(m.p, float).tolist()}
    return None
