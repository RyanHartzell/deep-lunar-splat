"""Depth for a clip: read the depth stream recorded next to the clip's colour topic and align it to the colour camera.

The depth topic, its camera_info and the depth->colour extrinsics are found in the clip's own bag by name
(same namespace as the colour topic, e.g. /mastcam/front/...). Supported encodings: compressed_depth_image_transport
("16UC1; compressedDepth png": 12-byte header + PNG, millimetres), raw Image 16UC1 (mm) / 32FC1 (m), and PNG
CompressedImage. An `aligned_depth_to_color` topic is used as is (already in the colour camera).

Alignment: every depth pixel (every `stride`-th) is deprojected with the depth K, moved into the colour optical frame
with the extrinsics (realsense2_camera_msgs/Extrinsics: column-major rotation, metres), and projected with the colour
K / D. A z-buffer keeps the nearest point per colour pixel, so points hidden behind something in the colour view
are dropped. Everything here is in the *raw* (unrotated) colour image; callers rotate for 180-degree clips.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

from . import bag as bagio
from .clip import Clip

MAX_DEPTH_M = 12.0


@dataclass
class AlignedDepth:
    pts: np.ndarray       # (M, 3) points in the colour optical frame (visible after the z-buffer)
    uv: np.ndarray        # (M, 2) their raw colour-image pixel coords
    zbuf: np.ndarray      # (H, W) nearest depth along the colour optical axis (inf = none)


def _common_prefix(a: str, b: str) -> int:
    return len(os.path.commonprefix([a, b]))


class DepthSource:
    def __init__(self, clip: Clip, depth_topic: str | None = None, color_info: dict | None = None):
        self.clip = clip
        self.bag = Path(clip.meta["bag"])
        color_topic = clip.meta["topic"]
        with bagio.open_reader(self.bag) as r:
            topics = {t: i.msgtype for t, i in r.topics.items()}
        if depth_topic is None:
            cands = [t for t, ty in topics.items() if "depth" in t.lower() and ty in bagio.IMAGE_TYPES]
            if not cands:
                raise LookupError(f"no depth image topic in {self.bag.name}")
            cands.sort(key=lambda t: ("aligned_depth_to_color" not in t, -_common_prefix(t, color_topic), len(t)))
            depth_topic = cands[0]
        self.topic, self.msgtype = depth_topic, topics[depth_topic]
        self.aligned = "aligned_depth_to_color" in depth_topic
        ns = depth_topic.rsplit("/image", 1)[0]
        infos = [t for t, ty in topics.items() if ty == bagio.CAMERA_INFO_TYPE]
        info_topic = max(infos, key=lambda t: _common_prefix(t, ns + "/camera_info"), default=None)
        if info_topic is None:
            raise LookupError("no camera_info topic for the depth stream")
        self.info = bagio.read_camera_info(self.bag, info_topic)
        self.color_info = color_info or clip.meta.get("camera_info")
        if not self.color_info:
            raise LookupError("clip has no colour camera_info (re-extract with a camera_info topic)")
        self.R, self.t = np.eye(3), np.zeros(3)
        self.extrinsics_source = "identity (aligned depth)" if self.aligned else None
        if not self.aligned:
            ex = [t for t, ty in topics.items() if ty.endswith("/Extrinsics") and "depth_to_color" in t]
            if ex:
                ex.sort(key=lambda t: -_common_prefix(t, ns))
                with bagio.open_reader(self.bag) as r:
                    conns = [c for c in r.connections if c.topic == ex[0]]
                    for c, _, raw in r.messages(connections=conns):
                        m = r.deserialize(raw, c.msgtype)
                        self.R = np.asarray(m.rotation, float).reshape(3, 3).T  # librealsense: column-major
                        self.t = np.asarray(m.translation, float)
                        self.extrinsics_source = ex[0]
                        break
        # match on header stamps (capture time): depth is logged ~200 ms after capture vs ~40 ms for colour, so
        # bag log times would pair a colour frame with depth from several frames earlier
        self.stamps, self.log_times = bagio.index_stamps(self.bag, depth_topic)
        self.Kd = np.asarray(self.info["K"], float).reshape(3, 3)
        self.Kc = np.asarray(self.color_info["K"], float).reshape(3, 3)
        self.Dc = np.asarray(self.color_info.get("D") or [], float)
        self.color_hw = (int(self.color_info["height"]), int(self.color_info["width"]))

    def set_depth_to_color(self, T: np.ndarray, source: str):
        """Override the extrinsics (e.g. from TF when the bag has no Extrinsics message)."""
        self.R, self.t, self.extrinsics_source = T[:3, :3], T[:3, 3], source

    @property
    def frame_id(self) -> str | None:
        return self.info.get("frame_id")

    def nearest(self, clip_frames: list[int], max_dt_ns: int = int(0.012e9)) -> dict[int, int]:
        """{clip frame: depth message index} by header stamp, dropping frames with no depth captured within max_dt
        (the RealSense captures depth and colour together, so a matching depth frame has the same stamp)."""
        out = {}
        lt = self.stamps
        if not len(lt):
            return out
        for f in clip_frames:
            t = self.clip.frames[f]["stamp_ns"]
            j = int(np.clip(np.searchsorted(lt, t), 1, len(lt) - 1)) if len(lt) > 1 else 0
            j = j - 1 if j > 0 and abs(lt[j - 1] - t) <= abs(lt[j] - t) else j
            if abs(int(lt[j]) - t) <= max_dt_ns:
                out[f] = j
        return out

    def read(self, indices: list[int]) -> Iterator[tuple[int, int, np.ndarray]]:
        """Yield (depth message index, header stamp ns, depth in metres float32) for sorted unique indices."""
        want = sorted(set(indices))
        if not want:
            return
        wset, last = set(want), want[-1]
        with bagio.open_reader(self.bag) as r:
            conns = [c for c in r.connections if c.topic == self.topic]
            for k, (c, _, raw) in enumerate(r.messages(connections=conns)):
                if k > last:
                    break
                if k not in wset:
                    continue
                m = r.deserialize(raw, c.msgtype)
                stamp = int(m.header.stamp.sec) * 10**9 + int(m.header.stamp.nanosec)
                yield k, stamp, decode_depth(m, c.msgtype)

    def align(self, depth_m: np.ndarray, stride: int = 2) -> AlignedDepth:
        h, w = depth_m.shape
        v, u = np.mgrid[0:h:stride, 0:w:stride]
        z = depth_m[v, u]
        ok = (z > 0.05) & (z < MAX_DEPTH_M) & np.isfinite(z)
        u, v, z = u[ok].astype(np.float64), v[ok].astype(np.float64), z[ok].astype(np.float64)
        Kd = self.Kd
        pd = np.stack([(u - Kd[0, 2]) / Kd[0, 0] * z, (v - Kd[1, 2]) / Kd[1, 1] * z, z], 1)
        pc = pd @ self.R.T + self.t
        front = pc[:, 2] > 0.05
        pc = pc[front]
        uv, _ = cv2.projectPoints(pc, np.zeros(3), np.zeros(3), self.Kc, self.Dc if self.Dc.size else None)
        uv = uv.reshape(-1, 2)
        H, W = self.color_hw
        ui, vi = np.round(uv[:, 0]).astype(np.int64), np.round(uv[:, 1]).astype(np.int64)
        inside = (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
        pc, uv, ui, vi = pc[inside], uv[inside], ui[inside], vi[inside]
        zbuf = np.full((H, W), np.inf, np.float32)
        np.minimum.at(zbuf, (vi, ui), pc[:, 2].astype(np.float32))
        vis = pc[:, 2] <= zbuf[vi, ui] + 0.03 + 0.01 * pc[:, 2]
        if stride > 1:  # fill the z-buffer's stride holes so occlusion tests on single pixels work
            zb = np.where(np.isfinite(zbuf), zbuf, 0).astype(np.float32)
            k = np.ones((stride + 1, stride + 1), np.uint8)
            filled = cv2.erode(np.where(zb > 0, zb, MAX_DEPTH_M * 10).astype(np.float32), k)
            zbuf = np.where(filled < MAX_DEPTH_M * 10, filled, np.inf).astype(np.float32)
        return AlignedDepth(pc[vis], uv[vis], zbuf)


def decode_depth(msg, msgtype: str) -> np.ndarray:
    """Depth message -> float32 metres (0 = no return)."""
    if msgtype.endswith("CompressedImage"):
        data = bytes(msg.data)
        fmt = str(msg.format).lower()
        if "compresseddepth" in fmt:
            if "rvl" in fmt:
                raise NotImplementedError("compressedDepth RVL is not supported, re-record with png")
            data = data[12:]  # ConfigHeader: format enum + 2 float quantisation params
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
        if img is None:
            raise ValueError(f"could not decode depth ({msg.format!r})")
        return img.astype(np.float32) / (1000.0 if img.dtype == np.uint16 else 1.0)
    enc = msg.encoding.lower()
    if enc in ("16uc1", "mono16"):
        dt = np.dtype(">u2" if msg.is_bigendian else "<u2")
        scale = 1 / 1000.0
    elif enc == "32fc1":
        dt = np.dtype(">f4" if msg.is_bigendian else "<f4")
        scale = 1.0
    else:
        raise ValueError(f"unsupported depth encoding {msg.encoding!r}")
    row = np.frombuffer(bytes(msg.data), dt).reshape(msg.height, msg.step // dt.itemsize)
    return np.nan_to_num(row[:, :msg.width].astype(np.float32) * scale, nan=0.0, posinf=0.0)
