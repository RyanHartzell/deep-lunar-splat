"""Landmark surveys: a directory of short bags, one per landmark, each recording that landmark's position as a
point cloud on `/pointcloud` (sensor_msgs PointCloud or PointCloud2, usually in `world`).

The bag name gives the kind: names containing "rock", "crater" or "flag" (any case) map to that kind, anything else
is "other". Rocks and craters are hazards; flags mark the (approximate) boundary of the test workspace.
The landmark position is the median of every point in the bag (the surveys are a static marker held for a few
seconds), and `spread` is the RMS distance of the points from it, a quick check on survey quality.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from . import bag as bagio

KINDS = ("rock", "crater", "flag", "other")
CLOUD_TYPES = ("sensor_msgs/msg/PointCloud", "sensor_msgs/msg/PointCloud2")
DEFAULT_TOPIC = "/pointcloud"


@dataclass
class Landmark:
    name: str
    kind: str                      # rock / crater / flag / other
    xyz: list[float]               # median position in `frame`
    frame: str = "world"
    n_points: int = 0
    spread: float = 0.0            # RMS distance of the survey points from xyz (m)
    radius: float | None = None    # per-landmark override (None = the kind's default radius)
    include: bool = True
    bag: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def kind_from_name(name: str) -> str:
    n = name.lower()
    for k in ("crater", "rock", "flag"):
        if k in n:
            return k
    return "other"


def _cloud_points(msg, msgtype: str) -> np.ndarray:
    if msgtype.endswith("PointCloud"):
        return np.array([[p.x, p.y, p.z] for p in msg.points], np.float64).reshape(-1, 3)
    # PointCloud2: pull float32 x / y / z fields
    fields = {f.name: f.offset for f in msg.fields}
    if not {"x", "y", "z"} <= set(fields):
        return np.zeros((0, 3))
    buf = np.frombuffer(bytes(msg.data), np.uint8).reshape(-1, msg.point_step)
    dt = np.dtype(">f4" if msg.is_bigendian else "<f4")
    cols = [np.frombuffer(buf[:, fields[a]:fields[a] + 4].tobytes(), dt) for a in "xyz"]
    pts = np.stack(cols, 1).astype(np.float64)
    return pts[np.isfinite(pts).all(1)]


def read_landmark(bag: Path, topic: str | None = None) -> Landmark | None:
    pts, frame = [], "world"
    with bagio.open_reader(bag) as r:
        conns = [c for c in r.connections if (c.topic == topic if topic else c.msgtype in CLOUD_TYPES)]
        if not topic:  # prefer /pointcloud when a bag has several clouds
            pref = [c for c in conns if c.topic == DEFAULT_TOPIC]
            conns = pref or conns
        for c, _, raw in r.messages(connections=conns):
            m = r.deserialize(raw, c.msgtype)
            frame = m.header.frame_id or frame
            pts.append(_cloud_points(m, c.msgtype))
    if not pts:
        return None
    P = np.concatenate(pts)
    if not len(P):
        return None
    med = np.median(P, 0)
    name = Path(bag).name.removesuffix(".mcap").removesuffix(".db3")
    name = re.sub(r"_0$", "", name)
    return Landmark(name=name, kind=kind_from_name(name), xyz=[float(v) for v in med], frame=frame,
                    n_points=len(P), spread=float(np.sqrt(np.mean(np.sum((P - med) ** 2, 1)))), bag=str(bag))


def load_survey(survey_dir: Path, topic: str | None = None) -> list[Landmark]:
    """One landmark per bag found under `survey_dir` (bags that have no point cloud are skipped)."""
    out = []
    for b in bagio.find_bags(Path(survey_dir), max_depth=2):
        try:
            lm = read_landmark(b, topic)
        except Exception:
            continue
        if lm is not None:
            out.append(lm)
    order = {k: i for i, k in enumerate(KINDS)}
    return sorted(out, key=lambda l: (order.get(l.kind, 9), _natural(l.name)))


def _natural(s: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


def find_surveys(root: Path, max_depth: int = 4) -> list[Path]:
    """Directories under `root` that directly contain bags whose names look like landmarks."""
    root = Path(root)
    if not root.is_dir():
        return []
    found = set()
    for b in bagio.find_bags(root, max_depth=max_depth):
        if kind_from_name(b.name) != "other":
            found.add(b.parent)
    return sorted(found)
