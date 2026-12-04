"""A small TF graph: static edges (URDF fixed joints, /tf_static), time-varying edges (/tf, mocap poses), lookups.

Edges are stored as T_parent_child (maps points in `child` to `parent`), keyed by the unordered frame pair, so a
later source replaces an earlier one for the same pair (URDF > /tf_static, /tf > pose topics). Lookups find a path
by breadth-first search over the undirected graph, so a mocap body that appears as a child of `world` can be tied to
the URDF link of its marker origin with an identity "alias" edge, even though that link already has a parent.

Dynamic edges are interpolated (linear translation, normalised quaternion lerp: fine at mocap / TF rates) and are
invalid where the requested time is more than `max_gap_ns` from the nearest sample.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import bag as bagio

POSE_TYPES = ("geometry_msgs/msg/PoseStamped",)
MAX_GAP_NS = int(0.25e9)


# ---------------- rigid transform helpers ----------------
def quat_to_mat(q: np.ndarray) -> np.ndarray:
    """(..., 4) xyzw -> (..., 3, 3)."""
    q = np.asarray(q, np.float64)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    x, y, z, w = np.moveaxis(q, -1, 0)
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
        np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
        np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], -2)


def rpy_to_mat(r: float, p: float, y: float) -> np.ndarray:
    """URDF fixed-axis roll / pitch / yaw: R = Rz(y) Ry(p) Rx(r)."""
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def make_T(R: np.ndarray, t) -> np.ndarray:
    R = np.asarray(R, np.float64)
    T = np.zeros(R.shape[:-2] + (4, 4))
    T[..., :3, :3] = R
    T[..., :3, 3] = t
    T[..., 3, 3] = 1.0
    return T


def inv_T(T: np.ndarray) -> np.ndarray:
    R, t = T[..., :3, :3], T[..., :3, 3]
    Rt = np.swapaxes(R, -1, -2)
    return make_T(Rt, -np.einsum("...ij,...j->...i", Rt, t))


def apply_T(T: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """T (4,4) applied to (..., 3) points."""
    return pts @ T[:3, :3].T + T[:3, 3]


# ---------------- graph ----------------
@dataclass
class DynamicEdge:
    t: np.ndarray          # (N,) ns, sorted
    trans: np.ndarray      # (N, 3)
    quat: np.ndarray       # (N, 4) xyzw, sign-continuous

    def at(self, times: np.ndarray, max_gap_ns: int = MAX_GAP_NS) -> tuple[np.ndarray, np.ndarray]:
        times = np.asarray(times, np.int64)
        n = len(self.t)
        j = np.clip(np.searchsorted(self.t, times), 1, max(n - 1, 1))
        i = j - 1
        if n == 1:
            i = j = np.zeros_like(times)
        t0, t1 = self.t[i].astype(np.float64), self.t[j].astype(np.float64)
        a = np.where(t1 > t0, (times - t0) / np.maximum(t1 - t0, 1), 0.0).clip(0, 1)[:, None]
        trans = self.trans[i] * (1 - a) + self.trans[j] * a
        quat = self.quat[i] * (1 - a) + self.quat[j] * a
        near = np.minimum(np.abs(times - self.t[i]), np.abs(times - self.t[j]))
        valid = near <= max_gap_ns
        return make_T(quat_to_mat(quat), trans), valid


@dataclass
class TfGraph:
    static: dict = field(default_factory=dict)    # frozenset({a, b}) -> (parent, child, T_parent_child)
    dynamic: dict = field(default_factory=dict)   # frozenset({a, b}) -> (parent, child, DynamicEdge)
    sources: dict = field(default_factory=dict)   # frozenset -> source label (for the UI)

    # ---- building ----
    def add_static(self, parent: str, child: str, T: np.ndarray, source: str = ""):
        k = frozenset((parent, child))
        if k in self.dynamic:  # a moving edge always wins
            return
        self.static[k] = (parent, child, np.asarray(T, np.float64))
        self.sources[k] = source

    def add_dynamic(self, parent: str, child: str, t: np.ndarray, trans: np.ndarray, quat: np.ndarray,
                    source: str = "", replace: bool = True):
        k = frozenset((parent, child))
        if not replace and (k in self.dynamic or k in self.static):
            return
        o = np.argsort(t, kind="stable")
        t, trans, quat = np.asarray(t, np.int64)[o], np.asarray(trans, float)[o], np.asarray(quat, float)[o]
        if len(quat) > 1:  # keep consecutive quaternions in the same hemisphere so lerp is well behaved
            flip = np.cumprod(np.where(np.sum(quat[1:] * quat[:-1], -1) < 0, -1.0, 1.0))
            quat[1:] *= flip[:, None]
        self.static.pop(k, None)
        self.dynamic[k] = (parent, child, DynamicEdge(t, trans, quat))
        self.sources[k] = source

    def add_alias(self, a: str, b: str):
        """Declare frames a and b identical (e.g. mocap rigid body == URDF marker-origin link)."""
        self.add_static(a, b, np.eye(4), "alias")

    # ---- queries ----
    @property
    def frames(self) -> set[str]:
        return {f for k in list(self.static) + list(self.dynamic) for f in k}

    def neighbours(self) -> dict[str, list[str]]:
        adj: dict[str, list[str]] = {}
        for k in list(self.static) + list(self.dynamic):
            a, b = tuple(k)
            adj.setdefault(a, []).append(b)
            adj.setdefault(b, []).append(a)
        return adj

    def path(self, src: str, dst: str) -> list[str] | None:
        adj = self.neighbours()
        if src not in adj or dst not in adj:
            return None
        prev, q = {src: None}, deque([src])
        while q:
            a = q.popleft()
            if a == dst:
                out = [a]
                while prev[out[-1]] is not None:
                    out.append(prev[out[-1]])
                return out[::-1]
            for b in sorted(adj[a]):
                if b not in prev:
                    prev[b] = a
                    q.append(b)
        return None

    def components(self) -> list[set[str]]:
        adj, seen, out = self.neighbours(), set(), []
        for f in sorted(adj):
            if f in seen:
                continue
            comp, q = set(), [f]
            while q:
                a = q.pop()
                if a in comp:
                    continue
                comp.add(a)
                q.extend(adj[a])
            seen |= comp
            out.append(comp)
        return out

    def describe_path(self, src: str, dst: str) -> str:
        p = self.path(src, dst)
        if p is None:
            return f"no path {src} -> {dst}"
        s = p[0]
        for a, b in zip(p, p[1:]):
            k = frozenset((a, b))
            sep = " ≡ " if self.sources.get(k) == "alias" else (" ~> " if k in self.dynamic else " → ")
            s += sep + b
        return s

    def lookup(self, target: str, source: str, times) -> tuple[np.ndarray, np.ndarray]:
        """T_target_source at each time: (N, 4, 4) and a (N,) validity mask (all dynamic edges in range)."""
        times = np.atleast_1d(np.asarray(times, np.int64))
        p = self.path(source, target)
        if p is None:
            raise KeyError(f"no TF path {source} -> {target}")
        T = np.broadcast_to(np.eye(4), (len(times), 4, 4)).copy()
        valid = np.ones(len(times), bool)
        for a, b in zip(p, p[1:]):  # move the accumulated transform from frame a into frame b
            k = frozenset((a, b))
            if k in self.dynamic:
                parent, child, e = self.dynamic[k]
                E, v = e.at(times)
                valid &= v
            else:
                parent, child, E = self.static[k]
                E = np.broadcast_to(E, (len(times), 4, 4))
            step = E if parent == b else inv_T(E)  # E = T_parent_child
            T = step @ T
        return T, valid


# ---------------- loaders ----------------
def load_urdf(g: TfGraph, urdf: str | Path, source: str = "urdf") -> tuple[int, int]:
    """Add every URDF joint as a static edge (moving joints at their zero position).
    `urdf` is a path or the XML text itself (e.g. /robot_description). Returns (fixed, moving) counts."""
    text = Path(urdf).read_text() if not str(urdf).lstrip().startswith("<") else str(urdf)
    root = ET.fromstring(text)
    fixed = moving = 0
    for j in root.iter("joint"):
        parent, child = j.find("parent"), j.find("child")
        if parent is None or child is None:
            continue
        o = j.find("origin")
        xyz = [float(v) for v in (o.get("xyz", "0 0 0") if o is not None else "0 0 0").split()]
        rpy = [float(v) for v in (o.get("rpy", "0 0 0") if o is not None else "0 0 0").split()]
        g.add_static(parent.get("link"), child.get("link"), make_T(rpy_to_mat(*rpy), xyz), source)
        if j.get("type", "fixed") == "fixed":
            fixed += 1
        else:
            moving += 1
    return fixed, moving


def urdf_links(urdf: str | Path) -> list[str]:
    text = Path(urdf).read_text() if not str(urdf).lstrip().startswith("<") else str(urdf)
    return [l.get("name") for l in ET.fromstring(text).iter("link")]


def _stamp(h) -> int:
    return int(h.stamp.sec) * 10**9 + int(h.stamp.nanosec)


def load_bag_tf(g: TfGraph, bag: Path, t_range: tuple[int, int] | None = None, pad_ns: int = int(2e9)) -> dict:
    """Add /tf_static, /tf and `<frame>/pose` PoseStamped topics from `bag`. Only messages logged inside t_range
    (+- pad) are read for the dynamic topics. Pose topics add edge header.frame_id -> <topic's first segment>
    unless /tf already has that pair. Returns {"robot_description": str | None, "counts": {...}}."""
    tf_static, tf_dyn, poses = [], {}, {}
    desc = None
    lo, hi = (t_range[0] - pad_ns, t_range[1] + pad_ns) if t_range else (None, None)
    with bagio.open_reader(bag) as r:
        conns = [c for c in r.connections if c.topic in ("/tf", "/tf_static", "/robot_description")
                 or c.msgtype in POSE_TYPES]
        static_conns = [c for c in conns if c.topic in ("/tf_static", "/robot_description")]
        dyn_conns = [c for c in conns if c not in static_conns]
        for c, _, raw in r.messages(connections=static_conns):
            m = r.deserialize(raw, c.msgtype)
            if c.topic == "/robot_description":
                desc = desc or str(m.data) or None
                continue
            tf_static.extend(m.transforms)
        kw = {} if lo is None else {"start": lo, "stop": hi}
        for c, _, raw in r.messages(connections=dyn_conns, **kw):
            m = r.deserialize(raw, c.msgtype)
            if c.topic == "/tf":
                for tr in m.transforms:
                    tf_dyn.setdefault((tr.header.frame_id, tr.child_frame_id), []).append(
                        (_stamp(tr.header), tr.transform.translation, tr.transform.rotation))
            else:
                child = c.topic.strip("/").split("/")[0]
                p = m.pose
                poses.setdefault((m.header.frame_id, child), []).append((_stamp(m.header), p.position, p.orientation))
    for tr in tf_static:
        t, q = tr.transform.translation, tr.transform.rotation
        g.add_static(tr.header.frame_id, tr.child_frame_id,
                     make_T(quat_to_mat([q.x, q.y, q.z, q.w]), [t.x, t.y, t.z]), "tf_static")

    def add(samples, parent, child, source, replace):
        ts = np.array([s[0] for s in samples], np.int64)
        tr = np.array([[s[1].x, s[1].y, s[1].z] for s in samples])
        qs = np.array([[s[2].x, s[2].y, s[2].z, s[2].w] for s in samples])
        g.add_dynamic(parent, child, ts, tr, qs, source, replace=replace)

    for (parent, child), s in tf_dyn.items():
        add(s, parent, child, "tf", True)
    for (parent, child), s in poses.items():
        if parent and child:
            add(s, parent, child, "pose", False)
    return {"robot_description": desc,
            "counts": {"tf_static": len(tf_static), "tf_edges": len(tf_dyn), "pose_edges": len(poses)}}


def bag_time_range(bag: Path) -> tuple[int, int, set[str]]:
    with bagio.open_reader(bag) as r:
        return int(r.start_time), int(r.end_time), set(r.topics)


def find_tf_bags(clip_bag: Path, t0: int, t1: int) -> list[tuple[Path, float]]:
    """Bags next to the clip's bag (same parent dir, plus the clip bag itself) that carry /tf or a pose topic,
    ranked by how much of [t0, t1] they cover. Returns [(bag, coverage 0..1)], best first."""
    clip_bag = Path(clip_bag)
    out = []
    for b in [clip_bag] + [p for p in bagio.find_bags(clip_bag.parent, max_depth=1) if p != clip_bag]:
        try:
            s, e, topics = bag_time_range(b)
        except Exception:
            continue
        if "/tf" not in topics and not any(t.endswith("/pose") for t in topics):
            continue
        cov = max(0, min(e, t1) - max(s, t0)) / max(t1 - t0, 1)
        if cov > 0:
            out.append((b, cov))
    return sorted(out, key=lambda x: -x[1])


def world_children(g: TfGraph, world: str = "world") -> list[str]:
    """Frames with a moving edge to `world` (mocap rigid bodies)."""
    return sorted({(set(k) - {world}).pop() for k in g.dynamic if world in k and len(k) == 2})


def guess_marker_link(links: list[str]) -> str | None:
    keys = ("mocap", "optitrack", "marker")
    cands = [l for l in links if any(k in l.lower() for k in keys)]
    cands.sort(key=lambda l: ("origin" not in l.lower(), len(l)))
    return cands[0] if cands else None
