"""World-space chunking so training and rendering stay inside a fixed VRAM budget.

Partition: an adaptive octree over the seed points. A node splits (in two along every axis whose extent is at least
2 * min_size, so flat ground scenes become a quadtree in x / y) until it holds at most `max_seeds` seeds. Leaves
are the chunks; their boxes tile the scene without overlap ("core" boxes).

Training a chunk (VastGaussian / CityGS-style block training, made exact by the depth):
  * Gaussians: seeds inside the core box grown by `halo` metres, so content just across the border can occlude /
    fill border pixels.
  * Pixels: only those whose aligned-depth world point falls in the core box grown by `halo / 2`. The metric depth
    says which surface each pixel sees, so a chunk is never asked to explain pixels that belong to another chunk.
  * Views: those with at least `min_view_frac` of their pixels in that mask.
After training only Gaussians whose centres are inside the core box are kept, so the chunks merge without seams or
duplicates. At render time chunks are frustum-culled and only visible ones are moved to the GPU.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .geometry import backproject

PARTITION_JSON = "partition.json"


@dataclass
class Chunk:
    id: int
    lo: list
    hi: list
    n_seeds: int
    views: list = field(default_factory=list)         # scene view indices assigned to this chunk
    view_frac: list = field(default_factory=list)     # fraction of each assigned view's pixels in the chunk

    def grown(self, pad: float) -> tuple[np.ndarray, np.ndarray]:
        return np.asarray(self.lo) - pad, np.asarray(self.hi) + pad

    def contains(self, xyz: np.ndarray, pad: float = 0.0) -> np.ndarray:
        lo, hi = self.grown(pad)
        return np.all((xyz >= lo) & (xyz < hi), axis=-1)


def octree(xyz: np.ndarray, max_seeds: int, min_size: float, lo=None, hi=None) -> list[tuple[np.ndarray, np.ndarray, int]]:
    """Leaves (lo, hi, count) of an adaptive octree over points."""
    if lo is None:
        lo, hi = xyz.min(0) - 1e-3, xyz.max(0) + 1e-3
    out = []

    def rec(idx: np.ndarray, lo: np.ndarray, hi: np.ndarray):
        ext = hi - lo
        axes = np.nonzero(ext >= 2 * min_size)[0]
        if len(idx) <= max_seeds or not len(axes):
            if len(idx):
                out.append((lo, hi, len(idx)))
            return
        mid = (lo + hi) / 2
        p = xyz[idx]
        code = np.zeros(len(idx), np.int64)
        for b, a in enumerate(axes):
            code |= (p[:, a] >= mid[a]).astype(np.int64) << b
        for c in range(1 << len(axes)):
            clo, chi = lo.copy(), hi.copy()
            for b, a in enumerate(axes):
                if (c >> b) & 1:
                    clo[a] = mid[a]
                else:
                    chi[a] = mid[a]
            rec(idx[code == c], clo, chi)

    rec(np.arange(len(xyz)), np.asarray(lo, float), np.asarray(hi, float))
    return out


@dataclass
class Partition:
    chunks: list[Chunk]
    halo: float
    max_seeds: int
    min_size: float

    def save(self, root: Path):
        (Path(root) / PARTITION_JSON).write_text(json.dumps(
            {"halo": self.halo, "max_seeds": self.max_seeds, "min_size": self.min_size,
             "chunks": [asdict(c) for c in self.chunks]}, indent=1))

    @classmethod
    def load(cls, root: Path) -> "Partition":
        d = json.loads((Path(root) / PARTITION_JSON).read_text())
        return cls([Chunk(**c) for c in d["chunks"]], d["halo"], d["max_seeds"], d["min_size"])

    def chunk_of(self, xyz: np.ndarray) -> np.ndarray:
        """Index of the chunk whose core box holds each point (-1 = none)."""
        out = np.full(len(xyz), -1, np.int64)
        for i, c in enumerate(self.chunks):
            out[(out < 0) & c.contains(xyz)] = i
        return out


def build_partition(scene, max_seeds: int = 600_000, min_size: float = 1.0, halo: float = 0.5,
                    min_view_frac: float = 0.02, log=print) -> Partition:
    seeds = scene.seeds()
    xyz = seeds["xyz"].astype(np.float64)
    leaves = octree(xyz, max_seeds, min_size)
    chunks = [Chunk(i, lo.tolist(), hi.tolist(), int(n)) for i, (lo, hi, n) in enumerate(leaves)]
    part = Partition(chunks, halo, max_seeds, min_size)
    assign_views(scene, part, min_view_frac)
    for c in chunks:
        log(f"  chunk {c.id}: {c.n_seeds:,} seeds, box {np.round(c.lo, 2).tolist()} .. {np.round(c.hi, 2).tolist()}, "
            f"{len(c.views)} views")
    return part


def assign_views(scene, part: Partition, min_view_frac: float = 0.02):
    K = scene.K
    w, h = scene.size_wh
    for c in part.chunks:
        c.views, c.view_frac = [], []
    for v in scene.views:
        if not v.has_depth:
            continue
        pw, _, _ = backproject(scene.mask_depth(v.idx), K, scene.T_wc(v.idx), stride=4)
        if not len(pw):
            continue
        total = (h // 4 + 1) * (w // 4 + 1)
        for c in part.chunks:
            frac = float(c.contains(pw, part.halo / 2).sum()) / total
            if frac >= min_view_frac:
                c.views.append(v.idx)
                c.view_frac.append(round(frac, 4))


def chunk_pixel_mask(depth: np.ndarray, K: np.ndarray, T_wc: np.ndarray, chunk: Chunk, pad: float) -> np.ndarray:
    """Pixels whose depth point falls in the chunk's core box grown by pad (H, W) bool."""
    m = np.zeros(depth.shape, bool)
    pw, v, u = backproject(depth, K, T_wc, stride=1)
    if len(pw):
        m[v, u] = chunk.contains(pw, pad)
    return m


def frustum_visible(lo: np.ndarray, hi: np.ndarray, T_cw: np.ndarray, K: np.ndarray, size_wh, far: float = 50.0) -> bool:
    """Conservative test: does the box (corners) intersect the view frustum? Checks the 8 corners against the 4 side
    planes and near / far; a box is culled only if all corners are outside the same plane."""
    w, h = size_wh
    c = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    p = c @ T_cw[:3, :3].T + T_cw[:3, 3]
    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    l, r = (0 - K[0, 2]) / K[0, 0], (w - K[0, 2]) / K[0, 0]
    t, b = (0 - K[1, 2]) / K[1, 1], (h - K[1, 2]) / K[1, 1]
    planes_out = [z < 0.01, z > far, x < l * z, x > r * z, y < t * z, y > b * z]
    return not any(o.all() for o in planes_out)
