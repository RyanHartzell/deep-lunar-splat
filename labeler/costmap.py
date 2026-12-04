"""A 2-D costmap (x / y in the survey frame, usually `world`) built from surveyed landmarks.

Rocks and craters (and optionally flags, which are physical poles) are disc obstacles of a per-kind radius, which a
landmark can override. Costs follow nav2's inflation layer:

    distance to the nearest obstacle edge d     cost
    d <= 0                                      254  lethal (inside the hazard)
    0 < d <= robot_radius                       253  inscribed (robot centre here = collision)
    robot_radius < d <= inflation_radius        252 * exp(-cost_scaling * (d - robot_radius))
    farther                                     0

Flags mark the workspace boundary: the polygon through the flags, ordered by angle around their centroid
(equals their convex hull when the flags are in convex position), grown by `workspace_pad` metres. Cells outside it
get `outside` ("lethal" 254, "unknown" 255, or "free" = no change).

Saved as nav2 map_server files (costmap.png + costmap.yaml, `mode: scale`), the raw uint8 grid (costmap.npy,
255 = unknown), and costmap.json (parameters + landmarks with their edits) so a survey's edits are restored.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .landmarks import Landmark

LETHAL, INSCRIBED, UNKNOWN = 254, 253, 255
OUTSIDE_MODES = ("lethal", "unknown", "free")


@dataclass
class CostmapParams:
    resolution: float = 0.05                        # m / cell
    radius: dict = field(default_factory=lambda: {"rock": 0.25, "crater": 0.75, "flag": 0.10, "other": 0.25})
    flags_are_obstacles: bool = True
    robot_radius: float = 0.35                      # inscribed radius of the rover (m)
    inflation_radius: float = 1.0                   # cost falls to 0 this far from an obstacle edge (m)
    cost_scaling: float = 3.0
    workspace_from_flags: bool = True
    workspace_pad: float = 0.0                      # grow (+) / shrink (-) the flag polygon (m)
    outside: str = "lethal"                         # lethal / unknown / free
    margin: float = 1.0                             # map extends this far past every landmark (m)

    def radius_of(self, lm: Landmark) -> float:
        return float(lm.radius if lm.radius is not None else self.radius.get(lm.kind, self.radius.get("other", 0.25)))


@dataclass
class Costmap:
    cost: np.ndarray            # (H, W) uint8, row 0 = max y (image / map_server convention)
    origin: tuple[float, float] # world (x, y) of the bottom-left corner of cell (H-1, 0)
    resolution: float
    workspace: np.ndarray       # (K, 2) polygon in world xy (empty if none)

    @property
    def shape(self) -> tuple[int, int]:
        return self.cost.shape

    @property
    def extent(self) -> tuple[float, float, float, float]:
        h, w = self.cost.shape
        x0, y0 = self.origin
        return x0, x0 + w * self.resolution, y0, y0 + h * self.resolution

    def world_to_cell(self, xy: np.ndarray) -> np.ndarray:
        """(..., 2) world xy -> (..., 2) continuous (col, row) pixel coords."""
        xy = np.asarray(xy, np.float64)
        h = self.cost.shape[0]
        return np.stack([(xy[..., 0] - self.origin[0]) / self.resolution,
                         h - (xy[..., 1] - self.origin[1]) / self.resolution], -1)

    def cell_to_world(self, cr: np.ndarray) -> np.ndarray:
        cr = np.asarray(cr, np.float64)
        h = self.cost.shape[0]
        return np.stack([self.origin[0] + cr[..., 0] * self.resolution,
                         self.origin[1] + (h - cr[..., 1]) * self.resolution], -1)

    def cost_at(self, xy) -> int:
        c, r = self.world_to_cell(np.asarray(xy, float)).astype(int)
        h, w = self.cost.shape
        return int(self.cost[r, c]) if 0 <= r < h and 0 <= c < w else UNKNOWN


def workspace_polygon(landmarks: list[Landmark]) -> np.ndarray:
    flags = np.array([l.xyz[:2] for l in landmarks if l.kind == "flag" and l.include], np.float64).reshape(-1, 2)
    if len(flags) < 3:
        return np.zeros((0, 2))
    c = flags.mean(0)
    return flags[np.argsort(np.arctan2(flags[:, 1] - c[1], flags[:, 0] - c[0]))]


def obstacles(landmarks: list[Landmark], p: CostmapParams) -> list[tuple[np.ndarray, float, Landmark]]:
    return [(np.asarray(l.xyz[:2], float), p.radius_of(l), l) for l in landmarks
            if l.include and (l.kind != "flag" or p.flags_are_obstacles)]


def build(landmarks: list[Landmark], p: CostmapParams) -> Costmap:
    lms = [l for l in landmarks if l.include]
    if not lms:
        return Costmap(np.zeros((1, 1), np.uint8), (0.0, 0.0), p.resolution, np.zeros((0, 2)))
    xy = np.array([l.xyz[:2] for l in lms])
    reach = max([p.radius_of(l) for l in lms]) + p.inflation_radius + max(p.margin, p.workspace_pad, 0)
    lo, hi = xy.min(0) - reach, xy.max(0) + reach
    res = p.resolution
    w, h = int(np.ceil((hi[0] - lo[0]) / res)), int(np.ceil((hi[1] - lo[1]) / res))
    cm = Costmap(np.zeros((h, w), np.uint8), (float(lo[0]), float(lo[1])), res, workspace_polygon(lms))
    cols, rows = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    world = cm.cell_to_world(np.stack([cols, rows], -1))

    d = np.full((h, w), np.inf)
    for c, r, _ in obstacles(lms, p):
        d = np.minimum(d, np.hypot(world[..., 0] - c[0], world[..., 1] - c[1]) - r)
    cost = np.zeros((h, w), np.float64)
    infl = (d > p.robot_radius) & (d <= p.inflation_radius)
    cost[infl] = 252 * np.exp(-p.cost_scaling * (d[infl] - p.robot_radius))
    cost[(d > 0) & (d <= p.robot_radius)] = INSCRIBED
    cost[d <= 0] = LETHAL
    cost = np.rint(cost).astype(np.uint8)

    if p.workspace_from_flags and len(cm.workspace) >= 3 and p.outside != "free":
        inside = np.zeros((h, w), np.uint8)
        poly = (cm.world_to_cell(cm.workspace) - 0.5) * 8  # cell centres sit at integer pixel coords for OpenCV
        cv2.fillPoly(inside, [np.round(poly).astype(np.int32)], 1, cv2.LINE_8, 3)
        if p.workspace_pad:
            k = int(round(abs(p.workspace_pad) / res))
            src = 1 - inside if p.workspace_pad > 0 else inside
            dist = cv2.distanceTransform(src, cv2.DIST_L2, 5)
            inside = np.where(p.workspace_pad > 0, (inside > 0) | (dist <= k), (inside > 0) & (dist > k)).astype(np.uint8)
        out = inside == 0
        cost[out] = LETHAL if p.outside == "lethal" else UNKNOWN
    cm.cost = cost
    return cm


# ---------------- rendering ----------------
def render(cm: Costmap, scale: int = 1) -> np.ndarray:
    """RGB image of the costmap (row 0 = +y top). free = dark grey, inflation = amber ramp, inscribed = orange,
    lethal = red, unknown = near-black hatch."""
    c = cm.cost.astype(np.float32)
    img = np.empty(cm.cost.shape + (3,), np.float32)
    img[:] = (46, 48, 52)
    infl = (c > 0) & (c < INSCRIBED)
    k = (c[infl] / 252.0)[:, None]
    img[infl] = (1 - k) * np.array([46, 48, 52]) + k * np.array([235, 170, 40])
    img[c == INSCRIBED] = (240, 110, 30)
    img[c == LETHAL] = (200, 40, 40)
    unk = c == UNKNOWN
    if unk.any():
        hh, ww = cm.cost.shape
        hatch = ((np.add.outer(np.arange(hh), np.arange(ww)) // 2) % 4 == 0)
        img[unk] = np.where(hatch[unk][:, None], 40, 22)
    img = img.astype(np.uint8)
    if scale != 1:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    return img


# ---------------- persistence ----------------
def save(cm: Costmap, landmarks: list[Landmark], p: CostmapParams, out_dir: Path, survey: str = "") -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # map_server "scale" mode, negate 0: occupancy = (255 - pixel) / 255, so lethal is black
    pgm = np.where(cm.cost == UNKNOWN, 205, 255 - np.rint(cm.cost.astype(np.float32) * 255 / LETHAL)).astype(np.uint8)
    cv2.imwrite(str(out_dir / "costmap.png"), pgm)
    np.save(out_dir / "costmap.npy", cm.cost)
    (out_dir / "costmap.yaml").write_text(
        "image: costmap.png\n"
        f"resolution: {cm.resolution}\n"
        f"origin: [{cm.origin[0]:.6f}, {cm.origin[1]:.6f}, 0.0]\n"
        "negate: 0\noccupied_thresh: 0.99\nfree_thresh: 0.01\nmode: scale\n"
        "# costmap.npy holds the uint8 nav2 costs (0 free .. 252 inflated, 253 inscribed, 254 lethal, 255 unknown)\n")
    (out_dir / "costmap.json").write_text(json.dumps({
        "saved_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "survey": survey, "params": asdict(p),
        "origin": list(cm.origin), "resolution": cm.resolution, "shape": list(cm.cost.shape),
        "workspace": cm.workspace.tolist(), "landmarks": [l.to_dict() for l in landmarks]}, indent=1))
    return out_dir


def load_edits(out_dir: Path) -> tuple[CostmapParams | None, dict[str, dict]]:
    """Saved params and per-landmark edits ({name: {kind, radius, include}}) from a previous save."""
    f = Path(out_dir) / "costmap.json"
    if not f.is_file():
        return None, {}
    d = json.loads(f.read_text())
    p = CostmapParams(**{k: v for k, v in d.get("params", {}).items() if k in CostmapParams.__dataclass_fields__})
    edits = {l["name"]: {k: l.get(k) for k in ("kind", "radius", "include")} for l in d.get("landmarks", [])}
    return p, edits
