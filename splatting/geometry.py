"""Camera / point helpers shared by the stages: undistortion, raw <-> clip orientation, z-buffering, voxel grids.

Conventions (same as the labeler):
  * The *raw* camera is the one camera_info and the depth stream describe. Clip frames for `_r180` clips are the raw
    image rotated 180 degrees; the splat is trained in the raw orientation, so frames / masks are rotated back.
  * gsplat cameras are OpenCV (x right, y down, z forward); viewmat = T_cam_world.
  * Images used for training are undistorted (gsplat's pinhole model has no plumb_bob) with K_new = the optimal
    new camera matrix (alpha = 0: every output pixel valid) scaled by the scene's image scale.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Undistorter:
    K: np.ndarray            # (3, 3) raw intrinsics (distorted, full res)
    D: np.ndarray            # plumb_bob coefficients
    K_new: np.ndarray        # (3, 3) undistorted intrinsics at the output size
    size_wh: tuple[int, int]  # output (W, H)
    map1: np.ndarray
    map2: np.ndarray

    @classmethod
    def from_camera_info(cls, ci: dict, scale: float = 1.0) -> "Undistorter":
        K = np.asarray(ci["K"], float).reshape(3, 3)
        D = np.asarray(ci.get("D") or [], float)
        w, h = int(ci["width"]), int(ci["height"])
        ws, hs = int(round(w * scale)), int(round(h * scale))
        if D.size and np.any(D != 0):
            Kn, _ = cv2.getOptimalNewCameraMatrix(K, D, (w, h), 0.0, (w, h))
        else:
            Kn = K.copy()
        S = np.diag([ws / w, hs / h, 1.0])
        K_new = S @ Kn
        m1, m2 = cv2.initUndistortRectifyMap(K, D if D.size else None, None, K_new, (ws, hs), cv2.CV_32FC1)
        return cls(K, D, K_new, (ws, hs), m1, m2)

    def image(self, img: np.ndarray) -> np.ndarray:
        return cv2.remap(img, self.map1, self.map2, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    def labels(self, lab: np.ndarray) -> np.ndarray:
        """Nearest-neighbour remap for masks / id maps (bool masks come back bool)."""
        dt = lab.dtype
        src = lab.astype(np.uint8) if dt == bool else lab
        out = cv2.remap(src, self.map1, self.map2, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        return out.astype(bool) if dt == bool else out


def to_raw(img: np.ndarray, rotation_deg: int) -> np.ndarray:
    """Clip-orientation image -> raw camera orientation (and back: the 180-degree map is its own inverse)."""
    return np.ascontiguousarray(img[::-1, ::-1]) if rotation_deg == 180 else img


def zbuffer(pts_cam: np.ndarray, K: np.ndarray, size_wh: tuple[int, int]) -> np.ndarray:
    """Nearest z per pixel of points (M, 3) in the camera frame projected with pinhole K. 0 = no point."""
    w, h = size_wh
    z = pts_cam[:, 2]
    ok = z > 0.05
    p, z = pts_cam[ok], z[ok]
    u = np.floor(K[0, 0] * p[:, 0] / z + K[0, 2]).astype(np.int64)
    v = np.floor(K[1, 1] * p[:, 1] / z + K[1, 2]).astype(np.int64)
    inside = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    zb = np.full((h, w), np.inf, np.float32)
    np.minimum.at(zb, (v[inside], u[inside]), z[inside].astype(np.float32))
    zb[~np.isfinite(zb)] = 0
    return zb


def fill_small_holes(depth: np.ndarray, k: int = 3) -> np.ndarray:
    """Fill pixel-sized holes (from projecting a lower-res depth image) with the nearest valid depth around them."""
    if k <= 1:
        return depth
    big = np.where(depth > 0, depth, 1e6).astype(np.float32)
    er = cv2.erode(big, np.ones((k, k), np.uint8))
    return np.where((depth <= 0) & (er < 1e6), er, depth).astype(np.float32)


def backproject(depth: np.ndarray, K: np.ndarray, T_wc: np.ndarray, stride: int = 1):
    """Depth map (H, W) metres -> world points (M, 3) and their pixel (v, u) indices."""
    h, w = depth.shape
    v, u = np.mgrid[0:h:stride, 0:w:stride]
    z = depth[v, u]
    ok = z > 0
    v, u, z = v[ok], u[ok], z[ok].astype(np.float64)
    pc = np.stack([(u + 0.5 - K[0, 2]) / K[0, 0] * z, (v + 0.5 - K[1, 2]) / K[1, 1] * z, z], 1)
    return pc @ T_wc[:3, :3].T + T_wc[:3, 3], v, u


# ---------------- voxel accumulation (exact running means across views) ----------------
_OFF = 1 << 20  # voxel index offset: packs 3 x 21-bit signed indices into one int64


def voxel_keys(xyz: np.ndarray, voxel: float) -> np.ndarray:
    ijk = np.floor(xyz / voxel).astype(np.int64) + _OFF
    return (ijk[:, 0] << 42) | (ijk[:, 1] << 21) | ijk[:, 2]


class VoxelAccumulator:
    """Running per-voxel sums of points (xyz, rgb), a minimum footprint and the number of views that saw the voxel.
    Merging is exact (sums + counts), so views can be added one at a time with bounded memory."""

    def __init__(self, voxel: float):
        self.voxel = voxel
        self.keys = np.zeros(0, np.int64)
        self.sxyz = np.zeros((0, 3))
        self.srgb = np.zeros((0, 3))
        self.n = np.zeros(0, np.int64)
        self.fp = np.zeros(0, np.float32)
        self.views = np.zeros(0, np.int32)

    def add(self, xyz: np.ndarray, rgb: np.ndarray, footprint: np.ndarray):
        if not len(xyz):
            return
        k = voxel_keys(xyz, self.voxel)
        uk, inv = np.unique(k, return_inverse=True)
        m = len(uk)
        sx = np.stack([np.bincount(inv, xyz[:, i], m) for i in range(3)], 1)
        sc = np.stack([np.bincount(inv, rgb[:, i].astype(np.float64), m) for i in range(3)], 1)
        n = np.bincount(inv, minlength=m)
        fp = np.full(m, np.inf, np.float32)
        np.minimum.at(fp, inv, footprint.astype(np.float32))
        keys = np.concatenate([self.keys, uk])
        allk, inv2 = np.unique(keys, return_inverse=True)
        M = len(allk)

        def merge(a, b, agg="sum"):
            out = np.zeros((M,) + a.shape[1:], a.dtype if agg == "sum" else np.float32)
            if agg == "min":
                out[:] = np.inf
                np.minimum.at(out, inv2, np.concatenate([a, b]))
            else:
                np.add.at(out, inv2, np.concatenate([a, b]))
            return out

        self.sxyz, self.srgb = merge(self.sxyz, sx), merge(self.srgb, sc)
        self.n = merge(self.n, n)
        self.fp = merge(self.fp, fp, "min")
        self.views = merge(self.views, np.ones(m, np.int32))
        self.keys = allk

    def __len__(self):
        return len(self.keys)

    def result(self) -> dict[str, np.ndarray]:
        n = np.maximum(self.n, 1)[:, None]
        return {"xyz": (self.sxyz / n).astype(np.float32), "rgb": (self.srgb / n).astype(np.float32),
                "footprint": self.fp.astype(np.float32), "n_points": self.n.astype(np.int32),
                "n_views": self.views.astype(np.int32)}


def point_in_polygon(xy: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """Even-odd test of points (M, 2) against a polygon (K, 2)."""
    x, y = xy[:, 0], xy[:, 1]
    inside = np.zeros(len(xy), bool)
    px, py = poly[:, 0], poly[:, 1]
    j = len(poly) - 1
    for i in range(len(poly)):
        cross = ((py[i] > y) != (py[j] > y)) & (x < (px[j] - px[i]) * (y - py[i]) / (py[j] - py[i] + 1e-12) + px[i])
        inside ^= cross
        j = i
    return inside


def grow_polygon(poly: np.ndarray, pad: float) -> np.ndarray:
    """Push each polygon vertex `pad` metres away from the centroid (approximate offset, fine for convex flags)."""
    if not pad or not len(poly):
        return poly
    c = poly.mean(0)
    d = poly - c
    r = np.linalg.norm(d, axis=1, keepdims=True)
    return c + d * (r + pad) / np.maximum(r, 1e-9)
