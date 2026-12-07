"""Time-offset estimation by cross-correlation of motion signals, with sub-sample peak refinement."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class SyncResult:
    offset_s: float        # t_ref = t_stream + offset
    peak: float            # normalised correlation at the offset (1 = identical shape)
    curvature: float       # -d2c/dlag2 at the peak (1/s^2): sharper = better determined
    n: int                 # grid samples used

    def text(self) -> str:
        sigma = (1 / np.sqrt(self.curvature * self.n) * 1000) if self.curvature > 0 and self.n else float("nan")
        return f"{self.offset_s * 1000:+.1f} ms (corr {self.peak:.3f}, ~±{sigma:.1f} ms)"


def _interp(t_grid: np.ndarray, t: np.ndarray, x: np.ndarray) -> np.ndarray:
    return np.stack([np.interp(t_grid, t, x[:, k]) for k in range(x.shape[1])], 1)


def xcorr_offset(t_ref: np.ndarray, x_ref: np.ndarray, t_s: np.ndarray, x_s: np.ndarray, max_lag_s: float = 1.0,
                 grid_hz: float = 200.0, center_s: float = 0.0, weight: np.ndarray | None = None,
                 ref_valid: np.ndarray | None = None) -> SyncResult:
    """Offset o (seconds) maximising the correlation of x_ref(t) with x_s(t - o): t_ref = t_s + o.

    t_* are int64 ns; x_* (N,) or (N, D). Each channel is z-scored over the overlap, so channels with different units
    (m/s, rad/s) weigh equally; `weight` (D,) reweights them. Coarse search on a 5 ms lag grid around `center_s`,
    then a parabola through the three best 0.5 ms lags. `ref_valid` (len(t_ref) bool) drops reference samples
    (e.g. mocap dropouts) from the grid."""
    x_ref = np.asarray(x_ref, float).reshape(len(t_ref), -1)
    x_s = np.asarray(x_s, float).reshape(len(t_s), -1)
    D = x_ref.shape[1]
    w = np.ones(D) if weight is None else np.asarray(weight, float)
    lo = max(t_ref[0], t_s[0] + int((center_s + max_lag_s) * 1e9))
    hi = min(t_ref[-1], t_s[-1] + int((center_s - max_lag_s) * 1e9))
    if hi - lo < 5e9:
        raise ValueError("streams overlap for less than 5 s")
    grid = np.arange(lo, hi, int(1e9 / grid_hz), dtype=np.int64)
    a = _interp(grid, t_ref, x_ref)
    if ref_valid is not None:
        keep = np.interp(grid, t_ref, ref_valid.astype(float)) > 0.999
        grid, a = grid[keep], a[keep]
    a = (a - a.mean(0)) / (a.std(0) + 1e-12)

    def corr(lag_s: float) -> float:
        b = _interp(grid - int(round(lag_s * 1e9)), t_s, x_s)
        b = (b - b.mean(0)) / (b.std(0) + 1e-12)
        return float(np.sum(w * np.mean(a * b, 0)) / np.sum(w))

    lags = center_s + np.arange(-max_lag_s, max_lag_s + 1e-9, 0.005)
    c = np.array([corr(l) for l in lags])
    l0 = lags[int(np.argmax(c))]
    fine = l0 + np.arange(-0.006, 0.0061, 0.0005)
    cf = np.array([corr(l) for l in fine])
    i = int(np.clip(np.argmax(cf), 1, len(cf) - 2))
    y0, y1, y2 = cf[i - 1], cf[i], cf[i + 1]
    h = fine[1] - fine[0]
    den = y0 - 2 * y1 + y2
    dx = 0.5 * (y0 - y2) / den if den < 0 else 0.0
    off = float(fine[i] + np.clip(dx, -1, 1) * h)
    curv = float(-den / h ** 2) if den < 0 else 0.0
    return SyncResult(off, float(y1 - 0.25 * (y0 - y2) * dx), curv, len(grid))
