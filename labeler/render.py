"""Frame + mask/prompt overlay, encoded as a JPEG data URL for the NiceGUI image element."""

from __future__ import annotations

import base64
from dataclasses import dataclass

import cv2
import numpy as np

from .prompts import Prompt

ALPHA = 0.45
DISPLAY_MAX_W = 1280  # larger frames are downscaled for the browser; clicks are scaled back


def display_scale(w: int) -> float:
    return min(1.0, DISPLAY_MAX_W / w)


def overlay(rgb: np.ndarray, masks: dict[int, np.ndarray], colors: dict[int, tuple], labels: dict[int, str],
            prompts: list[Prompt], active: int | None, show_masks: bool = True) -> np.ndarray:
    out = rgb.copy()
    if show_masks:
        for oid, m in masks.items():
            c = np.array(colors.get(oid, (255, 255, 255)), np.float32)
            a = ALPHA if active is None or oid == active else ALPHA * 0.6
            out[m] = (out[m] * (1 - a) + c * a).astype(np.uint8)
        for oid, m in masks.items():
            cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(out, cs, -1, colors.get(oid, (255, 255, 255)), 3 if oid == active else 1, cv2.LINE_AA)
            ys, xs = np.nonzero(m)
            if len(xs):
                _text(out, labels.get(oid, str(oid)), (int(xs.min()), max(int(ys.min()) - 4, 12)), colors.get(oid))
    r = max(4, rgb.shape[1] // 160)
    for p in prompts:
        col = colors.get(p.obj_id, (255, 255, 255))
        if p.kind == "box":
            x0, y0, x1, y1 = map(int, p.xy)
            cv2.rectangle(out, (x0, y0), (x1, y1), col, 2 if p.obj_id == active else 1, cv2.LINE_AA)
        else:
            c = (int(p.xy[0]), int(p.xy[1]))
            cv2.circle(out, c, r + 2, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(out, c, r, (40, 200, 60) if p.positive else (230, 40, 40), -1, cv2.LINE_AA)
            if not p.positive:
                cv2.line(out, (c[0] - r + 1, c[1]), (c[0] + r - 1, c[1]), (255, 255, 255), 2)
    return out


def _text(img, s, org, color):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, 0.5, color or (255, 255, 255), 1, cv2.LINE_AA)


def to_data_url(rgb: np.ndarray, quality: int = 88) -> str:
    s = display_scale(rgb.shape[1])
    if s < 1.0:
        rgb = cv2.resize(rgb, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


# ---------------- object timeline heatmap ----------------
TL_TARGET_W = 1200     # timeline image width in pixels (frames are stretched to roughly this)
TL_LABEL_W = 110       # left margin for row labels
TL_BG = (52, 52, 52)          # inside an object's tracked range, no mask
TL_OUT = (22, 22, 22)         # outside its range (hatched)
TL_HATCH = (40, 40, 40)


@dataclass
class TimelineGeom:
    n: int                 # frames
    cw: int                # pixels per frame
    rh: int                # row height
    top: int               # y where object rows start (below the count strip)
    rows: list[int]        # object id per row
    width: int
    height: int

    def x_of(self, frame: float) -> float:
        return TL_LABEL_W + frame * self.cw

    def hit(self, x: float, y: float) -> tuple[int | None, int | None]:
        """(frame, obj_id) under image pixel (x, y); obj_id is None on the count strip / label gap."""
        f = int((x - TL_LABEL_W) // self.cw) if x >= TL_LABEL_W else None
        if f is not None:
            f = max(0, min(self.n - 1, f))
        r = int((y - self.top) // (self.rh + 1)) if y >= self.top else -1
        return f, (self.rows[r] if 0 <= r < len(self.rows) else None)


def timeline(n: int, rows: list[int], areas: dict[int, np.ndarray], colors: dict[int, tuple],
             labels: dict[int, str], ranges: dict[int, tuple[int, int]], prompted: dict[int, list[int]],
             excluded: set[int], active: int | None) -> tuple[np.ndarray, TimelineGeom]:
    """Objects x frames heatmap. Cell brightness = mask area relative to that object's largest mask;
    white ticks = prompted frames; hatched = outside the object's tracked range; dimmed rows are left out
    of propagation. The strip on top is the number of objects with a mask on each frame."""
    cw = max(1, round(TL_TARGET_W / max(n, 1)))
    rh = max(12, min(26, round(19 * (TL_LABEL_W + n * cw) / 1000)))
    strip = rh * 2
    top = strip + 4
    W, H = TL_LABEL_W + n * cw, top + max(len(rows), 1) * (rh + 1)
    img = np.full((H, W, 3), 30, np.uint8)
    xs = TL_LABEL_W + np.arange(n) * cw

    # count strip
    count = np.zeros(n, np.int32)
    for oid in rows:
        count += areas.get(oid, np.zeros(n)) > 0
    cmax = max(int(count.max()) if n else 0, 1)
    for f in range(n):
        h = int(round(strip * count[f] / cmax))
        if h:
            img[strip - h:strip, xs[f]:xs[f] + cw] = (255, 190, 60)
    _text_small(img, f"objs/frame <={cmax}", (4, strip - 3), (200, 200, 200))

    hatch = ((np.add.outer(np.arange(rh), np.arange(W)) // 3) % 3 == 0)
    for r, oid in enumerate(rows):
        y0 = top + r * (rh + 1)
        row = img[y0:y0 + rh]
        lo, hi = ranges.get(oid, (0, n - 1))
        row[:, TL_LABEL_W:] = TL_OUT
        row[hatch[:, :W] & (np.arange(W) >= TL_LABEL_W)[None, :]] = TL_HATCH
        row[:, xs[lo]:xs[hi] + cw] = TL_BG
        a = areas.get(oid, np.zeros(n, np.float32))
        amax = float(a.max()) if a.size else 0.0
        col = np.array(colors.get(oid, (255, 255, 255)), np.float32)
        for f in np.nonzero(a > 0)[0]:
            k = 0.35 + 0.65 * np.sqrt(a[f] / amax)
            row[:, xs[f]:xs[f] + cw] = (col * k + np.array(TL_BG) * (1 - k)).astype(np.uint8)
        tick = max(2, rh // 3)
        for f in prompted.get(oid, []):
            if 0 <= f < n:
                row[:tick, xs[f]:xs[f] + max(cw, 2)] = 255
                row[rh - tick:, xs[f]:xs[f] + max(cw, 2)] = 255
        if oid in excluded:
            row[:] = (row.astype(np.float32) * 0.35 + 30 * 0.65).astype(np.uint8)
        if oid == active:
            img[y0:y0 + rh, :TL_LABEL_W - 2] = (40, 70, 120)
        cv2.rectangle(img, (2, y0 + 2), (2 + rh - 5, y0 + rh - 3), tuple(int(c) for c in col), -1)
        _text_small(img, labels.get(oid, str(oid)), (rh + 2, y0 + rh - 3),
                    (120, 120, 120) if oid in excluded else (235, 235, 235), max_w=TL_LABEL_W - rh - 4)
    return img, TimelineGeom(n, cw, rh, top, list(rows), W, H)


def _text_small(img, s, org, color, max_w: int | None = None):
    scale = 0.5
    if max_w:
        while len(s) > 1 and cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0][0] > max_w:
            s = s[:-1]
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def to_png_data_url(rgb: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")
