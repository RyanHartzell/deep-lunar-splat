"""Frame + mask/prompt overlay, encoded as a JPEG data URL for the NiceGUI image element."""

from __future__ import annotations

import base64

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
