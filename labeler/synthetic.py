"""Write a small synthetic ROS 2 Jazzy bag (lunar-ish terrain with drifting rocks + craters) for testing.

    python -m labeler.synthetic data/rosbags/synthetic_lunar --frames 60

Topics: /camera/image_raw (sensor_msgs/Image rgb8), /camera/image_raw/compressed (CompressedImage jpeg),
/camera/camera_info. Ground-truth instance masks go to <out>_gt/ (uint16 PNG, ids match `objects.json`).
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
from rosbags.rosbag2 import StoragePlugin, Writer
from rosbags.typesys import Stores, get_typestore

W, H = 640, 480
FPS = 10


def _scene(rng, n_rocks=4, n_craters=3):
    objs = []
    for i in range(n_rocks):
        objs.append({"id": len(objs) + 1, "category": "rock", "x": rng.uniform(120, 520), "y": rng.uniform(200, 440),
                     "rx": rng.uniform(18, 40), "ry": rng.uniform(12, 26), "shade": rng.uniform(150, 210)})
    for i in range(n_craters):
        objs.append({"id": len(objs) + 1, "category": "crater", "x": rng.uniform(100, 540), "y": rng.uniform(180, 430),
                     "rx": rng.uniform(35, 60), "ry": rng.uniform(15, 25), "shade": 0})
    return objs


def render(objs, t, base):
    img = base.copy()
    gt = np.zeros((H, W), np.uint16)
    dx, dy = -2.0 * t, 1.0 * t  # rover drives forward-left: everything drifts down-left
    for o in sorted(objs, key=lambda o: o["category"] != "crater"):  # craters under rocks
        c = (int(o["x"] + dx), int(o["y"] + dy))
        ax = (int(o["rx"]), int(o["ry"]))
        m = np.zeros((H, W), np.uint8)
        cv2.ellipse(m, c, ax, 0, 0, 360, 1, -1)
        if o["category"] == "crater":
            cv2.ellipse(img, c, ax, 0, 0, 360, (70, 70, 72), -1)
            cv2.ellipse(img, (c[0] + 4, c[1] + 3), (ax[0] - 6, ax[1] - 4), 0, 0, 360, (45, 45, 48), -1)
            cv2.ellipse(img, c, ax, 0, 200, 340, (190, 190, 185), 3)  # sunlit rim
        else:
            s = int(o["shade"])
            cv2.ellipse(img, c, ax, 0, 0, 360, (s, s - 5, s - 12), -1)
            cv2.ellipse(img, (c[0] - ax[0] // 3, c[1] - ax[1] // 3), (ax[0] // 2, ax[1] // 2), 0, 0, 360,
                        (min(s + 40, 255),) * 3, -1)
            shadow = np.zeros((H, W), np.uint8)
            cv2.ellipse(shadow, (c[0] + ax[0] // 2, c[1] + ax[1]), (ax[0], ax[1] // 3), 0, 0, 360, 1, -1)
            img[(shadow > 0) & (m == 0)] = (30, 30, 32)
        gt[m > 0] = o["id"]
    return img, gt


def write_bag(out: Path, frames: int = 60, seed: int = 0) -> Path:
    out = Path(out)
    gt_dir = out.parent / f"{out.name}_gt"
    for p in (out, gt_dir):
        if p.exists():
            shutil.rmtree(p)
    gt_dir.mkdir(parents=True)
    rng = np.random.default_rng(seed)
    ts = get_typestore(Stores.ROS2_JAZZY)
    Image_, CImage, CamInfo = (ts.types[f"sensor_msgs/msg/{n}"] for n in ("Image", "CompressedImage", "CameraInfo"))
    Header, Time = ts.types["std_msgs/msg/Header"], ts.types["builtin_interfaces/msg/Time"]
    RoI = ts.types["sensor_msgs/msg/RegionOfInterest"]

    noise = rng.normal(0, 1, (H // 8, W // 8)).astype(np.float32)
    base = cv2.resize(noise, (W, H), interpolation=cv2.INTER_CUBIC)
    base = np.clip(120 + 18 * base + rng.normal(0, 6, (H, W)), 0, 255).astype(np.uint8)
    base = np.dstack([base, base, (base * 0.97).astype(np.uint8)])
    base[: H // 4] = 0  # black lunar sky
    objs = _scene(rng)

    K = [500.0, 0, W / 2, 0, 500.0, H / 2, 0, 0, 1]
    with Writer(out, version=9, storage_plugin=StoragePlugin.MCAP) as w:
        c_raw = w.add_connection("/camera/image_raw", Image_.__msgtype__, typestore=ts)
        c_cmp = w.add_connection("/camera/image_raw/compressed", CImage.__msgtype__, typestore=ts)
        c_info = w.add_connection("/camera/camera_info", CamInfo.__msgtype__, typestore=ts)
        t0 = 1_700_000_000 * 10**9
        for i in range(frames):
            t = t0 + i * 10**9 // FPS
            hdr = Header(stamp=Time(sec=t // 10**9, nanosec=t % 10**9), frame_id="camera_optical_frame")
            img, gt = render(objs, i, base)
            cv2.imwrite(str(gt_dir / f"{i:06d}.png"), gt)
            msg = Image_(header=hdr, height=H, width=W, encoding="rgb8", is_bigendian=0, step=W * 3,
                         data=np.ascontiguousarray(img).reshape(-1))
            w.write(c_raw, t, ts.serialize_cdr(msg, msg.__msgtype__))
            ok, jpg = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            cm = CImage(header=hdr, format="rgb8; jpeg compressed bgr8", data=jpg.reshape(-1))
            w.write(c_cmp, t, ts.serialize_cdr(cm, cm.__msgtype__))
            info = CamInfo(header=hdr, height=H, width=W, distortion_model="plumb_bob", d=np.zeros(5),
                           k=np.array(K), r=np.eye(3).reshape(-1), p=np.array(K[:3] + [0] + K[3:6] + [0] + K[6:] + [0]),
                           binning_x=0, binning_y=0, roi=RoI(x_offset=0, y_offset=0, height=0, width=0, do_rectify=False))
            w.write(c_info, t, ts.serialize_cdr(info, info.__msgtype__))
    (gt_dir / "objects.json").write_text(json.dumps(
        [{k: o[k] for k in ("id", "category", "x", "y")} | {"dx_per_frame": -2.0, "dy_per_frame": 1.0} for o in objs], indent=1))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("--frames", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    print(write_bag(a.out, a.frames, a.seed))
