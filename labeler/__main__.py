"""python -m labeler [--bag-root data/rosbags] [--labels-root data/labels] [--classes rock crater] ..."""

import argparse
from pathlib import Path

from nicegui import ui

from .app import Config, build
from .sam2_tracker import MODELS


def main():
    ap = argparse.ArgumentParser(prog="python -m labeler", description="SAM 2 video labeler for ROS 2 bags")
    ap.add_argument("--bag-root", type=Path, default=Path("data/rosbags"), help="scanned for bags (default data/rosbags)")
    ap.add_argument("--labels-root", type=Path, default=Path("data/labels"), help="clips + labels written here")
    ap.add_argument("--classes", nargs="+", default=["rock", "crater"],
                    help="closed-set classes; 'unknown' (open set) is always added")
    ap.add_argument("--model", choices=list(MODELS), default="base-plus", help="SAM 2.1 checkpoint")
    ap.add_argument("--fp32", action="store_true", help="disable bf16 autocast (slower, same masks in tests)")
    ap.add_argument("--no-rotate", action="store_true",
                    help="don't rotate frames 180 degrees on extraction (default: rotate, camera is upside down)")
    ap.add_argument("--gt-bags", type=Path, default=None, help="GT rock/crater bags (projected-GT source, stub)")
    ap.add_argument("--urdf", type=Path, default=None, help="robot URDF (projected-GT source, stub)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    a.labels_root.mkdir(parents=True, exist_ok=True)
    root = build(Config(bag_root=a.bag_root.resolve(), labels_root=a.labels_root.resolve(), categories=a.classes,
                        model=a.model, bf16=not a.fp32, rotate_180=not a.no_rotate, gt_bags=a.gt_bags, urdf=a.urdf))
    ui.run(root, host=a.host, port=a.port, title="Rosbag SAM 2 labeler", reload=False, show=not a.no_browser,
           show_welcome_message=True)


if __name__ in {"__main__", "__mp_main__"}:
    main()
