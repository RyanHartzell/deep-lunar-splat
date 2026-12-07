"""python -m labeler [--bag-root data/rosbags] [--labels-root data/labels] [--survey-root data/surveys] [--urdf robot.urdf] ...

Opens on a start page: continue a session, or start one from a MastCam bag, a video, or MastCam + Rosey bag + survey.
"""

import argparse
import faulthandler
import time
from pathlib import Path

from nicegui import ui

from .app import Config, build
from .sam2_tracker import MODELS


def main():
    ap = argparse.ArgumentParser(prog="python -m labeler", description="SAM 2 video labeler for ROS 2 bags")
    ap.add_argument("--bag-root", type=Path, default=Path("data/rosbags"),
                    help="where the file pickers start for bags / videos (default data/rosbags)")
    ap.add_argument("--labels-root", type=Path, default=Path("data/labels"), help="clips + labels written here")
    ap.add_argument("--classes", nargs="+", default=["rock", "crater"],
                    help="closed-set classes; 'unknown' (open set) is always added")
    ap.add_argument("--model", choices=list(MODELS), default="base-plus", help="SAM 2.1 checkpoint")
    ap.add_argument("--fp32", action="store_true", help="disable bf16 autocast (slower, same masks in tests)")
    ap.add_argument("--no-rotate", action="store_true",
                    help="don't rotate frames 180 degrees on extraction (default: rotate, camera is upside down)")
    ap.add_argument("--survey-root", type=Path, default=Path("data/surveys"),
                    help="scanned for landmark surveys: dirs of rock / crater / flag bags with /pointcloud")
    ap.add_argument("--survey", "--gt-bags", type=Path, default=None, help="landmark survey dir to load on start")
    ap.add_argument("--urdf", type=Path, default=None,
                    help="robot URDF (base_link -> camera + the mocap marker origin link), for TF in the Costmap tab")
    ap.add_argument("--autosave-sec", type=float, default=15.0,
                    help="checkpoint labels.json + annotations.json this often when they changed (0 = off)")
    ap.add_argument("--video-max-width", type=int, default=1920,
                    help="video frames wider than this are downscaled on extraction (0 = full size)")
    ap.add_argument("--prop-frames", type=int, default=15,
                    help="default propagation reach, frames from the current one (capped by --max-window)")
    ap.add_argument("--max-window", type=int, default=16,
                    help="most frames SAM 2 holds / one propagation covers (bounds RAM: ~14 MB per frame)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    a.labels_root.mkdir(parents=True, exist_ok=True)
    # a hard crash (segfault in native code, ...) skips every Python handler: at least record where it happened
    crash_log = open(a.labels_root / "labeler_crash.log", "a")
    crash_log.write(f"--- labeler started {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    crash_log.flush()
    faulthandler.enable(file=crash_log, all_threads=True)
    root = build(Config(bag_root=a.bag_root.resolve(), labels_root=a.labels_root.resolve(), categories=a.classes,
                        model=a.model, bf16=not a.fp32, rotate_180=not a.no_rotate,
                        survey_root=a.survey_root.resolve(), survey=a.survey.resolve() if a.survey else None,
                        urdf=a.urdf.resolve() if a.urdf else None, autosave_sec=a.autosave_sec,
                        video_max_width=a.video_max_width, prop_frames=a.prop_frames,
                        max_window=a.max_window))
    ui.run(root, host=a.host, port=a.port, title="SAM 2 labeler", reload=False, show=not a.no_browser,
           show_welcome_message=True)


if __name__ in {"__main__", "__mp_main__"}:
    main()
