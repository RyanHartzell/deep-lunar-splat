"""python -m rigcalib <session dir> [--alias a=b] [--marker-link L] [--out rig_calib.json]

Estimates Δ (true rover body vs mocap+URDF), the clock offsets of IMU / odometry / camera colour+depth against
the mocap poses, and the camera mount vs the URDF; writes <rover bag dir>/rig_calib.json (see rigcalib/__init__.py).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .estimate import calibrate, default_out


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m rigcalib", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session", type=Path, nargs="?", help="dir with the rover bag and the camera bag")
    ap.add_argument("--rover-bag", type=Path)
    ap.add_argument("--camera-bag", type=Path)
    ap.add_argument("--color-topic", help="default: the colour image topic of the camera bag")
    ap.add_argument("--urdf", type=Path, help="default: /robot_description from the rover bag")
    ap.add_argument("--alias", action="append", default=[], metavar="A=B",
                    help="identity edge, e.g. realsense_front_link=realsense_link (repeatable)")
    ap.add_argument("--mocap-body")
    ap.add_argument("--marker-link")
    ap.add_argument("--base-frame", default="base_link")
    ap.add_argument("--imu-topic", default="/imu/data")
    ap.add_argument("--odom-topic")
    ap.add_argument("--vo-step", type=int, default=3, help="start a visual-odometry pair every N colour frames")
    ap.add_argument("--out", type=Path, help="default: <rover bag dir>/rig_calib.json")
    ap.add_argument("--dry-run", action="store_true", help="print, don't write")
    a = ap.parse_args(argv)
    if a.session is None and (a.rover_bag is None or a.camera_bag is None):
        ap.error("give a session dir, or both --rover-bag and --camera-bag")
    sys.stdout.reconfigure(line_buffering=True)
    cal = calibrate(a.session, a.rover_bag, a.camera_bag, a.color_topic, a.urdf, a.alias, a.mocap_body,
                    a.marker_link, a.base_frame, imu_topic=a.imu_topic, odom_topic=a.odom_topic, vo_step=a.vo_step)
    print()
    print(cal.summary())
    for n in cal.notes:
        print("!!", n)
    if not a.dry_run:
        out = cal.save(a.out or default_out(cal))
        print(f"-> {out}")


if __name__ == "__main__":
    main()
