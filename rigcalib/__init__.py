"""Rig calibration: time offsets and geometric offsets of every sensor stream against the mocap rigid body.

    python -m rigcalib <session dir>            # dir holding the rover bag (mocap, IMU, odom, /tf) + camera bag

Reference clock and frame: the mocap pose stream (header stamps). Every other stream gets an offset with
    t_mocap = header.stamp + offset
and the geometry is expressed in the *true* rover body frame (+x forward, +y left, +z up), which differs from the
"designed" one (mocap rigid body through the URDF) by the constant rotation Δ.

The result is written to <session>/rig_calib.json and picked up automatically by the labeler (gt.build_tf) and
`python -m splatting prepare` when they use a rover bag from that directory. See estimate.py for the method.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

CALIB_NAME = "rig_calib.json"
VERSION = 1


@dataclass
class RigCalib:
    version: int = VERSION
    created: str = ""
    rover_bag: str = ""
    camera_bag: str = ""
    # TF chain the calibration was made with (re-used by consumers unless they override it)
    world: str = "world"
    mocap_body: str = ""
    marker_link: str = ""
    base_frame: str = "base_link"
    aliases: list = field(default_factory=list)                 # ["a=b", ...] identity edges
    # Δ: R_world_base_true = R_world_base_designed · Δ   (roll, pitch, yaw deg, URDF convention)
    base_correction_rpy_deg: list = field(default_factory=lambda: [0.0, 0.0, 0.0])
    # t_mocap = header.stamp + offset, per stream (seconds); keys: imu, odom, camera_color, camera_depth
    time_offsets_s: dict = field(default_factory=dict)
    # camera: optical frame, measured mount vs the URDF; correction C applied as T_world_cam = T_world_cam_urdf · C
    camera_topic: str = ""
    camera_frame: str = ""
    camera_correction_rpy_deg: list = field(default_factory=lambda: [0.0, 0.0, 0.0])
    camera_correction_deg: float = 0.0                          # rotation angle of C
    camera_R_base_cam: list = field(default_factory=list)       # measured, 3x3 row-major (true base <- optical)
    camera_R_base_cam_urdf: list = field(default_factory=list)
    camera_p_base_cam: list | None = None                       # measured lever arm (x, y; z unobservable -> URDF)
    camera_p_base_cam_urdf: list = field(default_factory=list)
    # diagnostics: correlation peaks, residuals, sample counts, odometry scales, IMU mount, ...
    quality: dict = field(default_factory=dict)
    notes: list = field(default_factory=list)

    # ---- io ----
    def save(self, path: Path) -> Path:
        path = Path(path)
        path.write_text(json.dumps(asdict(self), indent=1))
        return path

    @classmethod
    def load(cls, path: Path) -> "RigCalib":
        d = json.loads(Path(path).read_text())
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**known)

    # ---- use ----
    def camera_correction(self) -> np.ndarray:
        from labeler.tf import rpy_to_mat
        T = np.eye(4)
        T[:3, :3] = rpy_to_mat(*np.radians(self.camera_correction_rpy_deg))
        return T

    def offset_ns(self, stream: str) -> int:
        return int(round(float(self.time_offsets_s.get(stream, 0.0)) * 1e9))

    def summary(self) -> str:
        f = lambda v: ", ".join(f"{x:+.2f}" for x in v)  # noqa: E731
        offs = "  ".join(f"{k} {v * 1000:+.1f} ms" for k, v in self.time_offsets_s.items())
        return (f"rig calib {self.created}: base Δ rpy ({f(self.base_correction_rpy_deg)}) deg; camera correction "
                f"rpy ({f(self.camera_correction_rpy_deg)}) deg = {self.camera_correction_deg:.1f} deg; offsets {offs}")


def find_calib(*dirs: Path | str | None) -> Path | None:
    """rig_calib.json in the first of `dirs` (a bag path means its parent dir and the bag dir itself) that has one."""
    for d in dirs:
        if not d:
            continue
        d = Path(d)
        for c in (d / CALIB_NAME, d.parent / CALIB_NAME):
            if c.is_file():
                return c
    return None
