"""Estimate the constant rotation between the rover's "as designed" base frame (mocap pose -> URDF) and its true
base frame, from the IMU (and the rover's own driving direction).

    python -m labeler.imu_calib <rover bag> [--urdf robot.urdf] [--out calib.json]

Model. The mocap rigid body is tied to the URDF marker link, so the designed base pose is
    R_world_base_designed(t) = R_world_mocap(t) · R_mocap_base        (URDF / tf_static, constant)
and the true base frame (+x exactly forward, +y left, +z up; the IMU is mounted to it as designed) is
    R_world_base(t) = R_world_base_designed(t) · Δ                    (Δ: the small constant rotation we want)
Every observation below is a pair of unit vectors (u in the designed base frame, v in the true base frame) with
u = Δ v, so Δ is a weighted Wahba / Kabsch problem:
  gravity   u = R_world_base_designed(t)^T · ẑ_world,  v = R_base_imu · f_imu / |f_imu|
            on quasi-static samples (specific force ≈ +g up). Observes roll and pitch of Δ; yaw is invisible to it.
  gyro      u = ω of the designed base (differentiated mocap),  v = R_base_imu · (ω_imu - bias)
            Observes all of Δ only if the rotation axes vary: mostly-yaw driving only pins down the vertical axis.
  heading   u = ±(base velocity from mocap in the designed base frame), v = x̂
            on straight driving (a wheeled rover can't move sideways), which is what "+x is forward" means;
            observes yaw (and pitch). Not an IMU measurement, but the only robust yaw reference here.
The IMU / mocap clock offset is found first by cross-correlating |ω| (independent of Δ).
Assumes the mocap world frame is gravity-aligned (+z up): a tilted mocap ground plane shows up as roll / pitch in Δ.

Apply Δ with TfConfig.base_correction_rpy_deg (Costmap tab: "base correction"), which inserts it between the mocap
body and the URDF so every frame below base_link (cameras, IMU) moves with it.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from . import bag as bagio
from .tf import DynamicEdge, TfGraph, guess_marker_link, load_bag_tf, load_urdf, quat_to_mat, urdf_links, world_children

G = 9.80665


# ---------------- rotation helpers ----------------
def mat_to_rpy(R: np.ndarray) -> np.ndarray:
    """Fixed-axis roll, pitch, yaw (rad) with R = Rz(y) Ry(p) Rx(r) (the URDF convention)."""
    return np.array([np.arctan2(R[2, 1], R[2, 2]), -np.arcsin(np.clip(R[2, 0], -1, 1)), np.arctan2(R[1, 0], R[0, 0])])


def rpy_deg_to_mat(rpy_deg) -> np.ndarray:
    from .tf import rpy_to_mat
    return rpy_to_mat(*np.radians(rpy_deg))


def so3_log(R: np.ndarray) -> np.ndarray:
    """(..., 3, 3) -> (..., 3) rotation vectors."""
    tr = np.clip((np.trace(R, axis1=-2, axis2=-1) - 1) / 2, -1, 1)
    th = np.arccos(tr)
    w = np.stack([R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0], R[..., 1, 0] - R[..., 0, 1]], -1)
    s = np.where(th < 1e-6, 0.5, th / (2 * np.sin(np.maximum(th, 1e-9))))
    return w * s[..., None]


def wahba(u: np.ndarray, v: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """R minimising sum w |u - R v|^2, and the singular values of the attitude profile matrix (observability)."""
    B = (w[:, None, None] * u[:, :, None] * v[:, None, :]).sum(0)
    U, s, Vt = np.linalg.svd(B)
    d = np.sign(np.linalg.det(U @ Vt))
    return U @ np.diag([1, 1, d]) @ Vt, s


def min_rotation(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Smallest rotation taking unit vector b onto a."""
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    k = np.cross(b, a)
    s, c = np.linalg.norm(k), float(a @ b)
    if s < 1e-12:
        return np.eye(3)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]]) / s
    th = np.arctan2(s, c)
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


# ---------------- data ----------------
@dataclass
class CalibResult:
    rpy_deg: list                      # combined Δ (roll, pitch, yaw) in degrees: the value to use
    gravity_rpy_deg: list | None       # roll / pitch from gravity only (yaw = 0: unobservable)
    gyro_rpy_deg: list | None          # full Δ from the gyro only
    gyro_observability: float          # 2nd / 1st singular value of the gyro problem (< ~0.1: yaw unreliable)
    heading_yaw_deg: float | None      # yaw from straight-line driving only
    heading_pitch_deg: float | None
    time_offset_s: float               # IMU stamp + offset = mocap stamp
    gyro_bias: list
    counts: dict = field(default_factory=dict)
    residual_deg: dict = field(default_factory=dict)   # RMS angle between u and Δ v per group, after the fit
    frames: dict = field(default_factory=dict)
    imu_mount_yaw_deg: float = 0.0     # IMU yaw vs the URDF's base -> imu, from the gyro (before snapping)
    imu_mount_fix_deg: int = 0         # the multiple of 90 deg the URDF's IMU mount is off by (applied)
    heading_yaw_iqr_deg: float | None = None

    def text(self) -> str:
        f = lambda v: "n/a" if v is None else ", ".join(f"{x:+.2f}" for x in v)
        lines = []
        if self.imu_mount_fix_deg:
            lines.append(f"!! the IMU is rotated {self.imu_mount_yaw_deg:+.1f} deg about z relative to the URDF's "
                         f"{self.frames.get('base')} -> {self.frames.get('imu')} (snapped to {self.imu_mount_fix_deg:+d} "
                         f"deg and corrected here): fix the URDF / IMU driver frame")
        lines += [
            f"Δ (roll, pitch, yaw) = {f(self.rpy_deg)} deg   [tilt from gravity, yaw from {self.counts.get('yaw_from')}]",
            f"  gravity tilt : roll/pitch {f(self.gravity_rpy_deg[:2])} deg ({self.counts.get('gravity', 0)} quasi-static "
            f"samples, residual {self.residual_deg.get('gravity', float('nan')):.2f} deg)",
            f"  heading yaw  : {'n/a' if self.heading_yaw_deg is None else f'{self.heading_yaw_deg:+.2f}'} deg "
            f"(median of {self.counts.get('heading', 0)} straight-driving samples, IQR "
            f"{'n/a' if self.heading_yaw_iqr_deg is None else f'{self.heading_yaw_iqr_deg:.1f}'} deg)",
            f"  gyro yaw     : {self.gyro_rpy_deg[2]:+.2f} deg ({self.counts.get('gyro', 0)} turning samples, "
            f"residual {self.residual_deg.get('gyro', float('nan')):.1f} deg, axis spread {self.gyro_observability:.2f})",
            f"  IMU clock offset {self.time_offset_s * 1000:+.0f} ms, gyro bias {f(self.gyro_bias)} rad/s"]
        return "\n".join(lines)


def _read_imu(bag: Path, topic: str):
    t, f, w, frame = [], [], [], None
    with bagio.open_reader(bag) as r:
        conns = [c for c in r.connections if c.topic == topic]
        if not conns:
            raise LookupError(f"no {topic} in {bag.name}")
        for c, _, raw in r.messages(connections=conns):
            m = r.deserialize(raw, c.msgtype)
            frame = frame or m.header.frame_id
            t.append(int(m.header.stamp.sec) * 10**9 + int(m.header.stamp.nanosec))
            a, g = m.linear_acceleration, m.angular_velocity
            f.append([a.x, a.y, a.z])
            w.append([g.x, g.y, g.z])
    o = np.argsort(t)
    return np.asarray(t, np.int64)[o], np.asarray(f)[o], np.asarray(w)[o], frame


def _smooth(x: np.ndarray, n: int) -> np.ndarray:
    if n <= 1:
        return x
    k = np.ones(n) / n
    pad = np.pad(x, ((n // 2, n - 1 - n // 2), (0, 0)), mode="edge")
    return np.stack([np.convolve(pad[:, i], k, mode="valid") for i in range(x.shape[1])], 1)


def estimate(rover_bag: Path, urdf: Path | None = None, imu_topic: str = "/imu/data", world: str = "world",
             mocap_body: str | None = None, marker_link: str | None = None, base_frame: str = "base_link",
             yaw_source: str = "heading") -> CalibResult:
    """yaw_source: "heading" (straight driving defines +x) or "gyro" (the IMU's own yaw; weakly observable)."""
    rover_bag = Path(rover_bag)
    g = TfGraph()
    res = load_bag_tf(g, rover_bag)
    links = []
    if urdf:
        load_urdf(g, urdf)
        links = urdf_links(urdf)
    elif res["robot_description"]:
        load_urdf(g, res["robot_description"])
        links = urdf_links(res["robot_description"])
    body = mocap_body or (world_children(g, world) or [None])[0]
    marker = marker_link or guess_marker_link(links or sorted(g.frames))
    if body is None or marker is None:
        raise LookupError(f"need a mocap body (child of {world}) and a marker link; found {body!r}, {marker!r}")
    key = frozenset((world, body))
    if key not in g.dynamic:
        raise LookupError(f"no moving {world} -> {body} edge in {rover_bag.name}")
    parent, child, mo = g.dynamic[key]
    if parent != world:
        raise LookupError(f"expected {world} as the parent of {body}")
    t_imu, f_imu, w_imu, imu_frame = _read_imu(rover_bag, imu_topic)
    T_mb, _ = g.lookup(marker, base_frame, [mo.t[0]])       # designed marker <- base (static)
    T_bi, _ = g.lookup(base_frame, imu_frame, [mo.t[0]])    # designed base <- imu (static)
    R_mb, R_bi, t_mb = T_mb[0, :3, :3], T_bi[0, :3, :3], T_mb[0, :3, 3]

    # designed base pose at mocap rate
    tm = mo.t
    R_wm = quat_to_mat(mo.quat)
    R_wd = R_wm @ R_mb
    p_wd = mo.trans + np.einsum("nij,j->ni", R_wm, t_mb)
    dt_m = np.median(np.diff(tm)) / 1e9
    # angular velocity of the designed base, in that frame (central differences over +-h samples)
    h = max(1, int(round(0.02 / dt_m)))
    w_d = np.zeros((len(tm), 3))
    dR = np.einsum("nji,njk->nik", R_wd[:-2 * h], R_wd[2 * h:])
    w_d[h:-h] = so3_log(dR) / ((tm[2 * h:] - tm[:-2 * h])[:, None] / 1e9)
    w_d = _smooth(w_d, max(1, int(round(0.06 / dt_m))))
    # base velocity in the world (smoothed central differences over ~0.2 s)
    hv = max(1, int(round(0.1 / dt_m)))
    v_w = np.zeros((len(tm), 3))
    v_w[hv:-hv] = (p_wd[2 * hv:] - p_wd[:-2 * hv]) / ((tm[2 * hv:] - tm[:-2 * hv])[:, None] / 1e9)

    # IMU clock offset: cross-correlate |omega| on a 100 Hz grid
    grid = np.arange(max(tm[0], t_imu[0]), min(tm[-1], t_imu[-1]), int(1e7))
    if len(grid) < 200:
        raise LookupError("IMU and mocap overlap for less than 2 s")
    a = np.interp(grid, tm, np.linalg.norm(w_d, axis=1))
    w_imu_s = _smooth(w_imu, 3)
    best, offset = -np.inf, 0
    for lag in range(-50, 51):  # +-0.5 s
        b = np.interp(grid - lag * int(1e7), t_imu, np.linalg.norm(w_imu_s, axis=1))
        c = np.corrcoef(a, b)[0, 1]
        if c > best:
            best, offset = c, lag * int(1e7)
    t_i = t_imu + offset  # IMU samples on the mocap clock
    inside = (t_i > tm[0]) & (t_i < tm[-1])
    t_i, f_i, w_i = t_i[inside], f_imu[inside], w_imu[inside]
    edge = DynamicEdge(tm, mo.trans, mo.quat)
    T_wm_i, valid = edge.at(t_i)
    R_wd_i = T_wm_i[:, :3, :3] @ R_mb
    wd_i = np.stack([np.interp(t_i, tm, w_d[:, k]) for k in range(3)], 1)
    vw_i = np.stack([np.interp(t_i, tm, v_w[:, k]) for k in range(3)], 1)

    # gyro bias from still periods
    still = valid & (np.linalg.norm(wd_i, axis=1) < 0.01) & (np.linalg.norm(vw_i, axis=1) < 0.01)
    bias = np.median(w_i[still], 0) if still.sum() > 20 else np.zeros(3)

    rot = valid & (np.linalg.norm(wd_i, axis=1) > 0.15)
    if rot.sum() < 20:
        raise LookupError("the rover hardly rotates in this bag: can't relate the IMU to the mocap body")
    # 1) IMU mount yaw about the base z axis (gyro vs mocap rates). A large value means the IMU isn't mounted the
    #    way the URDF says; it's snapped to the nearest 90 deg (a frame-convention / URDF error), the rest is Δ's yaw.
    u_g, v_g0, wt_g = wd_i[rot], (w_i[rot] - bias) @ R_bi.T, np.linalg.norm(wd_i[rot], axis=1)
    psi_mount = _yaw_fit(u_g, v_g0, wt_g)
    k = int(np.round(psi_mount / (np.pi / 2))) % 4
    Rz_k = _rz(k * np.pi / 2)
    R_bi_used = Rz_k @ R_bi

    # 2) tilt from gravity on quasi-static samples
    fn = np.linalg.norm(f_i, axis=1)
    acc_w = np.gradient(vw_i, t_i / 1e9, axis=0)
    gq = valid & (np.linalg.norm(wd_i, axis=1) < 0.05) & (np.abs(fn - np.median(fn)) < 0.2) \
        & (np.linalg.norm(_smooth(acc_w, 15), axis=1) < 0.15)
    if gq.sum() < 20:
        raise LookupError("no quasi-static IMU samples for the gravity direction")
    u_up = np.einsum("nji,j->ni", R_wd_i[gq], np.array([0.0, 0.0, 1.0]))
    v_up = (f_i[gq] @ R_bi_used.T) / fn[gq][:, None]
    D_tilt = min_rotation(u_up.mean(0), v_up.mean(0))  # true up -> designed up

    # 3) yaw about the true z: from straight-line driving (+x is forward) and, as a cross-check, from the gyro
    vd = np.einsum("nji,nj->ni", R_wd, v_w)
    sp = np.linalg.norm(vd, axis=1)
    hq = (sp > 0.05) & (np.linalg.norm(w_d, axis=1) < 0.05)
    hq[:hv] = False
    hq[-hv:] = False
    yaw_head = yaw_head_iqr = None
    if hq.sum() >= 20:
        a = (vd[hq] / sp[hq][:, None] * np.sign(vd[hq, 0])[:, None]) @ D_tilt  # = D_tilt^T u, in the tilted frame
        ang = np.arctan2(a[:, 1], a[:, 0])
        yaw_head = float(np.median(ang))
        yaw_head_iqr = float(np.subtract(*np.percentile(ang, [75, 25])))
    v_g = (w_i[rot] - bias) @ R_bi_used.T
    yaw_gyro = _yaw_fit(u_g @ D_tilt, v_g, wt_g)
    use_gyro = yaw_source == "gyro" or yaw_head is None
    yaw = yaw_gyro if use_gyro else yaw_head
    D = D_tilt @ _rz(yaw)

    def resid(u, v):
        c = np.clip(np.sum(u / np.linalg.norm(u, axis=1)[:, None] * ((v / np.linalg.norm(v, axis=1)[:, None]) @ D.T), 1), -1, 1)
        return float(np.degrees(np.sqrt(np.mean(np.arccos(c) ** 2))))

    _, s_g = wahba(u_g / wt_g[:, None], v_g / np.linalg.norm(v_g, axis=1)[:, None], wt_g)
    out = CalibResult(
        rpy_deg=list(np.degrees(mat_to_rpy(D))),
        gravity_rpy_deg=list(np.degrees(mat_to_rpy(D_tilt))),
        gyro_rpy_deg=list(np.degrees(mat_to_rpy(D_tilt @ _rz(yaw_gyro)))),
        gyro_observability=float(s_g[1] / s_g[0]),
        heading_yaw_deg=None if yaw_head is None else float(np.degrees(mat_to_rpy(D_tilt @ _rz(yaw_head))[2])),
        heading_pitch_deg=None,
        time_offset_s=offset / 1e9, gyro_bias=bias.tolist(),
        counts={"gravity": int(gq.sum()), "gyro": int(rot.sum()), "heading": int(hq.sum()),
                "yaw_from": "gyro" if use_gyro else "heading"},
        residual_deg={"gravity": resid(u_up, v_up), "gyro": resid(u_g, v_g)},
        frames={"world": world, "mocap_body": body, "marker_link": marker, "base": base_frame, "imu": imu_frame,
                "imu_topic": imu_topic})
    out.imu_mount_yaw_deg = float(np.degrees(psi_mount))
    out.imu_mount_fix_deg = 90 * k if k < 3 else -90
    out.heading_yaw_iqr_deg = None if yaw_head_iqr is None else float(np.degrees(yaw_head_iqr))
    return out


def _rz(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def _yaw_fit(u: np.ndarray, v: np.ndarray, w: np.ndarray) -> float:
    """psi maximising sum w u·Rz(psi) v (rotation about z only)."""
    num = np.sum(w * (u[:, 1] * v[:, 0] - u[:, 0] * v[:, 1]))
    den = np.sum(w * (u[:, 0] * v[:, 0] + u[:, 1] * v[:, 1]))
    return float(np.arctan2(num, den))


def main():
    ap = argparse.ArgumentParser(prog="python -m labeler.imu_calib", description=__doc__.split("\n\n")[0])
    ap.add_argument("rover_bag", type=Path, help="bag with mocap pose (/tf or <body>/pose), /tf_static and the IMU")
    ap.add_argument("--urdf", type=Path, default=None, help="default: /robot_description from the bag")
    ap.add_argument("--imu-topic", default="/imu/data")
    ap.add_argument("--mocap-body", default=None)
    ap.add_argument("--marker-link", default=None)
    ap.add_argument("--base-frame", default="base_link")
    ap.add_argument("--yaw-source", choices=("heading", "gyro"), default="heading",
                    help="heading: straight-line driving defines +x (default); gyro: the IMU's yaw (weakly observable)")
    ap.add_argument("--out", type=Path, default=None, help="write the result as JSON")
    a = ap.parse_args()
    r = estimate(a.rover_bag, a.urdf, a.imu_topic, mocap_body=a.mocap_body, marker_link=a.marker_link,
                 base_frame=a.base_frame, yaw_source=a.yaw_source)
    print(r.text())
    print(f"use: Costmap tab 'base correction' = {', '.join(f'{x:.3f}' for x in r.rpy_deg)}")
    if a.out:
        a.out.write_text(json.dumps(asdict(r), indent=1))


if __name__ == "__main__":
    main()
