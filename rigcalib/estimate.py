"""Rig calibration against the mocap rigid body.

Model (all on the mocap clock, in the true rover body frame b: +x forward, +y left, +z up):
    R_wb(t) = R_wm(t) · R_mb · Δ                  mocap pose through the URDF marker -> base, corrected by Δ
    ω_b, v_b                                      body-frame angular / linear velocity, differentiated from mocap

  1. Δ             IMU gravity (roll, pitch) + straight-line driving direction (yaw): labeler.imu_calib.estimate.
  2. IMU clock     |ω_imu| vs |ω_b| (coarse, rotation-invariant), refined on the ω vectors in the true base frame.
  3. odom clock    odometry (v_x, ω_z) vs mocap (v_b·x̂, ω_b·ẑ): forward speed along the true +x and the yaw rate.
                   Also reports the odometry scale factors (wheel radius / track width errors).
  4. camera clock  depth-scaled visual odometry gives the optical frame's ω_c and v_c; |ω_c| vs |ω_b| (coarse),
                   then hand-eye rotation R_bc from ω_b = R_bc ω_c (Wahba), lever arm p_bc from
                   R_bc v_c = v_b + ω_b × p_bc (only the components ⟂ to the rotation axes: mostly x, y), and a
                   refinement of the offset on [ω vector, forward velocity].
                   Depth shares the RealSense clock (its stamps pair with colour within ~0 ms), so it gets the
                   same offset; the pairing statistics are reported.
  5. camera mount  C = R_bc_urdf^T · R_bc: the correction to apply at the optical frame (replaces the guesswork of
                   "is the camera rolled 180 deg?").
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from labeler import bag as bagio
from labeler.imu_calib import _rz, estimate as imu_estimate, mat_to_rpy, rpy_deg_to_mat, wahba
from labeler.tf import TfGraph, guess_marker_link, load_bag_tf, load_urdf, urdf_links, world_children

from . import CALIB_NAME, RigCalib
from .streams import base_track, camera_motion, read_imu, read_odom
from .sync import xcorr_offset

MOVING_W = 0.15     # rad/s: "turning" samples for rotation fits
MOVING_V = 0.05     # m/s


def find_session_bags(session: Path, color_topic: str | None = None) -> tuple[Path, Path, str]:
    """(rover bag, camera bag, colour topic) in a session directory."""
    rover = cam = None
    topic = color_topic
    for b in bagio.find_bags(Path(session)):
        with bagio.open_reader(b) as r:
            types = {t: i.msgtype for t, i in r.topics.items()}
        names = set(types)
        if rover is None and "/tf" in names and any(ty == "sensor_msgs/msg/Imu" for ty in types.values()):
            rover = b
        cands = [t for t, ty in types.items() if ty in bagio.IMAGE_TYPES and "color" in t and "depth" not in t]
        if cam is None and (topic in names if topic else cands):
            cam, topic = b, topic or sorted(cands)[0]
    if rover is None or cam is None:
        raise LookupError(f"need a rover bag (/tf + IMU) and a camera bag (colour images) under {session}")
    return rover, cam, topic


def _interp(t_q: np.ndarray, t: np.ndarray, x: np.ndarray) -> np.ndarray:
    x = x.reshape(len(t), -1)
    return np.stack([np.interp(t_q, t, x[:, k]) for k in range(x.shape[1])], 1)


def _ok_at(t_q: np.ndarray, t: np.ndarray, valid: np.ndarray) -> np.ndarray:
    return (np.interp(t_q, t, valid.astype(float)) > 0.999) & (t_q > t[0]) & (t_q < t[-1])


def _skew(w: np.ndarray) -> np.ndarray:
    z = np.zeros(len(w))
    return np.stack([np.stack([z, -w[:, 2], w[:, 1]], 1), np.stack([w[:, 2], z, -w[:, 0]], 1),
                     np.stack([-w[:, 1], w[:, 0], z], 1)], 1)


def _angle_deg(R: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def calibrate(session: Path | None = None, rover_bag: Path | None = None, camera_bag: Path | None = None,
              color_topic: str | None = None, urdf: Path | None = None, aliases: list[str] | None = None,
              mocap_body: str | None = None, marker_link: str | None = None, base_frame: str = "base_link",
              world: str = "world", imu_topic: str = "/imu/data", odom_topic: str | None = None,
              vo_step: int = 3, log=print) -> RigCalib:
    if rover_bag is None or camera_bag is None:
        r, c, tpc = find_session_bags(session, color_topic)
        rover_bag, camera_bag, color_topic = rover_bag or r, camera_bag or c, color_topic or tpc
    rover_bag, camera_bag = Path(rover_bag), Path(camera_bag)
    log(f"rover bag  {rover_bag}\ncamera bag {camera_bag} ({color_topic})")
    cal = RigCalib(created=time.strftime("%Y-%m-%dT%H:%M:%S"), rover_bag=str(rover_bag), camera_bag=str(camera_bag),
                   world=world, base_frame=base_frame, aliases=list(aliases or []), camera_topic=color_topic)
    q = cal.quality

    # ---- TF graph: mocap + URDF + camera driver frames + aliases ----
    g = TfGraph()
    res = load_bag_tf(g, rover_bag)
    try:
        load_bag_tf(g, camera_bag)
    except Exception:
        pass
    desc = urdf or res["robot_description"]
    links = []
    if desc:
        load_urdf(g, desc)
        links = urdf_links(desc)
    body = mocap_body or (world_children(g, world) or [None])[0]
    marker = marker_link or guess_marker_link(links or sorted(g.frames))
    if body is None or marker is None:
        raise LookupError(f"need a mocap body (child of {world}) and a marker link; found {body!r}, {marker!r}")
    g.add_alias(body, marker)
    for a in cal.aliases:
        x, y = (s.strip() for s in a.split("=", 1))
        g.add_alias(x, y)
    cal.mocap_body, cal.marker_link = body, marker

    # ---- 1. Δ from IMU gravity + driving direction ----
    log("1/4 base correction Δ (IMU gravity + driving direction) ...")
    ic = imu_estimate(rover_bag, urdf, imu_topic, world, body, marker, base_frame)
    cal.base_correction_rpy_deg = [float(x) for x in ic.rpy_deg]
    q["imu_calib"] = {"text": ic.text(), "gravity_residual_deg": ic.residual_deg.get("gravity"),
                      "heading_yaw_deg": ic.heading_yaw_deg, "gyro_yaw_deg": ic.gyro_rpy_deg[2],
                      "heading_yaw_iqr_deg": ic.heading_yaw_iqr_deg, "imu_mount_fix_deg": ic.imu_mount_fix_deg,
                      "imu_mount_yaw_deg": ic.imu_mount_yaw_deg}
    if ic.imu_mount_fix_deg:
        cal.notes.append(f"IMU frame is rotated {ic.imu_mount_yaw_deg:+.1f} deg about z vs the URDF "
                         f"{base_frame} -> {ic.frames.get('imu')}: fix the URDF / IMU driver frame")
    log("   " + ic.text().replace("\n", "\n   "))
    D = rpy_deg_to_mat(cal.base_correction_rpy_deg)
    tr = base_track(g, world, body, marker, base_frame, D)

    # ---- 2. IMU clock ----
    log("2/4 IMU clock offset (angular velocity) ...")
    t_i, _, w_i, imu_frame = read_imu(rover_bag, imu_topic)
    T_bi, _ = g.lookup(base_frame, imu_frame, [tr.t[0]])
    R_bi = _rz(np.radians(ic.imu_mount_fix_deg)) @ T_bi[0, :3, :3]
    w_ib = (w_i - np.asarray(ic.gyro_bias)) @ R_bi.T
    coarse = xcorr_offset(tr.t, np.linalg.norm(tr.w_b, axis=1), t_i, np.linalg.norm(w_ib, axis=1),
                          ref_valid=tr.valid)
    s_imu = xcorr_offset(tr.t, tr.w_b, t_i, w_ib, max_lag_s=0.03, center_s=coarse.offset_s, ref_valid=tr.valid,
                         weight=tr.w_b[tr.valid].std(0))
    tq = t_i + int(s_imu.offset_s * 1e9)
    ok = _ok_at(tq, tr.t, tr.valid)
    wr = _interp(tq[ok], tr.t, tr.w_b)
    mv = np.linalg.norm(wr, axis=1) > MOVING_W
    rms = float(np.sqrt(np.mean(np.sum((wr[mv] - w_ib[ok][mv]) ** 2, 1)))) if mv.any() else float("nan")
    cal.time_offsets_s["imu"] = s_imu.offset_s
    q["imu"] = {"coarse": coarse.text(), "fine": s_imu.text(), "w_rms_rad_s": rms, "samples": int(mv.sum())}
    log(f"   IMU: {s_imu.text()}  (|ω| only: {coarse.text()}), ω residual {rms:.3f} rad/s RMS while turning")

    # ---- 3. odometry clock: forward speed along true +x, yaw rate ----
    log("3/4 odometry clock offset (forward speed + yaw rate) ...")
    try:
        if odom_topic is None:
            with bagio.open_reader(rover_bag) as r:
                odom_topic = next(c.topic for c in r.connections if c.msgtype == "nav_msgs/msg/Odometry")
        t_o, vx_o, wz_o, _ = read_odom(rover_bag, odom_topic)
        ref = np.column_stack([tr.v_b[:, 0], tr.w_b[:, 2]])
        s_od = xcorr_offset(tr.t, ref, t_o, np.column_stack([vx_o, wz_o]), ref_valid=tr.valid)
        tq = t_o + int(s_od.offset_s * 1e9)
        ok = _ok_at(tq, tr.t, tr.valid)
        r_ = _interp(tq[ok], tr.t, ref)
        mvx, mwz = np.abs(r_[:, 0]) > MOVING_V, np.abs(r_[:, 1]) > MOVING_W
        sv = float(np.sum(vx_o[ok][mvx] * r_[mvx, 0]) / np.sum(r_[mvx, 0] ** 2)) if mvx.any() else float("nan")
        sw = float(np.sum(wz_o[ok][mwz] * r_[mwz, 1]) / np.sum(r_[mwz, 1] ** 2)) if mwz.any() else float("nan")
        cal.time_offsets_s["odom"] = s_od.offset_s
        q["odom"] = {"topic": odom_topic, "sync": s_od.text(), "vx_scale": sv, "wz_scale": sw,
                     "samples_v": int(mvx.sum()), "samples_w": int(mwz.sum())}
        log(f"   odom: {s_od.text()}; odom/mocap scale v_x {sv:.3f}, ω_z {sw:.3f}")
    except (LookupError, StopIteration, ValueError) as e:
        cal.notes.append(f"odometry skipped: {e}")
        log(f"   odometry skipped: {e}")

    # ---- 4. camera: VO -> clock, hand-eye rotation, lever arm ----
    log("4/4 camera (depth-scaled visual odometry) ...")
    cm = camera_motion(camera_bag, color_topic, step=vo_step, log=log)
    cal.camera_frame = cm.stats["color_frame"]
    q["camera_vo"] = cm.stats
    log(f"   VO: {cm.stats['pairs']} pairs, median {cm.stats['median_inliers']:.0f} inliers, "
        f"{cm.stats['seconds']:.0f}s; colour-depth stamp |dt| median {cm.stats['color_depth_stamp_dt_ms_median']:.2f} ms")
    s_cam = xcorr_offset(tr.t, np.linalg.norm(tr.w_b, axis=1), cm.t, np.linalg.norm(cm.w_c, axis=1),
                         ref_valid=tr.valid)
    q["camera_coarse"] = s_cam.text()
    off = s_cam.offset_s
    p_bc = np.zeros(3)
    for it in range(3):
        tq = cm.t + int(off * 1e9)
        ok = _ok_at(tq, tr.t, tr.valid)
        wb, vb = _interp(tq[ok], tr.t, tr.w_b), _interp(tq[ok], tr.t, tr.v_b)
        wc, vc = cm.w_c[ok], cm.v_c[ok]
        mv = np.linalg.norm(wb, axis=1) > MOVING_W
        if mv.sum() < 30:
            raise LookupError("too few turning samples to relate the camera to the rover body")
        R_bc, sv = wahba(wb[mv], wc[mv], np.ones(mv.sum()))
        # lever arm, robust: drop > 3 MAD residuals once
        A, b = _skew(wb).reshape(-1, 3), (vc @ R_bc.T - vb).reshape(-1)
        keep = np.ones(len(b), bool)
        for _ in range(2):
            p_bc, *_ = np.linalg.lstsq(A[keep], b[keep], rcond=None)
            r_ = np.abs(A @ p_bc - b)
            keep = r_ < 3 * 1.4826 * np.median(r_[keep]) + 1e-6
        sA = np.linalg.svd(A[keep], compute_uv=False)
        # refine the offset on [ω (3), forward velocity] with the current R_bc, p_bc
        ref_v = tr.v_b + np.cross(tr.w_b, p_bc)
        ref = np.column_stack([tr.w_b, ref_v[:, 0]])
        stream = np.column_stack([cm.w_c @ R_bc.T, (cm.v_c @ R_bc.T)[:, 0]])
        wts = np.r_[tr.w_b[tr.valid].std(0), 1.0 * tr.w_b[tr.valid].std(0).max()]
        s_f = xcorr_offset(tr.t, ref, cm.t, stream, max_lag_s=0.03, center_s=off, ref_valid=tr.valid, weight=wts)
        if abs(s_f.offset_s - off) < 2e-4:
            off = s_f.offset_s
            break
        off = s_f.offset_s
    w_res = np.degrees(np.sqrt(np.mean(np.sum((wb[mv] - wc[mv] @ R_bc.T) ** 2, 1))))
    v_res = float(np.sqrt(np.mean((A[keep] @ p_bc - b[keep]) ** 2)) * np.sqrt(3))
    cal.time_offsets_s["camera_color"] = off
    cal.time_offsets_s["camera_depth"] = off     # same device clock; stamps pair with colour (see camera_vo)
    q["camera"] = {"sync": s_f.text(), "iterations": it + 1, "turning_samples": int(mv.sum()),
                   "w_rms_deg_s": float(w_res), "v_rms_m_s": v_res,
                   "rotation_observability": float(sv[1] / sv[0]), "rotation_sv": [float(x) for x in sv],
                   "lever_arm_observability": [float(x) for x in sA / sA[0]]}
    log(f"   camera clock: {s_f.text()}  (|ω| only: {s_cam.text()})")

    # ---- 5. compare with the URDF ----
    T_u, okk = g.lookup(base_frame, cal.camera_frame, [tr.t[0]])
    if okk[0]:
        R_u, p_u = T_u[0, :3, :3], T_u[0, :3, 3]
        C = R_u.T @ R_bc
        cal.camera_R_base_cam_urdf = R_u.reshape(-1).tolist()
        cal.camera_p_base_cam_urdf = p_u.tolist()
        cal.camera_correction_rpy_deg = [float(x) for x in np.degrees(mat_to_rpy(C))]
        cal.camera_correction_deg = _angle_deg(C)
        if cal.camera_correction_deg > 90:
            cal.notes.append(f"camera mount differs from the URDF by {cal.camera_correction_deg:.0f} deg "
                             f"(rpy {', '.join(f'{x:+.1f}' for x in cal.camera_correction_rpy_deg)}): the URDF / TF "
                             f"doesn't model the mount (e.g. upside down); applied as the camera correction")
    else:
        cal.notes.append(f"no TF path {base_frame} -> {cal.camera_frame}: pass --alias <urdf mount>=<camera root>")
        raise LookupError(cal.notes[-1])
    cal.camera_R_base_cam = R_bc.reshape(-1).tolist()
    p_full = p_u.copy()
    p_full[:2] = p_bc[:2]                           # z is unobservable with near-planar (yaw) motion
    cal.camera_p_base_cam = p_full.tolist()
    q["camera"]["lever_arm_xy_vs_urdf_m"] = (p_bc[:2] - p_u[:2]).tolist()
    log(f"   camera mount vs URDF: rpy ({', '.join(f'{x:+.2f}' for x in cal.camera_correction_rpy_deg)}) deg "
        f"= {cal.camera_correction_deg:.2f} deg; lever arm xy measured ({p_bc[0]:+.3f}, {p_bc[1]:+.3f}) vs URDF "
        f"({p_u[0]:+.3f}, {p_u[1]:+.3f}) m")
    log(f"   residuals: ω {w_res:.2f} deg/s RMS, velocity {v_res:.3f} m/s RMS")
    return cal


def default_out(cal: RigCalib) -> Path:
    return Path(cal.rover_bag).parent / CALIB_NAME
