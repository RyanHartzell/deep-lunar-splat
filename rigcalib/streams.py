"""Motion signals from each stream: mocap base track, IMU, wheel odometry, and depth-scaled visual odometry."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from labeler import bag as bagio
from labeler.depth import DepthSource, decode_depth
from labeler.imu_calib import _smooth, so3_log
from labeler.tf import TfGraph, quat_to_mat


def _stamp(h) -> int:
    return int(h.stamp.sec) * 10**9 + int(h.stamp.nanosec)


# ---------------- mocap ----------------
@dataclass
class BaseTrack:
    """True-base pose and its derivatives at mocap rate, on the mocap clock."""
    t: np.ndarray          # (N,) ns
    R_wb: np.ndarray       # (N, 3, 3) world <- true base
    p_wb: np.ndarray       # (N, 3)
    w_b: np.ndarray        # (N, 3) angular velocity, true base frame (rad/s)
    v_b: np.ndarray        # (N, 3) base-origin velocity, true base frame (m/s)
    valid: np.ndarray      # (N,) derivatives defined (no dropout inside the difference window)


def base_track(g: TfGraph, world: str, body: str, marker: str, base: str, D: np.ndarray,
               w_window_s: float = 0.04, v_window_s: float = 0.2, smooth_s: float = 0.06) -> BaseTrack:
    """D: Δ (3x3), R_world_base_true = R_world_mocap · R_marker_base · Δ."""
    parent, child, mo = g.dynamic[frozenset((world, body))]
    if parent != world:
        raise LookupError(f"expected {world} as the parent of {body}")
    T_mb, _ = g.lookup(marker, base, [mo.t[0]])
    R_mb, t_mb = T_mb[0, :3, :3], T_mb[0, :3, 3]
    t = mo.t
    R_wm = quat_to_mat(mo.quat)
    R_wb = R_wm @ R_mb @ D
    p_wb = mo.trans + np.einsum("nij,j->ni", R_wm, t_mb)
    dt = np.median(np.diff(t)) / 1e9
    gap = np.diff(t) / 1e9 > 3 * dt

    def central(h):
        ok = np.zeros(len(t), bool)
        bad = np.concatenate([[0], np.cumsum(gap)])
        ok[h:-h] = bad[2 * h:] == bad[:-2 * h]
        return ok

    h = max(1, int(round(w_window_s / 2 / dt)))
    w = np.zeros((len(t), 3))
    dR = np.einsum("nji,njk->nik", R_wb[:-2 * h], R_wb[2 * h:])
    w[h:-h] = so3_log(dR) / ((t[2 * h:] - t[:-2 * h])[:, None] / 1e9)
    w = _smooth(w, max(1, int(round(smooth_s / dt))))
    hv = max(1, int(round(v_window_s / 2 / dt)))
    vw = np.zeros((len(t), 3))
    vw[hv:-hv] = (p_wb[2 * hv:] - p_wb[:-2 * hv]) / ((t[2 * hv:] - t[:-2 * hv])[:, None] / 1e9)
    v = np.einsum("nji,nj->ni", R_wb, vw)
    return BaseTrack(t, R_wb, p_wb, w, v, central(h) & central(hv))


# ---------------- IMU / odom ----------------
def read_imu(bag: Path, topic: str):
    t, f, w, frame = [], [], [], None
    with bagio.open_reader(bag) as r:
        conns = [c for c in r.connections if c.topic == topic]
        if not conns:
            raise LookupError(f"no {topic} in {Path(bag).name}")
        for c, _, raw in r.messages(connections=conns):
            m = r.deserialize(raw, c.msgtype)
            frame = frame or m.header.frame_id
            t.append(_stamp(m.header))
            a, g = m.linear_acceleration, m.angular_velocity
            f.append([a.x, a.y, a.z])
            w.append([g.x, g.y, g.z])
    o = np.argsort(t)
    return np.asarray(t, np.int64)[o], np.asarray(f)[o], np.asarray(w)[o], frame


def read_odom(bag: Path, topic: str):
    """(t ns, v_x m/s, w_z rad/s, child_frame_id) from nav_msgs/Odometry (twist in the child = base frame)."""
    t, vx, wz, child = [], [], [], None
    with bagio.open_reader(bag) as r:
        conns = [c for c in r.connections if c.topic == topic]
        if not conns:
            raise LookupError(f"no {topic} in {Path(bag).name}")
        for c, _, raw in r.messages(connections=conns):
            m = r.deserialize(raw, c.msgtype)
            child = child or m.child_frame_id
            t.append(_stamp(m.header))
            vx.append(m.twist.twist.linear.x)
            wz.append(m.twist.twist.angular.z)
    o = np.argsort(t)
    return np.asarray(t, np.int64)[o], np.asarray(vx)[o], np.asarray(wz)[o], child


# ---------------- camera: depth-scaled visual odometry ----------------
@dataclass
class CameraMotion:
    t: np.ndarray          # (M,) ns, midpoint of each frame pair (camera clock)
    w_c: np.ndarray        # (M, 3) angular velocity, optical frame (rad/s)
    v_c: np.ndarray        # (M, 3) velocity of the optical centre, optical frame (m/s)
    inliers: np.ndarray    # (M,)
    stats: dict


def camera_motion(bag: Path, color_topic: str, depth_topic: str | None = None, step: int = 3, gap: int = 3,
                  max_pair_dt_s: float = 0.2, depth_match_ms: float = 2.0, scale: int = 2, log=print) -> CameraMotion:
    """Camera ω and v from consecutive colour frames: features of frame k get metric depth from the depth frame
    captured with it (header stamp match), are tracked into frame k+gap with LK, and the relative pose is solved
    with PnP + RANSAC. Pairs start every `step` frames. Images are decoded at 1/`scale` resolution.

    Pure rotation is fine (no essential-matrix degeneracy) and the translation is metric, so both the angular and
    the linear velocity of the camera are measured."""
    bag = Path(bag)
    info_topic = color_topic.rsplit("/image", 1)[0] + "/camera_info"
    cinfo = bagio.read_camera_info(bag, info_topic)
    if cinfo is None:
        raise LookupError(f"no {info_topic} in {bag.name}")
    fake_clip = SimpleNamespace(meta={"bag": str(bag), "topic": color_topic, "camera_info": cinfo}, frames=[])
    ds = DepthSource(fake_clip, depth_topic, cinfo)
    Kc = np.asarray(cinfo["K"], float).reshape(3, 3)
    Dc = np.asarray(cinfo.get("D") or [], float)
    Dc = Dc if Dc.size and np.any(Dc) else None
    c_st, _ = bagio.index_stamps(bag, color_topic)
    d_st = ds.stamps
    n = len(c_st)
    starts = np.arange(0, n - gap, step)
    starts = starts[(c_st[starts + gap] - c_st[starts]) / 1e9 < max_pair_dt_s]
    # depth message captured with each start frame
    j = np.clip(np.searchsorted(d_st, c_st[starts]), 1, len(d_st) - 1)
    j = np.where(np.abs(d_st[j - 1] - c_st[starts]) <= np.abs(d_st[j] - c_st[starts]), j - 1, j)
    dmatch = np.abs(d_st[j] - c_st[starts]) <= depth_match_ms * 1e6
    stats = {"pairs_planned": int(len(starts)), "depth_matched": int(dmatch.sum()),
             "color_depth_stamp_dt_ms_median": float(np.median(np.abs(d_st[j] - c_st[starts])) / 1e6)}
    starts, j = starts[dmatch], j[dmatch]
    need_c = set(starts.tolist()) | set((starts + gap).tolist())
    need_d = {int(dj): int(s) for s, dj in zip(starts, j)}
    red = {1: cv2.IMREAD_GRAYSCALE, 2: cv2.IMREAD_REDUCED_GRAYSCALE_2, 4: cv2.IMREAD_REDUCED_GRAYSCALE_4}[scale]

    gray: dict[int, np.ndarray] = {}
    zbuf: dict[int, np.ndarray] = {}
    out_t, out_w, out_v, out_n = [], [], [], []
    fails = {"few_features": 0, "few_depth": 0, "pnp": 0}
    lk = dict(winSize=(21, 21), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))

    def process(s: int):
        g0, g1, zb = gray.get(s), gray.get(s + gap), zbuf.get(s)
        if g0 is None or g1 is None or zb is None:
            return False
        p0 = cv2.goodFeaturesToTrack(g0, 600, 0.01, 7)
        if p0 is None or len(p0) < 30:
            fails["few_features"] += 1
            return True
        p1, st, _ = cv2.calcOpticalFlowPyrLK(g0, g1, p0, None, **lk)
        pb, st2, _ = cv2.calcOpticalFlowPyrLK(g1, g0, p1, None, **lk)
        ok = (st[:, 0] == 1) & (st2[:, 0] == 1) & (np.linalg.norm((pb - p0)[:, 0], axis=1) < 0.7)
        u0, u1 = p0[ok, 0] * scale, p1[ok, 0] * scale          # full-resolution pixels
        H, W = zb.shape
        ui, vi = np.round(u0[:, 0]).astype(int).clip(0, W - 1), np.round(u0[:, 1]).astype(int).clip(0, H - 1)
        z = zb[vi, ui]
        good = np.isfinite(z) & (z > 0.2) & (z < 8.0)
        if good.sum() < 25:
            fails["few_depth"] += 1
            return True
        n0 = cv2.undistortPoints(u0[good].reshape(-1, 1, 2), Kc, Dc).reshape(-1, 2)
        n1 = cv2.undistortPoints(u1[good].reshape(-1, 1, 2), Kc, Dc).reshape(-1, 2)
        X = np.column_stack([n0 * z[good][:, None], z[good]])
        okp, rvec, tvec, inl = cv2.solvePnPRansac(X, n1, np.eye(3), None, reprojectionError=1.5 / Kc[0, 0],
                                                  iterationsCount=200, confidence=0.999, flags=cv2.SOLVEPNP_EPNP)
        if not okp or inl is None or len(inl) < 20:
            fails["pnp"] += 1
            return True
        idx = inl[:, 0]
        _, rvec, tvec = cv2.solvePnP(X[idx], n1[idx], np.eye(3), None, rvec, tvec, True, cv2.SOLVEPNP_ITERATIVE)
        R, _ = cv2.Rodrigues(rvec)                         # X1 = R X0 + t
        dt = (c_st[s + gap] - c_st[s]) / 1e9
        out_t.append((c_st[s] + c_st[s + gap]) // 2)
        out_w.append(so3_log(R.T) / dt)                    # cam1 orientation in cam0: R^T
        out_v.append((-R.T @ tvec[:, 0]) / dt)             # cam1 centre in cam0
        out_n.append(len(idx))
        return True

    pending: list[int] = []
    t0 = time.time()
    with bagio.open_reader(bag) as r:
        conns = [c for c in r.connections if c.topic in (color_topic, ds.topic)]
        k_c = k_d = 0
        for c, _, raw in r.messages(connections=conns):
            if c.topic == color_topic:
                k, k_c = k_c, k_c + 1
                if k in need_c:
                    m = r.deserialize(raw, c.msgtype)
                    gray[k] = cv2.imdecode(np.frombuffer(bytes(m.data), np.uint8), red)
            else:
                k, k_d = k_d, k_d + 1
                if k in need_d:
                    m = r.deserialize(raw, c.msgtype)
                    s = need_d[k]
                    zbuf[s] = ds.align(decode_depth(m, c.msgtype), stride=3).zbuf
                    pending.append(s)
            done = [s for s in pending if process(s)]
            for s in done:
                pending.remove(s)
                zbuf.pop(s, None)
            # depth is logged up to ~200 ms after its colour frame: keep ~1 s of colour for pairs still waiting
            lo = min([k_c - 30] + pending)
            for key in [q for q in gray if q < lo]:
                del gray[key]
            if out_t and len(out_t) % 1000 == 0 and done:
                log(f"  camera VO: {len(out_t)}/{len(starts)} pairs ({time.time() - t0:.0f}s)")
    stats.update(pairs=len(out_t), failures=fails, seconds=round(time.time() - t0, 1),
                 median_inliers=float(np.median(out_n)) if out_n else 0.0, color_frame=cinfo["frame_id"],
                 depth_topic=ds.topic, depth_extrinsics=ds.extrinsics_source)
    if not out_t:
        raise LookupError("visual odometry produced no camera motion estimates")
    return CameraMotion(np.asarray(out_t, np.int64), np.asarray(out_w), np.asarray(out_v), np.asarray(out_n), stats)
