# rigcalib: clocks and mounts of the rover's sensors against mocap

`python -m rigcalib <session dir>` estimates, once per recording session, how every sensor stream relates in
**time** and **geometry** to the mocap rigid body, and writes `<session dir>/rig_calib.json`. The labeler
(Costmap tab, landmark backprojection, depth masks) and `python -m splatting prepare` load that file automatically
whenever the rover bag they use sits next to it.

**Reference.** Mocap pose header stamps are the reference clock; every other stream gets an offset with
`t_mocap = header.stamp + offset`. Geometry is expressed in the **true rover body frame**: +x forward, +y left,
+z up. The mocap rigid body's reported orientation is not that frame; the URDF's marker link → `base_link`
plus a small constant correction Δ maps one to the other.

## Usage

```
python -m rigcalib <session dir> [--alias A=B ...] [--marker-link LINK] [--mocap-body BODY]
                   [--rover-bag BAG --camera-bag BAG] [--color-topic TOPIC] [--urdf FILE]
                   [--imu-topic /imu/data] [--odom-topic TOPIC] [--base-frame base_link]
                   [--vo-step 3] [--out FILE] [--dry-run]
```

The session dir is searched for a rover bag (`/tf` + a `sensor_msgs/Imu` topic) and a camera bag (a colour image
topic); pass `--rover-bag` / `--camera-bag` / `--color-topic` to choose explicitly. `--alias` adds identity TF edges
(needed when the camera driver's frames aren't connected to the URDF). `--vo-step N` starts a visual-odometry pair
every N colour frames (3 → ~10 Hz of camera motion samples; 6 halves the run time).

### Example: 2026-12-03 sunflower session

```bash
S=/home/rose/data/perception-data/12032026/19-45-49
python -m rigcalib $S --alias realsense_front_link=realsense_link --marker-link mocap_1_link
```

```
1/4 base correction Δ (IMU gravity + driving direction) ...
   Δ (roll, pitch, yaw) = -2.07, +2.39, -5.40 deg   [tilt from gravity, yaw from heading]
2/4 IMU clock offset (angular velocity) ...
   IMU: -44.2 ms (corr 0.901, ~±0.3 ms)  (|ω| only: -44.1 ms ...), ω residual 0.076 rad/s RMS while turning
3/4 odometry clock offset (forward speed + yaw rate) ...
   odom: -331.2 ms (corr 0.915, ~±3.7 ms); odom/mocap scale v_x 0.952, ω_z 1.956
4/4 camera (depth-scaled visual odometry) ...
   VO: 5513 pairs, median 484 inliers, 397s; colour-depth stamp |dt| median 0.04 ms
   camera clock: -9.1 ms (corr 0.931, ~±0.6 ms)
   camera mount vs URDF: rpy (+3.30, -1.72, +0.38) deg = 3.74 deg; lever arm xy measured (+0.255, -0.009)
       vs URDF (+0.236, +0.011) m
!! IMU frame is rotated +84.6 deg about z vs the URDF base_link -> imu_link: fix the URDF / IMU driver frame
-> /home/rose/data/perception-data/12032026/19-45-49/rig_calib.json
```

About 10 minutes, nearly all of it the visual odometry over the 10-minute camera bag. With this file in place,
`splatting prepare` on the same session went from 3.0 cm to **1.1 cm** median multi-view depth disagreement
(p90 8.7 → 2.8 cm).

The GoPro has no stamps on the rover clock, no IMU on the rover and no depth, so it can't be calibrated this way.

## Method

All signals are resampled to a common 200 Hz grid. A time offset is the lag maximising the correlation: a coarse
5 ms scan over ±1 s, then a parabola through the best 0.5 ms lags (sub-millisecond). Each channel is z-scored;
vector signals are weighted by their per-axis spread, so noise-only axes don't dilute the peak.

1. **Δ, the true body frame** (`labeler.imu_calib.estimate`). `R_world_base = R_world_mocap · R_marker_base · Δ`.
   * roll / pitch: the IMU's specific force on quasi-static samples is gravity, i.e. "up" in the true frame;
   * yaw: when driving straight, the mocap velocity in the body frame must lie along +x (a wheeled rover can't
     move sideways); the gyro yaw is reported as a cross-check (−5.42° vs −5.40° heading on 12/03);
   * the IMU's mount about z is checked against the URDF and snapped to the nearest 90° if it's off.
2. **Mocap body track** (`streams.base_track`). The true-base pose at mocap rate, with body-frame angular velocity
   ω_b (central differences of `R_wb`, ±20 ms, 60 ms smoothing) and velocity v_b (±0.1 s), invalid across dropouts.
3. **IMU clock.** |ω_imu| vs |ω_b| first (rotation-invariant, so independent of mounting errors), then refined on
   the ω vectors in the true base frame within ±30 ms of that.
4. **Odometry clock and scale.** Odometry `twist.linear.x` and `angular.z` against the mocap forward speed
   `v_b·x̂` (along the *true* +x) and yaw rate `ω_b·ẑ`. Least-squares ratios give the odometry scale factors
   (wheel radius, effective track width / skid).
5. **Camera clock and mount** (`streams.camera_motion`). Depth-scaled visual odometry: Shi–Tomasi corners on
   colour frame k (decoded at half resolution), forward–backward LK into frame k+3, metric depth for each corner
   from the depth frame captured with frame k (header stamps within 2 ms, projected through the
   depth→colour extrinsics), then EPnP + RANSAC and an iterative refine. This gives the optical frame's ω_c and
   metric v_c, and pure rotation is no problem (unlike an essential matrix). Then:
   * clock: |ω_c| vs |ω_b| (coarse);
   * mount rotation: hand-eye `ω_b = R_bc · ω_c` (Wahba / SVD) on turning samples;
   * lever arm: `R_bc · v_c = v_b + ω_b × p_bc`, linear least squares in p_bc with one 3-MAD outlier pass. Only the
     components perpendicular to the rotation axes are observable, so with yaw-only driving p_bc's **x, y** are
     measured and **z** stays at the URDF value;
   * refine the clock on [ω vector, forward velocity] with that R_bc, p_bc; iterate until it moves < 0.2 ms;
   * depth shares the RealSense's clock (its stamps pair with colour within ~0.04 ms), so it gets the colour offset.
6. **Mount correction vs the URDF.** `C = R_bc_urdf^T · R_bc`, applied at the optical frame:
   `T_world_cam = T_world_cam_urdf · C`. A ~180° C means the URDF / TF doesn't model an upside-down mount; on
   12/03 it is 3.7°, i.e. the URDF does model it and the old "flip for `_r180` clips" guess was wrong for this rig.

## `rig_calib.json`

| field | meaning |
|---|---|
| `rover_bag`, `camera_bag`, `camera_topic`, `camera_frame` | what was calibrated |
| `world`, `mocap_body`, `marker_link`, `base_frame`, `aliases` | the TF chain used (re-used by consumers) |
| `base_correction_rpy_deg` | Δ (roll, pitch, yaw, degrees, URDF fixed-axis convention) |
| `time_offsets_s` | `{imu, odom, camera_color, camera_depth}`: `t_mocap = stamp + offset` |
| `camera_correction_rpy_deg`, `camera_correction_deg` | C (and its rotation angle) |
| `camera_R_base_cam`, `camera_R_base_cam_urdf` | measured / URDF rotation, true base ← optical (row-major 3x3) |
| `camera_p_base_cam`, `camera_p_base_cam_urdf` | measured lever arm (x, y measured, z from the URDF) / URDF |
| `quality` | correlation peaks and uncertainty, residuals, sample counts, VO stats, odometry scales, IMU mount |
| `notes` | warnings (IMU frame off by 90°, missing TF path, ...) |

## How it is applied

`labeler.gt.build_tf` looks for `rig_calib.json` next to the rover bag (`TfConfig.rig_calib` to point elsewhere,
`use_rig_calib=False` to ignore it) and fills in every setting that was left unset:

* **Δ**: the mocap body ≡ marker alias edge is replaced by `T_mb · Δ · T_mb⁻¹`, so `base_link` and everything below
  it (cameras, IMU) move with the correction;
* **aliases, mocap body, marker link**: from the file;
* **camera** (`gt.camera_model`): `ClipGeometry` looks up poses at `stamp + camera_color offset` (depth frames at
  their own stamps + the same offset) and applies C. An explicit `camera_flipped` (Costmap tab "camera rolled 180°"
  = yes / no, or `splatting prepare --camera-flipped`) overrides C; *auto* uses the calibration;
* explicit values win: a typed base correction, `--alias`, `--marker-link`, ...

The Costmap tab's TF status line shows which calibration was loaded, the camera clock offset and Δ;
`splatting prepare` logs the same and records it in `scene.json` (`tf.camera_model`, `tf.camera_time_offset_ms`,
`tf.base_correction_rpy_deg`, `tf.rig_calib_path`).

The camera lever arm is reported, not applied (z is unobservable from planar driving; x, y agree with the URDF
within ~2 cm on 12/03). The IMU and odometry offsets are recorded for consumers of those streams; nothing in the
labeler or splatting uses IMU / odometry data today.

## Modules

| module | contents |
|---|---|
| `__init__.py` | `RigCalib` (dataclass, JSON load / save, `camera_correction()`, `offset_ns()`, `summary()`), `find_calib` |
| `__main__.py` | CLI |
| `estimate.py` | `calibrate` (the pipeline above), `find_session_bags` |
| `streams.py` | `base_track` (mocap → true-base pose, ω_b, v_b), `read_imu`, `read_odom`, `camera_motion` (depth-scaled VO) |
| `sync.py` | `xcorr_offset` (multi-channel cross-correlation with sub-sample refinement), `SyncResult` |
| `labeler/imu_calib.py` | Δ from IMU gravity + driving direction (also `python -m labeler.imu_calib <rover bag>`) |

## Requirements on the data

* The rover must **turn** (≥ 0.15 rad/s) for the IMU / camera clocks and the hand-eye rotation, and **drive straight**
  for the yaw of Δ; the sunflower pattern does both. Pure yaw motion leaves the camera's roll / pitch about the
  vertical axis weakly constrained (`quality.camera.rotation_observability`, the 2nd/1st singular value).
* Quasi-static periods for the gravity tilt and gyro bias.
* The camera needs texture and valid depth (0.2–8 m) in view; VO pairs with < 20 PnP inliers are dropped
  (`quality.camera_vo.failures`).
* Hosts should be NTP-synced so the coarse search (±1 s) contains the true offset.
