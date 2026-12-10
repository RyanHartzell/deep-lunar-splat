"""python -m splatting <stage> ...   (run from the repo root, next to `labeler/`)

    prepare         clip -> scene: poses, undistorted frames, depth, seeds. Bag clips: mocap TF + RealSense depth
                    (--source ros); video clips: COLMAP poses + sparse points, aligned to the survey (--source sfm)
    import-splat    scene from a splat trained elsewhere (PLY + COLMAP views); the Gaussians are copied unchanged
    partition       (re)build the octree chunks (train does this on first use)
    features        per-mask (or --pool dense: per-patch) features from a Hugging Face model -> PCA latent targets
    train           geometry + colour, chunk by chunk
    train-features  per-Gaussian latent for one feature set (geometry frozen)
    render          scene cameras: RGB / depth / feature PCA / text relevancy grids + mp4
    view            interactive browser viewer (viser): RGB / depth / feature PCA / text query
    bev             top-down orthographic RGB / height / features aligned to the costmap grid
    check           metric agreement of depth, poses, splat and survey
    status          progress / ETA / log tail of a run (<scene>/logs/latest by default); --watch to refresh
    info            summary of a scene directory
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def _ensure_ninja_on_path():
    # gsplat JIT-compiles its CUDA kernels with ninja; the venv's ninja isn't on PATH when python is run directly
    bindir = str(Path(sys.executable).parent)
    if bindir not in os.environ.get("PATH", "").split(os.pathsep):
        os.environ["PATH"] = bindir + os.pathsep + os.environ.get("PATH", "")


def _flip(s: str):
    return {"auto": None, "yes": True, "no": False}[s]


def main(argv=None):
    _ensure_ninja_on_path()
    ap = argparse.ArgumentParser(prog="python -m splatting", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("prepare", help="clip -> scene dir (ROS bags with poses + depth, or RGB video via COLMAP)")
    p.add_argument("clip", type=Path, help="clip dir (clip.json; annotations.json unless --labels gives them)")
    p.add_argument("out", type=Path, help="scene dir to write, e.g. data/splats/<name>")
    p.add_argument("--rover-bag", type=Path, help="default: session.json, else best /tf overlap next to the clip bag")
    p.add_argument("--survey", type=Path, help="landmark survey dir (costmap bags); default: session.json")
    p.add_argument("--urdf", type=Path, help="default: session.json, else /robot_description")
    p.add_argument("--mocap-body")
    p.add_argument("--marker-link")
    p.add_argument("--camera-flipped", choices=["auto", "yes", "no"], default="auto")
    p.add_argument("--base-correction", type=float, nargs=3, metavar=("ROLL", "PITCH", "YAW"),
                   help="degrees, from python -m labeler.imu_calib")
    p.add_argument("--alias", action="append", default=[], metavar="A=B",
                   help="extra identity TF edge, repeatable (e.g. realsense_front_link=realsense_link)")
    p.add_argument("--scale", type=float, default=0.5, help="training image size / clip frame size (default 0.5)")
    p.add_argument("--views", default="all", help="all | annotated | every:N (keyframes always kept)")
    p.add_argument("--max-range", type=float, default=6.0)
    p.add_argument("--voxel", type=float, default=0.02, help="seed voxel size (m)")
    p.add_argument("--seed-stride", type=int, default=2)
    g = p.add_argument_group("input source")
    g.add_argument("--source", choices=["auto", "ros", "sfm"], default="auto",
                   help="auto: video clips -> sfm, bag clips -> ros (mocap TF + RealSense depth)")
    g.add_argument("--labels", type=Path, help="labeled clip of the same source whose annotations.json gives the "
                   "keyframe masks (e.g. a stride-250 label clip for a stride-25 sfm clip); default: the clip")
    g = p.add_argument_group("sfm source (COLMAP via pycolmap)")
    g.add_argument("--sfm-camera-model", default="OPENCV",
                   help="shared camera model: OPENCV (default) | OPENCV_FISHEYE (GoPro wide / SuperView) | SIMPLE_RADIAL")
    g.add_argument("--sfm-mapper", choices=["auto", "global", "incremental"], default="auto",
                   help="auto: global (GLOMAP) when the installed pycolmap has it, else incremental")
    g.add_argument("--sfm-overlap", type=int, default=10, help="sequential matching window (frames)")
    g.add_argument("--sfm-max-image-size", type=int, default=1920)
    g.add_argument("--align", choices=["auto", "tags", "none"], default="auto",
                   help="SfM frame -> survey world from labeled objects: tags (tag = landmark name), auto (tags, "
                        "else a search over object/landmark triples), none (normalised SfM units)")
    p.add_argument("--crop-workspace", type=float, default=None, metavar="PAD",
                   help="drop seeds outside the survey's flag polygon grown by PAD metres")

    p = sub.add_parser("import-splat", help="scene dir from a splat trained elsewhere (PLY + COLMAP views); "
                                            "Gaussians copied unchanged")
    p.add_argument("ply", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--colmap", type=Path, required=True, help="COLMAP model of the training views (PINHOLE, undistorted)")
    p.add_argument("--images", type=Path, required=True, help="the undistorted training images")
    p.add_argument("--clip", type=Path, required=True, help="labeler clip the images come from")
    p.add_argument("--semantic", type=Path, help="semantic label PNGs named like the images (marks annotated views)")
    p.add_argument("--scale", type=float, default=0.5, help="training-size factor of the scene images")
    p.add_argument("--train-transform", type=Path, help="{s, R, t} from the splat's training frame to the PLY frame")
    p.add_argument("--sh-fix", default="none", choices=["none", "inverse-rotation"])
    p.add_argument("--rasterizer", default="classic", choices=["classic", "antialiased"],
                   help="classic = 3DGS / SparseGS; antialiased = mip-splatting's 2D filter (--kernel-size)")
    p.add_argument("--kernel-size", type=float, default=0.1)
    p.add_argument("--holdout", type=int, default=8, help="every N-th view (sorted) is held out of feature training (0: none)")

    p = sub.add_parser("partition", help="(re)build octree chunks")
    p.add_argument("scene", type=Path)
    p.add_argument("--max-seeds", type=int, default=600_000)
    p.add_argument("--min-chunk", type=float, default=1.0)
    p.add_argument("--halo", type=float, default=0.5)

    p = sub.add_parser("features", help="per-mask features -> latent targets")
    p.add_argument("scene", type=Path)
    p.add_argument("--model", default="clip-b16", help="clip-b16 | clip-l14 | siglip-b16 | siglip2-b16 | "
                                                         "siglip2-so400m | dinov2-b | hf:<repo>")
    p.add_argument("--pool", default="crop", choices=["crop", "patch", "both", "dense"],
                   help="dense: every patch token of every training view, no masks (whole scene text-searchable)")
    p.add_argument("--latent-dim", type=int, default=None, help="PCA latent size (default 16; 32 for --pool dense)")
    p.add_argument("--dense-size", type=int, default=None, help="short side for patch / dense tokens (default 448; 512 dense)")
    p.add_argument("--crop-bg", default="fill", choices=["fill", "keep"], help="pixels outside the mask in crops")
    p.add_argument("--name", help="feature set name (default <model>_<pool>)")

    p = sub.add_parser("train", help="geometry + colour")
    p.add_argument("scene", type=Path)
    p.add_argument("--iters", type=int, default=7000)
    p.add_argument("--sh-degree", type=int, default=1)
    p.add_argument("--vram-gb", type=float, default=7.0)
    p.add_argument("--lambda-depth", type=float, default=0.5)
    p.add_argument("--grow-grad2d", type=float, default=0.0002,
                   help="densification threshold; lower = more Gaussians (gsplat default 2e-4)")
    p.add_argument("--max-gaussians", type=int, default=3_000_000, help="hard cap per chunk (also capped by --vram-gb)")
    p.add_argument("--max-seeds", type=int, default=600_000, help="octree leaf size (seeds per chunk)")
    p.add_argument("--min-chunk", type=float, default=1.0)
    p.add_argument("--halo", type=float, default=0.5)
    p.add_argument("--repartition", action="store_true")
    p.add_argument("--chunks", type=int, nargs="*", help="only these chunk ids")

    p = sub.add_parser("train-features", help="per-Gaussian latent for one feature set")
    p.add_argument("scene", type=Path)
    p.add_argument("feature", help="feature set name (dir under <scene>/features)")
    p.add_argument("--iters", type=int, default=3000)
    p.add_argument("--lr", type=float, default=5e-3)
    p.add_argument("--chunks", type=int, nargs="*")

    for name in ("render", "bev"):
        p = sub.add_parser(name)
        p.add_argument("scene", type=Path)
        p.add_argument("--feature")
        p.add_argument("--query", nargs="*", default=None, help="text queries (CLIP / SigLIP feature sets)")
        p.add_argument("--out", type=Path)
        if name == "render":
            p.add_argument("--views", type=int, nargs="*")
            p.add_argument("--no-video", action="store_true")
        else:
            p.add_argument("--resolution", type=float, help="m / px when there is no costmap (default 0.02)")
            p.add_argument("--costmap", type=Path, help="costmap dir (costmap.json) whose grid to match")

    p = sub.add_parser("view", help="interactive browser viewer (needs viser)")
    p.add_argument("scene", type=Path)
    p.add_argument("--feature", help="feature set (default: first trained one, if any)")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--max-side", type=int, default=960, help="render resolution (long side) when the camera is still")
    p.add_argument("--no-frustums", action="store_true")

    p = sub.add_parser("check")
    p.add_argument("scene", type=Path)
    p = sub.add_parser("info")
    p.add_argument("scene", type=Path)
    p = sub.add_parser("status", help="progress of a run: chunks, current step, metrics, ETA, log tail")
    p.add_argument("scene", type=Path)
    p.add_argument("--run", help="run dir name under <scene>/logs (default: latest)")
    p.add_argument("--watch", type=float, nargs="?", const=10.0, metavar="SEC", help="refresh every SEC (default 10)")
    p.add_argument("--tail", type=int, default=5, help="run.log lines to show")

    a = ap.parse_args(argv)
    sys.stdout.reconfigure(line_buffering=True)        # live output when piped (tee, nohup, ...)

    if a.cmd == "status":
        import time
        from .runlog import find_run, status
        while True:
            txt = status(find_run(a.scene, a.run), a.tail)
            if a.watch is None:
                print(txt)
                return
            print("\033[2J\033[H" + time.strftime("%H:%M:%S ") + txt)
            time.sleep(a.watch)
    if a.cmd in ("view", "info"):
        return _run(a, None)
    from .runlog import RunLog
    root = a.out if a.cmd in ("prepare", "import-splat") else a.scene
    cfg = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()}
    with RunLog(root, a.cmd, sys.argv, cfg) as rl:
        _run(a, rl)


def _run(a, rl):
    log = rl if rl is not None else print
    if a.cmd == "prepare":
        from .scene import PrepareConfig, prepare
        prepare(PrepareConfig(clip=a.clip, out=a.out, rover_bag=a.rover_bag, survey=a.survey, urdf=a.urdf,
                              mocap_body=a.mocap_body, marker_link=a.marker_link, camera_flipped=_flip(a.camera_flipped),
                              base_correction_rpy_deg=a.base_correction, aliases=a.alias, scale=a.scale, views=a.views,
                              max_range=a.max_range, voxel=a.voxel, seed_stride=a.seed_stride,
                              crop_workspace=a.crop_workspace, source=a.source, labels=a.labels,
                              sfm_camera_model=a.sfm_camera_model, sfm_mapper=a.sfm_mapper,
                              sfm_overlap=a.sfm_overlap, sfm_max_image_size=a.sfm_max_image_size,
                              align=a.align), log=log)
        return
    if a.cmd == "import-splat":
        from .importer import import_splat
        import_splat(a.ply, a.out, a.colmap, a.images, a.clip, a.scale, a.train_transform, a.sh_fix, a.rasterizer,
                     a.kernel_size, a.holdout, a.semantic, log=log)
        return
    from .scene import Scene
    scene = Scene.open(a.scene)
    if a.cmd == "partition":
        from .partition import build_partition
        build_partition(scene, a.max_seeds, a.min_chunk, a.halo, log=log).save(scene.root)
    elif a.cmd == "features":
        if a.pool == "dense":
            from .features import extract_dense
            extract_dense(scene, a.model, a.latent_dim or 32, a.dense_size or 512, name=a.name, log=log)
        else:
            from .features import extract
            extract(scene, a.model, a.pool, a.latent_dim or 16, a.dense_size or 448, a.crop_bg, name=a.name, log=log)
    elif a.cmd == "train":
        from .train import TrainConfig, train_geometry
        cfg = TrainConfig(iters=a.iters, sh_degree=a.sh_degree, vram_gb=a.vram_gb, lambda_depth=a.lambda_depth,
                          grow_grad2d=a.grow_grad2d, max_gaussians=a.max_gaussians,
                          max_seeds=a.max_seeds, min_chunk=a.min_chunk, halo=a.halo, repartition=a.repartition)
        train_geometry(scene, cfg, a.chunks, log=log, metric=rl.metric)
    elif a.cmd == "train-features":
        from .train import FeatureTrainConfig, train_features
        train_features(scene, a.feature, FeatureTrainConfig(iters=a.iters, lr=a.lr), a.chunks, log=log,
                       metric=rl.metric)
    elif a.cmd == "render":
        from .render import render_views
        render_views(scene, a.out or scene.root / "renders" / (a.feature or "rgb"), a.feature, a.views, a.query,
                     video=not a.no_video, log=log)
    elif a.cmd == "bev":
        from .render import render_bev
        render_bev(scene, a.out or scene.root / "bev", a.feature, a.resolution, a.costmap, a.query, log=log)
    elif a.cmd == "view":
        from .viewer import view
        view(scene, a.feature, a.port, a.max_side, frustums=not a.no_frustums)
    elif a.cmd == "check":
        from .check import check
        check(scene, log=log)
    elif a.cmd == "info":
        m = scene.meta
        print(json.dumps({k: m[k] for k in ("clip", "rover_bag", "survey", "tf", "depth", "bounds", "n_seeds")}, indent=1))
        print(f"views: {len(scene.views)} ({sum(v.annotated for v in scene.views)} keyframes), "
              f"camera {scene.size_wh}")
        for d in sorted((scene.root / "features").glob("*/meta.json")):
            fm = json.loads(d.read_text())
            print(f"feature set {fm['name']}: {fm['repo']} {fm['pool']} {fm['dim']}->{fm['latent_dim']} "
                  f"({fm['n_segments']} segments)")


if __name__ == "__main__":
    main()
